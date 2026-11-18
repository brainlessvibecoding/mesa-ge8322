/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_group_instrs.c
 *
 * \brief PCO instruction grouping pass.
 */

#include "hwdef/rogue_hw_defs.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_map.h"
#include "util/macros.h"

#include <stdbool.h>

/**
 * \brief Calculates the decode-assist value for an instruction group.
 *
 * \param[in] igrp PCO instruction group.
 * \return The decode-assist value.
 */
static inline unsigned calc_da(pco_igrp *igrp)
{
   unsigned da = igrp->enc.len.hdr;
   bool no_srcs_dests = !igrp->enc.len.lower_srcs &&
                        !igrp->enc.len.upper_srcs && !igrp->enc.len.dests;

   switch (igrp->hdr.alutype) {
   case PCO_ALUTYPE_MAIN:
   case PCO_ALUTYPE_BITWISE: {
      pco_foreach_phase_rev (p) {
         if (igrp->hdr.alutype == PCO_ALUTYPE_BITWISE || p > PCO_OP_PHASE_1)
            da += igrp->enc.len.instrs[p];
      }
      break;
   }

   case PCO_ALUTYPE_CONTROL:
      if (no_srcs_dests)
         return 0;

      da += igrp->enc.len.instrs[PCO_OP_PHASE_CTRL];
      break;

   default:
      UNREACHABLE("");
   }

   return da;
}

/**
 * \brief Calculates the lengths for an instruction group.
 *
 * \param[in,out] igrp PCO instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_lengths(pco_igrp *igrp, unsigned *offset_bytes)
{
   unsigned total_length = 0;

   igrp->enc.len.hdr = pco_igrp_hdr_bytes(igrp->variant.hdr);
   total_length += igrp->enc.len.hdr;

   igrp->enc.len.lower_srcs = pco_src_bytes(igrp->variant.lower_src);
   total_length += igrp->enc.len.lower_srcs;

   igrp->enc.len.upper_srcs = pco_src_bytes(igrp->variant.upper_src);
   total_length += igrp->enc.len.upper_srcs;

   igrp->enc.len.iss = pco_iss_bytes(igrp->variant.iss);
   total_length += igrp->enc.len.iss;

   igrp->enc.len.dests = pco_dst_bytes(igrp->variant.dest);
   total_length += igrp->enc.len.dests;

   pco_foreach_phase_in_igrp (igrp, phase) {
      switch (igrp->hdr.alutype) {
      case PCO_ALUTYPE_MAIN:
         if (phase == PCO_OP_PHASE_BACKEND) {
            igrp->enc.len.instrs[phase] =
               pco_backend_bytes(igrp->variant.instr[phase].backend);
         } else {
            igrp->enc.len.instrs[phase] =
               pco_main_bytes(igrp->variant.instr[phase].main);
         }
         break;

      case PCO_ALUTYPE_BITWISE:
         igrp->enc.len.instrs[phase] =
            pco_bitwise_bytes(igrp->variant.instr[phase].bitwise);
         break;

      case PCO_ALUTYPE_CONTROL:
         igrp->enc.len.instrs[phase] =
            pco_ctrl_bytes(igrp->variant.instr[phase].control);
         break;

      default:
         UNREACHABLE("");
      }

      total_length += igrp->enc.len.instrs[phase];
   }

   igrp->enc.len.word_padding = total_length % 2;
   total_length += igrp->enc.len.word_padding;

   igrp->enc.len.total = total_length;

   /* Set igrp header length and decode-assist. */
   igrp->hdr.length = igrp->enc.len.total / 2;
   igrp->hdr.da = calc_da(igrp);

   /* Set offset and update running offset byte count. */
   igrp->enc.offset = *offset_bytes;
   *offset_bytes += igrp->enc.len.total;
}

/**
 * \brief Calculates the alignment padding to be applied to
 *        the last instruction group in the shader.
 *
 * \param[in,out] last_igrp The last instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_align_padding(pco_igrp *last_igrp,
                                      unsigned *offset_bytes)
{
   /* We should never end up with a completely empty shader. */
   assert(last_igrp);

   unsigned total_align = last_igrp->enc.len.total % ROGUE_ICACHE_ALIGN;
   unsigned offset_align = last_igrp->enc.offset % ROGUE_ICACHE_ALIGN;

   if (total_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - total_align;
      *offset_bytes += padding;

      /* Pad the size of the last igrp. */
      last_igrp->enc.len.align_padding += padding;
      last_igrp->enc.len.total += padding;

      /* Update the last igrp header length. */
      last_igrp->hdr.length = last_igrp->enc.len.total / 2;
   }

   if (offset_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - offset_align;
      *offset_bytes += padding;

      /* Pad the size of the penultimate igrp. */
      pco_igrp *penultimate_igrp = pco_prev_igrp(last_igrp);

      /* If we only have one igrp then its offset will be zero. */
      assert(penultimate_igrp);

      penultimate_igrp->enc.len.align_padding += padding;
      penultimate_igrp->enc.len.total += padding;

      /* Update the penultimate igrp header length. */
      penultimate_igrp->hdr.length = penultimate_igrp->enc.len.total / 2;

      /* Update the offset of the last igrp. */
      last_igrp->enc.offset += padding;
   }
}

/**
 * \brief Converts a PCO instruction to an instruction group.
 *
 * \param[in] b PCO builder.
 * \param[in] instr PCO instruction.
 * \param[out] igrp PCO instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static void pco_instr_to_igrp(pco_builder *b,
                              pco_instr *instr,
                              pco_igrp *igrp,
                              unsigned *offset_bytes)
{
   pco_map_igrp(igrp, instr);
   calc_lengths(igrp, offset_bytes);
   pco_builder_insert_igrp(b, igrp);
}

/**
 * \brief Returns whether an instruction can share a main ALU instruction
 * group with another one, in phase 0 or phase 1.
 *
 * Both phases take fadd, fmul, fmad, mbyp and the derivatives, phase 0 with
 * its sources in S0-S2 and its result in FT0, phase 1 in S3-S5 and FT1. Only
 * instructions that read and write single registers are paired, and of the
 * modifiers that the group header holds for both, only the execution condition
 * may be set; instrs_pair() checks that the two have the same one.
 *
 * \param[in] instr PCO instruction.
 * \return True if the instruction can be paired.
 */
static bool instr_pairable(const pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_MBYP:
   case PCO_OP_FDSX:
   case PCO_OP_FDSXF:
   case PCO_OP_FDSY:
   case PCO_OP_FDSYF:
      break;

   default:
      return false;
   }

   if (pco_instr_get_olchk(instr) || pco_instr_get_end(instr) ||
       pco_instr_get_atom(instr) || pco_instr_get_rpt(instr) != 1) {
      return false;
   }

   pco_ref dest = instr->dest[0];
   if (!pco_ref_is_reg(dest) ||
       pco_ref_get_reg_class(dest) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(dest) != 1) {
      return false;
   }

   pco_foreach_instr_src (psrc, instr) {
      if (!pco_ref_is_reg(*psrc) ||
          pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_PIXOUT ||
          pco_ref_get_chans(*psrc) != 1) {
         return false;
      }
   }

   return true;
}

/**
 * \brief Returns whether an instruction reads a register.
 *
 * \param[in] instr PCO instruction.
 * \param[in] reg Register.
 * \return True if any source of the instruction overlaps the register.
 */
static bool instr_reads_reg(const pco_instr *instr, pco_ref reg)
{
   pco_foreach_instr_src (psrc, instr) {
      if ((pco_ref_is_reg(*psrc) || pco_ref_is_idx_reg(*psrc)) &&
          pco_refs_are_overlapping_regs(*psrc, reg)) {
         return true;
      }
   }

   return false;
}

/**
 * \brief Returns whether an instruction writes a register.
 *
 * \param[in] instr PCO instruction.
 * \param[in] reg Register.
 * \return True if any destination of the instruction overlaps the register.
 */
static bool instr_writes_reg(const pco_instr *instr, pco_ref reg)
{
   pco_foreach_instr_dest (pdest, instr) {
      if ((pco_ref_is_reg(*pdest) || pco_ref_is_idx_reg(*pdest)) &&
          pco_refs_are_overlapping_regs(*pdest, reg)) {
         return true;
      }
   }

   return false;
}

/**
 * \brief Returns the next instruction in the block while the block is being
 * grouped: the instructions after the one being grouped are all still
 * ungrouped.
 *
 * \param[in] instr PCO instruction.
 * \return The next instruction, or NULL at the end of the block.
 */
static pco_instr *next_in_block(pco_instr *instr)
{
   if (instr->link.next == &instr->parent_block->instrs)
      return NULL;

   return list_entry(instr->link.next, pco_instr, link);
}

/**
 * \brief Returns whether a paired instruction may move past an instruction.
 *
 * Only register arithmetic is passed, so that no predicate, execution mask or
 * asynchronous access to a register changes in between.
 *
 * \param[in] instr PCO instruction.
 * \return True if a paired instruction may move past it.
 */
static bool instr_passable(pco_instr *instr)
{
   if (!pco_op_is_alu_only(instr->op))
      return false;

   if ((pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr))) {
      return false;
   }

   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_idx_reg(*psrc))
         return false;
   }

   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_pred(*pdest) || pco_ref_is_idx_reg(*pdest))
         return false;
   }

   return true;
}

/**
 * \brief Returns whether the first two sources of an instruction can be
 * swapped.
 *
 * \param[in] instr PCO instruction.
 * \return True if the sources commute and their modifiers fit after a swap.
 */
static bool srcs_commute(const pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
      /* The second source only takes abs. */
      return !instr->src[0].neg && !instr->src[0].flr;

   case PCO_OP_FMAD:
      return true;

   default:
      return false;
   }
}

/**
 * \brief Returns whether the sources of an instruction can be read through
 * S3-S5, for phase 1.
 *
 * \param[in] instr PCO instruction.
 * \param[in] swap Whether the first two sources are swapped.
 * \return True if the sources fit.
 */
static bool srcs_fit_phase1(const pco_instr *instr, bool swap)
{
   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      unsigned src = swap && s < 2 ? 1 - s : s;

      if (!ref_src_map_valid(instr->src[src], PCO_IO_S3 + s, NULL))
         return false;
   }

   return true;
}

/**
 * \brief Returns whether an instruction can take phase 1, with its first two
 * sources swapped if they have to be.
 *
 * \param[in] instr PCO instruction.
 * \param[out] swap Whether the first two sources have to be swapped.
 * \return True if the instruction can take phase 1.
 */
static bool fits_phase1(const pco_instr *instr, bool *swap)
{
   *swap = false;
   if (srcs_fit_phase1(instr, false))
      return true;

   *swap = true;
   return srcs_commute(instr) && srcs_fit_phase1(instr, true);
}

/**
 * \brief Returns whether an instruction can move past the instructions after
 * one instruction and before another one.
 *
 * Those must neither write its sources nor access its result.
 *
 * \param[in] instr PCO instruction.
 * \param[in] after The instruction after which the instructions start.
 * \param[in] before The instruction before which they end.
 * \return True if the instruction can move past them.
 */
static bool can_move_past(pco_instr *instr, pco_instr *after, pco_instr *before)
{
   for (pco_instr *between = next_in_block(after); between != before;
        between = next_in_block(between)) {
      if (instr_writes_reg(between, instr->dest[0]) ||
          instr_reads_reg(between, instr->dest[0])) {
         return false;
      }

      pco_foreach_instr_src (psrc, instr) {
         if (instr_writes_reg(between, *psrc))
            return false;
      }
   }

   return true;
}

/** Two instructions that share an instruction group. */
struct pco_pair {
   pco_instr *p0; /** The instruction for phase 0. */
   pco_instr *p1; /** The instruction for phase 1. */
   bool swap_p1_srcs; /** Whether p1's first two sources are to be swapped. */

   pco_instr *later; /** The later of the two. */
   bool move_down; /** Whether the earlier one moves down to the later one. */
};

/**
 * \brief Returns whether a later instruction can share an earlier one's
 * instruction group.
 *
 * A group reads all of its sources before it writes its results, so the
 * second instruction may overwrite a source of the first, but must not read
 * its result. Either one can take phase 1 if its sources fit S3-S5. The
 * second instruction moves up past the instructions between them, or else the
 * first one moves down past them, if it may.
 *
 * \param[in] first The earlier instruction.
 * \param[in] later The later instruction.
 * \param[in] may_move_down Whether the first instruction may move down.
 * \param[out] pair The pair.
 * \return True if the instructions can be paired.
 */
static bool instrs_pair(pco_instr *first,
                        pco_instr *later,
                        bool may_move_down,
                        struct pco_pair *pair)
{
   if (pco_instr_get_exec_cnd(first) != pco_instr_get_exec_cnd(later))
      return false;

   if (instr_reads_reg(later, first->dest[0]) ||
       instr_writes_reg(later, first->dest[0])) {
      return false;
   }

   bool swap;
   if (fits_phase1(later, &swap)) {
      pair->p0 = first;
      pair->p1 = later;
   } else if (fits_phase1(first, &swap)) {
      pair->p0 = later;
      pair->p1 = first;
   } else {
      return false;
   }

   pair->swap_p1_srcs = swap;
   pair->later = later;

   if (can_move_past(later, first, later))
      pair->move_down = false;
   else if (may_move_down && can_move_past(first, first, later))
      pair->move_down = true;
   else
      return false;

   return true;
}

/**
 * \brief Returns which value of a bcsel is zero.
 *
 * \param[in] instr PCO instruction.
 * \return The source of the zero (1 if it is selected when the condition is
 *         true, 2 if when it is false), or 0 if neither value is zero.
 */
static unsigned bcsel_zero_src(const pco_instr *instr)
{
   for (unsigned s = 1; s < 3; ++s) {
      pco_ref src = instr->src[s];

      if (pco_ref_is_reg(src) &&
          pco_ref_get_reg_class(src) == PCO_REG_CLASS_CONST &&
          pco_ref_get_reg_index(src) == 0 && !pco_ref_has_mods_set(src)) {
         return s;
      }
   }

   return 0;
}

/**
 * \brief Returns whether a bcsel can share an instruction group with another
 * one of the same condition.
 *
 * The movc of a group writes two results of one test, and with the value of
 * each through phase 0 or phase 1 and zero from pck, two bcsels of a value
 * and zero fit.
 *
 * \param[in] instr PCO instruction.
 * \return True if the bcsel can be paired.
 */
static bool bcsel_pairable(const pco_instr *instr)
{
   if (instr->op != PCO_OP_BCSEL)
      return false;

   if (pco_instr_get_olchk(instr) || pco_instr_get_end(instr) ||
       pco_instr_get_atom(instr) || pco_instr_get_rpt(instr) != 1) {
      return false;
   }

   unsigned zero = bcsel_zero_src(instr);
   if (!zero)
      return false;

   pco_ref dest = instr->dest[0];
   if (!pco_ref_is_reg(dest) ||
       pco_ref_get_reg_class(dest) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(dest) != 1) {
      return false;
   }

   pco_ref cond = instr->src[0];
   if (!pco_ref_is_reg(cond) || pco_ref_get_chans(cond) != 1 ||
       !ref_src_map_valid(cond, PCO_IO_S1, NULL)) {
      return false;
   }

   pco_ref value = instr->src[3 - zero];
   return pco_ref_is_reg(value) &&
          pco_ref_get_reg_class(value) != PCO_REG_CLASS_PIXOUT &&
          pco_ref_get_chans(value) == 1;
}

/**
 * \brief Returns whether a later bcsel can share an earlier one's instruction
 * group, as instrs_pair() does for ALU instructions.
 *
 * \param[in] first The earlier bcsel.
 * \param[in] later The later bcsel.
 * \param[in] may_move_down Whether the earlier one may move down.
 * \param[out] swap Whether the later one's value takes phase 0.
 * \param[out] move_down Whether the earlier one moves down to the later one.
 * \return True if the bcsels can be paired.
 */
static bool bcsels_pair(pco_instr *first,
                        pco_instr *later,
                        bool may_move_down,
                        bool *swap,
                        bool *move_down)
{
   if (pco_instr_get_exec_cnd(first) != pco_instr_get_exec_cnd(later))
      return false;

   if (bcsel_zero_src(first) != bcsel_zero_src(later) ||
       !pco_refs_are_equal(first->src[0], later->src[0], true)) {
      return false;
   }

   if (instr_reads_reg(later, first->dest[0]) ||
       instr_writes_reg(later, first->dest[0])) {
      return false;
   }

   unsigned value = 3 - bcsel_zero_src(first);
   pco_ref first_value = first->src[value];
   pco_ref later_value = later->src[value];
   if (ref_src_map_valid(first_value, PCO_IO_S0, NULL) &&
       ref_src_map_valid(later_value, PCO_IO_S3, NULL)) {
      *swap = false;
   } else if (ref_src_map_valid(later_value, PCO_IO_S0, NULL) &&
              ref_src_map_valid(first_value, PCO_IO_S3, NULL)) {
      *swap = true;
   } else {
      return false;
   }

   if (can_move_past(later, first, later))
      *move_down = false;
   else if (may_move_down && can_move_past(first, first, later))
      *move_down = true;
   else
      return false;

   return true;
}

/**
 * \brief Finds a later bcsel that can share a bcsel's instruction group, as
 * find_pair() does for ALU instructions.
 *
 * \param[in] instr PCO instruction.
 * \param[in] moved The instruction that moved down to its pair, or NULL.
 * \param[out] swap Whether the later one's value takes phase 0.
 * \param[out] move_down Whether the earlier one moves down to the later one.
 * \return The later bcsel, or NULL.
 */
static pco_instr *
find_bcsel_pair(pco_instr *instr, pco_instr *moved, bool *swap, bool *move_down)
{
   const unsigned max_dist = 16;

   if (!bcsel_pairable(instr))
      return NULL;

   pco_instr *next = next_in_block(instr);
   for (unsigned d = 0; next && next != moved && d < max_dist;
        ++d, next = next_in_block(next)) {
      if (!instr_passable(next))
         return NULL;

      if (bcsel_pairable(next) &&
          bcsels_pair(instr, next, !moved, swap, move_down)) {
         return next;
      }
   }

   return NULL;
}

/**
 * \brief Replaces two bcsels of a value and zero with one zsel2 before the
 * first of them.
 *
 * \param[in,out] first The earlier bcsel.
 * \param[in,out] later The later bcsel.
 * \param[in] swap Whether the later one's value takes phase 0.
 * \return The zsel2.
 */
static pco_instr *pair_bcsels(pco_instr *first, pco_instr *later, bool swap)
{
   pco_instr *p0 = swap ? later : first;
   pco_instr *p1 = swap ? first : later;
   unsigned zero = bcsel_zero_src(first);
   unsigned value = 3 - zero;

   /* bcsel selects its first value if the condition is not zero. */
   enum pco_tst_op_main tst_op = zero == 1 ? PCO_TST_OP_MAIN_ZERO
                                           : PCO_TST_OP_MAIN_GZERO;

   pco_builder b =
      pco_builder_create(first->parent_func, pco_cursor_before_instr(first));
   pco_instr *zsel2 = pco_zsel2(&b,
                                p0->dest[0],
                                p1->dest[0],
                                first->src[0],
                                p0->src[value],
                                p1->src[value],
                                .tst_op_main = tst_op,
                                .exec_cnd = pco_instr_get_exec_cnd(first));

   pco_instr_delete(first);
   pco_instr_delete(later);

   return zsel2;
}

/**
 * \brief Swaps the first two sources of an instruction.
 *
 * \param[in,out] instr PCO instruction.
 */
static void swap_srcs(pco_instr *instr)
{
   pco_ref src0 = instr->src[0];

   instr->src[0] = instr->src[1];
   instr->src[1] = src0;
}

/**
 * \brief Maps two instructions to the first two phases of an instruction
 * group.
 *
 * \param[out] igrp PCO instruction group.
 * \param[in] p0 The instruction for phase 0.
 * \param[in] p1 The instruction for phase 1.
 */
static void pco_map_igrp_pair(pco_igrp *igrp, pco_instr *p0, pco_instr *p1)
{
   pco_instr *instrs[] = { p0, p1 };

   igrp->hdr.oporg = PCO_OPORG_P0_P1;
   igrp->hdr.olchk = false;
   igrp->hdr.w1p = true;
   igrp->hdr.w0p = true;
   igrp->hdr.cc = pco_map_exec_cnd_to_cc(pco_instr_get_exec_cnd(p0));
   igrp->hdr.end = false;
   igrp->hdr.atom = false;
   igrp->hdr.rpt = 1;
   igrp->hdr.alutype = PCO_ALUTYPE_MAIN;

   for (unsigned p = 0; p < ARRAY_SIZE(instrs); ++p) {
      pco_instr *instr = instrs[p];
      enum pco_op_phase phase = PCO_OP_PHASE_0 + p;
      unsigned first_src = p * ROGUE_ALU_INPUT_GROUP_SIZE;

      pco_instr_set_exec_cnd(instr, 0);

      list_del(&instr->link);
      igrp->instrs[phase] = instr;
      instr->phase = phase;
      instr->parent_igrp = igrp;
      ralloc_steal(igrp, instr);

      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         igrp->srcs.s[first_src + s] = instr->src[s];
         instr->src[s] = pco_ref_io(PCO_IO_S0 + first_src + s);
         pco_ref_xfer_mods(&instr->src[s], &igrp->srcs.s[first_src + s], true);
      }

      igrp->dests.w[p] = instr->dest[0];
      instr->dest[0] = pco_ref_io(p ? PCO_IO_FT1 : PCO_IO_FT0);
      pco_ref_xfer_mods(&instr->dest[0], &igrp->dests.w[p], true);

      switch (instr->op) {
      case PCO_OP_FADD:
         igrp->variant.instr[phase].main = pco_fadd_variant(instr);
         break;

      case PCO_OP_FMUL:
         igrp->variant.instr[phase].main = pco_fmul_variant(instr);
         break;

      case PCO_OP_FMAD:
         igrp->variant.instr[phase].main = pco_fmad_variant(instr);
         break;

      case PCO_OP_MBYP:
         igrp->variant.instr[phase].main = pco_mbyp_variant(instr);
         break;

      case PCO_OP_FDSX:
         igrp->variant.instr[phase].main = pco_fdsx_variant(instr);
         break;

      case PCO_OP_FDSXF:
         igrp->variant.instr[phase].main = pco_fdsxf_variant(instr);
         break;

      case PCO_OP_FDSY:
         igrp->variant.instr[phase].main = pco_fdsy_variant(instr);
         break;

      case PCO_OP_FDSYF:
         igrp->variant.instr[phase].main = pco_fdsyf_variant(instr);
         break;

      default:
         UNREACHABLE("");
      }
   }

   igrp->iss.is[4] = pco_ref_io(PCO_IO_FT0);
   igrp->iss.is[5] = pco_ref_io(PCO_IO_FT1);

   igrp->variant.hdr = pco_igrp_hdr_variant(igrp);
   igrp->variant.lower_src = pco_igrp_src_variant(igrp, false);
   igrp->variant.upper_src = pco_igrp_src_variant(igrp, true);
   igrp->variant.iss = pco_igrp_iss_variant(igrp);
   igrp->variant.dest = pco_igrp_dest_variant(igrp);
}

/**
 * \brief Finds a later instruction that can share an instruction's
 * instruction group.
 *
 * An instruction that moved down to its pair waits for it right before it,
 * so until the instructions before it are grouped, none of them looks past
 * it or moves down itself.
 *
 * \param[in] instr PCO instruction.
 * \param[in] moved The instruction that moved down to its pair, or NULL.
 * \param[out] pair The pair.
 * \return True if a pair was found.
 */
static bool find_pair(pco_instr *instr, pco_instr *moved, struct pco_pair *pair)
{
   /* How far to look ahead; the instructions in between must be passable. */
   const unsigned max_dist = 16;

   if (!instr_pairable(instr))
      return false;

   pco_instr *next = next_in_block(instr);
   for (unsigned d = 0; next && next != moved && d < max_dist;
        ++d, next = next_in_block(next)) {
      if (!instr_passable(next))
         return false;

      if (instr_pairable(next) && instrs_pair(instr, next, !moved, pair))
         return true;
   }

   return false;
}

/**
 * \brief Groups PCO instructions into instruction groups.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_group_instrs(pco_shader *shader)
{
   pco_builder b;
   pco_igrp *igrp = NULL;
   unsigned offset_bytes = 0;

   assert(!shader->is_grouped);

   pco_foreach_func_in_shader (func, shader) {
      /* TODO: double check that *start* alignment is satisfied by
       * calc_align_padding when having multiple functions?
       */
      pco_foreach_block_in_func (block, func) {
         b = pco_builder_create(func, pco_cursor_before_block(block));

         /* Groups go in before the instructions not grouped yet, which can
          * lose an instruction further on to a pair.
          */
         struct list_head *link = block->instrs.next;
         pco_instr *moved = NULL;
         while (link != &block->instrs) {
            pco_instr *instr = list_entry(link, pco_instr, link);
            if (instr == moved)
               moved = NULL;

            bool swap, move_down;
            pco_instr *later = find_bcsel_pair(instr, moved, &swap, &move_down);
            if (later && move_down) {
               link = instr->link.next;
               list_del(&instr->link);
               list_addtail(&instr->link, &later->link);
               moved = instr;
               continue;
            }

            if (later)
               instr = pair_bcsels(instr, later, swap);

            struct pco_pair pair;
            bool paired = find_pair(instr, moved, &pair);

            /* An instruction that moves down to its pair is grouped with it
             * there, after the instructions in between.
             */
            if (paired && pair.move_down) {
               link = instr->link.next;
               list_del(&instr->link);
               list_addtail(&instr->link, &pair.later->link);
               moved = instr;
               continue;
            }

            igrp = pco_igrp_create(func);
            if (paired) {
               if (pair.swap_p1_srcs)
                  swap_srcs(pair.p1);

               pco_map_igrp_pair(igrp, pair.p0, pair.p1);
               calc_lengths(igrp, &offset_bytes);
               pco_builder_insert_igrp(&b, igrp);
            } else {
               pco_instr_to_igrp(&b, instr, igrp, &offset_bytes);
            }

            link = igrp->link.next;
         }
      }

      /* Ensure the final instruction group has a total size and offset
       * that are a multiple of the icache alignment.
       */
      calc_align_padding(igrp, &offset_bytes);
   }

   shader->is_grouped = true;
   return true;
}
