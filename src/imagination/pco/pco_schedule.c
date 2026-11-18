/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_schedule.c
 *
 * \brief PCO instruction scheduling pass.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"

#include <stdbool.h>

/**
 * \brief Checks whether the wait for an instruction's data can be left to
 *        pco_schedule_waits().
 *
 * Loads and samples only write their destinations, so the wait can come just
 * before the registers are needed, and others can be issued meanwhile.
 *
 * \param[in] instr PCO instruction.
 * \return True if the wait can be deferred.
 */
bool pco_instr_wait_deferrable(const pco_instr *instr)
{
   if (PCO_DEBUG(EAGER_WDF))
      return false;

   return instr->op == PCO_OP_LD || instr->op == PCO_OP_SMP;
}

/**
 * \brief Schedules instructions and inserts waits.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_schedule(pco_shader *shader)
{
   bool progress = false;
   pco_builder b;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op == PCO_OP_WDF || instr->op == PCO_OP_IDF)
            continue;

         if (pco_instr_wait_deferrable(instr))
            continue;

         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_drc(*psrc))
               continue;

            b = pco_builder_create(func, pco_cursor_after_instr(instr));

            if ((instr->op == PCO_OP_ST32 || instr->op == PCO_OP_ST32_REGBL) &&
                pco_instr_get_idf(instr)) {
               pco_ref addr = pco_ref_chans(instr->src[3], 2);
               pco_idf(&b, *psrc, addr);
               pco_instr_set_idf(instr, false);
            }

            pco_wdf(&b, *psrc);

            progress = true;
            break;
         }
      }
   }

   return progress;
}

/**
 * \brief Checks whether an op only reads and writes registers.
 *
 * \param[in] op PCO op.
 * \return True if the op only reads and writes registers.
 */
bool pco_op_is_alu_only(enum pco_op op)
{
   switch (op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FLOG:
   case PCO_OP_FLOGCN:
   case PCO_OP_FEXP:
   case PCO_OP_FRED:
   case PCO_OP_FSINC:
   case PCO_OP_MBYP:
   case PCO_OP_MBYP2:
   case PCO_OP_FDSX:
   case PCO_OP_FDSXF:
   case PCO_OP_FDSY:
   case PCO_OP_FDSYF:
   case PCO_OP_PCK:
   case PCO_OP_PCK_PROG:
   case PCO_OP_ADD64_32:
   case PCO_OP_IMADD64:
   case PCO_OP_IMADD32:
   case PCO_OP_UNPCK:
   case PCO_OP_TST:
   case PCO_OP_MOVC:
   case PCO_OP_MOVWM:
   case PCO_OP_MOVS1:
   case PCO_OP_MOVI32:
   case PCO_OP_CBS:
   case PCO_OP_FTB:
   case PCO_OP_REV:
   case PCO_OP_SHUFFLE:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_COPYSIGN:
   case PCO_OP_IBFE:
   case PCO_OP_UBFE:
   case PCO_OP_BFI:
   case PCO_OP_BBYP0BM:
   case PCO_OP_BBYP0BM_IMM32:
   case PCO_OP_BBYP0S1:
   case PCO_OP_MSK_BBYP0S1:
   case PCO_OP_MSK_LSL:
   case PCO_OP_SCMP:
   case PCO_OP_BCMP:
   case PCO_OP_BCSEL:
   case PCO_OP_ZSEL2:
   case PCO_OP_CSEL:
   case PCO_OP_NANSEL:
   case PCO_OP_PSEL:
   case PCO_OP_PSEL_TRIG:
   case PCO_OP_FSIGN:
   case PCO_OP_ISIGN:
   case PCO_OP_FCEIL:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_UADD_CARRY:
   case PCO_OP_UADD_SAT:
   case PCO_OP_TSTZ:
      return true;

   /* Lowered to the above, or to nothing, during and after register
    * allocation.
    */
   case PCO_OP_MOV:
   case PCO_OP_VEC:
   case PCO_OP_COMP:
      return true;

   default:
      return false;
   }
}

/** Registers that an instruction waiting on a DRC writes or reads. */
struct pco_drc_regs {
   unsigned count;
   struct {
      enum pco_reg_class reg_class;
      unsigned start;
      unsigned end;
   } ranges[PCO_DRC_WAIT_RANGES];
};

/** What is in flight on a DRC. */
struct pco_drc_wait {
   bool pending;
   struct pco_drc_regs dests; /** Not to be read or written. */
   struct pco_drc_regs srcs; /** Not to be written. */
};

/**
 * \brief Adds the registers of a reference to a set.
 *
 * \param[in,out] regs The set of registers.
 * \param[in] ref PCO reference.
 * \return False if the set is full.
 */
static bool regs_add(struct pco_drc_regs *regs, pco_ref ref)
{
   if (regs->count == ARRAY_SIZE(regs->ranges))
      return false;

   unsigned size =
      pco_ref_get_chans(ref) * DIV_ROUND_UP(pco_ref_get_bits(ref), 32);

   regs->ranges[regs->count].reg_class = pco_ref_get_reg_class(ref);
   regs->ranges[regs->count].start = pco_ref_get_reg_index(ref);
   regs->ranges[regs->count].end = pco_ref_get_reg_index(ref) + size;
   ++regs->count;

   return true;
}

/**
 * \brief Checks whether the registers of a reference overlap a set.
 *
 * \param[in] regs The set of registers.
 * \param[in] ref PCO reference.
 * \return True if they overlap.
 */
static bool regs_overlap(const struct pco_drc_regs *regs, pco_ref ref)
{
   unsigned start = pco_ref_get_reg_index(ref);
   unsigned end =
      start + pco_ref_get_chans(ref) * DIV_ROUND_UP(pco_ref_get_bits(ref), 32);

   for (unsigned u = 0; u < regs->count; ++u) {
      if (regs->ranges[u].reg_class == pco_ref_get_reg_class(ref) &&
          start < regs->ranges[u].end && regs->ranges[u].start < end) {
         return true;
      }
   }

   return false;
}

/**
 * \brief Checks whether an instruction has to wait for all loads and samples
 *        in flight, whatever registers they use.
 *
 * \param[in] instr PCO instruction.
 * \return True if the instruction has to wait.
 */
bool pco_instr_waits_for_drcs(const pco_instr *instr)
{
   if (!pco_op_is_alu_only(instr->op) && !pco_instr_wait_deferrable(instr))
      return true;

   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_idx_reg(*psrc))
         return true;
   }

   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_idx_reg(*pdest))
         return true;
   }

   return false;
}

/**
 * \brief Checks whether an instruction has to wait for what is in flight on a
 *        DRC.
 *
 * \param[in] instr PCO instruction.
 * \param[in] wait What is in flight on the DRC.
 * \return True if the instruction has to wait.
 */
static bool needs_wait(const pco_instr *instr, const struct pco_drc_wait *wait)
{
   if (pco_instr_waits_for_drcs(instr))
      return true;

   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_hwreg(*psrc) && regs_overlap(&wait->dests, *psrc))
         return true;
   }

   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_hwreg(*pdest) && (regs_overlap(&wait->dests, *pdest) ||
                                       regs_overlap(&wait->srcs, *pdest))) {
         return true;
      }
   }

   return false;
}

/**
 * \brief Inserts a wait for a DRC.
 *
 * \param[in,out] func PCO function.
 * \param[in] cursor Where to insert the wait.
 * \param[in] drc The DRC.
 * \param[out] wait What is in flight on the DRC, cleared.
 */
static void insert_wait(pco_func *func,
                        pco_cursor cursor,
                        enum pco_drc drc,
                        struct pco_drc_wait *wait)
{
   pco_builder b = pco_builder_create(func, cursor);

   pco_wdf(&b, pco_ref_drc(drc));
   *wait = (struct pco_drc_wait){ 0 };
}

/**
 * \brief Records the registers of a load or sample in flight on a DRC.
 *
 * \param[in] instr The load or sample.
 * \param[in,out] wait What is in flight on the DRC.
 * \return False if there is no room for the registers.
 */
static bool record_wait(const pco_instr *instr, struct pco_drc_wait *wait)
{
   struct pco_drc_wait updated = *wait;

   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_hwreg(*pdest) && !regs_add(&updated.dests, *pdest))
         return false;
   }

   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_hwreg(*psrc) && !regs_add(&updated.srcs, *psrc))
         return false;
   }

   updated.pending = true;
   *wait = updated;

   return true;
}

/**
 * \brief Inserts the waits for loads and samples, after register allocation.
 *
 * pco_schedule() leaves them out. Each comes just before the first
 * instruction that reads or writes a register the load or sample writes, or
 * writes one that it reads, before any instruction that does more than
 * register arithmetic, and at the end of the block, so that the loads and
 * samples in between are in flight together.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_schedule_waits(pco_shader *shader)
{
   bool progress = false;

   if (PCO_DEBUG(EAGER_WDF))
      return false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         struct pco_drc_wait waits[_PCO_DRC_COUNT] = { 0 };
         pco_instr *last = NULL;

         pco_foreach_instr_in_block_safe (instr, block) {
            last = instr;

            if (instr->op == PCO_OP_WDF) {
               enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
               waits[drc] = (struct pco_drc_wait){ 0 };
               continue;
            }

            for (enum pco_drc drc = 0; drc < _PCO_DRC_COUNT; ++drc) {
               if (waits[drc].pending && needs_wait(instr, &waits[drc])) {
                  insert_wait(func,
                              pco_cursor_before_instr(instr),
                              drc,
                              &waits[drc]);
                  progress = true;
               }
            }

            if (!pco_instr_wait_deferrable(instr))
               continue;

            pco_foreach_instr_src (psrc, instr) {
               if (!pco_ref_is_drc(*psrc))
                  continue;

               enum pco_drc drc = pco_ref_get_drc(*psrc);
               if (!record_wait(instr, &waits[drc])) {
                  insert_wait(func,
                              pco_cursor_before_instr(instr),
                              drc,
                              &waits[drc]);
                  ASSERTED bool recorded = record_wait(instr, &waits[drc]);
                  assert(recorded);
               }

               progress = true;
               break;
            }
         }

         for (enum pco_drc drc = 0; drc < _PCO_DRC_COUNT; ++drc) {
            if (waits[drc].pending) {
               assert(last);
               insert_wait(func,
                           pco_cursor_after_instr(last),
                           drc,
                           &waits[drc]);
               progress = true;
            }
         }
      }
   }

   return progress;
}
