/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * based in part on asahi driver which is:
 * Copyright 2022 Alyssa Rosenzweig
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_ra.c
 *
 * \brief PCO register allocator.
 */

#include "hwdef/rogue_hw_utils.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/register_allocate.h"
#include "util/sparse_array.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/** Live range of an SSA variable. */
struct live_range {
   unsigned start;
   unsigned end;
   /* Where the load or sample was issued that the range was extended for, if
    * the var died there; ~0U otherwise.
    */
   unsigned issue;
};

/** A var with its live range, for walking vars in order of their starts. */
struct live_var {
   unsigned var;
   unsigned start;
   unsigned end;
   unsigned issue;
};

static int cmp_live_var_start(const void *a, const void *b)
{
   const struct live_var *var_a = a;
   const struct live_var *var_b = b;

   return (var_a->start > var_b->start) - (var_a->start < var_b->start);
}

/** Vector override information. */
struct vec_override {
   pco_ref ref;
   unsigned offset;
};

enum pco_ra_ctx_state {
   PCO_RA_CTX_STATE_OPTIMAL,
   PCO_RA_CTX_STATE_MAXIMUM,
   PCO_RA_CTX_STATE_SPILLING,
   PCO_RA_CTX_STATE_DONE
};

typedef struct _pco_ra_ctx {
   enum pco_ra_ctx_state state;

   unsigned allocable_temps;
   unsigned allocable_vtxins;
   unsigned allocable_interns;

   unsigned temp_alloc_offset;
   unsigned spilled_temps;
   unsigned spill_start_num_ssas;

   bool separate_ditr_dests;
   bool keep_in_flight_srcs;
   bool alias_subvecs;
   bool aliased_subvecs;
   bool measure_temps;
   unsigned measured_temps;

   pco_ref spill_inst_addr_comps[2];
   pco_ref spill_addr_comps[2];
   pco_ref spill_data;
   pco_ref spill_addr;
   pco_ref spill_addr_data;
} pco_ra_ctx;

/**
 * \brief Checks if a vec has ssa sources that are referenced more than once.
 *
 * \param[in] vec Vec instruction.
 * \return True if the vec has ssa sources that are referenced more than once.
 */
static bool vec_has_repeated_ssas(pco_instr *vec)
{
   assert(vec->op == PCO_OP_VEC);

   pco_foreach_instr_src_ssa (psrc, vec) {
      pco_foreach_instr_src_ssa_from (psrc_inner, vec, psrc) {
         if (psrc_inner->val == psrc->val)
            return true;
      }
   }

   return false;
}

/**
 * \brief Checks if a vec only gathers consecutive channels of one vector.
 *
 * Such a vec can take the vector's registers instead of copies of them, as
 * long as no other vec coalesces the vector somewhere else.
 *
 * \param[in] vec Vec instruction.
 * \param[in] comp_of The comp instruction that defines each SSA var, if any.
 * \param[in] vec_srcs The SSA vars that are sources of vecs.
 * \param[out] vector The vector.
 * \param[out] offset The channel of the vector the vec starts at.
 * \return True if the vec only gathers channels of the vector.
 */
static bool vec_is_subvector(pco_instr *vec,
                             pco_instr **comp_of,
                             const BITSET_WORD *vec_srcs,
                             pco_ref *vector,
                             unsigned *offset)
{
   pco_instr *first = NULL;
   unsigned first_chan = 0;
   unsigned chans = 0;

   pco_foreach_instr_src (psrc, vec) {
      if (!pco_ref_is_ssa(*psrc) || pco_ref_get_chans(*psrc) != 1 ||
          pco_ref_has_mods_set(*psrc)) {
         return false;
      }

      pco_instr *comp = comp_of[psrc->val];
      if (!comp)
         return false;

      unsigned chan = pco_ref_get_imm(comp->src[1]);
      if (!first) {
         first = comp;
         first_chan = chan;
      } else if (comp->src[0].val != first->src[0].val ||
                 chan != first_chan + chans) {
         return false;
      }

      ++chans;
   }

   if (!first || BITSET_TEST(vec_srcs, first->src[0].val))
      return false;

   *vector = first->src[0];
   *offset = first_chan;
   return true;
}

/**
 * \brief Follows the vector overrides of a reference to the one whose
 *        registers the value ends up in.
 *
 * A vec whose sources are channels of a vector takes that vector's registers,
 * and that vector can take another one's in turn; a comp of one of its
 * channels then aliases the last one, with the offsets added up.
 *
 * \param[in] ref Reference to resolve.
 * \param[in,out] offset Offset of the reference into the value it resolves to,
 *                       added to.
 * \param[in] overrides Vector overrides.
 * \return The reference whose registers hold the value.
 */
static pco_ref pco_resolve_vec_override(pco_ref ref,
                                        unsigned *offset,
                                        struct hash_table_u64 *overrides)
{
   struct vec_override *override;
   unsigned steps = 0;

   while ((override = _mesa_hash_table_u64_search(overrides, ref.val))) {
      ref = override->ref;
      *offset += override->offset;

      /* An override points at a vec of the function, and a chain of them
       * grows by one vec each step, so it cannot be a cycle: it ends before
       * there are as many steps as there are instructions.
       */
      assert(++steps < 65536);
   }

   return ref;
}

static void pco_extend_live_range(pco_ref origin,
                                  pco_instr *current_instr,
                                  struct util_dynarray *users,
                                  struct hash_table_u64 *overrides,
                                  struct live_range *live_ranges)
{
   util_dynarray_foreach (users, pco_instr *, puser) {
      pco_instr *instr = *puser;

      if (instr->index < current_instr->index)
         continue;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, pdest->val);

         if (override) {
            live_ranges[origin.val].end =
               MAX2(live_ranges[origin.val].end,
                    live_ranges[override->ref.val].end);
            break;
         }

         live_ranges[origin.val].end =
            MAX2(live_ranges[origin.val].end, instr->index);
      }
   }
}

/**
 * \brief Extends the live ranges of the sources of the loads and samples in
 *        flight on a DRC to where they are waited for.
 *
 * \param[in] in_flight The loads and samples.
 * \param[in] end Where they are waited for.
 * \param[in] overrides Vector overrides.
 * \param[in] num_ssas The number of SSA vars.
 * \param[in,out] live_ranges The live ranges.
 */
static void end_flight(struct util_dynarray *in_flight,
                       unsigned end,
                       struct hash_table_u64 *overrides,
                       unsigned num_ssas,
                       struct live_range *live_ranges)
{
   util_dynarray_foreach (in_flight, pco_instr *, pinstr) {
      pco_instr *instr = *pinstr;

      pco_foreach_instr_src_ssa (psrc, instr) {
         pco_ref src = *psrc;
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, src.val);

         if (override)
            src = override->ref;

         struct live_range *range = &live_ranges[src.val];
         if (range->end <= instr->index || range->issue == instr->index)
            range->issue = instr->index;
         else
            range->issue = ~0U;

         range->end = MAX2(range->end, end);
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         unsigned var = psrc->val + num_ssas;
         live_ranges[var].end = MAX2(live_ranges[var].end, end);
      }
   }

   util_dynarray_clear(in_flight);
}

/**
 * \brief Checks whether an instruction accesses the registers of loads or
 *        samples in flight in a way that needs their data.
 *
 * \param[in] instr PCO instruction.
 * \param[in] data The vars that the loads and samples write.
 * \param[in] vreg_srcs The vregs that they read.
 * \param[in] num_ssas The number of SSA vars.
 * \return True if the instruction reads or writes their data, or writes one
 *         of the vregs they read.
 */
static bool needs_data(const pco_instr *instr,
                       const BITSET_WORD *data,
                       const BITSET_WORD *vreg_srcs,
                       unsigned num_ssas)
{
   pco_foreach_instr_src_ssa (psrc, instr) {
      if (BITSET_TEST(data, psrc->val))
         return true;
   }

   pco_foreach_instr_src_vreg (psrc, instr) {
      if (BITSET_TEST(data, psrc->val + num_ssas))
         return true;
   }

   pco_foreach_instr_dest_vreg (pdest, instr) {
      if (BITSET_TEST(data, pdest->val + num_ssas) ||
          BITSET_TEST(vreg_srcs, pdest->val)) {
         return true;
      }
   }

   return false;
}

/**
 * \brief Returns the number of register ranges of an instruction's sources or
 *        destinations that pco_schedule_waits() records.
 *
 * \param[in] refs The sources or destinations.
 * \param[in] num_refs Their number.
 * \return The number of ranges.
 */
static unsigned count_wait_ranges(const pco_ref *refs, unsigned num_refs)
{
   unsigned count = 0;

   for (unsigned u = 0; u < num_refs; ++u) {
      if (pco_ref_is_ssa(refs[u]) || pco_ref_is_vreg(refs[u]) ||
          pco_ref_is_hwreg(refs[u])) {
         ++count;
      }
   }

   return count;
}

/**
 * \brief Keeps the sources of loads and samples from other values until their
 *        data is waited for.
 *
 * The hardware reads the sources of a load or sample after issuing it, so
 * pco_schedule_waits() waits for it before an instruction writes one of its
 * source registers. Where such a write would come first, keep the sources
 * live until the wait that the data needs anyway, so that the loads and
 * samples in between stay in flight together.
 *
 * \param[in] func PCO function.
 * \param[in] overrides Vector overrides.
 * \param[in] num_ssas The number of SSA vars.
 * \param[in] num_vregs The number of vregs.
 * \param[in,out] live_ranges The live ranges.
 */
static void extend_in_flight_srcs(pco_func *func,
                                  struct hash_table_u64 *overrides,
                                  unsigned num_ssas,
                                  unsigned num_vregs,
                                  struct live_range *live_ranges)
{
   if (PCO_DEBUG(EAGER_WDF))
      return;

   void *mem_ctx = ralloc_context(NULL);
   BITSET_WORD *data[_PCO_DRC_COUNT];
   BITSET_WORD *vreg_srcs[_PCO_DRC_COUNT];
   struct util_dynarray in_flight[_PCO_DRC_COUNT];
   unsigned dest_ranges[_PCO_DRC_COUNT] = { 0 };
   unsigned src_ranges[_PCO_DRC_COUNT] = { 0 };

   size_t data_size = BITSET_WORDS(num_ssas + num_vregs) * sizeof(BITSET_WORD);
   size_t vreg_srcs_size = BITSET_WORDS(num_vregs) * sizeof(BITSET_WORD);

   for (enum pco_drc drc = 0; drc < _PCO_DRC_COUNT; ++drc) {
      data[drc] = rzalloc_size(mem_ctx, data_size);
      vreg_srcs[drc] = rzalloc_size(mem_ctx, vreg_srcs_size);
      util_dynarray_init(&in_flight[drc], mem_ctx);
   }

   pco_foreach_block_in_func (block, func) {
      pco_foreach_instr_in_block (instr, block) {
         for (enum pco_drc drc = 0; drc < _PCO_DRC_COUNT; ++drc) {
            if (!util_dynarray_num_elements(&in_flight[drc], pco_instr *))
               continue;

            /* A component is read where its users are. */
            if (instr->op == PCO_OP_COMP &&
                BITSET_TEST(data[drc], instr->src[0].val)) {
               BITSET_SET(data[drc], instr->dest[0].val);
               continue;
            }

            if (pco_instr_waits_for_drcs(instr) ||
                needs_data(instr, data[drc], vreg_srcs[drc], num_ssas)) {
               end_flight(&in_flight[drc],
                          instr->index,
                          overrides,
                          num_ssas,
                          live_ranges);
               memset(data[drc], 0, data_size);
               memset(vreg_srcs[drc], 0, vreg_srcs_size);
               dest_ranges[drc] = 0;
               src_ranges[drc] = 0;
            }
         }

         if (!pco_instr_wait_deferrable(instr))
            continue;

         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_drc(*psrc))
               continue;

            enum pco_drc drc = pco_ref_get_drc(*psrc);
            unsigned num_dest_ranges =
               count_wait_ranges(instr->dest, instr->num_dests);
            unsigned num_src_ranges =
               count_wait_ranges(instr->src, instr->num_srcs);

            /* A full table is waited for before the next is recorded. */
            if (dest_ranges[drc] + num_dest_ranges > PCO_DRC_WAIT_RANGES ||
                src_ranges[drc] + num_src_ranges > PCO_DRC_WAIT_RANGES) {
               end_flight(&in_flight[drc],
                          instr->index,
                          overrides,
                          num_ssas,
                          live_ranges);
               memset(data[drc], 0, data_size);
               memset(vreg_srcs[drc], 0, vreg_srcs_size);
               dest_ranges[drc] = 0;
               src_ranges[drc] = 0;
            }

            dest_ranges[drc] += num_dest_ranges;
            src_ranges[drc] += num_src_ranges;
            util_dynarray_append(&in_flight[drc], instr);

            pco_foreach_instr_dest_ssa (pdest, instr)
               BITSET_SET(data[drc], pdest->val);

            pco_foreach_instr_dest_vreg (pdest, instr)
               BITSET_SET(data[drc], pdest->val + num_ssas);

            pco_foreach_instr_src_vreg (pvreg, instr)
               BITSET_SET(vreg_srcs[drc], pvreg->val);

            break;
         }
      }

      pco_instr *last = pco_last_instr(block);
      for (enum pco_drc drc = 0; drc < _PCO_DRC_COUNT; ++drc) {
         if (!util_dynarray_num_elements(&in_flight[drc], pco_instr *))
            continue;

         end_flight(&in_flight[drc],
                    last->index + 1,
                    overrides,
                    num_ssas,
                    live_ranges);
         memset(data[drc], 0, data_size);
         memset(vreg_srcs[drc], 0, vreg_srcs_size);
         dest_ranges[drc] = 0;
         src_ranges[drc] = 0;
      }
   }

   ralloc_free(mem_ctx);
}

typedef struct _pco_use {
   pco_instr *instr;
   pco_ref *ref;
} pco_use;

static bool preproc_vecs(pco_func *func)
{
   bool progress = false;
   unsigned num_ssas = func->next_ssa;

   void *mem_ctx = ralloc_context(NULL);
   BITSET_WORD *multi_use_elems = rzalloc_array_size(mem_ctx,
                                                     sizeof(*multi_use_elems),
                                                     BITSET_WORDS(num_ssas));
   struct hash_table_u64 *elem_uses = _mesa_hash_table_u64_create(mem_ctx);

   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct util_dynarray *uses =
            _mesa_hash_table_u64_search(elem_uses, psrc->val);
         if (!uses) {
            uses = rzalloc_size(elem_uses, sizeof(*uses));
            util_dynarray_init(uses, uses);
            _mesa_hash_table_u64_insert(elem_uses, psrc->val, uses);
         }

         if (uses->size > 0)
            BITSET_SET(multi_use_elems, psrc->val);

         pco_use use = {
            .instr = instr,
            .ref = psrc,
         };
         util_dynarray_append(uses, use);
      }
   }

   unsigned b;
   BITSET_FOREACH_SET (b, multi_use_elems, num_ssas) {
      struct util_dynarray *uses = _mesa_hash_table_u64_search(elem_uses, b);

      pco_instr *producer = NULL;
      pco_ref var;
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            if (pdest->val == b) {
               producer = instr;
               var = *pdest;
               break;
            }
         }

         if (producer)
            break;
      }
      assert(producer);

      pco_builder b =
         pco_builder_create(func, pco_cursor_after_instr(producer));

      util_dynarray_foreach (uses, pco_use, use) {
         b.cursor = pco_cursor_before_instr(use->instr);
         if (pco_ref_get_chans(var) <= 4) {
            pco_ref dest = pco_ref_new_ssa_clone(func, var);
            pco_mbyp(&b,
                     dest,
                     var,
                     .exec_cnd = pco_instr_has_exec_cnd(producer)
                                    ? pco_instr_get_exec_cnd(producer)
                                    : PCO_EXEC_CND_E1_ZX,
                     .rpt = pco_ref_get_chans(var));
            *use->ref = dest;
         } else {
            assert(use->instr->op == PCO_OP_VEC && producer->op == PCO_OP_VEC);

            pco_instr *instr =
               pco_instr_create(func,
                                1,
                                use->instr->num_srcs + producer->num_srcs - 1);
            instr->op = PCO_OP_VEC;

            instr->dest[0] = use->instr->dest[0];

            unsigned num_srcs = 0;
            for (unsigned s = 0; s < use->instr->num_srcs; ++s) {
               if (&use->instr->src[s] != use->ref) {
                  instr->src[num_srcs++] = use->instr->src[s];
               } else {
                  for (unsigned t = 0; t < producer->num_srcs; ++t)
                     instr->src[num_srcs++] = producer->src[t];
               }
            }

            pco_instr_set_exec_cnd(instr, pco_instr_get_exec_cnd(use->instr));
            pco_builder_insert_instr(&b, instr);

            pco_instr_delete(use->instr);
         }
         progress = true;
      }
   }

   ralloc_free(mem_ctx);

   /* The new instructions need indices in program order for live ranges. */
   if (progress)
      pco_index(func->parent_shader, false);

   return progress;
}

typedef struct _pco_copy {
   pco_ref src;
   pco_ref dest;
   bool s1;

   bool done;
} pco_copy;

static inline bool
copy_blocked(pco_copy *copy, unsigned *temp_use_counts, unsigned lowest_temp)
{
   return temp_use_counts[pco_ref_get_temp(copy->dest) - lowest_temp] > 0;
}

static inline void
do_copy(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   if (copy->s1)
      pco_movs1(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
   else
      pco_mbyp(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
}

static inline void
do_swap(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   assert(!copy->s1);

   pco_mbyp2(b,
             copy->dest,
             pco_ref_reset_mods(copy->src),
             copy->src,
             copy->dest,
             .exec_cnd = exec_cnd);
}

static void emit_copies(pco_builder *b,
                        struct util_dynarray *copies,
                        enum pco_exec_cnd exec_cnd,
                        unsigned highest_temp,
                        unsigned lowest_temp)
{
   unsigned temp_range = highest_temp - lowest_temp + 1;
   unsigned *temp_use_counts =
      rzalloc_array_size(NULL, sizeof(*temp_use_counts), temp_range);
   pco_copy **temp_writes =
      rzalloc_array_size(NULL, sizeof(*temp_writes), temp_range);

   util_dynarray_foreach (copies, pco_copy, copy) {
      if (pco_ref_is_temp(copy->src))
         ++temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

      temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = copy;
   }

   bool progress = true;
   while (progress) {
      progress = false;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (!copy->done && !copy_blocked(copy, temp_use_counts, lowest_temp)) {
            copy->done = true;
            progress = true;
            do_copy(b, exec_cnd, copy);

            if (pco_ref_is_temp(copy->src))
               --temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

            temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = NULL;
         }
      }

      if (progress)
         continue;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (copy->done)
            continue;

         if (pco_refs_are_equal(copy->src, copy->dest, true)) {
            copy->done = true;
            continue;
         }

         do_swap(b, exec_cnd, copy);
         copy->src = pco_ref_reset_mods(copy->src);

         util_dynarray_foreach (copies, pco_copy, blocking) {
            if (blocking->done)
               continue;

            if (pco_ref_is_temp(blocking->src) &&
                pco_ref_get_temp(blocking->src) >=
                   pco_ref_get_temp(copy->dest) &&
                pco_ref_get_temp(blocking->src) <
                   (pco_ref_get_temp(copy->dest) + 1)) {
               blocking->src = pco_ref_offset(blocking->src,
                                              pco_ref_get_temp(copy->src) -
                                                 pco_ref_get_temp(copy->dest));
            }
         }

         copy->done = true;
      }
   }

   util_dynarray_foreach (copies, pco_copy, copy) {
      assert(copy->done);
   }

   ralloc_free(temp_writes);
   ralloc_free(temp_use_counts);
}

static void setup_spill_base(pco_shader *shader,
                             pco_ref spill_inst_addr_comps[2])
{
   pco_func *entry = pco_entrypoint(shader);
   pco_block *first_block = pco_func_first_block(entry);
   pco_builder b =
      pco_builder_create(entry, pco_cursor_before_block(first_block));

   assert(shader->data.common.spill_info.count > 0);
   unsigned base_addr_lo_idx = shader->data.common.spill_info.start;
   unsigned base_addr_hi_idx = shader->data.common.spill_info.start + 1;
   unsigned block_size_idx = shader->data.common.spill_info.start + 2;

   pco_ref base_addr_lo = pco_ref_hwreg(base_addr_lo_idx, PCO_REG_CLASS_SHARED);
   pco_ref base_addr_hi = pco_ref_hwreg(base_addr_hi_idx, PCO_REG_CLASS_SHARED);
   pco_ref block_size = pco_ref_hwreg(block_size_idx, PCO_REG_CLASS_SHARED);
   pco_ref local_addr_inst_num =
      pco_ref_hwreg(PCO_SR_LOCAL_ADDR_INST_NUM, PCO_REG_CLASS_SPEC);

   pco_imadd64(&b,
               spill_inst_addr_comps[0],
               spill_inst_addr_comps[1],
               block_size,
               local_addr_inst_num,
               base_addr_lo,
               base_addr_hi,
               pco_ref_null());
}

static void spill(unsigned spill_index, pco_func *func, pco_ra_ctx *ctx)
{
   unsigned chans = 1;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val == spill_index)
            chans = pco_ref_get_chans(*pdest);
      }
   }

   /* A vector takes as many dwords as it has channels. */
   unsigned spill_offset = ctx->spilled_temps;
   ctx->spilled_temps += chans;

   /* Spilling another value later can add code between an instruction and
    * the spill code added for it here, so r2 to r4 only hold values within
    * one piece of spill code. The spilled value is stored from and loaded
    * into a new SSA, live only between the instruction and its spill code.
    */
   pco_foreach_instr_in_func_safe (instr, func) {
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));

      /* A component of a spilled vector is loaded alone into the component's
       * destination: reloading the vector for it would keep the vector live
       * as long as the component, which register allocation coalesces with
       * it.
       */
      if (chans > 1 && instr->op == PCO_OP_COMP &&
          pco_ref_is_ssa(instr->src[0]) && instr->src[0].val == spill_index) {
         unsigned chan = pco_ref_get_imm(instr->src[1]);

         pco_movi32(&b, ctx->spill_data, pco_ref_imm32(spill_offset + chan));
         pco_imadd64(&b,
                     ctx->spill_addr_comps[0],
                     ctx->spill_addr_comps[1],
                     ctx->spill_data,
                     pco_4,
                     ctx->spill_inst_addr_comps[0],
                     ctx->spill_inst_addr_comps[1],
                     pco_ref_null());
         pco_ld(&b,
                instr->dest[0],
                pco_ref_drc(PCO_DRC_0),
                pco_ref_imm8(1),
                ctx->spill_addr,
                .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_NORMAL);
         pco_wdf(&b, pco_ref_drc(PCO_DRC_0));

         pco_instr_delete(instr);
         continue;
      }

      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val != spill_index)
            continue;

         pco_ref data = pco_ref_new_ssa_clone(func, *pdest);
         pdest->val = data.val;

         pco_instr *next_instr = pco_next_instr(instr);
         if (next_instr && next_instr->op == PCO_OP_WDF)
            b.cursor = pco_cursor_after_instr(next_instr);
         else
            b.cursor = pco_cursor_after_instr(instr);

         /* A vector is stored a channel at a time, through r4. */
         for (unsigned c = 0; c < chans; c++) {
            pco_ref chan = data;

            if (chans > 1) {
               chan = pco_ref_new_ssa32(func);
               pco_comp(&b, chan, data, pco_ref_val16(c));
            }

            pco_movi32(&b, ctx->spill_data, pco_ref_imm32(spill_offset + c));
            pco_imadd64(&b,
                        ctx->spill_addr_comps[0],
                        ctx->spill_addr_comps[1],
                        ctx->spill_data,
                        pco_4,
                        ctx->spill_inst_addr_comps[0],
                        ctx->spill_inst_addr_comps[1],
                        pco_ref_null());

            pco_mbyp(&b, ctx->spill_data, chan);

            pco_st32(&b,
                     ctx->spill_data,
                     pco_ref_drc(PCO_DRC_0),
                     pco_ref_imm8(1),
                     ctx->spill_addr_data,
                     pco_ref_null(),
                     .mcu_cache_mode_st = PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH);

            pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
         }

         break;
      }

      b.cursor = pco_cursor_before_instr(instr);
      pco_ref data = pco_ref_null();
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val != spill_index)
            continue;

         if (pco_ref_is_null(data)) {
            data = pco_ref_new_ssa_clone(func, *psrc);

            /* A vector is loaded a channel at a time too, as a burst would
             * need its address aligned, and built from the channels.
             */
            pco_ref *chan_refs = ralloc_array(NULL, pco_ref, chans);

            for (unsigned c = 0; c < chans; c++) {
               pco_ref chan = chans > 1 ? pco_ref_new_ssa32(func) : data;

               pco_movi32(&b, ctx->spill_data, pco_ref_imm32(spill_offset + c));
               pco_imadd64(&b,
                           ctx->spill_addr_comps[0],
                           ctx->spill_addr_comps[1],
                           ctx->spill_data,
                           pco_4,
                           ctx->spill_inst_addr_comps[0],
                           ctx->spill_inst_addr_comps[1],
                           pco_ref_null());

               pco_ld(&b,
                      chan,
                      pco_ref_drc(PCO_DRC_0),
                      pco_ref_imm8(1),
                      ctx->spill_addr,
                      .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_NORMAL);

               pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
               chan_refs[c] = chan;
            }

            if (chans > 1)
               pco_vec(&b, data, chans, chan_refs);

            ralloc_free(chan_refs);
         }

         /* Keep the modifiers of the source. */
         psrc->val = data.val;
      }
   }

   /* Keep the SSA numbers: those from spill_start_num_ssas on are the SSAs
    * added by spill().
    */
   pco_index(func->parent_shader, true);
}

/**
 * \brief Checks whether a function has DITR/DITRP instructions.
 *
 * \param[in] func PCO function.
 * \return True if the function has DITR/DITRP instructions.
 */
static bool func_has_ditr(pco_func *func)
{
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP)
         return true;
   }

   return false;
}

/**
 * \brief Checks whether a function has loads or samples whose waits
 *        pco_schedule_waits() places.
 *
 * \param[in] func PCO function.
 * \return True if it has.
 */
static bool func_has_deferred_waits(pco_func *func)
{
   if (PCO_DEBUG(EAGER_WDF))
      return false;

   pco_foreach_instr_in_func (instr, func) {
      if (pco_instr_wait_deferrable(instr))
         return true;
   }

   return false;
}

/**
 * \brief Returns the interference graph node of an SSA or vreg reference.
 *
 * \param[in] ref SSA or vreg reference.
 * \param[in] overrides Vector overrides.
 * \param[in] num_ssas Number of SSA variables.
 * \return The node.
 */
static unsigned ra_node(pco_ref ref,
                        struct hash_table_u64 *overrides,
                        unsigned num_ssas)
{
   if (pco_ref_is_vreg(ref))
      return ref.val + num_ssas;

   struct vec_override *override =
      _mesa_hash_table_u64_search(overrides, ref.val);

   return override ? override->ref.val : ref.val;
}

/**
 * \brief Makes the destination of each DITR/DITRP interfere with the
 *        registers that the instructions since the previous one access.
 *
 * Legalizing puts a fence before an iteration whose destination overlaps one
 * of those registers.
 *
 * \param[in] func PCO function.
 * \param[in,out] ra_graph Interference graph.
 * \param[in] overrides Vector overrides.
 * \param[in] num_ssas Number of SSA variables.
 * \param[in] num_vars Number of nodes.
 */
static void separate_ditr_dests(pco_func *func,
                                struct ra_graph *ra_graph,
                                struct hash_table_u64 *overrides,
                                unsigned num_ssas,
                                unsigned num_vars)
{
   BITSET_WORD *accessed = rzalloc_array_size(NULL,
                                              sizeof(*accessed),
                                              BITSET_WORDS(num_vars));

   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP) {
         if (pco_ref_is_ssa(instr->dest[0])) {
            unsigned dest = ra_node(instr->dest[0], overrides, num_ssas);

            unsigned node;
            BITSET_FOREACH_SET (node, accessed, num_vars) {
               ra_add_node_interference(ra_graph, dest, node);
            }
         }

         /* Legalizing always puts a fence after an iteration. */
         memset(accessed, 0, BITSET_BYTES(num_vars));
         continue;
      }

      pco_foreach_instr_dest_ssa (pdest, instr) {
         BITSET_SET(accessed, ra_node(*pdest, overrides, num_ssas));
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         BITSET_SET(accessed, ra_node(*psrc, overrides, num_ssas));
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         BITSET_SET(accessed, ra_node(*pdest, overrides, num_ssas));
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         BITSET_SET(accessed, ra_node(*psrc, overrides, num_ssas));
      }
   }

   ralloc_free(accessed);
}

/**
 * \brief Performs register allocation on a function.
 *
 * \param[in,out] func PCO shader.
 * \param[in,out] ctx Register allocation context.
 * \return True if registers were allocated.
 */
static bool pco_ra_func(pco_func *func, pco_ra_ctx *ctx)
{
   /* TODO: support multiple functions and calls. */
   assert(func->type == PCO_FUNC_TYPE_ENTRYPOINT ||
          func->type == PCO_FUNC_TYPE_PREAMBLE);

   /* TODO: loop lifetime extension.
    * TODO: track successors/predecessors.
    */

   unsigned num_rsvd_vtxins = func->parent_shader->data.common.vtxins;
   unsigned num_ssas = func->next_ssa;
   unsigned num_vregs = func->next_vreg;
   unsigned num_vars = num_ssas + num_vregs + num_rsvd_vtxins;

   /* Collect used bit sizes. */
   uint8_t used_bits = 0;
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         used_bits |= (1 << pdest->bits);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      used_bits |= (1 << PCO_BITS_32);
   }

   /* No registers to allocate. */
   if (!used_bits) {
      ctx->state = PCO_RA_CTX_STATE_DONE;
      return false;
   }

   /* 64-bit vars should've been lowered by now. */
   assert(!(used_bits & (1 << PCO_BITS_64)));

   /* TODO: support multiple bit sizes. */
   bool only_32bit = used_bits == (1 << PCO_BITS_32);
   assert(only_32bit);

   struct ra_regs *ra_regs =
      ra_alloc_reg_set(func,
                       ctx->allocable_temps + ctx->allocable_vtxins,
                       !only_32bit);

   BITSET_WORD *comps =
      rzalloc_array_size(ra_regs, sizeof(*comps), BITSET_WORDS(num_ssas));

   pco_instr **comp_of =
      rzalloc_array_size(ra_regs, sizeof(*comp_of), num_ssas);
   BITSET_WORD *vec_srcs =
      rzalloc_array_size(ra_regs, sizeof(*vec_srcs), BITSET_WORDS(num_ssas));

   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_COMP) {
         comp_of[instr->dest[0].val] = instr;
      } else if (instr->op == PCO_OP_VEC) {
         pco_foreach_instr_src_ssa (psrc, instr)
            BITSET_SET(vec_srcs, psrc->val);
      }
   }

   /* Overrides for vector coalescing. */
   struct hash_table_u64 *overrides = _mesa_hash_table_u64_create(ra_regs);
   ctx->aliased_subvecs = false;
   pco_foreach_instr_in_func_rev (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

      /* Can't override vec ssa sources if they're referenced more than once. */
      if (vec_has_repeated_ssas(instr))
         continue;

      pco_ref dest = instr->dest[0];
      unsigned offset = 0;

      struct vec_override *src_override =
         _mesa_hash_table_u64_search(overrides, dest.val);

      /* A vec of consecutive channels of one vector takes them in place; the
       * comps of its sources are pointed at the same registers below.
       */
      pco_ref vector;
      if (ctx->alias_subvecs && !src_override &&
          vec_is_subvector(instr, comp_of, vec_srcs, &vector, &offset)) {
         struct vec_override *dest_override =
            rzalloc_size(overrides, sizeof(*dest_override));
         dest_override->ref = vector;
         dest_override->offset = offset;

         _mesa_hash_table_u64_insert(overrides, dest.val, dest_override);
         ctx->aliased_subvecs = true;
         continue;
      }

      if (src_override) {
         dest = src_override->ref;
         offset += src_override->offset;
      }

      pco_foreach_instr_src (psrc, instr) {
         /* TODO: skip if vector producer is used by multiple things in a way
          * that doesn't allow coalescing. */
         /* TODO: can NIR scalarise things so that the only remaining vectors
          * can be used in this way? */

         if (pco_ref_is_ssa(*psrc)) {
            /* Make sure this hasn't already been overridden somewhere else! */
#if 1
            if (_mesa_hash_table_u64_search(overrides, psrc->val)) {
               BITSET_SET(comps, psrc->val);
               offset += pco_ref_get_chans(*psrc);
               continue;
            }
#else
            assert(!_mesa_hash_table_u64_search(overrides, psrc->val));
#endif

            struct vec_override *src_override =
               rzalloc_size(overrides, sizeof(*src_override));
            src_override->ref = dest;
            src_override->offset = offset;

            _mesa_hash_table_u64_insert(overrides, psrc->val, src_override);
         }

         offset += pco_ref_get_chans(*psrc);
      }
   }

   /* Overrides for vector component uses. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src = instr->src[0];
      unsigned offset = pco_ref_get_imm(instr->src[1]);

      if (!pco_ref_is_ssa(dest))
         continue;

      BITSET_SET(comps, dest.val);

      assert(pco_ref_is_ssa(src));
      assert(pco_ref_is_ssa(dest));

      struct vec_override *vec_override =
         _mesa_hash_table_u64_search(overrides, src.val);

      if (vec_override) {
         src = vec_override->ref;
         offset += vec_override->offset;
      }

      struct vec_override *src_override =
         rzalloc_size(overrides, sizeof(*src_override));
      src_override->ref = src;
      src_override->offset = offset;
      _mesa_hash_table_u64_insert(overrides, dest.val, src_override);
   }

   /* A vec that took the registers of a vec which took another one's holds a
    * chain of overrides, and the vecs are walked in reverse, so the aliased
    * vec may be made an alias only after the overrides that point at it. Resolve
    * them here: the passes below, the interference graph and the emission take
    * an override's reference and offset as the registers a value ends up in,
    * and a vec that is itself overridden has none.
    */
   hash_table_u64_foreach (overrides, entry) {
      struct vec_override *override = entry.data;

      override->ref =
         pco_resolve_vec_override(override->ref, &override->offset, overrides);
   }

   /* Allocate classes. */
   struct hash_table_u64 *ra_classes = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         unsigned chans = pco_ref_get_chans(*pdest);
         /* TODO: bitset instead of search? */
         if (_mesa_hash_table_u64_search(ra_classes, chans))
            continue;

         /* Skip if collated. */
         if (_mesa_hash_table_u64_search(overrides, pdest->val))
            continue;

         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, chans);
         _mesa_hash_table_u64_insert(ra_classes, chans, ra_class);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      if (!_mesa_hash_table_u64_search(ra_classes, 1)) {
         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, 1);
         _mesa_hash_table_u64_insert(ra_classes, 1, ra_class);
      }
   }

   /* Assign registers to classes. */
   hash_table_u64_foreach (ra_classes, entry) {
      const unsigned stride = entry.key;
      struct ra_class *ra_class = entry.data;

      for (unsigned t = 0; t < ctx->allocable_temps - (stride - 1); ++t)
         ra_class_add_reg(ra_class, t);

      for (unsigned t = ctx->allocable_temps;
           t < ctx->allocable_temps + ctx->allocable_vtxins - (stride - 1);
           ++t)
         ra_class_add_reg(ra_class, t);
   }

   ra_set_finalize(ra_regs, NULL);

   struct ra_graph *ra_graph = ra_alloc_interference_graph(ra_regs, num_vars);
   ralloc_steal(ra_regs, ra_graph);

   /* Allocate and calculate live ranges. */
   struct live_range *live_ranges =
      rzalloc_array_size(ra_regs, sizeof(*live_ranges), num_vars);
   unsigned *node_chans =
      rzalloc_array_size(ra_regs, sizeof(*node_chans), num_vars);

   for (unsigned u = 0; u < num_vars; ++u) {
      live_ranges[u].start = ~0U;
      live_ranges[u].issue = ~0U;
   }

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_ref dest = *pdest;
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, dest.val);

         if (override)
            dest = override->ref;

         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         if (override)
            continue;

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);

         ra_set_node_class(ra_graph, dest.val, ra_class);
         node_chans[dest.val] = chans;
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         pco_ref src = *psrc;
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, src.val);

         if (override)
            src = override->ref;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         pco_ref dest = *pdest;

         /* Place vregs after ssa vars. */
         dest.val += num_ssas;

         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);

         ra_set_node_class(ra_graph, dest.val, ra_class);
         node_chans[dest.val] = chans;
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         pco_ref src = *psrc;

         /* Place vregs after ssa vars. */
         src.val += num_ssas;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      /* Ensure that vertex input registers with pre-initialised data are not
       * clobbered too early.
       */
      if (ctx->allocable_vtxins > 0) {
         pco_foreach_instr_src_vtxin_reg (psrc, instr) {
            pco_ref src = *psrc;
            unsigned chans = pco_ref_get_chans(src);
            /* Place vtxin regs after ssa vars and vregs. */
            src.val += num_ssas + num_vregs;

            for (unsigned chan = 0; chan < chans; chan++) {
               live_ranges[src.val + chan].end =
                  MAX2(live_ranges[src.val + chan].end, instr->index);
               live_ranges[src.val + chan].start = 0;

               ra_set_node_reg(ra_graph,
                               src.val + chan,
                               psrc->val + chan + ctx->allocable_temps);
            }
         }
      }
   }

   /* The instructions that use the result of each comp. */
   struct util_dynarray **comp_users =
      rzalloc_array_size(ra_regs, sizeof(*comp_users), num_ssas);

   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      comp_users[instr->dest[0].val] = rzalloc(ra_regs, struct util_dynarray);
      util_dynarray_init(comp_users[instr->dest[0].val], ra_regs);
   }

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         struct util_dynarray *users = comp_users[psrc->val];
         if (!users)
            continue;

         /* Several sources can use the same result. */
         if (util_dynarray_num_elements(users, pco_instr *) &&
             *util_dynarray_last_ptr(users, pco_instr *) == instr) {
            continue;
         }

         util_dynarray_append(users, instr);
      }
   }

   /* Extend lifetimes of non-overriden vecs that have comp instructions. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src_vec = instr->src[0];

      if (!pco_ref_is_ssa(dest))
         continue;

      struct vec_override *vec_override =
         _mesa_hash_table_u64_search(overrides, src_vec.val);

      /* Already taken care of. */
      if (vec_override) {
         assert(live_ranges[src_vec.val].start == ~0U &&
                live_ranges[src_vec.val].end == 0);
         continue;
      }

      pco_extend_live_range(src_vec,
                            instr,
                            comp_users[dest.val],
                            overrides,
                            live_ranges);
   }

   if (ctx->keep_in_flight_srcs)
      extend_in_flight_srcs(func, overrides, num_ssas, num_vregs, live_ranges);

   /* Extend lifetimes of vars in loops. */
   pco_foreach_loop_in_func (loop, func) {
      pco_block *prologue_block =
         pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));

      pco_block *epilogue_block =
         pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));

      unsigned loop_start_index = pco_first_instr(prologue_block)->index;
      unsigned loop_end_index = pco_last_instr(epilogue_block)->index;

      /* If a var is defined before a loop and stops being used during it,
       * extend its lifetime to the end of the loop.
       */

      for (unsigned var = 0; var < num_vars; ++var) {
         if (live_ranges[var].start < loop_start_index &&
             live_ranges[var].end > loop_start_index) {
            /* The next iteration reads it again. */
            live_ranges[var].issue = ~0U;

            if (live_ranges[var].end < loop_end_index)
               live_ranges[var].end = loop_end_index;
         }
      }
   }

   /* If there are instructions left with any unused dests that aren't/couldn't
    * be DCEd (e.g. because of side effects), ensure their range ends are setup
    * to avoid missing overlaps and clobbering regs. An empty range would
    * overlap nothing, not even the other dests of the same instruction, which
    * are written at the same time.
    */
   for (unsigned var = 0; var < num_vars; ++var)
      if (live_ranges[var].start != ~0U && live_ranges[var].end == 0)
         live_ranges[var].end = live_ranges[var].start + 1;

   /* Build interference graph from overlapping live ranges: walking the vars
    * in order of their starts, each interferes with the vars still live where
    * it starts that start before it ends.
    */
   struct live_var *live_vars =
      rzalloc_array_size(ra_regs, sizeof(*live_vars), num_vars);
   unsigned num_live_vars = 0;

   for (unsigned var = 0; var < num_vars; ++var) {
      if (live_ranges[var].start == ~0U)
         continue;

      live_vars[num_live_vars++] = (struct live_var){
         .var = var,
         .start = live_ranges[var].start,
         .end = live_ranges[var].end,
         .issue = live_ranges[var].issue,
      };
   }

   qsort(live_vars, num_live_vars, sizeof(*live_vars), cmp_live_var_start);

   unsigned *active =
      rzalloc_array_size(ra_regs, sizeof(*active), num_live_vars);
   unsigned num_active = 0;

   for (unsigned u = 0; u < num_live_vars; ++u) {
      const struct live_var *live_var = &live_vars[u];
      unsigned num_still_active = 0;

      for (unsigned a = 0; a < num_active; ++a) {
         const struct live_var *active_var = &live_vars[active[a]];

         /* Ended before this one starts. */
         if (active_var->end <= live_var->start)
            continue;

         active[num_still_active++] = active[a];

         /* If the live ranges overlap, the register nodes interfere, except
          * for the destinations of a load or sample and a source that is kept
          * only for its flight: the hardware has read the source before it
          * writes them.
          */
         if (active_var->start < live_var->end &&
             active_var->issue != live_var->start) {
            ra_add_node_interference(ra_graph, active_var->var, live_var->var);
         }
      }

      num_active = num_still_active;

      if (live_var->end > live_var->start)
         active[num_active++] = u;
   }

   pco_foreach_instr_in_func_rev (vec, func) {
      if (vec->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, vec) {
         ra_add_node_interference(ra_graph, vec->dest[0].val, psrc->val);
      }
   }

   /* Make srcs and dests interfere for instructions with repeat > 1. */
   pco_foreach_instr_in_func_rev (instr, func) {
      if (!pco_instr_has_rpt(instr))
         continue;

      if (pco_instr_get_rpt(instr) < 2)
         continue;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            ra_add_node_interference(ra_graph, pdest->val, psrc->val);
         }
      }
   }

   if (ctx->separate_ditr_dests)
      separate_ditr_dests(func, ra_graph, overrides, num_ssas, num_vars);

   bool allocated = ra_allocate(ra_graph);

   if (ctx->measure_temps) {
      for (unsigned u = 0; allocated && u < num_vars; ++u) {
         if (!node_chans[u])
            continue;

         unsigned end = ra_get_node_reg(ra_graph, u) + node_chans[u];
         if (end <= ctx->allocable_temps)
            ctx->measured_temps = MAX2(ctx->measured_temps, end);
      }

      ralloc_free(ra_regs);
      return false;
   }

   /* Forced spilling spills one temp from the maximum temp count, then
    * allocates as usual. Shaders without spill memory, such as the internal
    * ones, are left alone.
    */
   bool force_spill = PCO_DEBUG(RA_FORCE_SPILL) &&
                      func->type != PCO_FUNC_TYPE_PREAMBLE &&
                      func->parent_shader->data.common.spill_info.count > 0 &&
                      ctx->state < PCO_RA_CTX_STATE_SPILLING;

   /* Allocate as before where keeping the destinations or the sources in
    * flight apart does not fit.
    */
   if ((ctx->separate_ditr_dests || ctx->keep_in_flight_srcs) && !allocated) {
      ralloc_free(ra_regs);
      return false;
   }

   if (ctx->state == PCO_RA_CTX_STATE_OPTIMAL && (!allocated || force_spill)) {
      ralloc_free(ra_regs);
      return false;
   }
   if (!allocated || force_spill) {
      /* The spill code takes the address from the instance of the entrypoint. */
      assert(func->type != PCO_FUNC_TYPE_PREAMBLE);

      if (ctx->state < PCO_RA_CTX_STATE_SPILLING && !ctx->temp_alloc_offset) {
         ctx->spill_inst_addr_comps[0] = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
         ctx->spill_inst_addr_comps[1] = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);

         ctx->spill_addr_comps[0] = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
         ctx->spill_addr_comps[1] = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);

         ctx->spill_data = pco_ref_hwreg(4, PCO_REG_CLASS_TEMP);

         ctx->spill_addr = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 2);
         ctx->spill_addr_data = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 3);

         ctx->allocable_temps -= 5;
         ctx->temp_alloc_offset = 5;

         setup_spill_base(func->parent_shader, ctx->spill_inst_addr_comps);
         ctx->spill_start_num_ssas = num_ssas;
         ctx->state = PCO_RA_CTX_STATE_SPILLING;
      }

      /* Vectors are spillable too, where they are not coalesced into
       * another: they are what is left where only vectors are live.
       */
      unsigned *uses = rzalloc_array_size(ra_regs, sizeof(*uses), num_ssas);
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (pco_ref_get_chans(*psrc) > 1 &&
                _mesa_hash_table_u64_search(overrides, psrc->val))
               continue;

            ++uses[psrc->val];
         }
      }

      /* Spilling the SSAs that the spill code loads into or stores from would
       * not lower the register pressure, and spill code added into a store
       * would overwrite its address.
       */
      for (unsigned u = 0; u < ctx->spill_start_num_ssas; ++u)
         ra_set_node_spill_cost(ra_graph, u, (float)uses[u]);

      /* Each round rebuilds the interference graph, so once a shader needs
       * many spills, a round spills several of the best nodes: an eighth of
       * those spilled so far, up to 32.
       */
      unsigned spill_nodes[32];
      unsigned batch = ra_get_best_spill_nodes(
         ra_graph,
         CLAMP(ctx->spilled_temps / 8, 1, ARRAY_SIZE(spill_nodes)),
         spill_nodes);
      if (!batch && allocated) {
         ralloc_free(ra_regs);
         return false;
      }

      if (!batch) {
         fprintf(stderr, "FATAL: Failed to get best spill node.\n");
         abort();
      }

      for (unsigned i = 0; i < batch; i++)
         spill(spill_nodes[i], func, ctx);

      ralloc_free(ra_regs);
      return false;
   }

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf("RA live ranges:\n");
      for (unsigned u = 0; u < num_vars; ++u)
         printf("  %c%u: %u, %u\n",
                u >= num_ssas ? '$' : '%',
                u >= num_ssas ? u - num_ssas : u,
                live_ranges[u].start,
                live_ranges[u].end);

      if (_mesa_hash_table_u64_num_entries(overrides)) {
         printf("RA overrides:\n");
         hash_table_u64_foreach (overrides, entry) {
            struct vec_override *override = entry.data;
            printf("  %%%" PRIu64 ": ref = ", entry.key);
            pco_print_ref(func->parent_shader, override->ref);
            printf(", offset = %u\n", override->offset);
         }
         printf("\n");
      }
   }

   /* Replace vars with allocated registers. */
   unsigned temps = 0;
   unsigned vtxins = 0;
   unsigned interns = 0;
   pco_foreach_instr_in_func_safe (instr, func) {
#if 1
      if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA))
         pco_print_shader(func->parent_shader, stdout, "ra debug");
#endif

      /* Insert movs for scalar components of super vecs. */
      if (instr->op == PCO_OP_VEC) {
         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));

         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, instr->dest[0].val);

         unsigned offset = override ? override->offset : 0;

         unsigned temp_dest_base =
            override ? ra_get_node_reg(ra_graph, override->ref.val)
                     : ra_get_node_reg(ra_graph, instr->dest[0].val);

         struct util_dynarray copies = UTIL_DYNARRAY_INIT;

         unsigned highest_temp = 0;
         unsigned lowest_temp = ~0;

         enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_ssa(*psrc) ||
                !_mesa_hash_table_u64_search(overrides, psrc->val) ||
                BITSET_TEST(comps, psrc->val)) {
               unsigned chans = pco_ref_get_chans(*psrc);

               unsigned temp_src_base = ~0U;
               if (pco_ref_is_ssa(*psrc)) {
                  temp_src_base = ra_get_node_reg(ra_graph, psrc->val);

                  struct vec_override *src_override =
                     _mesa_hash_table_u64_search(overrides, psrc->val);
                  if (src_override) {
                     temp_src_base =
                        ra_get_node_reg(ra_graph, src_override->ref.val);
                     temp_src_base += src_override->offset;
                  }
               } else if (pco_ref_is_vreg(*psrc)) {
                  temp_src_base =
                     ra_get_node_reg(ra_graph, psrc->val + num_ssas);
               }

               for (unsigned u = 0; u < chans; ++u) {
                  pco_ref dest;
                  if (temp_dest_base + offset >= ctx->allocable_temps) {
                     dest = pco_ref_hwreg(temp_dest_base + offset -
                                             ctx->allocable_temps,
                                          PCO_REG_CLASS_VTXIN);
                  } else {
                     dest = pco_ref_hwreg(temp_dest_base + offset +
                                             ctx->temp_alloc_offset,
                                          PCO_REG_CLASS_TEMP);
                  }

                  dest = pco_ref_offset(dest, u);

                  pco_ref src;
                  if (pco_ref_is_ssa(*psrc) || pco_ref_is_vreg(*psrc)) {
                     if (temp_src_base >= ctx->allocable_temps) {
                        src =
                           pco_ref_hwreg(temp_src_base - ctx->allocable_temps,
                                         PCO_REG_CLASS_VTXIN);
                     } else {
                        src =
                           pco_ref_hwreg(temp_src_base + ctx->temp_alloc_offset,
                                         PCO_REG_CLASS_TEMP);
                     }
                  } else {
                     src = pco_ref_chans(*psrc, 1);
                  }

                  src = pco_ref_offset(src, u);

                  pco_ref_xfer_mods(&src, psrc, false);

                  /* if (!pco_refs_are_equal(src, dest, true)) */ {
                     highest_temp =
                        MAX3(highest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : highest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : highest_temp);

                     lowest_temp =
                        MIN3(lowest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : lowest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : lowest_temp);
                     pco_copy copy = {
                        .src = src,
                        .dest = dest,
                        .s1 = pco_ref_is_reg(src) &&
                              pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC,
                     };

                     /*
                     if (pco_ref_is_reg(src) &&
                         pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC) {
                        pco_movs1(&b, dest, src, .exec_cnd = exec_cnd);
                     } else {
                        pco_mbyp(&b, dest, src, .exec_cnd = exec_cnd);
                     }
                     */

                     util_dynarray_append(&copies, copy);
                  }
               }

               temps = MAX2(temps,
                            temp_dest_base + offset + chans +
                               ctx->temp_alloc_offset);
            }

            offset += pco_ref_get_chans(*psrc);
         }

         /* Emit copies. */
         emit_copies(&b, &copies, exec_cnd, highest_temp, lowest_temp);

         util_dynarray_fini(&copies);

         pco_instr_delete(instr);
         continue;
      } else if (instr->op == PCO_OP_COMP) {
         if (pco_ref_is_ssa(instr->dest[0])) {
            pco_instr_delete(instr);
            continue;
         }
      }

      bool var_copy =
         instr->op == PCO_OP_MBYP &&
         (pco_ref_is_ssa(instr->src[0]) || pco_ref_is_vreg(instr->src[0]));

      pco_foreach_instr_dest_ssa (pdest, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, pdest->val);

         unsigned val = ra_get_node_reg(ra_graph, pdest->val);
         unsigned dest_temps = val + pco_ref_get_chans(*pdest);
         if (override) {
            val = ra_get_node_reg(ra_graph, override->ref.val);
            dest_temps = val + pco_ref_get_chans(override->ref);
            val += override->offset;
         }

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, psrc->val);

         unsigned val =
            override
               ? ra_get_node_reg(ra_graph, override->ref.val) + override->offset
               : ra_get_node_reg(ra_graph, psrc->val);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         unsigned val = ra_get_node_reg(ra_graph, pdest->val + num_ssas);
         unsigned dest_temps = val + 1;

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         unsigned val = ra_get_node_reg(ra_graph, psrc->val + num_ssas);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      /* Drop no-ops. */
      if (var_copy &&
          pco_refs_are_equal(instr->src[0], instr->dest[0], true)) {
         pco_instr_delete(instr);
      }
   }

   ralloc_free(ra_regs);

   func->temps = temps;
   func->vtxins = vtxins;

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf(
         "RA allocated %u (%s) temps, %u vtxins, %u interns from %u SSA vars, %u vregs.\n",
         temps,
         (ctx->state == PCO_RA_CTX_STATE_OPTIMAL ? "opt" : "max"),
         vtxins,
         interns,
         num_ssas,
         num_vregs);
   }

   ctx->state = PCO_RA_CTX_STATE_DONE;
   return true;
}

/**
 * \brief Register allocation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_ra(pco_shader *shader)
{
   assert(!shader->is_grouped);

   /* Instruction indices need to be ordered for live ranges. */
   pco_index(shader, false);

   unsigned max_temps = rogue_get_temps(shader->ctx->dev_info);
   unsigned opt_temps = rogue_get_optimal_temps(shader->ctx->dev_info);
   bool alloc_max = PCO_DEBUG(RA_SKIP_OPT);

   /* If any vertex input registers are already used, round up to the nearest
    * multiple of 4 as vertex input registers are allocated in blocks of 4.
    *
    * This number is used by default as the maximum safe number of vertex input
    * registers that can be used is not currently known.
    */
   unsigned hw_vtxins = ALIGN_POT(shader->data.common.vtxins,
                                  ROGUE_USRM_GRANULARITY_IN_REGISTERS);

   if (shader->stage != MESA_SHADER_FRAGMENT && !shader->is_internal) {
      if (PCO_DEBUG(ALLOC_EXTRA_VTXINS)) {
         hw_vtxins = MAX2(hw_vtxins, rogue_get_vtxins());
      }
   }

   /* FIXME: Temporarily disable vtxin allocation due to vec handling bug. */
   hw_vtxins = 0;

   /* TODO: different number of temps available if preamble/phase change. */
   /* TODO: different number of temps available if barriers are in use. */
   /* TODO: support for internal registers. */
   pco_ra_ctx ctx = {
      .allocable_vtxins = hw_vtxins,
      .allocable_interns = 0,
   };

   if (shader->stage == MESA_SHADER_COMPUTE) {
      unsigned wg_size = shader->data.cs.workgroup_size[0] *
                         shader->data.cs.workgroup_size[1] *
                         shader->data.cs.workgroup_size[2];
      max_temps = rogue_max_wg_temps(shader->ctx->dev_info,
                                     max_temps,
                                     wg_size,
                                     shader->data.common.uses.barriers);
      if (max_temps <= opt_temps)
         alloc_max |= true;
   }

   bool progress = false;

   /* Perform register allocation for each function. */
   pco_foreach_func_in_shader (func, shader) {

      ctx.state = PCO_RA_CTX_STATE_OPTIMAL;
      ctx.allocable_temps = opt_temps;
      ctx.separate_ditr_dests = false;
      ctx.keep_in_flight_srcs = false;
      ctx.alias_subvecs = true;
      if (alloc_max) {
         ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         ctx.allocable_temps = max_temps;
      }
      progress |= preproc_vecs(func);

      /* Keeping each iteration's destination apart from the registers used
       * since the previous iteration saves the fence that legalizing would put
       * before it, and keeping the sources of loads and samples until their
       * wait lets the next ones be issued before it, but both can take more
       * temps. Fewer instances fit with every block of the unified store that
       * the temps take, so keep them apart only within the blocks that
       * allocating as before takes.
       */
      unsigned full_temps = ctx.allocable_temps;
      bool has_ditr = func_has_ditr(func);
      bool has_deferred_waits = func_has_deferred_waits(func);
      if (!PCO_DEBUG(RA_FORCE_SPILL) && (has_ditr || has_deferred_waits)) {
         ctx.measure_temps = true;
         ctx.measured_temps = 0;
         pco_ra_func(func, &ctx);

         if (ctx.state == PCO_RA_CTX_STATE_OPTIMAL && !ctx.measured_temps) {
            ctx.allocable_temps = max_temps;
            ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
            pco_ra_func(func, &ctx);
         }

         ctx.measure_temps = false;

         if (ctx.measured_temps) {
            full_temps = ctx.allocable_temps;
            ctx.separate_ditr_dests = has_ditr;
            ctx.keep_in_flight_srcs = has_deferred_waits;
            ctx.allocable_temps =
               MIN2(ALIGN_POT(ctx.measured_temps,
                              ROGUE_USRM_GRANULARITY_IN_REGISTERS),
                    full_temps);
         }
      }

      while (ctx.state != PCO_RA_CTX_STATE_DONE) {
         progress |= pco_ra_func(func, &ctx);
         if (ctx.state != PCO_RA_CTX_STATE_DONE && ctx.keep_in_flight_srcs &&
             ctx.aliased_subvecs) {
            /* A vec in the registers of its vector keeps all of the vector
             * live until the wait, where a copy of the channels may fit.
             */
            ctx.alias_subvecs = false;
         } else if (ctx.state != PCO_RA_CTX_STATE_DONE &&
                    ctx.keep_in_flight_srcs) {
            ctx.keep_in_flight_srcs = false;
            ctx.alias_subvecs = true;
            if (!ctx.separate_ditr_dests)
               ctx.allocable_temps = full_temps;
         } else if (ctx.state != PCO_RA_CTX_STATE_DONE &&
                    ctx.separate_ditr_dests) {
            ctx.separate_ditr_dests = false;
            ctx.allocable_temps = full_temps;
         } else if (ctx.state == PCO_RA_CTX_STATE_OPTIMAL) {
            /* Fallback to maximum temp allocation in case optimal allocation
             * fails
             */
            ctx.allocable_temps = max_temps;
            ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         }
      }
      /* The preamble runs as a task of its own, with its own temps. */
      if (func->type == PCO_FUNC_TYPE_PREAMBLE) {
         shader->data.common.preamble_temps = func->temps;
      } else {
         shader->data.common.temps =
            MAX2(shader->data.common.temps, func->temps);
      }
      shader->data.common.vtxins =
         MAX2(shader->data.common.vtxins, func->vtxins);
   }

   shader->data.common.spilled_temps = ctx.spilled_temps;
   return progress;
}
