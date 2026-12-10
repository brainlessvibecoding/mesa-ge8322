/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_opt.c
 *
 * \brief PCO optimization passes.
 */

#include "pco.h"
#include "pco_builder.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>

/** Source use. */
struct pco_use {
   pco_instr *instr;
   pco_ref *psrc;
};

/** Shared optimization context. */
struct pco_opt_ctx {
   void *mem_ctx;
   struct util_dynarray mods;
};

/**
 * \brief Prepares modifiers and their users for propagation.
 *
 * Instructions with commutative sources may use a modifier in the source which
 * can't have said modifier applied to it, e.g. fadd can have {abs,neg,flr} set
 * in src0, but src1 only supports abs.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_prep_mods(pco_shader *shader,
                                     struct pco_opt_ctx *ctx)
{
   bool progress = false;
   struct util_dynarray **users;

   util_dynarray_init(&ctx->mods, ctx->mem_ctx);

   /* TODO: support for more modifiers/ops. */
   /* TODO: support cases where > 1 modifier can be applied (e.g. .abs.neg),
    * and where modifiers might need to be applied on more than one source.
    */
   pco_foreach_func_in_shader (func, shader) {
      /* The fadd and fmul instructions that use each modifier's result. */
      users = rzalloc_array_size(NULL, sizeof(*users), func->next_ssa);

      pco_foreach_instr_in_func (mod, func) {
         if (mod->op != PCO_OP_FNEG && mod->op != PCO_OP_FABS &&
             mod->op != PCO_OP_FFLR)
            continue;

         if (!pco_ref_is_ssa(mod->dest[0]))
            continue;

         users[mod->dest[0].val] = rzalloc(users, struct util_dynarray);
         util_dynarray_init(users[mod->dest[0].val], users);
      }

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL)
            continue;

         pco_foreach_instr_src_ssa (psrc, instr) {
            struct util_dynarray *mod_users = users[psrc->val];
            if (!mod_users)
               continue;

            /* Both sources can use the same result. */
            if (util_dynarray_num_elements(mod_users, pco_instr *) &&
                *util_dynarray_last_ptr(mod_users, pco_instr *) == instr) {
               continue;
            }

            util_dynarray_append(mod_users, instr);
         }
      }

      pco_foreach_instr_in_func_safe (mod, func) {
         if (mod->op != PCO_OP_FNEG && mod->op != PCO_OP_FABS &&
             mod->op != PCO_OP_FFLR)
            continue;

         struct util_dynarray no_users = { 0 };
         struct util_dynarray *mod_users = pco_ref_is_ssa(mod->dest[0])
                                              ? users[mod->dest[0].val]
                                              : &no_users;

         util_dynarray_foreach (mod_users, pco_instr *, puser) {
            pco_instr *instr = *puser;
            pco_ref *match_src = NULL;
            pco_ref *other_src = NULL;
            pco_foreach_instr_src (psrc, instr) {
               if (!pco_ref_is_ssa(*psrc) || psrc->val != mod->dest[0].val)
                  other_src = psrc;
               else
                  match_src = psrc;
            }

            /* Instruction doesn't use the mod. */
            if (!match_src)
               continue;

            /* Mod used in *both* sources; swapping would do nothing. */
            if (!other_src)
               continue;

            unsigned match_src_index = match_src - instr->src;
            unsigned other_src_index = other_src - instr->src;

            bool match_has_mod = false;
            bool other_has_mod = false;

            switch (mod->op) {
            case PCO_OP_FNEG:
               match_has_mod = pco_instr_src_has_neg(instr, match_src_index);
               other_has_mod = pco_instr_src_has_neg(instr, other_src_index);
               break;

            case PCO_OP_FABS:
               match_has_mod = pco_instr_src_has_abs(instr, match_src_index);
               other_has_mod = pco_instr_src_has_abs(instr, other_src_index);
               break;

            case PCO_OP_FFLR:
               match_has_mod = pco_instr_src_has_flr(instr, match_src_index);
               other_has_mod = pco_instr_src_has_flr(instr, other_src_index);
               break;

            default:
               UNREACHABLE("");
            }

            /* Source can already have the mod set. */
            if (match_has_mod)
               continue;

            /* Other source can't have the mod set either. */
            if (!other_has_mod)
               continue;

            /* Swap the sources. */
            pco_ref tmp = *match_src;
            *match_src = *other_src;
            *other_src = tmp;

            progress = true;
         }

         /* Rewrite the mod op to a mov. */
         pco_ref src = mod->src[0];
         switch (mod->op) {
         case PCO_OP_FNEG:
            src = pco_ref_neg(src);
            break;

         case PCO_OP_FABS:
            src = pco_ref_abs(src);
            break;

         case PCO_OP_FFLR:
            src = pco_ref_flr(src);
            break;

         default:
            UNREACHABLE("");
         }

         pco_builder b = pco_builder_create(func, pco_cursor_before_instr(mod));
         pco_instr *mov = pco_mov(&b,
                                  mod->dest[0],
                                  src,
                                  .exec_cnd = pco_instr_get_exec_cnd(mod));
         util_dynarray_append(&ctx->mods, mov);
         pco_instr_delete(mod);

         progress = true;
      }

      ralloc_free(users);
   }

   return progress;
}

/**
 * \brief Transfers any op mods that have been set.
 *
 * \param[in] to Instruction receiving the op mods.
 * \param[in] from Instruction providing the op mods.
 */
static inline void xfer_set_op_mods(pco_instr *to, const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Transfer set op mods. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod)) {
         assert(pco_instr_has_mod(to, mod));
         pco_instr_set_mod(to, mod, pco_instr_get_mod(from, mod));
      }
   }
}

/**
 * \brief Lowers modifiers to hardware instructions.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_lower_mods(pco_shader *shader,
                                      struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_foreach (&ctx->mods, pco_instr *, pmod) {
      pco_instr *mod = *pmod;

      pco_builder b =
         pco_builder_create(mod->parent_func, pco_cursor_before_instr(mod));

      pco_instr *instr;
      if (mod->src[0].flr)
         instr = pco_fadd(&b, mod->dest[0], mod->src[0], pco_nzero);
      else
         instr = pco_mbyp(&b, mod->dest[0], mod->src[0]);

      /* Propagation may have moved a pixel output register access into the
       * mov, together with its overlap check.
       */
      xfer_set_op_mods(instr, mod);
      pco_instr_delete(mod);

      progress = true;
   }

   return progress;
}

/**
 * \brief Checks whether an instruction accesses pixel output registers in a
 * way that an access to a given one cannot move past.
 *
 * \param[in] instr PCO instruction.
 * \param[in] ref Pixel output register accessed.
 * \param[in] write Whether the access writes it.
 * \param[in] ordered Whether reads keep their order with the writes of all
 *            pixel output registers.
 * \return True if it writes an overlapping register, or reads one and the
 *         access is a write; with ordered, also if it writes any of them and
 *         the access is a read, or reads any of them and the access is a
 *         write.
 */
static inline bool blocks_pixout_access(const pco_instr *instr,
                                        pco_ref ref,
                                        bool write,
                                        bool ordered)
{
   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_reg(*pdest) &&
          pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_PIXOUT &&
          ((ordered && !write) || pco_refs_are_overlapping_regs(*pdest, ref)))
         return true;
   }

   if (!write)
      return false;

   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_reg(*psrc) &&
          pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_PIXOUT &&
          (ordered || pco_refs_are_overlapping_regs(*psrc, ref)))
         return true;
   }

   return false;
}

/**
 * \brief Checks whether a pixel output register access can move from one
 * instruction to another.
 *
 * An access moves only within a block, past no ISP feedback and past no access
 * that could see or overwrite the value at its new place: a read past no write
 * of its register, a write past no access to its register at all. In internal
 * shaders, reads also keep their order with the writes of the other pixel
 * output registers: in the transfer queue's merge of a stencil into a D32S8
 * attachment, a read of po0 moved after the write of po1 returned wrong depths
 * in some runs, which the blend shaders of render passes do not show with the
 * same order.
 *
 * \param[in] first The earlier instruction.
 * \param[in] last The later instruction.
 * \param[in] ref The pixel output register accessed.
 * \param[in] write Whether the access writes it.
 * \return True if the access can move between them.
 */
static inline bool pixout_access_can_move(pco_instr *first,
                                          const pco_instr *last,
                                          pco_ref ref,
                                          bool write)
{
   if (first->parent_block != last->parent_block)
      return false;

   bool ordered = first->parent_func->parent_shader->is_internal;

   pco_foreach_instr_in_func_from (instr, first) {
      if (instr == last)
         return true;

      if (instr->op == PCO_OP_ALPHAF || instr->op == PCO_OP_DEPTHF ||
          blocks_pixout_access(instr, ref, write, ordered))
         return false;
   }

   return false;
}

/**
 * \brief Returns the execution condition of an instruction.
 *
 * \param[in] instr PCO instruction.
 * \return The execution condition.
 */
static inline enum pco_exec_cnd instr_exec_cnd(pco_instr *instr)
{
   if (!pco_instr_has_exec_cnd(instr))
      return PCO_EXEC_CND_E1_ZX;

   return pco_instr_get_exec_cnd(instr);
}

/**
 * \brief Checks whether a virtual register access can move from one
 *        instruction to another.
 *
 * Copy propagation removes the copies that nir_trivialize_registers() adds, so
 * a value stored to a register can be made in another block, or before a load
 * of the register. Moving the store there would write the register on paths
 * that did not, or before its old value is read, and moving a load past a
 * store would read the new value.
 *
 * \param[in] first The earlier instruction.
 * \param[in] last The later instruction.
 * \param[in] ref The virtual register accessed.
 * \param[in] write Whether the access writes it.
 * \return True if the access can move between them.
 */
static inline bool vreg_access_can_move(pco_instr *first,
                                        const pco_instr *last,
                                        pco_ref ref,
                                        bool write)
{
   if (first->parent_block != last->parent_block)
      return false;

   pco_foreach_instr_in_func_from (instr, first) {
      if (instr == last)
         return true;

      pco_foreach_instr_dest_vreg (pdest, instr) {
         if (pdest->val == ref.val)
            return false;
      }

      if (!write)
         continue;

      pco_foreach_instr_src_vreg (psrc, instr) {
         if (psrc->val == ref.val)
            return false;
      }
   }

   return false;
}

/**
 * \brief Checks if an instruction can be back-propagated.
 *
 * \param[in] to Instruction being back-propagated to.
 * \param[in] from Instruction being back-propagated from.
 * \return True if from can be back-propagated.
 */
static inline bool can_back_prop_instr(const pco_instr *to,
                                       const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Ensure any op mods set in from can also be set in to. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod) &&
          !pco_instr_has_mod(to, mod))
         return false;
   }

   return true;
}

/**
 * \brief Checks whether an instruction only saturates the result of another.
 *
 * fsat is translated to an fadd of zero with the saturate op mod, which the
 * float instructions that produce its source can take on themselves.
 *
 * \param[in] use Use of the result.
 * \param[in] instr Instruction producing the result.
 * \return True if the use is a saturating fadd of zero that instr can replace.
 */
static inline bool is_sat_of(const struct pco_use *use, const pco_instr *instr)
{
   if (use->instr->op != PCO_OP_FADD || !pco_instr_get_sat(use->instr))
      return false;

   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
      break;

   default:
      return false;
   }

   const pco_ref *zero = use->psrc == &use->instr->src[0] ? &use->instr->src[1]
                                                          : &use->instr->src[0];

   return pco_ref_is_reg(*zero) && !pco_ref_has_mods_set(*zero) &&
          pco_ref_get_reg_class(*zero) == PCO_REG_CLASS_CONST &&
          pco_ref_get_reg_index(*zero) == 0;
}

/**
 * \brief Tries to back-propagate an instruction.
 *
 * \param[in] uses Global list of uses.
 * \param[in] instr Instruction to try and back-propagate.
 * \return True if back-propagation was successful.
 */
static inline bool try_back_prop_instr(struct pco_use *uses, pco_instr *instr)
{
   pco_ref *pdest_to = &instr->dest[0];
   if (instr->num_dests != 1 || !pco_ref_is_ssa(*pdest_to))
      return false;

   struct pco_use *use = &uses[pdest_to->val];
   if (!use->instr)
      return false;

   /* TODO: allow propagating instructions which can have their dest/op
    * modifiers set to perform the same operations as use source modifiers.
    *
    * Make sure to check in can_back_prop_instr when implementing this.
    * We're fine for now since mov has no settable dest mods.
    */
   if (pco_ref_has_mods_set(*use->psrc))
      return false;

   if (use->instr->op != PCO_OP_MOV && !is_sat_of(use, instr))
      return false;

   if (!can_back_prop_instr(instr, use->instr))
      return false;

   pco_ref *pdest_from = &use->instr->dest[0];

   if (pco_ref_is_idx_reg(*pdest_from))
      return false;

   /* A component is allocated as part of its vector, so it cannot be given a
    * register of its own.
    */
   if (pco_ref_is_vreg(*pdest_from) && instr->op == PCO_OP_COMP)
      return false;

   if (pco_ref_is_vreg(*pdest_from) &&
       (instr_exec_cnd(instr) != instr_exec_cnd(use->instr) ||
        !vreg_access_can_move(instr, use->instr, *pdest_from, true))) {
      return false;
   }

   /* The data of a load in the preamble does not arrive in a shared register
    * given as its destination, so the store of the value stays a move.
    */
   if (pco_ref_is_reg(*pdest_from) &&
       pco_ref_get_reg_class(*pdest_from) == PCO_REG_CLASS_SHARED &&
       pco_op_info[instr->op].dest_intrn_map[0])
      return false;

   if (pco_ref_is_reg(*pdest_from) &&
       pco_ref_get_reg_class(*pdest_from) == PCO_REG_CLASS_PIXOUT) {
      if (!pixout_access_can_move(instr, use->instr, *pdest_from, true))
         return false;

      /* Destinations written through a source slot, as backend instructions
       * have, cannot be pixel output registers.
       */
      if (pco_op_info[instr->op].dest_intrn_map[0])
         return false;

      /* Don't move pixout regs into instructions that already use them. */
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_reg(*psrc) &&
             pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_PIXOUT) {
            return false;
         }
      }
   }

   assert(pco_ref_get_bits(*pdest_from) == pco_ref_get_bits(*pdest_to));
   assert(pco_ref_get_chans(*pdest_from) == pco_ref_get_chans(*pdest_to));
   assert(!pco_ref_has_mods_set(*pdest_from) &&
          !pco_ref_has_mods_set(*pdest_to));

   /* Propagate the destination and the set op mods. */
   /* TODO: types? */
   *pdest_to = *pdest_from;
   xfer_set_op_mods(instr, use->instr);
   pco_instr_delete(use->instr);

   return true;
}

/**
 * \brief Instruction back-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any back-propagations were performed.
 */
static inline bool pco_opt_back_prop(pco_shader *shader)
{
   bool progress = false;
   struct pco_use *uses;
   BITSET_WORD *multi_uses;

   pco_foreach_func_in_shader_rev (func, shader) {
      uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      multi_uses = rzalloc_array_size(uses,
                                      sizeof(*multi_uses),
                                      BITSET_WORDS(func->next_ssa));

      pco_foreach_instr_in_func_safe_rev (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (BITSET_TEST(multi_uses, psrc->val) || uses[psrc->val].instr) {
               BITSET_SET(multi_uses, psrc->val);
               uses[psrc->val].instr = NULL;
               continue;
            }

            uses[psrc->val] = (struct pco_use){
               .instr = instr,
               .psrc = psrc,
            };
         }

         progress |= try_back_prop_instr(uses, instr);
      }

      ralloc_free(uses);
   }

   return progress;
}

/**
 * \brief Returns whether a source of an instruction can take a reference.
 *
 * \param[in] instr PCO instruction.
 * \param[in] src_index Source index.
 * \param[in] ref Reference.
 * \return True if the source can take the reference.
 */
static inline bool
src_can_take(const pco_instr *instr, unsigned src_index, pco_ref ref)
{
   const struct pco_op_info *info = &pco_op_info[instr->op];

   if (!info->src_intrn_map[src_index])
      return false;

   enum pco_io mapped_src = PCO_IO_S0 + info->src_intrn_map[src_index] - 1;
   return ref_src_map_valid(ref, mapped_src, NULL);
}

/**
 * \brief Checks if a source can be forward-propagated.
 *
 * \param[in] to_instr Instruction being forward-propagated to.
 * \param[in] to Source being forward-propagated to.
 * \param[in] from Source being forward-propagated from.
 * \return True if from can be forward-propagated.
 */
static inline bool can_fwd_prop_src(const pco_instr *to_instr,
                                    const pco_ref *to,
                                    const pco_ref *from)
{
   /* Check sizes. */
   if (pco_ref_get_bits(*from) != pco_ref_get_bits(*to))
      return false;

   if (pco_ref_get_chans(*from) != pco_ref_get_chans(*to))
      return false;

   /* See if the modifiers can be propagated. */
   unsigned to_src_index = to - to_instr->src;
   if (pco_ref_has_mods_set(*from)) {
      if (from->oneminus && !pco_instr_src_has_oneminus(to_instr, to_src_index))
         return false;
      if (from->clamp && !pco_instr_src_has_clamp(to_instr, to_src_index))
         return false;
      if (from->flr && !pco_instr_src_has_flr(to_instr, to_src_index))
         return false;
      if (from->abs && !pco_instr_src_has_abs(to_instr, to_src_index))
         return false;
      if (from->neg && !pco_instr_src_has_neg(to_instr, to_src_index))
         return false;
      if (from->elem && !pco_instr_src_has_elem(to_instr, to_src_index))
         return false;
   }

   /* The data and address vectors of memory accesses are read from temporary
    * registers: an address in shared registers faults at 0.
    */
   if (pco_ref_is_reg(*from) &&
       pco_ref_get_reg_class(*from) == PCO_REG_CLASS_SHARED &&
       pco_ref_get_chans(*from) > 1 &&
       (to_instr->op == PCO_OP_LD || to_instr->op == PCO_OP_ST ||
        to_instr->op == PCO_OP_ATOMIC)) {
      return false;
   }

   /* TODO: Also need to consider whether the source can be represented in the
    * propagated instruction.
    *  Or, a legalize pass to insert movs; probably better since
    * feature/arch-agnostic.
    */

   return true;
}

/**
 * \brief Checks whether a register vector can be read through an index
 *        register.
 *
 * \param[in] ref Register vector.
 * \return True if the vector can be read through an index register.
 */
static inline bool reg_vec_is_indexable(pco_ref ref)
{
   if (pco_ref_get_reg_index(ref) > ROGUE_MAX_REG_OFFSET)
      return false;

   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_TEMP:
   case PCO_REG_CLASS_VTXIN:
   case PCO_REG_CLASS_COEFF:
   case PCO_REG_CLASS_SHARED:
   case PCO_REG_CLASS_PIXOUT:
      return true;

   default:
      break;
   }

   return false;
}

/**
 * \brief Checks whether an instruction is a mov from a pixel output register.
 *
 * \param[in] instr PCO instruction.
 * \return True if the instruction reads a pixel output register into a copy.
 */
static inline bool is_pixout_read(const pco_instr *instr)
{
   return instr->op == PCO_OP_MOV && pco_ref_is_reg(instr->src[0]) &&
          pco_ref_get_reg_class(instr->src[0]) == PCO_REG_CLASS_PIXOUT;
}

/**
 * \brief Checks if a pixel output register read can be forward-propagated.
 *
 * \param[in] to_instr Instruction being forward-propagated to.
 * \param[in] to Source being forward-propagated to.
 * \param[in] from_instr The mov that reads the register.
 * \return True if the read can be forward-propagated.
 */
static inline bool can_fwd_prop_pixout_read(pco_instr *to_instr,
                                            const pco_ref *to,
                                            pco_instr *from_instr)
{
   /* A pixel output register is read with an overlap check. */
   if (!pco_instr_has_olchk(to_instr) ||
       !pixout_access_can_move(from_instr, to_instr, from_instr->src[0], false))
      return false;

   /* Legalizing a hardware source that cannot take the register would copy it
    * out together with the overlap check, which the instruction may still need
    * for its other pixel output register accesses.
    */
   if (pco_op_info[to_instr->op].type != PCO_OP_TYPE_PSEUDO &&
       !src_can_take(to_instr, to - to_instr->src, from_instr->src[0]))
      return false;

   return true;
}

/**
 * \brief Finds the pixel output register reads that can be forward-propagated
 *        into all of their uses.
 *
 * When a read cannot go into all of its uses, its mov stays for the others, so
 * propagating it into the rest saves nothing. It can even cost an instruction:
 * in a source that a shared register could have used, that register then has
 * to be copied.
 *
 * \param[in] mem_ctx Memory context.
 * \param[in] func PCO function.
 * \return The SSA values whose pixel output register read can be propagated.
 */
static BITSET_WORD *find_pixout_reads_to_prop(void *mem_ctx, pco_func *func)
{
   pco_instr **writes =
      rzalloc_array_size(mem_ctx, sizeof(*writes), func->next_ssa);
   BITSET_WORD *pixout_reads =
      rzalloc_array_size(mem_ctx,
                         sizeof(*pixout_reads),
                         BITSET_WORDS(func->next_ssa));

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         pco_instr *parent_instr = writes[psrc->val];
         if (!parent_instr || !BITSET_TEST(pixout_reads, psrc->val))
            continue;

         if (!can_fwd_prop_src(instr, psrc, &parent_instr->src[0]) ||
             !can_fwd_prop_pixout_read(instr, psrc, parent_instr)) {
            BITSET_CLEAR(pixout_reads, psrc->val);
         }
      }

      pco_foreach_instr_dest_ssa (pdest, instr) {
         writes[pdest->val] = instr;
         if (is_pixout_read(instr))
            BITSET_SET(pixout_reads, pdest->val);
      }
   }

   return pixout_reads;
}

/**
 * \brief Tries to forward-propagate the mov that writes a source.
 *
 * \param[in] writes Global list of writes.
 * \param[in] pixout_reads Pixel output register reads that can be propagated.
 * \param[in] instr Instruction to try and forward-propagate into.
 * \param[in,out] psrc The source.
 * \return True if forward-propagation was successful.
 */
static inline bool try_fwd_prop_src(pco_instr **writes,
                                    const BITSET_WORD *pixout_reads,
                                    pco_instr *instr,
                                    pco_ref *psrc)
{
   pco_instr *parent_instr = writes[psrc->val];

   if (!parent_instr || parent_instr->op != PCO_OP_MOV)
      return false;

   if (pco_ref_is_vreg(parent_instr->src[0]) &&
       !vreg_access_can_move(parent_instr, instr, parent_instr->src[0], false)) {
      return false;
   }

   if (!can_fwd_prop_src(instr, psrc, &parent_instr->src[0]))
      return false;

   /* The floor is taken before abs and neg, so floor(|x|) and floor(-x) can't
    * be expressed as modifiers of x.
    */
   if (psrc->flr && (parent_instr->src[0].abs || parent_instr->src[0].neg))
      return false;

   if (instr->op == PCO_OP_VEC_EXTRACT && psrc == &instr->src[0] &&
       pco_ref_is_reg(parent_instr->src[0]) &&
       !reg_vec_is_indexable(parent_instr->src[0])) {
      return false;
   }

   if (is_pixout_read(parent_instr) && !BITSET_TEST(pixout_reads, psrc->val)) {
      return false;
   }

   /* Propagate the source. */
   pco_ref repl = parent_instr->src[0];
   if (psrc->flr)
      repl = pco_ref_flr(repl);
   else if (psrc->abs)
      repl = pco_ref_abs(repl);

   repl.neg ^= psrc->neg;

   /* TODO: types? */
   *psrc = repl;

   if (pco_instr_has_olchk(parent_instr) && pco_instr_get_olchk(parent_instr)) {
      assert(pco_instr_has_olchk(instr));
      pco_instr_set_olchk(instr, true);
   }

   return true;
}

/**
 * \brief Tries to forward-propagate an instruction.
 *
 * \param[in] writes Global list of writes.
 * \param[in] pixout_reads Pixel output register reads that can be propagated.
 * \param[in] instr Instruction to try and forward-propagate.
 * \return True if forward-propagation was successful.
 */
static inline bool try_fwd_prop_instr(pco_instr **writes,
                                      const BITSET_WORD *pixout_reads,
                                      pco_instr *instr)
{
   bool progress = false;

   pco_foreach_instr_src_ssa (psrc, instr) {
      /* The source of a mov of a mov may only fit the instruction itself,
       * such as a negated constant register that no mov takes.
       */
      while (pco_ref_is_ssa(*psrc) &&
             try_fwd_prop_src(writes, pixout_reads, instr, psrc)) {
         progress = true;
      }
   }

   return progress;
}

/**
 * \brief Instruction forward-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any forward-propagations were performed.
 */
static inline bool pco_opt_fwd_prop(pco_shader *shader)
{
   bool progress = false;
   pco_instr **writes;

   pco_foreach_func_in_shader (func, shader) {
      bool new_pixout_reads;

      do {
         new_pixout_reads = false;
         writes = rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);
         BITSET_WORD *pixout_reads = find_pixout_reads_to_prop(writes, func);

         pco_foreach_instr_in_func (instr, func) {
            pco_foreach_instr_dest_ssa (pdest, instr) {
               writes[pdest->val] = instr;
            }

            /* A read propagated into a mov makes a new read, whose uses are
             * looked at again in the next round.
             */
            bool was_pixout_read = is_pixout_read(instr);
            progress |= try_fwd_prop_instr(writes, pixout_reads, instr);
            new_pixout_reads |= !was_pixout_read && is_pixout_read(instr);
         }

         ralloc_free(writes);
      } while (new_pixout_reads);
   }

   return progress;
}

/**
 * \brief Pass to propagate comp instructions referencing hw registers.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any hw reg propagations were performed.
 */
static inline bool pco_opt_prop_hw_comps(pco_shader *shader)
{
   bool progress = false;
   pco_ref *repls;
   BITSET_WORD *has_repl;

   pco_foreach_func_in_shader (func, shader) {
      repls = rzalloc_array_size(NULL, sizeof(*repls), func->next_ssa);
      has_repl = rzalloc_array_size(repls,
                                    sizeof(*has_repl),
                                    BITSET_WORDS(func->next_ssa));

      pco_foreach_instr_in_func_safe (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (!BITSET_TEST(has_repl, psrc->val))
               continue;

            /* Propagate the source. */
            pco_ref repl = repls[psrc->val];
            if (psrc->flr)
               repl = pco_ref_flr(repl);
            else if (psrc->abs)
               repl = pco_ref_abs(repl);

            repl.neg ^= psrc->neg;

            /* TODO: types? */
            *psrc = repl;

            progress = true;
         }

         if (instr->op != PCO_OP_COMP)
            continue;

         pco_ref vec_src = instr->src[0];
         if (pco_ref_is_ssa(vec_src))
            continue;

         pco_ref dest = instr->dest[0];
         assert(pco_ref_is_ssa(dest));

         unsigned offset = pco_ref_get_imm(instr->src[1]);

         /* Construct a replacement scalar reference, which the uses that
          * follow take.
          */
         pco_ref repl = vec_src;
         repl = pco_ref_chans(repl, 1);
         repl = pco_ref_offset(repl, offset);

         repls[dest.val] = repl;
         BITSET_SET(has_repl, dest.val);

         pco_instr_delete(instr);
      }

      ralloc_free(repls);
   }

   return progress;
}

/**
 * \brief Returns whether an SSA value is a copy of a shared register.
 *
 * Push constants and uniform buffer ranges in shared registers are copied
 * with mbyp, which forward-propagation leaves alone, and vectors of them are
 * read through comp. Loads of more than the four channels an mbyp repeats
 * over are put together from several copies with vec. A comp of a vector
 * that the instruction also reads is left alone: stores are given their data
 * as a comp of the vector of their address and data, and store wrong values
 * with a shared register in its place.
 *
 * \param[in] writes Global list of writes.
 * \param[in] instr Instruction that reads the SSA value.
 * \param[in] ssa SSA reference.
 * \param[out] reg The shared register.
 * \return True if the value is a copy of a shared register.
 */
static inline bool shared_reg_copy(pco_instr **writes,
                                   pco_instr *instr,
                                   pco_ref ssa,
                                   pco_ref *reg)
{
   pco_instr *parent = writes[ssa.val];
   unsigned offset = 0;

   if (parent && parent->op == PCO_OP_COMP) {
      if (!pco_ref_is_ssa(parent->src[0]))
         return false;

      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val == parent->src[0].val)
            return false;
      }

      offset = pco_ref_get_imm(parent->src[1]);
      parent = writes[parent->src[0].val];

      if (parent && parent->op == PCO_OP_VEC) {
         pco_instr *vec = parent;

         parent = NULL;
         pco_foreach_instr_src (psrc, vec) {
            unsigned chans = pco_ref_get_chans(*psrc);

            if (offset >= chans) {
               offset -= chans;
               continue;
            }

            if (pco_ref_is_ssa(*psrc) && !pco_ref_has_mods_set(*psrc))
               parent = writes[psrc->val];

            break;
         }
      }
   } else if (pco_ref_get_chans(ssa) != 1) {
      return false;
   }

   if (!parent || parent->op != PCO_OP_MBYP)
      return false;

   pco_ref src = parent->src[0];
   if (!pco_ref_is_reg(src) ||
       pco_ref_get_reg_class(src) != PCO_REG_CLASS_SHARED ||
       pco_ref_has_mods_set(src) || pco_ref_get_bits(src) != 32 ||
       pco_instr_get_rpt(parent) != pco_ref_get_chans(parent->dest[0]))
      return false;

   *reg = pco_ref_offset(pco_ref_chans(src, 1), offset);

   /* Larger offsets go through an index register. */
   return pco_ref_get_reg_index(*reg) <= ROGUE_MAX_REG_OFFSET;
}

/**
 * \brief Returns whether the modifiers of a reference can be set on a
 * source of an instruction.
 *
 * \param[in] instr PCO instruction.
 * \param[in] src_index Source index.
 * \param[in] ref Reference.
 * \return True if the source can have the modifiers.
 */
static inline bool
src_has_mods(const pco_instr *instr, unsigned src_index, pco_ref ref)
{
   if (ref.oneminus || ref.clamp || ref.elem)
      return false;
   if (ref.flr && !pco_instr_src_has_flr(instr, src_index))
      return false;
   if (ref.abs && !pco_instr_src_has_abs(instr, src_index))
      return false;
   if (ref.neg && !pco_instr_src_has_neg(instr, src_index))
      return false;

   return true;
}

/**
 * \brief Propagates copies of shared registers into the sources of hardware
 * instructions that can read them.
 *
 * Every use of a push constant or of a uniform buffer value otherwise took
 * an extra instruction. Pseudo instructions, which are not legalized for
 * shared registers, keep the copies; where the source of a commutative
 * instruction cannot be a shared register, its sources are swapped if the
 * other one can.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any propagations were performed.
 */
static inline bool pco_opt_prop_shared(pco_shader *shader)
{
   bool progress = false;

   /* Shared registers keep their values unless the shader writes them. The
    * preamble writes only the ones set aside for its values, which it does
    * not read and which the other functions read after it has run.
    */
   pco_foreach_func_in_shader (func, shader) {
      if (func->type == PCO_FUNC_TYPE_PREAMBLE)
         continue;

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest (pdest, instr) {
            if ((pco_ref_is_reg(*pdest) || pco_ref_is_idx_reg(*pdest)) &&
                pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_SHARED) {
               return false;
            }
         }
      }
   }

   pco_foreach_func_in_shader (func, shader) {
      pco_instr **writes =
         rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         if (pco_op_info[instr->op].type == PCO_OP_TYPE_PSEUDO)
            continue;

         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            pco_ref reg;

            if (!pco_ref_is_ssa(instr->src[s]) ||
                !shared_reg_copy(writes, instr, instr->src[s], &reg)) {
               continue;
            }

            unsigned to = s;
            if (!src_can_take(instr, s, reg)) {
               bool commutative = instr->op == PCO_OP_FADD ||
                                  instr->op == PCO_OP_FMUL ||
                                  instr->op == PCO_OP_FMAD;

               if (!commutative || s != 1)
                  continue;

               /* The first two sources of fadd, fmul and fmad commute. */
               if (!src_can_take(instr, 0, reg) ||
                   !src_has_mods(instr, 0, instr->src[1]) ||
                   !src_has_mods(instr, 1, instr->src[0])) {
                  continue;
               }

               if (!src_can_take(instr, 1, instr->src[0]))
                  continue;

               pco_ref tmp = instr->src[0];
               instr->src[0] = instr->src[1];
               instr->src[1] = tmp;
               to = 0;
            }

            pco_ref_xfer_mods(&reg, &instr->src[to], false);
            instr->src[to] = reg;

            progress = true;
         }
      }

      ralloc_free(writes);
   }

   return progress;
}

/**
 * \brief Performs shader optimizations.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_opt(pco_shader *shader)
{
   bool progress = false;
   struct pco_opt_ctx ctx = { .mem_ctx = ralloc_context(NULL) };

   PCO_PASS(progress, shader, pco_opt_prep_mods, &ctx);
   PCO_PASS(progress, shader, pco_opt_back_prop);
   PCO_PASS(progress, shader, pco_opt_fwd_prop);
   /* TODO: Track whether there are any comp instructions referencing hw
    * registers resulting from the previous passes, and only run
    * pco_opt_prop_hw_comps if this is the case.
    */

   PCO_PASS(progress, shader, pco_opt_prop_hw_comps);
   PCO_PASS(progress, shader, pco_opt_prop_shared);

   PCO_PASS(progress, shader, pco_opt_lower_mods, &ctx);
   ralloc_free(ctx.mem_ctx);
   return progress;
}

/**
 * \brief Checks whether an instruction has side-effects.
 *
 * \param[in] instr Instruction to check.
 * \return True if the instruction has side-effects.
 */
static inline bool instr_has_side_effects(pco_instr *instr)
{
   /* Atomic instructions. */
   if (pco_instr_has_atom(instr) && pco_instr_get_atom(instr))
      return true;

   switch (instr->op) {
   case PCO_OP_ATOMIC:
   case PCO_OP_FDSX:
   case PCO_OP_FDSY:

   /* TODO: we don't really want to mark this as having side-effects, but
    * idfwdf does smp without using the results.
    */
   case PCO_OP_SMP:

   case PCO_OP_IADD32_ATOMIC:
   case PCO_OP_XCHG_ATOMIC:
   case PCO_OP_CMPXCHG_ATOMIC:
   case PCO_OP_MIN_ATOMIC:
   case PCO_OP_MAX_ATOMIC:
   case PCO_OP_LOGICAL_ATOMIC:

   case PCO_OP_OP_ATOMIC_OFFSET:

   case PCO_OP_FLUSH_DMA:

      return true;

   default:
      break;
   }

   /* TODO:
    * - gradient
    * - conditional
    * - sample writes (+ set the destination pointer to point to the write data)
    * - others
    */
   return false;
}

/**
 * \brief Performs DCE.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_dce(pco_shader *shader)
{
   bool progress = false;
   BITSET_WORD *ssa_used;
   BITSET_WORD *vreg_used;

   pco_foreach_func_in_shader (func, shader) {
      ssa_used = rzalloc_array_size(NULL,
                                    sizeof(*ssa_used),
                                    BITSET_WORDS(func->next_ssa));

      vreg_used = rzalloc_array_size(NULL,
                                     sizeof(*vreg_used),
                                     BITSET_WORDS(func->next_vreg));

      /* Collect used SSA/vreg sources. */
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_vreg_ssa (psrc, instr) {
            if (pco_ref_is_ssa(*psrc))
               BITSET_SET(ssa_used, psrc->val);
            else
               BITSET_SET(vreg_used, psrc->val);
         }
      }

      pco_foreach_vreg_ssa_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            BITSET_SET(ssa_used, pif->cond.val);
         else
            BITSET_SET(vreg_used, pif->cond.val);
      }

      /* Remove instructions with unused SSA/vreg destinations (if they also
       * have no side-effects).
       */
      pco_foreach_instr_in_func_safe (instr, func) {
         bool has_dce_dests = false;
         bool dests_used = false;

         pco_foreach_instr_dest_vreg_ssa (pdest, instr) {
            has_dce_dests = true;
            if (pco_ref_is_ssa(*pdest))
               dests_used |= BITSET_TEST(ssa_used, pdest->val);
            else
               dests_used |= BITSET_TEST(vreg_used, pdest->val);
         }

         if (has_dce_dests && !dests_used && !instr_has_side_effects(instr)) {
            pco_instr_delete(instr);
            progress = true;
         }
      }

      ralloc_free(vreg_used);
      ralloc_free(ssa_used);
   }

   return progress;
}

/**
 * \brief Shrinks vectors with unused components.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_shrink_vecs(pco_shader *shader)
{
   bool progress = false;
   unsigned *last_chan_used;

   pco_foreach_func_in_shader (func, shader) {
      /* Highest channel read of each SSA value. */
      last_chan_used =
         rzalloc_array_size(NULL, sizeof(*last_chan_used), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_COMP) {
            pco_ref src = instr->src[0];
            if (!pco_ref_is_ssa(src))
               continue;

            unsigned offset = pco_ref_get_imm(instr->src[1]);
            last_chan_used[src.val] = MAX2(last_chan_used[src.val], offset);

            continue;
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            last_chan_used[psrc->val] = MAX2(last_chan_used[psrc->val],
                                             pco_ref_get_chans(*psrc) - 1);
         }
      }

      pco_foreach_instr_in_func (vec, func) {
         if (vec->op != PCO_OP_VEC)
            continue;

         pco_ref *pdest = &vec->dest[0];
         unsigned chans_used = last_chan_used[pdest->val] + 1;
         unsigned chans = pco_ref_get_chans(*pdest);
         assert(chans_used <= chans);

         /* Keep the sources that hold the used channels, collated ones
          * whole.
          */
         unsigned num_srcs = 0;
         unsigned kept_chans = 0;
         while (kept_chans < chans_used)
            kept_chans += pco_ref_get_chans(vec->src[num_srcs++]);

         /* Whole vec used, skip. */
         if (kept_chans == chans)
            continue;

         /* Update the vec. */
         vec->num_srcs = num_srcs;
         *pdest = pco_ref_chans(*pdest, kept_chans);

         progress = true;
      }

      ralloc_free(last_chan_used);
   }

   return progress;
}

bool pco_opt_comp_only_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (vec, func) {
         if (vec->op != PCO_OP_VEC)
            continue;

         bool used_by_noncomps = false;
         pco_ref dest = vec->dest[0];

         struct util_dynarray comps = UTIL_DYNARRAY_INIT;

         pco_foreach_instr_in_func_from (instr, vec) {
            if (instr->op == PCO_OP_COMP) {
               if (instr->src[0].val == dest.val) {
                  util_dynarray_append(&comps, instr);
               }

               continue;
            }

            pco_foreach_instr_src_ssa (psrc, instr) {
               if (psrc->val == dest.val) {
                  used_by_noncomps = true;
                  break;
               }
            }

            if (used_by_noncomps)
               break;
         }

         if (used_by_noncomps) {
            util_dynarray_fini(&comps);
            continue;
         }

         /* Has collated vec, skip. */
         /* TODO: support this. */
         if (pco_ref_get_chans(dest) != vec->num_srcs ||
             vec->num_srcs != util_dynarray_num_elements(&comps, pco_instr *)) {
            util_dynarray_fini(&comps);
            continue;
         }

         util_dynarray_foreach (&comps, pco_instr *, _comp) {
            pco_instr *comp = *_comp;
            pco_ref dest = comp->dest[0];
            assert(pco_ref_is_ssa(dest));

            unsigned offset = pco_ref_get_imm(comp->src[1]);
            assert(offset < vec->num_srcs);

            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(comp));
            pco_mov(&b, comp->dest[0], vec->src[offset]);

            pco_instr_delete(comp);
         }

         util_dynarray_fini(&comps);
         progress = true;
      }
   }

   return progress;
}
