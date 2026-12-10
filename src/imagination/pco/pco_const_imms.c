/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_const_imms.c
 *
 * \brief PCO constant immediates lowering pass.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/u_dynarray.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/** Mapping of constant register values and their indices. */
struct const_reg_def {
   uint32_t val;
   uint8_t idx;
   bool flr : 1;
   bool neg : 1;
};

/** Constant register values (sorted for bsearch). */
static const struct const_reg_def const_reg_defs[] = {
   { 0x00000000, 0, false, false }, /* */
   { 0x00000001, 1, false, false }, /* */
   { 0x00000002, 2, false, false }, /* */
   { 0x00000003, 3, false, false }, /* */
   { 0x00000004, 4, false, false }, /* */
   { 0x00000005, 5, false, false }, /* */
   { 0x00000006, 6, false, false }, /* */
   { 0x00000007, 7, false, false }, /* */
   { 0x00000008, 8, false, false }, /* */
   { 0x00000009, 9, false, false }, /* */
   { 0x0000000a, 10, false, false }, /* */
   { 0x0000000b, 11, false, false }, /* */
   { 0x0000000c, 12, false, false }, /* */
   { 0x0000000d, 13, false, false }, /* */
   { 0x0000000e, 14, false, false }, /* */
   { 0x0000000f, 15, false, false }, /* */
   { 0x00000010, 16, false, false }, /* */
   { 0x00000011, 17, false, false }, /* */
   { 0x00000012, 18, false, false }, /* */
   { 0x00000013, 19, false, false }, /* */
   { 0x00000014, 20, false, false }, /* */
   { 0x00000015, 21, false, false }, /* */
   { 0x00000016, 22, false, false }, /* */
   { 0x00000017, 23, false, false }, /* */
   { 0x00000018, 24, false, false }, /* */
   { 0x00000019, 25, false, false }, /* */
   { 0x0000001a, 26, false, false }, /* */
   { 0x0000001b, 27, false, false }, /* */
   { 0x0000001c, 28, false, false }, /* */
   { 0x0000001d, 29, false, false }, /* */
   { 0x0000001e, 30, false, false }, /* */
   { 0x0000001f, 31, false, false }, /* */
   { 0x0000007f, 147, false, false }, /* */
   { 0x37800000, 134, false, false }, /* */
   { 0x38000000, 135, false, false }, /* */
   { 0x38800000, 88, false, false }, /* */
   { 0x39000000, 87, false, false }, /* */
   { 0x39800000, 86, false, false }, /* */
   { 0x3a000000, 85, false, false }, /* */
   { 0x3a800000, 84, false, false }, /* */
   { 0x3b000000, 83, false, false }, /* */
   { 0x3b4d2e1c, 136, false, false }, /* */
   { 0x3b800000, 82, false, false }, /* */
   { 0x3c000000, 81, false, false }, /* */
   { 0x3c800000, 80, false, false }, /* */
   { 0x3d000000, 79, false, false }, /* */
   { 0x3d25aee6, 156, false, false }, /* */
   { 0x3d6147ae, 140, false, false }, /* */
   { 0x3d800000, 78, false, false }, /* */
   { 0x3d9e8391, 157, false, false }, /* */
   { 0x3e000000, 77, false, false }, /* */
   { 0x3e2aaaab, 153, false, false }, /* */
   { 0x3e800000, 76, false, false }, /* */
   { 0x3e9a209b, 145, false, false }, /* */
   { 0x3ea2f983, 128, false, false }, /* */
   { 0x3eaaaaab, 152, false, false }, /* */
   { 0x3ebc5ab2, 90, false, false }, /* */
   { 0x3ed55555, 138, false, false }, /* */
   { 0x3f000000, 75, false, false }, /* */
   { 0x3f22f983, 129, false, false }, /* */
   { 0x3f317218, 146, false, false }, /* */
   { 0x3f3504f3, 92, false, false }, /* */
   { 0x3f490fdb, 93, false, false }, /* */
   { 0x3f72a76f, 158, false, false }, /* */
   { 0x3f800000, 64, false, false }, /* */
   { 0x3f860a92, 151, false, false }, /* */
   { 0x3f870a3d, 139, false, false }, /* */
   { 0x3fa2f983, 130, false, false }, /* */
   { 0x3fb504f3, 91, false, false }, /* */
   { 0x3fb8aa3b, 155, false, false }, /* */
   { 0x3fc90fdb, 94, false, false }, /* */
   { 0x40000000, 65, false, false }, /* */
   { 0x4019999a, 159, false, false }, /* */
   { 0x402df854, 89, false, false }, /* */
   { 0x40490fdb, 95, false, false }, /* */
   { 0x40549a78, 154, false, false }, /* */
   { 0x40800000, 66, false, false }, /* */
   { 0x40c90fdb, 131, false, false }, /* */
   { 0x41000000, 67, false, false }, /* */
   { 0x41490fdb, 132, false, false }, /* */
   { 0x414eb852, 137, false, false }, /* */
   { 0x41800000, 68, false, false }, /* */
   { 0x41c90fdb, 133, false, false }, /* */
   { 0x42000000, 69, false, false }, /* */
   { 0x42800000, 70, false, false }, /* */
   { 0x43000000, 71, false, false }, /* */
   { 0x43800000, 72, false, false }, /* */
   { 0x44000000, 73, false, false }, /* */
   { 0x44800000, 74, false, false }, /* */
   { 0x4b000000, 149, false, false }, /* */
   { 0x4b800000, 150, false, false }, /* */
   { 0x7f7fffff, 148, false, false }, /* */
   { 0x7f800000, 142, false, false }, /* */
   { 0x7fff7fff, 144, false, false }, /* */
   { 0x80000000, 141, false, false }, /* */
   { 0xffffffff, 143, false, false }, /* */
};

/**
 * \brief Comparison function for bsearch() to support rogue_const_reg_def.
 *
 * \param[in] lhs The left hand side of the comparison.
 * \param[in] rhs The right hand side of the comparison.
 * \return 0 if (lhs == rhs), -1 if (lhs < rhs), 1 if (lhs > rhs).
 */
static int constreg_cmp(const void *lhs, const void *rhs)
{
   const struct const_reg_def *l = lhs;
   const struct const_reg_def *r = rhs;

   if (l->val < r->val)
      return -1;
   else if (l->val > r->val)
      return 1;

   return 0;
}

/**
 * \brief Looks up an immediate in constant registers.
 *
 * \param[in] imm The immediate to lookup.
 * \return A pointer to the constant register definition,
 *         or NULL if no constant register was found.
 */
inline static const struct const_reg_def *constreg_lookup(uint32_t imm)
{
   return bsearch(&(struct const_reg_def){ .val = imm },
                  const_reg_defs,
                  ARRAY_SIZE(const_reg_defs),
                  sizeof(*const_reg_defs),
                  constreg_cmp);
}

/** The most instructions after the first load of an immediate that later
 * loads take its value. */
#define PCO_REUSE_IMM_DISTANCE 64

/** A load of an immediate and its place in the block. */
struct imm_load {
   pco_instr *instr;
   unsigned pos;
};

/**
 * \brief Reuses the first load of an immediate in a block for the later loads
 * of the same value.
 *
 * Each component of a vector constant is loaded on its own, so a constant
 * like vec3(x) took three loads of x. The later loads become movs, which are
 * propagated into their uses. Only loads near the first are taken, so that
 * an immediate a shader uses at its start and again at its end does not
 * keep a register for all of it (the 64-bit address offsets of a shader
 * that reads members of a buffer and writes them back).
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
static bool pco_reuse_imms(pco_shader *shader)
{
   bool progress = false;
   struct util_dynarray loads;

   util_dynarray_init(&loads, NULL);

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         unsigned pos = 0;

         util_dynarray_clear(&loads);

         pco_foreach_instr_in_block_safe (instr, block) {
            ++pos;

            if (instr->op != PCO_OP_MOVI32 || !pco_ref_is_ssa(instr->dest[0]))
               continue;

            uint32_t imm = pco_ref_get_imm(instr->src[0]);
            struct imm_load *first = NULL;

            util_dynarray_foreach (&loads, struct imm_load, pload) {
               if (pco_ref_get_imm(pload->instr->src[0]) == imm) {
                  first = pload;
                  break;
               }
            }

            if (first && pos - first->pos > PCO_REUSE_IMM_DISTANCE) {
               /* Too far: this load stays, for the loads after it. */
               *first = util_dynarray_pop(&loads, struct imm_load);
               first = NULL;
            }

            if (!first) {
               /* Loads that only some instances run don't hold the value for
                * the others.
                */
               enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
               if (exec_cnd == PCO_EXEC_CND_E1_ZX ||
                   exec_cnd == PCO_EXEC_CND_EX_ZX) {
                  util_dynarray_append(&loads,
                                       ((struct imm_load){ instr, pos }));
               }

               continue;
            }

            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(instr));
            pco_mov(&b,
                    instr->dest[0],
                    first->instr->dest[0],
                    .exec_cnd = pco_instr_get_exec_cnd(instr));
            pco_instr_delete(instr);

            progress = true;
         }
      }
   }

   util_dynarray_fini(&loads);

   return progress;
}

/**
 * \brief Checks whether an SSA value is only used by float arithmetic.
 *
 * Integer ops take neg modifiers too, so a constant register can only be
 * negated to give a float immediate if no integer op will see it.
 *
 * \param[in] func PCO function.
 * \param[in] ssa SSA value.
 * \return True if every use is a source of fadd, fmul or fmad, directly or
 *         through movs.
 */
static bool only_float_arith_uses(pco_func *func, pco_ref ssa)
{
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val != ssa.val)
            continue;

         /* Later loads of the same immediate are movs of the first. */
         if (instr->op == PCO_OP_MOV && pco_ref_is_ssa(instr->dest[0])) {
            if (!only_float_arith_uses(func, instr->dest[0]))
               return false;

            continue;
         }

         if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL &&
             instr->op != PCO_OP_FMAD) {
            return false;
         }
      }
   }

   return true;
}

/**
 * \brief Looks up a negative float immediate as the negation of a constant
 * register.
 *
 * \param[in] func PCO function.
 * \param[in] instr Immediate load.
 * \return A pointer to the constant register definition of its absolute
 *         value, or NULL if there is none or the load's uses don't allow it.
 */
static const struct const_reg_def *
constreg_lookup_neg(pco_func *func, const pco_instr *instr)
{
   uint32_t imm = pco_ref_get_imm(instr->src[0]);
   uint32_t exp = (imm >> 23) & 0xff;

   /* Only normal floats, so that the value doesn't depend on denorm
    * handling.
    */
   if (!(imm & BITFIELD_BIT(31)) || exp == 0 || exp == 0xff)
      return NULL;

   const struct const_reg_def *const_reg_def =
      constreg_lookup(imm & ~BITFIELD_BIT(31));

   if (!const_reg_def || const_reg_def->flr || const_reg_def->neg)
      return NULL;

   if (!pco_ref_is_ssa(instr->dest[0]) ||
       !only_float_arith_uses(func, instr->dest[0])) {
      return NULL;
   }

   return const_reg_def;
}

/**
 * \brief Checks whether float arithmetic gets an immediate from a constant
 * register without an instruction of its own.
 *
 * \param[in] imm The immediate.
 * \return True if a constant register holds the immediate or, for a negative
 *         float, its absolute value.
 */
bool pco_const_reg_holds(uint32_t imm)
{
   const struct const_reg_def *const_reg_def = constreg_lookup(imm);
   if (const_reg_def)
      return !const_reg_def->flr;

   uint32_t exp = (imm >> 23) & 0xff;
   if (!(imm & BITFIELD_BIT(31)) || exp == 0 || exp == 0xff)
      return false;

   const_reg_def = constreg_lookup(imm & ~BITFIELD_BIT(31));
   return const_reg_def && !const_reg_def->flr && !const_reg_def->neg;
}

/**
 * \brief Converts immediates into constant register lookups where possible.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_const_imms(pco_shader *shader)
{
   bool progress = pco_reuse_imms(shader);

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op != PCO_OP_MOVI32)
            continue;

         const struct const_reg_def *const_reg_def =
            constreg_lookup(pco_ref_get_imm(instr->src[0]));
         bool neg = false;

         if (!const_reg_def) {
            const_reg_def = constreg_lookup_neg(func, instr);
            neg = true;
         }

         if (!const_reg_def)
            continue;

         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));

         pco_ref dest = instr->dest[0];
         pco_ref const_reg =
            pco_ref_hwreg(const_reg_def->idx, PCO_REG_CLASS_CONST);

         pco_instr *new_instr;
         if (neg) {
            new_instr = pco_fneg(&b, dest, const_reg);
         } else if (!const_reg_def->flr && !const_reg_def->neg) {
            new_instr = pco_mov(&b, dest, const_reg);
         } else if (!const_reg_def->flr && const_reg_def->neg) {
            new_instr = pco_fneg(&b, dest, const_reg);
         } else if (const_reg_def->flr && !const_reg_def->neg) {
            new_instr = pco_fflr(&b, dest, const_reg);
         } else {
            /* TODO: use floor and neg mods when support for > 1 is added. */
            const_reg = pco_ref_flr(const_reg);
            const_reg = pco_ref_neg(const_reg);

            new_instr = pco_fadd(&b, dest, const_reg, pco_zero);
         }

         pco_instr_set_exec_cnd(new_instr, pco_instr_get_exec_cnd(instr));
         pco_instr_delete(instr);
         progress = true;
      }
   }

   return progress;
}
