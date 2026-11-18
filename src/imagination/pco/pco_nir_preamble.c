/*
 * Copyright © 2026 Constantino
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_preamble.c
 *
 * \brief PCO NIR preamble pass.
 */

#include "compiler/nir/nir.h"
#include "hwdef/rogue_hw_defs.h"
#include "pco_internal.h"
#include "util/hash_table.h"
#include "util/macros.h"

#include <stdbool.h>

/* Shared registers that the preamble of a shader may store values in. More
 * shared registers leave less of the common store to tasks in flight.
 */
#define PCO_PREAMBLE_MAX_SHAREDS 64

static bool is_smp_state(const nir_def *def);

static void def_size(nir_def *def,
                     unsigned *size,
                     unsigned *align,
                     nir_preamble_class *class_)
{
   *size = def->num_components * DIV_ROUND_UP(def->bit_size, 32);
   /* As a descriptor's state words are. */
   *align = is_smp_state(def) ? ROGUE_NUM_TEXSTATE_DWORDS : 1;
   *class_ = nir_preamble_class_general;
}

/* Whether a value is only ever the image or sampler state words of samples.
 * The texture unit takes those from shared registers alone: words the shader
 * computes from descriptor words have to be in the preamble as a whole.
 */
static bool is_smp_state(const nir_def *def)
{
   if (def->num_components != ROGUE_NUM_TEXSTATE_DWORDS)
      return false;

   nir_foreach_use_including_if (use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *instr = nir_src_use_instr(use);
      if (instr->type != nir_instr_type_intrinsic)
         return false;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_smp_pco:
      case nir_intrinsic_smp_raw_pco:
      case nir_intrinsic_smp_coeffs_pco:
      case nir_intrinsic_smp_write_pco:
         break;

      default:
         return false;
      }

      unsigned src = use - intr->src;
      if (src != 1 && src != 2)
         return false;
   }

   return true;
}

static float alu_cost(const nir_alu_instr *alu)
{
   /* Built in the main shader, they would take a copy a word. */
   if (nir_op_is_vec(alu->op) && is_smp_state(&alu->def))
      return alu->def.num_components;

   switch (alu->op) {
   /* Most ALU sources take these as modifiers. */
   case nir_op_fabs:
   case nir_op_fneg:
      return 0.0f;

   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_vec5:
   case nir_op_vec8:
   case nir_op_vec16:
      return 0.0f;

   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin:
   case nir_op_fcos:
      return 4.0f;

   default:
      return 1.0f;
   }
}

static float instr_cost(nir_instr *instr, const void *data)
{
   if (instr->type == nir_instr_type_alu)
      return alu_cost(nir_instr_as_alu(instr));

   return 0.0f;
}

/* Sources of ALU instructions can read shared registers; other uses need the
 * value moved into a temp register first.
 */
static float rewrite_cost(nir_def *def, const void *data)
{
   /* Samples read them from the preamble's shared registers as they are. */
   if (is_smp_state(def))
      return 0.0f;

   nir_foreach_use_including_if (use, def) {
      if (nir_src_is_if(use))
         return def->num_components;

      nir_instr *instr = nir_src_use_instr(use);
      if (instr->type != nir_instr_type_alu)
         return def->num_components;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (nir_op_is_vec_or_mov(alu->op))
         return def->num_components;
   }

   return 0.0f;
}

/* Only 32-bit values go into shared registers, booleans among others stay
 * out. Texture and sampler states are not replaced, as the sample needs both
 * from the same place; descriptor vectors are not replaced either, as their
 * set and binding have to stay constant. Their sources still can be.
 */
static bool avoid_instr(const nir_instr *instr, const void *data)
{
   nir_def *def = nir_instr_def((nir_instr *)instr);

   if (!def || def->bit_size != 32)
      return true;

   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      return nir_op_is_vec_or_mov(alu->op) && !is_smp_state(&alu->def);
   }

   if (instr->type == nir_instr_type_intrinsic) {
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_load_tex_state_pco:
      case nir_intrinsic_load_smp_state_pco:
         return true;

      default:
         break;
      }
   }

   return false;
}

static const nir_opt_preamble_options preamble_options = {
   .subgroup_size_uniform = true,
   .def_size = def_size,
   .preamble_storage_size[nir_preamble_class_general] =
      PCO_PREAMBLE_MAX_SHAREDS,
   .instr_cost_cb = instr_cost,
   .rewrite_cost_cb = rewrite_cost,
   .avoid_instr_cb = avoid_instr,
};

/* Whether a use of a constant takes it as a float operand of arithmetic,
 * which can read a shared register in its place.
 */
static bool is_float_alu_src(nir_src *use)
{
   if (nir_src_is_if(use))
      return false;

   nir_instr *instr = nir_src_use_instr(use);
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (nir_op_is_vec_or_mov(alu->op))
      return false;

   unsigned src = container_of(use, nir_alu_src, src) - alu->src;
   return nir_alu_type_get_base_type(nir_op_infos[alu->op].input_types[src]) ==
          nir_type_float;
}

static bool is_shared_value(nir_src *src)
{
   if (!nir_def_is_intrinsic(src->ssa))
      return false;

   nir_intrinsic_op op = nir_def_as_intrinsic(src->ssa)->intrinsic;
   return op == nir_intrinsic_load_preamble ||
          op == nir_intrinsic_load_push_constant;
}

/* Shared registers are read through S0, S2 and S3 only, so a phase of fadd or
 * fmul takes one of them, and fmad takes one for the values it multiplies.
 * Another shared value there would need a copy, which takes a group as well.
 */
static bool shared_src_fits(nir_src *use)
{
   nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(use));
   unsigned src = container_of(use, nir_alu_src, src) - alu->src;

   switch (alu->op) {
   case nir_op_fadd:
   case nir_op_fmul:
      break;

   case nir_op_ffma:
      if (src == 2)
         return true;
      break;

   default:
      return true;
   }

   return !is_shared_value(&alu->src[!src].src);
}

/* An immediate that no constant register holds takes an instruction group of
 * its own in each block that loads it, which every instance runs. Stored by
 * the preamble in a shared register, it is read from there by the float
 * arithmetic that uses it. Only for shaders that have a preamble already, so
 * none starts a task for constants alone.
 */
static bool preamble_imms(nir_shader *shader, unsigned *count)
{
   nir_function_impl *preamble = nir_shader_get_preamble(shader);
   if (!preamble)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder pb = nir_builder_at(nir_after_impl(preamble));
   struct hash_table_u64 *bases = _mesa_hash_table_u64_create(NULL);
   bool progress = false;

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_load_const)
            continue;

         nir_load_const_instr *nconst = nir_instr_as_load_const(instr);
         if (nconst->def.num_components != 1 || nconst->def.bit_size != 32)
            continue;

         uint32_t imm = nconst->value[0].u32;
         if (pco_const_reg_holds(imm))
            continue;

         nir_foreach_use_including_if_safe (use, &nconst->def) {
            if (!is_float_alu_src(use) || !shared_src_fits(use))
               continue;

            uintptr_t base = (uintptr_t)_mesa_hash_table_u64_search(bases, imm);
            if (!base) {
               if (*count >= PCO_PREAMBLE_MAX_SHAREDS)
                  break;

               base = ++(*count);
               nir_store_preamble(&pb, nir_imm_int(&pb, imm), .base = base - 1);
               _mesa_hash_table_u64_insert(bases, imm, (void *)base);
            }

            /* Loaded where it is used, as constants are, so that a load whose
             * copy stays doesn't hold a temp register in between.
             */
            nir_builder b =
               nir_builder_at(nir_before_instr(nir_src_use_instr(use)));
            nir_src_rewrite(use,
                            nir_load_preamble(&b, 1, 32, .base = base - 1));
            progress = true;
         }

         if (nir_def_is_unused(&nconst->def))
            nir_instr_remove(instr);
      }
   }

   _mesa_hash_table_u64_destroy(bases);

   if (progress) {
      nir_progress(true, preamble, nir_metadata_control_flow);
      nir_progress(true, impl, nir_metadata_control_flow);
   }

   return progress;
}

/**
 * \brief Moves the work that depends only on uniform values into a preamble,
 *        which runs once for all the instances that share its results.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \return True if the pass made progress.
 */
bool pco_nir_opt_preamble(nir_shader *shader, pco_data *data)
{
   unsigned size[nir_preamble_num_classes] = { 0 };

   if (!nir_opt_preamble(shader, &preamble_options, size))
      return false;

   preamble_imms(shader, &size[nir_preamble_class_general]);

   data->common.preamble.count = size[nir_preamble_class_general];

   return true;
}
