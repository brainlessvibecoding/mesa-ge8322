/*
 * Copyright © 2025 Imagination Technologies Ltd.
 * Copyright (C) 2020-2021 Collabora, Ltd.
 * Copyright © 2020 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pco_internal.h"

/* Null combined image samplers hold a texture of one texel in the zero page,
 * read through a swizzle of zeros, and a sampler that clamps to its edge, so
 * 1D and 2D samples through them give zero as they are; the gathers of null
 * textures and the samples and fetches of other kinds still need the check.
 */
static bool samples_null_texture_as_is(nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
      break;
   default:
      return false;
   }

   if (tex->is_shadow)
      return false;

   if (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D) {
      return false;
   }

   return nir_get_tex_src(tex, nir_tex_src_texture_deref) ==
          nir_get_tex_src(tex, nir_tex_src_sampler_deref);
}

/* Texel fetches from sampled images go through the point sampler, which
 * clamps to a border, and those from combined image samplers through the
 * sampler of the descriptor, which for a null one clamps to the edge. Either
 * way a fetch from a null image of the dimensions the null texture stands in
 * for reads its texel or the border, both zero.
 */
static bool fetches_null_texture_as_is(nir_tex_instr *tex)
{
   if (tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms)
      return false;

   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
      return true;

   default:
      return false;
   }
}

/* Size and level queries of textures read them from the descriptor's metadata,
 * which is zero in null descriptors, so they need no check.
 */
static bool queries_null_texture_as_is(nir_tex_instr *tex)
{
   return tex->op == nir_texop_txs || tex->op == nir_texop_query_levels;
}

/* Size, level and sample count queries read only the descriptor, which a null
 * one has as well, so they take zero in place of their result instead of
 * going into a branch.
 */
static bool is_query(nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex) {
      switch (nir_instr_as_tex(instr)->op) {
      case nir_texop_txs:
      case nir_texop_query_levels:
      case nir_texop_texture_samples:
         return true;

      default:
         return false;
      }
   }

   if (instr->type == nir_instr_type_intrinsic) {
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_image_deref_levels:
      case nir_intrinsic_image_deref_samples:
         return true;

      default:
         return false;
      }
   }

   return false;
}

static nir_def *get_is_null(nir_builder *b,
                            nir_instr *instr,
                            nir_def **def,
                            pco_nir_lower_null_descriptor_options options)
{
   bool is_deref = false;
   *def = NULL;

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_image_deref_levels:
      case nir_intrinsic_image_deref_samples:
      case nir_intrinsic_image_deref_load:
      case nir_intrinsic_image_deref_store:
      case nir_intrinsic_image_deref_atomic:
      case nir_intrinsic_image_deref_atomic_swap:
         if (!(options & pco_nir_lower_null_descriptor_image))
            return NULL;

         is_deref = true;
         break;

      /* A null uniform buffer descriptor points at the device's zero page,
       * which covers the largest uniform buffer range
       * (PVR_MAX_UNIFORM_BUFFER_RANGE), so its loads read zeros as they are.
       */
      case nir_intrinsic_load_ubo:
         return NULL;

      /* A null storage buffer descriptor has a size of 0, which the check
       * below tests; size queries read that 0 and need no check.
       */
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_ssbo_atomic:
      case nir_intrinsic_ssbo_atomic_swap:
      case nir_intrinsic_store_ssbo:
         if (!(options & pco_nir_lower_null_descriptor_ssbo))
            return NULL;

         break;

      default:
         return NULL;
      }

      nir_src *index = nir_get_io_index_src(intr);
      assert(index || is_deref);

      if (nir_intrinsic_infos[intr->intrinsic].has_dest)
         *def = &intr->def;

      if (is_deref)
         return nir_is_null_descriptor(b, intr->src[0].ssa);

      return nir_ieq_imm(b, nir_get_ssbo_size(b, 32, index->ssa), 0);
   }

   if (instr->type == nir_instr_type_tex) {
      if (!(options & pco_nir_lower_null_descriptor_texture))
         return NULL;

      nir_tex_instr *tex = nir_instr_as_tex(instr);
      nir_def *deref_def = nir_get_tex_src(tex, nir_tex_src_texture_deref);
      if (!deref_def || samples_null_texture_as_is(tex) ||
          fetches_null_texture_as_is(tex) || queries_null_texture_as_is(tex)) {
         return NULL;
      }

      *def = &tex->def;
      return nir_is_null_descriptor(b, deref_def);
   }

   return NULL;
}

static bool lower(nir_builder *b, nir_instr *instr, void *data)
{
   pco_nir_lower_null_descriptor_options *options = data;
   b->cursor = nir_before_instr(instr);

   nir_def *def;
   nir_def *is_null = get_is_null(b, instr, &def, *options);

   if (!is_null)
      return false;

   if (is_query(instr)) {
      b->cursor = nir_after_instr(instr);
      nir_def *zero = nir_imm_zero(b, def->num_components, def->bit_size);
      nir_def_rewrite_uses_after(def, nir_bcsel(b, is_null, zero, def));
      return true;
   }

   nir_def *zero = NULL;
   nir_if *nif = nir_push_if(b, nir_inot(b, is_null));
   nir_instr_remove(instr);
   nir_builder_instr_insert(b, instr);
   if (def) {
      nir_push_else(b, nif);
      zero = nir_imm_zero(b, def->num_components, def->bit_size);
   }
   nir_pop_if(b, nif);

   if (def) {
      nir_def *phi = nir_if_phi(b, def, zero);

      /* We can't use nir_def_rewrite_uses_after on phis, so use the global
       * version and fixup the phi manually
       */
      nir_def_rewrite_uses(def, phi);

      nir_instr *phi_instr = nir_def_instr(phi);
      nir_phi_instr *phi_as_phi = nir_instr_as_phi(phi_instr);
      nir_phi_src *phi_src =
         nir_phi_get_src_from_block(phi_as_phi, instr->block);
      nir_src_rewrite(&phi_src->src, def);
   }

   return true;
}

bool pco_nir_lower_null_descriptors(
   nir_shader *shader,
   pco_nir_lower_null_descriptor_options options)
{
   return nir_shader_instructions_pass(shader,
                                       lower,
                                       nir_metadata_none,
                                       &options);
}
