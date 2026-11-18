/*
 * Copyright © 2026 Imagination Technologies Ltd.
 * Copyright © 2017 Intel Corporation
 * SPDX-License-Identifier: MIT
 *
 * Based on vk_nir_convert_ycbcr.c.
 *
 * We need this to fixup YCBCR_IDENTITY conversion since the TPU clamps the
 * output from csc into the range 0.0 to 1.0.
 */
#include "pvr_nir_lower_ycbcr.h"

#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "vk_format.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_ycbcr_conversion.h"

struct lower_ycbcr_tex_state {
   nir_pvr_ycbcr_conversion_lookup_cb cb;
   const void *cb_data;
};

/* The texture unit samples chroma at the coordinates of luma, which is where
 * midpoint chroma lies. Cosited chroma lies half a luma texel further on in
 * each cosited direction; that matters only to a linear chroma filter.
 * Chroma is then sampled again in the shader at those coordinates, from a
 * view that gives the raw values, and the conversion is done in the shader.
 */
bool pvr_ycbcr_chroma_in_shader(
   const struct vk_ycbcr_conversion_state *conversion)
{
   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(conversion->format);

   if (!ycbcr_info || conversion->chroma_filter != VK_FILTER_LINEAR)
      return false;

   for (unsigned c = 0; c < ARRAY_SIZE(conversion->chroma_offsets); c++) {
      if (ycbcr_info->planes[1].denominator_scales[c] > 1 &&
          conversion->chroma_offsets[c] == VK_CHROMA_LOCATION_COSITED_EVEN) {
         return true;
      }
   }

   return false;
}

static bool
lower_chroma_in_shader(nir_builder *b,
                       nir_tex_instr *tex,
                       const struct vk_ycbcr_conversion_state *conversion)
{
   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(conversion->format);
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *coord = tex->src[coord_idx].src.ssa;
   nir_def *size = nir_i2f32(b, nir_get_texture_size(b, tex));
   nir_def *comp[NIR_MAX_VEC_COMPONENTS];
   uint32_t bpcs[3] = { 8, 8, 8 };

   b->cursor = nir_before_instr(&tex->instr);

   for (unsigned c = 0; c < coord->num_components; c++) {
      comp[c] = nir_channel(b, coord, c);

      if (c < ARRAY_SIZE(conversion->chroma_offsets) &&
          ycbcr_info->planes[1].denominator_scales[c] > 1 &&
          conversion->chroma_offsets[c] == VK_CHROMA_LOCATION_COSITED_EVEN) {
         comp[c] = nir_fadd(b,
                            comp[c],
                            nir_frcp(b, nir_fmul_imm(b,
                                                     nir_channel(b, size, c),
                                                     2.0f)));
      }
   }

   /* Not inserted yet, the clone's sources are not on use lists. */
   nir_tex_instr *chroma =
      nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   chroma->src[coord_idx].src =
      nir_src_for_ssa(nir_vec(b, comp, coord->num_components));
   nir_builder_instr_insert(b, &chroma->instr);

   b->cursor = nir_after_instr(&tex->instr);

   /* The view's CSC is the identity: R, G and B are Cr, Y and Cb. */
   nir_def *raw = nir_vec4(b,
                           nir_channel(b, &chroma->def, 0),
                           nir_channel(b, &tex->def, 1),
                           nir_channel(b, &chroma->def, 2),
                           nir_channel(b, &tex->def, 3));
   nir_def *result = raw;

   if (conversion->ycbcr_model !=
       VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY) {
      result = nir_convert_ycbcr_to_rgb(b,
                                        conversion->ycbcr_model,
                                        conversion->ycbcr_range,
                                        raw,
                                        bpcs);
   }

   nir_def_rewrite_uses_after(&tex->def, result);
   return true;
}

static bool
lower_ycbcr_tex_instr(nir_builder *b, nir_tex_instr *tex, void *_state)
{
   const struct lower_ycbcr_tex_state *state = _state;

   /* For the following instructions, we don't apply any change and let the
    * instruction apply to the first plane.
    */
   if (tex->op == nir_texop_txs || tex->op == nir_texop_lod)
      return false;

   int deref_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   assert(deref_src_idx >= 0);
   nir_deref_instr *deref = nir_src_as_deref(tex->src[deref_src_idx].src);

   nir_variable *var = nir_deref_instr_get_variable(deref);
   uint32_t set = var->data.descriptor_set;
   uint32_t binding = var->data.binding;

   assert(tex->texture_index == 0);
   unsigned array_index = 0;
   if (deref->deref_type != nir_deref_type_var) {
      assert(deref->deref_type == nir_deref_type_array);
      if (!nir_src_is_const(deref->arr.index))
         return false;
      array_index = nir_src_as_uint(deref->arr.index);
   }

   const struct vk_ycbcr_conversion_state *conversion =
      state->cb(state->cb_data, set, binding, array_index);
   if (conversion == NULL)
      return false;

   /* The YUV texture state has no level count where the query reads one,
    * and these images have one level.
    */
   if (tex->op == nir_texop_query_levels) {
      b->cursor = nir_before_instr(&tex->instr);
      nir_def_replace(&tex->def, nir_imm_int(b, 1));
      return true;
   }

   if (pvr_ycbcr_chroma_in_shader(conversion))
      return lower_chroma_in_shader(b, tex, conversion);

   /* Range expansion fix only needed for YCbCr Identity */
   if (conversion->ycbcr_model !=
       VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_IDENTITY)
      return false;

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *result =
      nir_fsub(b, &tex->def, nir_imm_vec4(b, 0.5, 0.0, 0.5, 0.0));
   nir_def_rewrite_uses_after(&tex->def, result);
   return true;
}

bool nir_pvr_lower_ycbcr_tex(nir_shader *nir,
                             nir_pvr_ycbcr_conversion_lookup_cb cb,
                             const void *cb_data)
{
   struct lower_ycbcr_tex_state state = {
      .cb = cb,
      .cb_data = cb_data,
   };

   return nir_shader_tex_pass(nir,
                              lower_ycbcr_tex_instr,
                              nir_metadata_control_flow,
                              &state);
}
