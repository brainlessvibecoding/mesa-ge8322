/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_tex.c
 *
 * \brief PCO NIR texture/image/sampler lowering passes.
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_common.h"
#include "pco_internal.h"
#include "pco_usclib.h"
#include "pvr_iface.h"
#include "util/macros.h"
#include "util/rounding.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

struct state {
   pco_data *data;
   pco_ctx *ctx;
};

static inline nir_def *get_src_def(nir_tex_instr *tex,
                                   nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   return src_idx >= 0 ? tex->src[src_idx].src.ssa : NULL;
}

/**
 * \brief Lowers a basic texture query (no sampling required).
 *
 * \param[in] b NIR builder.
 * \param[in] tex NIR texture instruction.
 * \param[in] tex_state Texture state words.
 * \return True if progress was made.
 */
static bool lower_tex_query_basic(nir_builder *b,
                                  nir_tex_instr *tex,
                                  nir_def *tex_state,
                                  nir_def *tex_meta,
                                  pco_data *data)
{
   nir_def *new_def;

   b->cursor = nir_before_instr(&tex->instr);

   switch (tex->op) {
   case nir_texop_query_levels:
      new_def = nir_channel(b, tex_meta, PCO_IMAGE_META_LEVELS);
      break;

   case nir_texop_texture_samples:
      data->common.uses.usclib = true;
      new_def = usclib_tex_state_samples(b, tex_state);
      break;

   case nir_texop_txs: {
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(tex->def.num_components == 1);
         assert(!tex->is_array);

         new_def = nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         break;
      }

      /* The descriptor has the size at the base level, zero for null
       * descriptors; the layers of arrays are not minified.
       */
      unsigned num_comps = tex->def.num_components;
      unsigned num_minified = num_comps - tex->is_array;
      nir_def *lod = get_src_def(tex, nir_tex_src_lod);
      if (lod && nir_src_is_const(nir_src_for_ssa(lod)) &&
          !nir_src_as_uint(nir_src_for_ssa(lod))) {
         lod = NULL;
      }

      nir_def *comps[3];
      for (unsigned c = 0; c < num_comps; ++c) {
         unsigned meta = PCO_IMAGE_META_SIZE_X + c;

         if (tex->is_array && c == num_comps - 1)
            meta = PCO_IMAGE_META_SIZE_Z;

         comps[c] = nir_channel(b, tex_meta, meta);
         if (lod && c < num_minified) {
            comps[c] = nir_umax(b,
                                nir_ushr(b, comps[c], lod),
                                nir_umin_imm(b, comps[c], 1));
         }
      }

      new_def = nir_vec(b, comps, num_comps);
      break;
   }

   default:
      UNREACHABLE("");
   }

   nir_def_rewrite_uses(&tex->def, new_def);
   return true;
}

static inline enum pco_dim to_pco_dim(enum glsl_sampler_dim dim)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_BUF:
      return PCO_DIM_1D;

   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
   case GLSL_SAMPLER_DIM_SUBPASS:
   case GLSL_SAMPLER_DIM_SUBPASS_MS:
      return PCO_DIM_2D;

   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
      return PCO_DIM_3D;

   /* case GLSL_SAMPLER_DIM_RECT: */
   /* case GLSL_SAMPLER_DIM_EXTERNAL: */
   default:
      break;
   }

   UNREACHABLE("");
}

static nir_def *lower_tex_query_lod(nir_builder *b,
                                    nir_def *coords,
                                    nir_def *smp_coeffs,
                                    pco_smp_params *params,
                                    pco_data *data,
                                    pco_ctx *ctx)
{
   nir_def *lod_dval_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_POST_CLAMP);
   nir_def *lod_dval_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_PRE_CLAMP);
   nir_def *tfrac_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_POST_CLAMP);
   nir_def *tfrac_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_PRE_CLAMP);

   /* Unpack. */
   lod_dval_post_clamp = nir_fmul_imm(b, lod_dval_post_clamp, 255.0f);
   lod_dval_pre_clamp = nir_fmul_imm(b, lod_dval_pre_clamp, 255.0f);

   tfrac_post_clamp = nir_fmul_imm(b, tfrac_post_clamp, 255.0f);
   tfrac_pre_clamp = nir_fmul_imm(b, tfrac_pre_clamp, 255.0f);

   /* Scale. */
   tfrac_post_clamp = nir_fdiv_imm(b, tfrac_post_clamp, 256.0f);
   tfrac_pre_clamp = nir_fdiv_imm(b, tfrac_pre_clamp, 256.0f);

   if (PVR_HAS_QUIRK(ctx->dev_info, 74056)) {
      lod_dval_post_clamp =
         usclib_tex_lod_dval_post_clamp_resource_to_view_space(
            b,
            params->tex_state,
            params->smp_state,
            lod_dval_post_clamp);

      data->common.uses.usclib = true;
   }

   /* Calculate coord deltas. */
   nir_def *coord_deltas = nir_imm_int(b, 0);
   for (unsigned c = 0; c < coords->num_components; ++c) {
      nir_def *coord = nir_channel(b, coords, c);
      coord_deltas = nir_fadd(b,
                              coord_deltas,
                              nir_fadd(b,
                                       nir_fabs(b, nir_ddx(b, coord)),
                                       nir_fabs(b, nir_ddy(b, coord))));
   }

   nir_def *lod_comps[2] = {
      [0] = nir_fadd(b, lod_dval_post_clamp, tfrac_post_clamp),
      [1] = nir_fadd(
         b,
         nir_fadd_imm(b, tfrac_pre_clamp, -128.0f),
         nir_fcsel(b, coord_deltas, lod_dval_pre_clamp, nir_imm_float(b, 0.0f))),
   };

   return nir_vec(b, lod_comps, ARRAY_SIZE(lod_comps));
}

static inline unsigned process_coords(nir_builder *b,
                                      bool is_array,
                                      bool coords_are_float,
                                      nir_def *coords,
                                      nir_def **float_coords,
                                      nir_def **int_coords,
                                      nir_def **float_array_index,
                                      nir_def **int_array_index)
{
   unsigned num_comps = coords->num_components;

   *float_coords = coords_are_float ? coords : nir_i2f32(b, coords);
   *int_coords = !coords_are_float ? coords : nir_f2i32(b, coords);
   *float_array_index = NULL;
   *int_array_index = NULL;

   if (!is_array)
      return num_comps;

   *float_array_index = nir_channel(b, *float_coords, num_comps - 1);
   *int_array_index = coords_are_float
                         ? nir_f2i32_rtne(b, *float_array_index)
                         : nir_channel(b, *int_coords, num_comps - 1);

   *float_coords = nir_trim_vector(b, *float_coords, num_comps - 1);
   *int_coords = nir_trim_vector(b, *int_coords, num_comps - 1);

   return num_comps - 1;
}

static inline bool tex_src_is_float(nir_tex_instr *tex,
                                    nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   assert(src_idx >= 0);
   return nir_tex_instr_src_type(tex, src_idx) == nir_type_float;
}

nir_intrinsic_instr *pco_emit_nir_smp(nir_builder *b, pco_smp_params *params)
{
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   unsigned count = 0;
   pco_smp_flags smp_flags = {
      .dim = to_pco_dim(params->sampler_dim),
      .fcnorm = nir_alu_type_get_base_type(params->dest_type) == nir_type_float,
      .nncoords = params->nncoords,
      .lod_mode = PCO_LOD_MODE_NORMAL,
      .integer = params->int_mode,
   };

   /* Emit coords (excluding array component if present). */
   for (unsigned c = 0; c < params->coords->num_components; ++c)
      comps[count++] = nir_channel(b, params->coords, c);

   /* Emit projector (if present). */
   if (params->proj) {
      comps[count++] = params->proj;
      smp_flags.proj = true;
   }

   /* Emit hardware array component (if present). */
   if (params->array_index) {
      comps[count++] = params->array_index;
      smp_flags.array = true;
   }

   /* Emit LOD (if present). */
   bool lod_present = false;
   assert(!!params->lod_ddx == !!params->lod_ddy);
   assert((!!params->lod_bias + !!params->lod_replace + !!params->lod_ddx) < 2);
   if (params->lod_bias) {
      lod_present = true;
      comps[count++] = params->lod_bias;

      smp_flags.pplod = true;
      smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
   } else if (params->lod_replace) {
      lod_present = true;
      comps[count++] = params->lod_replace;

      smp_flags.pplod = true;
      smp_flags.lod_mode = PCO_LOD_MODE_REPLACE;
   } else if (params->lod_ddx) {
      lod_present = true;

      for (unsigned c = 0; c < params->lod_ddx->num_components; ++c) {
         comps[count++] = nir_channel(b, params->lod_ddx, c);
         comps[count++] = nir_channel(b, params->lod_ddy, c);
      }

      smp_flags.lod_mode = PCO_LOD_MODE_GRADIENTS;
   }

   /* Emit address override (if present). */
   assert(!!params->addr_lo == !!params->addr_hi);
   if (params->addr_lo) {
      /* Set a per-pixel lod bias of 0 if none has been set yet. */
      if (!lod_present) {
         comps[count++] = nir_imm_int(b, 0);
         smp_flags.pplod = true;
         smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
         lod_present = true;
      }

      comps[count++] = params->addr_lo;
      comps[count++] = params->addr_hi;

      smp_flags.tao = true;
   }

   /* Emit lookup options (if present). */
   if (params->offset || params->ms_index) {
      nir_def *lookup = nir_imm_int(b, 0);

      if (params->offset) {
         const unsigned packed_offset_start[] = { ROGUE_SMP_LOOKUP_U_OFF_START,
                                                  ROGUE_SMP_LOOKUP_V_OFF_START,
                                                  ROGUE_SMP_LOOKUP_W_OFF_START };
         const unsigned packed_offset_size[] = { ROGUE_SMP_LOOKUP_U_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_V_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_W_OFF_BITS };

         for (unsigned c = 0; c < params->offset->num_components; ++c) {
            lookup = nir_bitfield_insert(b,
                                         lookup,
                                         nir_channel(b, params->offset, c),
                                         nir_imm_int(b, packed_offset_start[c]),
                                         nir_imm_int(b, packed_offset_size[c]));
         }

         smp_flags.soo = true;
      }

      if (params->ms_index) {
         lookup =
            nir_bitfield_insert(b,
                                lookup,
                                params->ms_index,
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_START),
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_BITS));

         smp_flags.sno = true;
      }

      comps[count++] = lookup;
   }

   /* Emit write data (if present). */
   if (params->write_data) {
      for (unsigned c = 0; c < params->write_data->num_components; ++c)
         comps[count++] = nir_channel(b, params->write_data, c);

      smp_flags.wrt = true;
   }

   /* Pad out the rest of the data words. */
   assert(count <= NIR_MAX_VEC_COMPONENTS);

   nir_def *undef = nir_undef(b, 1, 32);
   for (unsigned c = count; c < ARRAY_SIZE(comps); ++c)
      comps[c] = undef;

   nir_def *smp_data = nir_vec(b, comps, ARRAY_SIZE(comps));

   if (params->sample_coeffs) {
      assert(!params->sample_raw);
      assert(!params->sample_components);
      assert(!params->write_data);

      nir_def *def = nir_smp_coeffs_pco(b,
                                        smp_data,
                                        params->tex_state,
                                        params->smp_state,
                                        .smp_flags_pco = smp_flags._,
                                        .range = count);

      return nir_def_as_intrinsic(def);
   }

   if (params->sample_raw) {
      assert(!params->sample_coeffs);
      assert(params->sample_components >= 1 && params->sample_components <= 4);
      assert(!params->write_data);

      nir_def *def = nir_smp_raw_pco(b,
                                     smp_data,
                                     params->tex_state,
                                     params->smp_state,
                                     .smp_flags_pco = smp_flags._,
                                     .range = count,
                                     .enabled_channels = params->sample_components);

      return nir_def_as_intrinsic(def);
   }

   if (params->write_data) {
      assert(!params->sample_coeffs);
      assert(!params->sample_raw);
      assert(!params->sample_components);

      return nir_smp_write_pco(b,
                               smp_data,
                               params->tex_state,
                               params->smp_state,
                               .smp_flags_pco = smp_flags._,
                               .range = count);
   }

   assert(!params->sample_coeffs);
   assert(!params->sample_raw);
   assert(!params->write_data);

   if (!params->sample_components)
      params->sample_components = 4;

   nir_def *def = nir_smp_pco(b,
                              params->sample_components,
                              smp_data,
                              params->tex_state,
                              params->smp_state,
                              .smp_flags_pco = smp_flags._,
                              .range = count);

   return nir_def_as_intrinsic(def);
}

static nir_def *
lower_tex_gather(nir_builder *b, nir_tex_instr *tex, nir_def *raw_data)
{
   assert(!nir_tex_instr_has_explicit_tg4_offsets(tex));

#define TG4_SEL(sample) (((sample) * (tex->component + 1)) + tex->component)
   unsigned swiz[] = { TG4_SEL(2), TG4_SEL(3), TG4_SEL(1), TG4_SEL(0) };
#undef TG4_SEL

   return nir_swizzle(b, raw_data, swiz, ARRAY_SIZE(swiz));
}

/* Puts the texel pairs of a gather in a mirrored period back in coordinate
 * order (usclib_tex_flip_npot_mirrored()).
 */
static nir_def *lower_tex_gather_mirrored(nir_builder *b,
                                          nir_def *data,
                                          nir_def *tex_state,
                                          nir_def *smp_state,
                                          nir_def *coords)
{
   static const unsigned swap_u[] = { 1, 0, 3, 2 };
   static const unsigned swap_v[] = { 3, 2, 1, 0 };

   nir_def *mirrored =
      usclib_tex_flip_npot_mirrored(b, tex_state, smp_state, coords);

   data = nir_bcsel(b,
                    nir_test_mask(b, mirrored, 1),
                    nir_swizzle(b, data, swap_u, ARRAY_SIZE(swap_u)),
                    data);

   return nir_bcsel(b,
                    nir_test_mask(b, mirrored, 2),
                    nir_swizzle(b, data, swap_v, ARRAY_SIZE(swap_v)),
                    data);
}

static nir_def *lower_tex_shadow(nir_builder *b,
                                 nir_def *data,
                                 nir_def *comparator,
                                 nir_def *compare_op)
{
   nir_def *result_comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned u = 0; u < data->num_components; ++u) {
      result_comps[u] =
         nir_alphatst_pco(b, nir_channel(b, data, u), comparator, compare_op);
   }

   return nir_vec(b, result_comps, data->num_components);
}

/* Emits the sample of a texture instruction other than an LOD query. */
static nir_def *emit_tex_sample(nir_builder *b,
                                nir_tex_instr *tex,
                                pco_smp_params params,
                                nir_def *float_coords,
                                nir_def *tex_meta,
                                bool use_int_coords,
                                bool is_2d_view_of_3d,
                                pco_data *data,
                                const struct pvr_device_info *dev_info)
{
   nir_def *result;
   nir_intrinsic_instr *smp;

   switch (tex->op) {
   case nir_texop_txf:
   case nir_texop_txf_ms:
      params.nncoords = !use_int_coords;

      /* Without integer coordinates the texel is looked up at unnormalized
       * float ones, which are taken at the texel's centre: at its edge the
       * lookup can go to the texel before it, and coordinates that come from
       * a float, folded from f2i and i2f into ftrunc(), can be -0.0, which
       * the texture unit takes for a negative one.
       */
      if (!use_int_coords) {
         /* process_coords() left the array index out of them. */
         params.coords = nir_fadd_imm(b, params.coords, 0.5f);
      }
      FALLTHROUGH;

   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txd:
   case nir_texop_txl:
      params.sample_components = tex->def.num_components;
      smp = pco_emit_nir_smp(b, &params);
      result = &smp->def;
      break;

   case nir_texop_tg4: {
      /* A 2D view of a 3D image is sampled as 3D, with its slice as the
       * third coordinate.
       */
      const bool fix_mirrored =
         !PVR_HAS_FEATURE(dev_info, tpu_image_state_v2) &&
         (tex->sampler_dim == GLSL_SAMPLER_DIM_2D || is_2d_view_of_3d);

      /* These cores add a texel offset after mirroring, so the offset goes
       * into the coordinates, which is the same for the other address modes.
       */
      if (fix_mirrored && params.offset) {
         nir_def *size =
            nir_channels(b, tex_meta, BITFIELD_RANGE(PCO_IMAGE_META_SIZE_X, 2));
         nir_def *offset = nir_i2f32(b, nir_trim_vector(b, params.offset, 2));
         nir_def *xy =
            nir_ffma(b,
                     offset,
                     nir_frcp(b, nir_u2f32(b, nir_trim_vector(b, size, 2))),
                     nir_trim_vector(b, float_coords, 2));

         float_coords =
            nir_vector_insert_imm(b, float_coords, nir_channel(b, xy, 0), 0);
         float_coords =
            nir_vector_insert_imm(b, float_coords, nir_channel(b, xy, 1), 1);
         params.coords = float_coords;
         params.offset = NULL;
      }

      params.sample_raw = true;
      params.sample_components = tex->component + 1;
      smp = pco_emit_nir_smp(b, &params);
      result = lower_tex_gather(b, tex, &smp->def);

      if (fix_mirrored) {
         result =
            lower_tex_gather_mirrored(b,
                                      result,
                                      params.tex_state,
                                      params.smp_state,
                                      nir_trim_vector(b, float_coords, 2));
         data->common.uses.usclib = true;
      }
      break;
   }

   default:
      UNREACHABLE("");
   }

   nir_intrinsic_set_access(smp, (enum gl_access_qualifier)tex->backend_flags);

   return result;
}

/* frame_buffer_compression, bit 55 of image word 1. */
#define TEX_STATE_DW3_FBC BITFIELD_BIT(55 - 32)

/* In sampler word 0: addrmode_u (bits 41-43), addrmode_v (44-46) and
 * addrmode_w (56-58), of which CLAMP_TO_BORDER and OGL_CLAMP have bit 2 set;
 * magfilter (36-37), minfilter (38-39) and non_normalized_coords (49).
 */
#define SMP_STATE_DW1_BORDER_U BITFIELD_BIT(43 - 32)
#define SMP_STATE_DW1_BORDER_V BITFIELD_BIT(46 - 32)
#define SMP_STATE_DW1_BORDER_W BITFIELD_BIT(58 - 32)
#define SMP_STATE_DW1_MAGFILTER_SHIFT (36 - 32)
#define SMP_STATE_DW1_MINFILTER_SHIFT (38 - 32)
#define SMP_STATE_DW1_NNCOORDS BITFIELD_BIT(49 - 32)

/* In sampler word 0: dadjust (bits 0-12, the LOD bias, 5.8 with 4095 for 0),
 * minlod (13-22) and maxlod (23-32, both 4.6), anisoctl (33-35) and mipfilter
 * (40).
 */
#define SMP_STATE_DW0_DADJUST_BITS 13
#define SMP_STATE_DADJUST_ZERO 4095
#define SMP_STATE_DADJUST_MAX 8191
#define SMP_STATE_DADJUST_FRAC_BITS 8
#define SMP_STATE_DW0_MINLOD_SHIFT 13
#define SMP_STATE_DW0_MAXLOD_SHIFT 23
#define SMP_STATE_LOD_BITS 10
#define SMP_STATE_LOD_FRAC_BITS 6
#define SMP_STATE_DW1_MAXLOD_HI BITFIELD_BIT(32 - 32)
#define SMP_STATE_DW1_ANISOCTL BITFIELD_RANGE(33 - 32, 3)
#define SMP_STATE_DW1_MIPFILTER BITFIELD_BIT(40 - 32)

static nir_def *
insert_bits(nir_builder *b, nir_def *base, nir_def *value, unsigned offset,
            unsigned bits)
{
   const uint32_t mask = BITFIELD_MASK(bits);

   return nir_ior(b,
                  nir_iand_imm(b, base, ~(mask << offset)),
                  nir_ishl_imm(b, nir_iand_imm(b, value, mask), offset));
}

/* The sampler words of a sample at a constant LOD.
 *
 * The texture unit takes a sample with an LOD of its own (pplod) at a fraction
 * of its rate. Instead the sampler's LOD range is narrowed to the LOD such a
 * sample gets: the LOD plus the sampler's bias, plus the half that the hardware
 * adds for nearest mipmaps before it clamps (quirk 51025), clamped to the
 * sampler's range, all in the 4.6 format of the range. Whatever LOD the texture
 * unit derives is then clamped to it. Unless the words are a gather's, whose
 * footprint is bilinear, both filters become the one that LOD selects, as the
 * texture unit picks one by its LOD before the clamp; anisotropy is off, as for
 * a sample with an LOD of its own.
 */
static nir_def *smp_state_fixed_lod(nir_builder *b,
                                    nir_def *smp_state,
                                    float lod,
                                    bool gather,
                                    const struct pvr_device_info *dev_info)
{
   const unsigned frac = SMP_STATE_LOD_FRAC_BITS;
   nir_def *dw0 = nir_channel(b, smp_state, 0);
   nir_def *dw1 = nir_channel(b, smp_state, 1);

   nir_def *bias =
      nir_iadd_imm(b,
                   nir_ubitfield_extract_imm(b, dw0, 0, SMP_STATE_DW0_DADJUST_BITS),
                   -SMP_STATE_DADJUST_ZERO);
   bias = nir_ishr_imm(
      b,
      nir_iadd_imm(b, bias, 1 << (SMP_STATE_DADJUST_FRAC_BITS - frac - 1)),
      SMP_STATE_DADJUST_FRAC_BITS - frac);

   nir_def *min_lod = nir_ubitfield_extract_imm(b,
                                                dw0,
                                                SMP_STATE_DW0_MINLOD_SHIFT,
                                                SMP_STATE_LOD_BITS);
   nir_def *max_lod = nir_ior(
      b,
      nir_ushr_imm(b, dw0, SMP_STATE_DW0_MAXLOD_SHIFT),
      nir_ishl_imm(b,
                   nir_iand_imm(b, dw1, SMP_STATE_DW1_MAXLOD_HI),
                   32 - SMP_STATE_DW0_MAXLOD_SHIFT));

   nir_def *rounding = nir_imm_int(b, 0);
   if (PVR_HAS_QUIRK(dev_info, 51025)) {
      rounding = nir_bcsel(b,
                           nir_test_mask(b, dw1, SMP_STATE_DW1_MIPFILTER),
                           nir_imm_int(b, 0),
                           nir_imm_int(b, 1 << (frac - 1)));
   }

   /* Beyond the range of both fields; the clamp below gives the same level. */
   lod = CLAMP(lod, -32.0f, 32.0f);
   nir_def *level = nir_iadd_imm(b, nir_iadd(b, bias, rounding),
                                 (int)_mesa_lroundevenf(lod * (1 << frac)));
   level = nir_imin(b, nir_imax(b, level, min_lod), max_lod);

   dw0 = insert_bits(b, dw0, level, SMP_STATE_DW0_MINLOD_SHIFT,
                     SMP_STATE_LOD_BITS);
   dw0 = insert_bits(b, dw0, level, SMP_STATE_DW0_MAXLOD_SHIFT,
                     32 - SMP_STATE_DW0_MAXLOD_SHIFT);
   dw1 = nir_ior(b,
                 nir_iand_imm(b, dw1,
                              ~(SMP_STATE_DW1_MAXLOD_HI | SMP_STATE_DW1_ANISOCTL)),
                 nir_ushr_imm(b, level, 32 - SMP_STATE_DW0_MAXLOD_SHIFT));

   if (!gather) {
      /* Magnified where the LOD without the rounding is 0 or below. */
      nir_def *magnified = nir_ige(b, rounding, level);
      nir_def *filter = nir_bcsel(
         b,
         magnified,
         nir_ubitfield_extract_imm(b, dw1, SMP_STATE_DW1_MAGFILTER_SHIFT, 2),
         nir_ubitfield_extract_imm(b, dw1, SMP_STATE_DW1_MINFILTER_SHIFT, 2));

      dw1 = insert_bits(b, dw1, filter, SMP_STATE_DW1_MAGFILTER_SHIFT, 2);
      dw1 = insert_bits(b, dw1, filter, SMP_STATE_DW1_MINFILTER_SHIFT, 2);
   }

   smp_state = nir_vector_insert_imm(b, smp_state, dw0, 0);
   return nir_vector_insert_imm(b, smp_state, dw1, 1);
}

/* The sampler words of a sample with a constant LOD bias: the bias added to
 * the sampler's own, which the texture unit adds to the LOD it derives, so that
 * the sample needs no per-pixel bias (pplod).
 */
static nir_def *
smp_state_add_bias(nir_builder *b, nir_def *smp_state, float bias)
{
   nir_def *dw0 = nir_channel(b, smp_state, 0);
   nir_def *dadjust =
      nir_ubitfield_extract_imm(b, dw0, 0, SMP_STATE_DW0_DADJUST_BITS);

   bias = CLAMP(bias, -32.0f, 32.0f);
   dadjust = nir_iadd_imm(
      b,
      dadjust,
      (int)_mesa_lroundevenf(bias * (1 << SMP_STATE_DADJUST_FRAC_BITS)));
   dadjust = nir_imin(b,
                      nir_imax(b, dadjust, nir_imm_int(b, 0)),
                      nir_imm_int(b, SMP_STATE_DADJUST_MAX));

   dw0 = insert_bits(b, dw0, dadjust, 0, SMP_STATE_DW0_DADJUST_BITS);
   return nir_vector_insert_imm(b, smp_state, dw0, 0);
}

/* The value of a constant LOD or bias source, as a float. */
static bool tex_src_const_float(nir_tex_instr *tex,
                                nir_def *def,
                                nir_tex_src_type src_type,
                                float *value)
{
   nir_scalar scalar = nir_get_scalar(def, 0);
   if (!nir_scalar_is_const(scalar))
      return false;

   *value = tex_src_is_float(tex, src_type) ? nir_scalar_as_float(scalar)
                                            : (float)nir_scalar_as_int(scalar);
   return !isnan(*value);
}

/* Whether a texture instruction can sample a compressed image: those are 2D
 * images of one level and layer in colour formats that are not integer.
 */
static bool tex_may_sample_fbc(const nir_tex_instr *tex,
                               const struct pvr_device_info *dev_info,
                               bool is_2d_view_of_3d)
{
   if (PVR_HAS_FEATURE(dev_info, tpu_image_state_v2))
      return false;

   if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D || is_2d_view_of_3d ||
       tex->is_shadow ||
       nir_alu_type_get_base_type(tex->dest_type) != nir_type_float) {
      return false;
   }

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_txf:
   case nir_texop_tg4:
      return true;

   default:
      return false;
   }
}

/* The sampler words of a sample with its border address modes clamped to the
 * edge where the image is compressed: CLAMP_TO_BORDER (4) becomes
 * CLAMP_TO_EDGE (2).
 */
static nir_def *
fbc_border_to_edge(nir_builder *b, nir_def *tex_state, nir_def *smp_state)
{
   nir_def *fbc =
      nir_test_mask(b, nir_channel(b, tex_state, 3), TEX_STATE_DW3_FBC);
   nir_def *smp_dw1 = nir_channel(b, smp_state, 1);
   nir_def *border_bits = nir_iand_imm(
      b,
      smp_dw1,
      SMP_STATE_DW1_BORDER_U | SMP_STATE_DW1_BORDER_V | SMP_STATE_DW1_BORDER_W);

   border_bits = nir_bcsel(b, fbc, border_bits, nir_imm_int(b, 0));

   nir_def *edge_dw1 =
      nir_ixor(b,
               smp_dw1,
               nir_ior(b, border_bits, nir_ushr_imm(b, border_bits, 1)));

   return nir_vector_insert_imm(b, smp_state, edge_dw1, 1);
}

/* A sample of a compressed image through a combined image sampler with a
 * border address mode.
 *
 * The texture unit finds the header of a compressed tile from the texel's
 * coordinates before it applies a border mode: in a border mode it returns 0
 * for a compressed image, and outside it reads memory before the image's
 * headers. The driver writes such samplers with the border modes clamped to
 * the edge, and in the meta words the bits it changed and the border colour as
 * the view reads it. The sample is taken clamped to the edge, and the border
 * colour takes the part of the filter's footprint that lies outside.
 *
 * Where add is true, the image is one whose border colour the border table
 * holds only roughly (an ETC2 block): the sample keeps its border modes, and
 * the difference to the exact colour is added to the part outside.
 */
static nir_def *lower_tex_fbc_border(nir_builder *b,
                                     nir_tex_instr *tex,
                                     const pco_smp_params *params,
                                     nir_def *axes,
                                     nir_def *add,
                                     nir_def *edge_smp_state,
                                     nir_def *border_rg,
                                     nir_def *border_ba,
                                     nir_def *float_coords,
                                     nir_def *tex_meta,
                                     bool use_int_coords,
                                     pco_data *data,
                                     const struct pvr_device_info *dev_info)
{
   nir_def *smp_dw1 = nir_channel(b, params->smp_state, 1);

   pco_smp_params edge = *params;
   edge.smp_state = edge_smp_state;

   nir_def *texel = emit_tex_sample(b,
                                    tex,
                                    edge,
                                    float_coords,
                                    tex_meta,
                                    use_int_coords,
                                    false,
                                    data,
                                    dev_info);

   /* The border colour as the view reads it, which the driver keeps in the
    * sampler's meta words in half floats.
    */
   nir_def *border =
      nir_vec4(b,
               nir_channel(b, nir_unpack_half_2x16(b, border_rg), 0),
               nir_channel(b, nir_unpack_half_2x16(b, border_rg), 1),
               nir_channel(b, nir_unpack_half_2x16(b, border_ba), 0),
               nir_channel(b, nir_unpack_half_2x16(b, border_ba), 1));
   if (tex->op != nir_texop_tg4)
      border = nir_trim_vector(b, border, tex->def.num_components);

   if (texel->bit_size != 32)
      border = nir_f2fN(b, border, texel->bit_size);

   nir_def *size =
      nir_channels(b, tex_meta, BITFIELD_RANGE(PCO_IMAGE_META_SIZE_X, 2));
   nir_def *border_u = nir_test_mask(b, axes, SMP_STATE_DW1_BORDER_U);
   nir_def *border_v = nir_test_mask(b, axes, SMP_STATE_DW1_BORDER_V);

   /* The coordinates in texels. */
   nir_def *fsize = nir_u2f32(b, size);
   nir_def *xy = nir_trim_vector(b, params->coords, 2);
   if (params->proj)
      xy = nir_fdiv(b, xy, params->proj);

   nir_def *nncoords = nir_test_mask(b, smp_dw1, SMP_STATE_DW1_NNCOORDS);
   nir_def *scale = nir_bcsel(b, nncoords, nir_imm_vec2(b, 1.0f, 1.0f), fsize);
   nir_def *uv = nir_fmul(b, xy, scale);
   if (params->offset)
      uv = nir_fadd(b, uv, nir_i2f32(b, nir_trim_vector(b, params->offset, 2)));

   nir_def *u = nir_channel(b, uv, 0);
   nir_def *v = nir_channel(b, uv, 1);
   nir_def *w = nir_channel(b, fsize, 0);
   nir_def *h = nir_channel(b, fsize, 1);

   if (tex->op == nir_texop_tg4) {
      /* The texels in the order of a gather: (i0, j1), (i1, j1), (i1, j0),
       * (i0, j0).
       */
      nir_def *i0 = nir_ffloor(b, nir_fadd_imm(b, u, -0.5f));
      nir_def *j0 = nir_ffloor(b, nir_fadd_imm(b, v, -0.5f));
      nir_def *i1 = nir_fadd_imm(b, i0, 1.0f);
      nir_def *j1 = nir_fadd_imm(b, j0, 1.0f);

      nir_def *in_i[2], *in_j[2];
      nir_def *is[2] = { i0, i1 }, *js[2] = { j0, j1 };
      for (unsigned i = 0; i < 2; i++) {
         in_i[i] = nir_ior(
            b,
            nir_inot(b, border_u),
            nir_iand(b, nir_fge_imm(b, is[i], 0.0f), nir_flt(b, is[i], w)));
         in_j[i] = nir_ior(
            b,
            nir_inot(b, border_v),
            nir_iand(b, nir_fge_imm(b, js[i], 0.0f), nir_flt(b, js[i], h)));
      }

      static const unsigned tap_i[] = { 0, 1, 1, 0 };
      static const unsigned tap_j[] = { 1, 1, 0, 0 };
      nir_def *colour = nir_channel(b, border, tex->component);
      nir_def *comps[4];
      for (unsigned t = 0; t < 4; t++) {
         nir_def *tap = nir_channel(b, texel, t);
         nir_def *outside = nir_bcsel(b, add, nir_fadd(b, tap, colour), colour);
         comps[t] = nir_bcsel(b,
                              nir_iand(b, in_i[tap_i[t]], in_j[tap_j[t]]),
                              tap,
                              outside);
      }

      return nir_vec(b, comps, 4);
   }

   /* The filter: the minification one where the level of detail is above 0,
    * that is where the larger squared derivative in texels is above
    * 2^(-2 bias).
    */
   nir_def *magfilter =
      nir_ubitfield_extract_imm(b, smp_dw1, SMP_STATE_DW1_MAGFILTER_SHIFT, 2);
   nir_def *minfilter =
      nir_ubitfield_extract_imm(b, smp_dw1, SMP_STATE_DW1_MINFILTER_SHIFT, 2);

   nir_def *minified;
   if (params->lod_replace) {
      minified = nir_fgt_imm(b, params->lod_replace, 0.0f);
   } else if (!params->lod_ddx &&
              b->shader->info.stage != MESA_SHADER_FRAGMENT) {
      /* Implicit derivatives are those of a level of detail of 0 there. */
      minified = params->lod_bias ? nir_fgt_imm(b, params->lod_bias, 0.0f)
                                  : nir_imm_false(b);
   } else {
      nir_def *dx, *dy;
      if (params->lod_ddx) {
         dx = nir_fmul(b, nir_trim_vector(b, params->lod_ddx, 2), scale);
         dy = nir_fmul(b, nir_trim_vector(b, params->lod_ddy, 2), scale);
      } else {
         nir_def *in_xy = nir_trim_vector(b, params->coords, 2);
         dx = nir_fmul(b, nir_ddx(b, in_xy), scale);
         dy = nir_fmul(b, nir_ddy(b, in_xy), scale);
      }

      nir_def *m = nir_fmax(b, nir_fdot2(b, dx, dx), nir_fdot2(b, dy, dy));
      nir_def *threshold =
         params->lod_bias
            ? nir_fexp2(b, nir_fmul_imm(b, params->lod_bias, -2.0f))
            : nir_imm_float(b, 1.0f);
      minified = nir_flt(b, threshold, m);
   }

   /* Anything but POINT (0) filters between texels. */
   nir_def *linear =
      nir_ine_imm(b, nir_bcsel(b, minified, minfilter, magfilter), 0);

   /* The part of the footprint inside, per axis: fsat(min(c + kl,
    * size + kr - c) * g) is the bilinear ramp with kl = kr = 0.5 and g = 1,
    * and for point sampling a step with a large g, kl = 1 / g and kr = 0,
    * which takes the texel at c = 0 and not the one at c = size. An axis
    * without a border mode is inside.
    */
   nir_def *g = nir_bcsel(b,
                          linear,
                          nir_imm_float(b, 1.0f),
                          nir_imm_float(b, 1048576.0f));
   nir_def *kl = nir_bcsel(b,
                           linear,
                           nir_imm_float(b, 0.5f),
                           nir_imm_float(b, 1.0f / 1048576.0f));
   nir_def *kr =
      nir_bcsel(b, linear, nir_imm_float(b, 0.5f), nir_imm_float(b, 0.0f));
   nir_def *uv_k = nir_fadd(b, uv, kl);
   nir_def *far_k = nir_fsub(b, nir_fadd(b, fsize, kr), uv);
   nir_def *ramp = nir_fsat(b, nir_fmul(b, nir_fmin(b, uv_k, far_k), g));
   nir_def *open = nir_vec2(b,
                            nir_b2f32(b, nir_inot(b, border_u)),
                            nir_b2f32(b, nir_inot(b, border_v)));
   ramp = nir_fmax(b, ramp, open);
   nir_def *cover =
      nir_fmul(b, nir_channel(b, ramp, 0), nir_channel(b, ramp, 1));

   if (texel->bit_size != 32)
      cover = nir_f2fN(b, cover, texel->bit_size);

   /* Exact at both ends: the texel where all of it is inside, the border
    * colour where none is. A sample that kept its border modes has the
    * table's colour in the part outside already.
    */
   nir_def *keep =
      nir_bcsel(b, add, nir_imm_floatN_t(b, 1.0, texel->bit_size), cover);

   nir_def *mixed =
      nir_ffma(b,
               texel,
               keep,
               nir_fmul(b, border, nir_fadd_imm(b, nir_fneg(b, cover), 1.0f)));

   /* Wholly outside, the border colour whatever the texel at the edge: an
    * infinity times 0 would give NaN.
    */
   return nir_bcsel(b,
                    nir_iand(b, nir_feq_imm(b, cover, 0.0), nir_inot(b, add)),
                    border,
                    mixed);
}

/**
 * \brief Lowers a texture instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] instr NIR texture instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool lower_tex(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;

   unsigned tex_desc_set;
   unsigned tex_binding;
   pco_unpack_desc(tex->texture_index, &tex_desc_set, &tex_binding);

   unsigned smp_desc_set;
   unsigned smp_binding;
   pco_unpack_desc(tex->sampler_index, &smp_desc_set, &smp_binding);

   bool hw_array_support = false;
   bool hw_int_support =
      PCO_DEBUG(INT_SMP)
         ? PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)
         : false;

   b->cursor = nir_before_instr(&tex->instr);

   /* Process tex sources, build up the smp flags and data words. */
   BITSET_DECLARE(tex_src_set, nir_num_tex_src_types) = { 0 };
   nir_def *tex_srcs[nir_num_tex_src_types];
   pco_smp_params params = {
      .dest_type = tex->dest_type,
      .sampler_dim = tex->sampler_dim,
   };

   for (unsigned s = 0; s < nir_num_tex_src_types; ++s)
      if ((tex_srcs[s] = get_src_def(tex, s)) != NULL)
         BITSET_SET(tex_src_set, s);

   nir_def *tex_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend1)) {
      tex_elem = tex_srcs[nir_tex_src_backend1];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend1);
   }

   nir_def *smp_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend2)) {
      smp_elem = tex_srcs[nir_tex_src_backend2];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend2);
   }

   /* A fetch from level 0 goes through the point sampler that clamps the LOD
    * to 0, without an LOD of its own: the TPU takes longer over a sample with
    * a per-pixel LOD.
    */
   if (tex->op == nir_texop_txf && tex->sampler_dim != GLSL_SAMPLER_DIM_BUF &&
       BITSET_TEST(tex_src_set, nir_tex_src_lod) &&
       nir_src_is_zero(nir_src_for_ssa(tex_srcs[nir_tex_src_lod]))) {
      smp_desc_set = PCO_POINT_SAMPLER;
      smp_binding = PCO_POINT_SAMPLER;
      smp_elem = nir_imm_int(b, PCO_POINT_SAMPLER_LOD0);
      BITSET_CLEAR(tex_src_set, nir_tex_src_lod);

      data->common.uses.point_sampler = true;
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               tex_elem,
                                               .desc_set = tex_desc_set,
                                               .binding = tex_binding);

   nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                             PCO_IMAGE_META_COUNT,
                                             tex_elem,
                                             .desc_set = tex_desc_set,
                                             .binding = tex_binding);

   if (nir_tex_instr_is_query(tex) && tex->op != nir_texop_lod)
      return lower_tex_query_basic(b, tex, tex_state, tex_meta, data);

   nir_def *smp_state =
      nir_load_smp_state_pco(b,
                             ROGUE_NUM_TEXSTATE_DWORDS,
                             smp_elem,
                             .desc_set = smp_desc_set,
                             .binding = smp_binding,
                             .flags = tex->op == nir_texop_tg4);

   params.tex_state = tex_state;
   params.smp_state = smp_state;

   bool is_cube_array = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
                        tex->is_array;
   bool is_2d_view_of_3d = false;
   bool index_lookup = false;

   /* Special case, override buffers to be 2D. */
   if ((tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) &&
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      assert(!tex_src_is_float(tex, nir_tex_src_coord));

      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      params.sampler_dim = tex->sampler_dim;
      tex_srcs[nir_tex_src_coord] =
         nir_vec2(b,
                  nir_umod_imm(b, tex_srcs[nir_tex_src_coord], 8192),
                  nir_udiv_imm(b, tex_srcs[nir_tex_src_coord], 8192));

      /* Without extended integer lookup, buffer views are set up for index
       * lookup, which takes integer coordinates.
       */
      index_lookup = !PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup);
   } else if (data->common.sampler_2d_view_of_3d &&
              tex->op != nir_texop_lod &&
              tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array) {
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      params.sampler_dim = tex->sampler_dim;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                tex_elem,
                                                .desc_set = tex_desc_set,
                                                .binding = tex_binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      if (tex_src_is_float(tex, nir_tex_src_coord))
         z_slice = nir_i2f32(b, z_slice);

      tex_srcs[nir_tex_src_coord] =
         nir_pad_vector(b, tex_srcs[nir_tex_src_coord], 3);
      tex_srcs[nir_tex_src_coord] =
         nir_vector_insert_imm(b, tex_srcs[nir_tex_src_coord], z_slice, 2);

      is_2d_view_of_3d = true;
   }

   assert((BITSET_TEST(tex_src_set, nir_tex_src_bias) +
           BITSET_TEST(tex_src_set, nir_tex_src_lod) +
           BITSET_TEST(tex_src_set, nir_tex_src_ddx)) < 2);

   /* A constant LOD or bias goes into the sampler words instead of the sample,
    * in fragment shaders only: a gather of a compute shader without an LOD of
    * its own locks up the GPU. The variant that filters the border of
    * compressed images itself picks its filter by the sample's LOD and keeps
    * it too.
    */
   const bool fbc_border_variant =
      tex_may_sample_fbc(tex, dev_info, is_2d_view_of_3d) &&
      (data->common.fbc_border || PCO_DEBUG(FBC_BORDER));
   const bool lod_in_words = b->shader->info.stage == MESA_SHADER_FRAGMENT &&
                             !fbc_border_variant;
   float const_lod;

   bool lod_set = false;
   if (tex->op == nir_texop_txb && lod_in_words &&
       BITSET_TEST(tex_src_set, nir_tex_src_bias) &&
       tex_src_const_float(tex,
                           tex_srcs[nir_tex_src_bias],
                           nir_tex_src_bias,
                           &const_lod)) {
      smp_state = smp_state_add_bias(b, smp_state, const_lod);
      params.smp_state = smp_state;
      BITSET_CLEAR(tex_src_set, nir_tex_src_bias);
   } else if (tex->op == nir_texop_txl && lod_in_words &&
              BITSET_TEST(tex_src_set, nir_tex_src_lod) &&
              tex_src_const_float(tex,
                                  tex_srcs[nir_tex_src_lod],
                                  nir_tex_src_lod,
                                  &const_lod)) {
      smp_state = smp_state_fixed_lod(b, smp_state, const_lod, false, dev_info);
      params.smp_state = smp_state;
      BITSET_CLEAR(tex_src_set, nir_tex_src_lod);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_bias)) {
      params.lod_bias = tex_src_is_float(tex, nir_tex_src_bias)
                           ? tex_srcs[nir_tex_src_bias]
                           : nir_i2f32(b, tex_srcs[nir_tex_src_bias]);

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_bias);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_lod)) {
      params.lod_replace = tex_src_is_float(tex, nir_tex_src_lod)
                              ? tex_srcs[nir_tex_src_lod]
                              : nir_i2f32(b, tex_srcs[nir_tex_src_lod]);

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_lod);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_ddx)) {
      assert(BITSET_TEST(tex_src_set, nir_tex_src_ddy));
      assert(tex_src_is_float(tex, nir_tex_src_ddx) &&
             tex_src_is_float(tex, nir_tex_src_ddy));

      params.lod_ddx = tex_srcs[nir_tex_src_ddx];
      params.lod_ddy = tex_srcs[nir_tex_src_ddy];

      if (is_2d_view_of_3d) {
         params.lod_ddx = nir_pad_vector(b, params.lod_ddx, 3);
         params.lod_ddx =
            nir_vector_insert_imm(b, params.lod_ddx, nir_imm_int(b, 0), 2);

         params.lod_ddy = nir_pad_vector(b, params.lod_ddy, 3);
         params.lod_ddy =
            nir_vector_insert_imm(b, params.lod_ddy, nir_imm_int(b, 0), 2);
      }

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddx);
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddy);
   }

   /* Disable integer coordinate support if LOD is present due to lack of
    * clamping in this scenario.
    */
   if (lod_set)
      hw_int_support = false;

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   process_coords(b,
                  tex->is_array && tex->op != nir_texop_lod,
                  tex_src_is_float(tex, nir_tex_src_coord),
                  tex_srcs[nir_tex_src_coord],
                  &float_coords,
                  &int_coords,
                  &float_array_index,
                  &int_array_index);

   bool use_int_coords = !tex_src_is_float(tex, nir_tex_src_coord) &&
                         (hw_int_support || index_lookup);

   params.int_mode = use_int_coords && hw_int_support;

   assert(BITSET_TEST(tex_src_set, nir_tex_src_coord));
   if (BITSET_TEST(tex_src_set, nir_tex_src_coord)) {
      params.coords = use_int_coords ? int_coords : float_coords;
      BITSET_CLEAR(tex_src_set, nir_tex_src_coord);
   }

   nir_def *proj = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_projector)) {
      assert(tex_src_is_float(tex, nir_tex_src_projector));
      proj = tex_srcs[nir_tex_src_projector];
      params.proj = use_int_coords ? nir_f2i32(b, proj) : proj;
      BITSET_CLEAR(tex_src_set, nir_tex_src_projector);
   }

   if (tex->op == nir_texop_tg4 && lod_in_words) {
      assert(!lod_set);
      smp_state = smp_state_fixed_lod(b, smp_state, 0.0f, true, dev_info);
      params.smp_state = smp_state;
   } else if (tex->op == nir_texop_tg4) {
      assert(!lod_set);
      params.lod_replace = nir_imm_int(b, 0);
      lod_set = true;
   }

   if (!lod_set && is_2d_view_of_3d) {
      params.lod_bias = nir_imm_int(b, 0);
      lod_set = true;
   }

   if (tex->is_array && tex->op != nir_texop_lod) {
      if (hw_array_support) {
         params.array_index = int_array_index;
         UNREACHABLE("Hardware support for array indexing not implemented");
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);
         if (is_cube_array)
            array_index = nir_imul_imm(b, array_index, 6);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   tex_elem,
                                                   .desc_set = tex_desc_set,
                                                   .binding = tex_binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr = usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_offset)) {
      params.offset = tex_srcs[nir_tex_src_offset];
      BITSET_CLEAR(tex_src_set, nir_tex_src_offset);
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_ms_index)) {
      params.ms_index = tex_srcs[nir_tex_src_ms_index];
      BITSET_CLEAR(tex_src_set, nir_tex_src_ms_index);
   }

   /* Shadow comparator. */
   nir_def *comparator = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_comparator)) {
      comparator = tex_srcs[nir_tex_src_comparator];

      if (proj)
         comparator = nir_fdiv(b, comparator, proj);

      BITSET_CLEAR(tex_src_set, nir_tex_src_comparator);
   }

   assert(BITSET_IS_EMPTY(tex_src_set));

   /* These cores mirror an axis of a size that is not a power of two before
    * they add a texel offset, and clamp the sum. A texture of one level takes
    * the offset in its coordinates instead, as gathers do (below); with more
    * levels the offset is in texels of the level sampled, so it is turned
    * around in mirrored periods, where it would go the other way, and only
    * within the offset of a period's edge the texels clamp where they should
    * mirror.
    */
   if (!PVR_HAS_FEATURE(dev_info, tpu_image_state_v2) && params.offset &&
       (tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
        tex->op == nir_texop_txl || tex->op == nir_texop_txd) &&
       (tex->sampler_dim == GLSL_SAMPLER_DIM_2D || is_2d_view_of_3d)) {
      nir_def *xy = nir_trim_vector(b, float_coords, 2);
      nir_def *offset = nir_trim_vector(b, params.offset, 2);
      nir_def *size = nir_channels(b,
                                   tex_meta,
                                   BITFIELD_RANGE(PCO_IMAGE_META_SIZE_X, 2));
      nir_def *one_level =
         nir_ieq_imm(b, nir_channel(b, tex_meta, PCO_IMAGE_META_LEVELS), 1);

      /* The offset in projected coordinates. */
      nir_def *shift = nir_fdiv(b,
                                nir_i2f32(b, offset),
                                nir_u2f32(b, nir_trim_vector(b, size, 2)));
      if (proj)
         shift = nir_fmul(b, shift, proj);

      nir_def *mirrored =
         usclib_tex_flip_npot_mirrored(b,
                                       tex_state,
                                       smp_state,
                                       proj ? nir_fdiv(b, xy, proj) : xy);
      nir_def *turned =
         nir_vec2(b,
                  nir_bcsel(b,
                            nir_test_mask(b, mirrored, 1),
                            nir_ineg(b, nir_channel(b, offset, 0)),
                            nir_channel(b, offset, 0)),
                  nir_bcsel(b,
                            nir_test_mask(b, mirrored, 2),
                            nir_ineg(b, nir_channel(b, offset, 1)),
                            nir_channel(b, offset, 1)));

      xy = nir_bcsel(b, one_level, nir_fadd(b, xy, shift), xy);
      offset = nir_bcsel(b, one_level, nir_imm_ivec2(b, 0, 0), turned);

      float_coords =
         nir_vector_insert_imm(b, float_coords, nir_channel(b, xy, 0), 0);
      float_coords =
         nir_vector_insert_imm(b, float_coords, nir_channel(b, xy, 1), 1);
      params.coords = float_coords;
      params.offset =
         nir_pad_vector_imm_int(b, offset, 0, params.offset->num_components);
      data->common.uses.usclib = true;
   }

   nir_def *result;
   if (tex->op == nir_texop_lod) {
      params.sample_coeffs = true;
      nir_intrinsic_instr *smp = pco_emit_nir_smp(b, &params);
      nir_intrinsic_set_access(smp,
                               (enum gl_access_qualifier)tex->backend_flags);
      result =
         lower_tex_query_lod(b, float_coords, &smp->def, &params, data, ctx);
   } else if (tex_may_sample_fbc(tex, dev_info, is_2d_view_of_3d) &&
              !data->common.fbc_border && !PCO_DEBUG(FBC_BORDER) &&
              (smp_desc_set != tex_desc_set || smp_binding != tex_binding)) {
      /* The driver writes combined image samplers of compressed images with
       * their border modes clamped to the edge; a separate sampler meets the
       * image only here. These are descriptor words alone, which the
       * preamble computes where the descriptors' indices are constant.
       */
      params.smp_state = fbc_border_to_edge(b, tex_state, smp_state);
      result = emit_tex_sample(b,
                               tex,
                               params,
                               float_coords,
                               tex_meta,
                               use_int_coords,
                               is_2d_view_of_3d,
                               data,
                               dev_info);
   } else if (tex_may_sample_fbc(tex, dev_info, is_2d_view_of_3d) &&
              (data->common.fbc_border || PCO_DEBUG(FBC_BORDER))) {
      /* Texel fetches take no border colour of their own sampler. */
      const bool combined = smp_desc_set == tex_desc_set &&
                            smp_binding == tex_binding &&
                            tex->op != nir_texop_txf;

      if (combined) {
         /* The driver wrote the sampler words of a compressed image with
          * its border modes clamped to the edge, and in the meta words the
          * bits it changed and the border colour as the view reads it; of an
          * image whose border colour the table holds roughly, the border
          * mode bits and the colour's error.
          */
         nir_def *meta =
            nir_load_smp_meta_pco(b,
                                  3,
                                  smp_elem,
                                  .desc_set = smp_desc_set,
                                  .binding = smp_binding,
                                  .component = PCO_SAMPLER_META_FBC_BORDER);
         nir_def *axes =
            nir_iand_imm(b,
                         nir_channel(b, meta, 0),
                         SMP_STATE_DW1_BORDER_U | SMP_STATE_DW1_BORDER_V);
         nir_def *add = nir_test_mask(b,
                                      nir_channel(b, meta, 0),
                                      PCO_SAMPLER_FBC_BORDER_ADD);

         /* Without a branch: the variant is for draws pairing compressed
          * images with border samplers, and inside a branch the helper
          * invocations of a quad would not run, whose coordinates the
          * derivatives need. Elsewhere the part outside is 0.
          */
         result = lower_tex_fbc_border(b,
                                       tex,
                                       &params,
                                       axes,
                                       add,
                                       smp_state,
                                       nir_channel(b, meta, 1),
                                       nir_channel(b, meta, 2),
                                       float_coords,
                                       tex_meta,
                                       use_int_coords,
                                       data,
                                       dev_info);
      } else {
         /* A separate sampler meets the image only here, so there is no
          * border colour for its view: clamped to the edge, as outside the
          * variant.
          */
         params.smp_state = fbc_border_to_edge(b, tex_state, smp_state);
         result = emit_tex_sample(b,
                                  tex,
                                  params,
                                  float_coords,
                                  tex_meta,
                                  use_int_coords,
                                  is_2d_view_of_3d,
                                  data,
                                  dev_info);
      }
   } else {
      result = emit_tex_sample(b,
                               tex,
                               params,
                               float_coords,
                               tex_meta,
                               use_int_coords,
                               is_2d_view_of_3d,
                               data,
                               dev_info);
   }

   if (tex->is_shadow) {
      nir_def *compare_op =
         nir_load_smp_meta_pco(b,
                               1,
                               smp_elem,
                               .desc_set = smp_desc_set,
                               .binding = smp_binding,
                               .component = PCO_SAMPLER_META_COMPARE_OP);

      /*
       * From the Vulkan 1.4.339 spec, 17.2.4. Depth Compare Operation:
       *
       * "If the image being sampled has an unsigned normalized fixed-point
       * format, then Dref is clamped to [0,1] before the compare operation."
       *
       * -> Clamp the comparator to the range 0.0 - 1.0 for unorm formats.
       */

      nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);
      nir_def *is_unorm = nir_ubitfield_extract_imm(b, pck_info, 8, 1);
      is_unorm = nir_ine_imm(b, is_unorm, 0);

      comparator = nir_bcsel(b, is_unorm, nir_fsat(b, comparator), comparator);

      result = lower_tex_shadow(b, result, comparator, compare_op);
   }
   nir_def_rewrite_uses(&tex->def, result);
   return true;
}

/**
 * \brief Texture lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \param[in] ctx PCO compiler context.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_tex(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
   };

   return nir_shader_tex_pass(shader,
                              lower_tex,
                              nir_metadata_none,
                              &state);
}

static enum util_format_type nir_type_to_util_type(nir_alu_type nir_type)
{
   switch (nir_alu_type_get_base_type(nir_type)) {
   case nir_type_int:
      return UTIL_FORMAT_TYPE_SIGNED;

   case nir_type_uint:
      return UTIL_FORMAT_TYPE_UNSIGNED;

   case nir_type_float:
      return UTIL_FORMAT_TYPE_FLOAT;

   default:
      break;
   }

   UNREACHABLE("Unsupported nir_alu_type.");
}

static enum pipe_format nir_type_to_pipe_format(nir_alu_type nir_type,
                                                unsigned num_components)
{
   enum util_format_type format_type = nir_type_to_util_type(nir_type);
   unsigned bits = nir_alu_type_get_type_size(nir_type);
   bool pure_integer = format_type != UTIL_FORMAT_TYPE_FLOAT;

   return util_format_get_array(format_type,
                                bits,
                                num_components,
                                false,
                                pure_integer);
}

struct nonatomic_ctx {
   unsigned desc_set;
   unsigned binding;
   bool has_nonatomic_io;
};

static bool check_nonatomic_io(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
      break;

   default:
      return false;
   }

   struct nonatomic_ctx *ctx = cb_data;

   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   unsigned desc_set = nir_scalar_as_uint(scalar);
   if (desc_set != ctx->desc_set)
      return false;

   scalar = nir_scalar_resolved(intr->src[0].ssa, 1);
   unsigned binding = nir_scalar_as_uint(scalar);
   if (binding != ctx->binding)
      return false;

   ctx->has_nonatomic_io = true;

   return false;
}

static bool
image_desc_has_nonatomic_io(nir_shader *shader, unsigned desc_set, unsigned binding)
{
   struct nonatomic_ctx ctx = {
      .desc_set = desc_set,
      .binding = binding,
      .has_nonatomic_io = false,
   };

   nir_shader_intrinsics_pass(shader,
                              check_nonatomic_io,
                              nir_metadata_none,
                              &ctx);

   return ctx.has_nonatomic_io;
}

static bool
lower_image(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;

   b->cursor = nir_before_instr(&intr->instr);

   bool ia = false;
   nir_def *lod = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
      lod = intr->src[3].ssa;
      break;

   case nir_intrinsic_image_deref_store:
      lod = intr->src[4].ssa;
      break;

   case nir_intrinsic_image_deref_size:
      lod = intr->src[1].ssa;
      break;

   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      lod = nir_imm_int(b, 0);
      break;

   case nir_intrinsic_image_deref_input_attachment_load:
   case nir_intrinsic_image_deref_depth_input_attachment_load:
   case nir_intrinsic_image_deref_stencil_input_attachment_load:
      ia = true;
      lod = nir_imm_int(b, 0);
      break;

   default:
      return false;
   }

   enum glsl_sampler_dim image_dim = nir_intrinsic_image_dim(intr);
   bool is_array = nir_intrinsic_image_array(intr);
   enum pipe_format format = nir_intrinsic_format(intr);

   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   unsigned desc_set = nir_scalar_as_uint(scalar);

   scalar = nir_scalar_resolved(intr->src[0].ssa, 1);
   unsigned binding = nir_scalar_as_uint(scalar);

   nir_def *elem = nir_channel(b, intr->src[0].ssa, 2);

   if (intr->intrinsic == nir_intrinsic_image_deref_size) {
      if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(intr->def.num_components == 1);
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);
         nir_def *buf_elems =
            nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         nir_def_rewrite_uses(&intr->def, buf_elems);
         nir_instr_remove(&intr->instr);
         return true;
      }

      nir_def *tex_state = nir_load_tex_state_pco(b,
                                                  ROGUE_NUM_TEXSTATE_DWORDS,
                                                  elem,
                                                  .desc_set = desc_set,
                                                  .binding = binding);

      nir_def *num_comps = nir_imm_int(b, intr->def.num_components);
      nir_def *dim = nir_imm_int(b, image_dim);
      nir_def *is_array_ = nir_imm_bool(b, is_array);
      nir_def *is_image = nir_imm_bool(b, true);
      nir_def *size_comps = usclib_tex_state_size(b,
                                                  tex_state,
                                                  num_comps,
                                                  dim,
                                                  is_array_,
                                                  is_image,
                                                  lod);

      data->common.uses.usclib = true;

      nir_def *image_size =
         nir_trim_vector(b, size_comps, intr->def.num_components);

      if (data->common.image_sliced_view_of_3d &&
          image_dim == GLSL_SAMPLER_DIM_3D) {
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *z_slice_pck =
            nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
         nir_def *z_count =
            nir_ubitfield_extract_imm(b,
                                      z_slice_pck,
                                      PVR_SLICED_VIEW_COUNT_OFFSET,
                                      PVR_SLICED_VIEW_COUNT_LENGTH);
         image_size = nir_vector_insert_imm(b, image_size, z_count, 2);
      }

      nir_def_rewrite_uses(&intr->def, image_size);
      nir_instr_remove(&intr->instr);
      return true;
   }

   bool is_load = intr->intrinsic == nir_intrinsic_image_deref_load ||
      intr->intrinsic == nir_intrinsic_image_deref_input_attachment_load ||
      intr->intrinsic == nir_intrinsic_image_deref_depth_input_attachment_load ||
      intr->intrinsic == nir_intrinsic_image_deref_stencil_input_attachment_load;
   nir_alu_type type = nir_type_invalid;
   if (is_load)
      type = nir_intrinsic_dest_type(intr);
   else if (intr->intrinsic == nir_intrinsic_image_deref_store)
      type = nir_intrinsic_src_type(intr);

   bool msaa = image_dim == GLSL_SAMPLER_DIM_MS ||
               image_dim == GLSL_SAMPLER_DIM_SUBPASS_MS;

   nir_def *coords = intr->src[1].ssa;
   nir_def *sample_index = msaa ? intr->src[2].ssa : NULL;

   nir_def *write_data = intr->intrinsic == nir_intrinsic_image_deref_store
                            ? intr->src[3].ssa
                            : NULL;

   bool hw_array_support = false;
   bool hw_int_support =
      PCO_DEBUG(INT_SMP)
         ? PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)
         : false;

    if (data->common.image_sliced_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_3D) {
      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      nir_def *z_slice_pck = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
      nir_def *z_offset =
         nir_ubitfield_extract_imm(b,
               z_slice_pck,
               PVR_SLICED_VIEW_OFFSET_OFFSET,
               PVR_SLICED_VIEW_OFFSET_LENGTH);

      nir_def *z = nir_channel(b, coords, 2);
      z = nir_iadd(b, z, z_offset);
      coords = nir_vector_insert_imm(b, coords, z, 2);
   }

   if (write_data) {
      assert(intr->num_components == 4);
      assert(write_data->num_components == 4);

      if (format != PIPE_FORMAT_NONE) {
         const struct util_format_description *desc =
            util_format_description(format);

         /* The texture unit keeps the low bits of an integer that does not
          * fit the channel; clamp it to the channel's range, as the
          * conversion of an integer to a narrower one does.
          */
         if (util_format_is_pure_integer(format) &&
             util_format_get_max_channel_size(format) < 32) {
            const bool is_uint = util_format_is_pure_uint(format);
            nir_def *comps[4];

            for (unsigned c = 0; c < 4; c++) {
               const unsigned size =
                  c < desc->nr_channels ? desc->channel[c].size : 32;
               comps[c] = nir_channel(b, write_data, c);

               if (size >= 32)
                  continue;

               if (is_uint) {
                  comps[c] =
                     nir_umin(b, comps[c], nir_imm_int(b, u_uintN_max(size)));
               } else {
                  comps[c] = nir_imax(
                     b,
                     nir_imin(b, comps[c], nir_imm_int(b, u_intN_max(size))),
                     nir_imm_int(b, u_intN_min(size)));
               }
            }

            write_data = nir_vec(b, comps, 4);
         }

         enum pipe_format data_format =
            nir_type_to_pipe_format(type, desc->nr_channels);

         if (format != data_format) {
            bool scale = false;
            bool roundzero = false;
            bool split = false;
            enum pco_pck_format pck_format =
               pco_pipe_to_pck_format(format, &scale, &roundzero, &split);

            if (pck_format != ~0) {
               if (split) {
                  nir_def *lower =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b0011),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);
                  nir_def *upper =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b1100),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);

                  write_data = nir_vec4(b,
                                        nir_channel(b, lower, 0),
                                        nir_channel(b, lower, 1),
                                        nir_channel(b, upper, 0),
                                        nir_channel(b, upper, 1));
               } else {
                  write_data = nir_pck_prog_pco(b,
                                                write_data,
                                                nir_imm_int(b, pck_format),
                                                .scale = scale,
                                                .roundzero = roundzero);
               }
            }
         }
      } else {
         /* Formatless write. */
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);

         /* Integers clamped to the range of channels of fewer than 32 bits,
          * which the texture unit would keep the low bits of.
          */
         if (nir_alu_type_get_base_type(type) == nir_type_int ||
             nir_alu_type_get_base_type(type) == nir_type_uint) {
            const bool is_sint =
               nir_alu_type_get_base_type(type) == nir_type_int;
            nir_def *int_clamp =
               nir_ubitfield_extract_imm(b,
                                         pck_info,
                                         PVR_PCK_INFO_INT_CLAMP_OFFSET,
                                         PVR_PCK_INFO_INT_CLAMP_LENGTH);
            nir_def *clamped;

            nir_push_if(b, nir_ine_imm(b, int_clamp, 0));
            {
               nir_def *comps[4];

               for (unsigned c = 0; c < 4; c++) {
                  nir_def *size =
                     nir_ubitfield_extract_imm(b,
                                               pck_info,
                                               PVR_PCK_INFO_INT_SIZE_OFFSET(c),
                                               PVR_PCK_INFO_INT_SIZE_LENGTH);
                  nir_def *value = nir_channel(b, write_data, c);
                  nir_def *has_size = nir_ine_imm(b, size, 0);

                  if (is_sint) {
                     /* (1 << (size - 1)) - 1 and its negation minus 1. */
                     nir_def *max = nir_iadd_imm(
                        b,
                        nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, size, -1)),
                        -1);
                     nir_def *min = nir_isub(b, nir_ineg(b, max), nir_imm_int(b, 1));
                     value = nir_bcsel(b,
                                       has_size,
                                       nir_imax(b, nir_imin(b, value, max), min),
                                       value);
                  } else {
                     nir_def *max =
                        nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), size), -1);
                     value =
                        nir_bcsel(b, has_size, nir_umin(b, value, max), value);
                  }

                  comps[c] = value;
               }

               clamped = nir_vec(b, comps, 4);
            }
            nir_pop_if(b, NULL);
            write_data = nir_if_phi(b, clamped, write_data);
         }

         nir_def *pck_format =
            nir_ubitfield_extract_imm(b,
                                      pck_info,
                                      PVR_PCK_INFO_FORMAT_OFFSET,
                                      PVR_PCK_INFO_FORMAT_LENGTH);
         nir_def *pck_skip = nir_ieq_imm(b, pck_format, PVR_PCK_FORMAT_INVALID);
         nir_def *pck_swap_rb =
            nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SWAP_RB_OFFSET, 1);
         pck_swap_rb = nir_ine_imm(b, pck_swap_rb, 0);
         write_data = nir_bcsel(b,
                                pck_swap_rb,
                                nir_swizzle(b, write_data, (unsigned[]){ 2, 1, 0, 3 }, 4),
                                write_data);
         nir_def *pck_split =
            nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SPLIT_OFFSET, 1);
         pck_split = nir_ine_imm(b, pck_split, 0);
         nir_def *pck_scale =
            nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SCALE_OFFSET, 1);
         pck_scale = nir_ine_imm(b, pck_scale, 0);
         /* nir_def *pck_roundzero = nir_ubitfield_extract_imm(b, pck_info,
          * PVR_PCK_INFO_ROUNDZERO_OFFSET,
          * 1); */
         /* pck_roundzero = nir_ine_imm(b, pck_roundzero, 0); */

         /* TODO: ideally would like for only 4 regs to be used, since only one
          * of these code paths is going to be taken... look into conditional
          * execution instead
          */
         /* TODO: probably nicest to do this in uscgen? */

         nir_def *write_data_scale =
            nir_pck_prog_pco(b, write_data, pck_format, .scale = true);
         nir_def *write_data_noscale =
            nir_pck_prog_pco(b, write_data, pck_format, .scale = false);

         nir_def *split_lower_scale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b0011),
                             pck_format,
                             .scale = true);
         nir_def *split_upper_scale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b1100),
                             pck_format,
                             .scale = true);
         nir_def *write_data_split_scale =
            nir_vec4(b,
                     nir_channel(b, split_lower_scale, 0),
                     nir_channel(b, split_lower_scale, 1),
                     nir_channel(b, split_upper_scale, 0),
                     nir_channel(b, split_upper_scale, 1));

         nir_def *split_lower_noscale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b0011),
                             pck_format,
                             .scale = false);
         nir_def *split_upper_noscale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b1100),
                             pck_format,
                             .scale = false);
         nir_def *write_data_split_noscale =
            nir_vec4(b,
                     nir_channel(b, split_lower_noscale, 0),
                     nir_channel(b, split_lower_noscale, 1),
                     nir_channel(b, split_upper_noscale, 0),
                     nir_channel(b, split_upper_noscale, 1));

         nir_def *write_data_split = nir_bcsel(b,
                                               pck_scale,
                                               write_data_split_scale,
                                               write_data_split_noscale);

         nir_def *write_data_unsplit =
            nir_bcsel(b, pck_scale, write_data_scale, write_data_noscale);

         write_data = nir_bcsel(
            b,
            pck_skip,
            write_data,
            nir_bcsel(b, pck_split, write_data_split, write_data_unsplit));
      }
   }

   /* Without extended integer lookup, storage images and texel buffers are
    * set up for index lookup, which takes integer coordinates; input
    * attachments are not.
    */
   bool index_lookup =
      !ia && !PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup);

   if (ia) {
      assert(!is_array);

      bool onchip = intr->src[0].ssa->num_components == 4;

      if (onchip) {
         unsigned ia_idx = nir_src_comp_as_uint(intr->src[0], 3);
         nir_def *loaded_ia = nir_load_output(b,
                                              intr->def.num_components,
                                              intr->def.bit_size,
                                              nir_imm_int(b, 0),
                                              .base = ia_idx,
                                              .component = 0,
                                              .dest_type = nir_intrinsic_dest_type(intr),
                                              .io_semantics.location = FRAG_RESULT_COLOR,
                                              .io_semantics.num_slots = 1/*,
                                              .io_semantics.fb_fetch_output = true*/);
         nir_def_rewrite_uses(&intr->def, loaded_ia);
         nir_instr_remove(&intr->instr);
         return true;
      }
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               elem,
                                               .desc_set = desc_set,
                                               .binding = binding);

   unsigned num_coord_comps = nir_image_intrinsic_coord_components(intr);
   if (coords)
      coords = nir_trim_vector(b, coords, num_coord_comps);

   if (intr->intrinsic == nir_intrinsic_image_deref_atomic ||
       intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
      nir_atomic_op atomic_op = nir_intrinsic_atomic_op(intr);

      assert(util_format_is_plain(format));

      /* xchg doesn't care about format/type. */
      assert(util_format_is_pure_integer(format) ||
             atomic_op == nir_atomic_op_xchg);

      assert(util_format_get_nr_components(format) == 1);
      assert(util_format_get_blockwidth(format) == 1);
      assert(util_format_get_blockheight(format) == 1);
      assert(util_format_get_blockdepth(format) == 1);
      assert(util_format_get_blocksize(format) == sizeof(uint32_t));

      if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
         image_dim = GLSL_SAMPLER_DIM_2D;
         is_array = true;
      } else if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         image_dim = GLSL_SAMPLER_DIM_1D;
      }

      nir_def *twiddled_offset = NULL;
      nir_def *array_index = NULL;
      switch (image_dim) {
      case GLSL_SAMPLER_DIM_1D: {
         twiddled_offset = nir_channel(b, coords, 0);
         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));
         if (is_array)
            array_index = nir_channel(b, coords, 1);
         break;
      }

      case GLSL_SAMPLER_DIM_2D: {
         /* Calculate untwiddled offset. */
         nir_def *num_comps = nir_imm_int(b, 2);
         nir_def *dim = nir_imm_int(b, image_dim);
         nir_def *_is_array = nir_imm_bool(b, is_array);
         nir_def *is_image = nir_imm_bool(b, true);
         nir_def *size_comps = usclib_tex_state_size(b,
                                                     tex_state,
                                                     num_comps,
                                                     dim,
                                                     _is_array,
                                                     is_image,
                                                     lod);

         twiddled_offset = usclib_twiddle2d(b,
                                            nir_channels(b, coords, 0b11),
                                            nir_channels(b, size_comps, 0b11));
         data->common.uses.usclib = true;

         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         if (is_array)
            array_index = nir_channel(b, coords, 2);

         break;
      }

      case GLSL_SAMPLER_DIM_3D: {
         assert(!is_array);

         /* Calculate untwiddled offset. */
         nir_def *num_comps = nir_imm_int(b, 3);
         nir_def *dim = nir_imm_int(b, image_dim);
         nir_def *_is_array = nir_imm_bool(b, is_array);
         nir_def *is_image = nir_imm_bool(b, true);
         nir_def *size_comps = usclib_tex_state_size(b,
                                                     tex_state,
                                                     num_comps,
                                                     dim,
                                                     _is_array,
                                                     is_image,
                                                     lod);

         twiddled_offset = usclib_twiddle3d(b, coords, size_comps);
         data->common.uses.usclib = true;

         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         break;
      }

      default:
         UNREACHABLE("");
      }

      assert(twiddled_offset);

      if (is_array) {
         assert(array_index);
         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);
         twiddled_offset = nir_iadd(b, twiddled_offset, array_offset);
      }

      /* Offset the address by the co-ordinates. */
      nir_def *base_addr = usclib_tex_state_address(b, tex_state);
      nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
      nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

      nir_def *addr =
         nir_uadd64_32(b, base_addr_lo, base_addr_hi, twiddled_offset);

      nir_def *addr_lo = nir_channel(b, addr, 0);
      nir_def *addr_hi = nir_channel(b, addr, 1);

      if (intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
         nir_def *compare = intr->src[3].ssa;
         nir_def *dma_data = intr->src[4].ssa;

         nir_def *addr_data = nir_vec4(b, addr_lo, addr_hi, compare, dma_data);

         nir_def *atomic_swap = nir_global_atomic_swap_pco(
            b,
            intr->num_components,
            addr_data,
            .access = nir_intrinsic_access(intr),
            .atomic_op = atomic_op);
         nir_def_rewrite_uses(&intr->def, atomic_swap);
         nir_instr_remove(&intr->instr);

         if (image_desc_has_nonatomic_io(b->shader, desc_set, binding))
            nir_dma_flush_pco(b, addr);

         return true;
      }

      nir_def *dma_data = intr->src[3].ssa;

      nir_def *addr_data = nir_vec3(b, addr_lo, addr_hi, dma_data);

      data->common.uses.usclib = true;

      nir_def *atomic =
         nir_global_atomic_pco(b,
                               intr->num_components,
                               addr_data,
                               .access = nir_intrinsic_access(intr),
                               .atomic_op = atomic_op);
      nir_def_rewrite_uses(&intr->def, atomic);
      nir_instr_remove(&intr->instr);

      if (image_desc_has_nonatomic_io(b->shader, desc_set, binding))
         nir_dma_flush_pco(b, addr);

      return true;
   }

   unsigned smp_desc = ia ? PCO_IA_SAMPLER : PCO_POINT_SAMPLER;
   nir_def *smp_state = nir_load_smp_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               nir_imm_int(b, 0),
                                               .desc_set = smp_desc,
                                               .binding = smp_desc);

   /* Without enhanced border colours, the TPU writes a texel stored out of
    * bounds into the border colour table, where the application's samplers
    * then read it; such stores are dropped instead.
    */
   bool bounds_check = intr->intrinsic == nir_intrinsic_image_deref_store &&
                       !PVR_HAS_FEATURE(dev_info, tpu_border_colour_enhanced);
   nir_def *buf_index = NULL;

   /* Special case, override buffers to be 2D. */
   if (image_dim == GLSL_SAMPLER_DIM_BUF) {
      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      buf_index = coords;
      coords = nir_iadd(b,
                        coords,
                        nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_OFFSET));

      image_dim = GLSL_SAMPLER_DIM_2D;
      coords = nir_vec2(b,
                        nir_umod_imm(b, coords, 8192),
                        nir_udiv_imm(b, coords, 8192));
   }
   /* Special case; lower image cube to arrayed 2d textures. */
   else if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      is_array = true;
   } else if (ia) {
      nir_variable *pos = nir_get_variable_with_location(b->shader,
                                                         nir_var_shader_in,
                                                         VARYING_SLOT_POS,
                                                         glsl_vec4_type());
      pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

      nir_def *frag_coords = nir_load_input(b,
                                            2,
                                            32,
                                            nir_imm_int(b, 0),
                                            .dest_type = nir_type_float32,
                                            .io_semantics = (nir_io_semantics){
                                               .location = VARYING_SLOT_POS,
                                               .num_slots = 1,
                                            });

      frag_coords = nir_f2i32(b, frag_coords);
      coords = nir_iadd(b, frag_coords, coords);

      nir_def *layer = nir_load_layer_id(b);

      /* Use the view index instead if we're in multiview. */
      if (data->common.multiview) {
         assert(data->fs.view_index_slot >= VARYING_SLOT_VAR0 &&
                data->fs.view_index_slot < VARYING_SLOT_MAX);
         layer = nir_load_input(b,
                                1,
                                32,
                                nir_imm_int(b, 0),
                                .dest_type = nir_type_uint32,
                                .io_semantics = (nir_io_semantics){
                                   .location = data->fs.view_index_slot,
                                   .num_slots = 1,
                                });

         nir_variable *view_index_var =
            nir_get_variable_with_location(b->shader,
                                           nir_var_shader_in,
                                           data->fs.view_index_slot,
                                           glsl_uint_type());

         view_index_var->data.interpolation = INTERP_MODE_FLAT;
      }

      coords = nir_pad_vector(b, coords, 3);
      coords = nir_vector_insert_imm(b, coords, layer, 2);
      is_array = true;
   } else if (data->common.image_2d_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_2D && !is_array) {
      image_dim = GLSL_SAMPLER_DIM_3D;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      coords = nir_pad_vector(b, coords, 3);
      coords = nir_vector_insert_imm(b, coords, z_slice, 2);
   }

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   num_coord_comps = process_coords(b,
                                    is_array,
                                    false,
                                    coords,
                                    &float_coords,
                                    &int_coords,
                                    &float_array_index,
                                    &int_array_index);

   pco_smp_params params = {
      .tex_state = tex_state,
      .smp_state = smp_state,

      .dest_type = type,

      .sampler_dim = image_dim,

      .nncoords = !hw_int_support && !index_lookup,
      .coords = hw_int_support || index_lookup ? int_coords : float_coords,

      .ms_index = sample_index,

      .write_data = write_data,

      .lod_replace = lod,

      .sample_components = is_load ? intr->def.num_components : 0,
      .int_mode = hw_int_support,
   };

   if (is_array) {
      if (hw_array_support) {
         params.array_index = int_array_index;
         UNREACHABLE("Hardware support for array indexing not implemented");
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr = usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   nir_def *in_bounds = NULL;
   if (bounds_check) {
      if (buf_index) {
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);
         nir_def *buf_elems =
            nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);

         in_bounds = nir_ult(b, buf_index, buf_elems);
      } else {
         nir_def *size = usclib_tex_state_size(b,
                                               tex_state,
                                               nir_imm_int(b, num_coord_comps),
                                               nir_imm_int(b, image_dim),
                                               nir_imm_bool(b, false),
                                               nir_imm_bool(b, true),
                                               lod);
         size = nir_trim_vector(b, size, num_coord_comps);
         in_bounds = nir_ball(b, nir_ult(b, int_coords, size));

         if (is_array) {
            nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
            in_bounds = nir_iand(b,
                                 in_bounds,
                                 nir_uge(b, array_max, int_array_index));
         }

         data->common.uses.usclib = true;
      }

      nir_push_if(b, in_bounds);
   }

   nir_intrinsic_instr *smp = pco_emit_nir_smp(b, &params);

   nir_intrinsic_set_access(smp, nir_intrinsic_access(intr));

   if (in_bounds)
      nir_pop_if(b, NULL);

   if (is_load) {
      nir_def_rewrite_uses(&intr->def, &smp->def);
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_instr_remove(&intr->instr);
   return true;
}

bool pco_nir_lower_images(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
   };

   return nir_shader_intrinsics_pass(shader,
                                     lower_image,
                                     nir_metadata_none,
                                     &state);
}

/**
 * \brief Lowers a texel fetch so that it returns zero out of bounds.
 *
 * \param[in] b NIR builder.
 * \param[in] tex NIR texture instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool lower_robust_txf(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   if (tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms)
      return false;

   /* Texel buffers are for robust buffer access. */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
   nir_def *offset = nir_get_tex_src(tex, nir_tex_src_offset);
   if (offset) {
      offset = nir_pad_vector_imm_int(b, offset, 0, coord->num_components);
      coord = nir_iadd(b, coord, offset);
   }

   nir_def *lod = nir_get_tex_src(tex, nir_tex_src_lod);
   if (!lod)
      lod = nir_imm_int(b, 0);

   /* The size of the level fetched from, layers included. */
   nir_def *size = nir_build_texture_query(b,
                                           tex,
                                           nir_texop_txs,
                                           tex->coord_components,
                                           nir_type_int32,
                                           false,
                                           true);
   nir_tex_instr *txs = nir_def_as_tex(size);
   nir_src_rewrite(&txs->src[nir_tex_instr_src_index(txs, nir_tex_src_lod)].src,
                   lod);

   nir_def *in_bounds = nir_ball(b, nir_ult(b, coord, size));

   if (tex->op == nir_texop_txf_ms) {
      nir_def *samples = nir_build_texture_query(b,
                                                 tex,
                                                 nir_texop_texture_samples,
                                                 1,
                                                 nir_type_int32,
                                                 false,
                                                 false);
      nir_def *sample = nir_get_tex_src(tex, nir_tex_src_ms_index);
      in_bounds = nir_iand(b, in_bounds, nir_ult(b, sample, samples));
   } else {
      nir_def *levels = nir_build_texture_query(b,
                                                tex,
                                                nir_texop_query_levels,
                                                1,
                                                nir_type_int32,
                                                false,
                                                false);
      in_bounds = nir_iand(b, in_bounds, nir_ult(b, lod, levels));
   }

   nir_def *zero = nir_imm_zero(b, tex->def.num_components, tex->def.bit_size);

   nir_push_if(b, in_bounds);
   nir_instr_remove(&tex->instr);
   nir_builder_instr_insert(b, &tex->instr);
   nir_pop_if(b, NULL);

   nir_def *phi = nir_if_phi(b, &tex->def, zero);

   /* The uses of the fetch take the phi, which itself keeps the fetch. */
   nir_def_rewrite_uses(&tex->def, phi);
   nir_phi_src *phi_src =
      nir_phi_get_src_from_block(nir_def_as_phi(phi), tex->instr.block);
   nir_src_rewrite(&phi_src->src, &tex->def);

   return true;
}

/**
 * \brief Returns what robustImageAccess2 reads out of bounds: zeros, with ones
 * for the components that the format lacks, which the texture state's swizzle
 * gives a constant one.
 *
 * \param[in] b NIR builder.
 * \param[in,out] data Shader data.
 * \param[in] tex_state Texture state words.
 * \param[in] def The read's result.
 * \param[in] type The read's result type.
 * \return The value read out of bounds.
 */
static nir_def *format_zeros(nir_builder *b,
                             pco_data *data,
                             nir_def *tex_state,
                             nir_def *def,
                             nir_alu_type type)
{
   data->common.uses.usclib = true;
   nir_def *ones = usclib_tex_state_swizzle_ones(b, tex_state);

   nir_def *one = nir_alu_type_get_base_type(type) == nir_type_float
                     ? nir_imm_floatN_t(b, 1.0, def->bit_size)
                     : nir_imm_intN_t(b, 1, def->bit_size);
   nir_def *zero = nir_imm_zero(b, 1, def->bit_size);

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < def->num_components; c++)
      comps[c] = nir_bcsel(b, nir_ine_imm(b, nir_channel(b, ones, c), 0), one, zero);

   return nir_vec(b, comps, def->num_components);
}

/**
 * \brief Bounds checks an image load without a format as robustImageAccess2
 * asks: out of bounds it reads zeros, with ones for the components that the
 * image's format lacks.
 *
 * Which those are is known only from the descriptor: the texture state's
 * swizzle gives them a constant one.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool
lower_robust_image_load2(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   pco_data *data = cb_data;

   if (intr->intrinsic != nir_intrinsic_image_deref_load ||
       nir_intrinsic_format(intr) != PIPE_FORMAT_NONE) {
      return false;
   }

   enum glsl_sampler_dim image_dim = nir_intrinsic_image_dim(intr);
   bool is_array = nir_intrinsic_image_array(intr);

   /* Input attachments are always in bounds, and storage images are not
    * multisampled.
    */
   if (image_dim == GLSL_SAMPLER_DIM_SUBPASS ||
       image_dim == GLSL_SAMPLER_DIM_SUBPASS_MS ||
       image_dim == GLSL_SAMPLER_DIM_MS) {
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *index = intr->src[0].ssa;
   unsigned desc_set = nir_scalar_as_uint(nir_scalar_resolved(index, 0));
   unsigned binding = nir_scalar_as_uint(nir_scalar_resolved(index, 1));
   nir_def *elem = nir_channel(b, index, 2);

   /* The size of a cube is that of a face; the coordinates count faces. */
   unsigned num_coords = nir_image_intrinsic_coord_components(intr);
   unsigned size_comps = num_coords;
   if (image_dim == GLSL_SAMPLER_DIM_CUBE && !is_array)
      --size_comps;

   nir_def *size = nir_image_deref_size(b,
                                        size_comps,
                                        32,
                                        index,
                                        nir_imm_int(b, 0),
                                        .image_dim = image_dim,
                                        .image_array = is_array);

   if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *faces = is_array ? nir_imul_imm(b, nir_channel(b, size, 2), 6)
                                : nir_imm_int(b, 6);
      size = nir_vec3(b, nir_channel(b, size, 0), nir_channel(b, size, 1), faces);
   }

   nir_def *coords = nir_trim_vector(b, intr->src[1].ssa, num_coords);
   nir_def *in_bounds = nir_ball(b, nir_ult(b, coords, size));

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               elem,
                                               .desc_set = desc_set,
                                               .binding = binding);
   nir_def *oob_value = format_zeros(b,
                                     data,
                                     tex_state,
                                     &intr->def,
                                     nir_intrinsic_dest_type(intr));

   nir_push_if(b, in_bounds);
   nir_instr_remove(&intr->instr);
   nir_builder_instr_insert(b, &intr->instr);
   nir_pop_if(b, NULL);

   nir_def *phi = nir_if_phi(b, &intr->def, oob_value);

   /* The uses of the load take the phi, which itself keeps the load. */
   nir_def_rewrite_uses(&intr->def, phi);
   nir_phi_src *phi_src =
      nir_phi_get_src_from_block(nir_def_as_phi(phi), intr->instr.block);
   nir_src_rewrite(&phi_src->src, &intr->def);

   return true;
}

/**
 * \brief Lowers image loads without a format for robustImageAccess2.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_robust_image_loads2(nir_shader *shader, pco_data *data)
{
   return nir_shader_intrinsics_pass(shader,
                                     lower_robust_image_load2,
                                     nir_metadata_none,
                                     data);
}

/**
 * \brief Bounds checks a texel fetch as robustImageAccess2 asks: out of bounds
 * it reads zeros, with ones for the components that the format lacks.
 *
 * \param[in] b NIR builder.
 * \param[in] tex NIR texture instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool lower_robust_txf2(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   pco_data *data = cb_data;

   if (tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms)
      return false;

   /* Texel buffers are for robust buffer access. */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
      return false;

   unsigned desc_set;
   unsigned binding;
   pco_unpack_desc(tex->texture_index, &desc_set, &binding);

   b->cursor = nir_before_instr(&tex->instr);

   nir_def *elem = nir_get_tex_src(tex, nir_tex_src_backend1);
   if (!elem)
      elem = nir_imm_int(b, 0);

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               elem,
                                               .desc_set = desc_set,
                                               .binding = binding);
   nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                             PCO_IMAGE_META_COUNT,
                                             elem,
                                             .desc_set = desc_set,
                                             .binding = binding);

   nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
   nir_def *offset = nir_get_tex_src(tex, nir_tex_src_offset);
   if (offset) {
      offset = nir_pad_vector_imm_int(b, offset, 0, coord->num_components);
      coord = nir_iadd(b, coord, offset);
   }

   nir_def *lod = nir_get_tex_src(tex, nir_tex_src_lod);
   if (!lod)
      lod = nir_imm_int(b, 0);

   /* The size of the level fetched from, as lower_tex_query_basic() gives it:
    * the layers of arrays are not minified.
    */
   unsigned num_comps = tex->coord_components;
   nir_def *size[3];
   for (unsigned c = 0; c < num_comps; ++c) {
      bool is_layer = tex->is_array && c == num_comps - 1;
      size[c] =
         nir_channel(b,
                     tex_meta,
                     is_layer ? PCO_IMAGE_META_SIZE_Z : PCO_IMAGE_META_SIZE_X + c);

      if (!is_layer) {
         size[c] = nir_umax(b,
                            nir_ushr(b, size[c], lod),
                            nir_umin_imm(b, size[c], 1));
      }
   }

   nir_def *in_bounds =
      nir_ball(b, nir_ult(b, coord, nir_vec(b, size, num_comps)));

   if (tex->op == nir_texop_txf_ms) {
      data->common.uses.usclib = true;
      nir_def *samples = usclib_tex_state_samples(b, tex_state);
      nir_def *sample = nir_get_tex_src(tex, nir_tex_src_ms_index);
      in_bounds = nir_iand(b, in_bounds, nir_ult(b, sample, samples));
   } else {
      nir_def *levels = nir_channel(b, tex_meta, PCO_IMAGE_META_LEVELS);
      in_bounds = nir_iand(b, in_bounds, nir_ult(b, lod, levels));
   }

   nir_def *oob_value =
      format_zeros(b, data, tex_state, &tex->def, tex->dest_type);

   nir_push_if(b, in_bounds);
   nir_instr_remove(&tex->instr);
   nir_builder_instr_insert(b, &tex->instr);
   nir_pop_if(b, NULL);

   nir_def *phi = nir_if_phi(b, &tex->def, oob_value);

   /* The uses of the fetch take the phi, which itself keeps the fetch. */
   nir_def_rewrite_uses(&tex->def, phi);
   nir_phi_src *phi_src =
      nir_phi_get_src_from_block(nir_def_as_phi(phi), tex->instr.block);
   nir_src_rewrite(&phi_src->src, &tex->def);

   return true;
}

/**
 * \brief Lowers texel fetches for robustImageAccess2.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_robust_txf2(nir_shader *shader, pco_data *data)
{
   return nir_shader_tex_pass(shader,
                              lower_robust_txf2,
                              nir_metadata_none,
                              data);
}

/**
 * \brief Lowers texel fetches for robust image access: out of bounds of the
 * image, its levels, layers and samples they return zero.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_robust_txf(nir_shader *shader)
{
   return nir_shader_tex_pass(shader,
                              lower_robust_txf,
                              nir_metadata_none,
                              NULL);
}
