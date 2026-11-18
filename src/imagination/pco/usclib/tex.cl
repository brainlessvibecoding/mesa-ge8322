/*
 * Copyright © 2025 Imagination Technologies Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef __pvr_address_type
#define __pvr_address_type uint64_t
#define __pvr_get_address(addr) addr
#define __pvr_make_address(addr) addr
#endif /* __pvr_address_type */

#include "csbgen/rogue/texstate.h"
#include "libcl.h"
#include "util/u_math.h"

/* Linear textures have a stride state, whose word 1 has another layout:
 * neither base level nor depth, and the level count at another place.
 */
static inline bool
tex_state_is_stride(uint4 tex_state)
{
   uint32_t texstate_image_word0[] = {tex_state.x, tex_state.y};
   struct ROGUE_TEXSTATE_IMAGE_WORD0 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(texstate_image_word0, &texstate_image_struct);

   return texstate_image_struct.textype == ROGUE_TEXSTATE_TEXTYPE_STRIDE;
}

uint
usclib_tex_state_levels(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};

   if (tex_state_is_stride(tex_state)) {
      struct ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 texstate_stride_struct;

      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_stride_struct);

      return texstate_stride_struct.num_mip_levels;
   }

   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   return texstate_image_struct.num_mip_levels;
}

uint
usclib_tex_state_samples(uint4 tex_state)
{
   uint32_t texstate_image_word0[] = {tex_state.x, tex_state.y};
   struct ROGUE_TEXSTATE_IMAGE_WORD0 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(texstate_image_word0, &texstate_image_struct);

   return 1 << texstate_image_struct.smpcnt;
}

/* The components whose swizzle selects a constant one, as robustImageAccess2
 * reads them out of bounds. swiz0 to swiz3 are those of R, G, B and A, as the
 * driver packs them.
 */
uint4
usclib_tex_state_swizzle_ones(uint4 tex_state)
{
   uint32_t texstate_image_word0[] = {tex_state.x, tex_state.y};
   struct ROGUE_TEXSTATE_IMAGE_WORD0 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(texstate_image_word0, &texstate_image_struct);

   return (uint4)(texstate_image_struct.swiz0 == ROGUE_TEXSTATE_SWIZ_SRC_ONE,
                  texstate_image_struct.swiz1 == ROGUE_TEXSTATE_SWIZ_SRC_ONE,
                  texstate_image_struct.swiz2 == ROGUE_TEXSTATE_SWIZ_SRC_ONE,
                  texstate_image_struct.swiz3 == ROGUE_TEXSTATE_SWIZ_SRC_ONE);
}

uint2
usclib_tex_state_address(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   uint64_t addr = texstate_image_struct.texaddr;

   return (uint2)(addr & 0xffffffff, addr >> 32);
}

uint
usclib_tex_state_array_max(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   if (tex_state_is_stride(tex_state))
      return 0;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   return texstate_image_struct.depth;
}

uint3
usclib_tex_state_size(uint4 tex_state, uint num_comps, enum glsl_sampler_dim dim, bool is_array, bool is_image, uint lod)
{
   uint32_t texstate_image_word0[] = {tex_state.x, tex_state.y};
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD0 texstate_image_struct0;
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct1;

   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(texstate_image_word0, &texstate_image_struct0);
   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct1);

   bool stride = tex_state_is_stride(tex_state);

   lod += stride ? 0 : texstate_image_struct1.baselevel;

   uint3 size_comps = (uint3)(texstate_image_struct0.width + 1,
                              texstate_image_struct0.height + 1,
                              stride ? 1 : texstate_image_struct1.depth + 1);

   if (is_array)
      --num_comps;

   for (unsigned u = 0; u < num_comps; ++u)
      size_comps[u] = MAX2(size_comps[u] >> lod, 1);

   if (is_array) {
      if (dim == GLSL_SAMPLER_DIM_1D)
         size_comps.y = size_comps.z;
      else if (dim == GLSL_SAMPLER_DIM_CUBE && is_image)
         size_comps.z /= 6;
   }

   return size_comps;
}

uint
usclib_tex_state_base_level(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   if (tex_state_is_stride(tex_state))
      return 0;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   return texstate_image_struct.baselevel;
}

bool
usclib_smp_state_mipfilter(uint4 smp_state)
{
   uint32_t texstate_sampler_word0[] = {smp_state.x, smp_state.y};
   struct ROGUE_TEXSTATE_SAMPLER_WORD0 texstate_sampler_struct;

   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(texstate_sampler_word0, &texstate_sampler_struct);

   return texstate_sampler_struct.mipfilter;
}

/* Whether floor(x) is odd. */
static inline bool
is_odd(float x)
{
   return floor(x) != 2.0f * floor(x * 0.5f);
}

/* Whether the coordinates lie in a mirrored period of a FLIP axis of a size
 * that is not a power of two, bit 0 for u and bit 1 for v. On cores without
 * image state v2 the texture unit mirrors such an axis before it adds a texel
 * offset, and a gather returns the two texels along it in ascending order,
 * the reverse of their order in a mirrored period. The size is that of the
 * base level, whichever level is sampled, as the texture unit goes by it. A
 * gather's pair starts at texel floor(coord * size - 0.5); the period of
 * floor(coord * size) is taken instead, which differs only for the pair that
 * crosses into a period, whose two texels are the same after mirroring.
 */
uint
usclib_tex_flip_npot_mirrored(uint4 tex_state, uint4 smp_state, float2 coords)
{
   uint32_t texstate_sampler_word0[] = {smp_state.x, smp_state.y};
   struct ROGUE_TEXSTATE_SAMPLER_WORD0 texstate_sampler_struct;

   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(texstate_sampler_word0, &texstate_sampler_struct);

   uint3 size = usclib_tex_state_size(tex_state, 2, GLSL_SAMPLER_DIM_2D, false, false, 0);
   uint mirrored = 0;

   if (texstate_sampler_struct.addrmode_u == ROGUE_TEXSTATE_ADDRMODE_FLIP &&
       !util_is_power_of_two_nonzero(size.x) &&
       is_odd(coords.x))
      mirrored |= 1;

   if (texstate_sampler_struct.addrmode_v == ROGUE_TEXSTATE_ADDRMODE_FLIP &&
       !util_is_power_of_two_nonzero(size.y) &&
       is_odd(coords.y))
      mirrored |= 2;

   return mirrored;
}

float
usclib_tex_lod_dval_post_clamp_resource_to_view_space(uint4 tex_state, uint4 smp_state, float lod_dval_post_clamp)
{
   lod_dval_post_clamp -= (float)usclib_tex_state_base_level(tex_state);
   if (!usclib_smp_state_mipfilter(smp_state))
      lod_dval_post_clamp = floor(lod_dval_post_clamp + 0.5f);

   return MAX2(lod_dval_post_clamp, 0.0f);
}

uint32_t
usclib_twiddle2d(uint2 coords, uint2 size)
{
   /* Round the dimensions up to be a power of two. */
   size.x = util_next_power_of_two(size.x);
   size.y = util_next_power_of_two(size.y);

   /* Shift the coords right by the number of common bits.
    * The coords with the smaller dimension will end up as zero.
    */
   uint common_bits = nir_ufind_msb(MIN2(size.x, size.y));
   uint32_t remaining = ((coords.x >> common_bits) | (coords.y >> common_bits));

   /* Interleave the common parts of the coords. */
   uint32_t common_mask = (1u << common_bits) - 1u;
   uint32_t common = nir_interleave(coords.y & common_mask, coords.x & common_mask);

   /* Insert the remaining parts of the coords above the common interleaved
    * parts.
    */
   return nir_bitfield_insert(common, remaining, common_bits * 2u, 32u - common_bits);
}

/* TODO: this can probably be optimized with nir_interleave. */
uint32_t
usclib_twiddle3d(uint3 coords, uint3 size)
{
   uint32_t width = nir_umax(size.x, 4);
   width = util_next_power_of_two(width);

   uint32_t height = nir_umax(size.y, 4);
   height = util_next_power_of_two(height);

   uint32_t depth = nir_umax(size.z, 4);
   depth = util_next_power_of_two(depth);

   /* Get to the inner 4x4 cube. */
   width /= 4;
   height /= 4;
   depth /= 4;

   uint32_t cx = coords.x / 4;
   uint32_t cy = coords.y / 4;
   uint32_t cz = coords.z / 4;
   uint32_t shift = 0;
   uint32_t cubeoffset = 0;
   uint32_t i = 0;

   while (width > 1 || height > 1 || depth > 1) {
      uint32_t b1, b2, b3;

      if (height > 1) {
         b2 = ((cy & (1 << i)) >> i);
         cubeoffset |= (b2 << shift);
         shift++;
         height >>= 1;
      }

      if (width > 1) {
         b1 = ((cx & (1 << i)) >> i);
         cubeoffset |= (b1 << shift);
         shift++;
         width >>= 1;
      }

      if (depth > 1) {
         b3 = ((cz & (1 << i)) >> i);
         cubeoffset |= (b3 << shift);
         shift++;
         depth >>= 1;
      }

      ++i;
    }

    cubeoffset *= 4 * 4 * 4;

    /* Get to slice. */
    cubeoffset += 4 * 4 * (coords.z % 4);

    /* Twiddle within slice. */
    uint32_t r = (coords.y & 1) | ((coords.x & 1) << 1) | (((coords.y & 2) >> 1) << 2) | (((coords.x & 2) >> 1) << 3);

    return cubeoffset + r;
}
