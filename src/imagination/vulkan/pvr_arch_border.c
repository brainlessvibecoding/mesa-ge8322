/*
 * Copyright © 2023 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

#include "hwdef/rogue_hw_utils.h"
#include "pvr_bo.h"
#include "pvr_border.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_sampler.h"
#include "util/bitset.h"
#include "util/format/format_utils.h"
#include "util/format/u_format.h"
#include "util/format/u_formats.h"
#include "util/format_srgb.h"
#include "util/log.h"
#include "util/macros.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_sampler.h"

struct pvr_border_color_table_value {
   uint8_t value[16];
} PACKED;
static_assert(sizeof(struct pvr_border_color_table_value) ==
                 4 * sizeof(uint32_t),
              "struct pvr_border_color_table_value must be 4 x u32");

struct pvr_border_color_table_entry {
   struct pvr_border_color_table_value values[PVR_TEX_FORMAT_COUNT];
   struct pvr_border_color_table_value compressed_values[PVR_TEX_FORMAT_COUNT];
} PACKED;

/* FIXME: Replace all instances of uint32_t with ROGUE_TEXSTATE_FORMAT or
 * ROGUE_TEXSTATE_FORMAT_COMPRESSED after the pvr_common cleanup is complete.
 */

struct pvr_tex_format_description {
   enum pipe_format pipe_format_int;
   enum pipe_format pipe_format_float;
};

struct pvr_tex_format_compressed_description {
   uint32_t tex_format;
   enum pipe_format pipe_format;
   uint32_t tex_format_simple;
};

#define FORMAT(tex_fmt, pipe_fmt_int, pipe_fmt_float) \
   [ROGUE_TEXSTATE_FORMAT_##tex_fmt] = {                    \
      .desc = {                                             \
         .pipe_format_int = PIPE_FORMAT_##pipe_fmt_int,     \
         .pipe_format_float = PIPE_FORMAT_##pipe_fmt_float, \
      },                                                    \
      .present = true,                                      \
   }

static const struct pvr_tex_format_table_entry {
   struct pvr_tex_format_description desc;
   bool present;
} pvr_tex_format_table[PVR_TEX_FORMAT_COUNT] = {
   /*   0 */ FORMAT(U8, R8_UINT, R8_UNORM),
   /*   1 */ FORMAT(S8, R8_SINT, R8_SNORM),
   /*   2 */ FORMAT(A4R4G4B4, A4R4G4B4_UINT, A4R4G4B4_UNORM),
   /*   4 */ FORMAT(A1R5G5B5, A1R5G5B5_UINT, B5G5R5A1_UNORM),
   /*   5 */ FORMAT(R5G6B5, R5G6B5_UINT, B5G6R5_UNORM),
   /*   7 */ FORMAT(U8U8, R8G8_UINT, R8G8_UNORM),
   /*   8 */ FORMAT(S8S8, R8G8_SINT, R8G8_SNORM),
   /*   9 */ FORMAT(U16, R16_UINT, R16_UNORM),
   /*  10 */ FORMAT(S16, R16_SINT, R16_SNORM),
   /*  11 */ FORMAT(F16, NONE, R16_FLOAT),
   /*  12 */ FORMAT(U8U8U8U8, R8G8B8A8_UINT, R8G8B8A8_UNORM),
   /*  13 */ FORMAT(S8S8S8S8, R8G8B8A8_SINT, R8G8B8A8_SNORM),
   /*  14 */ FORMAT(A2R10B10G10, R10G10B10A2_UINT, R10G10B10A2_UNORM),
   /*  15 */ FORMAT(U16U16, R16G16_UINT, R16G16_UNORM),
   /*  16 */ FORMAT(S16S16, R16G16_SINT, R16G16_SNORM),
   /*  17 */ FORMAT(F16F16, NONE, R16G16_FLOAT),
   /*  18 */ FORMAT(F32, NONE, R32_FLOAT),
   /*  21 */ FORMAT(X8U24, NONE, Z24X8_UNORM),
   /*  22 */ FORMAT(ST8U24, Z24_UNORM_S8_UINT, Z24_UNORM_S8_UINT),
   /*  23 */ FORMAT(U8X24, X24S8_UINT, NONE),
   /*  24 */ FORMAT(U32, R32_UINT, R32_UNORM),
   /*  25 */ FORMAT(S32, R32_SINT, R32_SNORM),
   /*  26 */ FORMAT(SE9995, NONE, R9G9B9E5_FLOAT),
   /*  28 */ FORMAT(F16F16F16F16, NONE, R16G16B16A16_FLOAT),
   /*  29 */ FORMAT(U16U16U16U16, R16G16B16A16_UINT, R16G16B16A16_UNORM),
   /*  30 */ FORMAT(S16S16S16S16, R16G16B16A16_SINT, R16G16B16A16_SNORM),
   /*  31 */ FORMAT(F16F16F16, NONE, R16G16B16_FLOAT),
   /*  32 */ FORMAT(U16U16U16, R16G16B16_UINT, R16G16B16_UNORM),
   /*  33 */ FORMAT(S16S16S16, R16G16B16_SINT, R16G16B16_SNORM),
   /*  34 */ FORMAT(F32F32, NONE, R32G32_FLOAT),
   /*  35 */ FORMAT(U32U32, R32G32_UINT, R32G32_UNORM),
   /*  36 */ FORMAT(S32S32, R32G32_SINT, R32G32_SNORM),
   /*  37 */ FORMAT(X24U8F32, Z32_FLOAT_S8X24_UINT, Z32_FLOAT_S8X24_UINT),
   /*  38 */ FORMAT(X24X8F32, NONE, Z32_FLOAT_S8X24_UINT),
   /*  39 */ FORMAT(X24G8X32, X32_S8X24_UINT, NONE),
   /*  58 */ FORMAT(U8U8U8, R8G8B8_UINT, R8G8B8_UNORM),
   /*  59 */ FORMAT(S8S8S8, R8G8B8_SINT, R8G8B8_SNORM),
   /*  61 */ FORMAT(F32F32F32F32, NONE, R32G32B32A32_FLOAT),
   /*  62 */ FORMAT(U32U32U32U32, R32G32B32A32_UINT, R32G32B32A32_UNORM),
   /*  63 */ FORMAT(S32S32S32S32, R32G32B32A32_SINT, R32G32B32A32_SNORM),
   /*  64 */ FORMAT(F32F32F32, NONE, R32G32B32_FLOAT),
   /*  65 */ FORMAT(U32U32U32, R32G32B32_UINT, R32G32B32_UNORM),
   /*  66 */ FORMAT(S32S32S32, R32G32B32_SINT, R32G32B32_SNORM),
   /*  83 */ FORMAT(R5G5B5A1, NONE, A1B5G5R5_UNORM),
   /*  88 */ FORMAT(F10F11F11, NONE, R11G11B10_FLOAT),
};

#undef FORMAT

#define FORMAT(tex_fmt, pipe_fmt, tex_fmt_simple) \
   [ROGUE_TEXSTATE_FORMAT_COMPRESSED_##tex_fmt] = {                   \
      .desc = {                                                       \
         .tex_format = ROGUE_TEXSTATE_FORMAT_COMPRESSED_##tex_fmt,    \
         .pipe_format = PIPE_FORMAT_##pipe_fmt,                       \
         .tex_format_simple = ROGUE_TEXSTATE_FORMAT_##tex_fmt_simple, \
      },                                                              \
      .present = true,                                                \
   }

static const struct pvr_tex_format_compressed_table_entry {
   struct pvr_tex_format_compressed_description desc;
   bool present;
} pvr_tex_format_compressed_table[PVR_TEX_FORMAT_COUNT] = {
   /*  68 */ FORMAT(ETC2_RGB, ETC2_RGB8, U8U8U8U8),
   /*  69 */ FORMAT(ETC2A_RGBA, ETC2_RGBA8, U8U8U8U8),
   /*  70 */ FORMAT(ETC2_PUNCHTHROUGHA, ETC2_RGB8A1, U8U8U8U8),
   /*  71 */ FORMAT(EAC_R11_UNSIGNED, ETC2_R11_UNORM, U16U16U16U16),
   /*  72 */ FORMAT(EAC_R11_SIGNED, ETC2_R11_SNORM, S16S16S16S16),
   /*  73 */ FORMAT(EAC_RG11_UNSIGNED, ETC2_RG11_UNORM, U16U16U16U16),
   /*  74 */ FORMAT(EAC_RG11_SIGNED, ETC2_RG11_SNORM, S16S16S16S16),
};

#undef FORMAT

static inline bool tex_format_is_supported(const uint32_t tex_format)
{
   return tex_format < ARRAY_SIZE(pvr_tex_format_table) &&
          pvr_tex_format_table[tex_format].present;
}

static inline const struct pvr_tex_format_description *
get_tex_format_description(const uint32_t tex_format)
{
   assert(tex_format_is_supported(tex_format));
   return &pvr_tex_format_table[tex_format].desc;
}

static inline bool tex_format_compressed_is_supported(const uint32_t tex_format)
{
   return tex_format < ARRAY_SIZE(pvr_tex_format_compressed_table) &&
          pvr_tex_format_compressed_table[tex_format].present;
}

static inline const struct pvr_tex_format_compressed_description *
get_tex_format_compressed_description(const uint32_t tex_format)
{
   assert(tex_format_compressed_is_supported(tex_format));
   return &pvr_tex_format_compressed_table[tex_format].desc;
}

static inline void pvr_border_color_table_pack_single(
   struct pvr_border_color_table_value *const dst,
   const union pipe_color_union *const color,
   const struct pvr_tex_format_description *const pvr_tex_fmt_desc,
   const bool is_int,
   const struct pvr_device_info *const dev_info)
{
   enum pipe_format pipe_format = is_int ? pvr_tex_fmt_desc->pipe_format_int
                                         : pvr_tex_fmt_desc->pipe_format_float;

   if (pipe_format == PIPE_FORMAT_NONE)
      return;

   memset(dst->value, 0, sizeof(dst->value));

   if (util_format_is_depth_or_stencil(pipe_format)) {
      if (is_int) {
         const uint8_t s_color[4] = {
            color->ui[0],
            color->ui[1],
            color->ui[2],
            color->ui[3],
         };

         util_format_pack_s_8uint(pipe_format, dst->value, s_color, 1);
      } else {
         util_format_pack_z_float(pipe_format, dst->value, color->f, 1);
      }
   } else {
      if (PVR_HAS_FEATURE(dev_info, tpu_border_colour_enhanced)) {
         if (pipe_format == PIPE_FORMAT_R9G9B9E5_FLOAT)
            pipe_format = PIPE_FORMAT_R16G16B16A16_FLOAT;
      }

      util_format_pack_rgba(pipe_format, dst->value, color, 1);
   }
}

static const int8_t pvr_eac_modifier_tables[16][8] = {
   { -3, -6, -9, -15, 2, 5, 8, 14 }, { -3, -7, -10, -13, 2, 6, 9, 12 },
   { -2, -5, -8, -13, 1, 4, 7, 12 }, { -2, -4, -6, -13, 1, 3, 5, 12 },
   { -3, -6, -8, -12, 2, 5, 7, 11 }, { -3, -7, -9, -11, 2, 6, 8, 10 },
   { -4, -7, -8, -11, 3, 6, 7, 10 }, { -3, -5, -8, -11, 2, 4, 7, 10 },
   { -2, -6, -8, -10, 1, 5, 7, 9 },  { -2, -5, -8, -10, 1, 4, 7, 9 },
   { -2, -4, -8, -10, 1, 3, 7, 9 },  { -2, -5, -7, -10, 1, 4, 6, 9 },
   { -3, -4, -7, -10, 2, 3, 6, 9 },  { -1, -2, -3, -10, 0, 1, 2, 9 },
   { -4, -6, -8, -9, 3, 5, 7, 8 },   { -3, -5, -7, -9, 2, 4, 6, 8 },
};

static void pvr_store_be64(uint8_t *const dst, const uint64_t value)
{
   for (uint32_t i = 0; i < 8; i++)
      dst[i] = value >> (56 - 8 * i);
}

/* An EAC block whose texels all use the same modifier index. */
static uint64_t pvr_eac_block(const uint8_t base,
                              const uint32_t multiplier,
                              const uint32_t table,
                              const uint32_t index)
{
   /* Sixteen 3-bit indices. */
   const uint64_t indices = index * 0x249249249249ULL;

   return (uint64_t)base << 56 | (uint64_t)multiplier << 52 |
          (uint64_t)table << 48 | indices;
}

/* An R11 EAC block of the 11-bit value. With multiplier 0 a texel is
 * base * 8 (+ 4 if unsigned) + modifier, and some base and modifier give
 * every value exactly.
 */
static uint64_t pvr_eac_r11_block(const int32_t value, const bool is_signed)
{
   const int32_t offset = is_signed ? 0 : 4;
   const int32_t base_min = is_signed ? -127 : 0;
   const int32_t base_max = is_signed ? 127 : 255;

   for (uint32_t table = 0; table < ARRAY_SIZE(pvr_eac_modifier_tables);
        table++) {
      for (uint32_t index = 0; index < 8; index++) {
         const int32_t rest =
            value - offset - pvr_eac_modifier_tables[table][index];
         const int32_t base = rest / 8;

         if (rest % 8 == 0 && base >= base_min && base <= base_max)
            return pvr_eac_block(base, 0, table, index);
      }
   }

   UNREACHABLE("no EAC block for the value");
}

/* The 6- or 7-bit value whose bit replication to 8 bits comes nearest to
 * the channel, scaled to 0 to 255.
 */
static uint32_t pvr_etc2_planar_channel(const float value, const uint32_t bits)
{
   uint32_t best = 0;
   float best_diff = 256.0f;

   for (uint32_t c = 0; c < (1U << bits); c++) {
      const uint32_t expanded = c << (8 - bits) | c >> (2 * bits - 8);
      const float diff = fabsf((float)expanded - value);

      if (diff < best_diff) {
         best = c;
         best_diff = diff;
      }
   }

   return best;
}

/* An ETC2 RGB block in planar mode with the same colour at the origin and in
 * both directions, so every texel is that colour.
 */
static uint64_t pvr_etc2_rgb_block(const float *const rgb)
{
   const uint64_t r =
      pvr_etc2_planar_channel(CLAMP(rgb[0], 0.0f, 1.0f) * 255.0f, 6);
   const uint64_t g =
      pvr_etc2_planar_channel(CLAMP(rgb[1], 0.0f, 1.0f) * 255.0f, 7);
   const uint64_t b =
      pvr_etc2_planar_channel(CLAMP(rgb[2], 0.0f, 1.0f) * 255.0f, 6);
   uint64_t block;

   /* Origin. */
   block = r << 57 | (g >> 6) << 56 | (g & 0x3f) << 49 | (b >> 5) << 48 |
           ((b >> 3) & 0x3) << 43 | (b & 0x7) << 39;
   /* Horizontal, around the differential bit (33). */
   block |= (r >> 1) << 34 | 1ULL << 33 | (r & 1) << 32 | g << 25 | b << 19;
   /* Vertical. */
   block |= r << 13 | g << 6 | b;

   /* The bits left over select planar mode: red and green plus their
    * differences must stay within 0 to 31 (or the block would be in T or H
    * mode) and blue plus its difference must not.
    */
   block |= ((r >> 1) & 1) << 63 | ((g >> 1) & 1) << 55;
   if (((b >> 1) & 0x3) + ((b >> 3) & 0x3) > 3)
      block |= 0x7ULL << 45;
   else
      block |= 1ULL << 42;

   return block;
}

/* An ASTC void-extent block: one LDR colour for the whole block. */
static void pvr_astc_void_extent_block(uint8_t *const dst,
                                       const float *const rgba,
                                       const bool is_srgb)
{
   static const uint8_t header[8] = { 0xfc, 0xfd, 0xff, 0xff,
                                      0xff, 0xff, 0xff, 0xff };

   memcpy(dst, header, sizeof(header));

   for (uint32_t i = 0; i < 4; i++) {
      /* The texture unit keeps the top 8 bits of an sRGB colour. */
      const uint16_t value = is_srgb ? _mesa_float_to_unorm(rgba[i], 8) * 0x101
                                     : _mesa_float_to_unorm(rgba[i], 16);

      dst[8 + 2 * i] = value & 0xff;
      dst[9 + 2 * i] = value >> 8;
   }
}

/* Without tpu_border_colour_enhanced, the texture unit reads the border colour
 * of a compressed format as a block of that format.
 */
static void pvr_border_color_pack_compressed_block(uint8_t *const dst,
                                                   const float *const color,
                                                   const uint32_t tex_format,
                                                   const bool is_srgb)
{
   const uint8_t alpha = _mesa_float_to_unorm(color[3], 8);

   /* ASTC formats are 0 to 13. */
   if (tex_format <= ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_12X12) {
      pvr_astc_void_extent_block(dst, color, is_srgb);
      return;
   }

   switch (tex_format) {
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ETC2_RGB:
      pvr_store_be64(&dst[0], pvr_etc2_rgb_block(color));
      break;

   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ETC2A_RGBA:
      /* Modifier 0 (table 13, index 4) keeps the alpha exact. */
      pvr_store_be64(&dst[0], pvr_eac_block(alpha, 1, 13, 4));
      pvr_store_be64(&dst[8], pvr_etc2_rgb_block(color));
      break;

   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ETC2_PUNCHTHROUGHA:
      /* Transparent texels are black: differential mode with the opaque bit
       * clear, pixel index 2 everywhere.
       */
      if (alpha < 0x80)
         pvr_store_be64(&dst[0], 0xffff0000);
      else
         pvr_store_be64(&dst[0], pvr_etc2_rgb_block(color));
      break;

   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_EAC_R11_UNSIGNED:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_EAC_RG11_UNSIGNED:
      pvr_store_be64(&dst[0],
                     pvr_eac_r11_block(_mesa_float_to_unorm(color[0], 11),
                                       false));
      pvr_store_be64(&dst[8],
                     pvr_eac_r11_block(_mesa_float_to_unorm(color[1], 11),
                                       false));
      break;

   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_EAC_R11_SIGNED:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_EAC_RG11_SIGNED:
      pvr_store_be64(&dst[0],
                     pvr_eac_r11_block(_mesa_float_to_snorm(color[0], 11),
                                       true));
      pvr_store_be64(&dst[8],
                     pvr_eac_r11_block(_mesa_float_to_snorm(color[1], 11),
                                       true));
      break;

   default:
      break;
   }
}

/* What the texture unit reads from the border block of an ETC2 format, which
 * keeps the colour in the 6, 7 and 6 bits of a planar block and punchthrough
 * alpha in one bit, before the swizzle of the image view. False for the other
 * formats, whose border is as exact as their texels.
 */
bool PVR_PER_ARCH(border_color_read_rough)(
   const struct pvr_device_info *const dev_info,
   const VkFormat vk_format,
   const float color[static 4],
   float read[static 4])
{
   static const uint32_t bits[3] = { 6, 7, 6 };
   const bool is_srgb = vk_format_is_srgb(vk_format);

   if (PVR_HAS_FEATURE(dev_info, tpu_border_colour_enhanced))
      return false;

   switch (vk_format) {
   case VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK:
      read[3] = 1.0f;
      break;

   case VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK:
      /* Transparent texels are black. */
      if (_mesa_float_to_unorm(color[3], 8) < 0x80) {
         memset(read, 0, 4 * sizeof(*read));
         return true;
      }
      read[3] = 1.0f;
      break;

   case VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK:
      read[3] = _mesa_float_to_unorm(color[3], 8) / 255.0f;
      break;

   default:
      return false;
   }

   for (uint32_t i = 0; i < 3; i++) {
      const float value = is_srgb ? util_format_linear_to_srgb_float(color[i])
                                  : color[i];
      const uint32_t c =
         pvr_etc2_planar_channel(CLAMP(value, 0.0f, 1.0f) * 255.0f, bits[i]);
      const uint32_t expanded = c << (8 - bits[i]) | c >> (2 * bits[i] - 8);

      read[i] = is_srgb ? util_format_srgb_8unorm_to_linear_float(expanded)
                        : expanded / 255.0f;
   }

   return true;
}

static inline void pvr_border_color_table_pack_single_compressed(
   struct pvr_border_color_table_value *const dst,
   const union pipe_color_union *const color,
   const uint32_t tex_format,
   const bool is_int,
   const bool is_srgb,
   const struct pvr_device_info *const dev_info)
{
   if (PVR_HAS_FEATURE(dev_info, tpu_border_colour_enhanced)) {
      const struct pvr_tex_format_description *pvr_tex_fmt_desc_simple;

      if (!tex_format_compressed_is_supported(tex_format))
         return;

      pvr_tex_fmt_desc_simple = get_tex_format_description(
         get_tex_format_compressed_description(tex_format)->tex_format_simple);

      pvr_border_color_table_pack_single(dst,
                                         color,
                                         pvr_tex_fmt_desc_simple,
                                         is_int,
                                         dev_info);
      return;
   }

   memset(dst->value, 0, sizeof(dst->value));

   /* Compressed formats have no integer border colours. */
   if (!is_int) {
      pvr_border_color_pack_compressed_block(dst->value,
                                             color->f,
                                             tex_format,
                                             is_srgb);
   }
}

static int32_t
pvr_border_color_table_alloc_entry(struct pvr_border_color_table *const table)
{
   /* BITSET_FFS() returns a 1-indexed position or 0 if no bits are set. */
   int32_t index = BITSET_FFS(table->unused_entries);
   if (!index--)
      return -1;

   assert(index >= PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES);

   BITSET_CLEAR(table->unused_entries, index);

   return index;
}

static void
pvr_border_color_table_free_entry(struct pvr_border_color_table *const table,
                                  const uint32_t index)
{
   assert(pvr_border_color_table_is_index_valid(table, index));
   BITSET_SET(table->unused_entries, index);
}

static inline struct pvr_border_color_table_value *
pvr_border_color_table_entry_value(
   struct pvr_border_color_table_entry *const entry,
   const uint32_t value)
{
   if (value < PVR_TEX_FORMAT_COUNT)
      return &entry->values[value];

   return &entry->compressed_values[value - PVR_TEX_FORMAT_COUNT];
}

static void pvr_border_color_set_tex_format_value(BITSET_WORD *const values,
                                                  const uint32_t tex_format)
{
   if (tex_format < PVR_TEX_FORMAT_COUNT)
      BITSET_SET(values, tex_format);
}

/* The values of an entry that a sampler of the format reads: those of the
 * texture formats of its image views.
 */
static void pvr_border_color_get_values(const VkFormat vk_format,
                                        BITSET_WORD *const values)
{
   memset(values, 0, BITSET_BYTES(PVR_BORDER_COLOR_TABLE_NR_VALUES));

   /* The format of a depth or stencil sampler need not be that of its image
    * views: Zink gives a stencil sampler of a combined depth/stencil image
    * VK_FORMAT_S8_UINT, for one. So it reads the values of every depth and
    * stencil format.
    */
   if (vk_format_is_depth_or_stencil(vk_format)) {
      static const VkFormat ds_formats[] = {
         VK_FORMAT_D16_UNORM,          VK_FORMAT_X8_D24_UNORM_PACK32,
         VK_FORMAT_D32_SFLOAT,         VK_FORMAT_S8_UINT,
         VK_FORMAT_D24_UNORM_S8_UINT,  VK_FORMAT_D32_SFLOAT_S8_UINT,
      };

      for (uint32_t i = 0; i < ARRAY_SIZE(ds_formats); i++) {
         const VkFormat ds_format = ds_formats[i];

         pvr_border_color_set_tex_format_value(
            values,
            pvr_arch_get_tex_format(ds_format));
         pvr_border_color_set_tex_format_value(
            values,
            pvr_arch_get_tex_format_aspect(ds_format,
                                           VK_IMAGE_ASPECT_DEPTH_BIT));
         pvr_border_color_set_tex_format_value(
            values,
            pvr_arch_get_tex_format_aspect(ds_format,
                                           VK_IMAGE_ASPECT_STENCIL_BIT));
      }

      return;
   }

   const uint32_t tex_format = pvr_arch_get_tex_format(vk_format);

   if (tex_format >= PVR_TEX_FORMAT_COUNT) {
      memset(values, 0xff, BITSET_BYTES(PVR_BORDER_COLOR_TABLE_NR_VALUES));
      return;
   }

   if (vk_format_is_compressed(vk_format))
      BITSET_SET(values, PVR_TEX_FORMAT_COUNT + tex_format);
   else
      BITSET_SET(values, tex_format);
}

/* How many of the values no sampler reads yet the entry would have to take
 * from new_entry, or -1 if a sampler reads a different value from it.
 */
static int32_t pvr_border_color_table_entry_new_values(
   const struct pvr_border_color_table_custom_entry *const custom_entry,
   struct pvr_border_color_table_entry *const entry,
   const BITSET_WORD *const values,
   struct pvr_border_color_table_entry *const new_entry)
{
   int32_t new_values = 0;
   uint32_t value;

   BITSET_FOREACH_SET (value, values, PVR_BORDER_COLOR_TABLE_NR_VALUES) {
      if (!custom_entry->value_refcounts[value]) {
         new_values++;
         continue;
      }

      if (memcmp(pvr_border_color_table_entry_value(entry, value),
                 pvr_border_color_table_entry_value(new_entry, value),
                 sizeof(struct pvr_border_color_table_value))) {
         return -1;
      }
   }

   return new_values;
}

/* An entry in use that can take the values of new_entry, preferring one that
 * holds them already.
 */
static int32_t pvr_border_color_table_find_entry(
   const struct pvr_border_color_table *const table,
   struct pvr_border_color_table_entry *const entries,
   const BITSET_WORD *const values,
   struct pvr_border_color_table_entry *const new_entry)
{
   int32_t best_new_values = INT32_MAX;
   int32_t best_index = -1;

   for (uint32_t i = PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES;
        i < PVR_BORDER_COLOR_TABLE_NR_ENTRIES;
        i++) {
      int32_t new_values;

      if (!pvr_border_color_table_is_index_valid(table, i))
         continue;

      new_values =
         pvr_border_color_table_entry_new_values(&table->custom_entries[i],
                                                 &entries[i],
                                                 values,
                                                 new_entry);
      if (new_values >= 0 && new_values < best_new_values) {
         best_new_values = new_values;
         best_index = i;

         if (!new_values)
            break;
      }
   }

   return best_index;
}

/** Attempt to invert a swizzle.
 *
 * If @param swz contains multiple channels with the same swizzle, this
 * operation will fail and return false. The @param dst should be preloaded
 * with suitable defaults (@var PIPE_SWIZZLE_0 or @var PIPE_SWIZZLE_1) for
 * channels with no source.
 *
 * For a given swizzle S, this function produces an inverse swizzle S' such
 * that for a given input color C:
 *
 *    C * S => C'
 *    C' * S' => C"
 *
 * The unswizzled color C" is a subset of the input color C, where channels not
 * contained in C' (because they weren't included as outputs in S) are set to
 * the defaults specified in S' as described above.
 *
 * @param swz The swizzle to invert
 * @param dst Output
 * @return true if the swizzle is invertible and the operation succeeded.
 */
static bool pvr_invert_swizzle(const unsigned char swz[4], unsigned char dst[4])
{
   bool found[4] = { false };
   unsigned i, c;

   for (i = 0; i < 4; i++) {
      c = swz[i];

      if (c > PIPE_SWIZZLE_W)
         continue;

      if (found[c])
         return false;

      dst[c] = i;
      found[c] = true;
   }

   return true;
}

static inline void pvr_border_color_swizzle_to_tex_format(
   union pipe_color_union *const color,
   const VkFormat vk_format,
   const struct pvr_tex_format_description *const pvr_tex_fmt_desc,
   bool is_int)
{
   const enum pipe_format tex_pipe_format =
      is_int ? pvr_tex_fmt_desc->pipe_format_int
             : pvr_tex_fmt_desc->pipe_format_float;

   const enum pipe_format color_format = vk_format_to_pipe_format(vk_format);
   const struct util_format_description *const color_format_desc =
      util_format_description(color_format);
   const struct util_format_description *const tex_format_desc =
      util_format_description(tex_pipe_format);

   union pipe_color_union swizzled_color;
   unsigned char composed_swizzle[4];
   unsigned char color_unswizzle[4] = {
      PIPE_SWIZZLE_0,
      PIPE_SWIZZLE_0,
      PIPE_SWIZZLE_0,
      PIPE_SWIZZLE_1,
   };
   const unsigned char *tpu_swizzle;

   ASSERTED bool invert_succeeded;

   if (color_format_desc->format == tex_pipe_format)
      return;

   /* Some format pairs (e.g. UNORM vs SRGB) fail the above test but still don't
    * require a re-swizzle.
    */
   if (memcmp(color_format_desc->swizzle,
              tex_format_desc->swizzle,
              sizeof(color_format_desc->swizzle)) == 0) {
      return;
   }

   mesa_logd("Mismatched border pipe formats: vk=%s, tex=%s",
             color_format_desc->short_name,
             tex_format_desc->short_name);

   tpu_swizzle = pvr_get_format_swizzle_for_tpu(color_format_desc);

   /* Any supported format for which this operation is necessary must have an
    * invertible swizzle.
    */
   invert_succeeded = pvr_invert_swizzle(tpu_swizzle, color_unswizzle);
   assert(invert_succeeded);

   util_format_compose_swizzles(color_unswizzle,
                                tex_format_desc->swizzle,
                                composed_swizzle);

   mesa_logd("Applying swizzle: %u%u%u%u",
             composed_swizzle[0],
             composed_swizzle[1],
             composed_swizzle[2],
             composed_swizzle[3]);

   util_format_apply_color_swizzle(&swizzled_color,
                                   color,
                                   composed_swizzle,
                                   is_int);

   *color = swizzled_color;
}

static void pvr_border_color_table_fill_entry(
   struct pvr_border_color_table_entry *const entry,
   const BITSET_WORD *const values,
   const VkFormat vk_format,
   const union pipe_color_union *const color,
   const bool is_int,
   const struct pvr_device_info *const dev_info)
{
   const bool is_srgb = vk_format_is_srgb(vk_format);
   union pipe_color_union entry_color = *color;

   /* The texture unit converts the border colour of an sRGB texture to
    * linear like its texels, so store it as sRGB.
    */
   if (!PVR_HAS_FEATURE(dev_info, tpu_border_colour_enhanced) && is_srgb) {
      for (uint32_t i = 0; i < 3; i++)
         entry_color.f[i] = util_format_linear_to_srgb_float(color->f[i]);
   }

   for (enum ROGUE_TEXSTATE_FORMAT tex_format = 0;
        tex_format < PVR_TEX_FORMAT_COUNT;
        tex_format++) {
      if (BITSET_TEST(values, tex_format) &&
          tex_format_is_supported(tex_format)) {
         const struct pvr_tex_format_description *const pvr_tex_fmt_desc =
            get_tex_format_description(tex_format);
         union pipe_color_union swizzled_color = entry_color;

         if (vk_format_is_color(vk_format)) {
            pvr_border_color_swizzle_to_tex_format(&swizzled_color,
                                                   vk_format,
                                                   pvr_tex_fmt_desc,
                                                   is_int);
         }

         pvr_border_color_table_pack_single(
            &entry->values[tex_format],
            &swizzled_color,
            pvr_tex_fmt_desc,
            is_int,
            dev_info);
      }
   }

   for (enum ROGUE_TEXSTATE_FORMAT_COMPRESSED tex_format = 0;
        tex_format < PVR_TEX_FORMAT_COUNT;
        tex_format++) {
      if (!BITSET_TEST(values, PVR_TEX_FORMAT_COUNT + tex_format))
         continue;

      pvr_border_color_table_pack_single_compressed(
         &entry->compressed_values[tex_format],
         &entry_color,
         tex_format,
         is_int,
         is_srgb,
         dev_info);
   }
}

VkResult pvr_arch_border_color_table_init(struct pvr_device *const device)
{
   struct pvr_border_color_table *table = device->border_color_table =
      vk_zalloc(&device->vk.alloc,
                sizeof(struct pvr_border_color_table),
                8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!table)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const struct pvr_device_info *const dev_info = &device->pdevice->dev_info;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);
   const uint32_t table_size = sizeof(struct pvr_border_color_table_entry) *
                               PVR_BORDER_COLOR_TABLE_NR_ENTRIES;

   BITSET_DECLARE(all_values, PVR_BORDER_COLOR_TABLE_NR_VALUES);
   struct pvr_border_color_table_entry *entries;
   VkResult result;

   simple_mtx_init(&table->mtx, mtx_plain);

   /* Initialize to ones so ffs can be used to find unused entries. */
   BITSET_ONES(table->unused_entries);

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         table_size,
                         cache_line_size,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                         &table->table);
   if (result != VK_SUCCESS)
      goto err_destroy_mtx;

   BITSET_CLEAR_RANGE_INSIDE_WORD(table->unused_entries,
                                  0,
                                  PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES -
                                     1);

   entries = table->table->bo->map;
   BITSET_ONES(all_values);

   for (uint32_t i = 0; i < PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES; i++) {
      const VkClearColorValue color = vk_border_color_value(i);
      const bool is_int = vk_border_color_is_int(i);

      pvr_border_color_table_fill_entry(&entries[i],
                                        all_values,
                                        VK_FORMAT_UNDEFINED,
                                        (const union pipe_color_union *)&color,
                                        is_int,
                                        dev_info);
   }

   const VkClearColorValue black =
      vk_border_color_value(VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);
   BITSET_DECLARE(a4_values, PVR_BORDER_COLOR_TABLE_NR_VALUES);

   pvr_border_color_get_values(VK_FORMAT_A4R4G4B4_UNORM_PACK16, a4_values);
   pvr_border_color_table_fill_entry(
      &entries[PVR_BORDER_COLOR_TABLE_INDEX_FLOAT_OPAQUE_BLACK_A4],
      a4_values,
      VK_FORMAT_A4R4G4B4_UNORM_PACK16,
      (const union pipe_color_union *)&black,
      false,
      dev_info);

   pvr_bo_cpu_unmap(device, table->table);

   return VK_SUCCESS;

err_destroy_mtx:
   simple_mtx_destroy(&table->mtx);
   vk_free(&device->vk.alloc, table);

   return result;
}

void pvr_arch_border_color_table_finish(struct pvr_device *const device)
{
#if MESA_DEBUG
   BITSET_SET_RANGE_INSIDE_WORD(device->border_color_table->unused_entries,
                                0,
                                PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES - 1);
   BITSET_NOT(device->border_color_table->unused_entries);
   assert(BITSET_IS_EMPTY(device->border_color_table->unused_entries));
#endif

   pvr_bo_free(device, device->border_color_table->table);
   simple_mtx_destroy(&device->border_color_table->mtx);
   vk_free(&device->vk.alloc, device->border_color_table);
}

static VkResult pvr_border_color_table_create_custom_entry(
   struct pvr_device *const device,
   const struct pvr_sampler *const sampler,
   struct pvr_border_color_table *const table,
   uint32_t *const index_out)
{
   const bool is_int = vk_border_color_is_int(sampler->vk.border_color);
   const VkClearColorValue color = sampler->vk.border_color_value;
   const VkFormat vk_format = sampler->vk.format;
   BITSET_DECLARE(values, PVR_BORDER_COLOR_TABLE_NR_VALUES);
   struct pvr_border_color_table_entry new_entry = { 0 };
   struct pvr_border_color_table_custom_entry *custom_entry;
   struct pvr_border_color_table_entry *entries;
   uint32_t value;
   bool map_table;
   VkResult result;
   int32_t index;

   assert(vk_format != VK_FORMAT_UNDEFINED);

   pvr_border_color_get_values(vk_format, values);
   pvr_border_color_table_fill_entry(&new_entry,
                                     values,
                                     vk_format,
                                     (const union pipe_color_union *)&color,
                                     is_int,
                                     &device->pdevice->dev_info);

   simple_mtx_lock(&table->mtx);

   map_table = !table->table->bo->map;
   if (map_table) {
      result = pvr_bo_cpu_map_unchanged(device, table->table);
      if (result != VK_SUCCESS)
         goto err_unlock;
   }

   entries = table->table->bo->map;

   index =
      pvr_border_color_table_find_entry(table, entries, values, &new_entry);
   if (index < 0) {
      index = pvr_border_color_table_alloc_entry(table);
      if (index < 0)
         goto err_unmap_table;
   }

   custom_entry = &table->custom_entries[index];

   BITSET_FOREACH_SET (value, values, PVR_BORDER_COLOR_TABLE_NR_VALUES) {
      if (custom_entry->value_refcounts[value]++ == 0) {
         *pvr_border_color_table_entry_value(&entries[index], value) =
            *pvr_border_color_table_entry_value(&new_entry, value);
      }
   }

   custom_entry->refcount++;

   if (map_table)
      pvr_bo_cpu_unmap(device, table->table);

   simple_mtx_unlock(&table->mtx);

   *index_out = index;

   return VK_SUCCESS;

err_unmap_table:
   if (map_table)
      pvr_bo_cpu_unmap(device, table->table);

err_unlock:
   simple_mtx_unlock(&table->mtx);

   return vk_errorf(sampler,
                    VK_ERROR_OUT_OF_DEVICE_MEMORY,
                    "Failed to allocate border color table entry");
}

VkResult pvr_arch_border_color_table_get_or_create_entry(
   struct pvr_device *const device,
   const struct pvr_sampler *const sampler,
   struct pvr_border_color_table *const table,
   uint32_t *const index_out)
{
   const VkBorderColor vk_type = sampler->vk.border_color;

   if (vk_type <= PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES) {
      *index_out = vk_type;
      return VK_SUCCESS;
   }

   return pvr_border_color_table_create_custom_entry(device,
                                                     sampler,
                                                     table,
                                                     index_out);
}

void pvr_arch_border_color_table_release_entry(
   struct pvr_border_color_table *const table,
   const struct pvr_sampler *const sampler)
{
   const uint32_t index = sampler->border_color_table_index;
   BITSET_DECLARE(values, PVR_BORDER_COLOR_TABLE_NR_VALUES);
   struct pvr_border_color_table_custom_entry *custom_entry;
   uint32_t value;

   if (index < PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES)
      return;

   pvr_border_color_get_values(sampler->vk.format, values);

   simple_mtx_lock(&table->mtx);

   custom_entry = &table->custom_entries[index];

   BITSET_FOREACH_SET (value, values, PVR_BORDER_COLOR_TABLE_NR_VALUES) {
      assert(custom_entry->value_refcounts[value] > 0);
      custom_entry->value_refcounts[value]--;
   }

   assert(custom_entry->refcount > 0);
   if (--custom_entry->refcount == 0)
      pvr_border_color_table_free_entry(table, index);

   simple_mtx_unlock(&table->mtx);
}
