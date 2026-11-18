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

#ifndef PVR_BORDER_H
#define PVR_BORDER_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "util/bitset.h"
#include "util/simple_mtx.h"

#include "pvr_csb.h"
#include "pvr_limits.h"
#include "pvr_macros.h"

#define PVR_BORDER_COLOR_TABLE_NR_ENTRIES \
   (ROGUE_TEXSTATE_SAMPLER_WORD0_BORDERCOLOR_INDEX_MAX_SIZE + 1)

#define PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES \
   (VK_BORDER_COLOR_INT_OPAQUE_WHITE + 1)

#define PVR_BORDER_COLOR_TABLE_NR_CUSTOM_ENTRIES \
   (PVR_BORDER_COLOR_TABLE_NR_ENTRIES -          \
    PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES)

/* An entry has a value for each uncompressed and each compressed texture
 * format.
 */
#define PVR_BORDER_COLOR_TABLE_NR_VALUES (2U * PVR_TEX_FORMAT_COUNT)

/* Forward declaration from "pvr_common.h" */
struct pvr_sampler;

/* Forward declaration from "pvr_bo.h" */
struct pvr_bo;

/* Forward declaration from "pvr_device.h" */
struct pvr_device;

struct pvr_device_info;

struct pvr_border_color_table {
   /* Samplers can be created and destroyed on several threads at once. */
   simple_mtx_t mtx;

   BITSET_DECLARE(unused_entries, PVR_BORDER_COLOR_TABLE_NR_ENTRIES);

   /* A sampler with a custom color reads only the values of its entry for
    * the texture formats of its image views, so samplers share an entry
    * where the values they read are the same.
    */
   struct pvr_border_color_table_custom_entry {
      uint32_t refcount;
      uint32_t value_refcounts[PVR_BORDER_COLOR_TABLE_NR_VALUES];
   } custom_entries[PVR_BORDER_COLOR_TABLE_NR_ENTRIES];

   /* Contains an array of:
    * PVR_BORDER_COLOR_TABLE_NR_ENTRIES x struct pvr_border_color_table_entry
    */
   struct pvr_bo *table;
};

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(border_color_table_init)(struct pvr_device *const device);
#   define pvr_arch_border_color_table_init \
      PVR_PER_ARCH(border_color_table_init)

void PVR_PER_ARCH(border_color_table_finish)(struct pvr_device *device);
#   define pvr_arch_border_color_table_finish \
      PVR_PER_ARCH(border_color_table_finish)

VkResult PVR_PER_ARCH(border_color_table_get_or_create_entry)(
   struct pvr_device *device,
   const struct pvr_sampler *sampler,
   struct pvr_border_color_table *table,
   uint32_t *index_out);
#   define pvr_arch_border_color_table_get_or_create_entry \
      PVR_PER_ARCH(border_color_table_get_or_create_entry)

void PVR_PER_ARCH(border_color_table_release_entry)(
   struct pvr_border_color_table *table,
   const struct pvr_sampler *sampler);
#   define pvr_arch_border_color_table_release_entry \
      PVR_PER_ARCH(border_color_table_release_entry)

bool
   PVR_PER_ARCH(border_color_read_rough)(const struct pvr_device_info *dev_info,
                                         VkFormat vk_format,
                                         const float color[static 4],
                                         float read[static 4]);
#   define pvr_arch_border_color_read_rough \
      PVR_PER_ARCH(border_color_read_rough)

#endif

static inline bool pvr_border_color_table_is_index_valid(
   const struct pvr_border_color_table *const table,
   const uint32_t index)
{
   return !BITSET_TEST(table->unused_entries, index);
}

/* The texture unit swizzles a border color as it swizzles texels. Image
 * views of VK_FORMAT_A4R4G4B4_UNORM_PACK16 and VK_FORMAT_A4B4G4R4_UNORM_PACK16
 * read the A4R4G4B4 texture format with alpha from its blue channel, so they
 * cannot share the opaque black of the other views of that texture format.
 * Theirs is in the integer opaque black entry: all views of the texture
 * format are unorm, and an integer border color is undefined for them.
 */
#define PVR_BORDER_COLOR_TABLE_INDEX_FLOAT_OPAQUE_BLACK_A4 \
   VK_BORDER_COLOR_INT_OPAQUE_BLACK

/* The entry that image views of view_format read for a sampler's entry. */
static inline uint32_t
pvr_border_color_table_index_for_view(const uint32_t index,
                                      const VkFormat view_format)
{
   if (index == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK &&
       (view_format == VK_FORMAT_A4R4G4B4_UNORM_PACK16 ||
        view_format == VK_FORMAT_A4B4G4R4_UNORM_PACK16)) {
      return PVR_BORDER_COLOR_TABLE_INDEX_FLOAT_OPAQUE_BLACK_A4;
   }

   return index;
}

#endif /* PVR_BORDER_H */
