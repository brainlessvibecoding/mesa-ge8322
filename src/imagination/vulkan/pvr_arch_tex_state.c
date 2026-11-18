/*
 * Copyright © 2022 Imagination Technologies Ltd.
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

#include <stdint.h>
#include <vulkan/vulkan.h>

#include "hwdef/rogue_hw_defs.h"
#include "pco/pco_common.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#include "pvr_physical_device.h"
#include "pvr_tex_state.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_log.h"

static enum ROGUE_TEXSTATE_SWIZ pvr_get_hw_swizzle(VkComponentSwizzle comp,
                                                   enum pipe_swizzle swz)
{
   switch (swz) {
   case PIPE_SWIZZLE_0:
      return ROGUE_TEXSTATE_SWIZ_SRC_ZERO;
   case PIPE_SWIZZLE_1:
      return ROGUE_TEXSTATE_SWIZ_SRC_ONE;
   case PIPE_SWIZZLE_X:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_0;
   case PIPE_SWIZZLE_Y:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_1;
   case PIPE_SWIZZLE_Z:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_2;
   case PIPE_SWIZZLE_W:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_3;
   case PIPE_SWIZZLE_NONE:
      if (comp == VK_COMPONENT_SWIZZLE_A)
         return ROGUE_TEXSTATE_SWIZ_SRC_ONE;
      else
         return ROGUE_TEXSTATE_SWIZ_SRC_ZERO;
   default:
      UNREACHABLE("Unknown enum pipe_swizzle");
   };
}

static enum ROGUE_TEXSTATE_FORMAT
pvr_chroma_swap_format(enum ROGUE_TEXSTATE_FORMAT format)
{
   switch (format) {
   case ROGUE_TEXSTATE_FORMAT_YUV420_2PLANE:
      return ROGUE_TEXSTATE_FORMAT_YVU420_2PLANE;
   case ROGUE_TEXSTATE_FORMAT_YUV420_3PLANE:
      return ROGUE_TEXSTATE_FORMAT_YVU420_3PLANE;
   case ROGUE_TEXSTATE_FORMAT_YVU420_2PLANE:
      return ROGUE_TEXSTATE_FORMAT_YUV420_2PLANE;
   case ROGUE_TEXSTATE_FORMAT_YVU420_3PLANE:
      return ROGUE_TEXSTATE_FORMAT_YUV420_3PLANE;
   case ROGUE_TEXSTATE_FORMAT_YUYV:
      return ROGUE_TEXSTATE_FORMAT_YVYU;
   case ROGUE_TEXSTATE_FORMAT_YVYU:
      return ROGUE_TEXSTATE_FORMAT_YUYV;
   case ROGUE_TEXSTATE_FORMAT_UYVY:
      return ROGUE_TEXSTATE_FORMAT_VYUY;
   case ROGUE_TEXSTATE_FORMAT_VYUY:
      return ROGUE_TEXSTATE_FORMAT_UYVY;
   default:
      UNREACHABLE("Unsupported format");
      return ROGUE_TEXSTATE_FORMAT_INVALID;
   }
}

static uint32_t setup_pck_info(VkFormat vk_format)
{
   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   bool scale = false;
   bool roundzero = false;
   bool split = false;
   enum pco_pck_format pck_format =
      pco_pipe_to_pck_format(format, &scale, &roundzero, &split);

   /* Invalidate the format bits, but clear the rest so they can still be set.
    */
   if (pck_format == ~0)
      pck_format = PVR_PCK_FORMAT_INVALID;

   uint32_t pck_info = pck_format;
   if (split)
      pck_info |= PVR_PCK_INFO_SPLIT_BIT;

   if (scale)
      pck_info |= PVR_PCK_INFO_SCALE_BIT;

   if (roundzero)
      pck_info |= PVR_PCK_INFO_ROUNDZERO_BIT;

   if (util_format_is_unorm(format))
      pck_info |= PVR_PCK_INFO_UNORM_BIT;

   /* Formats stored blue first are packed as their red first counterparts,
    * with red and blue swapped.
    */
   if (util_format_description(format)->swizzle[0] == PIPE_SWIZZLE_Z)
      pck_info |= PVR_PCK_INFO_SWAP_RB_BIT;

   /* Formatless writes of integers clamp them to the channels' range. */
   if (util_format_is_pure_integer(format) &&
       util_format_get_max_channel_size(format) < 32) {
      const struct util_format_description *desc =
         util_format_description(format);

      for (unsigned c = 0; c < desc->nr_channels; c++) {
         pck_info |= desc->channel[c].size
                     << PVR_PCK_INFO_INT_SIZE_OFFSET(c);
      }

      pck_info |= (util_format_is_pure_uint(format)
                      ? PVR_PCK_INFO_INT_CLAMP_UINT
                      : PVR_PCK_INFO_INT_CLAMP_SINT)
                  << PVR_PCK_INFO_INT_CLAMP_OFFSET;
   }

   return pck_info;
}

VkResult pvr_arch_pack_tex_state(struct pvr_device *device,
                                 const struct pvr_texture_state_info *info,
                                 struct pvr_image_descriptor *state)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const struct vk_format_ycbcr_info *ycbcr =
      vk_format_get_ycbcr_info(info->format);
   enum pvr_memlayout mem_layout;
   VkImageViewType iview_type;

   if (info->type == VK_IMAGE_VIEW_TYPE_1D &&
       info->mem_layout == PVR_MEMLAYOUT_LINEAR) {
      /* Change the memory layout to twiddled as there isn't a TEXSTATE_TEXTYPE
       * for 1D linear and 1D twiddled is equivalent.
       */
      mem_layout = PVR_MEMLAYOUT_TWIDDLED;
   } else {
      mem_layout = info->mem_layout;
   }

   if (info->is_cube && info->tex_state_type != PVR_TEXTURE_STATE_SAMPLE)
      iview_type = VK_IMAGE_VIEW_TYPE_2D;
   else
      iview_type = info->type;

   pvr_csb_pack (&state->words[0], TEXSTATE_IMAGE_WORD0, word0) {
      if (mem_layout == PVR_MEMLAYOUT_LINEAR) {
         switch (iview_type) {
         case VK_IMAGE_VIEW_TYPE_2D:
         case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
            word0.textype = ROGUE_TEXSTATE_TEXTYPE_STRIDE;
            break;

         default:
            return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
         }
      } else if (mem_layout == PVR_MEMLAYOUT_TWIDDLED) {
         switch (iview_type) {
         case VK_IMAGE_VIEW_TYPE_1D:
         case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
            word0.textype = ROGUE_TEXSTATE_TEXTYPE_1D;
            break;

         case VK_IMAGE_VIEW_TYPE_2D:
         case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
            word0.textype = ROGUE_TEXSTATE_TEXTYPE_2D;
            break;

         case VK_IMAGE_VIEW_TYPE_CUBE:
         case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
            word0.textype = ROGUE_TEXSTATE_TEXTYPE_CUBE;
            break;

         default:
            return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
         }
      } else if (mem_layout == PVR_MEMLAYOUT_3DTWIDDLED) {
         switch (iview_type) {
         case VK_IMAGE_VIEW_TYPE_2D:
         case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
         case VK_IMAGE_VIEW_TYPE_3D:
            word0.textype = ROGUE_TEXSTATE_TEXTYPE_3D;
            break;

         default:
            return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
         }
      } else {
         UNREACHABLE("Unknown memory layout");
      }

      /* When sampling from a combined D/S image, the TPU will default to only
       * the depth aspect.
       * The driver must select the correct single aspect format when sampling
       * to avoid this.
       */
      word0.texformat =
         pvr_arch_get_tex_format_aspect(info->format, info->aspect_mask);

      if (info->swap_chroma) {
         word0.texformat = pvr_chroma_swap_format(word0.texformat);
      }

      word0.smpcnt = util_logbase2(info->sample_count);
      word0.swiz0 =
         pvr_get_hw_swizzle(VK_COMPONENT_SWIZZLE_R, info->swizzle[0]);
      word0.swiz1 =
         pvr_get_hw_swizzle(VK_COMPONENT_SWIZZLE_G, info->swizzle[1]);
      word0.swiz2 =
         pvr_get_hw_swizzle(VK_COMPONENT_SWIZZLE_B, info->swizzle[2]);
      word0.swiz3 =
         pvr_get_hw_swizzle(VK_COMPONENT_SWIZZLE_A, info->swizzle[3]);

      /* Gamma */
      if (vk_format_is_srgb(info->format)) {
         /* Gamma for 2 Component Formats has to be handled differently. */
         if (vk_format_get_nr_components(info->format) == 2) {
            /* Enable Gamma only for Channel 0 if Channel 1 is an Alpha
             * Channel.
             */
            if (vk_format_has_alpha(info->format)) {
               word0.twocomp_gamma = ROGUE_TEXSTATE_TWOCOMP_GAMMA_R;
            } else {
               /* Otherwise Enable Gamma for both the Channels. */
               word0.twocomp_gamma = ROGUE_TEXSTATE_TWOCOMP_GAMMA_RG;

               /* If Channel 0 happens to be the Alpha Channel, the
                * ALPHA_MSB bit would not be set thereby disabling Gamma
                * for Channel 0.
                */
            }
         } else {
            word0.gamma = ROGUE_TEXSTATE_GAMMA_ON;
         }
      }

      word0.width = info->extent.width - 1;
      if (iview_type != VK_IMAGE_VIEW_TYPE_1D &&
          iview_type != VK_IMAGE_VIEW_TYPE_1D_ARRAY)
         word0.height = info->extent.height - 1;
   }

   if (ycbcr) {
      pvr_csb_pack (&state->words[1], TEXSTATE_YUV_IMAGE_WORD1, word1) {
         word1.chroma_interpolation_v = 0;
         word1.chroma_interpolation_u = 0;
         word1.stride = info->stride - 1;
         word1.texaddr = PVR_DEV_ADDR_OFFSET(info->addr, info->offset);
         word1.csc_coeff_index = info->csc_coeff_index;
      }
   } else if (mem_layout == PVR_MEMLAYOUT_LINEAR) {
      pvr_csb_pack (&state->words[1], TEXSTATE_STRIDE_IMAGE_WORD1, word1) {
         assert(info->stride > 0U);
         word1.stride = info->stride - 1U;
         word1.num_mip_levels = info->mip_levels;
         word1.mipmaps_present = info->mipmaps_present;

         word1.texaddr = PVR_DEV_ADDR_OFFSET(info->addr, info->offset);

         if (vk_format_is_alpha_on_msb(info->format))
            word1.alpha_msb = true;

         if (!PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup) &&
             !PVR_HAS_FEATURE(dev_info, tpu_image_state_v2)) {
            if (info->flags & PVR_TEXFLAGS_INDEX_LOOKUP ||
                info->flags & PVR_TEXFLAGS_BUFFER)
               word1.index_lookup = true;
         }

         if (info->flags & PVR_TEXFLAGS_BUFFER)
            word1.mipmaps_present = false;

         if (vk_format_is_compressed(info->format)) {
            if (PVR_HAS_FEATURE(dev_info, tpu_image_state_v2))
               word1.tpu_image_state_v2_compression_mode =
                  ROGUE_TEXSTATE_COMPRESSION_MODE_TPU;
            else
               word1.tpu_compression = true;
         }
      }
   } else {
      pvr_csb_pack (&state->words[1], TEXSTATE_IMAGE_WORD1, word1) {
         word1.num_mip_levels = info->mip_levels;
         word1.mipmaps_present = info->mipmaps_present;
         word1.baselevel = info->base_level;

         if (iview_type == VK_IMAGE_VIEW_TYPE_3D ||
             /* 2d view of 3d */
             (iview_type == VK_IMAGE_VIEW_TYPE_2D &&
              mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)) {
            if (info->extent.depth > 0)
               word1.depth = info->extent.depth - 1;
         } else {
            uint32_t array_layers = info->array_size;

            if (iview_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)
               array_layers /= 6;

            if (array_layers > 0)
               word1.depth = array_layers - 1;
         }

         word1.texaddr = PVR_DEV_ADDR_OFFSET(info->addr, info->offset);

         if (!PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup) &&
             !PVR_HAS_FEATURE(dev_info, tpu_image_state_v2)) {
            if (info->flags & PVR_TEXFLAGS_INDEX_LOOKUP ||
                info->flags & PVR_TEXFLAGS_BUFFER)
               word1.index_lookup = true;
         }

         if (info->flags & PVR_TEXFLAGS_BUFFER)
            word1.mipmaps_present = false;

         if (info->flags & PVR_TEXFLAGS_BORDER)
            word1.border = true;

         if (info->flags & PVR_TEXFLAGS_FBC) {
            assert(!PVR_HAS_FEATURE(dev_info, tpu_image_state_v2));
            word1.frame_buffer_compression = true;
         }

         if (vk_format_is_alpha_on_msb(info->format))
            word1.alpha_msb = true;

         if (vk_format_is_compressed(info->format)) {
            if (PVR_HAS_FEATURE(dev_info, tpu_image_state_v2))
               word1.tpu_image_state_v2_compression_mode =
                  ROGUE_TEXSTATE_COMPRESSION_MODE_TPU;
            else
               word1.tpu_compression = true;
         }
      }
   }

   if (info->buffer_elems)
      state->meta[PCO_IMAGE_META_BUFFER_OFFSET] = info->buffer_offset;
   else
      state->meta[PCO_IMAGE_META_LAYER_SIZE] = info->layer_size;
   state->meta[PCO_IMAGE_META_BUFFER_ELEMS] = info->buffer_elems;
   state->meta[PCO_IMAGE_META_Z_SLICE] = info->z_slice;
   state->meta[PCO_IMAGE_META_PCK_INFO] = setup_pck_info(info->format);

   /* As the state words give them: a stride state has no base level and a
    * depth of one.
    */
   const bool stride = mem_layout == PVR_MEMLAYOUT_LINEAR;
   const uint32_t base_level = stride ? 0 : info->base_level;

   state->meta[PCO_IMAGE_META_SIZE_X] = u_minify(info->extent.width, base_level);
   state->meta[PCO_IMAGE_META_SIZE_Y] =
      iview_type == VK_IMAGE_VIEW_TYPE_1D ||
            iview_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY
         ? 1
         : u_minify(info->extent.height, base_level);

   if (stride) {
      state->meta[PCO_IMAGE_META_SIZE_Z] = 1;
   } else if (iview_type == VK_IMAGE_VIEW_TYPE_3D ||
              (iview_type == VK_IMAGE_VIEW_TYPE_2D &&
               mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)) {
      state->meta[PCO_IMAGE_META_SIZE_Z] =
         u_minify(info->extent.depth, base_level);
   } else {
      uint32_t array_layers = info->array_size;

      if (iview_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)
         array_layers /= 6;

      state->meta[PCO_IMAGE_META_SIZE_Z] = MAX2(array_layers, 1);
   }

   state->meta[PCO_IMAGE_META_LEVELS] = info->mip_levels;

   return VK_SUCCESS;
}
