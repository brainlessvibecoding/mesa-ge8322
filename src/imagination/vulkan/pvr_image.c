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

#include "pvr_image.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "drm-uapi/drm_fourcc.h"
#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_utils.h"
#include "pvr_buffer.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_tex_state.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"
#include "wsi_common.h"

static bool pvr_image_is_ds_attachment(const struct pvr_image *image)
{
   return vk_format_is_depth_or_stencil(image->vk.format) &&
          ((image->vk.usage | image->vk.stencil_usage) &
           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
}

/* The ZLS loads and stores a depth/stencil attachment twiddled or with a
 * stride of whole tiles. Twiddled, it takes the power of two size in each
 * direction: a 712x1386 attachment the memory of 1024x2048, against 720x1392
 * with a stride. An attachment of one level, layer and sample gets a stride
 * when that is smaller.
 */
static bool pvr_image_ds_uses_stride(const struct pvr_device_info *dev_info,
                                     const struct pvr_image *image)
{
   const VkExtent3D *extent = &image->vk.extent;
   uint32_t tile_x;
   uint32_t tile_y;

   if (image->vk.image_type != VK_IMAGE_TYPE_2D ||
       !pvr_image_is_ds_attachment(image) || image->vk.mip_levels != 1 ||
       image->vk.array_layers != 1 ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT) {
      return false;
   }

   rogue_get_zls_tile_size_xy(dev_info, &tile_x, &tile_y);

   return (uint64_t)ALIGN_POT(extent->width, tile_x) *
             ALIGN_POT(extent->height, tile_y) <
          (uint64_t)util_next_power_of_two(extent->width) *
             util_next_power_of_two(extent->height);
}

/* Twiddled, a colour image takes the power of two size in each direction as
 * well: the texture of a 720x1440 window the memory of 1024x2048. The texture
 * unit samples an image with a stride and the PBE writes one, so an image of
 * one level, layer and sample gets a stride when twiddling would take half as
 * much memory again. Storage images stay twiddled, as image atomics compute
 * twiddled addresses, and so do block-compressed ones.
 */
static bool pvr_image_color_uses_stride(const struct pvr_image *image,
                                        unsigned pbe_stride_align)
{
   const VkExtent3D *extent = &image->vk.extent;

   if (image->vk.image_type != VK_IMAGE_TYPE_2D || image->vk.mip_levels != 1 ||
       image->vk.array_layers != 1 ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT) {
      return false;
   }

   if (vk_format_is_depth_or_stencil(image->vk.format) ||
       vk_format_is_compressed(image->vk.format) ||
       (image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
      return false;
   }

   return 2 * (uint64_t)util_next_power_of_two(extent->width) *
             util_next_power_of_two(extent->height) >=
          3 * (uint64_t)align(extent->width, pbe_stride_align) *
             extent->height;
}

static void pvr_image_init_memlayout(const struct pvr_device_info *dev_info,
                                     struct pvr_image *image,
                                     unsigned pbe_stride_align)
{
   switch (image->vk.tiling) {
   default:
      UNREACHABLE("bad VkImageTiling");
   case VK_IMAGE_TILING_OPTIMAL:
      if (image->vk.wsi_legacy_scanout ||
          vk_format_get_ycbcr_info(image->vk.format) ||
          pvr_image_ds_uses_stride(dev_info, image) ||
          pvr_image_color_uses_stride(image, pbe_stride_align))
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      else if (image->vk.image_type == VK_IMAGE_TYPE_3D)
         image->memlayout = PVR_MEMLAYOUT_3DTWIDDLED;
      else
         image->memlayout = PVR_MEMLAYOUT_TWIDDLED;
      break;
   case VK_IMAGE_TILING_LINEAR:
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT:
      /* Support only LINEAR now */
      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR);
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   }
}

static void pvr_image_plane_init_physical_extent(
   const struct pvr_device_info *dev_info,
   struct pvr_image *image,
   const VkImageCreateInfo *pCreateInfo,
   unsigned pbe_stride_align,
   const struct vk_format_ycbcr_info *ycbcr_info,
   uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   bool explicit_pitch = false;

   /* clang-format off */
   if (image->vk.mip_levels > 1 ||
      image->memlayout == PVR_MEMLAYOUT_TWIDDLED ||
      image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
      /* clang-format on */
      plane->physical_extent.width =
         util_next_power_of_two(image->vk.extent.width);
      plane->physical_extent.height =
         util_next_power_of_two(image->vk.extent.height);
      plane->physical_extent.depth =
         util_next_power_of_two(image->vk.extent.depth);
   } else {
      assert(image->memlayout == PVR_MEMLAYOUT_LINEAR);
      plane->physical_extent = image->vk.extent;

      /* Align the image for being rendered to (written by the PBE). */
      plane->physical_extent.width =
         align(plane->physical_extent.width, pbe_stride_align);

      /* The ZLS loads and stores whole tiles, its stride a row of them. */
      if (pvr_image_is_ds_attachment(image)) {
         uint32_t tile_x;
         uint32_t tile_y;

         rogue_get_zls_tile_size_xy(dev_info, &tile_x, &tile_y);

         plane->physical_extent.width =
            ALIGN_POT(plane->physical_extent.width, tile_x);
         plane->physical_extent.height =
            ALIGN_POT(plane->physical_extent.height, tile_y);
      }

      if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
         const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
            vk_find_struct_const(
               pCreateInfo->pNext,
               IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
         if (explicit_mod) {
            const uint32_t bpp = vk_format_get_blocksize(
               vk_format_get_plane_format(image->vk.format, i));
            plane->physical_extent.width =
              explicit_mod->pPlaneLayouts[i].rowPitch / bpp;
            explicit_pitch = true;
         }
      }
   }

   if (ycbcr_info) {
      /* A plane's row pitch already counts the plane's own texels. */
      if (!explicit_pitch) {
         plane->physical_extent.width /=
            ycbcr_info->planes[i].denominator_scales[0];
      }
      plane->physical_extent.height /=
         ycbcr_info->planes[i].denominator_scales[1];
   }
}

static void pvr_image_init_physical_extent(const struct pvr_device_info *dev_info,
                                           struct pvr_image *image,
                                           const VkImageCreateInfo *pCreateInfo,
                                           unsigned pbe_stride_align)
{
   assert(image->memlayout != PVR_MEMLAYOUT_UNDEFINED);

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(image->vk.format);

   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_init_physical_extent(dev_info,
                                           image,
                                           pCreateInfo,
                                           pbe_stride_align,
                                           ycbcr_info,
                                           plane);
   }
}

/* A compressed image in twiddled layout is twiddled by blocks. The texture
 * unit counts the blocks of the base level from the image's own size, rounds
 * them up to a power of two in each direction and halves them for each level.
 * With blocks a power of two texels wide and high that is what the power of
 * two size of the image gives, with other blocks it is not.
 */
static VkExtent3D pvr_twiddled_block_extent(const struct pvr_image *image)
{
   VkExtent3D blocks =
      vk_image_extent_to_elements(&image->vk, image->vk.extent);

   blocks.width = util_next_power_of_two(blocks.width);
   blocks.height = util_next_power_of_two(blocks.height);
   blocks.depth = util_next_power_of_two(blocks.depth);

   return blocks;
}

static void pvr_image_plane_setup_mip_levels(struct pvr_image *image, uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   VkFormat plane_format = vk_format_get_plane_format(image->vk.format, i);

   const uint32_t extent_alignment =
      image->vk.image_type == VK_IMAGE_TYPE_3D ? 4 : 1;
   const unsigned int cpp = vk_format_get_blocksize(plane_format);
   const bool twiddled_blocks = image->memlayout == PVR_MEMLAYOUT_TWIDDLED &&
                                vk_format_is_block_compressed(plane_format);
   VkExtent3D extent =
      twiddled_blocks
         ? pvr_twiddled_block_extent(image)
         : vk_image_extent_to_elements(&image->vk, plane->physical_extent);

   assert(image->vk.mip_levels <= ARRAY_SIZE(plane->mip_levels));

   plane->layer_size = 0;

   for (uint32_t i = 0; i < image->vk.mip_levels; i++) {
      struct pvr_mip_level *mip_level = &plane->mip_levels[i];

      mip_level->pitch = cpp * align(extent.width, extent_alignment);
      mip_level->height_pitch = align(extent.height, extent_alignment);
      mip_level->size = image->vk.samples * mip_level->pitch *
                        mip_level->height_pitch *
                        align(extent.depth, extent_alignment);
      mip_level->offset = plane->layer_size;

      plane->layer_size += mip_level->size;

      extent.height = u_minify(extent.height, 1);
      extent.width = u_minify(extent.width, 1);
      extent.depth = u_minify(extent.depth, 1);
   }

   if (image->vk.mip_levels > 1) {
      /* The hw calculates layer strides as if a full mip chain up until 1x1x1
       * were present so we need to account for that in the `layer_size`.
       */
      while (extent.height != 1 || extent.width != 1 || extent.depth != 1) {
         const uint32_t height_pitch = align(extent.height, extent_alignment);
         const uint32_t pitch = cpp * align(extent.width, extent_alignment);

         plane->layer_size += image->vk.samples * pitch * height_pitch *
                              align(extent.depth, extent_alignment);

         extent.height = u_minify(extent.height, 1);
         extent.width = u_minify(extent.width, 1);
         extent.depth = u_minify(extent.depth, 1);
      }
   }

   /* TODO: It might be useful to store the alignment in the image so it can be
    * checked (via an assert?) when setting
    * RGX_CR_TPU_TAG_CEM_4K_FACE_PACKING_EN, assuming this is where the
    * requirement comes from.
    */
   if (image->vk.array_layers > 1)
      plane->layer_size = align64(plane->layer_size, image->alignment);

   plane->size = plane->layer_size * image->vk.array_layers;
}

static void pvr_image_setup_mip_levels(struct pvr_image *image,
                                       const VkImageCreateInfo *pCreateInfo)
{
   const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod = NULL;
   VkDeviceSize offset = 0;

   if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      explicit_mod =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
   }

   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_setup_mip_levels(image, plane);

      if (explicit_mod) {
         const VkSubresourceLayout *layouts = explicit_mod->pPlaneLayouts;

         image->data_offset = layouts[0].offset;
         image->planes[plane].offset = layouts[plane].offset - layouts[0].offset;
         offset = MAX2(offset,
                       image->planes[plane].offset + image->planes[plane].size);
      } else {
         offset = align(offset, image->alignment);
         image->planes[plane].offset = offset;
         offset += image->planes[plane].size;
      }
   }

   image->total_size = image->data_offset + offset;
}

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info);

/* Frame buffer compression: the PBE writes each 8x8 tile of a colour
 * attachment compressed into the place it takes uncompressed, with a 4-bit
 * header per tile in front of the image, and the texture unit decompresses
 * what it reads. Only 2D images of one level and layer in a 32-bit format,
 * which nothing but the PBE writes. The kernel invalidates the decompression
 * caches after the jobs that write them, which the firmware of the GE8320
 * that the GE8322 runs does not do.
 */
/* The formats the PBE and the texture unit compress with every texel exact
 * (docs/GPU.md, "Which formats compress"): four 8-bit normalized channels, and
 * the 10-, 16- and 32-bit ones vkcopy's join and upload tests and vkfbcfmt's
 * copies moved as they are. R16G16B16A16_SFLOAT came back with a NaN's payload
 * changed and B10G11R11_UFLOAT with bits of a texel lost, so neither is
 * compressed. Copies read and write a compressed image through its raw format:
 * the PBE stores red and blue less green, the texture unit adds green back
 * through the format's channels, and an integer format gave red minus green.
 * The 8-bit family is read and written as R8G8B8A8_UNORM, as before; the wider
 * formats are their own raw format.
 */
VkFormat pvr_image_fbc_raw_format(VkFormat format)
{
   const struct util_format_description *desc = vk_format_description(format);

   switch (format) {
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_R16G16B16A16_UNORM:
   case VK_FORMAT_R16G16B16A16_SNORM:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      return format;
   default:
      break;
   }

   if (!desc || desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->nr_channels != 4) {
      return VK_FORMAT_UNDEFINED;
   }

   for (uint32_t i = 0; i < 4; i++) {
      const struct util_format_channel_description *ch = &desc->channel[i];

      if (ch->size != 8 || (ch->type != UTIL_FORMAT_TYPE_UNSIGNED &&
                            ch->type != UTIL_FORMAT_TYPE_VOID)) {
         return VK_FORMAT_UNDEFINED;
      }

      if (ch->type == UTIL_FORMAT_TYPE_UNSIGNED && !ch->normalized)
         return VK_FORMAT_UNDEFINED;
   }

   return VK_FORMAT_R8G8B8A8_UNORM;
}

/* Whether images get frame buffer compression: version 3, where the kernel
 * invalidates the decompression caches, which the firmware of the GE8320
 * that the GE8322 runs does not do, and gives the process addresses of its own
 * for compressed images.
 */
bool pvr_device_compresses(const struct pvr_device *device)
{
   return device->pdevice->dev_runtime_info.fbcdc_version == 3 &&
          device->heaps.fbc_heap && !PVR_IS_DEBUG_SET(NO_FBC);
}

/* Whether a render area covers whole 8x8 tiles of a compressed image: the PBE
 * writes those in whole tiles, also where the render area ends, so the rest of
 * a tile has to be loaded.
 */
bool pvr_render_area_fbc_aligned(const VkRect2D *area,
                                 const struct pvr_image_view *iview)
{
   const uint32_t x1 = area->offset.x + area->extent.width;
   const uint32_t y1 = area->offset.y + area->extent.height;

   return !(area->offset.x & 7) && !(area->offset.y & 7) &&
          (!(x1 & 7) || x1 >= iview->vk.extent.width) &&
          (!(y1 & 7) || y1 >= iview->vk.extent.height);
}

static bool pvr_image_can_compress(const struct pvr_device *device,
                                   const VkImageCreateInfo *pCreateInfo,
                                   const struct pvr_image *image)
{
   const VkImageUsageFlags usage = image->vk.usage | image->vk.stencil_usage;
   const VkFormat raw_format = pvr_image_fbc_raw_format(image->vk.format);

   if (!pvr_device_compresses(device))
      return false;

   if (image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       image->memlayout != PVR_MEMLAYOUT_TWIDDLED ||
       image->vk.image_type != VK_IMAGE_TYPE_2D || image->plane_count != 1 ||
       image->vk.mip_levels != 1 || image->vk.array_layers != 1 ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT) {
      return false;
   }

   if (!(usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
       (usage & (VK_IMAGE_USAGE_STORAGE_BIT |
                 VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT))) {
      return false;
   }

   if (image->vk.external_handle_types ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_ALIAS_BIT |
                                  VK_IMAGE_CREATE_SPARSE_BINDING_BIT))) {
      return false;
   }

   if (vk_format_is_depth_or_stencil(image->vk.format) ||
       vk_format_is_compressed(image->vk.format) ||
       raw_format == VK_FORMAT_UNDEFINED) {
      return false;
   }

   /* Views in other formats must keep the channel layout. */
   if (image->vk.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) {
      const VkImageFormatListCreateInfo *list =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_FORMAT_LIST_CREATE_INFO);

      if (!list || !list->viewFormatCount)
         return false;

      for (uint32_t i = 0; i < list->viewFormatCount; i++) {
         if (pvr_image_fbc_raw_format(list->pViewFormats[i]) != raw_format)
            return false;
      }
   }

   /* Images under two tiles a side were decompressed wrong. */
   if (image->vk.extent.width < 16 || image->vk.extent.height < 16)
      return false;

   /* Under 128x128 the page of headers adds a quarter or more to an image's
    * memory, and each upload makes the next transfer wait for the
    * invalidation, for little memory traffic saved.
    */
   return PVR_IS_DEBUG_SET(FBC_SMALL) ||
          image->vk.extent.width * image->vk.extent.height >= 128 * 128;
}

/* The PBE writes a header for each 32 bits of a texel of each tile: 128
 * bytes before a 128x128 image of four 8-bit channels, 256 of four 16-bit
 * ones and 512 of four 32-bit ones.
 */
static uint32_t pvr_image_fbc_header_size(const struct pvr_image *image)
{
   const VkExtent3D *extent = &image->planes[0].physical_extent;
   const uint32_t words = vk_format_get_blocksize(image->vk.format) / 4;

   assert(words >= 1);

   return DIV_ROUND_UP(DIV_ROUND_UP(extent->width, 8) *
                          DIV_ROUND_UP(extent->height, 8) * words,
                       2);
}

static VkResult pvr_pick_modifier(const VkImageCreateInfo *pCreateInfo,
                                  unsigned pbe_stride_align,
                                  uint64_t *modifier)
{
   const VkImageDrmFormatModifierListCreateInfoEXT *mod_list =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);

   const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
      vk_find_struct_const(
         pCreateInfo->pNext,
         IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);

   /* Only support LINEAR now */
   *modifier = DRM_FORMAT_MOD_INVALID;

   if (mod_list)
      for (unsigned i = 0; i < mod_list->drmFormatModifierCount; i++)
         if (mod_list->pDrmFormatModifiers[i] == DRM_FORMAT_MOD_LINEAR)
            *modifier = DRM_FORMAT_MOD_LINEAR;

   if (explicit_mod) {
      const struct vk_format_ycbcr_info *ycbcr_info =
         vk_format_get_ycbcr_info(pCreateInfo->format);
      const uint8_t plane_count = vk_format_get_plane_count(pCreateInfo->format);
      const VkSubresourceLayout *layouts = explicit_mod->pPlaneLayouts;

      assert(explicit_mod->drmFormatModifier == DRM_FORMAT_MOD_LINEAR &&
             explicit_mod->drmFormatModifierPlaneCount == plane_count);
      *modifier = explicit_mod->drmFormatModifier;

      for (uint8_t i = 0; i < plane_count; i++) {
         const uint32_t bpp = vk_format_get_blocksize(
            vk_format_get_plane_format(pCreateInfo->format, i));
         const uint32_t width =
            vk_format_get_plane_width(pCreateInfo->format,
                                      i,
                                      pCreateInfo->extent.width);

         /* Texture and plane addresses are in dwords, and the other planes
          * are found from the first one.
          */
         if (layouts[i].offset % 4 != 0 || layouts[i].offset < layouts[0].offset)
            return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

         /* Rendering, which needs the PBE's pitch, can only target plane 0. */
         if (layouts[i].rowPitch % (bpp * (i == 0 ? pbe_stride_align : 1)) != 0)
            return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

         if (layouts[i].rowPitch < width * bpp)
            return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

         /* The texture state has one stride, the first plane's in texels,
          * from which the texture unit steps through the other planes too.
          */
         if (i > 0) {
            const uint32_t bpp0 = vk_format_get_blocksize(
               vk_format_get_plane_format(pCreateInfo->format, 0));
            const uint32_t x_scale = ycbcr_info->planes[i].denominator_scales[0];

            if (layouts[i].rowPitch * x_scale * bpp0 !=
                layouts[0].rowPitch * bpp) {
               return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
            }
         }
      }
   }

   return VK_SUCCESS;
}

VkResult pvr_CreateImage(VkDevice _device,
                         const VkImageCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkImage *pImage)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image *image;

   if (wsi_common_is_swapchain_image(pCreateInfo)) {
      return wsi_common_create_swapchain_image(&device->pdevice->wsi_device,
                                               pCreateInfo,
                                               pImage);
   }

   image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = pvr_image_init(device, pCreateInfo, image);
   if (result != VK_SUCCESS) {
      vk_image_destroy(&device->vk, pAllocator, &image->vk);
      return vk_error(device, result);
   }

   *pImage = pvr_image_to_handle(image);

   return VK_SUCCESS;
}

void pvr_DestroyImage(VkDevice _device,
                      VkImage _image,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, _image);

   if (!image)
      return;

   pvr_image_fini(device, image);
   vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

VkResult pvr_image_init(struct pvr_device *device,
                        const VkImageCreateInfo *pCreateInfo,
                        struct pvr_image *image)
{
   unsigned pbe_stride_align = get_pbe_stride_align(&device->pdevice->dev_info);

   image->plane_count = vk_format_get_plane_count(image->vk.format);
   image->disjoint = image->plane_count > 1 &&
                     (pCreateInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT);
   image->alignment = device->pdevice->ws->page_size;

   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      VkResult result = pvr_pick_modifier(pCreateInfo,
                                          pbe_stride_align,
                                          &image->vk.drm_format_mod);
      if (result != VK_SUCCESS)
         return result;

      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR);
   }

   pvr_image_init_memlayout(&device->pdevice->dev_info,
                            image,
                            pbe_stride_align);
   pvr_image_init_physical_extent(&device->pdevice->dev_info,
                                  image,
                                  pCreateInfo,
                                  pbe_stride_align);
   pvr_image_setup_mip_levels(image, pCreateInfo);

   if (pvr_image_can_compress(device, pCreateInfo, image)) {
      image->fbc_offset =
         align(pvr_image_fbc_header_size(image), image->alignment);
      image->total_size += image->fbc_offset;
   }

   /* The image takes its address in the one mapping of its memory
    * (pvr_bind_memory()), so it needs the alignment of the hardware that
    * reads and writes it alone: the texture and PBE addresses are in dwords,
    * the ZLS's in 16 bytes. A cache line keeps the images and buffers of a
    * memory off each other's lines. A compressed image keeps its window's
    * page, and so do those laid out in pages (array layers, which the TPU may
    * pack to 4 KiB, planes), 3D images and the images other devices share.
    */
   if (image->fbc_offset || image->vk.array_layers > 1 ||
       image->vk.image_type == VK_IMAGE_TYPE_3D || image->plane_count > 1 ||
       image->vk.external_handle_types ||
       image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      image->bind_alignment = image->alignment;
   } else {
      image->bind_alignment =
         pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   }

   return VK_SUCCESS;
}

void pvr_image_fini(struct pvr_device *device, struct pvr_image *image)
{
   if (image->vma)
      pvr_unbind_memory(device, image->vma);

   for (uint8_t p = 0; p < image->plane_count; p++) {
      if (image->planes[p].vma)
         pvr_unbind_memory(device, image->planes[p].vma);
   }
}

/* clang-format off */
/* Consider a 4 page buffer object.
 *   _________________________________________
 *  |         |          |         |          |
 *  |_________|__________|_________|__________|
 *                  |
 *                  \__ offset (0.5 page size)
 *
 *                  |___size(2 pages)____|
 *
 *            |__VMA size required (3 pages)__|
 *
 *                  |
 *                  \__ returned dev_addr = vma + offset % page_size
 *
 *   VMA size = align(size + offset % page_size, page_size);
 *
 *   Note: the above handling is currently divided between generic
 *   driver code and winsys layer. Given are the details of how this is
 *   being handled.
 *   * As winsys vma allocation interface does not have offset information,
 *     it can not calculate the extra size needed to adjust for the unaligned
 *     offset. So generic code is responsible for allocating a VMA that has
 *     extra space to deal with the above scenario.
 *   * Remaining work of mapping the vma to bo is done by vma_map interface,
 *     as it contains offset information, we don't need to do any adjustments
 *     in the generic code for this part.
 *
 *  TODO: Look into merging heap_alloc and vma_map into single interface.
 */
/* clang-format on */

VkResult pvr_BindImageMemory2(VkDevice _device,
                              uint32_t bindInfoCount,
                              const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult first_result = VK_SUCCESS;

   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(pvr_image, image, pBindInfos[i].image);
      const VkBindMemoryStatus *bind_status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS);
      VkDeviceSize offset = pBindInfos[i].memoryOffset;
      VkResult result;

#if defined(PVR_USE_WSI_PLATFORM)
      const VkBindImageMemorySwapchainInfoKHR *swapchain_info =
         vk_find_struct_const(pBindInfos[i].pNext,
                              BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);

      if (swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE) {
         VkDeviceMemory _swapchain_memory =
            wsi_common_get_memory(swapchain_info->swapchain,
                                  swapchain_info->imageIndex);
         VK_FROM_HANDLE(pvr_device_memory, swapchain_memory, _swapchain_memory);

         mem = swapchain_memory;
         offset = 0;
      }
#endif

      if (image->disjoint) {
         const VkBindImagePlaneMemoryInfo *plane_info =
            vk_find_struct_const(pBindInfos[i].pNext,
                                 BIND_IMAGE_PLANE_MEMORY_INFO);
         const uint8_t p =
            pvr_plane_from_aspect(image, plane_info->planeAspect) -
            image->planes;
         struct pvr_image_plane *plane = &image->planes[p];

         result = pvr_bind_memory(device,
                                  device->heaps.general_heap,
                                  mem,
                                  offset,
                                  plane->size,
                                  image->bind_alignment,
                                  &plane->vma,
                                  &plane->dev_addr);
         if (result == VK_SUCCESS && p == 0)
            image->dev_addr = plane->dev_addr;

         if (bind_status)
            *bind_status->pResult = result;

         if (first_result == VK_SUCCESS)
            first_result = result;

         continue;
      }

      image->fbc = image->fbc_offset != 0;

      /* At addresses no other process uses; uncompressed where the window
       * is full.
       */
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      if (image->fbc) {
         result = pvr_bind_memory(device,
                                  device->heaps.fbc_heap,
                                  mem,
                                  offset,
                                  image->total_size,
                                  image->bind_alignment,
                                  &image->vma,
                                  &image->dev_addr);
         image->fbc = result == VK_SUCCESS;
      }

      if (!image->fbc) {
         result = pvr_bind_memory(device,
                                  device->heaps.general_heap,
                                  mem,
                                  offset,
                                  image->total_size,
                                  image->bind_alignment,
                                  &image->vma,
                                  &image->dev_addr);
      }

      if (result == VK_SUCCESS)
         image->dev_addr = PVR_DEV_ADDR_OFFSET(image->dev_addr, image->data_offset);

      /* The tiles follow their headers. Command buffers set them up where
       * the image leaves an undefined layout.
       */
      if (result == VK_SUCCESS && image->fbc)
         image->dev_addr = PVR_DEV_ADDR_OFFSET(image->dev_addr, image->fbc_offset);

      if (bind_status)
         *bind_status->pResult = result;

      if (first_result == VK_SUCCESS)
         first_result = result;
   }

   return first_result;
}

void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout)
{
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, subresource->aspectMask);
   const struct pvr_mip_level *mip_level =
      &plane->mip_levels[subresource->mipLevel];

   /* A disjoint image's planes start at the offsets they are bound at. */
   layout->offset = image->disjoint ? 0 : image->data_offset + plane->offset;
   layout->offset += subresource->arrayLayer * plane->layer_size +
                     mip_level->offset;
   layout->rowPitch = mip_level->pitch;
   layout->depthPitch = mip_level->pitch * mip_level->height_pitch;
   layout->arrayPitch = plane->layer_size;
   layout->size = mip_level->size;
}

void pvr_GetImageSubresourceLayout2(VkDevice device,
                                    VkImage _image,
                                    const VkImageSubresource2 *pSubresource,
                                    VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_image, image, _image);

   pvr_get_image_subresource_layout(image,
                                    &pSubresource->imageSubresource,
                                    &pLayout->subresourceLayout);
}

void pvr_GetDeviceImageSubresourceLayout(
   VkDevice _device,
   const VkDeviceImageSubresourceInfo *pInfo,
   VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image image = { 0 };

   vk_image_init(&device->vk, &image.vk, pInfo->pCreateInfo);
   UNUSED VkResult result = pvr_image_init(device, pInfo->pCreateInfo, &image);
   assert(result == VK_SUCCESS);

   pvr_GetImageSubresourceLayout2(_device,
                                  pvr_image_to_handle(&image),
                                  pInfo->pSubresource,
                                  pLayout);

   pvr_image_fini(device, &image);
   vk_image_finish(&image.vk);
}

/* Leave this at the very end, to avoid leakage of HW-defs here */
#define PVR_BUILD_ARCH_ROGUE
#include "pvr_csb.h"

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info)
{
   return PVR_HAS_FEATURE(dev_info, pbe_stride_align_1pixel)
             ? 1
             : ROGUE_PBESTATE_REG_WORD0_LINESTRIDE_UNIT_SIZE;
}
