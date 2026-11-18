/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include <c99_alloca.h>
#include "pvr_descriptor_set.h"

#include "vk_descriptor_update_template.h"
#include "vk_log.h"
#include "vk_format.h"
#include "util/half_float.h"
#include "util/format/u_format.h"
#include "vk_util.h"

#include "pvr_border.h"
#include "pvr_buffer.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_sampler.h"

/* Null buffer descriptors have a size of 0 and point at the zero page, where
 * robust buffer access moves loads that are out of bounds.
 */
static struct pvr_buffer_descriptor
null_buffer_descriptor(const struct pvr_device *device)
{
   return (struct pvr_buffer_descriptor){
      .addr = device->null_state.zero_bo->vma->dev_addr.addr,
   };
}

static void
write_buffer(const struct pvr_device *device,
             const struct pvr_descriptor_set *set,
             const VkDescriptorBufferInfo *buffer_info,
             const struct pvr_descriptor_set_layout_binding *binding,
             uint32_t elem)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);
   void *desc_mapping = (uint8_t *)set->mapping + desc_offset;

   if (buffer_info->buffer == VK_NULL_HANDLE) {
      const struct pvr_buffer_descriptor null_desc =
         null_buffer_descriptor(device);

      memcpy(desc_mapping, &null_desc, sizeof(null_desc));
      return;
   }

   VK_FROM_HANDLE(pvr_buffer, buffer, buffer_info->buffer);

   const pvr_dev_addr_t buffer_addr =
      PVR_DEV_ADDR_OFFSET(buffer->dev_addr, buffer_info->offset);

   UNUSED uint32_t range =
      vk_buffer_range(&buffer->vk, buffer_info->offset, buffer_info->range);

   const struct pvr_buffer_descriptor buffer_desc = {
      .addr = buffer_addr.addr,
      .size = range,
   };

   memcpy(desc_mapping, &buffer_desc, sizeof(buffer_desc));
}

static void
write_dynamic_buffer(const struct pvr_device *device,
                     struct pvr_descriptor_set *set,
                     const VkDescriptorBufferInfo *buffer_info,
                     const struct pvr_descriptor_set_layout_binding *binding,
                     uint32_t elem)
{
   assert(binding->dynamic_buffer_idx != ~0);
   const unsigned desc_offset = binding->dynamic_buffer_idx + elem;
   struct pvr_buffer_descriptor *desc_mapping =
      &set->dynamic_buffers[desc_offset];

   if (buffer_info->buffer == VK_NULL_HANDLE) {
      *desc_mapping = null_buffer_descriptor(device);
      return;
   }

   VK_FROM_HANDLE(pvr_buffer, buffer, buffer_info->buffer);

   const pvr_dev_addr_t buffer_addr =
      PVR_DEV_ADDR_OFFSET(buffer->dev_addr, buffer_info->offset);

   UNUSED uint32_t range =
      vk_buffer_range(&buffer->vk, buffer_info->offset, buffer_info->range);

   desc_mapping->addr = buffer_addr.addr;
   desc_mapping->size = range;
}

/* Bit 2 of each address mode in the second dword of sampler word 0: set for
 * CLAMP_TO_BORDER.
 */
#define PVR_SAMPLER_DW1_BORDER_BITS \
   (BITFIELD_BIT(43 - 32) | BITFIELD_BIT(46 - 32) | BITFIELD_BIT(58 - 32))

static uint32_t pvr_sampler_word_border_bits(const uint64_t *const word)
{
   return (uint32_t)(*word >> 32) & PVR_SAMPLER_DW1_BORDER_BITS;
}

static void
write_sampler(struct pvr_descriptor_set *set,
              const VkDescriptorImageInfo *image_info,
              const struct pvr_descriptor_set_layout_binding *binding,
              uint32_t elem)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);
   void *desc_mapping = (uint8_t *)set->mapping + desc_offset;
   struct pvr_sampler *sampler;

   if (binding->immutable_sampler_count) {
      sampler = binding->immutable_samplers[elem];
   } else {
      assert(image_info);
      VK_FROM_HANDLE(pvr_sampler, info_sampler, image_info->sampler);
      sampler = info_sampler;
   }

   struct pvr_sampler_descriptor sampler_desc = sampler->descriptor;
   memcpy(desc_mapping, &sampler_desc, sizeof(sampler_desc));

   if (pvr_sampler_word_border_bits(&sampler_desc.words[0]))
      set->border_sampler = true;
}

/* Points the sampler words of a descriptor at another entry of the border
 * color table.
 */
static void pvr_sampler_word_set_border_color_index(uint64_t *const word,
                                                     const uint32_t index)
{
   struct ROGUE_TEXSTATE_SAMPLER_WORD0 word0;

   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(word, &word0);
   word0.bordercolor_index = index;
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(word, &word0);
}

/* The texture unit finds the header of a compressed tile from the texel's
 * coordinates before it applies a border address mode: outside a compressed
 * image it reads memory below the image's headers, which gives 0 instead of
 * the border colour and can fault. A sampler meets a compressed image clamped
 * to its edge instead.
 */
static uint32_t pvr_sampler_word_clamp_border_to_edge(uint64_t *const word)
{
   const uint32_t border_bits = pvr_sampler_word_border_bits(word);
   struct ROGUE_TEXSTATE_SAMPLER_WORD0 word0;

   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(word, &word0);

   if (word0.addrmode_u == ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER)
      word0.addrmode_u = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   if (word0.addrmode_v == ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER)
      word0.addrmode_v = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   if (word0.addrmode_w == ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER)
      word0.addrmode_w = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;

   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(word, &word0);

   return border_bits;
}

/* The border colour as an image view of a compressed image reads it: converted
 * to the view's format and back, as the texture unit reads it from the border
 * table in that format, and swizzled as texels are. The shader variant that
 * mixes in the border colour of compressed images takes it from the meta
 * words of the combined image sampler, in half floats.
 */
static void pvr_fbc_border_colour(const struct pvr_sampler *sampler,
                                  const struct pvr_image_view *image_view,
                                  uint32_t meta[static 2])
{
   const enum pipe_format format =
      vk_format_to_pipe_format(image_view->vk.view_format);
   const VkComponentSwizzle swizzle[4] = {
      image_view->vk.swizzle.r,
      image_view->vk.swizzle.g,
      image_view->vk.swizzle.b,
      image_view->vk.swizzle.a,
   };
   uint8_t packed[16] = { 0 };
   float colour[4];
   float read[4];

   util_format_pack_rgba(format,
                         packed,
                         sampler->vk.border_color_value.float32,
                         1);
   util_format_unpack_rgba(format, read, packed, 1);

   for (unsigned c = 0; c < 4; c++) {
      switch (swizzle[c]) {
      case VK_COMPONENT_SWIZZLE_ZERO:
         colour[c] = 0.0f;
         break;
      case VK_COMPONENT_SWIZZLE_ONE:
         colour[c] = 1.0f;
         break;
      default:
         colour[c] = read[swizzle[c] - VK_COMPONENT_SWIZZLE_R];
         break;
      }
   }

   meta[0] = _mesa_float_to_half(colour[0]) |
             ((uint32_t)_mesa_float_to_half(colour[1]) << 16);
   meta[1] = _mesa_float_to_half(colour[2]) |
             ((uint32_t)_mesa_float_to_half(colour[3]) << 16);
}

/* The error of the border colour that the border table holds for an image
 * view whose format keeps it roughly: the colour as the view would read it
 * from the same format without compression, less what it reads from the
 * table, both swizzled as texels are. The shader variant that mixes in border
 * colours adds it to the part of the sample outside the image. False where
 * there is none.
 */
static bool pvr_border_colour_error(const struct pvr_device *device,
                                    const struct pvr_sampler *sampler,
                                    const struct pvr_image_view *image_view,
                                    uint32_t meta[static 2])
{
   const VkFormat view_format = image_view->vk.view_format;
   const float *const colour = sampler->vk.border_color_value.float32;
   const VkComponentSwizzle swizzle[4] = {
      image_view->vk.swizzle.r,
      image_view->vk.swizzle.g,
      image_view->vk.swizzle.b,
      image_view->vk.swizzle.a,
   };
   const bool is_srgb = vk_format_is_srgb(view_format);
   enum pipe_format format;
   uint8_t packed[16] = { 0 };
   float exact[4];
   float read[4];
   bool error = false;

   if (!pvr_arch_border_color_read_rough(&device->pdevice->dev_info,
                                         view_format,
                                         colour,
                                         read)) {
      return false;
   }

   if (view_format == VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK ||
       view_format == VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK) {
      format = is_srgb ? PIPE_FORMAT_R8G8B8_SRGB : PIPE_FORMAT_R8G8B8_UNORM;
   } else {
      format = is_srgb ? PIPE_FORMAT_R8G8B8A8_SRGB : PIPE_FORMAT_R8G8B8A8_UNORM;
   }

   util_format_pack_rgba(format, packed, colour, 1);
   util_format_unpack_rgba(format, exact, packed, 1);

   uint16_t halves[4];
   for (unsigned c = 0; c < 4; c++) {
      float diff;

      switch (swizzle[c]) {
      case VK_COMPONENT_SWIZZLE_ZERO:
      case VK_COMPONENT_SWIZZLE_ONE:
         diff = 0.0f;
         break;
      default:
         diff = exact[swizzle[c] - VK_COMPONENT_SWIZZLE_R] -
                read[swizzle[c] - VK_COMPONENT_SWIZZLE_R];
         break;
      }

      halves[c] = _mesa_float_to_half(diff);
      if (halves[c] & 0x7fff)
         error = true;
   }

   meta[0] = halves[0] | ((uint32_t)halves[1] << 16);
   meta[1] = halves[2] | ((uint32_t)halves[3] << 16);

   return error;
}

static void
write_image_sampler(const struct pvr_device *device,
                    struct pvr_descriptor_set *set,
                    const VkDescriptorImageInfo *image_info,
                    const struct pvr_descriptor_set_layout_binding *binding,
                    uint32_t elem)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);
   void *desc_mapping = (uint8_t *)set->mapping + desc_offset;

   struct pvr_combined_image_sampler_descriptor image_sampler_desc = { 0 };

   struct pvr_sampler *sampler;
   if (binding->immutable_sampler_count) {
      sampler = binding->immutable_samplers[elem];
   } else {
      VK_FROM_HANDLE(pvr_sampler, info_sampler, image_info->sampler);
      sampler = info_sampler;
   }

   image_sampler_desc.sampler = sampler->descriptor;

   if (image_info->imageView == VK_NULL_HANDLE) {
      image_sampler_desc.image = device->null_state.image;
      image_sampler_desc.sampler = device->null_state.sampler;
   } else {
      VK_FROM_HANDLE(pvr_image_view, image_view, image_info->imageView);
      image_sampler_desc.image =
         image_view->image_state[PVR_TEXTURE_STATE_SAMPLE];

      bool sampler_words_present = false;
      for (unsigned i = 0; i < ROGUE_NUM_TEXSTATE_SAMPLER_WORDS; i++) {
         if (image_view->sampler_words[i]) {
            sampler_words_present = true;
            break;
         }
      }

      if (sampler_words_present) {
         for (unsigned i = 0; i < ROGUE_NUM_TEXSTATE_SAMPLER_WORDS; i++) {
            image_sampler_desc.sampler.words[i] |= image_view->sampler_words[i];
            image_sampler_desc.sampler.gather_words[i] |=
               image_view->sampler_words[i];
         }
      }

      const uint32_t border_color_index =
         pvr_border_color_table_index_for_view(
            sampler->border_color_table_index,
            image_view->vk.format);

      if (border_color_index != sampler->border_color_table_index) {
         pvr_sampler_word_set_border_color_index(
            &image_sampler_desc.sampler.words[0],
            border_color_index);
         pvr_sampler_word_set_border_color_index(
            &image_sampler_desc.sampler.gather_words[0],
            border_color_index);
      }

      if (pvr_sampler_word_border_bits(&image_sampler_desc.sampler.words[0]))
         set->border_sampler = true;

      if (vk_to_pvr_image(image_view->vk.image)->fbc) {
         /* The shader variant that mixes in the border colour restores the
          * border modes from the bits that were changed.
          */
         const uint32_t border_bits = pvr_sampler_word_clamp_border_to_edge(
            &image_sampler_desc.sampler.words[0]);
         pvr_sampler_word_clamp_border_to_edge(
            &image_sampler_desc.sampler.gather_words[0]);

         image_sampler_desc.sampler.meta[PCO_SAMPLER_META_FBC_BORDER] =
            border_bits;
         if (border_bits) {
            pvr_fbc_border_colour(
               sampler,
               image_view,
               &image_sampler_desc.sampler.meta[PCO_SAMPLER_META_FBC_BORDER_RG]);
         }
         set->fbc_image = true;
         if (border_bits)
            set->fbc_border = true;
      } else if (image_view->vk.level_count == 1 || sampler->base_level_only) {
         /* The variant's footprint is that of the view's base level. */
         const uint32_t border_bits =
            pvr_sampler_word_border_bits(&image_sampler_desc.sampler.words[0]);

         if (border_bits && pvr_border_colour_error(
                               device,
                               sampler,
                               image_view,
                               &image_sampler_desc.sampler
                                   .meta[PCO_SAMPLER_META_FBC_BORDER_RG])) {
            image_sampler_desc.sampler.meta[PCO_SAMPLER_META_FBC_BORDER] =
               border_bits | PCO_SAMPLER_FBC_BORDER_ADD;
            set->fbc_border = true;
         }
      }
   }

   memcpy(desc_mapping, &image_sampler_desc, sizeof(image_sampler_desc));
}

static void
write_input_attachment(const struct pvr_device *device,
                       const struct pvr_descriptor_set *set,
                       const VkDescriptorImageInfo *image_info,
                       const struct pvr_descriptor_set_layout_binding *binding,
                       uint32_t elem)
{
   VK_FROM_HANDLE(pvr_image_view, image_view, image_info->imageView);

   const unsigned desc_offset = binding->offset + (elem * binding->stride);
   void *desc_mapping = (uint8_t *)set->mapping + desc_offset;

   if (!image_view) {
      memcpy(desc_mapping,
             &device->null_state.image,
             sizeof(device->null_state.image));
      return;
   }

   struct pvr_image_descriptor image_desc =
      image_view->image_state[PVR_TEXTURE_STATE_ATTACHMENT];

   memcpy(desc_mapping, &image_desc, sizeof(image_desc));
}

static void
write_sampled_image(const struct pvr_device *device,
                    struct pvr_descriptor_set *set,
                    const VkDescriptorImageInfo *image_info,
                    const struct pvr_descriptor_set_layout_binding *binding,
                    uint32_t elem,
                    const struct pvr_device_info *dev_info)
{
   VK_FROM_HANDLE(pvr_image_view, image_view, image_info->imageView);

   const unsigned desc_offset = binding->offset + (elem * binding->stride);
   void *desc_mapping = (uint8_t *)set->mapping + desc_offset;

   if (!image_view) {
      memcpy(desc_mapping,
             &device->null_state.image,
             sizeof(device->null_state.image));
      return;
   }

   struct pvr_image_descriptor sampled_image_desc =
      image_view->image_state[PVR_TEXTURE_STATE_SAMPLE];

   /* YCbCr must use combined image smapler */
   assert(!image_view->sampler_words[0] && !image_view->sampler_words[1]);

   memcpy(desc_mapping, &sampled_image_desc, sizeof(sampled_image_desc));

   if (vk_to_pvr_image(image_view->vk.image)->fbc)
      set->fbc_image = true;
}

/* Null storage images and texel buffers are zeros but for the marker of
 * null descriptors in their metadata.
 */
static void write_null_image_descriptor(void *desc_mapping)
{
   const struct pvr_image_descriptor null_desc = {
      .meta[PCO_IMAGE_META_Z_SLICE] = PCO_IMAGE_META_Z_SLICE_NULL,
   };

   memcpy(desc_mapping, &null_desc, sizeof(null_desc));
}

static void
write_storage_image(const struct pvr_descriptor_set *set,
                    const VkDescriptorImageInfo *image_info,
                    const struct pvr_descriptor_set_layout_binding *binding,
                    uint32_t elem,
                    const struct pvr_device_info *dev_info)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);
   void *desc_mapping = (uint8_t *)set->mapping + desc_offset;

   if (image_info->imageView == VK_NULL_HANDLE) {
      write_null_image_descriptor(desc_mapping);
      return;
   }

   VK_FROM_HANDLE(pvr_image_view, image_view, image_info->imageView);

   bool is_cube = image_view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
                  image_view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;

   struct pvr_image_descriptor storage_image_desc =
      image_view->image_state[is_cube ? PVR_TEXTURE_STATE_STORAGE
                                      : PVR_TEXTURE_STATE_SAMPLE];

   if (!PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)) {
      struct ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 word1;
      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_unpack(&storage_image_desc.words[1],
                                               &word1);

      word1.index_lookup = true;
      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_pack(&storage_image_desc.words[1],
                                             &word1);
   }

   memcpy(desc_mapping, &storage_image_desc, sizeof(storage_image_desc));
}

static void
write_buffer_view(const struct pvr_descriptor_set *set,
                  const VkBufferView _buffer_view,
                  const struct pvr_descriptor_set_layout_binding *binding,
                  uint32_t elem,
                  bool is_texel_buffer,
                  const struct pvr_device_info *dev_info)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);
   void *desc_mapping = (uint8_t *)set->mapping + desc_offset;

   if (_buffer_view == VK_NULL_HANDLE) {
      write_null_image_descriptor(desc_mapping);
      return;
   }

   VK_FROM_HANDLE(pvr_buffer_view, buffer_view, _buffer_view);
   struct pvr_image_descriptor buffer_view_state = buffer_view->image_state;

   if (is_texel_buffer &&
       !PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)) {
      struct ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 word1;
      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_unpack(&buffer_view_state.words[1],
                                               &word1);

      word1.index_lookup = true;
      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_pack(&buffer_view_state.words[1],
                                             &word1);
   }

   memcpy(desc_mapping, &buffer_view_state, sizeof(buffer_view_state));
}

static void write_inline_uniform_block(
   const struct pvr_descriptor_set *set,
   const VkWriteDescriptorSetInlineUniformBlock *write_iub,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem)
{
   assert(binding->stride == 1);
   const unsigned desc_offset = binding->offset + (elem * binding->stride);
   void *desc_mapping = (uint8_t *)set->mapping + desc_offset;

   memcpy(desc_mapping, write_iub->pData, write_iub->dataSize);
}

void PVR_PER_ARCH(descriptor_set_write_immutable_samplers)(
   struct pvr_descriptor_set_layout *layout,
   struct pvr_descriptor_set *set)
{
   for (unsigned u = 0; u < layout->binding_count; ++u) {
      const struct pvr_descriptor_set_layout_binding *binding =
         &layout->bindings[u];

      if (binding->type == VK_DESCRIPTOR_TYPE_SAMPLER &&
          binding->immutable_samplers) {
         for (uint32_t j = 0; j < binding->descriptor_count; j++) {
            write_sampler(set, NULL, binding, j);
         }
      }
   }
}

void PVR_PER_ARCH(UpdateDescriptorSets)(
   VkDevice _device,
   uint32_t descriptorWriteCount,
   const VkWriteDescriptorSet *pDescriptorWrites,
   uint32_t descriptorCopyCount,
   const VkCopyDescriptorSet *pDescriptorCopies)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;

   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[i];
      VK_FROM_HANDLE(pvr_descriptor_set, set, write->dstSet);
      const struct pvr_descriptor_set_layout *layout = set->layout;
      const struct pvr_descriptor_set_layout_binding *binding;

      assert(write->dstBinding < layout->binding_count);
      binding = &layout->bindings[write->dstBinding];

      const VkWriteDescriptorSetInlineUniformBlock *write_iub = NULL;
      vk_foreach_struct_const (sType, ext, write->pNext) {
         switch (sType) {
         case VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK:
            write_iub = (const VkWriteDescriptorSetInlineUniformBlock *)ext;
            continue;

         default:
            break;
         }

         vk_debug_ignored_stype(sType);
      }

      if (!binding->stage_flags)
         continue;

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer(device,
                         set,
                         &write->pBufferInfo[j],
                         binding,
                         write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_dynamic_buffer(device,
                                 set,
                                 &write->pBufferInfo[j],
                                 binding,
                                 write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_sampler(set,
                          &write->pImageInfo[j],
                          binding,
                          write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_image_sampler(device,
                                set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_sampled_image(device,
                                set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_storage_image(set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer_view(set,
                              write->pTexelBufferView[j],
                              binding,
                              write->dstArrayElement + j,
                              write->descriptorType ==
                                 VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                              dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_input_attachment(device,
                                   set,
                                   &write->pImageInfo[j],
                                   binding,
                                   write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         assert(write_iub);
         write_inline_uniform_block(set,
                                    write_iub,
                                    binding,
                                    write->dstArrayElement);
         break;

      default:
         UNREACHABLE("");
      }
   }

   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *copy = &pDescriptorCopies[i];
      VK_FROM_HANDLE(pvr_descriptor_set, src_set, copy->srcSet);
      VK_FROM_HANDLE(pvr_descriptor_set, dst_set, copy->dstSet);

      const struct pvr_descriptor_set_layout *src_layout = src_set->layout;
      const struct pvr_descriptor_set_layout *dst_layout = dst_set->layout;
      const struct pvr_descriptor_set_layout_binding *src_binding;
      const struct pvr_descriptor_set_layout_binding *dst_binding;

      /* The copied descriptors may need the border variant as they did. */
      dst_set->fbc_border |= src_set->fbc_border;
      dst_set->fbc_image |= src_set->fbc_image;
      dst_set->border_sampler |= src_set->border_sampler;

      assert(copy->srcBinding < src_layout->binding_count);
      assert(copy->dstBinding < dst_layout->binding_count);
      src_binding = &src_layout->bindings[copy->srcBinding];
      dst_binding = &dst_layout->bindings[copy->dstBinding];

      vk_foreach_struct_const (sType, ext, copy->pNext) {
         vk_debug_ignored_stype(sType);
      }

      if (!dst_binding->stage_flags)
         continue;

      /* A mutable descriptor and one of the type it holds have different
       * strides; the descriptor is at the start of both.
       */
      const unsigned copy_size = MIN2(src_binding->stride, dst_binding->stride);

      if (vk_descriptor_type_is_dynamic(src_binding->type)) {
         const unsigned src_desc_offset =
            src_binding->dynamic_buffer_idx + copy->srcArrayElement;
         const unsigned dst_desc_offset =
            dst_binding->dynamic_buffer_idx + copy->dstArrayElement;

         memcpy(&dst_set->dynamic_buffers[dst_desc_offset],
                &src_set->dynamic_buffers[src_desc_offset],
                sizeof(*src_set->dynamic_buffers) * copy->descriptorCount);

         continue;
      }

      if (src_binding->stride > 0) {
         for (uint32_t j = 0; j < copy->descriptorCount; j++) {
            const unsigned src_desc_offset =
               src_binding->offset +
               ((copy->srcArrayElement + j) * src_binding->stride);
            const void *src_desc_mapping =
               (uint8_t *)src_set->mapping + src_desc_offset;

            const unsigned dst_desc_offset =
               dst_binding->offset +
               ((copy->dstArrayElement + j) * dst_binding->stride);
            void *dst_desc_mapping =
               (uint8_t *)dst_set->mapping + dst_desc_offset;

            memcpy(dst_desc_mapping, src_desc_mapping, copy_size);
         }
      }
   }
}

void PVR_PER_ARCH(UpdateDescriptorSetWithTemplate)(
   VkDevice _device,
   VkDescriptorSet descriptorSet,
   VkDescriptorUpdateTemplate descriptorUpdateTemplate,
   const void *pData)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(vk_descriptor_update_template,
                  template,
                  descriptorUpdateTemplate);
   VK_FROM_HANDLE(pvr_descriptor_set, set, descriptorSet);

   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;

   assert(template->type !=
          VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS);

   for (uint32_t i = 0; i < template->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &template->entries[i];
      const struct pvr_descriptor_set_layout_binding *layout_binding =
         &set->layout->bindings[entry->binding];
      uint8_t *data = (uint8_t *)pData + entry->offset;

      switch (entry->type) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorBufferInfo *info =
               (const VkDescriptorBufferInfo *)(data + j * entry->stride);

            write_buffer(device,
                         set,
                         info,
                         layout_binding,
                         entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorBufferInfo *info =
               (const VkDescriptorBufferInfo *)(data + j * entry->stride);

            write_dynamic_buffer(device,
                                 set,
                                 info,
                                 layout_binding,
                                 entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_sampler(set, info, layout_binding, entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_image_sampler(device,
                                set,
                                info,
                                layout_binding,
                                entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_sampled_image(device,
                                set,
                                info,
                                layout_binding,
                                entry->array_element + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_storage_image(set,
                                info,
                                layout_binding,
                                entry->array_element + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkBufferView *bview =
               (const VkBufferView *)(data + j * entry->stride);

            write_buffer_view(set,
                              *bview,
                              layout_binding,
                              entry->array_element + j,
                              entry->type ==
                                 VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                              dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_input_attachment(device,
                                   set,
                                   info,
                                   layout_binding,
                                   entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         write_inline_uniform_block(
            set,
            &(const VkWriteDescriptorSetInlineUniformBlock){
               .pData = data,
               .dataSize = entry->array_count,
            },
            layout_binding,
            entry->array_element);
         break;

      default:
         UNREACHABLE("Unknown descriptor type");
      }
   }
}

void PVR_PER_ARCH(push_descriptor_set_update)(
   const struct pvr_device *device,
   struct pvr_push_descriptor_set *push_set,
   struct pvr_descriptor_set_layout *layout,
   uint32_t descriptorWriteCount,
   const VkWriteDescriptorSet *pDescriptorWrites)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   push_set->layout = layout;
   size_t set_size = sizeof(struct pvr_descriptor_set) + sizeof(struct pvr_buffer_descriptor);
   struct pvr_descriptor_set *set = (struct pvr_descriptor_set *)alloca(set_size);

   memset(set, 0, set_size);
   set->layout = layout;
   set->size = layout->size;
   set->mapping = push_set->data;

   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[i];
      const struct pvr_descriptor_set_layout_binding *binding;

      assert(write->dstBinding < layout->binding_count);
      binding = &layout->bindings[write->dstBinding];

      vk_foreach_struct_const (sType, ext, write->pNext) {
         vk_debug_ignored_stype(sType);
      }

      if (!binding->stage_flags)
         continue;

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer(device,
                         set,
                         &write->pBufferInfo[j],
                         binding,
                         write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_dynamic_buffer(device,
                                 set,
                                 &write->pBufferInfo[j],
                                 binding,
                                 write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_sampler(set,
                          &write->pImageInfo[j],
                          binding,
                          write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_image_sampler(device,
                                set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_sampled_image(device,
                                set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_storage_image(set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer_view(set,
                              write->pTexelBufferView[j],
                              binding,
                              write->dstArrayElement + j,
                              write->descriptorType ==
                                 VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                              dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_input_attachment(device,
                                   set,
                                   &write->pImageInfo[j],
                                   binding,
                                   write->dstArrayElement + j);
         }
         break;

      default:
         UNREACHABLE("Unknown descriptor type");
      }
   }

   /* The flags stay with the set the cmd buffer binds. */
   push_set->instantiate_set.fbc_border |= set->fbc_border;
   push_set->instantiate_set.fbc_image |= set->fbc_image;
   push_set->instantiate_set.border_sampler |= set->border_sampler;
}

void PVR_PER_ARCH(push_descriptor_set_update_template)(
   const struct pvr_device *device,
   struct pvr_push_descriptor_set *push_set,
   struct pvr_descriptor_set_layout *layout,
   const VkPushDescriptorSetWithTemplateInfoKHR *info)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const void *pData = info->pData;
   VK_FROM_HANDLE(vk_descriptor_update_template,
                  template,
                  info->descriptorUpdateTemplate);

   push_set->layout = layout;
   size_t set_size = sizeof(struct pvr_descriptor_set) + sizeof(struct pvr_buffer_descriptor);
   struct pvr_descriptor_set *set = (struct pvr_descriptor_set *)alloca(set_size);

   memset(set, 0, set_size);
   set->layout = layout;
   set->size = layout->size;
   set->mapping = push_set->data;

   for (uint32_t i = 0; i < template->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &template->entries[i];
      const struct pvr_descriptor_set_layout_binding *layout_binding =
         &set->layout->bindings[entry->binding];
      uint8_t *data = (uint8_t *)pData + entry->offset;

      switch (entry->type) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorBufferInfo *info =
               (const VkDescriptorBufferInfo *)(data + j * entry->stride);

            write_buffer(device,
                         set,
                         info,
                         layout_binding,
                         entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorBufferInfo *info =
               (const VkDescriptorBufferInfo *)(data + j * entry->stride);

            write_dynamic_buffer(device,
                                 set,
                                 info,
                                 layout_binding,
                                 entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_sampler(set, info, layout_binding, entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_image_sampler(device,
                                set,
                                info,
                                layout_binding,
                                entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_sampled_image(device,
                                set,
                                info,
                                layout_binding,
                                entry->array_element + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_storage_image(set,
                                info,
                                layout_binding,
                                entry->array_element + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkBufferView *bview =
               (const VkBufferView *)(data + j * entry->stride);

            write_buffer_view(set,
                              *bview,
                              layout_binding,
                              entry->array_element + j,
                              entry->type ==
                                 VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                              dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_input_attachment(device,
                                   set,
                                   info,
                                   layout_binding,
                                   entry->array_element + j);
         }
         break;

      default:
         UNREACHABLE("Unknown descriptor type");
      }
   }

   /* The flags stay with the set the cmd buffer binds. */
   push_set->instantiate_set.fbc_border |= set->fbc_border;
   push_set->instantiate_set.fbc_image |= set->fbc_image;
   push_set->instantiate_set.border_sampler |= set->border_sampler;
}
