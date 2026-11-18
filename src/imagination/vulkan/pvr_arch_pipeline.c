/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on v3dv driver which is:
 * Copyright © 2019 Raspberry Pi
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

#include "pvr_pipeline.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "compiler/shader_enums.h"
#include "hwdef/rogue_hw_utils.h"
#include "nir/nir.h"
#include "nir/nir_builder.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_xfb_info.h"
#include "pco/pco.h"
#include "pco/pco_data.h"
#include "poly/cl/libpoly.h"
#include "poly/nir/poly_nir.h"
#include "poly/tessellator.h"

#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_csb_enum_helpers.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_image.h"
#include "pvr_entrypoints.h"
#include "pvr_hw_pass.h"
#include "pvr_macros.h"
#include "pvr_nir_lower_ycbcr.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_robustness.h"
#include "pvr_sampler.h"
#include "pvr_shader.h"
#include "pvr_types.h"
#include "pvr_usc.h"

#include "util/log.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/ralloc.h"
#include "util/shader_stats.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_blend.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_pipeline_cache.h"
#include "vk_pipeline_layout.h"
#include "vk_render_pass.h"
#include "vk_util.h"
#include "vulkan/runtime/vk_pipeline.h"
#include "vulkan/vulkan_core.h"

/* The buffer that a shader's constant data is loaded into shared registers
 * from. Constant data in memory (const_data_in_memory) has its address there,
 * the data after it.
 */
#define PVR_STATIC_CONSTS_ALIGNMENT 16U

static uint32_t pvr_static_consts_size(const pco_data *data,
                                       uint32_t const_data_size)
{
   if (data->common.const_data_in_memory)
      return PVR_STATIC_CONSTS_ALIGNMENT + ALIGN_POT(const_data_size, 16);

   return ALIGN_POT(data->common.const_data.count * sizeof(uint32_t),
                    PVR_STATIC_CONSTS_ALIGNMENT);
}

static void pvr_write_static_consts(uint8_t *map,
                                    uint64_t addr,
                                    const pco_data *data,
                                    const void *const_data,
                                    uint32_t const_data_size,
                                    uint32_t size)
{
   memset(map, 0, size);

   if (data->common.const_data_in_memory) {
      const uint64_t data_addr = addr + PVR_STATIC_CONSTS_ALIGNMENT;

      memcpy(map, &data_addr, sizeof(data_addr));
      memcpy(map + PVR_STATIC_CONSTS_ALIGNMENT, const_data, const_data_size);
      return;
   }

   assert(const_data_size <= size);
   memcpy(map, const_data, const_data_size);
}

/*****************************************************************************
   PDS functions
*****************************************************************************/

/* If allocator == NULL, the internal one will be used. */
/* Varyings laid out by their interpolation: the generic ones, and the
 * primitive ID that a geometry shader writes for the fragment shader.
 */
#define PVR_VARYINGS_MASK                                    \
   (BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING) |     \
    BITFIELD64_BIT(VARYING_SLOT_PRIMITIVE_ID))

static bool pvr_is_varying(int location)
{
   return location == VARYING_SLOT_PRIMITIVE_ID ||
          (location >= VARYING_SLOT_VAR0 &&
           location < VARYING_SLOT_VAR0 + MAX_VARYING);
}

static VkResult pvr_pds_coeff_program_create_and_upload(
   struct pvr_device *device,
   const VkAllocationCallbacks *allocator,
   struct pvr_fragment_shader_state *fragment_state)
{
   struct pvr_pds_coeff_loading_program *program =
      &fragment_state->pds_coeff_program;
   uint32_t staging_buffer_size;
   uint32_t *staging_buffer;

   assert(program->num_fpu_iterators < PVR_MAXIMUM_ITERATIONS);

   /* Get the size of the program and then allocate that much memory. */
   pvr_pds_coefficient_loading(program, NULL, PDS_GENERATE_SIZES);

   if (!program->code_size) {
      fragment_state->pds_coeff_program_buffer = NULL;
      fragment_state->stage_state.pds_temps_count = 0;

      return VK_SUCCESS;
   }

   staging_buffer_size =
      PVR_DW_TO_BYTES(program->code_size + program->data_size);

   staging_buffer = vk_alloc2(&device->vk.alloc,
                              allocator,
                              staging_buffer_size,
                              8,
                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!staging_buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Generate the program into is the staging_buffer. */
   pvr_pds_coefficient_loading(program,
                               staging_buffer,
                               PDS_GENERATE_CODEDATA_SEGMENTS);

   fragment_state->pds_coeff_program_buffer = staging_buffer;
   fragment_state->stage_state.pds_temps_count = program->temps_used;

   return VK_SUCCESS;
}

/* If allocator == NULL, the internal one will be used. */
static VkResult pvr_pds_fragment_program_create(
   struct pvr_device *device,
   const VkAllocationCallbacks *allocator,
   const pco_data *fs_data,
   struct pvr_fragment_shader_state *fragment_state)
{
   struct pvr_pds_kickusc_program *program =
      &fragment_state->pds_fragment_program;
   uint32_t staging_buffer_size;
   uint32_t *staging_buffer;

   const pvr_dev_addr_t exec_addr =
      PVR_DEV_ADDR_OFFSET(fragment_state->shader_bo->dev_addr,
                          fs_data->common.entry_offset);

   /* Note this is not strictly required to be done before calculating the
    * staging_buffer_size in this particular case. It can also be done after
    * allocating the buffer. The size from pvr_pds_kick_usc() is constant.
    */
   pvr_pds_setup_doutu(&program->usc_task_control,
                       exec_addr.addr,
                       fs_data->common.temps,
                       ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                       fs_data->fs.uses.phase_change);

   pvr_pds_kick_usc(program, NULL, 0, false, PDS_GENERATE_SIZES);

   staging_buffer_size =
      PVR_DW_TO_BYTES(program->code_size + program->data_size);

   staging_buffer = vk_alloc2(&device->vk.alloc,
                              allocator,
                              staging_buffer_size,
                              8,
                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!staging_buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   pvr_pds_kick_usc(program,
                    staging_buffer,
                    0,
                    false,
                    PDS_GENERATE_CODEDATA_SEGMENTS);

   fragment_state->pds_fragment_program_buffer = staging_buffer;

   return VK_SUCCESS;
}

static void
pvr_fragment_state_free_pds_uploads(struct pvr_fragment_shader_state *state)
{
   for (unsigned u = 0; u < ARRAY_SIZE(state->pds_fragment_uploads); u++) {
      if (state->pds_fragment_uploads[u].pvr_bo)
         pvr_bo_suballoc_free(state->pds_fragment_uploads[u].pvr_bo);
   }

   for (unsigned m = 0; m < ARRAY_SIZE(state->pds_coeff_uploads); m++) {
      for (unsigned b = 0; b < ARRAY_SIZE(state->pds_coeff_uploads[m]); b++) {
         if (state->pds_coeff_uploads[m][b].pvr_bo)
            pvr_bo_suballoc_free(state->pds_coeff_uploads[m][b].pvr_bo);
      }
   }
}

/* Uploads the fragment and coefficient loading programs for each value of the
 * dynamic state that they depend on, so that draws only pick one; they used
 * to patch the programs and upload them for every draw.
 */
static VkResult
pvr_fragment_state_upload_pds_programs(struct pvr_device *device,
                                       struct pvr_fragment_shader_state *state,
                                       const pco_data *fs_data)
{
   /* A multisampled draw runs the shader once per pixel for the samples it
    * covers, unless the shader is to run once per sample.
    */
   const uint32_t sample_rates[] = {
      ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
      fs_data->fs.uses.per_sample ? ROGUE_PDSINST_DOUTU_SAMPLE_RATE_FULL
                                  : ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
   };
   static const uint32_t shade_models[] = {
      ROGUE_PDSINST_DOUTI_SHADEMODEL_FLAT_VERTEX0,
      ROGUE_PDSINST_DOUTI_SHADEMODEL_FLAT_VERTEX1,
      ROGUE_PDSINST_DOUTI_SHADEMODEL_FLAT_VERTEX2,
   };
   const struct pvr_pds_kickusc_program *fragment_program =
      &state->pds_fragment_program;
   const struct pvr_pds_coeff_loading_program *coeff_program =
      &state->pds_coeff_program;
   uint32_t *fragment_buffer = state->pds_fragment_program_buffer;
   uint32_t *coeff_buffer = state->pds_coeff_program_buffer;
   VkResult result;

   STATIC_ASSERT(ARRAY_SIZE(sample_rates) ==
                 ARRAY_SIZE(state->pds_fragment_uploads));
   STATIC_ASSERT(ARRAY_SIZE(shade_models) ==
                 ARRAY_SIZE(state->pds_coeff_uploads));

   for (unsigned r = 0; fragment_buffer && r < ARRAY_SIZE(sample_rates); r++) {
      struct ROGUE_PDSINST_DOUTU_SRC0 doutu_src;
      ROGUE_PDSINST_DOUTU_SRC0_unpack(
         &fragment_buffer[fragment_program->doutu_offset],
         &doutu_src);

      doutu_src.sample_rate = sample_rates[r];

      ROGUE_PDSINST_DOUTU_SRC0_pack(
         &fragment_buffer[fragment_program->doutu_offset],
         &doutu_src);

      /* FIXME: Figure out the define for alignment of 16. */
      result = pvr_gpu_upload_pds(device,
                                  &fragment_buffer[0],
                                  fragment_program->data_size,
                                  16,
                                  &fragment_buffer[fragment_program->data_size],
                                  fragment_program->code_size,
                                  16,
                                  16,
                                  &state->pds_fragment_uploads[r]);
      if (result != VK_SUCCESS)
         goto err_free_uploads;
   }

   if (!coeff_buffer)
      return VK_SUCCESS;

   const unsigned num_models =
      BITSET_IS_EMPTY(coeff_program->flat_iter_mask) ? 1
                                                     : ARRAY_SIZE(shade_models);
   const unsigned num_depth_bias =
      coeff_program->dout_z_iterator_offset != ~0u ? 2 : 1;

   for (unsigned m = 0; m < num_models; m++) {
      for (unsigned b = 0; b < num_depth_bias; b++) {
         unsigned i;

         BITSET_FOREACH_SET (i,
                             coeff_program->flat_iter_mask,
                             PVR_MAXIMUM_ITERATIONS) {
            uint32_t off = coeff_program->dout_src_offsets[i];
            assert(off != ~0u);

            struct ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC douti_src;
            ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC_unpack(&coeff_buffer[off],
                                                       &douti_src);
            douti_src.shademodel = shade_models[m];
            ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC_pack(&coeff_buffer[off],
                                                     &douti_src);
         }

         if (coeff_program->dout_z_iterator_offset != ~0u) {
            const uint32_t off = coeff_program->dout_z_iterator_offset;
            struct ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC douti_src;

            ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC_unpack(&coeff_buffer[off],
                                                       &douti_src);
            douti_src.depthbias = b;
            ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC_pack(&coeff_buffer[off],
                                                     &douti_src);
         }

         /* FIXME: Figure out the define for alignment of 16. */
         result = pvr_gpu_upload_pds(device,
                                     &coeff_buffer[0],
                                     coeff_program->data_size,
                                     16,
                                     &coeff_buffer[coeff_program->data_size],
                                     coeff_program->code_size,
                                     16,
                                     16,
                                     &state->pds_coeff_uploads[m][b]);
         if (result != VK_SUCCESS)
            goto err_free_uploads;
      }
   }

   return VK_SUCCESS;

err_free_uploads:
   pvr_fragment_state_free_pds_uploads(state);
   memset(state->pds_fragment_uploads, 0, sizeof(state->pds_fragment_uploads));
   memset(state->pds_coeff_uploads, 0, sizeof(state->pds_coeff_uploads));

   return result;
}

static inline size_t pvr_pds_get_max_vertex_program_const_map_size_in_bytes(
   const struct pvr_device_info *dev_info,
   bool robust_buffer_access)
{
   /* FIXME: Use more local variable to improve formatting. */

   /* Maximum memory allocation needed for const map entries in
    * pvr_pds_generate_vertex_primary_program().
    * When robustBufferAccess is disabled, it must be >= 410.
    * When robustBufferAccess is enabled, it must be >= 570.
    *
    * 1. Size of entry for base instance
    *        (pvr_const_map_entry_base_instance)
    *
    * 2. Max. number of vertex inputs (PVR_MAX_VERTEX_INPUT_BINDINGS) * (
    *     if (!robustBufferAccess)
    *         size of vertex attribute entry
    *             (pvr_const_map_entry_vertex_attribute_address) +
    *     else
    *         size of robust vertex attribute entry
    *             (pvr_const_map_entry_robust_vertex_attribute_address) +
    *         size of entry for max attribute index
    *             (pvr_const_map_entry_vertex_attribute_max_index) +
    *     fi
    *     size of Unified Store burst entry
    *         (pvr_const_map_entry_literal32) +
    *     size of entry for vertex stride
    *         (pvr_const_map_entry_literal32) +
    *     size of entries for DDMAD control word
    *         (num_ddmad_literals * pvr_const_map_entry_literal32))
    *
    * 3. Size of entry for DOUTW vertex/instance control word
    *     (pvr_const_map_entry_literal32)
    *
    * 4. Size of DOUTU entry (pvr_const_map_entry_doutu_address)
    */

   const size_t attribute_size =
      (!robust_buffer_access)
         ? sizeof(struct pvr_const_map_entry_vertex_attribute_address)
         : sizeof(struct pvr_const_map_entry_robust_vertex_attribute_address) +
              sizeof(struct pvr_const_map_entry_vertex_attribute_max_index);

   /* If has_pds_ddmadt the DDMAD control word is now a DDMADT control word
    * and is increased by one DWORD to contain the data for the DDMADT's
    * out-of-bounds check.
    */
   const size_t pvr_pds_const_map_vertex_entry_num_ddmad_literals =
      1U + (size_t)PVR_HAS_FEATURE(dev_info, pds_ddmadt);

   return (sizeof(struct pvr_const_map_entry_base_instance) +
           PVR_MAX_VERTEX_INPUT_BINDINGS *
              (attribute_size +
               (2 + pvr_pds_const_map_vertex_entry_num_ddmad_literals) *
                  sizeof(struct pvr_const_map_entry_literal32)) +
           sizeof(struct pvr_const_map_entry_literal32) +
           sizeof(struct pvr_const_map_entry_doutu_address));
}

static inline void
pvr_pds_free_pds_info_map_entries(struct pvr_device *const device,
                                  const VkAllocationCallbacks *const allocator,
                                  struct pvr_const_map_entry **const entries)
{
   if (entries && *entries) {
      vk_free2(&device->vk.alloc, allocator, *entries);
      *entries = NULL;
   }
}

static VkResult pvr_pds_vertex_attrib_program_create_and_upload(
   struct pvr_device *const device,
   const VkAllocationCallbacks *const allocator,
   struct pvr_pds_vertex_primary_program_input *const input,
   struct pvr_pds_attrib_program *const program_out)
{
   const size_t const_entries_size_in_bytes =
      pvr_pds_get_max_vertex_program_const_map_size_in_bytes(
         &device->pdevice->dev_info,
         device->vk.enabled_features.robustBufferAccess);
   struct pvr_pds_upload *const program = &program_out->program;
   struct pvr_pds_info *const info = &program_out->info;
   struct pvr_const_map_entry *new_entries;
   ASSERTED uint32_t code_size_in_dwords;
   size_t staging_buffer_size;
   uint32_t *staging_buffer;
   VkResult result;

   memset(info, 0, sizeof(*info));

   info->entries = vk_alloc2(&device->vk.alloc,
                             allocator,
                             const_entries_size_in_bytes,
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!info->entries) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   info->entries_size_in_bytes = const_entries_size_in_bytes;

   pvr_pds_generate_vertex_primary_program(
      input,
      NULL,
      info,
      device->vk.enabled_features.robustBufferAccess,
      &device->pdevice->dev_info);

   code_size_in_dwords = info->code_size_in_dwords;
   staging_buffer_size = PVR_DW_TO_BYTES(info->code_size_in_dwords);

   staging_buffer = vk_alloc2(&device->vk.alloc,
                              allocator,
                              staging_buffer_size,
                              8,
                              VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!staging_buffer) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_entries;
   }

   /* This also fills in info->entries. */
   pvr_pds_generate_vertex_primary_program(
      input,
      staging_buffer,
      info,
      device->vk.enabled_features.robustBufferAccess,
      &device->pdevice->dev_info);

   assert(info->code_size_in_dwords <= code_size_in_dwords);

   new_entries = vk_realloc2(&device->vk.alloc,
                             allocator,
                             info->entries,
                             info->entries_written_size_in_bytes,
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!new_entries) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_staging_buffer;
   }

   info->entries = new_entries;
   info->entries_size_in_bytes = info->entries_written_size_in_bytes;

   /* FIXME: Figure out the define for alignment of 16. */
   result = pvr_gpu_upload_pds(device,
                               NULL,
                               0,
                               0,
                               staging_buffer,
                               info->code_size_in_dwords,
                               16,
                               16,
                               program);
   if (result != VK_SUCCESS)
      goto err_free_staging_buffer;

   vk_free2(&device->vk.alloc, allocator, staging_buffer);

   return VK_SUCCESS;

err_free_staging_buffer:
   vk_free2(&device->vk.alloc, allocator, staging_buffer);

err_free_entries:
   pvr_pds_free_pds_info_map_entries(device, allocator, &info->entries);

err_out:
   return result;
}

static inline void pvr_pds_vertex_attrib_program_destroy(
   struct pvr_device *const device,
   const struct VkAllocationCallbacks *const allocator,
   struct pvr_pds_attrib_program *const program)
{
   pvr_bo_suballoc_free(program->program.pvr_bo);
   pvr_pds_free_pds_info_map_entries(device, allocator, &program->info.entries);
}

/* This is a const pointer to an array of pvr_pds_attrib_program structs.
 * The array being pointed to is of PVR_PDS_VERTEX_ATTRIB_PROGRAM_COUNT size.
 */
typedef struct pvr_pds_attrib_program (*const pvr_pds_attrib_programs_array_ptr)
   [PVR_PDS_VERTEX_ATTRIB_PROGRAM_COUNT];

/* Generate and uploads a PDS program for DMAing vertex attribs into USC vertex
 * inputs. This will bake the code segment and create a template of the data
 * segment for the command buffer to fill in.
 */
/* If allocator == NULL, the internal one will be used.
 *
 * programs_out_ptr is a pointer to the array where the outputs will be placed.
 */
static VkResult pvr_pds_vertex_attrib_programs_create_and_upload(
   struct pvr_device *device,
   const VkAllocationCallbacks *const allocator,
   pco_data *shader_data,
   const struct pvr_pds_vertex_dma
      dma_descriptions[static const PVR_MAX_VERTEX_ATTRIB_DMAS],
   uint32_t dma_count,
   pvr_pds_attrib_programs_array_ptr programs_out_ptr)
{
   struct pvr_pds_vertex_primary_program_input input = {
      .dma_list = dma_descriptions,
      .dma_count = dma_count,
   };
   uint32_t usc_temp_count = shader_data->common.temps;
   struct pvr_pds_attrib_program *const programs_out = *programs_out_ptr;
   VkResult result;

   pco_range *sys_vals = shader_data->common.sys_vals;
   if (sys_vals[SYSTEM_VALUE_VERTEX_ID].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_VERTEX_ID_REQUIRED;
      input.vertex_id_register = sys_vals[SYSTEM_VALUE_VERTEX_ID].start;
   }

   if (sys_vals[SYSTEM_VALUE_INSTANCE_ID].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_INSTANCE_ID_REQUIRED;
      input.instance_id_register = sys_vals[SYSTEM_VALUE_INSTANCE_ID].start;
   }

   if (sys_vals[SYSTEM_VALUE_BASE_INSTANCE].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_BASE_INSTANCE_REQUIRED;
      input.base_instance_register = sys_vals[SYSTEM_VALUE_BASE_INSTANCE].start;
   }

   if (sys_vals[SYSTEM_VALUE_BASE_VERTEX].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_BASE_VERTEX_REQUIRED;
      input.base_vertex_register = sys_vals[SYSTEM_VALUE_BASE_VERTEX].start;
   }

   if (sys_vals[SYSTEM_VALUE_DRAW_ID].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_DRAW_INDEX_REQUIRED;
      input.draw_index_register = sys_vals[SYSTEM_VALUE_DRAW_ID].start;
   }

   if (sys_vals[SYSTEM_VALUE_VIEW_INDEX].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_VIEW_INDEX_REQUIRED;
      input.view_index_register = sys_vals[SYSTEM_VALUE_VIEW_INDEX].start;
   }

   pvr_pds_setup_doutu(&input.usc_task_control,
                       0,
                       usc_temp_count,
                       ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                       false);

   /* Note: programs_out_ptr is a pointer to an array so this is fine. See the
    * typedef.
    */
   for (uint32_t i = 0; i < ARRAY_SIZE(*programs_out_ptr); i++) {
      uint32_t extra_flags;

      switch (i) {
      case PVR_PDS_VERTEX_ATTRIB_PROGRAM_BASIC:
         extra_flags = 0;
         break;

      case PVR_PDS_VERTEX_ATTRIB_PROGRAM_BASE_INSTANCE:
         extra_flags = PVR_PDS_VERTEX_FLAGS_BASE_INSTANCE_VARIANT;
         break;

      case PVR_PDS_VERTEX_ATTRIB_PROGRAM_DRAW_INDIRECT:
         extra_flags = PVR_PDS_VERTEX_FLAGS_DRAW_INDIRECT_VARIANT;
         break;

      default:
         UNREACHABLE("Invalid vertex attrib program type.");
      }

      input.flags |= extra_flags;

      result =
         pvr_pds_vertex_attrib_program_create_and_upload(device,
                                                         allocator,
                                                         &input,
                                                         &programs_out[i]);
      if (result != VK_SUCCESS) {
         for (uint32_t j = 0; j < i; j++) {
            pvr_pds_vertex_attrib_program_destroy(device,
                                                  allocator,
                                                  &programs_out[j]);
         }

         return result;
      }

      input.flags &= ~extra_flags;
   }

   return VK_SUCCESS;
}

/* The stages whose descriptor sets and push constants a shader sees: those of
 * the shader the application gave, which differs from the stage it runs in
 * for the shaders of emulated tessellation.
 */
static uint32_t pvr_shader_stage_bits(mesa_shader_stage stage,
                                      const pco_data *data)
{
   if (data->common.api_stage_bit)
      return data->common.api_stage_bit;

   return BITFIELD_BIT(stage);
}

/* The dynamic ranges of at most PVR_MAX_DYNAMIC_BUFFERS sets, the UBO ranges
 * and the 13 other buffers of pvr_pds_descriptor_program_add_buffers(), and
 * the compile-time constants, for a vertex and a geometry shader.
 */
static_assert(PVR_PDS_MAX_BUFFERS >=
                 2 * (PVR_MAX_DYNAMIC_BUFFERS + PCO_MAX_UBO_RANGES + 13 + 1),
              "PVR_PDS_MAX_BUFFERS too small");

static struct pvr_pds_buffer *
pvr_pds_next_buffer(struct pvr_pds_descriptor_program_input *program)
{
   assert(program->buffer_count < ARRAY_SIZE(program->buffers));
   return &program->buffers[program->buffer_count++];
}

static void pvr_pds_descriptor_program_add_sets(
   struct pvr_pds_descriptor_program_input *program,
   const struct vk_pipeline_layout *const layout,
   mesa_shader_stage stage,
   const pco_data *data)
{
   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[desc_set]);

      const pco_descriptor_set_data *desc_set_data =
         &data->common.desc_sets[desc_set];
      const pco_range *desc_set_range = &desc_set_data->range;
      const pco_range *desc_set_dynamic_range = &desc_set_data->dynamic_range;

      /* If the descriptor set isn't for this stage or is unused, skip it. */
      if (!(pvr_shader_stage_bits(stage, data) & set_layout->stage_flags)) {
         assert(!desc_set_data->used);
         continue;
      }

      if (!desc_set_data->used)
         continue;

      if (desc_set_range->count > 0) {
         program->descriptor_sets[program->descriptor_set_count++] =
            (struct pvr_pds_descriptor_set){
               .descriptor_set = desc_set,
               .size_in_dwords = desc_set_range->count,
               .destination = desc_set_range->start,
            };
      }

      if (desc_set_dynamic_range->count > 0) {
         *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
            .type = PVR_BUFFER_TYPE_DYNAMIC,
            .size_in_dwords = desc_set_dynamic_range->count,
            .destination = desc_set_dynamic_range->start,
            .desc_set = desc_set,
         };
      }
   }
}

static void pvr_pds_descriptor_program_add_buffers(
   struct pvr_pds_descriptor_program_input *program,
   mesa_shader_stage stage,
   const pco_data *data,
   unsigned ubo_base)
{
   if (data->common.push_consts.range.count > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_PUSH_CONSTS,
         .size_in_dwords = data->common.push_consts.range.count,
         .destination = data->common.push_consts.range.start,
      };
   }

   for (unsigned u = 0; u < data->common.ubo_range_count; ++u) {
      const pco_ubo_range *ubo_range = &data->common.ubo_ranges[u];

      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_UBO,
         .size_in_dwords = ubo_range->range.count,
         .destination = ubo_range->range.start,
         .buffer_id = ubo_base + u,
      };
   }

   if (stage == MESA_SHADER_FRAGMENT && data->fs.blend_consts.count > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_BLEND_CONSTS,
         .size_in_dwords = data->fs.blend_consts.count,
         .destination = data->fs.blend_consts.start,
      };
   }

   if (data->common.point_sampler.count > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_POINT_SAMPLER,
         .size_in_dwords = data->common.point_sampler.count,
         .destination = data->common.point_sampler.start,
      };
   }

   if (data->common.ia_sampler.count > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_IA_SAMPLER,
         .size_in_dwords = data->common.ia_sampler.count,
         .destination = data->common.ia_sampler.start,
      };
   }

   /* Registers for the spill info are set aside before the shader is
    * compiled, but only a shader that spilled needs the buffer, which every
    * draw or dispatch would otherwise allocate for all instances.
    */
   if (data->common.spill_info.count > 0 && data->common.spilled_temps > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_SPILL_INFO,
         .size_in_dwords = data->common.spill_info.count,
         .destination = data->common.spill_info.start,
         .buffer_id = stage == MESA_SHADER_GEOMETRY,
      };
   }

   if (data->common.scratch_info.count > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_SCRATCH_INFO,
         .size_in_dwords = data->common.scratch_info.count,
         .destination = data->common.scratch_info.start,
         .buffer_id = stage == MESA_SHADER_GEOMETRY,
      };
   }

   if (stage == MESA_SHADER_FRAGMENT &&
       data->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_FRONT_FACE_OP,
         .size_in_dwords = data->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count,
         .destination = data->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].start,
      };
   }

   if (stage == MESA_SHADER_FRAGMENT && data->fs.depth_clamp_range.count > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_DEPTH_CLAMP,
         .size_in_dwords = data->fs.depth_clamp_range.count,
         .destination = data->fs.depth_clamp_range.start,
      };
   }

   if (stage == MESA_SHADER_FRAGMENT && data->fs.meta.count > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_FS_META,
         .size_in_dwords = data->fs.meta.count,
         .destination = data->fs.meta.start,
      };
   }

   if (stage == MESA_SHADER_FRAGMENT && data->fs.tile_buffers.count > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_TILE_BUFFERS,
         .size_in_dwords = data->fs.tile_buffers.count,
         .destination = data->fs.tile_buffers.start,
      };
   }

   if (stage == MESA_SHADER_FRAGMENT && data->fs.sample_locations.count > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_SAMPLE_LOCATIONS,
         .size_in_dwords = data->fs.sample_locations.count,
         .destination = data->fs.sample_locations.start,
      };
   }

   if (data->common.poly_params.count > 0) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_POLY_PARAMS,
         .size_in_dwords = data->common.poly_params.count,
         .destination = data->common.poly_params.start,
      };
   }

   /* Pass the 64-bit address (as 2x32-bit regs) of the global shmem buffer. */
   if (stage == MESA_SHADER_COMPUTE && data->cs.shmem.count > 0 &&
       data->cs.global_shmem) {
      *pvr_pds_next_buffer(program) = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_GLOBAL_SHMEM,
         .size_in_dwords = sizeof(uint64_t) / sizeof(uint32_t),
         .destination = data->cs.shmem.start,
      };
   }
}

/* For the vertex stage, gs_data has the geometry shader's descriptors, in
 * shared registers after the vertex shader's and loaded by the same program;
 * its uniform buffer ranges follow the vertex shader's in the buffer IDs, and
 * its constant data the vertex shader's in the static constants.
 */

static VkResult pvr_pds_descriptor_program_create_and_upload(
   struct pvr_device *const device,
   const VkAllocationCallbacks *const allocator,
   const struct vk_pipeline_layout *const layout,
   mesa_shader_stage stage,
   pco_data *data,
   const struct pvr_shader *shader,
   const pco_data *gs_data,
   const struct pvr_shader *gs,
   struct pvr_stage_allocation_descriptor_state *const descriptor_state)
{
   const size_t const_entries_size_in_bytes = PVR_PDS_MAX_DESC_UPLOAD_BYTES;
   struct pvr_pds_info *const pds_info = &descriptor_state->pds_info;
   struct pvr_pds_descriptor_program_input program = { 0 };
   struct pvr_const_map_entry *new_entries;
   ASSERTED uint32_t code_size_in_dwords;
   uint32_t staging_buffer_size;
   uint32_t *staging_buffer;
   VkResult result;

   *pds_info = (struct pvr_pds_info){ 0 };

   pvr_pds_descriptor_program_add_sets(&program, layout, stage, data);
   if (gs_data) {
      pvr_pds_descriptor_program_add_sets(&program,
                                          layout,
                                          MESA_SHADER_GEOMETRY,
                                          gs_data);
   }

   /* The shader's constant data, read like push constants. */
   const uint32_t size =
      pvr_static_consts_size(data, shader ? shader->const_data_size : 0);
   const uint32_t gs_size =
      gs_data ? pvr_static_consts_size(gs_data, gs->const_data_size) : 0;

   if (size + gs_size > 0) {
      result = pvr_gpu_upload(device,
                              device->heaps.general_heap,
                              NULL,
                              size + gs_size,
                              PVR_STATIC_CONSTS_ALIGNMENT,
                              &descriptor_state->static_consts);
      if (result != VK_SUCCESS)
         return result;

      uint8_t *map =
         pvr_bo_suballoc_get_map_addr(descriptor_state->static_consts);
      const uint64_t addr = descriptor_state->static_consts->dev_addr.addr;

      if (size > 0) {
         pvr_write_static_consts(map,
                                 addr,
                                 data,
                                 shader->const_data,
                                 shader->const_data_size,
                                 size);

         *pvr_pds_next_buffer(&program) = (struct pvr_pds_buffer){
            .type = PVR_BUFFER_TYPE_COMPILE_TIME,
            .size_in_dwords = data->common.const_data.count,
            .destination = data->common.const_data.start,
         };
      }

      if (gs_size > 0) {
         pvr_write_static_consts(map + size,
                                 addr + size,
                                 gs_data,
                                 gs->const_data,
                                 gs->const_data_size,
                                 gs_size);

         *pvr_pds_next_buffer(&program) = (struct pvr_pds_buffer){
            .type = PVR_BUFFER_TYPE_COMPILE_TIME,
            .size_in_dwords = gs_data->common.const_data.count,
            .destination = gs_data->common.const_data.start,
         };
      }

      descriptor_state->gs_static_consts_offset = size;
   }

   pds_info->entries = vk_alloc2(&device->vk.alloc,
                                 allocator,
                                 const_entries_size_in_bytes,
                                 8,
                                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pds_info->entries) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_static_consts;
   }

   pvr_pds_descriptor_program_add_buffers(&program, stage, data, 0);
   if (gs_data) {
      pvr_pds_descriptor_program_add_buffers(&program,
                                             MESA_SHADER_GEOMETRY,
                                             gs_data,
                                             data->common.ubo_range_count);
   }

   /* The preamble runs once the DMAs are done, from the start of the shader;
    * the address is filled in with the descriptors.
    */
   if (data->common.preamble.count > 0) {
      program.secondary_program_present = true;
      pvr_pds_setup_doutu(&program.secondary_task_control,
                          0,
                          data->common.preamble_temps,
                          ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                          false);
   }

   pds_info->entries_size_in_bytes = const_entries_size_in_bytes;

   pvr_pds_generate_descriptor_upload_program(&program, NULL, pds_info);

   code_size_in_dwords = pds_info->code_size_in_dwords;
   staging_buffer_size = PVR_DW_TO_BYTES(pds_info->code_size_in_dwords);

   if (!staging_buffer_size) {
      vk_free2(&device->vk.alloc, allocator, pds_info->entries);

      *descriptor_state = (struct pvr_stage_allocation_descriptor_state){ 0 };

      return VK_SUCCESS;
   }

   staging_buffer = vk_alloc2(&device->vk.alloc,
                              allocator,
                              staging_buffer_size,
                              8,
                              VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!staging_buffer) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_entries;
   }

   pvr_pds_generate_descriptor_upload_program(&program,
                                              staging_buffer,
                                              pds_info);

   assert(pds_info->code_size_in_dwords <= code_size_in_dwords);

   new_entries = vk_realloc2(&device->vk.alloc,
                             allocator,
                             pds_info->entries,
                             pds_info->entries_written_size_in_bytes,
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!new_entries) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_staging_buffer;
   }

   pds_info->entries = new_entries;
   pds_info->entries_size_in_bytes = pds_info->entries_written_size_in_bytes;

   /* FIXME: Figure out the define for alignment of 16. */
   result = pvr_gpu_upload_pds(device,
                               NULL,
                               0,
                               0,
                               staging_buffer,
                               pds_info->code_size_in_dwords,
                               16,
                               16,
                               &descriptor_state->pds_code);
   if (result != VK_SUCCESS)
      goto err_free_staging_buffer;

   vk_free2(&device->vk.alloc, allocator, staging_buffer);

   return VK_SUCCESS;

err_free_staging_buffer:
   vk_free2(&device->vk.alloc, allocator, staging_buffer);

err_free_entries:
   pvr_pds_free_pds_info_map_entries(device, allocator, &pds_info->entries);

err_free_static_consts:
   pvr_bo_suballoc_free(descriptor_state->static_consts);

   return result;
}

static void pvr_pds_descriptor_program_destroy(
   struct pvr_device *const device,
   const struct VkAllocationCallbacks *const allocator,
   struct pvr_stage_allocation_descriptor_state *const descriptor_state)
{
   if (!descriptor_state)
      return;

   pvr_bo_suballoc_free(descriptor_state->pds_code.pvr_bo);
   pvr_pds_free_pds_info_map_entries(device,
                                     allocator,
                                     &descriptor_state->pds_info.entries);
   pvr_bo_suballoc_free(descriptor_state->static_consts);
}

/******************************************************************************
   Generic pipeline functions
 ******************************************************************************/

static void pvr_pipeline_init(struct pvr_device *device,
                              enum pvr_pipeline_type type,
                              VkPipelineCreateFlags2KHR flags,
                              const VkPipelineLayout layout,
                              struct pvr_pipeline *const pipeline)
{
   vk_object_base_init(&device->vk, &pipeline->base, VK_OBJECT_TYPE_PIPELINE);

   pipeline->type = type;
   pipeline->pipeline_flags = flags;

   assert(!pipeline->layout);
   pipeline->layout = vk_pipeline_layout_from_handle(layout);
   vk_pipeline_layout_ref(pipeline->layout);
}

static void pvr_pipeline_finish(struct pvr_device *device,
                                struct pvr_pipeline *pipeline)
{
   vk_pipeline_layout_unref(&device->vk, pipeline->layout);
   vk_object_base_finish(&pipeline->base);
}

static void
pvr_early_init_shader_data(pco_data *data,
                           nir_shader *nir,
                           const void *pCreateInfo,
                           const VkPipelineShaderStageCreateInfo *stage_info,
                           struct pvr_device *const device);

static void
pvr_preprocess_shader_data(pco_data *data,
                           nir_shader *nir,
                           const void *pCreateInfo,
                           struct vk_pipeline_layout *layout,
                           const struct vk_graphics_pipeline_state *state,
                           struct usc_mrt_setup *mrt_setup);

static void
pvr_postprocess_shader_data(pco_data *data,
                            nir_shader *nir,
                            const void *pCreateInfo,
                            struct vk_pipeline_layout *layout,
                            const struct vk_graphics_pipeline_state *state,
                            struct usc_mrt_setup *setup);

struct lower_ycbcr_state {
   uint32_t set_layout_count;
   struct vk_descriptor_set_layout *const *set_layouts;
};

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr_conversion(const void *_state,
                        uint32_t set,
                        uint32_t binding,
                        uint32_t array_index)
{
   const struct lower_ycbcr_state *state = _state;
   assert(set < state->set_layout_count);
   assert(state->set_layouts[set] != NULL);
   const struct pvr_descriptor_set_layout *set_layout =
      vk_to_pvr_descriptor_set_layout(state->set_layouts[set]);
   assert(binding < set_layout->binding_count);

   const struct pvr_descriptor_set_layout_binding *bind_layout =
      &set_layout->bindings[binding];

   if (bind_layout->immutable_samplers == NULL)
      return NULL;

   array_index = MIN2(array_index, bind_layout->immutable_sampler_count - 1);

   const struct pvr_sampler *sampler =
      bind_layout->immutable_samplers[array_index];

   return sampler && sampler->vk.ycbcr_conversion
             ? &sampler->vk.ycbcr_conversion->state
             : NULL;
}

/******************************************************************************
   Compute pipeline functions
 ******************************************************************************/

/* The key of a compute shader in pipeline caches. */
static void
pvr_compute_shader_key(const struct pvr_device *device,
                       const VkComputePipelineCreateInfo *pCreateInfo,
                       const struct pvr_compute_pipeline *compute_pipeline,
                       blake3_hash key)
{
   struct vk_pipeline_robustness_state rs;
   struct mesa_blake3 ctx;
   blake3_hash stage_hash;

   vk_pipeline_robustness_state_fill(&device->vk.robustness_state,
                                     &rs,
                                     pCreateInfo->pNext,
                                     pCreateInfo->stage.pNext);
   vk_pipeline_hash_shader_stage(compute_pipeline->base.pipeline_flags,
                                 &pCreateInfo->stage,
                                 &rs,
                                 stage_hash);

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "compute", strlen("compute"));
   _mesa_blake3_update(&ctx, stage_hash, sizeof(stage_hash));
   pvr_hash_pipeline_layout(&ctx, compute_pipeline->base.layout);
   pvr_hash_compile_state(&ctx, device);
   _mesa_blake3_final(&ctx, key);
}

static void pvr_pipeline_destroy_shader_data(pco_data *data);

/* Compiles the compute shader of a pipeline, with its shared memory in global
 * memory where force_global_shmem is set; leaves *shader_out NULL where the
 * shared memory has been put in coefficient registers that do not hold it
 * together with the shared registers.
 */
static VkResult
pvr_compute_shader_compile_once(struct pvr_device *const device,
                                const VkComputePipelineCreateInfo *pCreateInfo,
                                struct pvr_compute_pipeline *const compute_pipeline,
                                const blake3_hash key,
                                bool force_global_shmem,
                                struct pvr_shader **const shader_out)
{
   struct vk_pipeline_layout *layout = compute_pipeline->base.layout;
   pco_ctx *pco_ctx = device->pdevice->pco_ctx;
   void *shader_mem_ctx = ralloc_context(NULL);
   pco_data shader_data = { 0 };
   nir_shader *nir;
   pco_shader *cs;
   VkResult result;

   result =
      vk_pipeline_shader_stage_to_nir(&device->vk,
                                      compute_pipeline->base.pipeline_flags,
                                      &pCreateInfo->stage,
                                      pco_spirv_options(),
                                      pco_nir_options(),
                                      shader_mem_ctx,
                                      &nir);
   if (result != VK_SUCCESS)
      goto out;

   pvr_early_init_shader_data(&shader_data,
                              nir,
                              pCreateInfo,
                              &pCreateInfo->stage,
                              device);
   shader_data.cs.force_global_shmem = force_global_shmem;
   pco_preprocess_nir(pco_ctx, nir, &shader_data);
   pvr_preprocess_shader_data(&shader_data,
                              nir,
                              pCreateInfo,
                              layout,
                              NULL,
                              NULL);

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = layout->set_count,
      .set_layouts = layout->set_layouts,
   };
   NIR_PASS(_,
            nir,
            nir_pvr_lower_ycbcr_tex,
            lookup_ycbcr_conversion,
            &ycbcr_state);
   pco_lower_nir(pco_ctx, nir, &shader_data);
   pco_postprocess_nir(pco_ctx, nir, &shader_data);
   pvr_postprocess_shader_data(&shader_data,
                               nir,
                               pCreateInfo,
                               layout,
                               NULL,
                               NULL);

   /* The coefficient registers of a work group hold its shared registers too. */
   if (!shader_data.cs.global_shmem &&
       shader_data.common.coeffs + shader_data.common.shareds >
          device->pdevice->dev_runtime_info.cdm_max_local_mem_size_regs) {
      assert(!force_global_shmem);
      *shader_out = NULL;
      goto out;
   }

   cs = pco_trans_nir(pco_ctx, nir, &shader_data, shader_mem_ctx);
   if (!cs) {
      result = VK_ERROR_INITIALIZATION_FAILED;
      goto out;
   }

   pco_process_ir(pco_ctx, cs);
   pco_encode_ir(pco_ctx, cs);

   if (compute_pipeline->base.pipeline_flags &
       VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) {
      compute_pipeline->cs_nir_str = nir_shader_as_str(nir, NULL);
   }

   *shader_out = pvr_shader_create(device, key, cs, NULL, 0);
   if (!*shader_out)
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

out:
   pvr_pipeline_destroy_shader_data(&shader_data);
   ralloc_free(shader_mem_ctx);
   return result;
}

/* Compiles the compute shader of a pipeline: its shared memory in coefficient
 * registers where it fits there, else in global memory.
 */
static VkResult
pvr_compute_shader_compile(struct pvr_device *const device,
                           const VkComputePipelineCreateInfo *pCreateInfo,
                           struct pvr_compute_pipeline *const compute_pipeline,
                           const blake3_hash key,
                           struct pvr_shader **const shader_out)
{
   VkResult result = pvr_compute_shader_compile_once(device,
                                                     pCreateInfo,
                                                     compute_pipeline,
                                                     key,
                                                     false,
                                                     shader_out);
   if (result != VK_SUCCESS || *shader_out)
      return result;

   return pvr_compute_shader_compile_once(device,
                                          pCreateInfo,
                                          compute_pipeline,
                                          key,
                                          true,
                                          shader_out);
}

/* Uploads a compute shader and creates the PDS program that loads its shared
 * registers; the one that starts its work groups is the device's.
 */
static VkResult
pvr_compute_state_init(struct pvr_device *const device,
                       const VkAllocationCallbacks *const allocator,
                       struct vk_pipeline_layout *layout,
                       const struct pvr_shader *shader,
                       struct pvr_compute_pipeline *const compute_pipeline)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_compute_shader_state *compute_state =
      &compute_pipeline->shader_state;
   VkResult result;

   result = pvr_gpu_upload_usc(device,
                               shader->binary,
                               shader->binary_size,
                               cache_line_size,
                               &compute_state->shader_bo);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_pds_descriptor_program_create_and_upload(
      device,
      allocator,
      layout,
      MESA_SHADER_COMPUTE,
      &compute_pipeline->cs_data,
      shader,
      NULL,
      NULL,
      &compute_pipeline->descriptor_state);
   if (result != VK_SUCCESS)
      goto err_free_shader;

   return VK_SUCCESS;

err_free_shader:
   pvr_bo_suballoc_free(compute_state->shader_bo);

   return result;
}

static void
pvr_compute_state_finish(struct pvr_device *const device,
                         const VkAllocationCallbacks *const allocator,
                         struct pvr_compute_pipeline *const compute_pipeline)
{
   pvr_pds_descriptor_program_destroy(device,
                                      allocator,
                                      &compute_pipeline->descriptor_state);
   pvr_bo_suballoc_free(compute_pipeline->shader_state.shader_bo);
}

static VkResult pvr_compute_pipeline_compile(
   struct pvr_device *const device,
   struct vk_pipeline_cache *cache,
   const VkComputePipelineCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *const allocator,
   struct pvr_compute_pipeline *const compute_pipeline)
{
   const VkPipelineCreateFlags2KHR flags =
      compute_pipeline->base.pipeline_flags;
   /* The internal representations exist only while compiling. */
   const bool use_cache =
      !(flags & VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR);
   struct vk_pipeline_layout *layout = compute_pipeline->base.layout;
   const VkPipelineCreationFeedbackCreateInfo *creation_feedback =
      vk_find_struct_const(pCreateInfo->pNext,
                           PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
   VkPipelineCreationFeedback feedback = {
      .flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT,
   };
   const int64_t start = os_time_get_nano();
   struct pvr_shader *shader = NULL;
   bool application_cache_hit;
   blake3_hash key;
   VkResult result;

   pvr_compute_shader_key(device, pCreateInfo, compute_pipeline, key);

   if (use_cache) {
      shader = pvr_shader_lookup(device, cache, key, &application_cache_hit);
      if (application_cache_hit) {
         feedback.flags |=
            VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT;
      }
   }

   if (!shader) {
      if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR)
         return VK_PIPELINE_COMPILE_REQUIRED;

      result = pvr_compute_shader_compile(device,
                                          pCreateInfo,
                                          compute_pipeline,
                                          key,
                                          &shader);
      if (result != VK_SUCCESS)
         goto err_free_debug_info;

      if (use_cache)
         shader = pvr_shader_add(device, cache, shader);
   }

   compute_pipeline->cs_data = shader->data;

   if (flags & VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR) {
      compute_pipeline->cs_stats =
         vk_zalloc2(&device->vk.alloc,
                    allocator,
                    sizeof(*compute_pipeline->cs_stats),
                    8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

      if (!compute_pipeline->cs_stats) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_unref_shader;
      }

      *compute_pipeline->cs_stats = shader->stats;
   }

   result = pvr_compute_state_init(device,
                                   allocator,
                                   layout,
                                   shader,
                                   compute_pipeline);
   if (result != VK_SUCCESS)
      goto err_unref_shader;

   pvr_shader_unref(device, shader);

   feedback.duration = os_time_get_nano() - start;
   if (creation_feedback) {
      *creation_feedback->pPipelineCreationFeedback = feedback;

      if (creation_feedback->pipelineStageCreationFeedbackCount) {
         assert(creation_feedback->pipelineStageCreationFeedbackCount == 1);
         creation_feedback->pPipelineStageCreationFeedbacks[0] = feedback;
      }
   }

   return VK_SUCCESS;

err_unref_shader:
   pvr_shader_unref(device, shader);

err_free_debug_info:
   ralloc_free((void *)compute_pipeline->cs_nir_str);
   compute_pipeline->cs_nir_str = NULL;
   vk_free2(&device->vk.alloc, allocator, compute_pipeline->cs_stats);
   compute_pipeline->cs_stats = NULL;
   return result;
}

static VkResult
pvr_compute_pipeline_init(struct pvr_device *device,
                          struct vk_pipeline_cache *cache,
                          const VkComputePipelineCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *allocator,
                          struct pvr_compute_pipeline *compute_pipeline)
{
   VkResult result;

   compute_pipeline->base.pipeline_flags =
      vk_compute_pipeline_create_flags(pCreateInfo);

   pvr_pipeline_init(device,
                     PVR_PIPELINE_TYPE_COMPUTE,
                     vk_compute_pipeline_create_flags(pCreateInfo),
                     pCreateInfo->layout,
                     &compute_pipeline->base);

   result = pvr_compute_pipeline_compile(device,
                                         cache,
                                         pCreateInfo,
                                         allocator,
                                         compute_pipeline);
   if (result != VK_SUCCESS) {
      pvr_pipeline_finish(device, &compute_pipeline->base);
      return result;
   }

   return VK_SUCCESS;
}

static VkResult
pvr_compute_pipeline_create(struct pvr_device *device,
                            struct vk_pipeline_cache *cache,
                            const VkComputePipelineCreateInfo *pCreateInfo,
                            const VkAllocationCallbacks *allocator,
                            VkPipeline *const pipeline_out)
{
   struct pvr_compute_pipeline *compute_pipeline;
   VkResult result;

   compute_pipeline = vk_zalloc2(&device->vk.alloc,
                                 allocator,
                                 sizeof(*compute_pipeline),
                                 8,
                                 VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!compute_pipeline)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Compiles and uploads shaders and PDS programs. */
   result = pvr_compute_pipeline_init(device,
                                      cache,
                                      pCreateInfo,
                                      allocator,
                                      compute_pipeline);
   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, allocator, compute_pipeline);
      return result;
   }

   *pipeline_out = pvr_pipeline_to_handle(&compute_pipeline->base);

   return VK_SUCCESS;
}

static void pvr_compute_pipeline_destroy(
   struct pvr_device *const device,
   const VkAllocationCallbacks *const allocator,
   struct pvr_compute_pipeline *const compute_pipeline)
{
   pvr_compute_state_finish(device, allocator, compute_pipeline);

   pvr_pipeline_destroy_shader_data(&compute_pipeline->cs_data);

   pvr_pipeline_finish(device, &compute_pipeline->base);

   vk_free2(&device->vk.alloc, allocator, compute_pipeline->cs_stats);
   ralloc_free((void *)compute_pipeline->cs_nir_str);

   vk_free2(&device->vk.alloc, allocator, compute_pipeline);
}

VkResult PVR_PER_ARCH(CreateComputePipelines)(
   VkDevice _device,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkComputePipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result = VK_SUCCESS;

   uint32_t i = 0;
   for (; i < createInfoCount; i++) {
      const VkResult local_result =
         pvr_compute_pipeline_create(device,
                                     cache,
                                     &pCreateInfos[i],
                                     pAllocator,
                                     &pPipelines[i]);
      if (local_result != VK_SUCCESS) {
         result = local_result;
         pPipelines[i] = VK_NULL_HANDLE;

         if (vk_compute_pipeline_create_flags(&pCreateInfos[i]) &
             VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR) {
            i++;
            break;
         }
      }
   }

   for (; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   return result;
}

/******************************************************************************
   Graphics pipeline functions
 ******************************************************************************/
static void pvr_pipeline_xfb_shader_state_fini(
   struct pvr_device *const device,
   struct pvr_graphics_pipeline *const gfx_pipeline,
   const VkAllocationCallbacks *const allocator)
{
   struct pvr_xfb_shader_state *const local_xfb_state =
      &gfx_pipeline->shader_state.xfb_shader_state;

   pvr_bo_suballoc_free(local_xfb_state->indirect_byte_count);
   local_xfb_state->indirect_byte_count = NULL;

   pvr_bo_suballoc_free(local_xfb_state->counter_buffer_offsets);
   local_xfb_state->counter_buffer_offsets = NULL;

   vk_free2(&device->vk.alloc, allocator, local_xfb_state->varyings);
   local_xfb_state->varyings = NULL;
}

static void pvr_pipeline_destroy_shader_data(pco_data *data)
{
   for (unsigned u = 0; u < ARRAY_SIZE(data->common.desc_sets); ++u) {
      ralloc_free(data->common.desc_sets[u].bindings);
   }
}

static void
pvr_fragment_state_finish(struct pvr_device *const device,
                          const VkAllocationCallbacks *const allocator,
                          struct pvr_fragment_shader_state *fragment_state)
{
   pvr_pds_descriptor_program_destroy(device,
                                      allocator,
                                      &fragment_state->descriptor_state);
   pvr_fragment_state_free_pds_uploads(fragment_state);
   vk_free2(&device->vk.alloc,
            allocator,
            fragment_state->pds_fragment_program_buffer);
   vk_free2(&device->vk.alloc,
            allocator,
            fragment_state->pds_coeff_program_buffer);
   pvr_bo_suballoc_free(fragment_state->shader_bo);
}

static VkResult
pvr_geometry_state_init(struct pvr_device *device,
                        const VkAllocationCallbacks *allocator,
                        struct pvr_graphics_pipeline *gfx_pipeline,
                        const struct pvr_shader *gs)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_geometry_shader_state *state =
      &gfx_pipeline->shader_state.geometry;
   const pco_data *gs_data = &gfx_pipeline->gs_data;
   struct pvr_pds_geometry_program program = { 0 };
   uint32_t *staging;
   VkResult result;

   gfx_pipeline->gs_data = gs->data;

   result = pvr_gpu_upload_usc(device,
                               gs->binary,
                               gs->binary_size,
                               pvr_get_slc_cache_line_size(dev_info),
                               &state->shader_bo);
   if (result != VK_SUCCESS)
      return result;

   program.num_vertices = gs_data->gs.vertices_in;
   program.vertex_output_size = gfx_pipeline->vs_data.vs.vtxouts;
   program.iterate_ir0 = true;
   program.iterate_ir1 = true;

   pvr_pds_setup_doutu(&program.usc_task_control,
                       PVR_DEV_ADDR_OFFSET(state->shader_bo->dev_addr,
                                           gs_data->common.entry_offset)
                          .addr,
                       gs_data->common.temps,
                       ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                       false);

   pvr_pds_generate_geometry_program(&program,
                                     NULL,
                                     PDS_GENERATE_SIZES,
                                     dev_info);

   staging = vk_alloc2(&device->vk.alloc,
                       allocator,
                       PVR_DW_TO_BYTES(program.data_size + program.code_size),
                       8,
                       VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!staging) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_shader_bo;
   }

   pvr_pds_generate_geometry_program(&program,
                                     staging,
                                     PDS_GENERATE_DATA_SEGMENT,
                                     dev_info);
   pvr_pds_generate_geometry_program(&program,
                                     staging + program.data_size,
                                     PDS_GENERATE_CODE_SEGMENT,
                                     dev_info);

   result = pvr_gpu_upload_pds(device,
                               staging,
                               program.data_size,
                               16,
                               staging + program.data_size,
                               program.code_size,
                               16,
                               16,
                               &state->pds_program);
   vk_free2(&device->vk.alloc, allocator, staging);
   if (result != VK_SUCCESS)
      goto err_free_shader_bo;

   state->pds_temps_count = program.temps_used;
   gfx_pipeline->has_gs = true;

   return VK_SUCCESS;

err_free_shader_bo:
   pvr_bo_suballoc_free(state->shader_bo);
   state->shader_bo = NULL;

   return result;
}

static void pvr_geometry_state_finish(struct pvr_graphics_pipeline *gfx_pipeline)
{
   struct pvr_geometry_shader_state *state =
      &gfx_pipeline->shader_state.geometry;

   if (!gfx_pipeline->has_gs)
      return;

   pvr_bo_suballoc_free(state->pds_program.pvr_bo);
   pvr_bo_suballoc_free(state->shader_bo);
}

static void
pvr_graphics_pipeline_destroy(struct pvr_device *const device,
                              const VkAllocationCallbacks *const allocator,
                              struct pvr_graphics_pipeline *const gfx_pipeline)
{
   const uint32_t num_vertex_attrib_programs =
      ARRAY_SIZE(gfx_pipeline->shader_state.vertex.pds_attrib_programs);

   pvr_fragment_state_finish(device,
                             allocator,
                             &gfx_pipeline->shader_state.fragment);

   if (gfx_pipeline->has_fs_plain) {
      pvr_fragment_state_finish(device,
                                allocator,
                                &gfx_pipeline->shader_state.fragment_plain);
      pvr_pipeline_destroy_shader_data(&gfx_pipeline->fs_plain_data);
   }

   if (gfx_pipeline->has_fs_border) {
      pvr_fragment_state_finish(device,
                                allocator,
                                &gfx_pipeline->shader_state.fragment_border);
      pvr_pipeline_destroy_shader_data(&gfx_pipeline->fs_border_data);
   }

   pvr_pds_descriptor_program_destroy(
      device,
      allocator,
      &gfx_pipeline->shader_state.vertex.descriptor_state);

   for (uint32_t i = 0; i < num_vertex_attrib_programs; i++) {
      struct pvr_pds_attrib_program *const attrib_program =
         &gfx_pipeline->shader_state.vertex.pds_attrib_programs[i];

      pvr_pds_vertex_attrib_program_destroy(device, allocator, attrib_program);
   }

   pvr_bo_suballoc_free(gfx_pipeline->shader_state.vertex.shader_bo);
   pvr_pipeline_xfb_shader_state_fini(device, gfx_pipeline, allocator);

   pvr_geometry_state_finish(gfx_pipeline);

   if (gfx_pipeline->has_tess) {
      pvr_compute_state_finish(device, allocator, &gfx_pipeline->tess_tcs);
      pvr_compute_state_finish(device, allocator, &gfx_pipeline->tess_vs);
      pvr_pipeline_destroy_shader_data(&gfx_pipeline->tess_tcs.cs_data);
      pvr_pipeline_destroy_shader_data(&gfx_pipeline->tess_vs.cs_data);
   }

   pvr_pipeline_finish(device, &gfx_pipeline->base);

   pvr_pipeline_destroy_shader_data(&gfx_pipeline->vs_data);
   pvr_pipeline_destroy_shader_data(&gfx_pipeline->fs_data);

   vk_free2(&device->vk.alloc, allocator, gfx_pipeline->vs_stats);
   vk_free2(&device->vk.alloc, allocator, gfx_pipeline->gs_stats);
   vk_free2(&device->vk.alloc, allocator, gfx_pipeline->fs_stats);

   ralloc_free((void *)gfx_pipeline->vs_nir_str);
   ralloc_free((void *)gfx_pipeline->gs_nir_str);
   ralloc_free((void *)gfx_pipeline->fs_nir_str);

   vk_free2(&device->vk.alloc, allocator, gfx_pipeline);
}

/* What a vertex or geometry shader's pipeline needs besides its pco data,
 * kept with it in pipeline caches: what transform feedback captures,
 * xfb_info_size bytes of nir_xfb_info after the struct, which the pco data
 * only points to.
 */
struct pvr_vs_shader_extra {
   uint32_t xfb_info_size;
};

static nir_xfb_info *
pvr_vs_shader_extra_xfb_info(const struct pvr_vs_shader_extra *extra)
{
   return extra->xfb_info_size ? (nir_xfb_info *)(extra + 1) : NULL;
}

/* What a fragment shader's pipeline needs of its NIR, kept with it in pipeline
 * caches: the inputs it reads, and the interpolation of the first input
 * variable at each location.
 */
/* Whether a fragment shader reads gl_PrimitiveID, which the hardware gives it
 * from none of its own: iterating the primitive ID without a geometry shader
 * gave every primitive the same.
 */
static bool pvr_fs_reads_prim_id(const nir_shader *fs)
{
   if (!fs)
      return false;

   nir_foreach_variable_with_modes (var,
                                    fs,
                                    nir_var_shader_in | nir_var_system_value) {
      if ((var->data.mode == nir_var_shader_in &&
           var->data.location == VARYING_SLOT_PRIMITIVE_ID) ||
          (var->data.mode == nir_var_system_value &&
           var->data.location == SYSTEM_VALUE_PRIMITIVE_ID)) {
         return true;
      }
   }

   return (fs->info.inputs_read & VARYING_BIT_PRIMITIVE_ID) ||
          BITSET_TEST(fs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
}

/* Whether such a fragment shader gets a geometry shader that passes the
 * primitive ID on. With tessellation the evaluation shader passes its own,
 * the patch's, instead.
 */
static bool
pvr_needs_prim_id_gs(const struct pvr_graphics_pipeline *gfx_pipeline,
                     const nir_shader *fs)
{
   return gfx_pipeline->stage_indices[MESA_SHADER_GEOMETRY] == ~0 &&
          gfx_pipeline->stage_indices[MESA_SHADER_TESS_CTRL] == ~0 &&
          pvr_fs_reads_prim_id(fs);
}

/* The evaluation shader writes the primitive ID, the patch's, for a fragment
 * shader that reads it after tessellation without a geometry shader.
 */
static void pvr_nir_tes_write_prim_id(nir_shader *tes)
{
   nir_variable *out = nir_variable_create(tes,
                                           nir_var_shader_out,
                                           glsl_int_type(),
                                           "primitive_id");
   out->data.location = VARYING_SLOT_PRIMITIVE_ID;
   out->data.interpolation = INTERP_MODE_FLAT;

   nir_function_impl *impl = nir_shader_get_entrypoint(tes);
   nir_builder b = nir_builder_at(nir_after_block(nir_impl_last_block(impl)));
   nir_store_var(&b, out, nir_load_primitive_id(&b), 0x1);
   nir_progress(true, impl, nir_metadata_control_flow);
   nir_shader_gather_info(tes, impl);
}

static enum mesa_prim pvr_prim_id_gs_primitive(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return MESA_PRIM_POINTS;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return MESA_PRIM_LINES;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return MESA_PRIM_LINES_ADJACENCY;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      return MESA_PRIM_TRIANGLES_ADJACENCY;
   default:
      return MESA_PRIM_TRIANGLES;
   }
}

/* The added geometry shader reads gl_PrimitiveIDIn as an input, which the
 * hardware gives it in a vertex input register instead.
 */
static bool pvr_nir_prim_id_input_to_sysval(nir_builder *b,
                                            nir_intrinsic_instr *intr,
                                            void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;

   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_in ||
       var->data.location != VARYING_SLOT_PRIMITIVE_ID) {
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_primitive_id(b));

   return true;
}

static enum mesa_prim pvr_prim_id_gs_output(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_LINES_ADJACENCY:
      return MESA_PRIM_LINES;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
      return MESA_PRIM_TRIANGLES;
   default:
      return prim;
   }
}

struct pvr_fs_shader_extra {
   uint64_t inputs_read;
   uint64_t has_input;
   uint8_t interp[64];
};

static void pvr_fs_shader_extra_init(struct pvr_fs_shader_extra *extra,
                                     nir_shader *nir)
{
   memset(extra, 0, sizeof(*extra));
   extra->inputs_read = nir->info.inputs_read;

   nir_foreach_shader_in_variable (var, nir) {
      const unsigned location = var->data.location;

      if (location >= ARRAY_SIZE(extra->interp) ||
          (extra->has_input & BITFIELD64_BIT(location))) {
         continue;
      }

      extra->has_input |= BITFIELD64_BIT(location);
      extra->interp[location] = var->data.interpolation;
   }
}

static void pvr_vertex_state_save(struct pvr_graphics_pipeline *gfx_pipeline,
                                  const struct pvr_shader *vs)
{
   struct pvr_vertex_shader_state *vertex_state =
      &gfx_pipeline->shader_state.vertex;

   gfx_pipeline->vs_data = vs->data;

   /* This ends up unused since we'll use the temp_usage for the PDS program we
    * end up selecting, and the descriptor PDS program doesn't use any temps.
    * Let's set it to ~0 in case it ever gets used.
    */
   vertex_state->stage_state.pds_temps_count = ~0;
}

static void
pvr_fragment_state_save(struct pvr_fragment_shader_state *fragment_state,
                        pco_data *fs_data,
                        const pco_data *shader_data)
{
   *fs_data = *shader_data;

   /* The ISP shades an opaque object only where no later object covers it,
    * but a shader with side effects has to run for every fragment that passes
    * the tests; without early fragment tests it has depth feedback.
    */
   if (shader_data->fs.uses.depth_feedback)
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_DEPTH_FEEDBACK;
   else if (shader_data->fs.uses.discard)
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_PUNCH_THROUGH;
   else if (shader_data->fs.uses.fbfetch ||
            shader_data->fs.uses.unwritten_outputs ||
            shader_data->common.uses.side_effects)
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_TRANSLUCENT;
   else
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_OPAQUE;

   /* We can't initialize it yet since we still need to generate the PDS
    * programs so set it to `~0` to make sure that we set this up later on.
    */
   fragment_state->stage_state.pds_temps_count = ~0;
}

static void pvr_graphics_pipeline_setup_vertex_dma(
   struct pvr_graphics_pipeline *gfx_pipeline,
   const VkPipelineVertexInputStateCreateInfo *const vertex_input_state,
   const struct vk_vertex_input_state *vi,
   struct pvr_pds_vertex_dma *const dma_descriptions,
   uint32_t *const dma_count)
{
   pco_vs_data *vs_data = &gfx_pipeline->vs_data.vs;

   const VkVertexInputBindingDescription
      *sorted_bindings[PVR_MAX_VERTEX_INPUT_BINDINGS] = { 0 };

   /* Vertex attributes map to the `layout(location = x)` annotation in the
    * shader where `x` is the attribute's location.
    * Vertex bindings have NO relation to the shader. They have nothing to do
    * with the `layout(set = x, binding = y)` notation. They instead indicate
    * where the data for a collection of vertex attributes comes from. The
    * application binds a VkBuffer with vkCmdBindVertexBuffers() to a specific
    * binding number and based on that we'll know which buffer to DMA the data
    * from, to fill in the collection of vertex attributes.
    */

   for (uint32_t i = 0; i < vertex_input_state->vertexBindingDescriptionCount;
        i++) {
      const VkVertexInputBindingDescription *binding_desc =
         &vertex_input_state->pVertexBindingDescriptions[i];

      sorted_bindings[binding_desc->binding] = binding_desc;
   }

   for (uint32_t i = 0; i < vertex_input_state->vertexAttributeDescriptionCount;
        i++) {
      const VkVertexInputAttributeDescription *attribute =
         &vertex_input_state->pVertexAttributeDescriptions[i];

      gl_vert_attrib location = attribute->location + VERT_ATTRIB_GENERIC0;
      const VkVertexInputBindingDescription *binding =
         sorted_bindings[attribute->binding];
      struct pvr_pds_vertex_dma *dma_desc = &dma_descriptions[*dma_count];
      const struct util_format_description *fmt_description =
         vk_format_description(attribute->format);

      const pco_range *attrib_range = &vs_data->attribs[location];

      /* Skip unused attributes. */
      if (!attrib_range->count)
         continue;

      /* DMA setup. */

      /* The PDS program sets up DDMADs to DMA attributes into vtxin regs.
       *
       * DDMAD -> Multiply, add, and DOUTD (i.e. DMA from that address).
       *          DMA source addr = src0 * src1 + src2
       *          DMA params = src3
       *
       * In the PDS program we setup src0 with the binding's stride and src1
       * with either the instance id or vertex id (both of which get filled by
       * the hardware). We setup src2 later on once we know which VkBuffer to
       * DMA the data from so it's saved for later when we patch the data
       * section.
       */

      /* TODO: Right now we're setting up a DMA per attribute. In a case where
       * there are multiple attributes packed into a single binding with
       * adjacent locations we'd still be DMAing them separately. This is not
       * great so the DMA setup should be smarter and could do with some
       * optimization.
       */

      *dma_desc = (struct pvr_pds_vertex_dma){ 0 };

      /* In relation to the Vulkan spec. 22.4. Vertex Input Address Calculation
       * this corresponds to `attribDesc.offset`.
       * The PDS program doesn't do anything with it but just save it in the
       * PDS program entry.
       */
      dma_desc->offset = attribute->offset;

      /* In relation to the Vulkan spec. 22.4. Vertex Input Address Calculation
       * this corresponds to `bindingDesc.stride`.
       * The PDS program will calculate the `effectiveVertexOffset` with this
       * and add it to the address provided in the patched data segment.
       */
      dma_desc->stride = binding->stride;

      dma_desc->flags = 0;
      if (binding->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
         dma_desc->flags |= PVR_PDS_VERTEX_DMA_FLAGS_INSTANCE_RATE;

      /* Size to DMA per vertex attribute. Used to setup src3 in the DDMAD. */
      dma_desc->size_in_dwords = attrib_range->count;

      /* Vtxin reg offset to start DMAing into. */
      dma_desc->destination = attrib_range->start;

      /* Will be used by the driver to figure out buffer address to patch in the
       * data section. I.e. which binding we should DMA from.
       */
      dma_desc->binding_index = attribute->binding;

      dma_desc->divisor = 1;
      if (binding->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
         dma_desc->divisor = vi->bindings[attribute->binding].divisor;

      /* Will be used to generate PDS code that takes care of robust buffer
       * access, and later on by the driver to write the correct robustness
       * buffer address to DMA the fallback values from.
       */
      dma_desc->robustness_buffer_offset =
         pvr_get_robustness_buffer_format_offset(attribute->format);

      /* Used by later on by the driver to figure out if the buffer is being
       * accessed out of bounds, for robust buffer access.
       */
      dma_desc->attrib_size_in_bytes = fmt_description->block.bits / 8;

      ++*dma_count;
   }
}

static void pvr_graphics_pipeline_setup_fragment_coeff_program(
   struct pvr_graphics_pipeline *gfx_pipeline,
   struct pvr_fragment_shader_state *fragment_state,
   pco_data *fs_shader_data,
   const struct pvr_fs_shader_extra *fs)
{
   struct pvr_pds_coeff_loading_program *frag_coeff_program =
      &fragment_state->pds_coeff_program;

   uint64_t varyings_used = fs->inputs_read & PVR_VARYINGS_MASK;
   /* The outputs of the last stage before the rasterizer. */
   pco_vs_data *vs_data = gfx_pipeline->has_gs ? &gfx_pipeline->gs_data.gs.vs
                                               : &gfx_pipeline->vs_data.vs;
   pco_fs_data *fs_data = &fs_shader_data->fs;

   unsigned fpu = 0;
   unsigned dest = 0;

   if (fs_data->uses.z) {
      pvr_csb_pack (&frag_coeff_program->FPU_iterators[fpu],
                    PDSINST_DOUT_FIELDS_DOUTI_SRC,
                    douti_src) {
         /* TODO: define instead of sizeof(uint16_t). */
         douti_src.f32_offset = fs_data->uses.w ? 1 * sizeof(uint16_t) : 0;
         douti_src.f16_offset = douti_src.f32_offset;
         douti_src.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_GOURUAD;
         douti_src.size = ROGUE_PDSINST_DOUTI_SIZE_1D;
      }

      frag_coeff_program->z_iterator = fpu;
      frag_coeff_program->destination[fpu++] = dest++;
   } else {
      frag_coeff_program->z_iterator = ~0u;
   }

   if (fs_data->uses.w) {
      pvr_csb_pack (&frag_coeff_program->FPU_iterators[fpu],
                    PDSINST_DOUT_FIELDS_DOUTI_SRC,
                    douti_src) {
         douti_src.f32_offset = 0;
         douti_src.f16_offset = douti_src.f32_offset;
         douti_src.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_GOURUAD;
         douti_src.size = ROGUE_PDSINST_DOUTI_SIZE_1D;
      }

      frag_coeff_program->destination[fpu++] = dest++;
   }

   if (fs_data->uses.pntc) {
      pvr_csb_pack (&frag_coeff_program->FPU_iterators[fpu],
                    PDSINST_DOUT_FIELDS_DOUTI_SRC,
                    douti_src) {
         douti_src.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_GOURUAD;
         douti_src.size = ROGUE_PDSINST_DOUTI_SIZE_2D;
         douti_src.pointsprite = true;
      }

      frag_coeff_program->destination[fpu++] = dest;
      dest += 2;
   }

   /* A vertex stage that writes no position draws nothing defined, as for
    * transform feedback with rasterizer discard: its outputs start at the
    * first register, and none of them is iterated.
    */
   if (!vs_data->varyings[VARYING_SLOT_POS].count)
      varyings_used = 0;

   u_foreach_bit64 (varying, varyings_used) {
      assert(fs->has_input & BITFIELD64_BIT(varying));

      pco_range *cf_range = &fs_data->varyings[varying];
      assert(cf_range->count > 0);
      assert(!(cf_range->start % ROGUE_USC_COEFFICIENT_SET_SIZE));
      assert(!(cf_range->count % ROGUE_USC_COEFFICIENT_SET_SIZE));

      pco_range *vtxout_range = &vs_data->varyings[varying];

      /* TODO: the primitive ID without a geometry shader: the coefficient
       * iteration of the primitive ID gave the same value for every primitive
       * with or without the VDM's generated IDs and the PPP's flag for them
       * (dEQP-VK.rasterization.culling.primitive_id).
       */
      if (varying == VARYING_SLOT_PRIMITIVE_ID && !vtxout_range->count)
         continue;

      assert(vtxout_range->count > 0);
      assert(vtxout_range->start >= 4);

      /* The vertex shader can write components of the slot that the
       * fragment shader does not read, for transform feedback to capture;
       * iterate only those the fragment shader has coefficients for.
       */
      unsigned count =
         MIN2(vtxout_range->count,
              cf_range->count / ROGUE_USC_COEFFICIENT_SET_SIZE);

      unsigned vtxout = vtxout_range->start;

      /* pos.x, pos.y unused. */
      vtxout -= 2;

      /* pos.z unused. */
      if (!fs_data->uses.z)
         vtxout -= 1;

      /* pos.w unused. */
      if (!fs_data->uses.w)
         vtxout -= 1;

      pvr_csb_pack (&frag_coeff_program->FPU_iterators[fpu],
                    PDSINST_DOUT_FIELDS_DOUTI_SRC,
                    douti_src) {
         /* TODO: define instead of sizeof(uint16_t). */
         douti_src.f32_offset = vtxout * sizeof(uint16_t);
         /* TODO: f16 support. */
         douti_src.f16 = false;
         douti_src.f16_offset = douti_src.f32_offset;

         switch (fs->interp[varying]) {
         case INTERP_MODE_SMOOTH:
            douti_src.perspective = true;
            FALLTHROUGH;

         case INTERP_MODE_NOPERSPECTIVE:
            douti_src.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_GOURUAD;
            break;

         case INTERP_MODE_FLAT:
            /* Shademodel will be set up later for flat. */
            BITSET_SET(frag_coeff_program->flat_iter_mask, fpu);
            break;

         default:
            UNREACHABLE("Unimplemented interpolation type.");
         }

         douti_src.size = ROGUE_PDSINST_DOUTI_SIZE_1D + count - 1;
      }

      frag_coeff_program->destination[fpu++] =
         cf_range->start / ROGUE_USC_COEFFICIENT_SET_SIZE;
   }

   frag_coeff_program->num_fpu_iterators = fpu;
}

static void set_var(pco_range *allocation_list,
                    unsigned to,
                    nir_variable *var,
                    unsigned dwords_each)
{
   unsigned slots = glsl_count_dword_slots(var->type, false);

   allocation_list[var->data.location] = (pco_range){
      .start = to,
      .count = slots * dwords_each,
   };
}

static void allocate_var(pco_range *allocation_list,
                         unsigned *counter,
                         nir_variable *var,
                         unsigned dwords_each)
{
   unsigned slots = glsl_count_dword_slots(var->type, false);

   allocation_list[var->data.location] = (pco_range){
      .start = *counter,
      .count = slots * dwords_each,
   };

   *counter += slots * dwords_each;
}

static void try_allocate_var(pco_range *allocation_list,
                             unsigned *counter,
                             nir_shader *nir,
                             uint64_t bitset,
                             nir_variable_mode mode,
                             int location,
                             unsigned dwords_each)
{
   if (!(bitset & BITFIELD64_BIT(location)))
      return;

   nir_variable *var = nir_find_variable_with_location(nir, mode, location);
   assert(var);

   allocate_var(allocation_list, counter, var, dwords_each);
}

static void allocate_val(pco_range *allocation_list,
                         unsigned *counter,
                         unsigned location,
                         unsigned dwords_each)
{
   allocation_list[location] = (pco_range){
      .start = *counter,
      .count = dwords_each,
   };

   *counter += dwords_each;
}

static void try_allocate_vars(pco_range *allocation_list,
                              unsigned *counter,
                              nir_shader *nir,
                              uint64_t *bitset,
                              nir_variable_mode mode,
                              bool any,
                              bool f16,
                              enum glsl_interp_mode interp_mode,
                              unsigned dwords_each)
{
   uint64_t skipped = 0;

   while (*bitset) {
      int location = u_bit_scan64(bitset);
      unsigned accum = 0;

      nir_foreach_variable_with_modes (var, nir, mode) {
         if (var->data.location != location)
            continue;

         if (!any && (glsl_type_is_16bit(
                         glsl_without_array_or_matrix(var->type)) != f16 ||
                      var->data.interpolation != interp_mode)) {
            skipped |= BITFIELD64_BIT(location);
            break;
         }

         accum += glsl_count_dword_slots(var->type, false);
      }

      if (skipped & BITFIELD64_BIT(location))
         continue;

      accum *= dwords_each;
      allocate_val(allocation_list, counter, location, accum);
   }

   *bitset |= skipped;
}

static void check_unused_sysvals(
   BITSET_WORD system_values_read[static BITSET_WORDS(SYSTEM_VALUE_MAX)])
{
#if MESA_DEBUG
   if (!__bitset_is_empty(system_values_read, BITSET_WORDS(SYSTEM_VALUE_MAX))) {
      gl_system_value sysval;
      BITSET_FOREACH_SET (sysval, system_values_read, SYSTEM_VALUE_MAX) {
         debug_printf("unhandled sysval: %s\n", gl_system_value_name(sysval));
      }
   }
#endif
}

static void pvr_alloc_vs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value sys_vals[] = {
      SYSTEM_VALUE_VERTEX_ID,     SYSTEM_VALUE_INSTANCE_ID,
      SYSTEM_VALUE_BASE_INSTANCE, SYSTEM_VALUE_BASE_VERTEX,
      SYSTEM_VALUE_DRAW_ID,       SYSTEM_VALUE_VIEW_INDEX,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, sys_vals[u])) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         allocate_val(data->common.sys_vals,
                      &data->common.vtxins,
                      sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, sys_vals[u]);
      }
   }

   check_unused_sysvals(system_values_read);
   assert(BITSET_IS_EMPTY(system_values_read));
}

static void pvr_init_vs_attribs(
   pco_data *data,
   const VkPipelineVertexInputStateCreateInfo *const vertex_input_state)
{
   for (unsigned u = 0; u < vertex_input_state->vertexAttributeDescriptionCount;
        ++u) {
      const VkVertexInputAttributeDescription *attrib =
         &vertex_input_state->pVertexAttributeDescriptions[u];

      gl_vert_attrib location = attrib->location + VERT_ATTRIB_GENERIC0;

      data->vs.attrib_formats[location] =
         vk_format_to_pipe_format(attrib->format);
   }
}

static void pvr_alloc_vs_attribs(pco_data *data, nir_shader *nir)
{
   nir_foreach_shader_in_variable (var, nir) {
      allocate_var(data->vs.attribs, &data->common.vtxins, var, 1);
   }
}

/* Keeps the vertex where the layer is the view's and moves it out of the
 * clip volume where it is not.
 */
static void pvr_nir_store_layer_position(nir_builder *b,
                                         nir_variable *pos,
                                         nir_variable *pos_tmp,
                                         nir_variable *layer_tmp,
                                         nir_def *view_index)
{
   nir_def *other = nir_ine(b, nir_load_var(b, layer_tmp), view_index);
   nir_def *outside = nir_imm_vec4(b, 2.0f, 2.0f, 2.0f, 1.0f);

   nir_store_var(b,
                 pos,
                 nir_bcsel(b, other, outside, nir_load_var(b, pos_tmp)),
                 0xf);
}

/* Without render target arrays a render of several layers is one render per
 * layer, each layer a view of the sub command. The last stage before the
 * rasterizer that writes gl_Layer runs in each of them: it keeps the vertices
 * of the view's layer, moves the others out of the clip volume and no longer
 * gives the vertex a render target index. A vertex shader does so at its
 * end, a geometry shader at each vertex it emits, with the view index the
 * vertex shader passes it in view_index_in; it gives the layer to the
 * fragment shader in layer_out where that reads it.
 */
static bool pvr_nir_layer_per_view(nir_shader *nir,
                                   nir_variable *view_index_in,
                                   nir_variable *layer_out)
{
   nir_variable *layer =
      nir_find_variable_with_location(nir, nir_var_shader_out,
                                      VARYING_SLOT_LAYER);
   nir_variable *pos =
      nir_find_variable_with_location(nir, nir_var_shader_out,
                                      VARYING_SLOT_POS);

   if (!layer)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_variable *layer_tmp =
      nir_local_variable_create(impl, layer->type, "layer");
   nir_variable *pos_tmp =
      pos ? nir_local_variable_create(impl, pos->type, "position") : NULL;
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         nir_intrinsic_instr *intr;
         nir_variable *var, *tmp;

         if (instr->type != nir_instr_type_intrinsic)
            continue;

         intr = nir_instr_as_intrinsic(instr);
         if (pos && view_index_in &&
             (intr->intrinsic == nir_intrinsic_emit_vertex ||
              intr->intrinsic == nir_intrinsic_emit_vertex_with_counter)) {
            b.cursor = nir_before_instr(instr);
            pvr_nir_store_layer_position(
               &b,
               pos,
               pos_tmp,
               layer_tmp,
               nir_load_array_var_imm(&b, view_index_in, 0));
            if (layer_out)
               nir_store_var(&b, layer_out, nir_load_var(&b, layer_tmp), 0x1);
            continue;
         }

         if (intr->intrinsic != nir_intrinsic_store_deref &&
             intr->intrinsic != nir_intrinsic_load_deref) {
            continue;
         }

         var = nir_intrinsic_get_var(intr, 0);
         tmp = var == layer ? layer_tmp : var == pos ? pos_tmp : NULL;
         if (!tmp)
            continue;

         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         assert(deref->deref_type == nir_deref_type_var);

         b.cursor = nir_before_instr(instr);
         nir_src_rewrite(&intr->src[0], &nir_build_deref_var(&b, tmp)->def);
         nir_deref_instr_remove_if_unused(deref);
      }
   }

   if (!view_index_in) {
      b.cursor = nir_after_block(nir_impl_last_block(impl));
      if (pos) {
         pvr_nir_store_layer_position(&b,
                                      pos,
                                      pos_tmp,
                                      layer_tmp,
                                      nir_load_view_index(&b));
      }
      if (layer_out)
         nir_store_var(&b, layer_out, nir_load_var(&b, layer_tmp), 0x1);
   }

   exec_node_remove(&layer->node);
   nir_progress(true, impl, nir_metadata_none);
   nir_shader_gather_info(nir, impl);

   return true;
}

/* The vertex shader before a geometry shader that writes gl_Layer passes the
 * view index on in an output of its own.
 */
static nir_variable *pvr_nir_pass_view_index_to_gs(nir_shader *vs,
                                                   nir_shader *gs)
{
   gl_varying_slot slot = VARYING_SLOT_VAR0;

   if (!nir_find_variable_with_location(gs, nir_var_shader_out,
                                        VARYING_SLOT_LAYER)) {
      return NULL;
   }

   nir_foreach_shader_out_variable (var, vs)
      slot = MAX2(slot, var->data.location + 1);
   nir_foreach_shader_in_variable (var, gs)
      slot = MAX2(slot, var->data.location + 1);
   assert(slot < VARYING_SLOT_MAX);

   nir_variable *out = nir_variable_create(vs,
                                           nir_var_shader_out,
                                           glsl_uint_type(),
                                           "view_index");
   out->data.location = slot;
   out->data.interpolation = INTERP_MODE_FLAT;
   out->data.always_active_io = true;

   nir_function_impl *impl = nir_shader_get_entrypoint(vs);
   nir_builder b = nir_builder_at(nir_after_block(nir_impl_last_block(impl)));
   nir_store_var(&b, out, nir_load_view_index(&b), 0x1);
   nir_progress(true, impl, nir_metadata_control_flow);
   nir_shader_gather_info(vs, impl);

   nir_variable *in =
      nir_variable_create(gs,
                          nir_var_shader_in,
                          glsl_array_type(glsl_uint_type(),
                                          gs->info.gs.vertices_in,
                                          0),
                          "view_index");
   in->data.location = slot;
   in->data.interpolation = INTERP_MODE_FLAT;
   in->data.always_active_io = true;

   return in;
}

/* Whether a fragment shader reads the layer: gl_Layer, or the layer of the
 * input attachments it loads.
 */
static bool pvr_nir_fs_reads_layer(nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_load_layer_id:
            case nir_intrinsic_image_deref_input_attachment_load:
            case nir_intrinsic_image_deref_depth_input_attachment_load:
            case nir_intrinsic_image_deref_stencil_input_attachment_load:
               return true;
            default:
               break;
            }
         }
      }
   }

   return false;
}

/* The fragment shader of a stage that pvr_nir_layer_per_view() changed takes
 * gl_Layer from the view index, or from the layer the geometry shader passes
 * it in layer_in.
 */
static bool pvr_nir_fs_layer_per_view_instr(nir_builder *b,
                                            nir_intrinsic_instr *intr,
                                            void *data)
{
   nir_variable *layer_in = data;

   if (intr->intrinsic != nir_intrinsic_load_layer_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   layer_in ? nir_load_var(b, layer_in)
                            : nir_load_view_index(b));

   return true;
}

static bool pvr_nir_view_index_zero_instr(nir_builder *b,
                                          nir_intrinsic_instr *intr,
                                          UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_view_index)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_int(b, 0));

   return true;
}

/* Multiview takes neither geometry nor tessellation shaders
 * (multiviewGeometryShader, multiviewTessellationShader), so in a pipeline
 * with either the view index is 0 in every stage. The fragment shader would
 * otherwise read it from a varying of the vertex shader only.
 */
static bool pvr_nir_view_index_zero(nir_shader *nir)
{
   bool progress = nir_shader_intrinsics_pass(nir,
                                              pvr_nir_view_index_zero_instr,
                                              nir_metadata_control_flow,
                                              NULL);

   nir_foreach_variable_with_modes_safe (var, nir, nir_var_system_value) {
      if (var->data.location == SYSTEM_VALUE_VIEW_INDEX) {
         exec_node_remove(&var->node);
         progress = true;
      }
   }

   return progress;
}

/* A geometry shader can read an input that the stage before it does not
 * write, which is undefined, and has no place in the common store: such
 * reads are zeros.
 */
static bool pvr_nir_zero_unwritten_gs_inputs(nir_shader *gs,
                                             uint64_t producer_outputs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   bool progress = false;
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_deref)
            continue;

         nir_variable *var = nir_intrinsic_get_var(intr, 0);
         if (!var || var->data.mode != nir_var_shader_in ||
             var->data.location < 0 ||
             var->data.location >= VARYING_SLOT_MAX) {
            continue;
         }

         const struct glsl_type *type = glsl_type_is_array(var->type)
                                           ? glsl_get_array_element(var->type)
                                           : var->type;
         const unsigned slots = glsl_count_attribute_slots(type, false);
         const uint64_t mask =
            BITFIELD64_RANGE(var->data.location, MAX2(slots, 1));
         if (producer_outputs & mask)
            continue;

         b.cursor = nir_before_instr(instr);
         nir_def_replace(&intr->def,
                         nir_imm_zero(&b,
                                      intr->def.num_components,
                                      intr->def.bit_size));
         progress = true;
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* A geometry shader that writes no output at all still emits primitives
 * (the primitives generated query counts them), but the hardware seems to make
 * no vertex of an emit before which nothing was written: such a shader writes
 * a position, undefined for it anyway, for each vertex.
 */
static bool pvr_nir_gs_write_position(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_variable *pos;
   nir_builder b;

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_deref &&
             nir_deref_mode_is(nir_src_as_deref(intr->src[0]),
                               nir_var_shader_out)) {
            return false;
         }
      }
   }

   pos = nir_get_variable_with_location(nir,
                                        nir_var_shader_out,
                                        VARYING_SLOT_POS,
                                        glsl_vec4_type());
   b = nir_builder_create(impl);

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_emit_vertex) {
            continue;
         }

         b.cursor = nir_before_instr(instr);
         nir_store_var(&b, pos, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);
      }
   }

   nir->info.outputs_written |= VARYING_BIT_POS;

   return nir_progress(true, impl, nir_metadata_control_flow);
}

/* The rasterizer takes the point size from the vertex only for points:
 * otherwise it only takes a dword of the vertex, unless transform feedback
 * captures it.
 */
static bool pvr_nir_remove_point_size(nir_shader *nir)
{
   nir_variable *psiz =
      nir_find_variable_with_location(nir, nir_var_shader_out,
                                      VARYING_SLOT_PSIZ);

   if (!psiz)
      return false;

   if (nir->xfb_info) {
      for (unsigned o = 0; o < nir->xfb_info->output_count; ++o) {
         if (nir->xfb_info->outputs[o].location == VARYING_SLOT_PSIZ)
            return false;
      }
   }

   psiz->data.mode = nir_var_shader_temp;
   nir->info.outputs_written &= ~VARYING_BIT_PSIZ;
   nir_fixup_deref_modes(nir);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_shader_temp, NULL);

   return true;
}

static void pvr_alloc_vs_varyings(pco_vs_data *vs, nir_shader *nir)
{
   uint64_t vars_mask = nir->info.outputs_written & PVR_VARYINGS_MASK;

   /* Varying ordering is specific. */
   try_allocate_var(vs->varyings,
                    &vs->vtxouts,
                    nir,
                    nir->info.outputs_written,
                    nir_var_shader_out,
                    VARYING_SLOT_POS,
                    1);

   /* Save varying counts. */
   nir_foreach_variable_with_modes (var, nir, nir_var_shader_out) {
      if (!pvr_is_varying(var->data.location))
         continue;

      if (var->data.location == VARYING_SLOT_PRIMITIVE_ID)
         var->data.interpolation = INTERP_MODE_FLAT;

      /* TODO: f16 support. */
      bool f16 = glsl_type_is_16bit(glsl_without_array_or_matrix(var->type));
      assert(!f16);
      unsigned components = glsl_get_components(var->type);

      switch (var->data.interpolation) {
      case INTERP_MODE_NONE:
         /* pco_rev_link_nir didn't run, probably xfb; override here. */
         var->data.interpolation = INTERP_MODE_SMOOTH;
         FALLTHROUGH;

      case INTERP_MODE_SMOOTH:
         if (f16)
            vs->f16_smooth += components;
         else
            vs->f32_smooth += components;

         break;

      case INTERP_MODE_FLAT:
         if (f16)
            vs->f16_flat += components;
         else
            vs->f32_flat += components;

         break;

      case INTERP_MODE_NOPERSPECTIVE:
         if (f16)
            vs->f16_npc += components;
         else
            vs->f32_npc += components;

         break;

      default:
         UNREACHABLE("");
      }
   }

   for (unsigned f16 = 0; f16 <= 1; ++f16) {
      for (enum glsl_interp_mode interp_mode = INTERP_MODE_SMOOTH;
           interp_mode <= INTERP_MODE_NOPERSPECTIVE;
           ++interp_mode) {
         try_allocate_vars(vs->varyings,
                           &vs->vtxouts,
                           nir,
                           &vars_mask,
                           nir_var_shader_out,
                           false,
                           f16,
                           interp_mode,
                           1);
      }
   }

   assert(!vars_mask);

   const gl_varying_slot last_slots[] = {
      VARYING_SLOT_PSIZ,       VARYING_SLOT_VIEWPORT,   VARYING_SLOT_LAYER,
      VARYING_SLOT_CLIP_DIST0, VARYING_SLOT_CLIP_DIST1,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(last_slots); ++u) {
      try_allocate_var(vs->varyings,
                       &vs->vtxouts,
                       nir,
                       nir->info.outputs_written,
                       nir_var_shader_out,
                       last_slots[u],
                       1);
   }

   /* A shader that writes nothing, before a geometry shader that makes all
    * the geometry or in a draw that only stores, still has a vertex of a
    * dword: the geometry shader's PDS program and the vertex state take a
    * size of at least one.
    */
   if (!vs->vtxouts)
      vs->vtxouts = 1;
}

static void pvr_alloc_fs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value sys_vals[] = {
      SYSTEM_VALUE_FRONT_FACE,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, sys_vals[u])) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         allocate_val(data->common.sys_vals,
                      &data->common.shareds,
                      sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, sys_vals[u]);
      }
   }

   /* Clear built-in sysvals. */
   gl_system_value builtin_sys_vals[] = {
      SYSTEM_VALUE_SAMPLE_ID,
      SYSTEM_VALUE_LAYER_ID,
      SYSTEM_VALUE_SAMPLE_POS,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_COORD,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_COORD,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE,
      SYSTEM_VALUE_BARYCENTRIC_PULL_MODEL,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(builtin_sys_vals); ++u)
      BITSET_CLEAR(system_values_read, builtin_sys_vals[u]);

   check_unused_sysvals(system_values_read);
   assert(BITSET_IS_EMPTY(system_values_read));

   data->fs.meta = (pco_range){
      .start = data->common.shareds,
      .count = 1,
   };

   ++data->common.shareds;
}

static void pvr_alloc_fs_varyings(pco_data *data, nir_shader *nir)
{
   uint64_t vars_mask = nir->info.inputs_read & PVR_VARYINGS_MASK;

   assert(!data->common.coeffs);

   /* Save the z/w locations. */
   unsigned zw_count = !!data->fs.uses.z + !!data->fs.uses.w;
   allocate_val(data->fs.varyings,
                &data->common.coeffs,
                VARYING_SLOT_POS,
                zw_count * ROGUE_USC_COEFFICIENT_SET_SIZE);

   /* If point coords are used, they come after z/w (if present). */
   nir_variable *var = nir_find_variable_with_location(nir,
                                                       nir_var_shader_in,
                                                       VARYING_SLOT_PNTC);
   if (var) {
      assert(!var->data.location_frac);
      unsigned count = glsl_get_components(var->type);
      assert(count == 2);

      allocate_var(data->fs.varyings,
                   &data->common.coeffs,
                   var,
                   ROGUE_USC_COEFFICIENT_SET_SIZE);

      data->fs.uses.pntc = true;
   }

   /* Allocate the rest of the input varyings. */
   try_allocate_vars(data->fs.varyings,
                     &data->common.coeffs,
                     nir,
                     &vars_mask,
                     nir_var_shader_in,
                     true,
                     false,
                     0,
                     ROGUE_USC_COEFFICIENT_SET_SIZE);
}

static void
pvr_init_fs_outputs(pco_data *data,
                    const struct pvr_render_pass *pass,
                    const struct pvr_render_subpass *const subpass,
                    const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   unsigned u;
   pco_fs_data *fs = &data->fs;

   for (u = 0; u < subpass->color_count; ++u) {
      unsigned idx = subpass->color_attachments[u];
      const struct usc_mrt_resource *mrt_resource;
      bool tile_buffer;

      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      VkFormat vk_format = pass->attachments[idx].vk_format;
      fs->output_formats[location] = vk_format_to_pipe_format(vk_format);

      mrt_resource = &hw_subpass->setup.mrt_resources[u];
      tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->output_tile_buffers |= BITFIELD_BIT(u);
      }
   }

   fs->z_replicate = ~0u;
   if (hw_subpass->z_replicate >= 0) {
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[u];
      bool tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      fs->output_formats[location] = PIPE_FORMAT_R32_FLOAT;
      fs->z_replicate = location;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->output_tile_buffers |= BITFIELD_BIT(u);
      }
   }
}

static void
pvr_init_fs_outputs_mrt(pco_data *data,
                        const struct vk_render_pass_state *rp,
                        const struct vk_color_attachment_location_state *cal,
                        const struct usc_mrt_setup *setup)
{
   unsigned u;
   pco_fs_data *fs = &data->fs;

   if (!vk_render_pass_state_has_attachment_info(rp))
      goto early_exit;

   for (u = 0; u < PVR_MAX_COLOR_ATTACHMENTS; u++) {
      if (!(rp->attachments & MESA_VK_RP_ATTACHMENT_COLOR_BIT(u)))
         continue;

      /* Outputs at locations no attachment maps are dropped, and an
       * attachment mapped to none keeps its contents, which an opaque
       * object would not.
       */
      unsigned loc = cal ? cal->color_map[u] : u;
      if (loc == MESA_VK_ATTACHMENT_UNUSED) {
         fs->uses.unwritten_outputs = true;
         continue;
      }

      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[u];
      bool tile_buffer;

      gl_frag_result location = FRAG_RESULT_DATA0 + loc;
      VkFormat vk_format = rp->color_attachment_formats[u];
      fs->output_formats[location] = vk_format_to_pipe_format(vk_format);

      tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->output_tile_buffers |= BITFIELD_BIT(loc);
      }
   }

early_exit:
   fs->z_replicate = ~0u;
}

static void
pvr_setup_fs_outputs(pco_data *data,
                     nir_shader *nir,
                     const struct pvr_render_subpass *const subpass,
                     const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   uint64_t outputs_written = nir->info.outputs_written;
   pco_fs_data *fs = &data->fs;

   unsigned u;
   for (u = 0; u < subpass->color_count; ++u) {
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      unsigned idx = subpass->color_attachments[u];
      const struct usc_mrt_resource *mrt_resource;
      bool tile_buffer;
      nir_variable *var;

      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      var = nir_find_variable_with_location(nir, nir_var_shader_out, location);
      if (!var)
         continue;

      mrt_resource = &hw_subpass->setup.mrt_resources[u];
      tile_buffer = fs->output_tile_buffers & BITFIELD_BIT(u);

      set_var(fs->outputs,
              tile_buffer ? mrt_resource->mem.tile_buffer
                          : mrt_resource->reg.output_reg,
              var,
              DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)));

      if (tile_buffer)
         fs->outputs[location].offset = mrt_resource->mem.offset_dw;

      outputs_written &= ~BITFIELD64_BIT(location);
   }

   if (hw_subpass->z_replicate >= 0) {
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[hw_subpass->z_replicate];
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      nir_variable *var =
         nir_find_variable_with_location(nir, nir_var_shader_out, location);
      if (var) {
         bool tile_buffer = fs->output_tile_buffers & BITFIELD_BIT(u);

         set_var(fs->outputs,
                 tile_buffer ? mrt_resource->mem.tile_buffer
                             : mrt_resource->reg.output_reg,
                 var,
                 DIV_ROUND_UP(mrt_resource->intermediate_size,
                              sizeof(uint32_t)));

         if (tile_buffer)
            fs->outputs[location].offset = mrt_resource->mem.offset_dw;

         outputs_written &= ~BITFIELD64_BIT(location);
      }
   }

   assert(!outputs_written);
}

static void
pvr_setup_fs_outputs_mrt(pco_data *data,
                         nir_shader *nir,
                         const struct vk_color_attachment_location_state *cal,
                         const struct usc_mrt_setup *setup)
{
   uint64_t outputs_written = nir->info.outputs_written;
   pco_fs_data *fs = &data->fs;

   unsigned u;
   for (u = 0; u < setup->num_render_targets; u++) {
      unsigned loc = cal ? cal->color_map[u] : u;
      if (loc == MESA_VK_ATTACHMENT_UNUSED)
         continue;

      gl_frag_result location = FRAG_RESULT_DATA0 + loc;
      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[u];
      bool tile_buffer;
      nir_variable *var;

      var = nir_find_variable_with_location(nir, nir_var_shader_out, location);
      if (!var)
         continue;

      tile_buffer = fs->output_tile_buffers & BITFIELD_BIT(loc);

      set_var(fs->outputs,
              tile_buffer ? mrt_resource->mem.tile_buffer
                          : mrt_resource->reg.output_reg,
              var,
              DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)));

      if (tile_buffer)
         fs->outputs[location].offset = mrt_resource->mem.offset_dw;

      outputs_written &= ~BITFIELD64_BIT(location);
   }

   assert(!outputs_written);
}

static void pvr_init_fs_input_attachments(
   pco_data *data,
   const struct pvr_render_pass *pass,
   const struct pvr_render_subpass *const subpass,
   const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   pco_fs_data *fs = &data->fs;
   for (unsigned u = 0; u < subpass->input_count; ++u) {
      unsigned idx = subpass->input_attachments[u].attachment_idx;
      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      bool onchip = hw_subpass->input_access[u].type !=
                    PVR_RENDERPASS_HWSETUP_INPUT_ACCESS_OFFCHIP;
      if (!onchip)
         continue;

      VkFormat vk_format = pass->attachments[idx].vk_format;
      bool has_stencil = vk_format_has_stencil(vk_format);
      if (hw_subpass->input_access[u].type ==
          PVR_RENDERPASS_HWSETUP_INPUT_ACCESS_ONCHIP_ZREPLICATE) {
         vk_format = VK_FORMAT_R32_SFLOAT;
      }

      fs->ia_formats[u] = vk_format_to_pipe_format(vk_format);
      assert(fs->ia_formats[u] != PIPE_FORMAT_NONE);
      if (has_stencil)
         fs->ia_has_stencil |= BITFIELD_BIT(u);

      unsigned mrt_idx = hw_subpass->input_access[u].on_chip_rt;
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[mrt_idx];

      bool tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->ia_tile_buffers |= BITFIELD_BIT(u);
      }
   }
}

/* The input attachment index of colour attachment a, or past the on-chip
 * mappings where it has none.
 */
static unsigned
pvr_ia_index(const struct vk_input_attachment_location_state *ial, unsigned a)
{
   return ial ? ial->color_map[a] : a;
}

static void pvr_init_fs_input_attachments_mrt(
   pco_data *data,
   const struct vk_render_pass_state *rp,
   const struct vk_input_attachment_location_state *ial,
   const struct usc_mrt_setup *setup)
{
   pco_fs_data *fs = &data->fs;

   /* The attachments read are those the render writes. Depth and stencil,
    * and colour attachments mapped past the on-chip mappings, are read from
    * memory.
    */
   fs->local_read = true;

   for (unsigned u = 0; u < rp->color_attachment_count; u++) {
      VkFormat vk_format = rp->color_attachment_formats[u];
      bool has_stencil = vk_format_has_stencil(vk_format);
      unsigned ia = pvr_ia_index(ial, u);

      if (vk_format == VK_FORMAT_UNDEFINED || ia >= ARRAY_SIZE(fs->ia_formats))
         continue;

      fs->ia_formats[ia] = vk_format_to_pipe_format(vk_format);
      assert(fs->ia_formats[ia] != PIPE_FORMAT_NONE);
      if (has_stencil)
         fs->ia_has_stencil |= BITFIELD_BIT(ia);

      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[u];
      bool tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->ia_tile_buffers |= BITFIELD_BIT(ia);
      }
   }
}

static void
pvr_init_fs_blend(pco_data *data,
                  const struct vk_color_blend_state *cb,
                  const struct vk_color_attachment_location_state *cal)
{
   nir_lower_blend_options *blend_opts = &data->fs.blend_opts;
   if (!cb)
      return;

   blend_opts->scalar_blend_const = true;
   blend_opts->logicop_enable = cb->logic_op_enable;
   blend_opts->logicop_func = vk_logic_op_to_pipe(cb->logic_op);

   /* The blend state is the attachment's, applied to the output mapped to
    * it.
    */
   unsigned count = cb->attachment_count;
   for (unsigned a = 0; a < count; ++a) {
      const struct vk_color_blend_attachment_state *rt = &cb->attachments[a];
      unsigned u = cal ? cal->color_map[a] : a;
      if (u == MESA_VK_ATTACHMENT_UNUSED)
         continue;

      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      blend_opts->rt[u].format = data->fs.output_formats[location];

      if (cb->logic_op_enable) {
         /* No blending, but we get the colour mask below */
      } else if (rt->blend_enable && rt->color_blend_op >= VK_BLEND_OP_ZERO_EXT) {
         blend_opts->rt[u].advanced_blend = true;
         blend_opts->rt[u].blend_mode =
            vk_advanced_blend_op_to_pipe(rt->color_blend_op);
         blend_opts->rt[u].src_premultiplied = rt->src_premultiplied;
         blend_opts->rt[u].dst_premultiplied = rt->dst_premultiplied;
         blend_opts->rt[u].overlap = vk_blend_overlap_to_pipe(rt->blend_overlap);
      } else if (!rt->blend_enable) {
         const nir_lower_blend_channel replace = {
            .func = PIPE_BLEND_ADD,
            .src_factor = PIPE_BLENDFACTOR_ONE,
            .dst_factor = PIPE_BLENDFACTOR_ZERO,
         };

         blend_opts->rt[u].rgb = replace;
         blend_opts->rt[u].alpha = replace;
      } else {
         blend_opts->rt[u].rgb.func = vk_blend_op_to_pipe(rt->color_blend_op);
         blend_opts->rt[u].rgb.src_factor =
            vk_blend_factor_to_pipe(rt->src_color_blend_factor);
         blend_opts->rt[u].rgb.dst_factor =
            vk_blend_factor_to_pipe(rt->dst_color_blend_factor);

         blend_opts->rt[u].alpha.func = vk_blend_op_to_pipe(rt->alpha_blend_op);
         blend_opts->rt[u].alpha.src_factor =
            vk_blend_factor_to_pipe(rt->src_alpha_blend_factor);
         blend_opts->rt[u].alpha.dst_factor =
            vk_blend_factor_to_pipe(rt->dst_alpha_blend_factor);
      }

      blend_opts->rt[u].colormask = rt->write_mask;
   }
}

static void pvr_setup_fs_input_attachments(
   pco_data *data,
   nir_shader *nir,
   const struct pvr_render_subpass *const subpass,
   const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   pco_fs_data *fs = &data->fs;
   for (unsigned u = 0; u < subpass->input_count; ++u) {
      unsigned idx = subpass->input_attachments[u].attachment_idx;
      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      bool onchip = hw_subpass->input_access[u].type !=
                    PVR_RENDERPASS_HWSETUP_INPUT_ACCESS_OFFCHIP;
      if (!onchip)
         continue;

      unsigned mrt_idx = hw_subpass->input_access[u].on_chip_rt;
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[mrt_idx];

      bool tile_buffer = fs->ia_tile_buffers & BITFIELD_BIT(u);

      fs->ias_onchip[u] = (pco_range){
         .start = tile_buffer ? mrt_resource->mem.tile_buffer
                              : mrt_resource->reg.output_reg,
         .count =
            DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)),
      };

      if (tile_buffer)
         fs->ias_onchip[u].offset = mrt_resource->mem.offset_dw;
   }
}

static void pvr_setup_fs_input_attachments_mrt(
   pco_data *data,
   nir_shader *nir,
   const struct vk_input_attachment_location_state *ial,
   struct usc_mrt_setup *setup)
{
   pco_fs_data *fs = &data->fs;
   for (unsigned u = 0; u < setup->num_render_targets; ++u) {
      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[u];
      unsigned ia = pvr_ia_index(ial, u);

      if (ia >= ARRAY_SIZE(fs->ias_onchip))
         continue;

      bool tile_buffer = fs->ia_tile_buffers & BITFIELD_BIT(ia);

      fs->ias_onchip[ia] = (pco_range){
         .start = tile_buffer ? mrt_resource->mem.tile_buffer
                              : mrt_resource->reg.output_reg,
         .count =
            DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)),
      };

      if (tile_buffer)
         fs->ias_onchip[ia].offset = mrt_resource->mem.offset_dw;
   }
}

static void pvr_setup_fs_blend(pco_data *data)
{
   unsigned num_blend_consts = util_bitcount(data->fs.blend_consts_needed);
   if (!num_blend_consts)
      return;

   data->fs.blend_consts = (pco_range){
      .start = data->common.shareds,
      .count = num_blend_consts,
   };

   data->common.shareds += num_blend_consts;
}

static void pvr_init_fs_tile_buffers(pco_data *data)
{
   if (!data->fs.num_tile_buffers)
      return;

   unsigned tile_buffer_addr_dwords =
      data->fs.num_tile_buffers * (sizeof(uint64_t) / sizeof(uint32_t));

   data->fs.tile_buffers = (pco_range){
      .count = tile_buffer_addr_dwords,
      .stride = sizeof(uint64_t) / sizeof(uint32_t),
   };
}

/* In clip mode NO_FRONT_OR_REAR, which draws with depth clamping or without
 * depth clipping use, the hardware clamps the depth of each vertex to [0, 1]
 * and interpolates between the clamped values: that is wrong where a
 * primitive crosses the near or far plane, leaves out the viewport's depth
 * range and comes before the depth bias. The fragment shader gives the depth
 * then, as gl_FragCoord.z or as the depth it writes, clamped to the
 * viewport's depth range with depth clamping and to [0, 1] without; with
 * early fragment tests it cannot, and the hardware's clamping stays. Without
 * the depth test, the depth is not used.
 */
static bool
pvr_fs_depth_clamp_for(const struct vk_graphics_pipeline_state *state,
                       bool dynamic)
{
   const bool depth_clamp =
      (dynamic &&
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE)) ||
      (state->rs && state->rs->depth_clamp_enable &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE));
   const bool no_depth_clip =
      (dynamic &&
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE)) ||
      (state->rs &&
       state->rs->depth_clip_enable == VK_MESA_DEPTH_CLIP_ENABLE_FALSE &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE));

   if (!depth_clamp && !no_depth_clip)
      return false;

   if (state->rp && vk_render_pass_state_has_attachment_info(state->rp) &&
       !(state->rp->attachments & MESA_VK_RP_ATTACHMENT_DEPTH_BIT)) {
      return false;
   }

   return BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) ||
          !state->ds || state->ds->depth.test_enable;
}

static bool pvr_fs_depth_clamp(const struct vk_graphics_pipeline_state *state)
{
   return pvr_fs_depth_clamp_for(state, true);
}

/* Whether the fragment shader gives the depth only for the dynamic depth
 * clamp and clip enables: the plain variant leaves the depth to the hardware
 * then, for draws with depth clipping and without depth clamping.
 */
static bool
pvr_fs_dynamic_depth_clamp(const struct vk_graphics_pipeline_state *state)
{
   return pvr_fs_depth_clamp_for(state, true) &&
          !pvr_fs_depth_clamp_for(state, false);
}

static void pvr_setup_fs_depth_clamp(pco_data *data)
{
   if (!data->fs.depth_clamp || !data->fs.uses.depth_feedback)
      return;

   data->fs.depth_clamp_range = (pco_range){
      .start = data->common.shareds,
      .count = 2,
   };

   data->common.shareds += 2;
}

static void pvr_setup_fs_tile_buffers(pco_data *data)
{
   if (!data->fs.tile_buffers.count)
      return;

   data->fs.tile_buffers.start = data->common.shareds;
   data->common.shareds += data->fs.tile_buffers.count;
}

static void pvr_setup_fs_sample_locations(pco_data *data)
{
   if (!data->fs.uses.sample_locations)
      return;

   data->fs.sample_locations.start = data->common.shareds;
   data->fs.sample_locations.count = 4; /* TODO */
   data->common.shareds += data->fs.sample_locations.count;
}

static void pvr_alloc_cs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value vtxin_sys_vals[] = {
      SYSTEM_VALUE_LOCAL_INVOCATION_INDEX,
   };

   gl_system_value coeff_sys_vals[] = {
      SYSTEM_VALUE_WORKGROUP_ID,
      SYSTEM_VALUE_NUM_WORKGROUPS,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(vtxin_sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, vtxin_sys_vals[u])) {
         nir_intrinsic_op op =
            nir_intrinsic_from_system_value(vtxin_sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         allocate_val(data->common.sys_vals,
                      &data->common.vtxins,
                      vtxin_sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, vtxin_sys_vals[u]);
      }
   }

   for (unsigned u = 0; u < ARRAY_SIZE(coeff_sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, coeff_sys_vals[u])) {
         nir_intrinsic_op op =
            nir_intrinsic_from_system_value(coeff_sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         if (dwords > 1 && data->common.coeffs & 1)
            ++data->common.coeffs;

         allocate_val(data->common.sys_vals,
                      &data->common.coeffs,
                      coeff_sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, coeff_sys_vals[u]);
      }
   }

   check_unused_sysvals(system_values_read);
   assert(BITSET_IS_EMPTY(system_values_read));
}

static void pvr_alloc_cs_shmem(pco_data *data, nir_shader *nir)
{
   assert(!nir->info.cs.has_variable_shared_mem);

   data->cs.shmem.count = nir->info.shared_size;

   if (data->cs.global_shmem) {
      /* Reserve space for the shared memory buffer base address. */
      data->cs.shmem.start = data->common.shareds;
      data->common.shareds += 2;
   } else {
      /* Reserve space in coefficients for use as shared memory, which they
       * hold a dword a register of.
       */
      data->cs.shmem.count = DIV_ROUND_UP(data->cs.shmem.count, 4);
      data->cs.shmem.start = data->common.coeffs;
      data->common.coeffs += data->cs.shmem.count;
   }
}

static void pvr_init_descriptors(pco_data *data,
                                 nir_shader *nir,
                                 struct vk_pipeline_layout *layout)
{
   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[desc_set]);
      pco_descriptor_set_data *desc_set_data =
         &data->common.desc_sets[desc_set];

      /* If the descriptor set isn't for this stage, skip it. */
      if (!(pvr_shader_stage_bits(nir->info.stage, data) &
            set_layout->stage_flags)) {
         continue;
      }

      desc_set_data->binding_count = set_layout->binding_count;
      desc_set_data->bindings =
         rzalloc_array_size(NULL,
                            sizeof(*desc_set_data->bindings),
                            set_layout->binding_count);

      for (unsigned binding = 0; binding < set_layout->binding_count;
           ++binding) {
         const struct pvr_descriptor_set_layout_binding *layout_binding =
            &set_layout->bindings[binding];
         pco_binding_data *binding_data = &desc_set_data->bindings[binding];

         binding_data->is_img_smp = layout_binding->type ==
                                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

         switch (layout_binding->type) {
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         /* Read as an image, a mutable descriptor holds one of those. */
         case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
            binding_data->is_image = true;
            break;
         default:
            break;
         }

         binding_data->is_inline_ubo = layout_binding->type ==
                                       VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
      }
   }
}

static void pvr_setup_descriptors(pco_data *data,
                                  nir_shader *nir,
                                  struct vk_pipeline_layout *layout)
{
   const uint32_t stage_bits = pvr_shader_stage_bits(nir->info.stage, data);

   data->common.shareds = ALIGN_POT(data->common.shareds, 4);

   /* Allocate shareds for the descriptors. */
   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[desc_set]);
      const unsigned desc_set_size_dw = set_layout->size / sizeof(uint32_t);
      pco_descriptor_set_data *desc_set_data =
         &data->common.desc_sets[desc_set];
      pco_range *desc_set_range = &desc_set_data->range;

      assert(!(set_layout->size % sizeof(uint32_t)));

      /* If the descriptor set isn't for this stage or is unused, skip it. */
      if (!(stage_bits & set_layout->stage_flags)) {
         assert(!desc_set_data->used);
         continue;
      }

      if (!desc_set_data->used)
         continue;

      desc_set_range->start = data->common.shareds;
      desc_set_range->count = desc_set_size_dw;
      data->common.shareds += desc_set_size_dw;

      for (unsigned binding = 0; binding < set_layout->binding_count;
           ++binding) {
         const struct pvr_descriptor_set_layout_binding *layout_binding =
            &set_layout->bindings[binding];
         pco_binding_data *binding_data = &desc_set_data->bindings[binding];

         /* Skip dynamic buffer bindings. */
         if (layout_binding->offset == ~0)
            continue;

         binding_data->range = (pco_range){
            .start = desc_set_range->start +
                     (layout_binding->offset / sizeof(uint32_t)),
            .count =
               (layout_binding->stride * layout_binding->descriptor_count) /
               sizeof(uint32_t),
            .stride = layout_binding->stride / sizeof(uint32_t),
         };
      }
   }

   /* Allocate shareds for the dynamic descriptors. */
   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[desc_set]);
      const unsigned desc_set_dynamic_size_dw =
         (set_layout->dynamic_buffer_count *
          sizeof(struct pvr_buffer_descriptor)) /
         sizeof(uint32_t);
      pco_descriptor_set_data *desc_set_data =
         &data->common.desc_sets[desc_set];
      pco_range *desc_set_dynamic_range = &desc_set_data->dynamic_range;

      if (!desc_set_dynamic_size_dw)
         continue;

      /* If the descriptor set isn't for this stage or is unused, skip it. */
      if (!(stage_bits & set_layout->stage_flags)) {
         assert(!desc_set_data->used);
         continue;
      }

      if (!desc_set_data->used)
         continue;

      desc_set_dynamic_range->start = data->common.shareds;
      desc_set_dynamic_range->count = desc_set_dynamic_size_dw;
      data->common.shareds += desc_set_dynamic_size_dw;

      for (unsigned binding = 0; binding < set_layout->binding_count;
           ++binding) {
         const struct pvr_descriptor_set_layout_binding *layout_binding =
            &set_layout->bindings[binding];
         pco_binding_data *binding_data = &desc_set_data->bindings[binding];

         /* Skip non-dynamic bindings. */
         if (layout_binding->dynamic_buffer_idx == ~0)
            continue;

         binding_data->range = (pco_range){
            .start = desc_set_dynamic_range->start +
                     ((layout_binding->dynamic_buffer_idx *
                       sizeof(struct pvr_buffer_descriptor)) /
                      sizeof(uint32_t)),
            .count =
               (layout_binding->stride * layout_binding->descriptor_count) /
               sizeof(uint32_t),
            .stride = layout_binding->stride / sizeof(uint32_t),
         };
      }
   }

   if (data->common.push_consts.used > 0) {
      unsigned count = data->common.push_consts.used;

      if (count == ~0U) {
         count = 0;
         for (unsigned u = 0; u < layout->push_range_count; ++u) {
            VkPushConstantRange *range = &layout->push_ranges[u];
            if (!(mesa_to_vk_shader_stage(util_logbase2(stage_bits)) &
                  range->stageFlags)) {
               continue;
            }

            count = MAX2(count, range->offset + range->size);
         }

         assert(!(count % 4));
         count = count / 4;
      }

      data->common.push_consts.range = (pco_range){
         .start = data->common.shareds,
         .count = count,
      };

      data->common.shareds += count;
   }

   if (data->common.const_data.count > 0) {
      data->common.const_data.start = data->common.shareds;
      data->common.shareds += data->common.const_data.count;
   }

   for (unsigned u = 0; u < data->common.ubo_range_count; ++u) {
      pco_ubo_range *ubo_range = &data->common.ubo_ranges[u];

      ubo_range->range.start = data->common.shareds;
      data->common.shareds += ubo_range->range.count;
   }

   if (data->common.uses.point_sampler) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 4);
      data->common.point_sampler = (pco_range){
         .start = data->common.shareds,
         .count = PCO_POINT_SAMPLER_COUNT * ROGUE_NUM_TEXSTATE_DWORDS,
         .stride = ROGUE_NUM_TEXSTATE_DWORDS,
      };

      data->common.shareds += data->common.point_sampler.count;
   }

   if (data->common.uses.ia_sampler) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 4);
      data->common.ia_sampler = (pco_range){
         .start = data->common.shareds,
         .count = ROGUE_NUM_TEXSTATE_DWORDS,
      };

      data->common.shareds += ROGUE_NUM_TEXSTATE_DWORDS;
   }

   if (true || data->common.spilled_temps) {
      data->common.spill_info = (pco_range){
         .start = data->common.shareds,
         .count = 3,
      };

      data->common.shareds += 3;
   }

   if (data->common.scratch) {
      data->common.scratch_info = (pco_range){
         .start = data->common.shareds,
         .count = 3,
      };

      data->common.shareds += 3;
   }

   /* Shareds for the values that the preamble computes, among them sample
    * state words, which the texture unit reads from shareds aligned as those
    * of descriptors.
    */
   if (data->common.preamble.count) {
      data->common.shareds =
         ALIGN_POT(data->common.shareds, ROGUE_NUM_TEXSTATE_DWORDS);
      data->common.preamble.start = data->common.shareds;
      data->common.shareds += data->common.preamble.count;
   }
}

/* Whether the pipeline's fixed state has the fragment shader handle coverage:
 * alpha to coverage or the sample mask taking samples away from a fragment,
 * which the shader does with a discard that keeps the object from being
 * opaque, or more than one sample or sample shading, where it checks its
 * sample.
 */
static bool
pvr_fs_static_coverage(const struct vk_graphics_pipeline_state *state)
{
   const struct vk_multisample_state *ms = state->ms;

   if (!ms)
      return false;

   if (ms->sample_shading_enable)
      return true;

   if (!BITSET_TEST(state->dynamic,
                    MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) &&
       ms->alpha_to_coverage_enable) {
      return true;
   }

   /* A fragment writes the samples it covers by itself, so the check is only
    * for a sample mask that leaves some of them out. With the sample count
    * dynamic the plain variant's checks cover it.
    */
   if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK))
      return false;

   const uint32_t samples =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES)
         ? 1
         : ms->rasterization_samples;

   return (ms->sample_mask & BITFIELD_MASK(samples)) != BITFIELD_MASK(samples);
}

/* What a draw's dynamic state must be for the plain fragment shader: the
 * colour write enables and the coverage state left to dynamic state.
 */
static uint32_t
pvr_fs_plain_checks(const struct vk_graphics_pipeline_state *state)
{
   uint32_t checks = 0;

   if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES))
      checks |= PVR_FS_PLAIN_CHECK_CWE;

   if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE))
      checks |= PVR_FS_PLAIN_CHECK_A2C;

   if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK))
      checks |= PVR_FS_PLAIN_CHECK_SAMPLE_MASK;

   if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES))
      checks |= PVR_FS_PLAIN_CHECK_SAMPLES;

   if (pvr_fs_dynamic_depth_clamp(state))
      checks |= PVR_FS_PLAIN_CHECK_DEPTH_CLAMP;

   return checks;
}

static void
pvr_preprocess_shader_data(pco_data *data,
                           nir_shader *nir,
                           const void *pCreateInfo,
                           struct vk_pipeline_layout *layout,
                           const struct vk_graphics_pipeline_state *state,
                           struct usc_mrt_setup *mrt_setup)
{
   const VkGraphicsPipelineCreateInfo *pGraphicsCreateInfo = pCreateInfo;

   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX: {
      const VkPipelineVertexInputStateCreateInfo *const vertex_input_state =
         pGraphicsCreateInfo->pVertexInputState;

      pvr_init_vs_attribs(data, vertex_input_state);
      break;
   }

   case MESA_SHADER_FRAGMENT: {
      if (pGraphicsCreateInfo->renderPass) {
         VK_FROM_HANDLE(pvr_render_pass, pass, pGraphicsCreateInfo->renderPass);
         const struct pvr_render_subpass *const subpass =
            &pass->subpasses[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hw_map *subpass_map =
            &pass->hw_setup->subpass_map[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hwsetup_subpass *hw_subpass =
            &pass->hw_setup->renders[subpass_map->render]
                .subpasses[subpass_map->subpass];

         pvr_init_fs_outputs(data, pass, subpass, hw_subpass);
         pvr_init_fs_input_attachments(data, pass, subpass, hw_subpass);
      } else {
         pvr_init_fs_outputs_mrt(data, state->rp, state->cal, mrt_setup);
         pvr_init_fs_input_attachments_mrt(data,
                                           state->rp,
                                           state->ial,
                                           mrt_setup);
      }

      pvr_init_fs_blend(data,
                        state->cb,
                        pGraphicsCreateInfo->renderPass ? NULL : state->cal);
      pvr_init_fs_tile_buffers(data);

      data->fs.uses.alpha_to_coverage = false;
      if (state->ms)
         data->fs.uses.alpha_to_coverage = state->ms->alpha_to_coverage_enable;

      data->fs.depth_clamp = pvr_fs_depth_clamp(state);

      if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES) ||
          (state->cb && state->cb->color_write_enables !=
                           BITFIELD_MASK(MESA_VK_MAX_COLOR_ATTACHMENTS))) {
         data->fs.meta_present.color_write_enable = true;
      }

      if (state->ms)
         nir->info.fs.uses_sample_shading |= state->ms->sample_shading_enable;

      data->fs.meta_present.coverage =
         pvr_fs_static_coverage(state) ||
         (pvr_fs_plain_checks(state) &
          (PVR_FS_PLAIN_CHECK_A2C | PVR_FS_PLAIN_CHECK_SAMPLE_MASK |
           PVR_FS_PLAIN_CHECK_SAMPLES));

      data->fs.meta_present.alpha_to_one =
         state->ms &&
         (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE) ||
          state->ms->alpha_to_one_enable);

      data->fs.rasterization_samples = 1;
      if (state->ms) {
         data->fs.rasterization_samples =
            BITSET_TEST(state->dynamic,
                        MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES)
               ? 0
               : state->ms->rasterization_samples;
      }

      /* TODO: push consts, dynamic state, etc. */
      break;
   }

   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_COMPUTE: {
      break;
   }

   default:
      UNREACHABLE("");
   }

   pvr_init_descriptors(data, nir, layout);

   /* TODO: common things, like large constants being put into shareds. */
}

static void
pvr_postprocess_shader_data(pco_data *data,
                            nir_shader *nir,
                            const void *pCreateInfo,
                            struct vk_pipeline_layout *layout,
                            const struct vk_graphics_pipeline_state *state,
                            struct usc_mrt_setup *mrt_setup)
{
   const VkGraphicsPipelineCreateInfo *pGraphicsCreateInfo = pCreateInfo;

   if (data->common.uses.preamble) {
      data->common.preamble.start = data->common.shareds;
      data->common.shareds += data->common.preamble.count;
   }

   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX: {
      pvr_alloc_vs_sysvals(data, nir);
      pvr_alloc_vs_attribs(data, nir);
      pvr_alloc_vs_varyings(&data->vs, nir);
      break;
   }

   case MESA_SHADER_GEOMETRY: {
      /* Its outputs are laid out as a vertex shader's. */
      pvr_alloc_vs_varyings(&data->gs.vs, nir);
      data->common.vtxins =
         PCO_GS_VTXIN_VERTEX_OFFSETS + data->gs.vertices_in;
      break;
   }

   case MESA_SHADER_FRAGMENT: {
      pvr_alloc_fs_sysvals(data, nir);
      pvr_alloc_fs_varyings(data, nir);

      if (pGraphicsCreateInfo->renderPass) {
         VK_FROM_HANDLE(pvr_render_pass, pass, pGraphicsCreateInfo->renderPass);
         const struct pvr_render_subpass *const subpass =
            &pass->subpasses[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hw_map *subpass_map =
            &pass->hw_setup->subpass_map[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hwsetup_subpass *hw_subpass =
            &pass->hw_setup->renders[subpass_map->render]
                .subpasses[subpass_map->subpass];
         pvr_setup_fs_outputs(data, nir, subpass, hw_subpass);
         pvr_setup_fs_input_attachments(data, nir, subpass, hw_subpass);
      } else {
         pvr_setup_fs_outputs_mrt(data, nir, state->cal, mrt_setup);
         pvr_setup_fs_input_attachments_mrt(data, nir, state->ial, mrt_setup);
      }

      pvr_setup_fs_blend(data);
      pvr_setup_fs_depth_clamp(data);
      pvr_setup_fs_tile_buffers(data);
      pvr_setup_fs_sample_locations(data);

      /* TODO: push consts, blend consts, dynamic state, etc. */
      break;
   }

   case MESA_SHADER_COMPUTE: {
      pvr_alloc_cs_sysvals(data, nir);
      pvr_alloc_cs_shmem(data, nir);
      break;
   }

   default:
      UNREACHABLE("");
   }

   pvr_setup_descriptors(data, nir, layout);

   /* TODO: common things, like large constants being put into shareds. */
}

static void
pvr_early_init_shader_data(pco_data *data,
                           nir_shader *nir,
                           const void *pCreateInfo,
                           const VkPipelineShaderStageCreateInfo *stage_info,
                           struct pvr_device *const device)
{
   const VkGraphicsPipelineCreateInfo *pGraphicsCreateInfo = pCreateInfo;
   const VkBaseInStructure *create_info = pCreateInfo;
   struct vk_pipeline_robustness_state rs;

   vk_pipeline_robustness_state_fill(&device->vk.robustness_state,
                                     &rs,
                                     create_info->pNext,
                                     stage_info->pNext);

   /* Uniform and storage buffers share the checks, so either asks for them. */
   data->common.robust_buffer_access =
      rs.storage_buffers !=
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
      rs.uniform_buffers != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;

   data->common.robust_image_access =
      rs.images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;

   data->common.robust_image_access2 =
      rs.images == VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2_EXT;

   data->common.null_descriptor = device->vk.enabled_features.nullDescriptor;

   data->common.image_2d_view_of_3d =
      device->vk.enabled_features.image2DViewOf3D;

   data->common.sampler_2d_view_of_3d =
      device->vk.enabled_features.sampler2DViewOf3D;

   data->common.image_sliced_view_of_3d =
      device->vk.enabled_features.imageSlicedViewOf3D;

   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_TESS_CTRL:
   case MESA_SHADER_TESS_EVAL:
   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_FRAGMENT: {
      VK_FROM_HANDLE(pvr_render_pass, pass, pGraphicsCreateInfo->renderPass);
      if (pass) {
         data->common.multiview = pass->multiview_enabled;
      } else {
         const VkPipelineRenderingCreateInfo *ri =
            vk_find_struct_const(pGraphicsCreateInfo->pNext,
                                 PIPELINE_RENDERING_CREATE_INFO);
         if (ri)
            data->common.multiview = !!ri->viewMask;
         else
            data->common.multiview = false;
      }

      nir_foreach_variable_with_modes (var, nir, nir_var_system_value) {
         if (var->data.location == SYSTEM_VALUE_VIEW_INDEX) {
            data->common.multiview = true;
            break;
         }
      }

      break;
   }

   case MESA_SHADER_COMPUTE:
      break;

   default:
      UNREACHABLE("Unsupported stage.");
   }
}

/* Whether a sample may be through a combined image sampler: anything but two
 * derefs of variables of different bindings.
 */
static bool pvr_tex_may_be_combined(const nir_tex_instr *tex)
{
   const int t = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   const int s = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);

   if (t < 0 || s < 0)
      return true;

   const nir_variable *t_var =
      nir_deref_instr_get_variable(nir_src_as_deref(tex->src[t].src));
   const nir_variable *s_var =
      nir_deref_instr_get_variable(nir_src_as_deref(tex->src[s].src));

   return !t_var || !s_var ||
          (t_var->data.descriptor_set == s_var->data.descriptor_set &&
           t_var->data.binding == s_var->data.binding);
}

/* Whether a fragment shader samples what its border variant changes: 2D float
 * textures other than shadow ones, as pco's lower_tex() decides, through
 * combined image samplers (separate samplers and texel fetches are the same
 * in both), on cores whose texture states have no compressed bit of their own.
 */
static bool pvr_fs_may_need_border(const struct pvr_device_info *dev_info,
                                   const nir_shader *nir)
{
   if (PVR_HAS_FEATURE(dev_info, tpu_image_state_v2))
      return false;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;

            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_shadow ||
                nir_alu_type_get_base_type(tex->dest_type) != nir_type_float) {
               continue;
            }

            switch (tex->op) {
            case nir_texop_tex:
            case nir_texop_txb:
            case nir_texop_txl:
            case nir_texop_txd:
            case nir_texop_tg4:
               break;
            default:
               continue;
            }

            if (pvr_tex_may_be_combined(tex))
               return true;
         }
      }
   }

   return false;
}

static bool pvr_shader_same_code(const struct pvr_shader *a,
                                 const struct pvr_shader *b)
{
   return a->binary_size == b->binary_size &&
          a->const_data_size == b->const_data_size &&
          !memcmp(a->binary, b->binary, a->binary_size) &&
          !memcmp(a->const_data, b->const_data, a->const_data_size);
}

static void pvr_xfb_sort_outputs(const nir_xfb_info *const xfb_info,
                                 uint32_t *const indices)
{
   for (uint32_t i = 0; i < xfb_info->output_count; i++)
      indices[i] = i;

   for (uint32_t i = 1; i < xfb_info->output_count; i++) {
      const uint32_t key = indices[i];
      const nir_xfb_output_info *const key_out = &xfb_info->outputs[key];
      uint32_t j = i;

      while (j > 0) {
         const nir_xfb_output_info *const prev =
            &xfb_info->outputs[indices[j - 1]];

         if (prev->buffer < key_out->buffer ||
             (prev->buffer == key_out->buffer &&
              prev->offset <= key_out->offset)) {
            break;
         }

         indices[j] = indices[j - 1];
         j--;
      }

      indices[j] = key;
   }
}

static bool
pvr_xfb_output_is_contiguous(const nir_xfb_info *const xfb_info,
                             const struct pvr_xfb_varying *const run,
                             const nir_xfb_output_info *const output,
                             uint32_t out_reg_start)
{
   const uint32_t out_reg_count = util_bitcount(output->component_mask);

   /* Must target the same capture buffer. */
   if (run->xfb_buffer != output->buffer)
      return false;

   /* Must be the next vertex register. */
   if (run->register_start + run->register_count != out_reg_start)
      return false;

   /* Must be the next dword in the capture buffer. */
   if (run->xfb_offset + PVR_DW_TO_BYTES(run->register_count) != output->offset)
      return false;

   /* Must share the stride the varying was started with. */
   if (run->xfb_stride != xfb_info->buffers[run->xfb_buffer].stride)
      return false;

   /* The combined varying must still fit within the buffer stride. */
   if (run->register_count + out_reg_count > run->xfb_stride / sizeof(uint32_t))
      return false;

   return true;
}

static uint32_t pvr_xfb_build_varyings(const pco_vs_data *const out_data,
                                       const nir_xfb_info *const xfb_info,
                                       const uint32_t *const indices,
                                       struct pvr_xfb_varying *const varyings)
{
   const nir_xfb_output_info *const first = &xfb_info->outputs[indices[0]];
   const pco_range *const vs_varyings = out_data->varyings;
   struct pvr_xfb_varying run;
   uint32_t varying_count = 0;

   assert(first->location < ARRAY_SIZE(out_data->varyings));

   run = (struct pvr_xfb_varying){
      .register_start =
         vs_varyings[first->location].start + first->component_offset,
      .register_count = util_bitcount(first->component_mask),
      .xfb_buffer = first->buffer,
      .xfb_offset = first->offset,
      .xfb_stride = xfb_info->buffers[first->buffer].stride,
   };

   for (uint32_t i = 1; i < xfb_info->output_count; i++) {
      const nir_xfb_output_info *const out = &xfb_info->outputs[indices[i]];
      uint32_t out_reg_start;

      assert(out->location < ARRAY_SIZE(out_data->varyings));

      out_reg_start = vs_varyings[out->location].start + out->component_offset;

      if (pvr_xfb_output_is_contiguous(xfb_info, &run, out, out_reg_start)) {
         run.register_count += util_bitcount(out->component_mask);
         continue;
      }

      varyings[varying_count++] = run;

      run = (struct pvr_xfb_varying){
         .register_start = out_reg_start,
         .register_count = util_bitcount(out->component_mask),
         .xfb_buffer = out->buffer,
         .xfb_offset = out->offset,
         .xfb_stride = xfb_info->buffers[out->buffer].stride,
      };
   }

   varyings[varying_count++] = run;

   return varying_count;
}

static void pvr_xfb_group_varyings(struct pvr_xfb_shader_state *xfb_state,
                                   uint32_t varying_count)
{
   uint32_t group_count = 0;

   uint32_t i = 0;
   while (i < varying_count) {
      uint32_t cur_buf = xfb_state->varyings[i].xfb_buffer;

      /* Count varyings in this buffer group. */
      uint32_t group_size = 0;
      while (i < varying_count &&
             xfb_state->varyings[i].xfb_buffer == cur_buf) {
         group_size++;
         i++;
      }

      assert(group_count < ARRAY_SIZE(xfb_state->group_varying_count));
      xfb_state->group_varying_count[group_count] = group_size;
      group_count++;
   }

   xfb_state->buffer_group_count = group_count;
}

static VkResult pvr_pipeline_xfb_shader_state_init(
   struct pvr_device *device,
   struct pvr_graphics_pipeline *const gfx_pipeline,
   const VkAllocationCallbacks *const allocator)
{
   struct pvr_xfb_shader_state *const pipeline_xfb_state =
      &gfx_pipeline->shader_state.xfb_shader_state;
   /* What the last stage before the rasterizer outputs is captured. */
   const pco_vs_data *const out_data = gfx_pipeline->has_gs
                                          ? &gfx_pipeline->gs_data.gs.vs
                                          : &gfx_pipeline->vs_data.vs;
   const nir_xfb_info *const xfb_info = out_data->xfb_info;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_xfb_shader_state new_state = { 0 };
   VkResult result;

   if (xfb_info) {
      assert(xfb_info->streams_written <= PVR_XFB_MAX_STREAMS);

      if (xfb_info->output_count) {
         uint32_t *sorted_indices;

         new_state.varyings =
            vk_alloc2(&device->vk.alloc,
                      allocator,
                      xfb_info->output_count * sizeof(*new_state.varyings),
                      8U,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!new_state.varyings)
            return VK_ERROR_OUT_OF_HOST_MEMORY;

         sorted_indices =
            vk_alloc2(&device->vk.alloc,
                      allocator,
                      xfb_info->output_count * sizeof(*sorted_indices),
                      8U,
                      VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
         if (!sorted_indices) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto err_free_xfb_state;
         }

         pvr_xfb_sort_outputs(xfb_info, sorted_indices);

         new_state.varying_count = pvr_xfb_build_varyings(out_data,
                                                          xfb_info,
                                                          sorted_indices,
                                                          new_state.varyings);

         vk_free2(&device->vk.alloc, allocator, sorted_indices);
      }

      for (uint32_t i = 0; i < ARRAY_SIZE(new_state.buffer_strides); i++) {
         if (xfb_info->buffers_written & BITFIELD_BIT(i))
            new_state.buffer_strides[i] = xfb_info->buffers[i].stride;
      }

      pvr_xfb_group_varyings(&new_state, new_state.varying_count);

      result = pvr_bo_suballoc(&device->suballoc_general,
                               sizeof(new_state.buffer_strides),
                               cache_line_size,
                               true,
                               &new_state.counter_buffer_offsets);
      if (result != VK_SUCCESS)
         goto err_free_xfb_state;
   }

   result = pvr_bo_suballoc(&device->suballoc_general,
                            sizeof(VkDrawIndirectCommand),
                            cache_line_size,
                            true,
                            &new_state.indirect_byte_count);
   if (result != VK_SUCCESS)
      goto err_free_xfb_state;

   *pipeline_xfb_state = new_state;

   return VK_SUCCESS;

err_free_xfb_state:
   pvr_bo_suballoc_free(new_state.indirect_byte_count);
   pvr_bo_suballoc_free(new_state.counter_buffer_offsets);
   vk_free2(&device->vk.alloc, allocator, new_state.varyings);

   return result;
}

static bool pvr_build_fs_passthrough(bool no_fragment_shader,
                                     const struct pvr_device_info *dev_info)
{
   bool is_arch_rogue = dev_info->ident.arch == PVR_DEVICE_ARCH_ROGUE;

   return is_arch_rogue && no_fragment_shader;
}

/* Compiles and uploads shaders and PDS programs. */
/* Uploads a compiled fragment shader and makes its PDS programs. */
static VkResult
pvr_fragment_state_init(struct pvr_device *const device,
                        const VkAllocationCallbacks *const allocator,
                        struct pvr_graphics_pipeline *const gfx_pipeline,
                        struct vk_pipeline_layout *layout,
                        struct pvr_fragment_shader_state *fragment_state,
                        pco_data *fs_data,
                        const struct pvr_shader *fs)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   VkResult result;

   assert(fs->extra_size == sizeof(struct pvr_fs_shader_extra));

   pvr_fragment_state_save(fragment_state, fs_data, &fs->data);

   pvr_graphics_pipeline_setup_fragment_coeff_program(gfx_pipeline,
                                                      fragment_state,
                                                      fs_data,
                                                      fs->extra);

   result = pvr_gpu_upload_usc(device,
                               fs->binary,
                               fs->binary_size,
                               cache_line_size,
                               &fragment_state->shader_bo);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_pds_coeff_program_create_and_upload(device,
                                                    allocator,
                                                    fragment_state);
   if (result != VK_SUCCESS)
      goto err_free_fragment_bo;

   result = pvr_pds_fragment_program_create(device,
                                            allocator,
                                            fs_data,
                                            fragment_state);
   if (result != VK_SUCCESS)
      goto err_free_coeff_program;

   result =
      pvr_fragment_state_upload_pds_programs(device, fragment_state, fs_data);
   if (result != VK_SUCCESS)
      goto err_free_frag_program;

   result = pvr_pds_descriptor_program_create_and_upload(
      device,
      allocator,
      layout,
      MESA_SHADER_FRAGMENT,
      fs_data,
      fs,
      NULL,
      NULL,
      &fragment_state->descriptor_state);
   if (result != VK_SUCCESS)
      goto err_free_pds_uploads;

   /* If not, we need to MAX2() and set
    * `fragment_state->stage_state.pds_temps_count` appropriately.
    */
   assert(fragment_state->descriptor_state.pds_info.temps_required == 0);

   return VK_SUCCESS;

err_free_pds_uploads:
   pvr_fragment_state_free_pds_uploads(fragment_state);
err_free_frag_program:
   vk_free2(&device->vk.alloc,
            allocator,
            fragment_state->pds_fragment_program_buffer);
err_free_coeff_program:
   vk_free2(&device->vk.alloc,
            allocator,
            fragment_state->pds_coeff_program_buffer);
err_free_fragment_bo:
   pvr_bo_suballoc_free(fragment_state->shader_bo);
   return result;
}

/* Tessellation is emulated with poly: the vertex shader runs as a compute
 * shader that writes its outputs to memory, the tessellation control shader
 * as one with a work group for each patch, then the tessellator kernels make
 * the domain points and the indices, and the tessellation evaluation shader is
 * the vertex shader of an indexed draw of them.
 */

static unsigned pvr_glsl_type_size(const struct glsl_type *type,
                                   UNUSED bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static bool lower_poly_params(nir_builder *b,
                              nir_intrinsic_instr *intr,
                              UNUSED void *cb_data)
{
   unsigned offset;
   bool is_64 = false;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_param_buffer_poly:
      offset = offsetof(struct pvr_poly_params, vertex_params);
      is_64 = true;
      break;

   case nir_intrinsic_load_tess_param_buffer_poly:
      offset = offsetof(struct pvr_poly_params, tess_params);
      is_64 = true;
      break;

   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_vertex:
      offset = offsetof(struct pvr_poly_params, first_vertex);
      break;

   case nir_intrinsic_load_base_instance:
      offset = offsetof(struct pvr_poly_params, base_instance);
      break;

   case nir_intrinsic_load_draw_id:
      offset = offsetof(struct pvr_poly_params, draw_id);
      break;

   default:
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);

   const unsigned base = offset / sizeof(uint32_t);
   nir_def *repl =
      is_64 ? nir_pack_64_2x32(b, nir_load_preamble(b, 2, 32, .base = base))
            : nir_load_preamble(b, 1, 32, .base = base);

   nir_def_replace(&intr->def, repl);
   return true;
}

/* Reads the parameter block of a draw from the first shared registers. */
static bool pvr_nir_lower_poly_params(nir_shader *nir, pco_data *data)
{
   if (!nir_shader_intrinsics_pass(nir,
                                   lower_poly_params,
                                   nir_metadata_control_flow,
                                   NULL)) {
      return false;
   }

   data->common.poly_params = (pco_range){
      .start = 0,
      .count = PVR_POLY_PARAMS_DWORDS,
   };

   return true;
}

static void pvr_reserve_poly_params(pco_data *data)
{
   const pco_range *range = &data->common.poly_params;

   if (range->count > 0) {
      data->common.shareds =
         MAX2(data->common.shareds, range->start + range->count);
   }
}

static bool lower_vertex_id_zero_base(nir_builder *b,
                                      nir_intrinsic_instr *intr,
                                      UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_channel(b, nir_load_global_invocation_id(b, 32), 0));
   return true;
}

static void pvr_tess_info_merge(struct pvr_tess_info *info,
                                const nir_shader *nir)
{
   if (nir->info.tess._primitive_mode != TESS_PRIMITIVE_UNSPECIFIED)
      info->mode = nir->info.tess._primitive_mode;

   if (nir->info.tess.spacing != TESS_SPACING_UNSPECIFIED)
      info->spacing = nir->info.tess.spacing;

   info->ccw |= nir->info.tess.ccw;
   info->points |= nir->info.tess.point_mode;
}

/* Makes a shader whose stage-specific I/O is lowered to memory a compute
 * shader of the stage the application gave it as, for its descriptors.
 */
static void pvr_nir_to_compute(nir_shader *nir, pco_data *data, unsigned wg_size)
{
   const unsigned api_stage_bit = BITFIELD_BIT(nir->info.stage);
   const pco_common_data common = data->common;

   NIR_PASS(_, nir, nir_remove_dead_derefs);

   nir_foreach_variable_with_modes_safe (var,
                                         nir,
                                         nir_var_shader_in |
                                            nir_var_shader_out) {
      exec_node_remove(&var->node);
   }

   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   nir->info.workgroup_size[0] = wg_size;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   nir->info.workgroup_size_variable = false;
   nir->info.inputs_read = 0;
   nir->info.outputs_written = 0;
   nir->info.patch_inputs_read = 0;
   nir->info.patch_outputs_written = 0;
   nir->xfb_info = NULL;

   memset(data, 0, sizeof(*data));
   data->common = common;
   data->common.api_stage_bit = api_stage_bit;
}

struct pvr_tess_vs_inputs {
   const struct vk_vertex_input_state *vi;
   uint32_t bindings;
};

/* Loads a vertex attribute from its binding, whose address, stride and size
 * the draw gives: 0s out of its range.
 */
static bool lower_tess_vs_input(nir_builder *b,
                                nir_intrinsic_instr *intr,
                                void *cb_data)
{
   struct pvr_tess_vs_inputs *inputs = cb_data;

   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   const unsigned location =
      nir_intrinsic_io_semantics(intr).location - VERT_ATTRIB_GENERIC0;
   const unsigned comp = nir_intrinsic_component(intr);

   assert(nir_src_as_uint(intr->src[0]) == 0);
   assert(intr->def.bit_size == 32);

   b->cursor = nir_before_instr(&intr->instr);

   if (!(inputs->vi->attributes_valid & BITFIELD_BIT(location))) {
      nir_def_replace(&intr->def,
                      nir_imm_zero(b, intr->def.num_components, 32));
      return true;
   }

   const struct vk_vertex_attribute_state *attrib =
      &inputs->vi->attributes[location];
   const struct vk_vertex_binding_state *binding =
      &inputs->vi->bindings[attrib->binding];
   const enum pipe_format format = vk_format_to_pipe_format(attrib->format);
   const unsigned size_B = util_format_get_blocksize(format);
   const unsigned dwords = DIV_ROUND_UP(size_B, sizeof(uint32_t));

   inputs->bindings |= BITFIELD_BIT(attrib->binding);

   nir_def *index;
   if (binding->input_rate == VK_VERTEX_INPUT_RATE_VERTEX) {
      index = nir_load_vertex_id(b);
   } else {
      index = nir_load_base_instance(b);
      if (binding->divisor) {
         index = nir_iadd(b,
                          index,
                          nir_udiv_imm(b,
                                       nir_load_instance_id(b),
                                       binding->divisor));
      }
   }

   nir_def *buffers = nir_pack_64_2x32(
      b,
      nir_load_preamble(b,
                        2,
                        32,
                        .base = offsetof(struct pvr_poly_params,
                                         vertex_buffers) /
                                sizeof(uint32_t)));
   nir_def *entry = nir_load_global_constant(
      b,
      4,
      32,
      nir_iadd_imm(b,
                   buffers,
                   attrib->binding * sizeof(struct pvr_tess_vertex_buffer)),
      .align_mul = 16);

   nir_def *offset = nir_iadd_imm(b,
                                  nir_imul(b, index, nir_channel(b, entry, 2)),
                                  attrib->offset);
   nir_def *in_range =
      nir_uge(b, nir_channel(b, entry, 3), nir_iadd_imm(b, offset, size_B));

   nir_def *zero = nir_imm_zero(b, dwords, 32);
   nir_def *loaded;
   nir_push_if(b, in_range);
   {
      nir_def *addr = nir_iadd(b,
                               nir_pack_64_2x32(b, nir_channels(b, entry, 0x3)),
                               nir_u2u64(b, offset));
      loaded = nir_load_global_constant(b, dwords, 32, addr, .align_mul = 4);
   }
   nir_pop_if(b, NULL);
   nir_def *raw = nir_if_phi(b, loaded, zero);

   nir_def *packed[4];
   for (unsigned c = 0; c < ARRAY_SIZE(packed); c++)
      packed[c] = c < dwords ? nir_channel(b, raw, c) : nir_imm_int(b, 0);

   nir_def *value =
      pco_nir_unpack_attrib(b, packed, nir_intrinsic_dest_type(intr), format);

   nir_def_replace(&intr->def,
                   nir_channels(b,
                                value,
                                BITFIELD_RANGE(comp,
                                               intr->def.num_components)));
   return true;
}

/* The instance ID of a vertex shader includes the base instance
 * (instance_id_includes_base_index), which emulated tessellation's
 * invocation IDs do not: the shader's own instance IDs get it added, before
 * its attribute fetches and poly's lowering bring in ones from zero.
 */
static bool lower_tess_vs_instance_id(nir_builder *b,
                                      nir_intrinsic_instr *intr,
                                      UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_load_instance_id)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *index = nir_iadd(b, &intr->def, nir_load_base_instance(b));
   nir_def_rewrite_uses_after(&intr->def, index);
   return true;
}

/* The vertex shader runs for each vertex of each instance: invocation x is
 * the vertex and y the instance. The work groups pad x to whole groups.
 */
static void pvr_tess_lower_vs(nir_shader *vs,
                              pco_data *data,
                              const struct vk_vertex_input_state *vi,
                              struct pvr_tess_info *info)
{
   NIR_PASS(_,
            vs,
            nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            pvr_glsl_type_size,
            nir_lower_io_lower_64bit_to_32);

   nir_shader_gather_info(vs, nir_shader_get_entrypoint(vs));
   info->vs_outputs = vs->info.outputs_written;

   NIR_PASS(_,
            vs,
            nir_shader_intrinsics_pass,
            lower_tess_vs_instance_id,
            nir_metadata_control_flow,
            NULL);

   struct pvr_tess_vs_inputs inputs = { .vi = vi };
   NIR_PASS(_,
            vs,
            nir_shader_intrinsics_pass,
            lower_tess_vs_input,
            nir_metadata_none,
            &inputs);
   info->vertex_bindings = inputs.bindings;

   NIR_PASS(_, vs, poly_nir_lower_vs_before_gs);
   NIR_PASS(_, vs, poly_nir_lower_sw_vs);
   NIR_PASS(_,
            vs,
            nir_shader_intrinsics_pass,
            lower_vertex_id_zero_base,
            nir_metadata_control_flow,
            NULL);

   pvr_nir_to_compute(vs, data, ROGUE_MAX_INSTANCES_PER_TASK);

   nir_function_impl *impl = nir_shader_get_entrypoint(vs);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *vertex = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *vertices =
      poly_input_vertices(&b, nir_load_vertex_param_buffer_poly(&b));

   nir_push_if(&b, nir_uge(&b, vertex, vertices));
   nir_jump(&b, nir_jump_return);
   nir_pop_if(&b, NULL);

   NIR_PASS(_, vs, nir_lower_returns);
   NIR_PASS(_, vs, poly_nir_lower_sysvals);
   NIR_PASS(_, vs, pvr_nir_lower_poly_params, data);
   NIR_PASS(_,
            vs,
            nir_lower_compute_system_values,
            &(nir_lower_compute_system_values_options){
               .lower_cs_local_id_to_index = true,
            });
}

struct pvr_tess_tcs_packing {
   nir_intrinsic_instr *group_id;
   nir_def *packed_group_id;
   nir_def *packed_local_id;
};

static bool lower_tess_tcs_packed_ids(nir_builder *b,
                                      nir_intrinsic_instr *intr,
                                      void *cb_data)
{
   struct pvr_tess_tcs_packing *packing = cb_data;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
      if (intr == packing->group_id)
         return false;

      nir_def_replace(&intr->def, packing->packed_group_id);
      return true;

   case nir_intrinsic_load_local_invocation_id:
      nir_def_replace(&intr->def, packing->packed_local_id);
      return true;

   default:
      return false;
   }
}

/* poly's lowering takes the work group for the patch and the invocation for
 * its vertex. A work group of patches * patch_size invocations runs patches
 * patches: the work group and the invocation they see are those the patch
 * would have had alone, and invocations past the instance's last patch
 * return.
 */
static bool pvr_tess_pack_tcs_patches(nir_shader *tcs,
                                      unsigned patch_size,
                                      unsigned patches)
{
   if (patches == 1)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(tcs);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_def *group_id = nir_load_workgroup_id(&b);
   nir_def *index = nir_load_local_invocation_index(&b);
   nir_def *patch =
      nir_iadd(&b,
               nir_imul_imm(&b, nir_channel(&b, group_id, 0), patches),
               nir_udiv_imm(&b, index, patch_size));

   struct pvr_tess_tcs_packing packing = {
      .group_id = nir_def_as_intrinsic(group_id),
      .packed_group_id = nir_vector_insert_imm(&b, group_id, patch, 0),
      .packed_local_id = nir_vec3(&b,
                                  nir_umod_imm(&b, index, patch_size),
                                  nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0)),
   };

   nir_def *params = nir_load_tess_param_buffer_poly(&b);
   nir_def *patches_per_instance = nir_load_global_constant(
      &b,
      1,
      32,
      nir_iadd_imm(&b,
                   params,
                   offsetof(struct poly_tess_params, patches_per_instance)),
      .align_mul = 4);

   nir_push_if(&b, nir_uge(&b, patch, patches_per_instance));
   nir_jump(&b, nir_jump_return);
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);

   nir_shader_intrinsics_pass(tcs,
                              lower_tess_tcs_packed_ids,
                              nir_metadata_control_flow,
                              &packing);
   NIR_PASS(_, tcs, nir_lower_returns);

   /* pco_preprocess_nir() has lowered divisions already. */
   NIR_PASS(_, tcs, nir_opt_idiv_const, 32);
   NIR_PASS(_,
            tcs,
            nir_lower_idiv,
            &(nir_lower_idiv_options){
               .allow_fp16 = false,
            });

   return true;
}

/* The tessellation control shader runs a work group for as many patches of
 * an instance as fit in a task, an invocation for each vertex of their output
 * patches.
 */
static void pvr_tess_lower_tcs(nir_shader *tcs,
                               pco_data *data,
                               struct pvr_tess_info *info)
{
   NIR_PASS(_,
            tcs,
            nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            pvr_glsl_type_size,
            nir_lower_io_lower_64bit_to_32);

   nir_shader_gather_info(tcs, nir_shader_get_entrypoint(tcs));
   pvr_tess_info_merge(info, tcs);

   info->tcs_output_patch_size = tcs->info.tess.tcs_vertices_out;
   info->tcs_nr_patch_outputs = util_last_bit(tcs->info.patch_outputs_written);
   info->tcs_per_vertex_outputs = poly_tcs_per_vertex_outputs(tcs);
   info->tcs_output_stride = poly_tcs_output_stride(tcs);

   NIR_PASS(_, tcs, poly_nir_lower_tcs, false);

   info->tcs_patches_per_group =
      MAX2(ROGUE_MAX_INSTANCES_PER_TASK / info->tcs_output_patch_size, 1);
   pvr_nir_to_compute(tcs,
                      data,
                      info->tcs_patches_per_group *
                         info->tcs_output_patch_size);
   NIR_PASS(_,
            tcs,
            pvr_tess_pack_tcs_patches,
            info->tcs_output_patch_size,
            info->tcs_patches_per_group);

   NIR_PASS(_, tcs, poly_nir_lower_sysvals);
   NIR_PASS(_, tcs, pvr_nir_lower_poly_params, data);
   NIR_PASS(_,
            tcs,
            nir_lower_compute_system_values,
            &(nir_lower_compute_system_values_options){
               .lower_cs_local_id_to_index = true,
            });
}

/* The tessellation evaluation shader is the vertex shader of an indexed draw
 * whose indices name a domain point: its patch and the point in it.
 */
static void pvr_tess_lower_tes(nir_shader *tes,
                               pco_data *data,
                               struct pvr_tess_info *info)
{
   NIR_PASS(_,
            tes,
            nir_lower_io,
            nir_var_shader_in,
            pvr_glsl_type_size,
            nir_lower_io_lower_64bit_to_32);

   NIR_PASS(_, tes, nir_remove_dead_derefs);
   nir_foreach_variable_with_modes_safe (var, tes, nir_var_shader_in)
      exec_node_remove(&var->node);

   pvr_tess_info_merge(info, tes);

   /* The control shader may have declared what the evaluation shader did
    * not, and the lowering depends on it.
    */
   tes->info.tess._primitive_mode = info->mode;
   tes->info.tess.spacing = info->spacing;
   tes->info.tess.ccw = info->ccw;
   tes->info.tess.point_mode = info->points;

   data->common.api_stage_bit = BITFIELD_BIT(MESA_SHADER_TESS_EVAL);

   /* poly adds a point size where outputs_written has none. */
   nir_shader_gather_info(tes, nir_shader_get_entrypoint(tes));
   NIR_PASS(_, tes, poly_nir_lower_tes, true);
   NIR_PASS(_, tes, pvr_nir_lower_poly_params, data);
}

/* The shaders of a graphics pipeline in pipeline caches. */
enum pvr_gfx_shader {
   PVR_GFX_SHADER_VS,
   PVR_GFX_SHADER_GS,
   PVR_GFX_SHADER_FS,
   /* The fragment shader for all colour writes on and whole coverage. */
   PVR_GFX_SHADER_FS_PLAIN,
   /* The fragment shader that mixes in the border colour of compressed
    * images.
    */
   PVR_GFX_SHADER_FS_BORDER,
   /* With tessellation, the vertex and tessellation control shaders, run as
    * compute shaders; PVR_GFX_SHADER_VS is the tessellation evaluation shader.
    */
   PVR_GFX_SHADER_TESS_VS,
   PVR_GFX_SHADER_TCS,
   PVR_GFX_SHADER_COUNT,
};

#define PVR_BLAKE3_UPDATE_VALUE(ctx, x) _mesa_blake3_update(ctx, &(x), sizeof(x))

static void pvr_hash_mrt_setup(struct mesa_blake3 *ctx,
                               const struct usc_mrt_setup *setup)
{
   PVR_BLAKE3_UPDATE_VALUE(ctx, setup->num_render_targets);
   PVR_BLAKE3_UPDATE_VALUE(ctx, setup->num_output_regs);
   PVR_BLAKE3_UPDATE_VALUE(ctx, setup->num_tile_buffers);
   PVR_BLAKE3_UPDATE_VALUE(ctx, setup->disable_source_pos_override);

   for (uint32_t i = 0; i < setup->num_render_targets; i++) {
      const struct usc_mrt_resource *resource = &setup->mrt_resources[i];

      PVR_BLAKE3_UPDATE_VALUE(ctx, resource->mrt_desc.intermediate_size);
      PVR_BLAKE3_UPDATE_VALUE(ctx, resource->mrt_desc.valid_mask);
      PVR_BLAKE3_UPDATE_VALUE(ctx, resource->mrt_desc.priority);
      PVR_BLAKE3_UPDATE_VALUE(ctx, resource->type);
      PVR_BLAKE3_UPDATE_VALUE(ctx, resource->intermediate_size);
      /* The words of the output register and the tile buffer alike. */
      PVR_BLAKE3_UPDATE_VALUE(ctx, resource->reg.output_reg);
      PVR_BLAKE3_UPDATE_VALUE(ctx, resource->reg.offset);
   }
}

/* Hashes the state that the fragment shader is compiled for: its outputs and
 * input attachments, the blending lowered into it, and the multisample and
 * colour write state that decide its variants.
 */
static void
pvr_hash_fs_state(struct mesa_blake3 *ctx,
                  const VkGraphicsPipelineCreateInfo *pCreateInfo,
                  const struct vk_graphics_pipeline_state *state,
                  const struct usc_mrt_setup *mrt_setup)
{
   if (pCreateInfo->renderPass) {
      VK_FROM_HANDLE(pvr_render_pass, pass, pCreateInfo->renderPass);
      const struct pvr_render_subpass *const subpass =
         &pass->subpasses[pCreateInfo->subpass];
      const struct pvr_renderpass_hw_map *subpass_map =
         &pass->hw_setup->subpass_map[pCreateInfo->subpass];
      const struct pvr_renderpass_hwsetup_subpass *hw_subpass =
         &pass->hw_setup->renders[subpass_map->render]
             .subpasses[subpass_map->subpass];

      PVR_BLAKE3_UPDATE_VALUE(ctx, subpass->color_count);
      for (uint32_t u = 0; u < subpass->color_count; u++) {
         const uint32_t idx = subpass->color_attachments[u];
         const VkFormat format = idx == VK_ATTACHMENT_UNUSED
                                    ? VK_FORMAT_UNDEFINED
                                    : pass->attachments[idx].vk_format;

         PVR_BLAKE3_UPDATE_VALUE(ctx, format);
      }

      PVR_BLAKE3_UPDATE_VALUE(ctx, subpass->input_count);
      for (uint32_t u = 0; u < subpass->input_count; u++) {
         const uint32_t idx = subpass->input_attachments[u].attachment_idx;
         const VkFormat format = idx == VK_ATTACHMENT_UNUSED
                                    ? VK_FORMAT_UNDEFINED
                                    : pass->attachments[idx].vk_format;

         PVR_BLAKE3_UPDATE_VALUE(ctx, format);
         PVR_BLAKE3_UPDATE_VALUE(ctx, hw_subpass->input_access[u].type);
         PVR_BLAKE3_UPDATE_VALUE(ctx, hw_subpass->input_access[u].on_chip_rt);
      }

      PVR_BLAKE3_UPDATE_VALUE(ctx, hw_subpass->z_replicate);
      pvr_hash_mrt_setup(ctx, &hw_subpass->setup);
   } else {
      const struct vk_render_pass_state *rp = state->rp;
      const bool has_attachment_info =
         vk_render_pass_state_has_attachment_info(rp);

      PVR_BLAKE3_UPDATE_VALUE(ctx, has_attachment_info);
      PVR_BLAKE3_UPDATE_VALUE(ctx, rp->attachments);
      PVR_BLAKE3_UPDATE_VALUE(ctx, rp->color_attachment_count);
      _mesa_blake3_update(ctx,
                          rp->color_attachment_formats,
                          rp->color_attachment_count *
                             sizeof(rp->color_attachment_formats[0]));
      pvr_hash_mrt_setup(ctx, mrt_setup);

      /* Where outputs go and which attachments inputs read. */
      const bool has_cal = state->cal;
      const bool has_ial = state->ial;

      PVR_BLAKE3_UPDATE_VALUE(ctx, has_cal);
      if (has_cal)
         PVR_BLAKE3_UPDATE_VALUE(ctx, state->cal->color_map);

      PVR_BLAKE3_UPDATE_VALUE(ctx, has_ial);
      if (has_ial) {
         PVR_BLAKE3_UPDATE_VALUE(ctx, state->ial->color_map);
         PVR_BLAKE3_UPDATE_VALUE(ctx, state->ial->color_attachment_count);
         PVR_BLAKE3_UPDATE_VALUE(ctx, state->ial->depth_att);
         PVR_BLAKE3_UPDATE_VALUE(ctx, state->ial->stencil_att);
      }
   }

   const struct vk_color_blend_state *cb = state->cb;
   const bool has_cb = cb;

   PVR_BLAKE3_UPDATE_VALUE(ctx, has_cb);
   if (cb) {
      PVR_BLAKE3_UPDATE_VALUE(ctx, cb->logic_op_enable);
      PVR_BLAKE3_UPDATE_VALUE(ctx, cb->logic_op);
      PVR_BLAKE3_UPDATE_VALUE(ctx, cb->attachment_count);
      PVR_BLAKE3_UPDATE_VALUE(ctx, cb->color_write_enables);

      for (uint32_t u = 0; u < cb->attachment_count; u++) {
         const struct vk_color_blend_attachment_state *rt = &cb->attachments[u];

         PVR_BLAKE3_UPDATE_VALUE(ctx, rt->blend_enable);
         PVR_BLAKE3_UPDATE_VALUE(ctx, rt->src_color_blend_factor);
         PVR_BLAKE3_UPDATE_VALUE(ctx, rt->dst_color_blend_factor);
         PVR_BLAKE3_UPDATE_VALUE(ctx, rt->color_blend_op);
         PVR_BLAKE3_UPDATE_VALUE(ctx, rt->src_alpha_blend_factor);
         PVR_BLAKE3_UPDATE_VALUE(ctx, rt->dst_alpha_blend_factor);
         PVR_BLAKE3_UPDATE_VALUE(ctx, rt->alpha_blend_op);
         PVR_BLAKE3_UPDATE_VALUE(ctx, rt->write_mask);
         PVR_BLAKE3_UPDATE_VALUE(ctx, rt->src_premultiplied);
         PVR_BLAKE3_UPDATE_VALUE(ctx, rt->dst_premultiplied);
         PVR_BLAKE3_UPDATE_VALUE(ctx, rt->blend_overlap);
      }
   }

   const struct vk_multisample_state *ms = state->ms;
   const bool has_ms = ms;

   PVR_BLAKE3_UPDATE_VALUE(ctx, has_ms);
   if (ms) {
      PVR_BLAKE3_UPDATE_VALUE(ctx, ms->sample_shading_enable);
      PVR_BLAKE3_UPDATE_VALUE(ctx, ms->alpha_to_coverage_enable);
      PVR_BLAKE3_UPDATE_VALUE(ctx, ms->alpha_to_one_enable);
      PVR_BLAKE3_UPDATE_VALUE(ctx, ms->rasterization_samples);
      PVR_BLAKE3_UPDATE_VALUE(ctx, ms->sample_mask);
   }

   /* Whether the vertices are drawn as points (pvr_graphics_shaders_compile()).
    */
   const VkPrimitiveTopology topology =
      state->ia ? state->ia->primitive_topology : VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
   const VkPolygonMode polygon_mode =
      state->rs ? state->rs->polygon_mode : VK_POLYGON_MODE_MAX_ENUM;

   PVR_BLAKE3_UPDATE_VALUE(ctx, topology);
   PVR_BLAKE3_UPDATE_VALUE(ctx, polygon_mode);

   const bool depth_clamp = pvr_fs_depth_clamp(state);
   PVR_BLAKE3_UPDATE_VALUE(ctx, depth_clamp);

   const bool dynamic[] = {
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_POLYGON_MODE),
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES),
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE),
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE),
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK),
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES),
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE),
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE),
   };

   _mesa_blake3_update(ctx, dynamic, sizeof(dynamic));
}

/* The key of a graphics pipeline's shaders in pipeline caches. It covers the
 * whole pipeline, as linking makes each stage depend on the others.
 */
static void
pvr_graphics_pipeline_key(const struct pvr_device *device,
                          const VkGraphicsPipelineCreateInfo *pCreateInfo,
                          const struct pvr_graphics_pipeline *gfx_pipeline,
                          const struct vk_graphics_pipeline_state *state,
                          const struct usc_mrt_setup *mrt_setup,
                          blake3_hash key)
{
   struct mesa_blake3 ctx;

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "graphics", strlen("graphics"));

   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      const size_t stage_index = gfx_pipeline->stage_indices[stage];
      const VkPipelineShaderStageCreateInfo *stage_info;
      struct vk_pipeline_robustness_state rs;
      blake3_hash stage_hash;

      if (stage_index == ~0)
         continue;

      stage_info = &pCreateInfo->pStages[stage_index];
      vk_pipeline_robustness_state_fill(&device->vk.robustness_state,
                                        &rs,
                                        pCreateInfo->pNext,
                                        stage_info->pNext);
      vk_pipeline_hash_shader_stage(gfx_pipeline->base.pipeline_flags,
                                    stage_info,
                                    &rs,
                                    stage_hash);

      PVR_BLAKE3_UPDATE_VALUE(&ctx, stage);
      _mesa_blake3_update(&ctx, stage_hash, sizeof(stage_hash));
   }

   pvr_hash_pipeline_layout(&ctx, gfx_pipeline->base.layout);
   pvr_hash_compile_state(&ctx, device);

   /* As pvr_early_init_shader_data() takes it from the pipeline. */
   bool multiview;
   if (pCreateInfo->renderPass) {
      VK_FROM_HANDLE(pvr_render_pass, pass, pCreateInfo->renderPass);
      multiview = pass->multiview_enabled;
   } else {
      const VkPipelineRenderingCreateInfo *ri =
         vk_find_struct_const(pCreateInfo->pNext,
                              PIPELINE_RENDERING_CREATE_INFO);
      multiview = ri && ri->viewMask;
   }
   PVR_BLAKE3_UPDATE_VALUE(&ctx, multiview);

   /* As pvr_init_vs_attribs() takes them, by location. */
   VkFormat attrib_formats[MESA_VK_MAX_VERTEX_ATTRIBUTES] = { 0 };
   if (pCreateInfo->pVertexInputState) {
      const VkPipelineVertexInputStateCreateInfo *vi =
         pCreateInfo->pVertexInputState;

      for (uint32_t u = 0; u < vi->vertexAttributeDescriptionCount; u++) {
         const VkVertexInputAttributeDescription *attrib =
            &vi->pVertexAttributeDescriptions[u];

         if (attrib->location < ARRAY_SIZE(attrib_formats))
            attrib_formats[attrib->location] = attrib->format;
      }
   }
   _mesa_blake3_update(&ctx, attrib_formats, sizeof(attrib_formats));

   /* As pvr_tess_lower_vs() fetches the attributes. */
   if (gfx_pipeline->stage_indices[MESA_SHADER_TESS_CTRL] != ~0 && state->vi) {
      const struct vk_vertex_input_state *vi = state->vi;

      PVR_BLAKE3_UPDATE_VALUE(&ctx, vi->attributes_valid);
      u_foreach_bit (a, vi->attributes_valid) {
         const struct vk_vertex_attribute_state *attrib = &vi->attributes[a];
         const struct vk_vertex_binding_state *binding =
            &vi->bindings[attrib->binding];

         PVR_BLAKE3_UPDATE_VALUE(&ctx, attrib->binding);
         PVR_BLAKE3_UPDATE_VALUE(&ctx, attrib->offset);
         PVR_BLAKE3_UPDATE_VALUE(&ctx, attrib->format);
         PVR_BLAKE3_UPDATE_VALUE(&ctx, binding->input_rate);
         PVR_BLAKE3_UPDATE_VALUE(&ctx, binding->divisor);
      }
   }

   pvr_hash_fs_state(&ctx, pCreateInfo, state, mrt_setup);

   _mesa_blake3_final(&ctx, key);
}

#undef PVR_BLAKE3_UPDATE_VALUE

static void pvr_gfx_shader_key(const blake3_hash pipeline_key,
                               enum pvr_gfx_shader shader,
                               blake3_hash key)
{
   const uint8_t id = shader;
   struct mesa_blake3 ctx;

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, pipeline_key, sizeof(blake3_hash));
   _mesa_blake3_update(&ctx, &id, sizeof(id));
   _mesa_blake3_final(&ctx, key);
}

/* Compiles the shaders of a graphics pipeline. */
static VkResult
pvr_graphics_shaders_compile(struct pvr_device *const device,
                             const VkGraphicsPipelineCreateInfo *pCreateInfo,
                             struct pvr_graphics_pipeline *const gfx_pipeline,
                             const struct vk_graphics_pipeline_state *state,
                             struct usc_mrt_setup *mrt_setup,
                             bool build_fs_passthrough,
                             uint32_t fs_plain_checks,
                             bool fs_border,
                             blake3_hash keys[PVR_GFX_SHADER_COUNT],
                             struct pvr_shader *shaders[PVR_GFX_SHADER_COUNT])
{
   struct vk_pipeline_layout *layout = gfx_pipeline->base.layout;
   pco_ctx *pco_ctx = device->pdevice->pco_ctx;
   VkResult result = VK_SUCCESS;

   nir_shader *producer = NULL;
   nir_shader *consumer = NULL;
   pco_data shader_data[MESA_SHADER_STAGES] = { 0 };
   pco_data *producer_data = NULL;
   nir_shader *nir_shaders[MESA_SHADER_STAGES] = { 0 };
   pco_shader *pco_shaders[MESA_SHADER_STAGES] = { 0 };
   pco_shader **vs = &pco_shaders[MESA_SHADER_VERTEX];
   pco_shader **fs = &pco_shaders[MESA_SHADER_FRAGMENT];
   void *shader_mem_ctx = ralloc_context(NULL);
   struct pvr_vs_shader_extra *vs_extra;
   struct pvr_fs_shader_extra fs_extra;

   /* The compute shaders of tessellation, from the vertex and tessellation
    * control shaders.
    */
   enum { PVR_TESS_VS, PVR_TESS_TCS, PVR_TESS_COUNT };
   nir_shader *tess_nir[PVR_TESS_COUNT] = { 0 };
   pco_data tess_data[PVR_TESS_COUNT] = { 0 };
   pco_shader *tess_pco[PVR_TESS_COUNT] = { 0 };
   struct pvr_tess_info tess_info = { 0 };

   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      size_t stage_index = gfx_pipeline->stage_indices[stage];

      /* Skip unused/inactive stages. */
      if (stage_index == ~0)
         continue;

      result =
         vk_pipeline_shader_stage_to_nir(&device->vk,
                                         gfx_pipeline->base.pipeline_flags,
                                         &pCreateInfo->pStages[stage_index],
                                         pco_spirv_options(),
                                         pco_nir_options(),
                                         shader_mem_ctx,
                                         &nir_shaders[stage]);
      if (result != VK_SUCCESS)
         goto out;
   }

   /* The primitive ID that the fragment shader reads comes from a geometry
    * shader, which the driver adds where there is none.
    */
   if (nir_shaders[MESA_SHADER_FRAGMENT]) {
      nir_shader_gather_info(
         nir_shaders[MESA_SHADER_FRAGMENT],
         nir_shader_get_entrypoint(nir_shaders[MESA_SHADER_FRAGMENT]));
   }

   const bool prim_id_gs =
      pvr_needs_prim_id_gs(gfx_pipeline, nir_shaders[MESA_SHADER_FRAGMENT]);
   if (prim_id_gs) {
      const enum mesa_prim prim =
         pvr_prim_id_gs_primitive(state->ia->primitive_topology);

      nir_shaders[MESA_SHADER_GEOMETRY] =
         nir_create_passthrough_gs(pco_nir_options(),
                                   nir_shaders[MESA_SHADER_VERTEX],
                                   prim,
                                   pvr_prim_id_gs_output(prim),
                                   false,
                                   false,
                                   true);
      ralloc_steal(shader_mem_ctx, nir_shaders[MESA_SHADER_GEOMETRY]);
      NIR_PASS(_,
               nir_shaders[MESA_SHADER_GEOMETRY],
               nir_shader_intrinsics_pass,
               pvr_nir_prim_id_input_to_sysval,
               nir_metadata_control_flow,
               NULL);
   } else if (nir_shaders[MESA_SHADER_TESS_EVAL] &&
              !nir_shaders[MESA_SHADER_GEOMETRY] &&
              pvr_fs_reads_prim_id(nir_shaders[MESA_SHADER_FRAGMENT])) {
      pvr_nir_tes_write_prim_id(nir_shaders[MESA_SHADER_TESS_EVAL]);
   }

   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      /* The added geometry shader takes the vertex shader's robustness. */
      const mesa_shader_stage info_stage =
         stage == MESA_SHADER_GEOMETRY && prim_id_gs ? MESA_SHADER_VERTEX
                                                     : stage;

      if (!nir_shaders[stage])
         continue;

      pvr_early_init_shader_data(
         &shader_data[stage],
         nir_shaders[stage],
         pCreateInfo,
         &pCreateInfo->pStages[gfx_pipeline->stage_indices[info_stage]],
         device);

      if (stage == MESA_SHADER_VERTEX) {
         shader_data[stage].vs.to_gs =
            nir_shaders[MESA_SHADER_GEOMETRY] &&
            gfx_pipeline->stage_indices[MESA_SHADER_TESS_CTRL] == ~0;
      }
      pco_preprocess_nir(pco_ctx, nir_shaders[stage], &shader_data[stage]);
   }

   if (nir_shaders[MESA_SHADER_GEOMETRY] ||
       nir_shaders[MESA_SHADER_TESS_EVAL]) {
      for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
         bool progress = false;

         if (!nir_shaders[stage])
            continue;

         NIR_PASS(progress, nir_shaders[stage], pvr_nir_view_index_zero);
         if (progress)
            shader_data[stage].common.multiview = false;
      }
   }

   if (nir_shaders[MESA_SHADER_GEOMETRY]) {
      nir_shader *gs_producer = nir_shaders[MESA_SHADER_TESS_EVAL]
                                   ? nir_shaders[MESA_SHADER_TESS_EVAL]
                                   : nir_shaders[MESA_SHADER_VERTEX];

      nir_shader_gather_info(gs_producer,
                             nir_shader_get_entrypoint(gs_producer));
      NIR_PASS(_,
               nir_shaders[MESA_SHADER_GEOMETRY],
               pvr_nir_zero_unwritten_gs_inputs,
               gs_producer->info.outputs_written);
      NIR_PASS(_, nir_shaders[MESA_SHADER_GEOMETRY], pvr_nir_gs_write_position);
   }

   /* The point size of the last stage before the rasterizer is clamped and
    * given a default for points and dropped for other primitives. Without
    * dynamicPrimitiveTopologyUnrestricted a point topology, tessellation in
    * point mode or the polygon mode POINT, also as dynamic state, makes
    * points.
    */
   const bool has_gs = nir_shaders[MESA_SHADER_GEOMETRY] != NULL;
   const bool has_tess = nir_shaders[MESA_SHADER_TESS_EVAL] != NULL;
   const bool tess_points =
      has_tess && (nir_shaders[MESA_SHADER_TESS_EVAL]->info.tess.point_mode ||
                   (nir_shaders[MESA_SHADER_TESS_CTRL] &&
                    nir_shaders[MESA_SHADER_TESS_CTRL]->info.tess.point_mode));
   const bool polygon_points =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_POLYGON_MODE) ||
      (state->rs && state->rs->polygon_mode == VK_POLYGON_MODE_POINT);
   const bool points =
      !has_gs &&
      (polygon_points ||
       (has_tess ? tess_points
                 : state->ia && state->ia->primitive_topology ==
                                   VK_PRIMITIVE_TOPOLOGY_POINT_LIST));
   nir_shader *last_vertex_stage =
      has_tess ? nir_shaders[MESA_SHADER_TESS_EVAL]
               : nir_shaders[MESA_SHADER_VERTEX];

   if (last_vertex_stage && !has_gs && !points)
      NIR_PASS(_, last_vertex_stage, pvr_nir_remove_point_size);

   if (nir_shaders[MESA_SHADER_VERTEX])
      shader_data[MESA_SHADER_VERTEX].vs.points = points && !has_tess;

   /* The last stage before the rasterizer that writes gl_Layer renders each
    * layer as a view: the geometry shader, the evaluation shader or the
    * vertex shader. With tessellation the evaluation shader takes the vertex
    * shader's place below, so its data says what the vertex shader's does.
    */
   const mesa_shader_stage hw_vs_stage = nir_shaders[MESA_SHADER_TESS_EVAL]
                                            ? MESA_SHADER_TESS_EVAL
                                            : MESA_SHADER_VERTEX;

   if (nir_shaders[hw_vs_stage] &&
       !shader_data[hw_vs_stage].common.multiview &&
       !PVR_HAS_FEATURE(&device->pdevice->dev_info, gs_rta_support)) {
      nir_shader *gs = nir_shaders[MESA_SHADER_GEOMETRY];
      nir_shader *last = gs ? gs : nir_shaders[hw_vs_stage];
      nir_shader *fs = nir_shaders[MESA_SHADER_FRAGMENT];
      pco_data *vs_data = &shader_data[hw_vs_stage];
      pco_data *fs_data = &shader_data[MESA_SHADER_FRAGMENT];
      const bool fs_reads_layer = fs && pvr_nir_fs_reads_layer(fs);
      nir_variable *view_index_in = NULL;
      nir_variable *layer_out = NULL;
      nir_variable *layer_in = NULL;
      bool progress = false;

      if (gs)
         view_index_in =
            pvr_nir_pass_view_index_to_gs(nir_shaders[hw_vs_stage], gs);

      /* pco_nir_link_multiview() passes the view index from a vertex shader
       * only: another last stage gives the fragment shader its layer.
       */
      if (last->info.stage != MESA_SHADER_VERTEX && fs_reads_layer &&
          nir_find_variable_with_location(last,
                                          nir_var_shader_out,
                                          VARYING_SLOT_LAYER)) {
         gl_varying_slot slot = VARYING_SLOT_VAR0;

         nir_foreach_shader_out_variable (var, last)
            slot = MAX2(slot, var->data.location + 1);
         nir_foreach_shader_in_variable (var, fs)
            slot = MAX2(slot, var->data.location + 1);
         assert(slot < VARYING_SLOT_MAX);

         layer_out = nir_variable_create(last,
                                         nir_var_shader_out,
                                         glsl_uint_type(),
                                         "layer");
         layer_out->data.location = slot;
         layer_out->data.interpolation = INTERP_MODE_FLAT;
         layer_out->data.always_active_io = true;

         layer_in = nir_variable_create(fs,
                                        nir_var_shader_in,
                                        glsl_uint_type(),
                                        "layer");
         layer_in->data.location = slot;
         layer_in->data.interpolation = INTERP_MODE_FLAT;
         layer_in->data.always_active_io = true;
      }

      if (!gs || view_index_in) {
         NIR_PASS(progress,
                  last,
                  pvr_nir_layer_per_view,
                  view_index_in,
                  layer_out);
      }

      if (progress) {
         vs_data->vs.layer_per_view = true;
         vs_data->common.multiview = true;
      }

      /* The fragment shader takes the layer of its input attachments from
       * the view index, which the vertex shader passes it
       * (pco_nir_link_multiview()), or from the last stage's layer.
       */
      if (progress && fs_reads_layer) {
         NIR_PASS(_,
                  fs,
                  nir_shader_intrinsics_pass,
                  pvr_nir_fs_layer_per_view_instr,
                  nir_metadata_control_flow,
                  layer_in);
         fs_data->common.multiview = true;
         if (layer_in)
            fs_data->fs.view_index_slot = layer_in->data.location;
      }
   }

   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      if (!nir_shaders[stage])
         continue;

      if (producer)
         pco_link_nir(pco_ctx,
                      producer,
                      nir_shaders[stage],
                      producer_data,
                      &shader_data[stage]);

      producer = nir_shaders[stage];
      producer_data = &shader_data[stage];
   }

   for (mesa_shader_stage stage = MESA_SHADER_STAGES; stage-- > 0;) {
      if (!nir_shaders[stage])
         continue;

      if (consumer)
         pco_rev_link_nir(pco_ctx, nir_shaders[stage], consumer);

      consumer = nir_shaders[stage];
   }

   /* With tessellation, the vertex and tessellation control shaders become
    * compute shaders, and the tessellation evaluation shader takes the vertex
    * shader's place.
    */
   if (nir_shaders[MESA_SHADER_TESS_CTRL]) {
      assert(nir_shaders[MESA_SHADER_TESS_EVAL]);

      pvr_tess_lower_vs(nir_shaders[MESA_SHADER_VERTEX],
                        &shader_data[MESA_SHADER_VERTEX],
                        state->vi,
                        &tess_info);
      pvr_tess_lower_tcs(nir_shaders[MESA_SHADER_TESS_CTRL],
                         &shader_data[MESA_SHADER_TESS_CTRL],
                         &tess_info);
      pvr_tess_lower_tes(nir_shaders[MESA_SHADER_TESS_EVAL],
                         &shader_data[MESA_SHADER_TESS_EVAL],
                         &tess_info);

      tess_nir[PVR_TESS_VS] = nir_shaders[MESA_SHADER_VERTEX];
      tess_data[PVR_TESS_VS] = shader_data[MESA_SHADER_VERTEX];
      tess_nir[PVR_TESS_TCS] = nir_shaders[MESA_SHADER_TESS_CTRL];
      tess_data[PVR_TESS_TCS] = shader_data[MESA_SHADER_TESS_CTRL];

      nir_shaders[MESA_SHADER_VERTEX] = nir_shaders[MESA_SHADER_TESS_EVAL];
      shader_data[MESA_SHADER_VERTEX] = shader_data[MESA_SHADER_TESS_EVAL];
      shader_data[MESA_SHADER_VERTEX].vs.to_gs =
         nir_shaders[MESA_SHADER_GEOMETRY] != NULL;
      shader_data[MESA_SHADER_VERTEX].vs.points = points;

      nir_shaders[MESA_SHADER_TESS_CTRL] = NULL;
      nir_shaders[MESA_SHADER_TESS_EVAL] = NULL;
      memset(&shader_data[MESA_SHADER_TESS_CTRL],
             0,
             sizeof(shader_data[MESA_SHADER_TESS_CTRL]));
      memset(&shader_data[MESA_SHADER_TESS_EVAL],
             0,
             sizeof(shader_data[MESA_SHADER_TESS_EVAL]));
   }

   if (build_fs_passthrough) {
      nir_shader *fs_pass = pvr_usc_fs_pfo_passthrough_nir(pco_ctx);
      ralloc_steal(shader_mem_ctx, fs_pass);
      nir_shaders[MESA_SHADER_FRAGMENT] = fs_pass;
   }

   /* Where colour write enables or coverage are dynamic state, the fragment
    * shader is also compiled for all colour writes on and coverage that is
    * left whole, from a copy made before the lowering that depends on them.
    */
   nir_shader *fs_plain_nir = NULL;
   pco_data fs_plain_data = { 0 };
   pco_shader *fs_plain = NULL;

   if (nir_shaders[MESA_SHADER_FRAGMENT] && !build_fs_passthrough &&
       fs_plain_checks) {
      fs_plain_nir =
         nir_shader_clone(shader_mem_ctx, nir_shaders[MESA_SHADER_FRAGMENT]);
      fs_plain_data = shader_data[MESA_SHADER_FRAGMENT];
   }

   nir_shader *fs_border_nir = NULL;
   pco_data fs_border_data = { 0 };
   pco_shader *fs_border_pco = NULL;
   /* The variant of a shader that samples nothing it changes is the shader
    * itself: it is not compiled again, but kept under its own key, which the
    * pipeline cache looks up.
    */
   bool fs_border_is_fs = false;

   if (nir_shaders[MESA_SHADER_FRAGMENT] && !build_fs_passthrough &&
       fs_border) {
      if (pvr_fs_may_need_border(&device->pdevice->dev_info,
                                 nir_shaders[MESA_SHADER_FRAGMENT])) {
         fs_border_nir =
            nir_shader_clone(shader_mem_ctx, nir_shaders[MESA_SHADER_FRAGMENT]);
         fs_border_data = shader_data[MESA_SHADER_FRAGMENT];
      } else {
         fs_border_is_fs = true;
      }
   }

   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      if (!nir_shaders[stage])
         continue;

      pvr_preprocess_shader_data(&shader_data[stage],
                                 nir_shaders[stage],
                                 pCreateInfo,
                                 layout,
                                 state,
                                 mrt_setup);

      const struct lower_ycbcr_state ycbcr_state = {
         .set_layout_count = layout->set_count,
         .set_layouts = layout->set_layouts,
      };
      NIR_PASS(_,
               nir_shaders[stage],
               nir_pvr_lower_ycbcr_tex,
               lookup_ycbcr_conversion,
               &ycbcr_state);
      pco_lower_nir(pco_ctx, nir_shaders[stage], &shader_data[stage]);

      pco_postprocess_nir(pco_ctx, nir_shaders[stage], &shader_data[stage]);

      /* The vertex and geometry shaders have the same shared registers,
       * which one program loads: the geometry shader's follow the vertex
       * shader's.
       */
      if (stage == MESA_SHADER_GEOMETRY) {
         shader_data[stage].common.shareds =
            MAX2(shader_data[stage].common.shareds,
                 shader_data[MESA_SHADER_VERTEX].common.shareds);
      }

      pvr_reserve_poly_params(&shader_data[stage]);

      pvr_postprocess_shader_data(&shader_data[stage],
                                  nir_shaders[stage],
                                  pCreateInfo,
                                  layout,
                                  state,
                                  mrt_setup);

      /* The geometry shader reads the vertex shader's outputs as they are
       * laid out in the common store.
       */
      if (stage == MESA_SHADER_GEOMETRY) {
         const pco_vs_data *vs_data = &shader_data[MESA_SHADER_VERTEX].vs;

         memcpy(shader_data[stage].gs.inputs,
                vs_data->varyings,
                sizeof(vs_data->varyings));
         shader_data[stage].gs.input_size = vs_data->vtxouts;
      }
   }

   if (fs_plain_nir) {
      const struct lower_ycbcr_state ycbcr_state = {
         .set_layout_count = layout->set_count,
         .set_layouts = layout->set_layouts,
      };

      pvr_preprocess_shader_data(&fs_plain_data,
                                 fs_plain_nir,
                                 pCreateInfo,
                                 layout,
                                 state,
                                 mrt_setup);

      if (fs_plain_checks & PVR_FS_PLAIN_CHECK_CWE)
         fs_plain_data.fs.meta_present.color_write_enable = false;

      fs_plain_data.fs.meta_present.coverage = pvr_fs_static_coverage(state);

      /* Draws with more samples take the other variant. */
      if (fs_plain_checks & PVR_FS_PLAIN_CHECK_SAMPLES)
         fs_plain_data.fs.rasterization_samples = 1;

      /* Draws with depth clamping or without depth clipping take the other
       * variant.
       */
      if (fs_plain_checks & PVR_FS_PLAIN_CHECK_DEPTH_CLAMP)
         fs_plain_data.fs.depth_clamp = false;

      NIR_PASS(_,
               fs_plain_nir,
               nir_pvr_lower_ycbcr_tex,
               lookup_ycbcr_conversion,
               &ycbcr_state);
      pco_lower_nir(pco_ctx, fs_plain_nir, &fs_plain_data);
      pco_postprocess_nir(pco_ctx, fs_plain_nir, &fs_plain_data);
      pvr_postprocess_shader_data(&fs_plain_data,
                                  fs_plain_nir,
                                  pCreateInfo,
                                  layout,
                                  state,
                                  mrt_setup);
   }

   if (fs_border_nir) {
      const struct lower_ycbcr_state ycbcr_state = {
         .set_layout_count = layout->set_count,
         .set_layouts = layout->set_layouts,
      };

      pvr_preprocess_shader_data(&fs_border_data,
                                 fs_border_nir,
                                 pCreateInfo,
                                 layout,
                                 state,
                                 mrt_setup);

      fs_border_data.common.fbc_border = true;

      NIR_PASS(_,
               fs_border_nir,
               nir_pvr_lower_ycbcr_tex,
               lookup_ycbcr_conversion,
               &ycbcr_state);
      pco_lower_nir(pco_ctx, fs_border_nir, &fs_border_data);
      pco_postprocess_nir(pco_ctx, fs_border_nir, &fs_border_data);
      pvr_postprocess_shader_data(&fs_border_data,
                                  fs_border_nir,
                                  pCreateInfo,
                                  layout,
                                  state,
                                  mrt_setup);
   }

   for (unsigned t = 0; t < PVR_TESS_COUNT; t++) {
      if (!tess_nir[t])
         continue;

      const struct lower_ycbcr_state ycbcr_state = {
         .set_layout_count = layout->set_count,
         .set_layouts = layout->set_layouts,
      };

      pvr_preprocess_shader_data(&tess_data[t],
                                 tess_nir[t],
                                 pCreateInfo,
                                 layout,
                                 state,
                                 mrt_setup);
      NIR_PASS(_,
               tess_nir[t],
               nir_pvr_lower_ycbcr_tex,
               lookup_ycbcr_conversion,
               &ycbcr_state);
      pco_lower_nir(pco_ctx, tess_nir[t], &tess_data[t]);
      pco_postprocess_nir(pco_ctx, tess_nir[t], &tess_data[t]);
      pvr_reserve_poly_params(&tess_data[t]);
      pvr_postprocess_shader_data(&tess_data[t],
                                  tess_nir[t],
                                  pCreateInfo,
                                  layout,
                                  state,
                                  mrt_setup);
   }

   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      pco_shader **pco = &pco_shaders[stage];

      /* Skip unused/inactive stages. */
      if (!nir_shaders[stage])
         continue;

      *pco = pco_trans_nir(pco_ctx,
                           nir_shaders[stage],
                           &shader_data[stage],
                           shader_mem_ctx);
      if (!*pco) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto out;
      }

      pco_process_ir(pco_ctx, *pco);
      pco_encode_ir(pco_ctx, *pco);
   }

   if (fs_plain_nir) {
      fs_plain =
         pco_trans_nir(pco_ctx, fs_plain_nir, &fs_plain_data, shader_mem_ctx);
      if (!fs_plain) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto out;
      }

      pco_process_ir(pco_ctx, fs_plain);
      pco_encode_ir(pco_ctx, fs_plain);
   }

   if (fs_border_nir) {
      fs_border_pco =
         pco_trans_nir(pco_ctx, fs_border_nir, &fs_border_data, shader_mem_ctx);
      if (!fs_border_pco) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto out;
      }

      pco_process_ir(pco_ctx, fs_border_pco);
      pco_encode_ir(pco_ctx, fs_border_pco);
   }

   for (unsigned t = 0; t < PVR_TESS_COUNT; t++) {
      if (!tess_nir[t])
         continue;

      tess_pco[t] =
         pco_trans_nir(pco_ctx, tess_nir[t], &tess_data[t], shader_mem_ctx);
      if (!tess_pco[t]) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto out;
      }

      pco_process_ir(pco_ctx, tess_pco[t]);
      pco_encode_ir(pco_ctx, tess_pco[t]);
   }

   if (gfx_pipeline->base.pipeline_flags &
       VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) {
      gfx_pipeline->vs_nir_str =
         nir_shader_as_str(nir_shaders[MESA_SHADER_VERTEX], NULL);

      if (nir_shaders[MESA_SHADER_GEOMETRY]) {
         gfx_pipeline->gs_nir_str =
            nir_shader_as_str(nir_shaders[MESA_SHADER_GEOMETRY], NULL);
      }

      if (*fs) {
         gfx_pipeline->fs_nir_str =
            nir_shader_as_str(nir_shaders[MESA_SHADER_FRAGMENT], NULL);
      }
   }

   const nir_xfb_info *vs_xfb_info = pco_shader_data(*vs)->vs.xfb_info;
   const uint32_t vs_xfb_info_size =
      vs_xfb_info ? nir_xfb_info_size(vs_xfb_info->output_count) : 0;

   vs_extra = ralloc_size(shader_mem_ctx, sizeof(*vs_extra) + vs_xfb_info_size);
   if (!vs_extra)
      goto err_out_of_memory;

   vs_extra->xfb_info_size = vs_xfb_info_size;
   if (vs_xfb_info_size)
      memcpy(vs_extra + 1, vs_xfb_info, vs_xfb_info_size);

   shaders[PVR_GFX_SHADER_VS] =
      pvr_shader_create(device,
                        keys[PVR_GFX_SHADER_VS],
                        *vs,
                        vs_extra,
                        sizeof(*vs_extra) + vs_xfb_info_size);
   if (!shaders[PVR_GFX_SHADER_VS])
      goto err_out_of_memory;

   /* The cached copy has the info in its extra data. */
   shaders[PVR_GFX_SHADER_VS]->data.vs.xfb_info = NULL;

   if (pco_shaders[MESA_SHADER_GEOMETRY]) {
      const nir_xfb_info *gs_xfb_info =
         pco_shader_data(pco_shaders[MESA_SHADER_GEOMETRY])->gs.vs.xfb_info;
      const uint32_t gs_xfb_info_size =
         gs_xfb_info ? nir_xfb_info_size(gs_xfb_info->output_count) : 0;
      struct pvr_vs_shader_extra *gs_extra =
         ralloc_size(shader_mem_ctx, sizeof(*gs_extra) + gs_xfb_info_size);
      if (!gs_extra)
         goto err_out_of_memory;

      gs_extra->xfb_info_size = gs_xfb_info_size;
      if (gs_xfb_info_size)
         memcpy(gs_extra + 1, gs_xfb_info, gs_xfb_info_size);

      shaders[PVR_GFX_SHADER_GS] =
         pvr_shader_create(device,
                           keys[PVR_GFX_SHADER_GS],
                           pco_shaders[MESA_SHADER_GEOMETRY],
                           gs_extra,
                           sizeof(*gs_extra) + gs_xfb_info_size);
      if (!shaders[PVR_GFX_SHADER_GS])
         goto err_out_of_memory;

      shaders[PVR_GFX_SHADER_GS]->data.gs.vs.xfb_info = NULL;
   }

   if (*fs) {
      pvr_fs_shader_extra_init(&fs_extra, nir_shaders[MESA_SHADER_FRAGMENT]);
      shaders[PVR_GFX_SHADER_FS] = pvr_shader_create(device,
                                                     keys[PVR_GFX_SHADER_FS],
                                                     *fs,
                                                     &fs_extra,
                                                     sizeof(fs_extra));
      if (!shaders[PVR_GFX_SHADER_FS])
         goto err_out_of_memory;

      if (fs_border_is_fs) {
         shaders[PVR_GFX_SHADER_FS_BORDER] =
            pvr_shader_create(device,
                              keys[PVR_GFX_SHADER_FS_BORDER],
                              *fs,
                              &fs_extra,
                              sizeof(fs_extra));
         if (!shaders[PVR_GFX_SHADER_FS_BORDER])
            goto err_out_of_memory;
      }
   }

   if (tess_pco[PVR_TESS_VS]) {
      shaders[PVR_GFX_SHADER_TESS_VS] =
         pvr_shader_create(device,
                           keys[PVR_GFX_SHADER_TESS_VS],
                           tess_pco[PVR_TESS_VS],
                           NULL,
                           0);
      if (!shaders[PVR_GFX_SHADER_TESS_VS])
         goto err_out_of_memory;

      shaders[PVR_GFX_SHADER_TCS] = pvr_shader_create(device,
                                                      keys[PVR_GFX_SHADER_TCS],
                                                      tess_pco[PVR_TESS_TCS],
                                                      &tess_info,
                                                      sizeof(tess_info));
      if (!shaders[PVR_GFX_SHADER_TCS])
         goto err_out_of_memory;
   }

   if (fs_plain) {
      pvr_fs_shader_extra_init(&fs_extra, fs_plain_nir);
      shaders[PVR_GFX_SHADER_FS_PLAIN] =
         pvr_shader_create(device,
                           keys[PVR_GFX_SHADER_FS_PLAIN],
                           fs_plain,
                           &fs_extra,
                           sizeof(fs_extra));
      if (!shaders[PVR_GFX_SHADER_FS_PLAIN])
         goto err_out_of_memory;
   }

   if (fs_border_pco) {
      pvr_fs_shader_extra_init(&fs_extra, fs_border_nir);
      shaders[PVR_GFX_SHADER_FS_BORDER] =
         pvr_shader_create(device,
                           keys[PVR_GFX_SHADER_FS_BORDER],
                           fs_border_pco,
                           &fs_extra,
                           sizeof(fs_extra));
      if (!shaders[PVR_GFX_SHADER_FS_BORDER])
         goto err_out_of_memory;
   }

   goto out;

err_out_of_memory:
   result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   for (unsigned s = 0; s < PVR_GFX_SHADER_COUNT; s++) {
      if (shaders[s]) {
         pvr_shader_unref(device, shaders[s]);
         shaders[s] = NULL;
      }
   }

out:
   ralloc_free(shader_data[MESA_SHADER_VERTEX].vs.xfb_info);
   ralloc_free(shader_data[MESA_SHADER_GEOMETRY].gs.vs.xfb_info);
   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage)
      pvr_pipeline_destroy_shader_data(&shader_data[stage]);
   for (unsigned t = 0; t < PVR_TESS_COUNT; t++)
      pvr_pipeline_destroy_shader_data(&tess_data[t]);
   pvr_pipeline_destroy_shader_data(&fs_plain_data);
   pvr_pipeline_destroy_shader_data(&fs_border_data);
   ralloc_free(shader_mem_ctx);
   return result;
}

/* Takes the shaders from the cache or compiles them, and uploads them and the
 * PDS programs.
 */
static VkResult
pvr_graphics_pipeline_compile(struct pvr_device *const device,
                              struct vk_pipeline_cache *cache,
                              const VkGraphicsPipelineCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *const allocator,
                              struct pvr_graphics_pipeline *const gfx_pipeline,
                              const struct vk_graphics_pipeline_state *state)
{
   const VkPipelineCreateFlags2KHR flags = gfx_pipeline->base.pipeline_flags;
   /* The internal representations exist only while compiling. */
   const bool use_cache =
      !(flags & VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR);
   struct vk_pipeline_layout *layout = gfx_pipeline->base.layout;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   VkResult result;

   struct pvr_vertex_shader_state *vertex_state =
      &gfx_pipeline->shader_state.vertex;
   struct pvr_fragment_shader_state *fragment_state =
      &gfx_pipeline->shader_state.fragment;
   struct usc_mrt_setup mrt_setup = { 0 };

   if (!pCreateInfo->renderPass) {
      const struct vk_render_pass_state *rp = state->rp;
      VkFormat attachment_formats[rp->color_attachment_count];
      uint32_t mrt_attachment_map[rp->color_attachment_count];
      struct usc_mrt_setup mrt_setup_tmp = { 0 };
      uint32_t mrt_count = 0;

      for (uint32_t i = 0; i < rp->color_attachment_count; i++) {
         if (rp->color_attachment_formats[i] == VK_FORMAT_UNDEFINED) {
            mrt_attachment_map[i] = VK_ATTACHMENT_UNUSED;
            attachment_formats[mrt_count] = VK_FORMAT_UNDEFINED;
            continue;
         }

         mrt_attachment_map[i] = mrt_count;
         attachment_formats[mrt_count++] = rp->color_attachment_formats[i];
      }

      result = pvr_arch_init_usc_mrt_setup(device,
                                           mrt_count,
                                           attachment_formats,
                                           &mrt_setup_tmp);
      if (result != VK_SUCCESS)
         return result;

      result =
         pvr_arch_mrt_setup_partial_init(device,
                                         &mrt_setup,
                                         rp->color_attachment_count,
                                         mrt_setup_tmp.num_output_regs,
                                         mrt_setup_tmp.num_tile_buffers);
      if (result != VK_SUCCESS) {
         pvr_arch_destroy_mrt_setup(device, &mrt_setup_tmp);
         return result;
      }

      for (uint32_t i = 0; i < rp->color_attachment_count; i++) {
         if (mrt_attachment_map[i] != VK_ATTACHMENT_UNUSED) {
            memcpy(&mrt_setup.mrt_resources[i],
                   &mrt_setup_tmp.mrt_resources[mrt_attachment_map[i]],
                   sizeof(mrt_setup_tmp.mrt_resources[0]));
         }
      }

      pvr_arch_destroy_mrt_setup(device, &mrt_setup_tmp);
   }

   struct pvr_pds_vertex_dma vtx_dma_descriptions[PVR_MAX_VERTEX_ATTRIB_DMAS];
   uint32_t vtx_dma_count = 0;

   /* Check if the fragment passthrough shader should be built. */
   const bool has_fs =
      gfx_pipeline->stage_indices[MESA_SHADER_FRAGMENT] != ~0;
   const bool build_fs_passthrough =
      pvr_build_fs_passthrough(!has_fs, &device->pdevice->dev_info);
   const uint32_t fs_plain_checks = pvr_fs_plain_checks(state);
   /* The border variant corrects compressed images, and ETC2 on cores whose
    * texture unit has no enhanced border colours.
    */
   const bool fs_border = p_atomic_read(&device->border_samplers) &&
                          (pvr_device_compresses(device) ||
                           !PVR_HAS_FEATURE(&device->pdevice->dev_info,
                                            tpu_border_colour_enhanced));
   const bool wanted[PVR_GFX_SHADER_COUNT] = {
      [PVR_GFX_SHADER_VS] = true,
      [PVR_GFX_SHADER_GS] = gfx_pipeline->stage_indices[MESA_SHADER_GEOMETRY] !=
                            ~0,
      [PVR_GFX_SHADER_FS] = has_fs || build_fs_passthrough,
      [PVR_GFX_SHADER_FS_PLAIN] = has_fs && fs_plain_checks,
      [PVR_GFX_SHADER_FS_BORDER] = has_fs && fs_border,
      [PVR_GFX_SHADER_TESS_VS] =
         gfx_pipeline->stage_indices[MESA_SHADER_TESS_CTRL] != ~0,
      [PVR_GFX_SHADER_TCS] =
         gfx_pipeline->stage_indices[MESA_SHADER_TESS_CTRL] != ~0,
   };
   const VkPipelineCreationFeedbackCreateInfo *creation_feedback =
      vk_find_struct_const(pCreateInfo->pNext,
                           PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
   VkPipelineCreationFeedback feedback = {
      .flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT,
   };
   const int64_t start = os_time_get_nano();
   struct pvr_shader *shaders[PVR_GFX_SHADER_COUNT] = { 0 };
   blake3_hash keys[PVR_GFX_SHADER_COUNT];
   blake3_hash pipeline_key;
   bool application_cache_hit = use_cache;
   bool found = use_cache;

   pvr_graphics_pipeline_key(device,
                             pCreateInfo,
                             gfx_pipeline,
                             state,
                             &mrt_setup,
                             pipeline_key);

   for (unsigned s = 0; s < PVR_GFX_SHADER_COUNT; s++) {
      pvr_gfx_shader_key(pipeline_key, s, keys[s]);

      if (found && wanted[s]) {
         bool hit;

         shaders[s] = pvr_shader_lookup(device, cache, keys[s], &hit);
         found = shaders[s] != NULL;
         application_cache_hit &= hit;
      }
   }

   /* A fragment shader that reads gl_PrimitiveID without a geometry shader
    * has one that the driver added (pvr_needs_prim_id_gs()).
    */
   if (found && !wanted[PVR_GFX_SHADER_GS] && shaders[PVR_GFX_SHADER_FS]) {
      const struct pvr_fs_shader_extra *fs_extra =
         shaders[PVR_GFX_SHADER_FS]->extra;

      if ((fs_extra->inputs_read & VARYING_BIT_PRIMITIVE_ID) &&
          gfx_pipeline->stage_indices[MESA_SHADER_TESS_CTRL] == ~0) {
         bool hit;

         shaders[PVR_GFX_SHADER_GS] =
            pvr_shader_lookup(device, cache, keys[PVR_GFX_SHADER_GS], &hit);
         found = shaders[PVR_GFX_SHADER_GS] != NULL;
         application_cache_hit &= hit;
      }
   }

   if (found && application_cache_hit) {
      feedback.flags |=
         VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT;
   }

   if (!found) {
      for (unsigned s = 0; s < PVR_GFX_SHADER_COUNT; s++) {
         if (shaders[s]) {
            pvr_shader_unref(device, shaders[s]);
            shaders[s] = NULL;
         }
      }

      if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) {
         result = VK_PIPELINE_COMPILE_REQUIRED;
         goto err_free_debug_info;
      }

      result = pvr_graphics_shaders_compile(device,
                                            pCreateInfo,
                                            gfx_pipeline,
                                            state,
                                            &mrt_setup,
                                            build_fs_passthrough,
                                            fs_plain_checks,
                                            fs_border,
                                            keys,
                                            shaders);
      if (result != VK_SUCCESS)
         goto err_free_debug_info;

      for (unsigned s = 0; s < PVR_GFX_SHADER_COUNT; s++) {
         if (use_cache && shaders[s])
            shaders[s] = pvr_shader_add(device, cache, shaders[s]);
      }
   }

   if (!pCreateInfo->renderPass)
      pvr_arch_destroy_mrt_setup(device, &mrt_setup);

   const struct pvr_shader *vs = shaders[PVR_GFX_SHADER_VS];
   const struct pvr_shader *fs = shaders[PVR_GFX_SHADER_FS];
   const struct pvr_shader *fs_plain = shaders[PVR_GFX_SHADER_FS_PLAIN];
   const struct pvr_shader *fs_border_shader =
      shaders[PVR_GFX_SHADER_FS_BORDER];
   const struct pvr_vs_shader_extra *vs_extra = vs->extra;

   assert(vs->extra_size == sizeof(*vs_extra) + vs_extra->xfb_info_size);

   pvr_vertex_state_save(gfx_pipeline, vs);
   gfx_pipeline->vs_data.vs.xfb_info = pvr_vs_shader_extra_xfb_info(vs_extra);

   if (flags & VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR) {
      gfx_pipeline->vs_stats = vk_zalloc2(&device->vk.alloc,
                                          allocator,
                                          sizeof(*gfx_pipeline->vs_stats),
                                          8,
                                          VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

      if (!gfx_pipeline->vs_stats) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_unref_shaders;
      }

      *gfx_pipeline->vs_stats = vs->stats;
   }

   if (shaders[PVR_GFX_SHADER_GS] &&
       (flags & VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR)) {
      gfx_pipeline->gs_stats = vk_zalloc2(&device->vk.alloc,
                                          allocator,
                                          sizeof(*gfx_pipeline->gs_stats),
                                          8,
                                          VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

      if (!gfx_pipeline->gs_stats) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_unref_shaders;
      }

      *gfx_pipeline->gs_stats = shaders[PVR_GFX_SHADER_GS]->stats;
   }

   pvr_graphics_pipeline_setup_vertex_dma(gfx_pipeline,
                                          pCreateInfo->pVertexInputState,
                                          state->vi,
                                          vtx_dma_descriptions,
                                          &vtx_dma_count);

   result = pvr_gpu_upload_usc(device,
                               vs->binary,
                               vs->binary_size,
                               cache_line_size,
                               &vertex_state->shader_bo);
   if (result != VK_SUCCESS)
      goto err_unref_shaders;

   if (shaders[PVR_GFX_SHADER_TCS]) {
      const struct pvr_shader *tess_vs = shaders[PVR_GFX_SHADER_TESS_VS];
      const struct pvr_shader *tcs = shaders[PVR_GFX_SHADER_TCS];

      assert(tcs->extra_size == sizeof(gfx_pipeline->tess));
      memcpy(&gfx_pipeline->tess, tcs->extra, sizeof(gfx_pipeline->tess));

      gfx_pipeline->tess_vs.cs_data = tess_vs->data;
      result = pvr_compute_state_init(device,
                                      allocator,
                                      layout,
                                      tess_vs,
                                      &gfx_pipeline->tess_vs);
      if (result != VK_SUCCESS)
         goto err_free_vertex_bo;

      gfx_pipeline->tess_tcs.cs_data = tcs->data;
      result = pvr_compute_state_init(device,
                                      allocator,
                                      layout,
                                      tcs,
                                      &gfx_pipeline->tess_tcs);
      if (result != VK_SUCCESS) {
         pvr_compute_state_finish(device, allocator, &gfx_pipeline->tess_vs);
         goto err_free_vertex_bo;
      }

      gfx_pipeline->has_tess = true;
   }

   if (shaders[PVR_GFX_SHADER_GS]) {
      const struct pvr_shader *gs = shaders[PVR_GFX_SHADER_GS];
      const struct pvr_vs_shader_extra *gs_extra = gs->extra;

      result = pvr_geometry_state_init(device, allocator, gfx_pipeline, gs);
      if (result != VK_SUCCESS)
         goto err_free_vertex_bo;

      assert(gs->extra_size == sizeof(*gs_extra) + gs_extra->xfb_info_size);
      gfx_pipeline->gs_data.gs.vs.xfb_info =
         pvr_vs_shader_extra_xfb_info(gs_extra);
   }

   result = pvr_pipeline_xfb_shader_state_init(device, gfx_pipeline, allocator);
   if (result != VK_SUCCESS)
      goto err_free_vertex_bo;

   /* They pointed into the cached vertex and geometry shaders, which the
    * pipeline does not keep.
    */
   gfx_pipeline->vs_data.vs.xfb_info = NULL;
   gfx_pipeline->gs_data.gs.vs.xfb_info = NULL;

   if (fs) {
      result = pvr_fragment_state_init(device,
                                       allocator,
                                       gfx_pipeline,
                                       layout,
                                       fragment_state,
                                       &gfx_pipeline->fs_data,
                                       fs);
      if (result != VK_SUCCESS)
         goto err_free_pipeline_xfb_state;

      fragment_state->is_passthrough = build_fs_passthrough;

      if (flags & VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR) {
         gfx_pipeline->fs_stats = vk_zalloc2(&device->vk.alloc,
                                             allocator,
                                             sizeof(*gfx_pipeline->fs_stats),
                                             8,
                                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

         if (!gfx_pipeline->fs_stats) {
            result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto err_free_fragment_state;
         }

         *gfx_pipeline->fs_stats = fs->stats;
      }
   }

   if (fs_plain) {
      result = pvr_fragment_state_init(device,
                                       allocator,
                                       gfx_pipeline,
                                       layout,
                                       &gfx_pipeline->shader_state.fragment_plain,
                                       &gfx_pipeline->fs_plain_data,
                                       fs_plain);
      if (result != VK_SUCCESS)
         goto err_free_fragment_state;

      gfx_pipeline->has_fs_plain = true;
      gfx_pipeline->fs_plain_checks = fs_plain_checks;

      for (unsigned i = 0; i < MESA_VK_MAX_COLOR_ATTACHMENTS; i++) {
         if (gfx_pipeline->fs_data.fs.outputs[FRAG_RESULT_DATA0 + i].count)
            gfx_pipeline->fs_plain_cwe_mask |= BITFIELD_BIT(i);
      }
   }

   /* A variant that is the shader itself needs no state of its own: draws
    * take the shader's.
    */
   const bool fs_border_own =
      fs_border_shader && !(fs && pvr_shader_same_code(fs_border_shader, fs));

   if (fs_border_own) {
      result =
         pvr_fragment_state_init(device,
                                 allocator,
                                 gfx_pipeline,
                                 layout,
                                 &gfx_pipeline->shader_state.fragment_border,
                                 &gfx_pipeline->fs_border_data,
                                 fs_border_shader);
      if (result != VK_SUCCESS)
         goto err_free_fragment_state;

      gfx_pipeline->has_fs_border = true;
   }

   result = pvr_pds_vertex_attrib_programs_create_and_upload(
      device,
      allocator,
      &gfx_pipeline->vs_data,
      vtx_dma_descriptions,
      vtx_dma_count,
      &vertex_state->pds_attrib_programs);
   if (result != VK_SUCCESS)
      goto err_free_fragment_state;

   result = pvr_pds_descriptor_program_create_and_upload(
      device,
      allocator,
      layout,
      MESA_SHADER_VERTEX,
      &gfx_pipeline->vs_data,
      vs,
      gfx_pipeline->has_gs ? &gfx_pipeline->gs_data : NULL,
      shaders[PVR_GFX_SHADER_GS],
      &vertex_state->descriptor_state);
   if (result != VK_SUCCESS)
      goto err_free_vertex_attrib_program;

   /* FIXME: When the temp_buffer_total_size is non-zero we need to allocate a
    * scratch buffer for both vertex and fragment stage.
    * Figure out the best place to do this.
    */
   /* assert(pvr_pds_descriptor_program_variables.temp_buff_total_size == 0); */
   /* TODO: Implement spilling with the above. */

   for (unsigned s = 0; s < PVR_GFX_SHADER_COUNT; s++) {
      if (shaders[s])
         pvr_shader_unref(device, shaders[s]);
   }

   feedback.duration = os_time_get_nano() - start;
   if (creation_feedback) {
      *creation_feedback->pPipelineCreationFeedback = feedback;

      /* The stages are compiled together, or found together. */
      for (uint32_t i = 0; i < creation_feedback->pipelineStageCreationFeedbackCount;
           i++) {
         creation_feedback->pPipelineStageCreationFeedbacks[i] = feedback;
      }
   }

   return VK_SUCCESS;

err_free_vertex_attrib_program:
   for (uint32_t i = 0; i < ARRAY_SIZE(vertex_state->pds_attrib_programs);
        i++) {
      struct pvr_pds_attrib_program *const attrib_program =
         &vertex_state->pds_attrib_programs[i];

      pvr_pds_vertex_attrib_program_destroy(device, allocator, attrib_program);
   }
err_free_fragment_state:
   if (gfx_pipeline->has_fs_border) {
      pvr_fragment_state_finish(device,
                                allocator,
                                &gfx_pipeline->shader_state.fragment_border);
   }
   if (gfx_pipeline->has_fs_plain) {
      pvr_fragment_state_finish(device,
                                allocator,
                                &gfx_pipeline->shader_state.fragment_plain);
   }
   pvr_fragment_state_finish(device, allocator, fragment_state);
err_free_pipeline_xfb_state:
   pvr_pipeline_xfb_shader_state_fini(device, gfx_pipeline, allocator);
err_free_vertex_bo:
   if (gfx_pipeline->has_tess) {
      pvr_compute_state_finish(device, allocator, &gfx_pipeline->tess_tcs);
      pvr_compute_state_finish(device, allocator, &gfx_pipeline->tess_vs);
      gfx_pipeline->has_tess = false;
   }
   pvr_bo_suballoc_free(vertex_state->shader_bo);
err_unref_shaders:
   for (unsigned s = 0; s < PVR_GFX_SHADER_COUNT; s++) {
      if (shaders[s])
         pvr_shader_unref(device, shaders[s]);
   }
err_free_debug_info:
   if (!pCreateInfo->renderPass)
      pvr_arch_destroy_mrt_setup(device, &mrt_setup);
   ralloc_free((void *)gfx_pipeline->fs_nir_str);
   gfx_pipeline->fs_nir_str = NULL;
   ralloc_free((void *)gfx_pipeline->vs_nir_str);
   gfx_pipeline->vs_nir_str = NULL;
   ralloc_free((void *)gfx_pipeline->gs_nir_str);
   gfx_pipeline->gs_nir_str = NULL;
   vk_free2(&device->vk.alloc, allocator, gfx_pipeline->fs_stats);
   gfx_pipeline->fs_stats = NULL;
   vk_free2(&device->vk.alloc, allocator, gfx_pipeline->gs_stats);
   gfx_pipeline->gs_stats = NULL;
   vk_free2(&device->vk.alloc, allocator, gfx_pipeline->vs_stats);
   gfx_pipeline->vs_stats = NULL;
   return result;
}

static void
pvr_rendering_info_setup(const VkGraphicsPipelineCreateInfo *const info,
                         struct vk_multiview_state *mv,
                         struct vk_render_pass_state *rp)
{
   const VkPipelineRenderingCreateInfo *ri =
      vk_find_struct_const(info->pNext, PIPELINE_RENDERING_CREATE_INFO);

   if (!ri) {
      /* From the Vulkan spec for VkPipelineRenderingCreateInfo:
       *
       *    "if this structure is not specified, and the pipeline does not
       * include a VkRenderPass, viewMask and colorAttachmentCount are 0, and
       *     depthAttachmentFormat and stencilAttachmentFormat are
       *     VK_FORMAT_UNDEFINED.
       */
      *mv = (struct vk_multiview_state) {
         .view_mask = 0,
      };
      *rp = (struct vk_render_pass_state){
         .attachments = 0,
         .color_attachment_count = 0,
         .depth_attachment_format = VK_FORMAT_UNDEFINED,
         .stencil_attachment_format = VK_FORMAT_UNDEFINED,
      };

      return;
   }

   mv->view_mask = ri->viewMask;
   rp->attachments = 0;

   rp->color_attachment_count = ri->colorAttachmentCount;
   for (int i = 0; i < ri->colorAttachmentCount; i++) {
      rp->color_attachment_formats[i] = ri->pColorAttachmentFormats[i];
      if (rp->color_attachment_formats[i] != VK_FORMAT_UNDEFINED)
         rp->attachments |= MESA_VK_RP_ATTACHMENT_COLOR_BIT(i);
   }

   rp->depth_attachment_format = ri->depthAttachmentFormat;
   if (ri->depthAttachmentFormat != VK_FORMAT_UNDEFINED)
      rp->attachments |= MESA_VK_RP_ATTACHMENT_DEPTH_BIT;

   rp->stencil_attachment_format = ri->stencilAttachmentFormat;
   if (ri->stencilAttachmentFormat != VK_FORMAT_UNDEFINED)
      rp->attachments |= MESA_VK_RP_ATTACHMENT_STENCIL_BIT;
}

static void
pvr_create_renderpass_state(const VkGraphicsPipelineCreateInfo *const info,
                            struct vk_multiview_state *mv,
                            struct vk_render_pass_state *rp)
{
   if (!info->renderPass)
      return pvr_rendering_info_setup(info, mv, rp);

   VK_FROM_HANDLE(pvr_render_pass, pass, info->renderPass);
   const struct pvr_render_subpass *const subpass =
      &pass->subpasses[info->subpass];
   enum vk_rp_attachment_flags attachments = 0;

   assert(info->subpass < pass->subpass_count);

   for (uint32_t i = 0; i < subpass->color_count; i++) {
      if (subpass->color_attachments[i] == VK_ATTACHMENT_UNUSED)
         continue;

      if (pass->attachments[subpass->color_attachments[i]].aspects)
         attachments |= MESA_VK_RP_ATTACHMENT_COLOR_0_BIT << i;
   }

   if (subpass->depth_stencil_attachment != VK_ATTACHMENT_UNUSED) {
      VkImageAspectFlags ds_aspects =
         pass->attachments[subpass->depth_stencil_attachment].aspects;
      if (ds_aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
         attachments |= MESA_VK_RP_ATTACHMENT_DEPTH_BIT;
      if (ds_aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
         attachments |= MESA_VK_RP_ATTACHMENT_STENCIL_BIT;
   }

   *rp = (struct vk_render_pass_state){
      .attachments = attachments,
   };
   *mv = (struct vk_multiview_state){
      .view_mask = subpass->view_mask,
   };
}

static VkResult
pvr_graphics_pipeline_init(struct pvr_device *device,
                           struct vk_pipeline_cache *cache,
                           const VkGraphicsPipelineCreateInfo *pCreateInfo,
                           const VkAllocationCallbacks *allocator,
                           struct pvr_graphics_pipeline *gfx_pipeline)
{
   struct vk_dynamic_graphics_state *const dynamic_state =
      &gfx_pipeline->dynamic_state;
   struct vk_graphics_pipeline_all_state all_state;
   struct vk_graphics_pipeline_state state = { 0 };
   struct vk_multiview_state mv_state;
   struct vk_render_pass_state rp_state;
   VkResult result;

   gfx_pipeline->base.pipeline_flags =
      vk_graphics_pipeline_create_flags(pCreateInfo);

   pvr_create_renderpass_state(pCreateInfo, &mv_state, &rp_state);

   pvr_pipeline_init(device,
                     PVR_PIPELINE_TYPE_GRAPHICS,
                     vk_graphics_pipeline_create_flags(pCreateInfo),
                     pCreateInfo->layout,
                     &gfx_pipeline->base);

   result = vk_graphics_pipeline_state_fill(&device->vk,
                                            &state,
                                            pCreateInfo,
                                            &mv_state,
                                            &rp_state,
                                            0,
                                            &all_state,
                                            NULL,
                                            0,
                                            NULL);
   if (result != VK_SUCCESS)
      goto err_pipeline_finish;

   vk_dynamic_graphics_state_init(dynamic_state);

   /* Load static state into base dynamic state holder. */
   vk_dynamic_graphics_state_fill(dynamic_state, &state);

   /* The value of ms.rasterization_samples is undefined when
    * rasterizer_discard_enable is set, but we need a specific value.
    * Fill that in here.
    */
   if (state.rs->rasterizer_discard_enable)
      dynamic_state->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;

   memset(gfx_pipeline->stage_indices, ~0, sizeof(gfx_pipeline->stage_indices));

   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      VkShaderStageFlagBits vk_stage = pCreateInfo->pStages[i].stage;
      mesa_shader_stage gl_stage = vk_to_mesa_shader_stage(vk_stage);
      /* From the Vulkan 1.2.192 spec for VkPipelineShaderStageCreateInfo:
       *
       *    "stage must not be VK_SHADER_STAGE_ALL_GRAPHICS,
       *    or VK_SHADER_STAGE_ALL."
       *
       * So we don't handle that.
       *
       * We also don't handle VK_SHADER_STAGE_TESSELLATION_* and
       * VK_SHADER_STAGE_GEOMETRY_BIT stages as 'tessellationShader' and
       * 'geometryShader' are set to false in the VkPhysicalDeviceFeatures
       * structure returned by the driver.
       */
      switch (pCreateInfo->pStages[i].stage) {
      case VK_SHADER_STAGE_VERTEX_BIT:
      case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
      case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
      case VK_SHADER_STAGE_GEOMETRY_BIT:
      case VK_SHADER_STAGE_FRAGMENT_BIT:
         gfx_pipeline->stage_indices[gl_stage] = i;
         break;
      default:
         UNREACHABLE("Unsupported stage.");
      }
   }

   /* Compiles and uploads shaders and PDS programs. */
   result = pvr_graphics_pipeline_compile(device,
                                          cache,
                                          pCreateInfo,
                                          allocator,
                                          gfx_pipeline,
                                          &state);
   if (result != VK_SUCCESS)
      goto err_pipeline_finish;

   return VK_SUCCESS;

err_pipeline_finish:
   pvr_pipeline_finish(device, &gfx_pipeline->base);

   return result;
}

/* If allocator == NULL, the internal one will be used. */
static VkResult
pvr_graphics_pipeline_create(struct pvr_device *device,
                             struct vk_pipeline_cache *cache,
                             const VkGraphicsPipelineCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *allocator,
                             VkPipeline *const pipeline_out)
{
   struct pvr_graphics_pipeline *gfx_pipeline;
   VkResult result;

   gfx_pipeline = vk_zalloc2(&device->vk.alloc,
                             allocator,
                             sizeof(*gfx_pipeline),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!gfx_pipeline)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Compiles and uploads shaders and PDS programs too. */
   result = pvr_graphics_pipeline_init(device,
                                       cache,
                                       pCreateInfo,
                                       allocator,
                                       gfx_pipeline);
   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, allocator, gfx_pipeline);
      return result;
   }

   *pipeline_out = pvr_pipeline_to_handle(&gfx_pipeline->base);

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(CreateGraphicsPipelines)(
   VkDevice _device,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkGraphicsPipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result = VK_SUCCESS;

   uint32_t i = 0;
   for (; i < createInfoCount; i++) {
      const VkResult local_result =
         pvr_graphics_pipeline_create(device,
                                      cache,
                                      &pCreateInfos[i],
                                      pAllocator,
                                      &pPipelines[i]);
      if (local_result != VK_SUCCESS) {
         result = local_result;
         pPipelines[i] = VK_NULL_HANDLE;

         if (vk_graphics_pipeline_create_flags(&pCreateInfos[i]) &
             VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR) {
            i++;
            break;
         }
      }
   }

   for (; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   return result;
}

/*****************************************************************************
   Other functions
*****************************************************************************/

void PVR_PER_ARCH(DestroyPipeline)(VkDevice _device,
                                   VkPipeline _pipeline,
                                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_pipeline, pipeline, _pipeline);
   VK_FROM_HANDLE(pvr_device, device, _device);

   if (!pipeline)
      return;

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      pvr_graphics_pipeline_destroy(device, pAllocator, gfx_pipeline);
      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      struct pvr_compute_pipeline *const compute_pipeline =
         to_pvr_compute_pipeline(pipeline);

      pvr_compute_pipeline_destroy(device, pAllocator, compute_pipeline);
      break;
   }

   default:
      UNREACHABLE("Unknown pipeline type.");
   }
}

/* The stage of a graphics pipeline's executable: vertex, geometry where there
 * is one, then fragment where there is one.
 */
static mesa_shader_stage
pvr_graphics_executable_stage(const struct pvr_graphics_pipeline *gfx_pipeline,
                              uint32_t index)
{
   static const mesa_shader_stage stages[] = {
      MESA_SHADER_VERTEX,
      MESA_SHADER_GEOMETRY,
      MESA_SHADER_FRAGMENT,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++) {
      if (gfx_pipeline->stage_indices[stages[i]] == ~0 &&
          stages[i] != MESA_SHADER_VERTEX)
         continue;

      if (!index--)
         return stages[i];
   }

   UNREACHABLE("Invalid executable index.");
}

static uint32_t pvr_get_executable_count(struct pvr_pipeline *pipeline)
{
   uint32_t exe_count = 0;

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
         size_t stage_index = gfx_pipeline->stage_indices[stage];

         if (stage_index != ~0)
            exe_count++;
      }
      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      /* Compute pipelines always only have one executable. */
      exe_count = 1;
      break;
   }

   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return exe_count;
}

VkResult PVR_PER_ARCH(GetPipelineExecutableStatisticsKHR)(
   UNUSED VkDevice _device,
   const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pStatisticCount,
   VkPipelineExecutableStatisticKHR *pStatistics)
{
   VK_FROM_HANDLE(pvr_pipeline, pipeline, pExecutableInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR,
                          out,
                          pStatistics,
                          pStatisticCount);

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      switch (pvr_graphics_executable_stage(gfx_pipeline,
                                            pExecutableInfo->executableIndex)) {
      case MESA_SHADER_VERTEX:
         if (gfx_pipeline->vs_stats)
            vk_add_pvr_stats(out, gfx_pipeline->vs_stats);
         break;
      case MESA_SHADER_GEOMETRY:
         if (gfx_pipeline->gs_stats)
            vk_add_pvr_stats(out, gfx_pipeline->gs_stats);
         break;
      default:
         if (gfx_pipeline->fs_stats)
            vk_add_pvr_stats(out, gfx_pipeline->fs_stats);
         break;
      }
      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      struct pvr_compute_pipeline *const compute_pipeline =
         to_pvr_compute_pipeline(pipeline);

      assert(pExecutableInfo->executableIndex == 0);
      if (compute_pipeline->cs_stats)
         vk_add_pvr_stats(out, compute_pipeline->cs_stats);
      break;
   }

   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return vk_outarray_status(&out);
}

VkResult PVR_PER_ARCH(GetPipelineExecutablePropertiesKHR)(
   VkDevice _device,
   const VkPipelineInfoKHR *pPipelineInfo,
   uint32_t *pExecutableCount,
   VkPipelineExecutablePropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_pipeline, pipeline, pPipelineInfo->pipeline);
   ASSERTED uint32_t actualExeCount = pvr_get_executable_count(pipeline);

   /* Due to individual shaders currently being stored as individual members
    * of pvr_graphics_pipeline, if support is added for a new shader stage,
    * this code will need to be updated.
    */
   assert(actualExeCount >= 1 && actualExeCount <= 3);

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR,
                          out,
                          pProperties,
                          pExecutableCount);

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                &out,
                                vertProps) {
         vertProps->stages |= VK_SHADER_STAGE_VERTEX_BIT;
         VK_COPY_STR(vertProps->name, "vertex");
         VK_COPY_STR(vertProps->description, "Vulkan Vertex Shader");
         vertProps->subgroupSize = device->pdevice->vk.properties.subgroupSize;
      }

      if (gfx_pipeline->stage_indices[MESA_SHADER_GEOMETRY] != ~0) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   geomProps) {
            geomProps->stages |= VK_SHADER_STAGE_GEOMETRY_BIT;
            VK_COPY_STR(geomProps->name, "geometry");
            VK_COPY_STR(geomProps->description, "Vulkan Geometry Shader");
            geomProps->subgroupSize =
               device->pdevice->vk.properties.subgroupSize;
         }
      }

      if (gfx_pipeline->stage_indices[MESA_SHADER_FRAGMENT] != ~0) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   fragProps) {
            fragProps->stages |= VK_SHADER_STAGE_FRAGMENT_BIT;
            VK_COPY_STR(fragProps->name, "fragment");
            VK_COPY_STR(fragProps->description, "Vulkan Fragment Shader");
            fragProps->subgroupSize =
               device->pdevice->vk.properties.subgroupSize;
         }
      }

      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                &out,
                                compProps) {
         compProps->stages = VK_SHADER_STAGE_COMPUTE_BIT;
         VK_COPY_STR(compProps->name, "compute");
         VK_COPY_STR(compProps->description, "Vulkan Compute Shader");
         compProps->subgroupSize = device->pdevice->vk.properties.subgroupSize;
      }
      break;
   }
   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return vk_outarray_status(&out);
}

static bool
write_ir_text(VkPipelineExecutableInternalRepresentationKHR *ir,
              const char *data)
{
   ir->isText = VK_TRUE;

   size_t data_len = strlen(data) + 1;

   if (ir->pData == NULL) {
      ir->dataSize = data_len;
      return true;
   }

   strncpy(ir->pData, data, ir->dataSize);
   if (ir->dataSize < data_len)
      return false;

   ir->dataSize = data_len;
   return true;
}

VkResult PVR_PER_ARCH(GetPipelineExecutableInternalRepresentationsKHR)(
   UNUSED VkDevice _device,
   UNUSED const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pInternalRepresentationCount,
   VkPipelineExecutableInternalRepresentationKHR *pInternalRepresentations)
{
   VK_FROM_HANDLE(pvr_pipeline, pipeline, pExecutableInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableInternalRepresentationKHR, out,
                          pInternalRepresentations,
                          pInternalRepresentationCount);
   bool incomplete_text = false;

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      const char *nir_str;
      switch (pvr_graphics_executable_stage(gfx_pipeline,
                                            pExecutableInfo->executableIndex)) {
      case MESA_SHADER_VERTEX:
         nir_str = gfx_pipeline->vs_nir_str;
         break;
      case MESA_SHADER_GEOMETRY:
         nir_str = gfx_pipeline->gs_nir_str;
         break;
      default:
         nir_str = gfx_pipeline->fs_nir_str;
         break;
      }

      if (nir_str) {
         vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
            VK_COPY_STR(ir->name, "Final NIR shader IR");
            VK_COPY_STR(ir->description, "Final NIR shader IR to be ingested by the PCO backend");
            if (!write_ir_text(ir, nir_str))
               incomplete_text = true;
         }
      }

      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      struct pvr_compute_pipeline *const compute_pipeline =
         to_pvr_compute_pipeline(pipeline);

      assert(pExecutableInfo->executableIndex == 0);

      if (compute_pipeline->cs_nir_str) {
         vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
            VK_COPY_STR(ir->name, "Final NIR shader IR");
            VK_COPY_STR(ir->description, "Final NIR shader IR to be ingested by the PCO backend");
            if (!write_ir_text(ir, compute_pipeline->cs_nir_str))
               incomplete_text = true;
         }
      }

      break;
   }

   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return incomplete_text ? VK_INCOMPLETE : vk_outarray_status(&out);
}
