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

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "common/pvr_iface.h"
#include "common/pvr_tess_heap.h"
#include "hwdef/rogue_hw_utils.h"
#include "pco_uscgen_programs.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_cmd_buffer.h"
#include "pvr_device.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"
#include "pvr_query.h"
#include "pvr_tess.h"
#include "pvr_tex_state.h"
#include "pvr_types.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_util.h"

#include "pdsc/programs/pdsc_compute.h"

static VkResult
pvr_create_compute_secondary_prog(struct pvr_device *device,
                                  unsigned const_shared_regs,
                                  struct pvr_compute_query_shader *query_prog)
{
   const size_t size = PVR_PDS_MAX_DESC_UPLOAD_BYTES;
   struct pvr_pds_descriptor_program_input sec_pds_program;
   struct pvr_pds_info *info = &query_prog->info;
   uint32_t staging_buffer_size;
   uint32_t *staging_buffer;
   VkResult result;

   info->entries =
      vk_zalloc(&device->vk.alloc, size, 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!info->entries)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   info->entries_size_in_bytes = size;

   sec_pds_program = (struct pvr_pds_descriptor_program_input){
      .buffer_count = 1,
      .buffers = {
         [0] = {
            .buffer_id = 0,
            .source_offset = 0,
            .type = PVR_BUFFER_TYPE_COMPILE_TIME,
            .size_in_dwords = const_shared_regs,
            .destination = 0,
         }
      },
   };

   pvr_pds_generate_descriptor_upload_program(&sec_pds_program, NULL, info);

   staging_buffer_size = info->code_size_in_dwords;

   staging_buffer = vk_alloc(&device->vk.alloc,
                             PVR_DW_TO_BYTES(staging_buffer_size),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!staging_buffer) {
      vk_free(&device->vk.alloc, info->entries);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pvr_pds_generate_descriptor_upload_program(&sec_pds_program,
                                              staging_buffer,
                                              info);

   assert(info->code_size_in_dwords <= staging_buffer_size);

   /* FIXME: Figure out the define for alignment of 16. */
   result = pvr_gpu_upload_pds(device,
                               NULL,
                               0,
                               0,
                               staging_buffer,
                               info->code_size_in_dwords,
                               16,
                               16,
                               &query_prog->pds_sec_code);
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, staging_buffer);
      vk_free(&device->vk.alloc, info->entries);
      return result;
   }

   vk_free(&device->vk.alloc, staging_buffer);

   return VK_SUCCESS;
}

static void
pvr_destroy_compute_secondary_prog(struct pvr_device *device,
                                   struct pvr_compute_query_shader *program)
{
   pvr_bo_suballoc_free(program->pds_sec_code.pvr_bo);
   vk_free(&device->vk.alloc, program->info.entries);
}

static VkResult pvr_create_compute_query_precomp_program(
   struct pvr_device *device,
   enum pco_usclib_program common_program_index,
   unsigned const_shared_regs,
   struct pvr_compute_query_shader *query_prog)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   const pco_precomp_data *precomp_data;
   VkResult result;

   memset(query_prog, 0, sizeof(*query_prog));

   precomp_data = (pco_precomp_data *)pco_usclib_common[common_program_index];
   result = pvr_gpu_upload_usc(device,
                               precomp_data->binary,
                               precomp_data->size_dwords * sizeof(uint32_t),
                               cache_line_size,
                               &query_prog->usc_bo);
   if (result != VK_SUCCESS)
      return result;

   pdsc_program *p = device->pdsc_precomp_programs.compute_shader_fast;

   result = pvr_gpu_upload_pds(device,
                               pdsc_program_data(p),
                               pdsc_program_data_size(p) / sizeof(uint32_t),
                               16,
                               NULL,
                               0,
                               0,
                               16,
                               &query_prog->pds_prim_code);

   if (result != VK_SUCCESS)
      goto err_free_usc_bo;

   uint32_t *pds_data =
      pvr_bo_suballoc_get_map_addr(query_prog->pds_prim_code.pvr_bo);

   struct pdsc_compute_arguments args = {
      .cs_lid_count = 1,
      .wgid_count = 1,
      .shader_addr = query_prog->usc_bo->dev_addr.addr,
      .shader_temps = precomp_data->temps,
   };
   pdsc_patch_compute_shader(p, &args, pds_data);

   query_prog->primary_data_size_dw = pdsc_program_data_size(p);
   query_prog->primary_num_temps = pdsc_program_temps_used(p);

   result =
      pvr_create_compute_secondary_prog(device, const_shared_regs, query_prog);
   if (result != VK_SUCCESS)
      goto err_free_pds_prim_code_bo;

   return VK_SUCCESS;

err_free_pds_prim_code_bo:
   pvr_bo_suballoc_free(query_prog->pds_prim_code.pvr_bo);

err_free_usc_bo:
   pvr_bo_suballoc_free(query_prog->usc_bo);

   return result;
}

/* TODO: See if we can dedup this with pvr_setup_descriptor_mappings() or
 * pvr_setup_descriptor_mappings().
 */
static VkResult pvr_write_compute_query_pds_data_section(
   struct pvr_cmd_buffer *cmd_buffer,
   const struct pvr_compute_query_shader *query_prog,
   struct pvr_private_compute_pipeline *pipeline)
{
   const struct pvr_pds_info *const info = &query_prog->info;
   struct pvr_suballoc_bo *pvr_bo;
   const uint8_t *entries;
   uint32_t *dword_buffer;
   uint64_t *qword_buffer;
   VkResult result;

   result =
      pvr_arch_cmd_buffer_alloc_mem(cmd_buffer,
                                    cmd_buffer->device->heaps.pds_heap,
                                    PVR_DW_TO_BYTES(info->data_size_in_dwords),
                                    &pvr_bo);
   if (result != VK_SUCCESS)
      return result;

   dword_buffer = (uint32_t *)pvr_bo_suballoc_get_map_addr(pvr_bo);
   qword_buffer = (uint64_t *)pvr_bo_suballoc_get_map_addr(pvr_bo);

   entries = (uint8_t *)info->entries;

   /* TODO: Remove this when we can test this path and make sure that this is
    * not needed. If it's needed we should probably be using LITERAL entries for
    * this instead.
    */
#if !defined(NDEBUG)
   memset(dword_buffer, 0xFE, PVR_DW_TO_BYTES(info->data_size_in_dwords));
#endif /* !defined(NDEBUG) */

   pipeline->pds_shared_update_data_size_dw = info->data_size_in_dwords;

   for (uint32_t i = 0; i < info->entry_count; i++) {
      const struct pvr_const_map_entry *const entry_header =
         (struct pvr_const_map_entry *)entries;

      switch (entry_header->type) {
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_LITERAL32: {
         const struct pvr_const_map_entry_literal32 *const literal =
            (struct pvr_const_map_entry_literal32 *)entries;

         PVR_WRITE(dword_buffer,
                   literal->literal_value,
                   literal->const_offset,
                   info->data_size_in_dwords);

         entries += sizeof(*literal);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_LITERAL64: {
         const struct pvr_const_map_entry_literal64 *const literal =
            (struct pvr_const_map_entry_literal64 *)entries;

         PVR_WRITE(qword_buffer,
                   literal->literal_value,
                   literal->const_offset,
                   info->data_size_in_dwords);

         entries += sizeof(*literal);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_DOUTU_ADDRESS: {
         const struct pvr_const_map_entry_doutu_address *const doutu_addr =
            (struct pvr_const_map_entry_doutu_address *)entries;
         const pvr_dev_addr_t exec_addr =
            PVR_DEV_ADDR_OFFSET(query_prog->pds_sec_code.pvr_bo->dev_addr,
                                query_prog->pds_sec_code.code_offset);
         uint64_t addr = 0ULL;

         pvr_set_usc_execution_address64(&addr, exec_addr.addr);

         PVR_WRITE(qword_buffer,
                   addr | doutu_addr->doutu_control,
                   doutu_addr->const_offset,
                   info->data_size_in_dwords);

         entries += sizeof(*doutu_addr);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_SPECIAL_BUFFER: {
         const struct pvr_const_map_entry_special_buffer *special_buff_entry =
            (struct pvr_const_map_entry_special_buffer *)entries;

         switch (special_buff_entry->buffer_type) {
         case PVR_BUFFER_TYPE_COMPILE_TIME: {
            uint64_t addr = pipeline->const_buffer_addr.addr;

            PVR_WRITE(qword_buffer,
                      addr,
                      special_buff_entry->const_offset,
                      info->data_size_in_dwords);
            break;
         }

         default:
            UNREACHABLE("Unsupported special buffer type.");
         }

         entries += sizeof(*special_buff_entry);
         break;
      }
      default:
         UNREACHABLE("Unsupported data section map");
      }
   }

   pipeline->pds_shared_update_data_offset =
      pvr_bo->dev_addr.addr -
      cmd_buffer->device->heaps.pds_heap->base_addr.addr;

   return VK_SUCCESS;
}

static void pvr_write_private_compute_dispatch(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_private_compute_pipeline *pipeline,
   uint32_t num_query_indices)
{
   struct pvr_sub_cmd *sub_cmd = cmd_buffer->state.current_sub_cmd;
   const uint32_t workgroup_size[PVR_WORKGROUP_DIMENSIONS] = {
      DIV_ROUND_UP(num_query_indices, 32),
      1,
      1,
   };

   assert(sub_cmd->type == PVR_SUB_CMD_TYPE_QUERY);

   pvr_arch_compute_update_shared_private(cmd_buffer,
                                          &sub_cmd->compute,
                                          pipeline);
   pvr_arch_compute_update_kernel_private(cmd_buffer,
                                          &sub_cmd->compute,
                                          pipeline,
                                          workgroup_size);
   pvr_arch_compute_generate_fence(cmd_buffer, &sub_cmd->compute, false);
}

static void
pvr_destroy_compute_query_program(struct pvr_device *device,
                                  struct pvr_compute_query_shader *program)
{
   pvr_destroy_compute_secondary_prog(device, program);
   pvr_bo_suballoc_free(program->pds_prim_code.pvr_bo);
   pvr_bo_suballoc_free(program->usc_bo);
}

VkResult
pvr_arch_device_create_compute_query_programs(struct pvr_device *device)
{
   VkResult result;

   result = pvr_create_compute_query_precomp_program(
      device,
      CS_QUERY_AVAILABILITY_COMMON,
      _PVR_QUERY_AVAILABILITY_DATA_COUNT,
      &device->availability_shader);

   if (result != VK_SUCCESS)
      return result;

   result =
      pvr_create_compute_query_precomp_program(device,
                                               CS_QUERY_COPY_COMMON,
                                               _PVR_QUERY_COPY_DATA_COUNT,
                                               &device->copy_results_shader);

   if (result != VK_SUCCESS)
      goto err_destroy_availability_query_program;

   result =
      pvr_create_compute_query_precomp_program(device,
                                               CS_QUERY_RESET_COMMON,
                                               _PVR_QUERY_RESET_DATA_COUNT,
                                               &device->reset_queries_shader);

   if (result != VK_SUCCESS)
      goto err_destroy_copy_results_query_program;

   return VK_SUCCESS;

err_destroy_copy_results_query_program:
   pvr_destroy_compute_query_program(device, &device->copy_results_shader);

err_destroy_availability_query_program:
   pvr_destroy_compute_query_program(device, &device->availability_shader);

   return result;
}

void pvr_arch_device_destroy_compute_query_programs(struct pvr_device *device)
{
   pvr_destroy_compute_query_program(device, &device->availability_shader);
   pvr_destroy_compute_query_program(device, &device->copy_results_shader);
   pvr_destroy_compute_query_program(device, &device->reset_queries_shader);
}

static const enum pco_usclib_program
   pvr_tess_usclib_programs[PVR_TESS_PROGRAM_COUNT] = {
      [PVR_TESS_PROGRAM_ISOLINE] = CS_TESS_ISOLINE_COMMON,
      [PVR_TESS_PROGRAM_TRI] = CS_TESS_TRI_COMMON,
      [PVR_TESS_PROGRAM_QUAD] = CS_TESS_QUAD_COMMON,
      [PVR_TESS_PROGRAM_PREFIX_RUNS] = CS_TESS_PREFIX_RUNS_COMMON,
      [PVR_TESS_PROGRAM_PREFIX_SUM] = CS_TESS_PREFIX_SUM_COMMON,
      [PVR_TESS_PROGRAM_PREFIX_FIXUP] = CS_TESS_PREFIX_FIXUP_COMMON,
      [PVR_TESS_PROGRAM_HEAP_RESET] = CS_TESS_HEAP_RESET_COMMON,
      [PVR_TESS_PROGRAM_SETUP_INDIRECT] = CS_TESS_SETUP_INDIRECT_COMMON,
   };

/* The kernel arguments, then the scratch memory's address and block size, are
 * the shared registers of the tessellation kernels.
 */
static inline const pco_precomp_data *
pvr_tess_precomp_data(enum pvr_tess_program program)
{
   return (const pco_precomp_data *)
      pco_usclib_common[pvr_tess_usclib_programs[program]];
}

static struct pvr_tess_heap_ext *
pvr_tess_heap_ext(const struct pvr_device *device)
{
   return (struct pvr_tess_heap_ext *)((struct poly_heap *)
                                          device->tess.header->bo->map +
                                       1);
}

/* Backs the heap's addresses up to size and the sink behind with one more
 * buffer, after those that back the smaller size and its sink.
 */
static VkResult pvr_tess_heap_add_chunk(struct pvr_device *device,
                                        uint32_t size)
{
   struct pvr_winsys *ws = device->ws;
   const uint64_t start =
      device->tess.chunk_count
         ? (uint64_t)device->tess.size + PVR_TESS_HEAP_SINK_SIZE
         : 0;
   const uint64_t chunk_size = (uint64_t)size + PVR_TESS_HEAP_SINK_SIZE - start;
   struct pvr_winsys_bo *bo;
   VkResult result;

   assert(device->tess.chunk_count < ARRAY_SIZE(device->tess.chunks));

   result = ws->ops->buffer_create(ws,
                                   chunk_size,
                                   device->heaps.general_heap->page_size,
                                   PVR_WINSYS_BO_TYPE_GPU,
                                   0,
                                   &bo);
   if (result != VK_SUCCESS)
      return result;

   if (ws->ops->vma_map_range) {
      result =
         ws->ops->vma_map_range(device->tess.vma, start, bo, 0, chunk_size);
   } else {
      assert(!start);
      result = ws->ops->vma_map(device->tess.vma, bo, 0, chunk_size, NULL);
   }

   if (result != VK_SUCCESS) {
      ws->ops->buffer_destroy(bo);
      return result;
   }

   device->tess.chunks[device->tess.chunk_count].bo = bo;
   device->tess.chunks[device->tess.chunk_count].size = chunk_size;
   device->tess.chunk_count++;
   device->tess.size = size;

   return VK_SUCCESS;
}

static void pvr_tess_heap_finish(struct pvr_device *device)
{
   struct pvr_winsys *ws = device->ws;
   uint64_t start = 0;

   for (uint32_t i = 0; i < device->tess.chunk_count; i++) {
      struct pvr_winsys_bo *bo = device->tess.chunks[i].bo;
      const uint64_t chunk_size = device->tess.chunks[i].size;

      if (ws->ops->vma_map_range)
         ws->ops->vma_unmap_range(device->tess.vma, start, bo, chunk_size);
      else
         ws->ops->vma_unmap(device->tess.vma);

      ws->ops->buffer_destroy(bo);
      start += chunk_size;
   }

   device->tess.chunk_count = 0;

   if (device->tess.vma) {
      ws->ops->heap_free(device->tess.vma);
      device->tess.vma = NULL;
   }

   if (device->tess.header) {
      pvr_bo_free(device, device->tess.header);
      device->tess.header = NULL;
   }
}

/* The heap starts at its smallest size, with the addresses of its largest
 * size set aside so that it grows in place: the draws recorded before keep
 * its address.
 */
static VkResult pvr_tess_heap_init(struct pvr_device *device)
{
   struct pvr_winsys *ws = device->ws;
   struct pvr_winsys_heap *heap = device->heaps.general_heap;
   const bool grows = ws->ops->vma_map_range;
   VkResult result;

   static_assert(sizeof(struct poly_heap) + sizeof(struct pvr_tess_heap_ext) <=
                    PVR_TESS_HEAP_HEADER_SIZE,
                 "The tessellation heap header is too small");

   result =
      pvr_bo_alloc(device,
                   heap,
                   PVR_TESS_HEAP_HEADER_SIZE,
                   pvr_get_slc_cache_line_size(&device->pdevice->dev_info),
                   PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                   &device->tess.header);
   if (result != VK_SUCCESS)
      return result;

   result = ws->ops->heap_alloc(heap,
                                (grows ? PVR_TESS_HEAP_MAX_SIZE
                                       : PVR_TESS_HEAP_FIXED_SIZE) +
                                   PVR_TESS_HEAP_SINK_SIZE,
                                heap->page_size,
                                &device->tess.vma);
   if (result != VK_SUCCESS)
      goto err_finish;

   result = pvr_tess_heap_add_chunk(device,
                                    grows ? PVR_TESS_HEAP_MIN_SIZE
                                          : PVR_TESS_HEAP_FIXED_SIZE);
   if (result != VK_SUCCESS)
      goto err_finish;

   *(struct poly_heap *)device->tess.header->bo->map = (struct poly_heap){
      .base = device->tess.vma->dev_addr.addr,
      .size = device->tess.size,
   };
   *pvr_tess_heap_ext(device) = (struct pvr_tess_heap_ext){
      .size = device->tess.size,
   };

   return VK_SUCCESS;

err_finish:
   pvr_tess_heap_finish(device);

   return result;
}

VkResult pvr_arch_device_init_tess(struct pvr_device *device)
{
   VkResult result = VK_SUCCESS;
   unsigned p = 0;

   simple_mtx_lock(&device->tess.mtx);

   if (device->tess.initialized)
      goto out_unlock;

   for (; p < PVR_TESS_PROGRAM_COUNT; p++) {
      result = pvr_create_compute_query_precomp_program(
         device,
         pvr_tess_usclib_programs[p],
         pvr_tess_precomp_data(p)->shareds,
         &device->tess.programs[p]);
      if (result != VK_SUCCESS)
         goto err_destroy_programs;
   }

   result = pvr_tess_heap_init(device);
   if (result != VK_SUCCESS)
      goto err_destroy_programs;

   p_atomic_set(&device->tess.initialized, true);
   goto out_unlock;

err_destroy_programs:
   while (p--)
      pvr_destroy_compute_query_program(device, &device->tess.programs[p]);

out_unlock:
   simple_mtx_unlock(&device->tess.mtx);

   return result;
}

/* Called at each submission: when a draw asked the heap for more than it
 * has, its addresses get one more buffer behind, and the renders that start
 * once a job was submitted after that take the larger size: the kernel
 * flushes the GPU MMU of the new mapping only then, and the reset kernels of
 * renders queued before would allocate from it. The draws that did not fit
 * were left out; the next frames have them.
 */
void pvr_arch_tess_heap_grow(struct pvr_device *device)
{
   if (!p_atomic_read(&device->tess.initialized) ||
       !device->ws->ops->vma_map_range)
      return;

   simple_mtx_lock(&device->tess.mtx);

   struct pvr_tess_heap_ext *ext = pvr_tess_heap_ext(device);
   uint32_t size = device->tess.size;

   if (p_atomic_read(&ext->size) < size &&
       (int32_t)(p_atomic_read(&device->ws->job_submit_done) -
                 device->tess.mapped_at) > 0)
      p_atomic_set(&ext->size, size);

   /* What draws asked for since the last submission. A draw that wants more
    * than the heap can have fits at no size, and a size whose chunk could
    * not be made is tried again only after PVR_TESS_HEAP_RETRY submissions.
    */
   const uint32_t wanted = p_atomic_read(&ext->wanted);
   if (wanted)
      p_atomic_set(&ext->wanted, 0);

   if (wanted > size && wanted <= PVR_TESS_HEAP_MAX_SIZE &&
       device->tess.chunk_count < ARRAY_SIZE(device->tess.chunks)) {
      while (size < wanted)
         size *= 4;

      size = MIN2(size, PVR_TESS_HEAP_MAX_SIZE);

      const uint32_t tickets = p_atomic_read(&device->ws->job_submit_tickets);

      if (size != device->tess.failed_size ||
          tickets - device->tess.failed_at >= PVR_TESS_HEAP_RETRY) {
         if (pvr_tess_heap_add_chunk(device, size) == VK_SUCCESS) {
            /* Submissions that took their ticket before now may have entered
             * the kernel, and flushed, before the mapping.
             */
            device->tess.mapped_at =
               p_atomic_read(&device->ws->job_submit_tickets);
            device->tess.failed_size = 0;
         } else {
            device->tess.failed_size = size;
            device->tess.failed_at = tickets;
         }
      }
   }

   simple_mtx_unlock(&device->tess.mtx);
}

void pvr_arch_device_finish_tess(struct pvr_device *device)
{
   if (device->tess.initialized) {
      pvr_tess_heap_finish(device);

      for (unsigned p = 0; p < PVR_TESS_PROGRAM_COUNT; p++)
         pvr_destroy_compute_query_program(device, &device->tess.programs[p]);
   }

   simple_mtx_destroy(&device->tess.queue_mtx);
   simple_mtx_destroy(&device->tess.mtx);
}

/* Dispatches one of the tessellation kernels in work groups of the size it
 * was built for: as many as given, or as the three words at the indirect
 * address say.
 */
VkResult pvr_arch_tess_dispatch(struct pvr_cmd_buffer *cmd_buffer,
                                struct pvr_sub_cmd_compute *sub_cmd,
                                enum pvr_tess_program program,
                                const void *args,
                                uint32_t args_size,
                                uint32_t workgroups,
                                pvr_dev_addr_t indirect_addr)
{
   const struct pvr_compute_query_shader *prog =
      &cmd_buffer->device->tess.programs[program];
   const pco_precomp_data *precomp = pvr_tess_precomp_data(program);
   const uint32_t args_dwords = DIV_ROUND_UP(args_size, sizeof(uint32_t));
   uint32_t const_buffer[32] = { 0 };
   struct pvr_suballoc_bo *pvr_bo;
   VkResult result;

   assert(precomp->shareds <= ARRAY_SIZE(const_buffer));
   memcpy(const_buffer, args, args_size);

   if (precomp->scratch) {
      struct pvr_instance_mem *scratch_mem = &cmd_buffer->state.scratch_mem;

      result = pvr_arch_cmd_buffer_get_instance_mem(cmd_buffer,
                                                    scratch_mem,
                                                    precomp->scratch);
      if (result != VK_SUCCESS)
         return result;

      assert(args_dwords + 3 <= precomp->shareds);
      const_buffer[args_dwords] = scratch_mem->bo->dev_addr.addr & 0xffffffff;
      const_buffer[args_dwords + 1] = scratch_mem->bo->dev_addr.addr >> 32;
      const_buffer[args_dwords + 2] = scratch_mem->block_size;
   }

   /* The spill memory's words follow those of the scratch memory. */
   if (precomp->spill) {
      const uint32_t spill_info = args_dwords + (precomp->scratch ? 3 : 0);
      struct pvr_instance_mem *spill_mem = &cmd_buffer->state.spill_mem;

      result = pvr_arch_cmd_buffer_get_instance_mem(cmd_buffer,
                                                    spill_mem,
                                                    precomp->spill);
      if (result != VK_SUCCESS)
         return result;

      assert(spill_info + 3 <= precomp->shareds);
      const_buffer[spill_info] = spill_mem->bo->dev_addr.addr & 0xffffffff;
      const_buffer[spill_info + 1] = spill_mem->bo->dev_addr.addr >> 32;
      const_buffer[spill_info + 2] = spill_mem->block_size;
   }

   struct pvr_private_compute_pipeline pipeline = {
      /* The device's compute program, with the kernel's data segment. */
      .pds_code_offset = cmd_buffer->device->pdsc_precomp_programs
                            .compute_shader_fast_code.code_offset,
      .pds_data_offset = prog->pds_prim_code.data_offset,
      .pds_data_size_dw = prog->primary_data_size_dw,
      .pds_temps_used = prog->primary_num_temps,
      /* As the query programs: the work group ID, the local invocation
       * index.
       */
      .coeff_regs_count = 3,
      .unified_store_regs_count = 8,
      .workgroup_size = {
         .width = program >= PVR_TESS_PROGRAM_PREFIX_SUM
                     ? 1
                     : ROGUE_MAX_INSTANCES_PER_TASK,
         .height = 1,
         .depth = 1,
      },
      .indirect_addr = indirect_addr,
      .pds_shared_update_code_offset = prog->pds_sec_code.code_offset,
      .const_shared_regs_count = precomp->shareds,
   };

   result = pvr_arch_cmd_buffer_upload_general(
      cmd_buffer,
      const_buffer,
      PVR_DW_TO_BYTES(pipeline.const_shared_regs_count),
      &pvr_bo);
   if (result != VK_SUCCESS)
      return result;

   pipeline.const_buffer_addr = pvr_bo->dev_addr;

   result = pvr_write_compute_query_pds_data_section(cmd_buffer, prog, &pipeline);
   if (result != VK_SUCCESS)
      return result;

   pvr_arch_compute_update_shared_private(cmd_buffer, sub_cmd, &pipeline);
   pvr_arch_compute_update_kernel_private(cmd_buffer,
                                          sub_cmd,
                                          &pipeline,
                                          (uint32_t[]){ workgroups, 1, 1 });

   return VK_SUCCESS;
}

/* TODO: Split this function into per program type functions. */
VkResult pvr_arch_add_query_program(struct pvr_cmd_buffer *cmd_buffer,
                                    const struct pvr_query_info *query_info)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_compute_query_shader *query_prog;
   struct pvr_private_compute_pipeline pipeline = { 0 };
   uint32_t num_query_indices;
   uint32_t *const_buffer;
   struct pvr_suballoc_bo *pvr_bo;
   VkResult result;

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_QUERY);
   if (result != VK_SUCCESS)
      return result;

   cmd_buffer->state.current_sub_cmd->is_dynamic_render =
      query_info->is_dynamic_render;
   cmd_buffer->state.current_sub_cmd->is_suspend = query_info->is_suspend;

   switch (query_info->type) {
   case PVR_QUERY_TYPE_AVAILABILITY_WRITE:
      /* Adds a compute shader (fenced on the last 3D) that writes a non-zero
       * value in availability_bo at every index in index_bo.
       */
      query_prog = &device->availability_shader;
      num_query_indices = query_info->availability_write.num_query_indices;
      pipeline.const_shared_regs_count = _PVR_QUERY_AVAILABILITY_DATA_COUNT;
      break;

   case PVR_QUERY_TYPE_COPY_QUERY_RESULTS:
      /* Adds a compute shader to copy availability and query value data. */
      query_prog = &device->copy_results_shader;
      num_query_indices = query_info->copy_query_results.query_count;
      pipeline.const_shared_regs_count = _PVR_QUERY_COPY_DATA_COUNT;
      break;

   case PVR_QUERY_TYPE_RESET_QUERY_POOL:
      /* Adds a compute shader to reset availability and query value data. */
      query_prog = &device->reset_queries_shader;
      num_query_indices = query_info->reset_query_pool.query_count;
      pipeline.const_shared_regs_count = _PVR_QUERY_RESET_DATA_COUNT;
      break;

   default:
      UNREACHABLE("Invalid query type");
   }

   pipeline.pds_code_offset =
      device->pdsc_precomp_programs.compute_shader_fast_code.code_offset;
   pipeline.pds_data_offset = query_prog->pds_prim_code.data_offset;

   pipeline.pds_shared_update_code_offset =
      query_prog->pds_sec_code.code_offset;
   pipeline.pds_data_size_dw = query_prog->primary_data_size_dw;
   pipeline.pds_temps_used = query_prog->primary_num_temps;

   /* TODO: set properly. */
   pipeline.coeff_regs_count = 3;
   pipeline.unified_store_regs_count = 8;

   const_buffer = vk_alloc(&cmd_buffer->vk.pool->alloc,
                           PVR_DW_TO_BYTES(pipeline.const_shared_regs_count),
                           8,
                           VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!const_buffer) {
      return vk_command_buffer_set_error(&cmd_buffer->vk,
                                         VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   switch (query_info->type) {
   case PVR_QUERY_TYPE_AVAILABILITY_WRITE: {
      uint64_t index_addr =
         query_info->availability_write.index_bo->dev_addr.addr;

      uint64_t avail_addr =
         query_info->availability_write.availability_bo->dev_addr.addr;

      const_buffer[PVR_QUERY_AVAILABILITY_DATA_INDEX_COUNT] = num_query_indices;
      const_buffer[PVR_QUERY_AVAILABILITY_DATA_INDEX_BO_LO] = index_addr &
                                                              0xffffffff;
      const_buffer[PVR_QUERY_AVAILABILITY_DATA_INDEX_BO_HI] = index_addr >> 32;
      const_buffer[PVR_QUERY_AVAILABILITY_DATA_BO_LO] = avail_addr & 0xffffffff;
      const_buffer[PVR_QUERY_AVAILABILITY_DATA_BO_HI] = avail_addr >> 32;

      break;
   }

   case PVR_QUERY_TYPE_COPY_QUERY_RESULTS: {
      VK_FROM_HANDLE(pvr_query_pool,
                     pool,
                     query_info->copy_query_results.query_pool);
      VK_FROM_HANDLE(pvr_buffer,
                     buffer,
                     query_info->copy_query_results.dst_buffer);

      pvr_dev_addr_t dev_addr;

      /* Assert if no memory is bound to destination buffer. */
      assert(buffer->dev_addr.addr);

      const uint32_t report_count = pool->query_report_count;
      const uint32_t result_stride = pool->result_elem_stride;

      uint64_t result_offset =
         (uint64_t)query_info->copy_query_results.first_query * result_stride;
      uint64_t avail_offset =
         query_info->copy_query_results.first_query * sizeof(uint32_t);

      dev_addr = PVR_DEV_ADDR_OFFSET(buffer->dev_addr,
                                     query_info->copy_query_results.dst_offset);
      uint64_t dest_addr = dev_addr.addr;

      dev_addr =
         PVR_DEV_ADDR_OFFSET(pvr_query_pool_availability_addr(pool), avail_offset);
      uint64_t avail_addr = dev_addr.addr;

      dev_addr =
         PVR_DEV_ADDR_OFFSET(pvr_query_pool_result_addr(pool), result_offset);
      uint64_t result_addr = dev_addr.addr;

      const_buffer[PVR_QUERY_COPY_DATA_INDEX_COUNT] = num_query_indices;

      const_buffer[PVR_QUERY_COPY_DATA_DEST_BO_LO] = dest_addr & 0xffffffff;
      const_buffer[PVR_QUERY_COPY_DATA_DEST_BO_HI] = dest_addr >> 32;

      const_buffer[PVR_QUERY_COPY_DATA_AVAILABILITY_BO_LO] = avail_addr &
                                                             0xffffffff;
      const_buffer[PVR_QUERY_COPY_DATA_AVAILABILITY_BO_HI] = avail_addr >> 32;

      const_buffer[PVR_QUERY_COPY_DATA_RESULT_BO_LO] = result_addr & 0xffffffff;
      const_buffer[PVR_QUERY_COPY_DATA_RESULT_BO_HI] = result_addr >> 32;

      const_buffer[PVR_QUERY_COPY_DATA_DEST_STRIDE] =
         query_info->copy_query_results.stride;

      const_buffer[PVR_QUERY_COPY_DATA_FLAGS] =
         query_info->copy_query_results.flags |
         (pool->timestamp_bo ? PVR_QUERY_COPY_FLAG_RESULT_64 : 0);

      const_buffer[PVR_QUERY_COPY_DATA_RESULT_STRIDE] = result_stride;
      const_buffer[PVR_QUERY_COPY_DATA_REPORT_COUNT] = report_count;

      break;
   }

   case PVR_QUERY_TYPE_RESET_QUERY_POOL: {
      VK_FROM_HANDLE(pvr_query_pool,
                     pool,
                     query_info->reset_query_pool.query_pool);

      const uint32_t report_count = pool->query_report_count;
      const uint32_t result_stride =
         pool->timestamp_bo ? sizeof(uint32_t) : pool->result_elem_stride;

      uint64_t result_offset =
         (uint64_t)query_info->reset_query_pool.first_query * result_stride;
      uint64_t avail_offset =
         query_info->reset_query_pool.first_query * sizeof(uint32_t);

      /* The program resets 32-bit results: a timestamp pool has it reset only
       * the availability words, which are all that tells unwritten timestamps.
       */
      pvr_dev_addr_t dev_addr =
         pool->timestamp_bo
            ? PVR_DEV_ADDR_OFFSET(pvr_query_pool_availability_addr(pool),
                                  avail_offset)
            : PVR_DEV_ADDR_OFFSET(pool->result_buffer->dev_addr, result_offset);
      uint64_t result_addr = dev_addr.addr;

      dev_addr =
         PVR_DEV_ADDR_OFFSET(pvr_query_pool_availability_addr(pool), avail_offset);
      uint64_t avail_addr = dev_addr.addr;

      const_buffer[PVR_QUERY_RESET_DATA_INDEX_COUNT] = num_query_indices;
      const_buffer[PVR_QUERY_RESET_DATA_RESULT_BO_LO] = result_addr &
                                                        0xffffffff;
      const_buffer[PVR_QUERY_RESET_DATA_RESULT_BO_HI] = result_addr >> 32;
      const_buffer[PVR_QUERY_RESET_DATA_AVAILABILITY_BO_LO] = avail_addr &
                                                              0xffffffff;
      const_buffer[PVR_QUERY_RESET_DATA_AVAILABILITY_BO_HI] = avail_addr >> 32;
      const_buffer[PVR_QUERY_RESET_DATA_RESULT_STRIDE] = result_stride;
      const_buffer[PVR_QUERY_RESET_DATA_REPORT_COUNT] = report_count;

      break;
   }

   default:
      UNREACHABLE("Invalid query type");
   }

   result = pvr_arch_cmd_buffer_upload_general(
      cmd_buffer,
      const_buffer,
      PVR_DW_TO_BYTES(pipeline.const_shared_regs_count),
      &pvr_bo);
   if (result != VK_SUCCESS) {
      vk_free(&cmd_buffer->vk.pool->alloc, const_buffer);

      return result;
   }

   pipeline.const_buffer_addr = pvr_bo->dev_addr;

   vk_free(&cmd_buffer->vk.pool->alloc, const_buffer);

   /* PDS data section for the secondary/constant upload. */
   result = pvr_write_compute_query_pds_data_section(cmd_buffer,
                                                     query_prog,
                                                     &pipeline);
   if (result != VK_SUCCESS)
      return result;

   pipeline.workgroup_size.width = ROGUE_MAX_INSTANCES_PER_TASK;
   pipeline.workgroup_size.height = 1;
   pipeline.workgroup_size.depth = 1;

   pvr_write_private_compute_dispatch(cmd_buffer, &pipeline, num_query_indices);

   return pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
}
