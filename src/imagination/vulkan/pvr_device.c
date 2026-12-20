/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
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

#include "pvr_device.h"

#include <assert.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_utils.h"
#include "pvr_bo.h"
#include "vk_common_entrypoints.h"
#include "vk_debug_utils.h"
#include "pvr_buffer.h"
#include "pvr_entrypoints.h"
#include "pvr_framebuffer.h"
#include "pvr_free_list.h"
#include "pvr_hw_pass.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_rt_dataset.h"
#include "pvr_spm.h"
#include "pvr_types.h"
#include "pvr_usc.h"
#include "pvr_util.h"
#include "pvr_winsys.h"
#include "pvr_wsi.h"
#include "util/hash_table.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "vk_device_memory.h"
#include "vk_extensions.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_physical_device_features.h"
#include "vk_physical_device_properties.h"
#include "vk_sampler.h"
#include "vk_util.h"

/** Gets the amount of memory to allocate per-core for a tile buffer. */
static uint32_t
pvr_get_tile_buffer_size_per_core(const struct pvr_device *device)
{
   uint32_t clusters =
      PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info, num_clusters, 1U);

   /* Round the number of clusters up to the next power of two. */
   if (!PVR_HAS_FEATURE(&device->pdevice->dev_info, tile_per_usc))
      clusters = util_next_power_of_two(clusters);

   /* Tile buffer is (total number of partitions across all clusters) * 16 * 16
    * (quadrant size in pixels).
    */
   return device->pdevice->dev_runtime_info.total_reserved_partition_size *
          clusters * sizeof(uint32_t);
}

/**
 * Gets the amount of memory to allocate for a tile buffer on the current BVNC.
 */
static uint32_t pvr_get_tile_buffer_size(const struct pvr_device *device)
{
   /* On a multicore system duplicate the buffer for each core. */
   /* TODO: Optimise tile buffer size to use core_count, not max_num_cores. */
   return pvr_get_tile_buffer_size_per_core(device) *
          rogue_get_max_num_cores(&device->pdevice->dev_info);
}

/**
 * \brief Ensures that a certain amount of tile buffers are allocated.
 *
 * Make sure that \p capacity amount of tile buffers are allocated. If less were
 * present, append new tile buffers of \p size_in_bytes each to reach the quota.
 */
VkResult pvr_device_tile_buffer_ensure_cap(struct pvr_device *device,
                                           uint32_t capacity)
{
   uint32_t size_in_bytes = pvr_get_tile_buffer_size(device);
   struct pvr_device_tile_buffer_state *tile_buffer_state =
      &device->tile_buffer_state;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   VkResult result;

   simple_mtx_lock(&tile_buffer_state->mtx);

   /* Clamping in release and asserting in debug. */
   assert(capacity <= ARRAY_SIZE(tile_buffer_state->buffers));
   capacity = CLAMP(capacity,
                    tile_buffer_state->buffer_count,
                    ARRAY_SIZE(tile_buffer_state->buffers));

   /* TODO: Implement bo multialloc? To reduce the amount of syscalls and
    * allocations.
    */
   for (uint32_t i = tile_buffer_state->buffer_count; i < capacity; i++) {
      result = pvr_bo_alloc(device,
                            device->heaps.general_heap,
                            size_in_bytes,
                            cache_line_size,
                            0,
                            &tile_buffer_state->buffers[i]);
      if (result != VK_SUCCESS) {
         for (uint32_t j = tile_buffer_state->buffer_count; j < i; j++)
            pvr_bo_free(device, tile_buffer_state->buffers[j]);

         goto err_release_lock;
      }
   }

   tile_buffer_state->buffer_count = capacity;

   simple_mtx_unlock(&tile_buffer_state->mtx);

   return VK_SUCCESS;

err_release_lock:
   simple_mtx_unlock(&tile_buffer_state->mtx);

   return result;
}

static VkResult pvr_device_memory_map(struct pvr_device *device,
                                      struct pvr_device_memory *mem,
                                      struct pvr_winsys_heap *heap,
                                      struct pvr_winsys_vma **const vma_out,
                                      pvr_dev_addr_t *const dev_addr_out);
static void pvr_device_memory_unmap(struct pvr_device *device,
                                    struct pvr_device_memory *mem,
                                    struct pvr_winsys_heap *heap,
                                    struct pvr_winsys_vma *vma);

VkResult pvr_AllocateMemory(VkDevice _device,
                            const VkMemoryAllocateInfo *pAllocateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkDeviceMemory *pMem)
{
   const VkExportMemoryAllocateInfo *export_info = NULL;
   const VkImportMemoryFdInfoKHR *fd_info = NULL;
   VK_FROM_HANDLE(pvr_device, device, _device);
   enum pvr_winsys_bo_type type = PVR_WINSYS_BO_TYPE_GPU;
   pvr_dev_addr_t capture_addr = PVR_DEV_ADDR_INVALID;
   struct pvr_device_memory *mem;
   VkResult result;

   assert(pAllocateInfo->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
   assert(pAllocateInfo->allocationSize > 0);

   const VkMemoryType *mem_type =
      &device->pdevice->memory.memoryTypes[pAllocateInfo->memoryTypeIndex];
   const VkMemoryHeap *mem_heap =
      &device->pdevice->memory.memoryHeaps[mem_type->heapIndex];

   VkDeviceSize aligned_alloc_size =
      ALIGN_POT(pAllocateInfo->allocationSize, device->ws->page_size);

   if (aligned_alloc_size > mem_heap->size)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   mem = vk_device_memory_create(&device->vk,
                                 pAllocateInfo,
                                 pAllocator,
                                 sizeof(*mem));
   if (!mem)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_foreach_struct_const (sType, ext, pAllocateInfo->pNext) {
      switch ((unsigned)sType) {
      case VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA:
         if (device->ws->display_fd >= 0)
            type = PVR_WINSYS_BO_TYPE_DISPLAY;
         break;
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR:
         fd_info = ext;
         break;
      case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO:
         export_info = ext;
         break;
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO:
         /* We don't have particular optimizations associated with memory
          * allocations that won't be suballocated to multiple resources.
          */
         break;
      case VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO:
         /* vk_device_memory keeps the flags. */
         break;
      case VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO: {
         const VkMemoryOpaqueCaptureAddressAllocateInfo *capture_info = ext;
         capture_addr = PVR_DEV_ADDR(capture_info->opaqueCaptureAddress);
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }

   if (fd_info && fd_info->handleType) {
      assert(
         fd_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
         fd_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);

      result = device->ws->ops->buffer_create_from_fd(device->ws,
                                                      fd_info->fd,
                                                      &mem->bo);
      if (result != VK_SUCCESS)
         goto err_vk_device_memory_destroy;

      /* For security purposes, we reject importing the bo if it's smaller
       * than the requested allocation size. This prevents a malicious client
       * from passing a buffer to a trusted client, lying about the size, and
       * telling the trusted client to try and texture from an image that goes
       * out-of-bounds. This sort of thing could lead to GPU hangs or worse
       * in the trusted client. The trusted client can protect itself against
       * this sort of attack but only if it can trust the buffer size.
       */
      if (aligned_alloc_size > mem->bo->size) {
         result = vk_errorf(device,
                            VK_ERROR_INVALID_EXTERNAL_HANDLE,
                            "Aligned requested size too large for the given fd "
                            "%" PRIu64 "B > %" PRIu64 "B",
                            pAllocateInfo->allocationSize,
                            mem->bo->size);
         device->ws->ops->buffer_destroy(mem->bo);
         goto err_vk_device_memory_destroy;
      }

      /* From the Vulkan spec:
       *
       *    "Importing memory from a file descriptor transfers ownership of
       *    the file descriptor from the application to the Vulkan
       *    implementation. The application must not perform any operations on
       *    the file descriptor after a successful import."
       *
       * If the import fails, we leave the file descriptor open.
       */
      close(fd_info->fd);
   } else {
      /* Align physical allocations to the page size of the heap that will be
       * used when binding device memory (see pvr_bind_memory()) to ensure the
       * entire allocation can be mapped.
       */
      const uint64_t alignment = device->heaps.general_heap->page_size;
      uint32_t flags = PVR_WINSYS_BO_FLAG_CPU_ACCESS;

      /* Memory shared with other processes or the display stays
       * write-combined: whoever maps it there has no way to keep a cached
       * mapping in step with the GPU.
       */
      if ((mem_type->propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) &&
          type == PVR_WINSYS_BO_TYPE_GPU &&
          !(export_info && export_info->handleTypes)) {
         flags |= PVR_WINSYS_BO_FLAG_CPU_CACHED;
         mem->cpu_cached = true;
      }

      result = device->ws->ops->buffer_create(device->ws,
                                              pAllocateInfo->allocationSize,
                                              alignment,
                                              type,
                                              flags,
                                              &mem->bo);
      if (result != VK_SUCCESS)
         goto err_vk_device_memory_destroy;
   }

   simple_mtx_init(&mem->vma_mtx, mtx_plain);

   /* Memory whose address a capture records or a replay gives gets its
    * mapping now, so that the address is known and a replay's is checked.
    */
   mem->capture_addr = capture_addr;
   mem->capture_replay =
      capture_addr.addr ||
      (mem->vk.alloc_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT);
   if (mem->capture_replay) {
      result = pvr_device_memory_map(device,
                                     mem,
                                     device->heaps.general_heap,
                                     &mem->vma,
                                     &mem->dev_addr);
      if (result != VK_SUCCESS) {
         simple_mtx_destroy(&mem->vma_mtx);
         device->ws->ops->buffer_destroy(mem->bo);
         goto err_vk_device_memory_destroy;
      }
   }

   *pMem = pvr_device_memory_to_handle(mem);

   vk_device_memory_report_emit(&device->vk, VK_SUCCESS, /* is_alloc */ true,
                                mem->vk.import_handle_type != 0,
                                mem->bo ? (uintptr_t)mem->bo : 0,
                                mem->vk.size ? mem->vk.size : 0,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uintptr_t)mem, mem_type->heapIndex);

   return VK_SUCCESS;

err_vk_device_memory_destroy:
   vk_device_memory_report_emit(&device->vk, result, /* is_alloc */ true,
                                mem->vk.import_handle_type != 0,
                                mem->bo ? (uintptr_t)mem->bo : 0,
                                mem->vk.size ? mem->vk.size : 0,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uintptr_t)mem, mem_type->heapIndex);

   vk_device_memory_destroy(&device->vk, pAllocator, &mem->vk);

   return result;
}

VkResult pvr_GetMemoryFdKHR(VkDevice _device,
                            const VkMemoryGetFdInfoKHR *pGetFdInfo,
                            int *pFd)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, pGetFdInfo->memory);

   assert(pGetFdInfo->sType == VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR);

   assert(
      pGetFdInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
      pGetFdInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);

   return device->ws->ops->buffer_get_fd(mem->bo, pFd);
}

VkResult
pvr_GetMemoryFdPropertiesKHR(VkDevice _device,
                             VkExternalMemoryHandleTypeFlagBits handleType,
                             int fd,
                             VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(pvr_device, device, _device);

   switch (handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
      /* FIXME: This should only allow memory types having
       * VK_MEMORY_PROPERTY_HOST_CACHED_BIT flag set, as
       * dma-buf should be imported using cacheable memory types,
       * given exporter's mmap will always map it as cacheable.
       * Ref:
       * https://www.kernel.org/doc/html/latest/driver-api/dma-buf.html#c.dma_buf_ops
       */
      pMemoryFdProperties->memoryTypeBits =
         (1 << device->pdevice->memory.memoryTypeCount) - 1;
      return VK_SUCCESS;
   default:
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }
}

/* Trims closer together than this keep what the device keeps for all pools. */
#define PVR_DEVICE_TRIM_INTERVAL_NS (1000ll * 1000ll * 1000ll)

void pvr_TrimCommandPool(VkDevice _device,
                         VkCommandPool commandPool,
                         VkCommandPoolTrimFlags flags)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const int64_t now = os_time_get_nano();

   vk_common_TrimCommandPool(_device, commandPool, flags);

   /* An application may trim between two frames: Zink does when it has had
    * nothing to submit twice in a row, which a Wayland compositor on it does
    * after every frame. The render state the next frame needs would then be
    * made again, scratch buffer included, at every frame. One that has
    * stopped drawing trims further apart, or once.
    */
   if (now - p_atomic_xchg(&device->last_trim, now) <
       PVR_DEVICE_TRIM_INTERVAL_NS)
      return;

   /* The pools' command buffers sub-allocate from the device's sub-allocators,
    * which keep the buffer objects they freed for the next command buffers.
    */
   pvr_bo_suballocator_trim(&device->suballoc_general);
   pvr_bo_suballocator_trim(&device->suballoc_csb);
   pvr_bo_suballocator_trim(&device->suballoc_pds);
   pvr_bo_suballocator_trim(&device->suballoc_transfer);
   pvr_bo_suballocator_trim(&device->suballoc_usc);
   pvr_bo_suballocator_trim(&device->suballoc_vis_test);

   /* As are the render states, their render targets and scratch buffers, kept
    * for renders to come.
    */
   pvr_render_state_cache_trim(device);
   pvr_spm_scratch_buffer_store_trim(device);
}

void pvr_FreeMemory(VkDevice _device,
                    VkDeviceMemory _mem,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, _mem);

   if (!mem)
      return;

   const VkMemoryType *mem_type =
      &device->pdevice->memory.memoryTypes[mem->vk.memory_type_index];

   vk_device_memory_report_emit(&device->vk, VK_SUCCESS, /* is_alloc */ false,
                                mem->vk.import_handle_type != 0,
                                (uintptr_t)mem->bo, mem->bo->size,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uintptr_t)mem, mem_type->heapIndex);

   /* From the Vulkan spec (§11.2.13. Freeing Device Memory):
    *   If a memory object is mapped at the time it is freed, it is implicitly
    *   unmapped.
    */
   if (mem->bo->map)
      device->ws->ops->buffer_unmap(mem->bo, false);

   if (mem->vma)
      pvr_device_memory_unmap(device, mem, device->heaps.general_heap, mem->vma);

   if (mem->fbc_vma)
      pvr_device_memory_unmap(device, mem, device->heaps.fbc_heap, mem->fbc_vma);

   simple_mtx_destroy(&mem->vma_mtx);

   device->ws->ops->buffer_destroy(mem->bo);

   vk_device_memory_destroy(&device->vk, pAllocator, &mem->vk);
}

/* The largest memory whose mapping stays after the application unmaps it. */
#define PVR_MAX_KEPT_MAP_SIZE (16U * 1024U * 1024U)

VkResult pvr_MapMemory2(VkDevice _device,
                        const VkMemoryMapInfo *pMemoryMapInfo,
                        void **ppData)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, pMemoryMapInfo->memory);
   VkDeviceSize offset;
   VkDeviceSize size;
   VkResult result;

   if (!mem) {
      *ppData = NULL;
      return VK_SUCCESS;
   }

   offset = pMemoryMapInfo->offset;
   size = vk_device_memory_range(&mem->vk, offset, pMemoryMapInfo->size);

   void *addr = NULL;
   if (pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT) {
      const VkMemoryMapPlacedInfoEXT *placed_info =
         vk_find_struct_const(pMemoryMapInfo->pNext,
                              MEMORY_MAP_PLACED_INFO_EXT);
      addr = placed_info->pPlacedAddress;
   }

   /* From the Vulkan spec version 1.0.32 docs for MapMemory:
    *
    *  * If size is not equal to VK_WHOLE_SIZE, size must be greater than 0
    *    assert(size != 0);
    *  * If size is not equal to VK_WHOLE_SIZE, size must be less than or
    *    equal to the size of the memory minus offset
    */

   assert(size > 0);
   assert(offset + size <= mem->bo->size);

   /* From the Vulkan 1.2.194 spec:
    *
    *    "memory must not be currently host mapped"
    */
   if (mem->host_mapped) {
      return vk_errorf(device,
                       VK_ERROR_MEMORY_MAP_FAILED,
                       "Memory object already mapped.");
   }

   vk_foreach_struct_const (sType, ext, pMemoryMapInfo->pNext) {
      vk_debug_ignored_stype(sType);
   }

   /* A mapping kept from an earlier map is somewhere else than placed. */
   if (addr && mem->bo->map && mem->bo->map != addr) {
      result = device->ws->ops->buffer_unmap(mem->bo, false);
      if (result != VK_SUCCESS)
         return result;
   }

   /* Map it all at once */
   if (!mem->bo->map) {
      result = device->ws->ops->buffer_map(mem->bo, addr);
      if (result != VK_SUCCESS)
         return result;
   }

   mem->host_mapped = true;
   mem->map_placed = !!addr;

   *ppData = (uint8_t *)mem->bo->map + offset;

   return VK_SUCCESS;
}

VkResult pvr_UnmapMemory2(VkDevice _device,
                          const VkMemoryUnmapInfo *pMemoryUnmapInfo)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, pMemoryUnmapInfo->memory);

   if (!mem || !mem->host_mapped)
      return VK_SUCCESS;

   const bool reserve =
      !!(pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT);

   mem->host_mapped = false;

   /* Keep the mapping for the next map, as applications that map memory for
    * each transfer, Zink among them, would otherwise map it anew every time
    * and take a fault for each page they touch. An address the application
    * placed is its own again, and large memory is unmapped not to hold much
    * of the address space of 32-bit processes.
    */
   if (!reserve && !mem->map_placed &&
       mem->bo->size <= PVR_MAX_KEPT_MAP_SIZE) {
      return VK_SUCCESS;
   }

   mem->map_placed = false;

   return device->ws->ops->buffer_unmap(mem->bo, reserve);
}

static VkResult pvr_sync_memory_ranges(struct pvr_device *device,
                                       uint32_t count,
                                       const VkMappedMemoryRange *ranges,
                                       bool invalidate)
{
   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, ranges[i].memory);

      if (!mem->cpu_cached)
         continue;

      const uint64_t size = ranges[i].size == VK_WHOLE_SIZE
                               ? mem->bo->size - ranges[i].offset
                               : ranges[i].size;
      VkResult result = device->ws->ops->buffer_sync(mem->bo,
                                                     ranges[i].offset,
                                                     size,
                                                     invalidate);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

VkResult pvr_FlushMappedMemoryRanges(VkDevice _device,
                                     uint32_t memoryRangeCount,
                                     const VkMappedMemoryRange *pMemoryRanges)
{
   VK_FROM_HANDLE(pvr_device, device, _device);

   return pvr_sync_memory_ranges(device,
                                 memoryRangeCount,
                                 pMemoryRanges,
                                 false);
}

VkResult
pvr_InvalidateMappedMemoryRanges(VkDevice _device,
                                 uint32_t memoryRangeCount,
                                 const VkMappedMemoryRange *pMemoryRanges)
{
   VK_FROM_HANDLE(pvr_device, device, _device);

   return pvr_sync_memory_ranges(device,
                                 memoryRangeCount,
                                 pMemoryRanges,
                                 true);
}

void pvr_GetImageSparseMemoryRequirements2(
   VkDevice device,
   const VkImageSparseMemoryRequirementsInfo2 *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0;
}

void pvr_GetDeviceMemoryCommitment(VkDevice device,
                                   VkDeviceMemory memory,
                                   VkDeviceSize *pCommittedMemoryInBytes)
{
   *pCommittedMemoryInBytes = 0;
}

/* The mapping that the memories importing a buffer share, in the general
 * heap and in the window for compressed images, and how many memories use
 * each.
 */
struct pvr_imported_map {
   struct pvr_winsys_vma *vma[2];
   pvr_dev_addr_t dev_addr[2];
   uint32_t users[2];
};

/* Imported buffers are the winsys's own for as long as one memory imports
 * them, so their memories share a mapping of them (the winsys gives the same
 * buffer for the same GEM handle); buffer device address capture places
 * the mapping of each memory itself.
 */
static inline bool
pvr_device_memory_map_is_shared(struct pvr_device_memory *mem)
{
   return mem->vk.import_handle_type && !mem->capture_replay;
}

static VkResult pvr_device_memory_map_new(struct pvr_device *device,
                                          struct pvr_device_memory *mem,
                                          struct pvr_winsys_heap *heap,
                                          struct pvr_winsys_vma **const vma_out,
                                          pvr_dev_addr_t *const dev_addr_out);

/* Maps the whole memory into a heap. */
static VkResult pvr_device_memory_map(struct pvr_device *device,
                                      struct pvr_device_memory *mem,
                                      struct pvr_winsys_heap *heap,
                                      struct pvr_winsys_vma **const vma_out,
                                      pvr_dev_addr_t *const dev_addr_out)
{
   const unsigned h = heap == device->heaps.fbc_heap;
   struct pvr_imported_map *map;
   VkResult result;

   if (!pvr_device_memory_map_is_shared(mem))
      return pvr_device_memory_map_new(device, mem, heap, vma_out, dev_addr_out);

   simple_mtx_lock(&device->imported_maps_mtx);

   if (!device->imported_maps)
      device->imported_maps = _mesa_pointer_hash_table_create(NULL);

   struct hash_entry *entry =
      device->imported_maps
         ? _mesa_hash_table_search(device->imported_maps, mem->bo)
         : NULL;
   map = entry ? entry->data : NULL;

   if (map && map->vma[h]) {
      map->users[h]++;
      *vma_out = map->vma[h];
      *dev_addr_out = map->dev_addr[h];
      simple_mtx_unlock(&device->imported_maps_mtx);
      return VK_SUCCESS;
   }

   if (!device->imported_maps || (!map && !(map = calloc(1, sizeof(*map))))) {
      simple_mtx_unlock(&device->imported_maps_mtx);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   result = pvr_device_memory_map_new(device, mem, heap, vma_out, dev_addr_out);
   if (result == VK_SUCCESS) {
      map->vma[h] = *vma_out;
      map->dev_addr[h] = *dev_addr_out;
      map->users[h] = 1;

      if (!entry)
         _mesa_hash_table_insert(device->imported_maps, mem->bo, map);
   } else if (!entry) {
      free(map);
   }

   simple_mtx_unlock(&device->imported_maps_mtx);

   return result;
}

/* Unmaps the memory from a heap, or leaves the mapping to the other memories
 * that import its buffer.
 */
static void pvr_device_memory_unmap(struct pvr_device *device,
                                    struct pvr_device_memory *mem,
                                    struct pvr_winsys_heap *heap,
                                    struct pvr_winsys_vma *vma)
{
   const unsigned h = heap == device->heaps.fbc_heap;

   if (pvr_device_memory_map_is_shared(mem)) {
      simple_mtx_lock(&device->imported_maps_mtx);

      struct hash_entry *entry =
         _mesa_hash_table_search(device->imported_maps, mem->bo);
      struct pvr_imported_map *map = entry->data;

      assert(map->vma[h] == vma && map->users[h]);
      if (--map->users[h]) {
         simple_mtx_unlock(&device->imported_maps_mtx);
         return;
      }

      map->vma[h] = NULL;
      if (!map->vma[!h]) {
         _mesa_hash_table_remove(device->imported_maps, entry);
         free(map);
      }

      simple_mtx_unlock(&device->imported_maps_mtx);
   }

   device->ws->ops->vma_unmap(vma);
   device->ws->ops->heap_free(vma);
}

static VkResult pvr_device_memory_map_new(struct pvr_device *device,
                                          struct pvr_device_memory *mem,
                                          struct pvr_winsys_heap *heap,
                                          struct pvr_winsys_vma **const vma_out,
                                          pvr_dev_addr_t *const dev_addr_out)
{
   struct pvr_winsys_vma *vma;
   VkResult result;

   if (mem->capture_replay && heap == device->heaps.general_heap) {
      result = device->ws->ops->heap_alloc_placed(heap,
                                                  mem->capture_addr,
                                                  true,
                                                  mem->bo->size,
                                                  heap->page_size,
                                                  &vma);
   } else {
      result = device->ws->ops->heap_alloc(heap,
                                           mem->bo->size,
                                           heap->page_size,
                                           &vma);
   }
   if (result != VK_SUCCESS)
      return result;

   result = device->ws->ops->vma_map(vma,
                                     mem->bo,
                                     0,
                                     mem->bo->size,
                                     dev_addr_out);
   if (result != VK_SUCCESS) {
      device->ws->ops->heap_free(vma);
      return result;
   }

   *vma_out = vma;

   return VK_SUCCESS;
}

VkResult pvr_bind_memory(struct pvr_device *device,
                         struct pvr_winsys_heap *heap,
                         struct pvr_device_memory *mem,
                         VkDeviceSize offset,
                         VkDeviceSize size,
                         VkDeviceSize alignment,
                         struct pvr_winsys_vma **const vma_out,
                         pvr_dev_addr_t *const dev_addr_out)
{
   VkDeviceSize virt_size = size + (offset & (heap->page_size - 1));
   struct pvr_winsys_vma *vma;
   pvr_dev_addr_t dev_addr;
   VkResult result;

   /* Valid usage:
    *
    *   "memoryOffset must be an integer multiple of the alignment member of
    *    the VkMemoryRequirements structure returned from a call to
    *    vkGetBufferMemoryRequirements with buffer"
    *
    *   "memoryOffset must be an integer multiple of the alignment member of
    *    the VkMemoryRequirements structure returned from a call to
    *    vkGetImageMemoryRequirements with image"
    */
   assert(offset % alignment == 0);
   assert(offset < mem->bo->size);

   /* Buffers and images take their addresses in the memory's own mapping,
    * made once, as mapping and unmapping each of them costs the kernel a
    * flush of the GPU's MMU caches: Zink binds a buffer of its own for every
    * transfer. Compressed images do the same in their window, which holds
    * 4 GiB: Zink makes one for every frame on some paths of video.
    */
   if (heap == device->heaps.general_heap) {
      simple_mtx_lock(&mem->vma_mtx);
      result = mem->vma ? VK_SUCCESS
                        : pvr_device_memory_map(device,
                                                mem,
                                                heap,
                                                &mem->vma,
                                                &mem->dev_addr);
      simple_mtx_unlock(&mem->vma_mtx);

      if (result != VK_SUCCESS)
         return result;

      *dev_addr_out = PVR_DEV_ADDR_OFFSET(mem->dev_addr, offset);
      *vma_out = NULL;

      return VK_SUCCESS;
   }

   if (heap == device->heaps.fbc_heap) {
      simple_mtx_lock(&mem->vma_mtx);
      result = mem->fbc_vma ? VK_SUCCESS
                            : pvr_device_memory_map(device,
                                                    mem,
                                                    heap,
                                                    &mem->fbc_vma,
                                                    &mem->fbc_dev_addr);
      simple_mtx_unlock(&mem->vma_mtx);

      if (result != VK_SUCCESS)
         return result;

      *dev_addr_out = PVR_DEV_ADDR_OFFSET(mem->fbc_dev_addr, offset);
      *vma_out = NULL;

      return VK_SUCCESS;
   }

   result = device->ws->ops->heap_alloc(heap, virt_size, alignment, &vma);
   if (result != VK_SUCCESS)
      goto err_out;

   result = device->ws->ops->vma_map(vma, mem->bo, offset, size, &dev_addr);
   if (result != VK_SUCCESS)
      goto err_free_vma;

   *dev_addr_out = dev_addr;
   *vma_out = vma;

   return VK_SUCCESS;

err_free_vma:
   device->ws->ops->heap_free(vma);

err_out:
   return result;
}

void pvr_unbind_memory(struct pvr_device *device, struct pvr_winsys_vma *vma)
{
   /* Resources in the memory's own mapping leave it to the memory. */
   if (!vma)
      return;

   device->ws->ops->vma_unmap(vma);
   device->ws->ops->heap_free(vma);
}

VkResult pvr_BindBufferMemory2(VkDevice _device,
                               uint32_t bindInfoCount,
                               const VkBindBufferMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult first_result = VK_SUCCESS;

   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(pvr_buffer, buffer, pBindInfos[i].buffer);
      const VkBindMemoryStatus *bind_status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS);

      VkResult result = pvr_bind_memory(device,
                                        device->heaps.general_heap,
                                        mem,
                                        pBindInfos[i].memoryOffset,
                                        buffer->vk.size,
                                        buffer->alignment,
                                        &buffer->vma,
                                        &buffer->dev_addr);
      if (result == VK_SUCCESS)
         buffer->vk.device_address = buffer->dev_addr.addr;

      if (bind_status)
         *bind_status->pResult = result;

      if (first_result == VK_SUCCESS)
         first_result = result;
   }

   return first_result;
}

/* Event functions. */

VkResult pvr_CreateEvent(VkDevice _device,
                         const VkEventCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkEvent *pEvent)
{
   VK_FROM_HANDLE(pvr_device, device, _device);

   struct pvr_event *event = vk_object_alloc(&device->vk,
                                             pAllocator,
                                             sizeof(*event),
                                             VK_OBJECT_TYPE_EVENT);
   if (!event)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* The queue signals this syncobj when it sets or resets the event, so
    * that vkGetEventStatus() never sees it replaced.
    */
   VkResult result = vk_sync_create(&device->vk,
                                    &device->pdevice->ws->syncobj_type,
                                    0U,
                                    0UL,
                                    &event->sync);
   if (result != VK_SUCCESS) {
      vk_object_free(&device->vk, pAllocator, event);
      return result;
   }

   event->state = PVR_EVENT_STATE_RESET_BY_HOST;

   *pEvent = pvr_event_to_handle(event);

   return VK_SUCCESS;
}

void pvr_DestroyEvent(VkDevice _device,
                      VkEvent _event,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_event, event, _event);

   if (!event)
      return;

   vk_sync_destroy(&device->vk, event->sync);

   vk_object_free(&device->vk, pAllocator, event);
}

VkResult pvr_GetEventStatus(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_event, event, _event);
   VkResult result;

   switch (event->state) {
   case PVR_EVENT_STATE_SET_BY_DEVICE:
      result =
         vk_sync_wait(&device->vk, event->sync, 0U, VK_SYNC_WAIT_COMPLETE, 0);
      result = (result == VK_SUCCESS) ? VK_EVENT_SET : VK_EVENT_RESET;
      break;

   case PVR_EVENT_STATE_RESET_BY_DEVICE:
      result =
         vk_sync_wait(&device->vk, event->sync, 0U, VK_SYNC_WAIT_COMPLETE, 0);
      result = (result == VK_SUCCESS) ? VK_EVENT_RESET : VK_EVENT_SET;
      break;

   case PVR_EVENT_STATE_SET_BY_HOST:
      result = VK_EVENT_SET;
      break;

   case PVR_EVENT_STATE_RESET_BY_HOST:
      result = VK_EVENT_RESET;
      break;

   default:
      UNREACHABLE("Event object in unknown state");
   }

   return result;
}

VkResult pvr_SetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_event, event, _event);

   const VkResult result = vk_sync_signal(&device->vk, event->sync, 0);
   if (result != VK_SUCCESS)
      return result;

   event->state = PVR_EVENT_STATE_SET_BY_HOST;

   return VK_SUCCESS;
}

VkResult pvr_ResetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_event, event, _event);

   const VkResult result = vk_sync_reset(&device->vk, event->sync);
   if (result != VK_SUCCESS)
      return result;

   event->state = PVR_EVENT_STATE_RESET_BY_HOST;

   return VK_SUCCESS;
}

/* Buffer functions. */

/* A buffer takes its address in the one mapping of its memory
 * (pvr_bind_memory()); a cache line keeps the buffers and images of a memory
 * off each other's lines.
 */
static uint32_t pvr_buffer_alignment(const struct pvr_device *device)
{
   return pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
}

VkResult pvr_CreateBuffer(VkDevice _device,
                          const VkBufferCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const uint32_t alignment = pvr_buffer_alignment(device);
   struct pvr_buffer *buffer;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);

   /* We check against (ULONG_MAX - alignment) to prevent overflow issues */
   if (pCreateInfo->size >= ULONG_MAX - alignment)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   buffer =
      vk_buffer_create(&device->vk, pCreateInfo, pAllocator, sizeof(*buffer));
   if (!buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   assert(buffer->vk.usage != 0);
   buffer->alignment = alignment;

   *pBuffer = pvr_buffer_to_handle(buffer);

   return VK_SUCCESS;
}

VkDeviceAddress
pvr_GetBufferDeviceAddress(UNUSED VkDevice device,
                           const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, pInfo->buffer);

   return buffer->dev_addr.addr;
}

uint64_t
pvr_GetBufferOpaqueCaptureAddress(UNUSED VkDevice device,
                                  UNUSED const VkBufferDeviceAddressInfo *pInfo)
{
   /* A buffer's address is that of its memory plus the offset it is bound
    * at, so the memory's capture address is all a replay needs.
    */
   return 0;
}

uint64_t pvr_GetDeviceMemoryOpaqueCaptureAddress(
   VkDevice _device,
   const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, pInfo->memory);
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&mem->vma_mtx);
   if (!mem->vma) {
      result = pvr_device_memory_map(device,
                                     mem,
                                     device->heaps.general_heap,
                                     &mem->vma,
                                     &mem->dev_addr);
   }
   simple_mtx_unlock(&mem->vma_mtx);

   return result == VK_SUCCESS ? mem->dev_addr.addr : 0;
}

void pvr_DestroyBuffer(VkDevice _device,
                       VkBuffer _buffer,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);

   if (!buffer)
      return;

   if (buffer->vma)
      pvr_unbind_memory(device, buffer->vma);

   vk_buffer_destroy(&device->vk, pAllocator, &buffer->vk);
}

VkResult pvr_gpu_upload(struct pvr_device *device,
                        struct pvr_winsys_heap *heap,
                        const void *data,
                        size_t size,
                        uint64_t alignment,
                        struct pvr_suballoc_bo **const pvr_bo_out)
{
   struct pvr_suballoc_bo *suballoc_bo = NULL;
   struct pvr_suballocator *allocator;
   VkResult result;
   void *map;

   assert(size > 0);

   if (heap == device->heaps.general_heap)
      allocator = &device->suballoc_general;
   else if (heap == device->heaps.pds_heap)
      allocator = &device->suballoc_pds;
   else if (heap == device->heaps.transfer_frag_heap)
      allocator = &device->suballoc_transfer;
   else if (heap == device->heaps.usc_heap)
      allocator = &device->suballoc_usc;
   else
      UNREACHABLE("Unknown heap type");

   result = pvr_bo_suballoc(allocator, size, alignment, false, &suballoc_bo);
   if (result != VK_SUCCESS)
      return result;

   map = pvr_bo_suballoc_get_map_addr(suballoc_bo);
   if (data)
      memcpy(map, data, size);

   *pvr_bo_out = suballoc_bo;

   return VK_SUCCESS;
}

VkResult pvr_gpu_upload_usc(struct pvr_device *device,
                            const void *code,
                            size_t code_size,
                            uint64_t code_alignment,
                            struct pvr_suballoc_bo **const pvr_bo_out)
{
   struct pvr_suballoc_bo *suballoc_bo = NULL;
   VkResult result;
   void *map;

   assert(code_size > 0);

   /* The USC will prefetch the next instruction, so over allocate by 1
    * instruction to prevent reading off the end of a page into a potentially
    * unallocated page.
    */
   result = pvr_bo_suballoc(&device->suballoc_usc,
                            code_size + ROGUE_MAX_INSTR_BYTES,
                            code_alignment,
                            false,
                            &suballoc_bo);
   if (result != VK_SUCCESS)
      return result;

   map = pvr_bo_suballoc_get_map_addr(suballoc_bo);
   memcpy(map, code, code_size);

   *pvr_bo_out = suballoc_bo;

   return VK_SUCCESS;
}

/**
 * \brief Upload PDS program data and code segments from host memory to device
 * memory.
 *
 * \param[in] device            Logical device pointer.
 * \param[in] data              Pointer to PDS data segment to upload.
 * \param[in] data_size_dwords  Size of PDS data segment in dwords.
 * \param[in] data_alignment    Required alignment of the PDS data segment in
 *                              bytes. Must be a power of two.
 * \param[in] code              Pointer to PDS code segment to upload.
 * \param[in] code_size_dwords  Size of PDS code segment in dwords.
 * \param[in] code_alignment    Required alignment of the PDS code segment in
 *                              bytes. Must be a power of two.
 * \param[in] min_alignment     Minimum alignment of the bo holding the PDS
 *                              program in bytes.
 * \param[out] pds_upload_out   On success will be initialized based on the
 *                              uploaded PDS program.
 * \return VK_SUCCESS on success, or error code otherwise.
 */
VkResult pvr_gpu_upload_pds(struct pvr_device *device,
                            const uint32_t *data,
                            uint32_t data_size_dwords,
                            uint32_t data_alignment,
                            const uint32_t *code,
                            uint32_t code_size_dwords,
                            uint32_t code_alignment,
                            uint64_t min_alignment,
                            struct pvr_pds_upload *const pds_upload_out)
{
   /* All alignment and sizes below are in bytes. */
   const size_t data_size = PVR_DW_TO_BYTES(data_size_dwords);
   const size_t code_size = PVR_DW_TO_BYTES(code_size_dwords);
   const uint64_t data_aligned_size = ALIGN_POT(data_size, data_alignment);
   const uint64_t code_aligned_size = ALIGN_POT(code_size, code_alignment);
   const uint32_t code_offset = ALIGN_POT(data_aligned_size, code_alignment);
   const uint64_t bo_alignment = MAX2(min_alignment, data_alignment);
   const uint64_t bo_size = (!!code) ? (code_offset + code_aligned_size)
                                     : data_aligned_size;
   VkResult result;
   void *map;

   assert(code || data);
   assert(!code || (code_size_dwords != 0 && code_alignment != 0));
   assert(!data || (data_size_dwords != 0 && data_alignment != 0));

   result = pvr_bo_suballoc(&device->suballoc_pds,
                            bo_size,
                            bo_alignment,
                            true,
                            &pds_upload_out->pvr_bo);
   if (result != VK_SUCCESS)
      return result;

   map = pvr_bo_suballoc_get_map_addr(pds_upload_out->pvr_bo);

   if (data) {
      memcpy(map, data, data_size);

      pds_upload_out->data_offset = pds_upload_out->pvr_bo->dev_addr.addr -
                                    device->heaps.pds_heap->base_addr.addr;

      /* Store data size in dwords. */
      assert(data_aligned_size % 4 == 0);
      pds_upload_out->data_size = data_aligned_size / 4;
   } else {
      pds_upload_out->data_offset = 0;
      pds_upload_out->data_size = 0;
   }

   if (code) {
      memcpy((uint8_t *)map + code_offset, code, code_size);

      pds_upload_out->code_offset =
         (pds_upload_out->pvr_bo->dev_addr.addr + code_offset) -
         device->heaps.pds_heap->base_addr.addr;

      /* Store code size in dwords. */
      assert(code_aligned_size % 4 == 0);
      pds_upload_out->code_size = code_aligned_size / 4;
   } else {
      pds_upload_out->code_offset = 0;
      pds_upload_out->code_size = 0;
   }

   return VK_SUCCESS;
}

/* The number of unused render target sets the device keeps, for framebuffers
 * made again at the sizes of destroyed ones.
 */
#define PVR_MAX_UNUSED_RENDER_TARGET_SETS 8U

static uint32_t pvr_render_target_set_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct pvr_render_target_set_key));
}

static bool pvr_render_target_set_key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(struct pvr_render_target_set_key));
}

static void pvr_render_target_set_destroy(struct pvr_device *device,
                                          struct pvr_render_target_set *set)
{
   const uint32_t render_targets_count =
      PVR_RENDER_TARGETS_PER_FRAMEBUFFER(&device->pdevice->dev_info);

   for (uint32_t i = 0; i < render_targets_count; i++) {
      pvr_render_targets_datasets_destroy(&set->targets[i]);
      pthread_mutex_destroy(&set->targets[i].mutex);
   }

   vk_free(&device->vk.alloc, set);
}

/* Finds the render target set of the size on the device, or sets one up, and
 * takes a reference to it.
 */
VkResult pvr_render_target_set_get(struct pvr_device *device,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t layers,
                                   struct pvr_render_target_set **const set_out)
{
   const uint32_t render_targets_count =
      PVR_RENDER_TARGETS_PER_FRAMEBUFFER(&device->pdevice->dev_info);
   const struct pvr_render_target_set_key key = {
      .width = width,
      .height = height,
      .layers = layers,
   };
   struct pvr_render_target_set *set;
   struct hash_entry *entry;
   uint32_t i;

   simple_mtx_lock(&device->render_target_sets.mtx);

   entry = _mesa_hash_table_search(device->render_target_sets.sets, &key);
   if (entry) {
      set = entry->data;

      if (set->ref_count++ == 0) {
         list_del(&set->link);
         device->render_target_sets.unused_count--;
      }

      simple_mtx_unlock(&device->render_target_sets.mtx);

      *set_out = set;

      return VK_SUCCESS;
   }

   set = vk_zalloc(&device->vk.alloc,
                   sizeof(*set) + sizeof(set->targets[0]) * render_targets_count,
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!set)
      goto err_unlock;

   set->key = key;
   set->ref_count = 1;

   for (i = 0; i < render_targets_count; i++) {
      if (pthread_mutex_init(&set->targets[i].mutex, NULL))
         goto err_mutex_destroy;
   }

   if (!_mesa_hash_table_insert(device->render_target_sets.sets,
                                &set->key,
                                set)) {
      goto err_mutex_destroy;
   }

   simple_mtx_unlock(&device->render_target_sets.mtx);

   *set_out = set;

   return VK_SUCCESS;

err_mutex_destroy:
   while (i--)
      pthread_mutex_destroy(&set->targets[i].mutex);

   vk_free(&device->vk.alloc, set);

err_unlock:
   simple_mtx_unlock(&device->render_target_sets.mtx);

   return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
}

/* Drops a render state's reference to its render target set. No job of the
 * render state is pending any more; jobs of other render states may still be,
 * and they hold the set.
 */
void pvr_render_target_set_release(struct pvr_device *device,
                                   struct pvr_render_target_set *set)
{
   simple_mtx_lock(&device->render_target_sets.mtx);

   assert(set->ref_count > 0);
   if (--set->ref_count == 0) {
      list_addtail(&set->link, &device->render_target_sets.unused);

      if (++device->render_target_sets.unused_count >
          PVR_MAX_UNUSED_RENDER_TARGET_SETS) {
         struct pvr_render_target_set *oldest =
            list_first_entry(&device->render_target_sets.unused,
                             struct pvr_render_target_set,
                             link);

         list_del(&oldest->link);
         device->render_target_sets.unused_count--;

         _mesa_hash_table_remove_key(device->render_target_sets.sets,
                                     &oldest->key);
         pvr_render_target_set_destroy(device, oldest);
      }
   }

   simple_mtx_unlock(&device->render_target_sets.mtx);
}

void pvr_render_state_cleanup(struct pvr_device *device,
                              const VkAllocationCallbacks *pAllocator,
                              const struct pvr_render_state *rstate)
{
   if (!rstate)
      return;

   for (uint32_t i = 0; i < rstate->render_count; i++) {
      pvr_spm_finish_bgobj_state(device,
                                 &rstate->spm_bgobj_state_per_render[i]);

      pvr_spm_finish_eot_state(device, &rstate->spm_eot_state_per_render[i]);
   }

   pvr_spm_scratch_buffer_release(device, rstate->scratch_buffer);
   pvr_render_target_set_release(device, rstate->render_target_set);
   pvr_bo_suballoc_free(rstate->ppp_state_bo);
   vk_free2(&device->vk.alloc, pAllocator, rstate->spm_eot_state_per_render);
}

/* How many render states the device keeps while no framebuffer or command
 * buffer uses them, and how large their scratch buffers for partial renders,
 * the most of their memory, may be in all: the states of the largest renders
 * are not kept.
 */
#define PVR_MAX_UNUSED_RENDER_STATES 16U
#define PVR_MAX_UNUSED_RENDER_STATES_SCRATCH_SIZE (32ULL * 1024ULL * 1024ULL)

static uint32_t pvr_render_state_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct pvr_render_state_key));
}

static bool pvr_render_state_key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(struct pvr_render_state_key));
}

VkResult pvr_render_state_cache_init(struct pvr_device *device)
{
   device->render_states.states =
      _mesa_hash_table_create(NULL,
                              pvr_render_state_key_hash,
                              pvr_render_state_key_equal);
   if (!device->render_states.states)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   device->render_target_sets.sets =
      _mesa_hash_table_create(NULL,
                              pvr_render_target_set_key_hash,
                              pvr_render_target_set_key_equal);
   if (!device->render_target_sets.sets) {
      _mesa_hash_table_destroy(device->render_states.states, NULL);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   simple_mtx_init(&device->render_states.mtx, mtx_plain);
   list_inithead(&device->render_states.unused);
   device->render_states.unused_count = 0;
   device->render_states.unused_scratch_size = 0;

   simple_mtx_init(&device->render_target_sets.mtx, mtx_plain);
   list_inithead(&device->render_target_sets.unused);
   device->render_target_sets.unused_count = 0;

   return VK_SUCCESS;
}

static void pvr_render_state_destroy(struct pvr_device *device,
                                     struct pvr_render_state *rstate)
{
   pvr_render_state_cleanup(device, NULL, rstate);
   vk_free(&device->vk.alloc, rstate);
}

void pvr_render_state_cache_finish(struct pvr_device *device)
{
   hash_table_foreach (device->render_states.states, entry)
      pvr_render_state_destroy(device, entry->data);

   _mesa_hash_table_destroy(device->render_states.states, NULL);
   simple_mtx_destroy(&device->render_states.mtx);

   /* The render states released their sets; those of framebuffers the
    * application did not destroy go with the device too.
    */
   hash_table_foreach (device->render_target_sets.sets, entry)
      pvr_render_target_set_destroy(device, entry->data);

   _mesa_hash_table_destroy(device->render_target_sets.sets, NULL);
   simple_mtx_destroy(&device->render_target_sets.mtx);
}

/* Drops the reference of a framebuffer that is destroyed, or of a command
 * buffer that is no longer pending: no job that used the state through it is
 * pending.
 */
void pvr_render_state_release(struct pvr_device *device,
                              struct pvr_render_state *rstate)
{
   simple_mtx_lock(&device->render_states.mtx);

   assert(rstate->ref_count > 0);
   if (--rstate->ref_count == 0 && rstate->uncached) {
      pvr_render_state_destroy(device, rstate);
   } else if (rstate->ref_count == 0) {
      list_addtail(&rstate->link, &device->render_states.unused);
      device->render_states.unused_count++;
      device->render_states.unused_scratch_size += rstate->scratch_buffer_size;

      while (device->render_states.unused_count >
                PVR_MAX_UNUSED_RENDER_STATES ||
             device->render_states.unused_scratch_size >
                PVR_MAX_UNUSED_RENDER_STATES_SCRATCH_SIZE) {
         struct pvr_render_state *oldest =
            list_first_entry(&device->render_states.unused,
                             struct pvr_render_state,
                             link);

         list_del(&oldest->link);
         device->render_states.unused_count--;
         device->render_states.unused_scratch_size -=
            oldest->scratch_buffer_size;

         _mesa_hash_table_remove_key(device->render_states.states,
                                     &oldest->key);
         pvr_render_state_destroy(device, oldest);
      }
   }

   simple_mtx_unlock(&device->render_states.mtx);
}

/* Takes the render states of the framebuffers of a render pass that is
 * destroyed out of the cache, as no framebuffer can be made with the pass
 * any more: those that framebuffers still hold go with the last of them.
 */
void pvr_render_state_cache_remove_pass(struct pvr_device *device,
                                        uint64_t render_pass_id)
{
   simple_mtx_lock(&device->render_states.mtx);

   hash_table_foreach (device->render_states.states, entry) {
      struct pvr_render_state *rstate = entry->data;

      if (rstate->key.render_pass_id != render_pass_id)
         continue;

      _mesa_hash_table_remove(device->render_states.states, entry);

      if (rstate->ref_count > 0) {
         rstate->uncached = true;
         continue;
      }

      list_del(&rstate->link);
      device->render_states.unused_count--;
      device->render_states.unused_scratch_size -= rstate->scratch_buffer_size;

      pvr_render_state_destroy(device, rstate);
   }

   simple_mtx_unlock(&device->render_states.mtx);
}

/* Frees the render states no framebuffer or command buffer uses: none of their
 * jobs is pending. Their render target sets stay with the unused ones, as the
 * parameter buffer their datasets have grown is what the next renders of their
 * size need.
 */
void pvr_render_state_cache_trim(struct pvr_device *device)
{
   simple_mtx_lock(&device->render_states.mtx);

   list_for_each_entry_safe (struct pvr_render_state,
                             rstate,
                             &device->render_states.unused,
                             link) {
      list_del(&rstate->link);
      _mesa_hash_table_remove_key(device->render_states.states, &rstate->key);
      pvr_render_state_destroy(device, rstate);
   }
   device->render_states.unused_count = 0;
   device->render_states.unused_scratch_size = 0;

   simple_mtx_unlock(&device->render_states.mtx);
}

void pvr_GetBufferMemoryRequirements2(
   VkDevice _device,
   const VkBufferMemoryRequirementsInfo2 *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, pInfo->buffer);
   VK_FROM_HANDLE(pvr_device, device, _device);
   uint64_t size;

   /* The Vulkan 1.0.166 spec says:
    *
    *    memoryTypeBits is a bitmask and contains one bit set for every
    *    supported memory type for the resource. Bit 'i' is set if and only
    *    if the memory type 'i' in the VkPhysicalDeviceMemoryProperties
    *    structure for the physical device is supported for the resource.
    *
    * All types are currently supported for buffers.
    */
   pMemoryRequirements->memoryRequirements.memoryTypeBits =
      (1ul << device->pdevice->memory.memoryTypeCount) - 1;

   pMemoryRequirements->memoryRequirements.alignment = buffer->alignment;

   /* Reads may go past the end of the buffer by the padding, which has to be
    * in the memory: the buffer may be bound at its end.
    */
   size = buffer->vk.size + PVR_BUFFER_MEMORY_PADDING_SIZE;

   /* Use align64 to prevent overflow for large buffers (> 4GB). */
   pMemoryRequirements->memoryRequirements.size =
      align64(size, buffer->alignment);

   vk_foreach_struct (sType, ext, pMemoryRequirements->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *req =
            (VkMemoryDedicatedRequirements *)ext;

         req->requiresDedicatedAllocation = false;
         req->prefersDedicatedAllocation = false;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

void pvr_GetDeviceBufferMemoryRequirements(
   VkDevice _device,
   const VkDeviceBufferMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_buffer buffer = { 0 };

   /* Initialize a minimal buffer structure */
   vk_buffer_init(&device->vk, &buffer.vk, pInfo->pCreateInfo);
   buffer.alignment = pvr_buffer_alignment(device);

   VkBufferMemoryRequirementsInfo2 buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
      .buffer = pvr_buffer_to_handle(&buffer),
   };

   pvr_GetBufferMemoryRequirements2(_device, &buffer_info, pMemoryRequirements);

   /* Clean up the temporary buffer */
   vk_buffer_finish(&buffer.vk);
}

void pvr_GetDeviceImageMemoryRequirements(
   VkDevice _device,
   const VkDeviceImageMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image image = { 0 };

   vk_image_init(&device->vk, &image.vk, pInfo->pCreateInfo);
   UNUSED VkResult result = pvr_image_init(device, pInfo->pCreateInfo, &image);
   assert(result == VK_SUCCESS);

   VkImagePlaneMemoryRequirementsInfo plane_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO,
      .planeAspect = pInfo->planeAspect,
   };
   VkImageMemoryRequirementsInfo2 image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
      .pNext = image.disjoint ? &plane_info : NULL,
      .image = pvr_image_to_handle(&image),
   };

   pvr_GetImageMemoryRequirements2(_device, &image_info, pMemoryRequirements);

   pvr_image_fini(device, &image);
   vk_image_finish(&image.vk);
}

void pvr_GetDeviceImageSparseMemoryRequirements(
   VkDevice device,
   const VkDeviceImageMemoryRequirements *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   /* Sparse images are not yet supported */
   *pSparseMemoryRequirementCount = 0;
}

void pvr_GetImageMemoryRequirements2(VkDevice _device,
                                     const VkImageMemoryRequirementsInfo2 *pInfo,
                                     VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, pInfo->image);

   /* The Vulkan 1.0.166 spec says:
    *
    *    memoryTypeBits is a bitmask and contains one bit set for every
    *    supported memory type for the resource. Bit 'i' is set if and only
    *    if the memory type 'i' in the VkPhysicalDeviceMemoryProperties
    *    structure for the physical device is supported for the resource.
    *
    * All types are currently supported for images.
    */
   const uint32_t memory_types =
      (1ul << device->pdevice->memory.memoryTypeCount) - 1;

   /* TODO: The returned size is aligned here in case of arrays/CEM (as is done
    * in GetImageMemoryRequirements()), but this should be known at image
    * creation time (pCreateInfo->arrayLayers > 1). This is confirmed in
    * ImageCreate()/ImageGetMipMapOffsetInBytes() where it aligns the size to
    * 4096 if pCreateInfo->arrayLayers > 1. So is the alignment here actually
    * necessary? If not, what should it be when pCreateInfo->arrayLayers == 1?
    *
    * Note: Presumably the 4096 alignment requirement comes from the Vulkan
    * driver setting RGX_CR_TPU_TAG_CEM_4K_FACE_PACKING_EN when setting up
    * render and compute jobs.
    */
   VkDeviceSize size = image->total_size;

   /* Each plane of a disjoint image is bound on its own. */
   if (image->disjoint) {
      const VkImagePlaneMemoryRequirementsInfo *plane_info =
         vk_find_struct_const(pInfo->pNext,
                              IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO);

      size = pvr_plane_from_aspect(image, plane_info->planeAspect)->size;
   }

   pMemoryRequirements->memoryRequirements.alignment = image->bind_alignment;
   pMemoryRequirements->memoryRequirements.size =
      align64(size, image->bind_alignment);
   pMemoryRequirements->memoryRequirements.memoryTypeBits = memory_types;

   vk_foreach_struct (sType, ext, pMemoryRequirements->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         bool has_ext_handle_types = image->vk.external_handle_types != 0;
         VkMemoryDedicatedRequirements *req =
            (VkMemoryDedicatedRequirements *)ext;

         req->prefersDedicatedAllocation = has_ext_handle_types;
         req->requiresDedicatedAllocation = has_ext_handle_types;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}
