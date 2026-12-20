/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_DEVICE_H
#define PVR_DEVICE_H

#include <xf86drm.h>

#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_physical_device.h"

#include "wsi_common.h"

#include "util/mesa-blake3.h"

#include "ds/pvr_driver_ds.h"
#include "pdsc/pdsc.h"
#include "pvr_bo.h"
#include "pvr_common.h"
#include "pvr_macros.h"
#include "pvr_pds.h"
#include "pvr_spm.h"
#include "pvr_usc.h"
#include "pvr_winsys.h"

typedef struct _pco_ctx pco_ctx;
typedef struct _pdsc_program pdsc_program;

struct pvr_border_color_table;
struct pvr_device_static_clear_state;
struct pvr_instance;
struct pvr_queue;
struct pvr_render_target;

struct pvr_compute_query_shader {
   struct pvr_suballoc_bo *usc_bo;

   struct pvr_pds_upload pds_prim_code;
   uint32_t primary_data_size_dw;
   uint32_t primary_num_temps;

   struct pvr_pds_info info;
   struct pvr_pds_upload pds_sec_code;
};

/* The kernels of emulated tessellation. */
enum pvr_tess_program {
   PVR_TESS_PROGRAM_ISOLINE,
   PVR_TESS_PROGRAM_TRI,
   PVR_TESS_PROGRAM_QUAD,
   PVR_TESS_PROGRAM_PREFIX_RUNS,
   PVR_TESS_PROGRAM_PREFIX_SUM,
   PVR_TESS_PROGRAM_PREFIX_FIXUP,
   PVR_TESS_PROGRAM_HEAP_RESET,
   PVR_TESS_PROGRAM_SETUP_INDIRECT,
   PVR_TESS_PROGRAM_COUNT,
};

/* The buffers that the tessellation heap can grow by. */
#define PVR_TESS_HEAP_CHUNKS 3U

struct pvr_device {
   struct vk_device vk;
   struct pvr_instance *instance;
   struct pvr_physical_device *pdevice;

   /* The mappings of imported buffers, which the memories that import the
    * same buffer share (struct pvr_imported_map, by buffer): GTK 4 imports
    * each frame of WebKit's into memory of its own while the frame before is
    * still imported.
    */
   simple_mtx_t imported_maps_mtx;
   struct hash_table *imported_maps;

   struct pvr_winsys *ws;
   struct pvr_winsys_heaps heaps;

   struct pvr_free_list *global_free_list;

   struct pvr_queue *queues;
   uint32_t queue_count;

   /* Running count of the number of job submissions across all queue. */
   uint32_t global_cmd_buffer_submit_count;

   /* Running count of the number of presentations across all queues. */
   uint32_t global_queue_present_count;

   uint32_t pixel_event_data_size_in_dwords;

   uint64_t input_attachment_sampler;

   /* Whether a sampler with a border address mode was made: from then on,
    * pipelines also build the fragment shader that mixes in the border colour
    * of compressed images.
    */
   bool border_samplers;

   struct pvr_pds_upload pds_compute_fence_program;
   struct pvr_pds_upload pds_compute_empty_program;

   /* Compute shaders for queries. */
   struct pvr_compute_query_shader availability_shader;
   struct pvr_compute_query_shader reset_queries_shader;
   struct pvr_compute_query_shader copy_results_shader;

   /* Emulated tessellation: its kernels, and the heap that its domain points
    * and indices are allocated from, made at the first draw that needs them.
    * The heap's header (a struct poly_heap, then a struct pvr_tess_heap_ext)
    * is mapped; its memory has the addresses of the largest size it can grow
    * to and the sink behind, and chunks back the first size bytes of them and
    * a sink.
    */
   struct {
      simple_mtx_t mtx;
      bool initialized;
      struct pvr_compute_query_shader programs[PVR_TESS_PROGRAM_COUNT];
      struct pvr_bo *header;
      struct pvr_winsys_vma *vma;
      struct {
         struct pvr_winsys_bo *bo;
         uint64_t size;
      } chunks[PVR_TESS_HEAP_CHUNKS];
      uint32_t chunk_count;
      uint32_t size;
      /* ws->job_submit_tickets when the last chunk was mapped: renders see the
       * size it gives once a job submission with a later ticket succeeded.
       */
      uint32_t mapped_at;
      /* A size whose chunk could not be made, and ws->job_submit_tickets
       * then: it is tried again some submissions later only.
       */
      uint32_t failed_size;
      uint32_t failed_at;

      /* The queues of the graphics family share the heap. queue_mtx is held
       * while a render that resets it is submitted, and last_queue is the
       * queue of the last such render.
       */
      simple_mtx_t queue_mtx;
      struct pvr_queue *last_queue;
   } tess;

   struct pvr_suballocator suballoc_general;
   /* The segments of control streams (struct pvr_csb). */
   struct pvr_suballocator suballoc_csb;
   struct pvr_suballocator suballoc_pds;
   struct pvr_suballocator suballoc_transfer;
   struct pvr_suballocator suballoc_usc;
   struct pvr_suballocator suballoc_vis_test;

   struct {
      struct pvr_pds_upload pds;
      struct pvr_suballoc_bo *usc;
   } nop_program;

   /* Issue Data Fence, Wait for Data Fence state. */
   struct {
      uint32_t usc_shareds;
      struct pvr_suballoc_bo *usc;

      /* Buffer in which the IDF/WDF program performs store ops. */
      struct pvr_bo *store_bo;
      /* Contains the initialization values for the shared registers. */
      struct pvr_bo *shareds_bo;

      struct pvr_pds_upload pds;
      struct pvr_pds_upload sw_compute_barrier_pds;
   } idfwdf_state;

   struct pvr_device_static_clear_state *static_clear_state;

   struct {
      struct pvr_suballoc_bo *usc_programs;
      struct pvr_suballoc_bo *pds_programs;

      struct pvr_spm_per_load_program_state {
         pvr_dev_addr_t pds_pixel_program_offset;
         pvr_dev_addr_t pds_uniform_program_offset;

         uint32_t pds_texture_program_data_size;
         uint32_t pds_texture_program_temps_count;
      } load_program[PVR_NUM_SPM_LOAD_SHADERS];
   } spm_load_state;

   struct pvr_device_tile_buffer_state {
      simple_mtx_t mtx;

#define PVR_MAX_TILE_BUFFER_COUNT 7U
      struct pvr_bo *buffers[PVR_MAX_TILE_BUFFER_COUNT];
      uint32_t buffer_count;
   } tile_buffer_state;

   struct pvr_spm_scratch_buffer_store spm_scratch_buffer_store;

   struct pvr_bo_store *bo_store;

   struct pvr_bo *robustness_buffer;

   struct vk_sync *presignaled_sync;

   struct {
      struct pvr_bo *zero_bo;
      struct pvr_bo *null_bo;

      /* Null sampled images: a texture of one texel in the zero page read
       * through a swizzle of zeros, and for combined image samplers a sampler
       * that clamps to its edge, so samples through them give zero without
       * a check in the shader.
       */
      struct pvr_image_descriptor image;
      struct pvr_sampler_descriptor sampler;
   } null_state;

   struct pvr_border_color_table *border_color_table;

   /* Render target state for geometry-only kicks outside a render pass. */
   struct {
      struct pvr_rt_dataset *rt_dataset;
      struct pvr_suballoc_bo *ppp_state_bo;
      size_t ppp_state_size;
   } dummy_rt;

   struct {
      pdsc_program *set_view_index;
      struct pvr_pds_upload set_view_index_code;
      /* One per view of a multiview render, or per layer of a layered one
       * (pvr_sub_cmd_gfx::layered).
       */
      struct pvr_pds_upload
         set_view_index_data[MAX2(PVR_MAX_MULTIVIEW, PVR_MAX_RENDER_LAYERS)];

      pdsc_program *compute_shader;
      struct pvr_pds_upload compute_shader_code;
      /* Without what most dispatches do not need
       * (pdsc_compute_shader_needs_full()).
       */
      pdsc_program *compute_shader_fast;
      struct pvr_pds_upload compute_shader_fast_code;
      /* The same zeroing the barrier counters, and also writing the number
       * of work groups.
       */
      pdsc_program *compute_shader_fast_zero;
      struct pvr_pds_upload compute_shader_fast_zero_code;
      pdsc_program *compute_shader_fast_num_wgs;
      struct pvr_pds_upload compute_shader_fast_num_wgs_code;
   } pdsc_precomp_programs;

   /* Render states of framebuffers and dynamic renders, by what they are
    * built from: setting one up builds end-of-tile and background programs
    * for partial renders, while the framebuffers of a render pass and a size,
    * and the dynamic renders of the same size and outputs, can share one.
    */
   struct {
      simple_mtx_t mtx;
      struct hash_table *states;
      /* States no framebuffer or command buffer holds, the least recently
       * used first, and the size of their scratch buffers for partial renders.
       */
      struct list_head unused;
      uint32_t unused_count;
      uint64_t unused_scratch_size;
   } render_states;

   /* Render target sets by size (struct pvr_render_target_set), and the sets
    * no render state holds, the least recently used first.
    */
   struct {
      simple_mtx_t mtx;
      struct hash_table *sets;
      struct list_head unused;
      uint32_t unused_count;
   } render_target_sets;

   /* os_time_get_nano() of the last vkTrimCommandPool(). */
   int64_t last_trim;

   /* The last pvr_render_pass::id handed out. */
   uint64_t render_pass_id;

   /* End-of-tile programs of graphics jobs, by what they are built from: a
    * job building its own costs a compile, while jobs writing the same render
    * targets can share one.
    */
   struct {
      simple_mtx_t mtx;
      struct hash_table *programs;
   } eot_cache;

   /* Programs of the load ops of dynamic renders, by what they are built
    * from, for the same reason.
    */
   struct {
      simple_mtx_t mtx;
      struct hash_table *programs;
   } load_op_cache;

   /* Data Source for GPU tracing */
   struct pvr_ds_device ds;
};

struct pvr_device_memory {
   struct vk_device_memory vk;
   struct pvr_winsys_bo *bo;

   /* Mapped cached on the CPU: flushes and invalidations keep it in step. */
   bool cpu_cached;

   /* Whether the application has the memory mapped, and at an address it
    * placed. The buffer object's mapping can outlast the application's.
    */
   bool host_mapped;
   bool map_placed;

   /* The memory mapped whole into the general heap, by the first buffer or
    * image bound to it there; those bound later take their addresses in it.
    */
   simple_mtx_t vma_mtx;
   struct pvr_winsys_vma *vma;
   pvr_dev_addr_t dev_addr;

   /* For buffer device address capture and replay: the mapping is made when
    * the memory is allocated, at capture_addr where the replay gives one,
    * otherwise from the top of the heap.
    */
   bool capture_replay;
   pvr_dev_addr_t capture_addr;

   /* The mapping in the window for compressed images, made when the first
    * of them is bound to the memory.
    */
   struct pvr_winsys_vma *fbc_vma;
   pvr_dev_addr_t fbc_dev_addr;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_device_memory,
                               vk.base,
                               VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

VK_DEFINE_HANDLE_CASTS(pvr_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static inline struct pvr_device *vk_to_pvr_device(struct vk_device *device)
{
   return container_of(device, struct pvr_device, vk);
}

VkResult pvr_device_tile_buffer_ensure_cap(struct pvr_device *device,
                                           uint32_t capacity);

static inline void pvr_device_free_tile_buffer_state(struct pvr_device *device)
{
   for (uint32_t i = 0; i < device->tile_buffer_state.buffer_count; i++)
      pvr_bo_free(device, device->tile_buffer_state.buffers[i]);
}

VkResult pvr_bind_memory(struct pvr_device *device,
                         struct pvr_winsys_heap *heap,
                         struct pvr_device_memory *mem,
                         VkDeviceSize offset,
                         VkDeviceSize size,
                         VkDeviceSize alignment,
                         struct pvr_winsys_vma **const vma_out,
                         pvr_dev_addr_t *const dev_addr_out);
void pvr_unbind_memory(struct pvr_device *device, struct pvr_winsys_vma *vma);

VkResult pvr_gpu_upload(struct pvr_device *device,
                        struct pvr_winsys_heap *heap,
                        const void *data,
                        size_t size,
                        uint64_t alignment,
                        struct pvr_suballoc_bo **const pvr_bo_out);
VkResult pvr_gpu_upload_pds(struct pvr_device *device,
                            const uint32_t *data,
                            uint32_t data_size_dwords,
                            uint32_t data_alignment,
                            const uint32_t *code,
                            uint32_t code_size_dwords,
                            uint32_t code_alignment,
                            uint64_t min_alignment,
                            struct pvr_pds_upload *const pds_upload_out);
VkResult pvr_gpu_upload_usc(struct pvr_device *device,
                            const void *code,
                            size_t code_size,
                            uint64_t code_alignment,
                            struct pvr_suballoc_bo **const pvr_bo_out);

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(create_device)(struct pvr_physical_device *pdevice,
                                     const VkDeviceCreateInfo *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     VkDevice *pDevice);

void PVR_PER_ARCH(destroy_device)(struct pvr_device *device,
                                  const VkAllocationCallbacks *pAllocator);

uint32_t PVR_PER_ARCH(calc_fscommon_size_and_tiles_in_flight)(
   const struct pvr_device_info *dev_info,
   const struct pvr_device_runtime_info *dev_runtime_info,
   uint32_t fs_common_size,
   uint32_t min_tiles_in_flight);

#   define pvr_arch_calc_fscommon_size_and_tiles_in_flight \
      PVR_PER_ARCH(calc_fscommon_size_and_tiles_in_flight)

VkResult PVR_PER_ARCH(pds_compute_shader_create_and_upload)(
   struct pvr_device *device,
   struct pvr_pds_compute_shader_program *program,
   struct pvr_pds_upload *const pds_upload_out);

#   define pvr_arch_pds_compute_shader_create_and_upload \
      PVR_PER_ARCH(pds_compute_shader_create_and_upload)

#endif /* PVR_PER_ARCH */

#endif /* PVR_DEVICE_H */
