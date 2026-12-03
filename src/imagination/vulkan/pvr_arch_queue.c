/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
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

/**
 * This file implements VkQueue, VkFence, and VkSemaphore
 */

#include "pvr_queue.h"
#include "pvr_tess.h"

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pvr_cmd_buffer.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_job_compute.h"
#include "pvr_job_context.h"
#include "pvr_job_render.h"
#include "pvr_job_transfer.h"
#include "pvr_limits.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"
#include "pvr_rt_dataset.h"

#include "util/macros.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"
#include "vk_fence.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_queue.h"
#include "vk_semaphore.h"
#include "vk_sync.h"
#include "vk_sync_dummy.h"
#include "vk_util.h"

static inline enum pvr_winsys_ctx_priority
pvr_winsys_from_vk_queue_priority(const VkQueueGlobalPriority priority)
{
   switch (priority) {
   case VK_QUEUE_GLOBAL_PRIORITY_LOW:
      return PVR_WINSYS_CTX_PRIORITY_LOW;
   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM:
      return PVR_WINSYS_CTX_PRIORITY_MEDIUM;
   default:
      UNREACHABLE("Invalid queue global priority.");
   }
}

static VkResult pvr_driver_queue_submit(struct vk_queue *queue,
                                        struct vk_queue_submit *submit);

static VkResult pvr_queue_init(struct pvr_device *device,
                               struct pvr_queue *queue,
                               const VkDeviceQueueCreateInfo *pCreateInfo,
                               uint32_t index_in_family)
{
   struct pvr_transfer_ctx *transfer_ctx;
   struct pvr_compute_ctx *compute_ctx;
   struct pvr_compute_ctx *query_ctx;
   struct pvr_render_ctx *gfx_ctx;
   VkResult result;

   const VkDeviceQueueGlobalPriorityCreateInfo *gp =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);

   const VkQueueGlobalPriority global_priority =
      gp ? gp->globalPriority : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;

   if (global_priority == VK_QUEUE_GLOBAL_PRIORITY_REALTIME ||
       global_priority == VK_QUEUE_GLOBAL_PRIORITY_HIGH) {
      return VK_ERROR_NOT_PERMITTED;
   }

   *queue = (struct pvr_queue){ 0 };

   result =
      vk_queue_init(&queue->vk, &device->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS)
      return result;

   if (device->ws->features.supports_threaded_submit) {
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS)
         goto err_vk_queue_finish;
   }

   result = pvr_arch_transfer_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &transfer_ctx);
   if (result != VK_SUCCESS)
      goto err_vk_queue_finish;

   result = pvr_arch_compute_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &compute_ctx);
   if (result != VK_SUCCESS)
      goto err_transfer_ctx_destroy;

   result = pvr_arch_compute_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &query_ctx);
   if (result != VK_SUCCESS)
      goto err_compute_ctx_destroy;

   if (pCreateInfo->queueFamilyIndex == PVR_QUEUE_FAMILY_UNIVERSAL) {
      result = pvr_arch_render_ctx_create(
         device,
         pvr_winsys_from_vk_queue_priority(global_priority),
         &gfx_ctx);
      if (result != VK_SUCCESS)
         goto err_query_ctx_destroy;
   } else {
      gfx_ctx = NULL;
   }

   queue->device = device;
   queue->gfx_ctx = gfx_ctx;
   queue->compute_ctx = compute_ctx;
   queue->query_ctx = query_ctx;
   queue->transfer_ctx = transfer_ctx;

   queue->vk.driver_submit = pvr_driver_queue_submit;

   return VK_SUCCESS;

err_query_ctx_destroy:
   pvr_arch_compute_ctx_destroy(query_ctx);

err_compute_ctx_destroy:
   pvr_arch_compute_ctx_destroy(compute_ctx);

err_transfer_ctx_destroy:
   pvr_arch_transfer_ctx_destroy(transfer_ctx);

err_vk_queue_finish:
   vk_queue_finish(&queue->vk);

   return result;
}

VkResult pvr_arch_queues_create(struct pvr_device *device,
                                const VkDeviceCreateInfo *pCreateInfo)
{
   uint32_t queue_count = 0;
   VkResult result;

   /* Check requested queue families and queues */
   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *queue_create =
         &pCreateInfo->pQueueCreateInfos[i];

      assert(queue_create->queueFamilyIndex < PVR_QUEUE_FAMILY_COUNT);
      assert(queue_create->queueCount <= PVR_MAX_QUEUES);

      queue_count += queue_create->queueCount;
   }

   device->queue_count = 0;
   device->queues = NULL;

   /* A device may have no queues (VK_KHR_maintenance9). */
   if (!queue_count)
      return VK_SUCCESS;

   device->queues = vk_alloc(&device->vk.alloc,
                             queue_count * sizeof(*device->queues),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device->queues)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *queue_create =
         &pCreateInfo->pQueueCreateInfos[i];

      for (uint32_t j = 0; j < queue_create->queueCount; j++) {
         result = pvr_queue_init(device,
                                 &device->queues[device->queue_count],
                                 queue_create,
                                 j);
         if (result != VK_SUCCESS)
            goto err_queues_finish;

         device->queue_count++;
      }
   }

   return VK_SUCCESS;

err_queues_finish:
   pvr_arch_queues_destroy(device);
   return result;
}

static void pvr_queue_finish(struct pvr_queue *queue)
{
   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      if (queue->job_wait_sync[i])
         vk_sync_destroy(&queue->device->vk, queue->job_wait_sync[i]);

      if (queue->job_signal_sync[i])
         vk_sync_destroy(&queue->device->vk, queue->job_signal_sync[i]);

      if (queue->wait_timeline[i])
         vk_sync_destroy(&queue->device->vk, queue->wait_timeline[i]);
   }

   if (queue->signal_timeline)
      vk_sync_destroy(&queue->device->vk, queue->signal_timeline);

   for (uint32_t i = 0; i < ARRAY_SIZE(queue->render_group_syncs); i++) {
      if (queue->render_group_syncs[i])
         vk_sync_destroy(&queue->device->vk, queue->render_group_syncs[i]);
   }

   if (queue->gfx_ctx)
      pvr_arch_render_ctx_destroy(queue->gfx_ctx);
   pvr_arch_compute_ctx_destroy(queue->query_ctx);
   pvr_arch_compute_ctx_destroy(queue->compute_ctx);
   pvr_arch_transfer_ctx_destroy(queue->transfer_ctx);

   vk_queue_finish(&queue->vk);
}

void pvr_arch_queues_destroy(struct pvr_device *device)
{
   for (uint32_t q_idx = 0; q_idx < device->queue_count; q_idx++)
      pvr_queue_finish(&device->queues[q_idx]);

   vk_free(&device->vk.alloc, device->queues);
}

/* The syncobj kept in *sync, made the first time it is needed. */
static VkResult pvr_queue_kept_sync(struct pvr_device *device,
                                    struct vk_sync **sync)
{
   if (*sync)
      return VK_SUCCESS;

   return vk_sync_create(&device->vk,
                         &device->pdevice->ws->syncobj_type,
                         0U,
                         0UL,
                         sync);
}

static bool pvr_queue_uses_timelines(const struct pvr_device *device)
{
   return device->pdevice->ws->syncobj_type.features &
          VK_SYNC_FEATURE_TIMELINE;
}

/* The timeline syncobj kept in *sync, made the first time it is needed. */
static VkResult pvr_queue_kept_timeline(struct pvr_device *device,
                                        struct vk_sync **sync)
{
   if (*sync)
      return VK_SUCCESS;

   return vk_sync_create(&device->vk,
                         &device->pdevice->ws->syncobj_type,
                         VK_SYNC_IS_TIMELINE,
                         0UL,
                         sync);
}

/* Gives the wait's fence to the point after *point of the timeline. */
static VkResult pvr_queue_timeline_add(struct pvr_device *device,
                                       struct vk_sync *timeline,
                                       uint64_t *point,
                                       struct vk_sync *sync,
                                       uint64_t value)
{
   VkResult result;

   result = device->ws->ops->null_job_submit(
      device->ws,
      &(struct vk_sync_wait){
         .sync = sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = value,
      },
      1,
      &(struct vk_sync_signal){
         .sync = timeline,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .signal_value = *point + 1,
      });
   if (result != VK_SUCCESS)
      return result;

   (*point)++;

   return VK_SUCCESS;
}

/* What the next job of the type waits for, as a wait: with timelines, the
 * type's wait syncobj may not have taken the last point of the type's timeline
 * yet, and then the waits are read from the timeline.
 */
static struct vk_sync_wait pvr_queue_held_wait(const struct pvr_queue *queue,
                                               enum pvr_job_type type)
{
   if (queue->wait_sync_stale[type]) {
      return (struct vk_sync_wait){
         .sync = queue->wait_timeline[type],
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = queue->wait_point[type],
      };
   }

   return (struct vk_sync_wait){
      .sync = queue->next_job_wait_sync[type],
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .wait_value = 0,
   };
}

/* Adds the waits to those the next job of the type waits for. Without
 * timelines they are merged into the type's wait syncobj. With timelines, the
 * first wait the type holds goes into that syncobj as it is; more go on the
 * type's timeline, where what the type holds is already if it got there
 * before, and the syncobj takes its last point when a job of the type is
 * submitted (pvr_queue_take_job_wait()).
 */
static VkResult pvr_queue_add_job_waits(struct pvr_device *device,
                                        struct pvr_queue *queue,
                                        enum pvr_job_type type,
                                        const struct vk_sync_wait *waits,
                                        uint32_t wait_count)
{
   struct vk_sync *const held = queue->next_job_wait_sync[type];
   uint32_t new_count = 0;
   VkResult result;

   result = pvr_queue_kept_sync(device, &queue->job_wait_sync[type]);
   if (result != VK_SUCCESS)
      return result;

   struct vk_sync_signal signal = {
      .sync = queue->job_wait_sync[type],
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .signal_value = 0,
   };

   for (uint32_t i = 0; i < wait_count; i++) {
      if (waits[i].sync)
         new_count++;
   }

   if (!new_count)
      return VK_SUCCESS;

   if (!pvr_queue_uses_timelines(device)) {
      uint32_t count = wait_count;

      STACK_ARRAY(struct vk_sync_wait, all_waits, wait_count + 1);
      if (!all_waits)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

      typed_memcpy(all_waits, waits, wait_count);

      if (held) {
         all_waits[count++] = (struct vk_sync_wait){
            .sync = held,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }

      result = device->ws->ops->null_job_submit(device->ws,
                                                all_waits,
                                                count,
                                                &signal);
      STACK_ARRAY_FINISH(all_waits);
      if (result != VK_SUCCESS)
         return result;
   } else if (!held && new_count == 1) {
      for (uint32_t i = 0; i < wait_count; i++) {
         struct vk_sync_wait wait = waits[i];

         if (!wait.sync)
            continue;

         result =
            device->ws->ops->null_job_submit(device->ws, &wait, 1, &signal);
         if (result != VK_SUCCESS)
            return result;
      }

      queue->wait_on_timeline[type] = false;
   } else {
      result = pvr_queue_kept_timeline(device, &queue->wait_timeline[type]);
      if (result != VK_SUCCESS)
         return result;

      if (held && !queue->wait_on_timeline[type]) {
         result = pvr_queue_timeline_add(device,
                                         queue->wait_timeline[type],
                                         &queue->wait_point[type],
                                         held,
                                         0);
         if (result != VK_SUCCESS)
            return result;
      }

      for (uint32_t i = 0; i < wait_count; i++) {
         if (!waits[i].sync)
            continue;

         result = pvr_queue_timeline_add(device,
                                         queue->wait_timeline[type],
                                         &queue->wait_point[type],
                                         waits[i].sync,
                                         waits[i].wait_value);
         if (result != VK_SUCCESS)
            return result;
      }

      queue->wait_on_timeline[type] = true;
      queue->wait_sync_stale[type] = true;
   }

   queue->next_job_wait_sync[type] = queue->job_wait_sync[type];
   queue->signal_changed_waits |= BITFIELD_BIT(type);

   return VK_SUCCESS;
}

/* The syncobj the next job of the type waits for, which takes the last point
 * of the type's timeline first if it has not yet.
 */
static VkResult pvr_queue_take_job_wait(struct pvr_device *device,
                                        struct pvr_queue *queue,
                                        enum pvr_job_type type,
                                        struct vk_sync **const wait_out)
{
   if (queue->wait_sync_stale[type]) {
      struct vk_sync_wait last_point = pvr_queue_held_wait(queue, type);
      VkResult result;

      result = device->ws->ops->null_job_submit(
         device->ws,
         &last_point,
         1,
         &(struct vk_sync_signal){
            .sync = queue->job_wait_sync[type],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .signal_value = 0,
         });
      if (result != VK_SUCCESS)
         return result;

      queue->wait_sync_stale[type] = false;
   }

   *wait_out = queue->next_job_wait_sync[type];

   return VK_SUCCESS;
}

/* A job of the type took the waits of its type and signalled its type's
 * syncobj.
 */
static void pvr_update_job_syncs(struct pvr_queue *queue,
                                 enum pvr_job_type submitted_job_type)
{
   queue->next_job_wait_sync[submitted_job_type] = NULL;
   queue->wait_on_timeline[submitted_job_type] = false;
   queue->wait_sync_stale[submitted_job_type] = false;
   queue->job_deps[submitted_job_type] = 0;
   queue->last_job_signal_sync[submitted_job_type] =
      queue->job_signal_sync[submitted_job_type];
   queue->signal_changed_jobs |= BITFIELD_BIT(submitted_job_type);

   queue->job_count[submitted_job_type]++;
   queue->jobs_waited_for[submitted_job_type][submitted_job_type] =
      queue->job_count[submitted_job_type];
}

/* The wait of the next job of a type: what was added to the type's waits, and
 * the last jobs of the types that barriers made it depend on, taken now (if a
 * later job of such a type was submitted since the barrier, the job waits for
 * that one: it came before this job, so it cannot wait for it). A single wait
 * is the job's as it is.
 */
static VkResult pvr_queue_job_wait(struct pvr_device *device,
                                   struct pvr_queue *queue,
                                   enum pvr_job_type type,
                                   struct vk_sync **const wait_out)
{
   struct vk_sync_wait dep_waits[PVR_JOB_TYPE_MAX];
   uint32_t dep_count = 0;
   VkResult result;

   u_foreach_bit (src_type, queue->job_deps[type]) {
      dep_waits[dep_count++] = (struct vk_sync_wait){
         .sync = queue->last_job_signal_sync[src_type],
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      };
   }

   if (dep_count == 1 && !queue->next_job_wait_sync[type]) {
      *wait_out = dep_waits[0].sync;
      return VK_SUCCESS;
   }

   if (dep_count) {
      result =
         pvr_queue_add_job_waits(device, queue, type, dep_waits, dep_count);
      if (result != VK_SUCCESS)
         return result;

      queue->job_deps[type] = 0;
   }

   return pvr_queue_take_job_wait(device, queue, type, wait_out);
}

/* The renders of a group (pvr_queue::render_group_count). Each render that
 * the GPU has not finished costs the kernel a few kB, for its jobs, their
 * fences and their firmware commands: a command buffer of tens of thousands
 * of small renders, as GSK records for its offscreen images, submitted at once
 * would run a device of 1 GB out of memory. So at the end of a group the
 * queue waits for the group two before it: the next group goes once that one
 * is done, and the GPU keeps the two groups after it to work on.
 */
#define PVR_QUEUE_RENDER_GROUP_SIZE 128U

/* Once the renders whose fragment jobs were submitted make up a group, waits
 * for the group two before. The caller holds no lock another queue needs.
 */
static VkResult pvr_queue_throttle_renders(struct pvr_device *device,
                                           struct pvr_queue *queue)
{
   struct vk_sync **const sync =
      &queue->render_group_syncs[queue->render_group_idx];
   VkResult result;

   if (queue->render_group_count < PVR_QUEUE_RENDER_GROUP_SIZE)
      return VK_SUCCESS;

   if (*sync) {
      result = vk_sync_wait(&device->vk,
                            *sync,
                            0,
                            VK_SYNC_WAIT_COMPLETE,
                            UINT64_MAX);
      if (result != VK_SUCCESS)
         return result;
   } else {
      result = pvr_queue_kept_sync(device, sync);
      if (result != VK_SUCCESS)
         return result;
   }

   result = device->ws->ops->null_job_submit(
      device->ws,
      &(struct vk_sync_wait){
         .sync = queue->last_job_signal_sync[PVR_JOB_TYPE_FRAG],
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      },
      1,
      &(struct vk_sync_signal){
         .sync = *sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .signal_value = 0,
      });
   if (result != VK_SUCCESS) {
      /* A new syncobj would stay without a fence, and the next wait on it
       * would never end.
       */
      vk_sync_destroy(&device->vk, *sync);
      *sync = NULL;
      return result;
   }

   queue->render_group_idx ^= 1;
   queue->render_group_count = 0;

   return VK_SUCCESS;
}

static VkResult
pvr_process_graphics_cmd_for_view(struct pvr_device *device,
                                  struct pvr_queue *queue,
                                  struct pvr_cmd_buffer *cmd_buffer,
                                  struct pvr_sub_cmd_gfx *sub_cmd,
                                  uint32_t view_index)
{
   pvr_dev_addr_t original_ctrl_stream_addr = { 0 };
   struct pvr_render_job *job = &sub_cmd->job;
   struct vk_sync *geom_signal_sync;
   struct vk_sync *frag_signal_sync = NULL;
   struct vk_sync *geom_wait;
   struct vk_sync *frag_wait = NULL;
   VkResult result;

   job->ds.addr = PVR_DEV_ADDR_OFFSET(job->ds.addr, job->ds.layer_size *
      (view_index + job->ds.base_array_layer));
   job->view_state.view_index = view_index;

   result =
      pvr_queue_kept_sync(device, &queue->job_signal_sync[PVR_JOB_TYPE_GEOM]);
   if (result != VK_SUCCESS)
      return result;

   geom_signal_sync = queue->job_signal_sync[PVR_JOB_TYPE_GEOM];

   if (job->run_frag) {
      result = pvr_queue_kept_sync(device,
                                   &queue->job_signal_sync[PVR_JOB_TYPE_FRAG]);
      if (result != VK_SUCCESS)
         return result;

      frag_signal_sync = queue->job_signal_sync[PVR_JOB_TYPE_FRAG];

      result = pvr_queue_job_wait(device, queue, PVR_JOB_TYPE_FRAG, &frag_wait);
      if (result != VK_SUCCESS)
         return result;
   }

   result = pvr_queue_job_wait(device, queue, PVR_JOB_TYPE_GEOM, &geom_wait);
   if (result != VK_SUCCESS)
      return result;

   /* FIXME: DoShadowLoadOrStore() */

   /* Perform two render submits when using multiple framebuffer layers. The
    * first submit contains just geometry, while the second only terminates
    * (and triggers the fragment render if originally specified). This is needed
    * because the render target cache gets cleared on terminating submits, which
    * could result in missing primitives.
    */
   if (pvr_sub_cmd_gfx_requires_split_submit(sub_cmd)) {
      /* If fragment work shouldn't be run there's no need for a split,
       * and if geometry_terminate is false this kick can't have a fragment
       * stage without another terminating geometry kick.
       */
      assert(job->geometry_terminate && job->run_frag);

      original_ctrl_stream_addr = job->ctrl_stream_addr;

      if (sub_cmd->view_index_wanted) {
         job->ctrl_stream_addr.addr =
            sub_cmd->multiview_ctrl_stream->dev_addr.addr +
            (view_index *
             PVR_DW_TO_BYTES(sub_cmd->multiview_ctrl_stream_stride));
      }

      /* First submit must not touch fragment work. */
      job->geometry_terminate = false;
      job->run_frag = false;

      result = pvr_arch_render_job_submit(queue->gfx_ctx,
                                          &sub_cmd->job,
                                          geom_wait,
                                          NULL,
                                          NULL,
                                          NULL);

      job->geometry_terminate = true;
      job->run_frag = true;

      if (result != VK_SUCCESS) {
         job->ctrl_stream_addr = original_ctrl_stream_addr;
         return result;
      }

      /* Second submit contains only a trivial control stream to terminate the
       * geometry work.
       */
      assert(sub_cmd->terminate_ctrl_stream);
      job->ctrl_stream_addr = sub_cmd->terminate_ctrl_stream->dev_addr;
   } else if (sub_cmd->view_index_wanted) {
      original_ctrl_stream_addr = job->ctrl_stream_addr;
      job->ctrl_stream_addr.addr =
         sub_cmd->multiview_ctrl_stream->dev_addr.addr +
         (view_index * PVR_DW_TO_BYTES(sub_cmd->multiview_ctrl_stream_stride));
   }

   result = pvr_arch_render_job_submit(queue->gfx_ctx,
                                       &sub_cmd->job,
                                       geom_wait,
                                       frag_wait,
                                       geom_signal_sync,
                                       frag_signal_sync);

   if (original_ctrl_stream_addr.addr > 0)
      job->ctrl_stream_addr = original_ctrl_stream_addr;

   if (result != VK_SUCCESS)
      return result;

   pvr_update_job_syncs(queue, PVR_JOB_TYPE_GEOM);

   if (job->run_frag)
      pvr_update_job_syncs(queue, PVR_JOB_TYPE_FRAG);

   /* FIXME: DoShadowLoadOrStore() */

   return VK_SUCCESS;

   return result;
}

static VkResult
pvr_process_event_cmd_barrier(struct pvr_device *device,
                              struct pvr_queue *queue,
                              struct pvr_sub_cmd_event_barrier *sub_cmd);

/* Locks the dataset for the queue's kicks, unless the queue holds it already
 * for the jobs of a render that it suspended.
 */
static void pvr_queue_rt_dataset_acquire(struct pvr_queue *queue,
                                         struct pvr_rt_dataset *rt_dataset)
{
   if (p_atomic_read(&rt_dataset->submit_queue) == queue)
      return;

   simple_mtx_lock(&rt_dataset->submit_mtx);
   p_atomic_set(&rt_dataset->submit_queue, queue);
}

static void pvr_queue_rt_dataset_release(struct pvr_queue *queue,
                                         struct pvr_rt_dataset *rt_dataset)
{
   if (p_atomic_read(&rt_dataset->submit_queue) != queue)
      return;

   p_atomic_set(&rt_dataset->submit_queue, NULL);
   simple_mtx_unlock(&rt_dataset->submit_mtx);
}

static void pvr_queue_rt_datasets_acquire(struct pvr_queue *queue,
                                          struct pvr_sub_cmd_gfx *sub_cmd)
{
   pvr_sub_cmd_gfx_foreach_view (sub_cmd, view_idx) {
      pvr_queue_rt_dataset_acquire(queue,
                                   pvr_render_job_view_rt_dataset(&sub_cmd->job,
                                                                  view_idx));
   }
}

static void pvr_queue_rt_datasets_release(struct pvr_queue *queue,
                                          struct pvr_sub_cmd_gfx *sub_cmd)
{
   pvr_sub_cmd_gfx_foreach_view (sub_cmd, view_idx) {
      pvr_queue_rt_dataset_release(queue,
                                   pvr_render_job_view_rt_dataset(&sub_cmd->job,
                                                                  view_idx));
   }
}

static VkResult pvr_process_graphics_cmd(struct pvr_device *device,
                                         struct pvr_queue *queue,
                                         struct pvr_cmd_buffer *cmd_buffer,
                                         struct pvr_sub_cmd_gfx *sub_cmd)
{
   const pvr_dev_addr_t ds_addr = sub_cmd->job.ds.addr;
   VkResult result;

   pvr_sub_cmd_gfx_foreach_view (sub_cmd, view_idx) {
      /* While a geometry job and a fragment job both read through the TPU,
       * some texels of compressed formats that one of them samples come out
       * wrong (seen on GE8322). So when the vertex shaders read through the
       * TPU, the geometry job of each view waits for the fragment jobs before
       * it, those of the views before it too, and for the transfer jobs,
       * which run on the fragment data master; the next transfer job waits
       * for it. A kernel that orders such geometry jobs itself
       * (sub_cmd->job.geom_texture_reads) does so for other queues and
       * processes too.
       */
      if (sub_cmd->vertex_uses_smp_reads && !sub_cmd->job.geom_texture_reads) {
         struct pvr_sub_cmd_event_barrier barrier = {
            .wait_for_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT |
                                   PVR_PIPELINE_STAGE_TRANSFER_BIT,
            .wait_at_stage_mask = PVR_PIPELINE_STAGE_GEOM_BIT,
         };

         result = pvr_process_event_cmd_barrier(device, queue, &barrier);
         if (result != VK_SUCCESS)
            goto err_release_rt_datasets;

         queue->geom_smp_reads_pending = true;
      }

      struct pvr_rt_dataset *rt_dataset =
         pvr_render_job_view_rt_dataset(&sub_cmd->job, view_idx);

      pvr_queue_rt_dataset_acquire(queue, rt_dataset);

      result = pvr_process_graphics_cmd_for_view(device,
                                                 queue,
                                                 cmd_buffer,
                                                 sub_cmd,
                                                 view_idx);
      sub_cmd->job.ds.addr = ds_addr;

      if (result != VK_SUCCESS)
         goto err_release_rt_datasets;

      /* A job without its fragment job leaves the render to a later one. */
      if (!sub_cmd->job.run_frag)
         continue;

      queue->render_group_count++;

      /* The layers of a layered render share their dataset: it is taken
       * again only after the last one, as a render that resets the
       * tessellation heap holds device->tess.queue_mtx, which is taken after
       * the datasets. The throttle waits after the last one too.
       */
      if (sub_cmd->job.view_state.single_rt_dataset &&
          view_idx + 1 < pvr_sub_cmd_gfx_view_end(sub_cmd))
         continue;

      pvr_queue_rt_dataset_release(queue, rt_dataset);

      /* With the dataset unlocked: other queues may kick it meanwhile. A
       * render that resets the tessellation heap waits once it is unlocked
       * (pvr_process_cmd_buffer()).
       */
      if (!sub_cmd->tess_resets_heap) {
         result = pvr_queue_throttle_renders(device, queue);
         if (result != VK_SUCCESS)
            goto err_release_rt_datasets;
      }
   }

   return VK_SUCCESS;

err_release_rt_datasets:
   pvr_queue_rt_datasets_release(queue, sub_cmd);

   return result;
}

static VkResult pvr_process_compute_cmd(struct pvr_device *device,
                                        struct pvr_queue *queue,
                                        struct pvr_sub_cmd_compute *sub_cmd)
{
   VkResult result;

   result = pvr_queue_kept_sync(device,
                                &queue->job_signal_sync[PVR_JOB_TYPE_COMPUTE]);
   if (result != VK_SUCCESS)
      return result;

   struct vk_sync *wait;
   result = pvr_queue_job_wait(device, queue, PVR_JOB_TYPE_COMPUTE, &wait);
   if (result != VK_SUCCESS)
      return result;

   result =
      pvr_arch_compute_job_submit(queue->compute_ctx,
                                  sub_cmd,
                                  wait,
                                  queue->job_signal_sync[PVR_JOB_TYPE_COMPUTE]);
   if (result != VK_SUCCESS)
      return result;

   pvr_update_job_syncs(queue, PVR_JOB_TYPE_COMPUTE);

   return result;
}

static VkResult pvr_process_transfer_cmds(struct pvr_device *device,
                                          struct pvr_queue *queue,
                                          struct pvr_sub_cmd_transfer *sub_cmd)
{
   VkResult result;

   result = pvr_queue_kept_sync(device,
                                &queue->job_signal_sync[PVR_JOB_TYPE_TRANSFER]);
   if (result != VK_SUCCESS)
      return result;

   struct vk_sync *wait;
   result = pvr_queue_job_wait(device, queue, PVR_JOB_TYPE_TRANSFER, &wait);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_arch_transfer_job_submit(
      queue->transfer_ctx,
      sub_cmd,
      wait,
      queue->job_signal_sync[PVR_JOB_TYPE_TRANSFER]);
   if (result != VK_SUCCESS)
      return result;

   pvr_update_job_syncs(queue, PVR_JOB_TYPE_TRANSFER);

   return result;
}

static VkResult pvr_process_query_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_compute *sub_cmd)
{
   VkResult result;

   /* TODO: Currently we add barrier event sub commands to handle the sync
    * necessary for the different query types. Would we get any speed
    * up in processing the queue by doing that sync here without using event sub
    * commands?
    */

   result =
      pvr_queue_kept_sync(device, &queue->job_signal_sync[PVR_JOB_TYPE_QUERY]);
   if (result != VK_SUCCESS)
      return result;

   struct vk_sync *wait;
   result = pvr_queue_job_wait(device, queue, PVR_JOB_TYPE_QUERY, &wait);
   if (result != VK_SUCCESS)
      return result;

   result =
      pvr_arch_compute_job_submit(queue->query_ctx,
                                  sub_cmd,
                                  wait,
                                  queue->job_signal_sync[PVR_JOB_TYPE_QUERY]);
   if (result != VK_SUCCESS)
      return result;

   pvr_update_job_syncs(queue, PVR_JOB_TYPE_QUERY);

   return result;
}

static VkResult
pvr_process_event_cmd_barrier(struct pvr_device *device,
                              struct pvr_queue *queue,
                              struct pvr_sub_cmd_event_barrier *sub_cmd)
{
   const uint32_t src_mask = sub_cmd->wait_for_stage_mask;
   const uint32_t dst_mask = sub_cmd->wait_at_stage_mask;

   assert(!(src_mask &
            ~(PVR_PIPELINE_STAGE_ALL_BITS | PVR_PIPELINE_STAGE_QUERY_BIT)));
   assert(!(dst_mask &
            ~(PVR_PIPELINE_STAGE_ALL_BITS | PVR_PIPELINE_STAGE_QUERY_BIT)));

   /* The dst jobs depend on the src jobs they are not after yet; the next job
    * of each dst type takes the last of them (pvr_queue_job_wait()).
    */
   u_foreach_bit (stage, dst_mask) {
      u_foreach_bit (src_stage, src_mask) {
         if (!queue->last_job_signal_sync[src_stage] ||
             queue->jobs_waited_for[stage][src_stage] ==
                queue->job_count[src_stage]) {
            continue;
         }

         queue->job_deps[stage] |= BITFIELD_BIT(src_stage);
         queue->jobs_waited_for[stage][src_stage] = queue->job_count[src_stage];
      }
   }

   return VK_SUCCESS;
}

/* The compute jobs of tessellation run the vertex and control shaders of a
 * draw, which the waits for the geometry stage are for (semaphores, events
 * and barriers with a vertex or tessellation stage as their destination), so
 * they take those waits too; the geometry job keeps them and waits for the
 * compute jobs after. They also wait for the geometry jobs before them: a
 * barrier between two vertex pipeline stages needs no wait between geometry
 * jobs, which run in order, but the control shader runs on the compute data
 * master.
 */
static VkResult pvr_queue_tess_compute_waits(struct pvr_device *device,
                                             struct pvr_queue *queue)
{
   const struct vk_sync_wait geom_wait =
      pvr_queue_held_wait(queue, PVR_JOB_TYPE_GEOM);

   /* The jobs the geometry jobs depend on, and the last geometry job. */
   queue->job_deps[PVR_JOB_TYPE_COMPUTE] |= queue->job_deps[PVR_JOB_TYPE_GEOM];
   if (queue->last_job_signal_sync[PVR_JOB_TYPE_GEOM])
      queue->job_deps[PVR_JOB_TYPE_COMPUTE] |= BITFIELD_BIT(PVR_JOB_TYPE_GEOM);

   /* What was added to the geometry jobs' waits. */
   if (!geom_wait.sync)
      return VK_SUCCESS;

   return pvr_queue_add_job_waits(device,
                                  queue,
                                  PVR_JOB_TYPE_COMPUTE,
                                  &geom_wait,
                                  1);
}

/* The queues of the graphics family tessellate into the device's heap, and a
 * render that resets it frees what the render before it allocated, which that
 * render's geometry jobs read. A queue's own geometry jobs are waited for by
 * the reset's barrier; when the render before was another queue's, the reset
 * also waits for that queue's last geometry job. The caller holds
 * device->tess.queue_mtx until the render's geometry jobs are submitted, so
 * that the next render of another queue waits for them in turn, and locks the
 * render's datasets before it: a queue that holds a dataset for a render it
 * suspended takes device->tess.queue_mtx when it resumes the render. A geometry
 * job that the other queue submitted after its render is waited for too: it
 * was submitted before this queue's jobs, so it cannot wait for them.
 */
static VkResult pvr_queue_tess_heap_wait(struct pvr_device *device,
                                         struct pvr_queue *queue)
{
   const struct pvr_queue *const last_queue = device->tess.last_queue;

   if (!last_queue || last_queue == queue)
      return VK_SUCCESS;

   struct vk_sync *const geom_sync =
      last_queue->last_job_signal_sync[PVR_JOB_TYPE_GEOM];
   assert(geom_sync);

   if (!queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE]) {
      queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE] = geom_sync;
      queue->wait_on_timeline[PVR_JOB_TYPE_COMPUTE] = false;
      queue->signal_changed_waits |= BITFIELD_BIT(PVR_JOB_TYPE_COMPUTE);
      return VK_SUCCESS;
   }

   return pvr_queue_add_job_waits(device,
                                  queue,
                                  PVR_JOB_TYPE_COMPUTE,
                                  &(struct vk_sync_wait){
                                     .sync = geom_sync,
                                     .stage_mask = ~(VkPipelineStageFlags2)0,
                                     .wait_value = 0,
                                  },
                                  1);
}

static VkResult
pvr_process_event_cmd_set_or_reset(struct pvr_device *device,
                                   struct pvr_queue *queue,
                                   struct pvr_sub_cmd_event_set_reset *sub_cmd,
                                   const enum pvr_event_state new_event_state)
{
   /* Not PVR_JOB_TYPE_MAX since that also includes
    * PVR_JOB_TYPE_QUERY so no stage in the src mask.
    */
   struct vk_sync_wait waits[PVR_NUM_SYNC_PIPELINE_STAGES];
   struct vk_sync_signal signal;

   uint32_t wait_count = 0;
   VkResult result;

   assert(!(sub_cmd->wait_for_stage_mask & ~PVR_PIPELINE_STAGE_ALL_BITS));

   u_foreach_bit (stage, sub_cmd->wait_for_stage_mask) {
      if (!queue->last_job_signal_sync[stage])
         continue;

      waits[wait_count++] = (struct vk_sync_wait){
         .sync = queue->last_job_signal_sync[stage],
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      };
   }

   /* The event keeps its syncobj, which the host may be waiting on. */
   signal = (struct vk_sync_signal){
      .sync = sub_cmd->event->sync,
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .signal_value = 0,
   };

   result =
      device->ws->ops->null_job_submit(device->ws, waits, wait_count, &signal);
   if (result != VK_SUCCESS)
      return result;

   sub_cmd->event->state = new_event_state;

   return VK_SUCCESS;
}

static inline VkResult
pvr_process_event_cmd_set(struct pvr_device *device,
                          struct pvr_queue *queue,
                          struct pvr_sub_cmd_event_set_reset *sub_cmd)
{
   return pvr_process_event_cmd_set_or_reset(device,
                                             queue,
                                             sub_cmd,
                                             PVR_EVENT_STATE_SET_BY_DEVICE);
}

static inline VkResult
pvr_process_event_cmd_reset(struct pvr_device *device,
                            struct pvr_queue *queue,
                            struct pvr_sub_cmd_event_set_reset *sub_cmd)
{
   return pvr_process_event_cmd_set_or_reset(device,
                                             queue,
                                             sub_cmd,
                                             PVR_EVENT_STATE_RESET_BY_DEVICE);
}

/**
 * \brief Process an event sub command of wait type.
 *
 * This sets up barrier syncobjs to create a dependency from the event syncobjs
 * onto the next job submissions.
 *
 * The barriers are setup by taking into consideration each event's dst stage
 * mask so this is in line with vkCmdWaitEvents2().
 *
 * \param[in] device                       Device to create the syncobjs on.
 * \param[in] sub_cmd                      Sub command to process.
 * \param[in,out] barriers                 Current barriers as input. Barriers
 *                                         for the next jobs as output.
 * \parma[in,out] per_cmd_buffer_syncobjs  Completion syncobjs for the command
 *                                         buffer being processed.
 */
static VkResult
pvr_process_event_cmd_wait(struct pvr_device *device,
                           struct pvr_queue *queue,
                           struct pvr_sub_cmd_event_wait *sub_cmd)
{
   uint32_t dst_mask = 0;
   VkResult result;

   STACK_ARRAY(struct vk_sync_wait, waits, sub_cmd->count);
   if (!waits)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < sub_cmd->count; i++)
      dst_mask |= sub_cmd->wait_at_stage_masks[i];

   u_foreach_bit (stage, dst_mask) {
      uint32_t wait_count = 0;

      for (uint32_t i = 0; i < sub_cmd->count; i++) {
         const enum pvr_event_state state = sub_cmd->events[i]->state;

         /* An event the host set needs no wait. One the host reset has
          * no fence until it is set, which the queue does not wait for.
          */
         if (state == PVR_EVENT_STATE_SET_BY_HOST ||
             state == PVR_EVENT_STATE_RESET_BY_HOST)
            continue;

         if (sub_cmd->wait_at_stage_masks[i] & BITFIELD_BIT(stage)) {
            waits[wait_count++] = (struct vk_sync_wait){
               .sync = sub_cmd->events[i]->sync,
               .stage_mask = ~(VkPipelineStageFlags2)0,
               .wait_value = 0,
            };
         }
      }

      if (!wait_count)
         continue;

      result =
         pvr_queue_add_job_waits(device, queue, stage, waits, wait_count);
      if (result != VK_SUCCESS)
         goto err_free_waits;
   }

   STACK_ARRAY_FINISH(waits);

   return VK_SUCCESS;

err_free_waits:
   STACK_ARRAY_FINISH(waits);

   return result;
}

static VkResult pvr_process_event_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_event *sub_cmd)
{
   switch (sub_cmd->type) {
   case PVR_EVENT_TYPE_SET:
      return pvr_process_event_cmd_set(device, queue, &sub_cmd->set_reset);
   case PVR_EVENT_TYPE_RESET:
      return pvr_process_event_cmd_reset(device, queue, &sub_cmd->set_reset);
   case PVR_EVENT_TYPE_WAIT:
      return pvr_process_event_cmd_wait(device, queue, &sub_cmd->wait);
   case PVR_EVENT_TYPE_BARRIER:
      return pvr_process_event_cmd_barrier(device, queue, &sub_cmd->barrier);
   default:
      UNREACHABLE("Invalid event sub-command type.");
   };
}

struct pvr_suspended_data {
   struct pvr_rt_dataset **rts;
   uint32_t view_mask;
   bool frag_uses_atomic_ops;
   bool disable_compute_overlap;
   bool get_vis_results;
   const struct pvr_query_pool *query_pool;
};

static VkResult pvr_process_cmd_buffer(struct pvr_device *device,
                                       struct pvr_queue *queue,
                                       struct pvr_cmd_buffer *cmd_buffer,
                                       struct pvr_suspended_data *suspended_data)
{
   VkResult result;

   list_for_each_entry_safe (struct pvr_sub_cmd,
                             sub_cmd,
                             &cmd_buffer->sub_cmds,
                             link) {
      /* See pvr_queue_tess_heap_wait(). */
      bool resets_tess_heap = false;

      if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
          sub_cmd->gfx.tess_resets_heap) {
         pvr_queue_rt_datasets_acquire(queue, &sub_cmd->gfx);
         simple_mtx_lock(&device->tess.queue_mtx);
         resets_tess_heap = true;
      }

      switch (sub_cmd->type) {
      case PVR_SUB_CMD_TYPE_GRAPHICS: {
         /* If the fragment job utilizes queries, for data integrity
          * it needs to wait for the query to be processed.
          */
         if (sub_cmd->gfx.has_query) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_QUERY_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         if (sub_cmd->gfx.wait_on_previous_transfer) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         /* The compute work of emulated tessellation makes what the
          * render's geometry work reads. When it resets the heap, it waits
          * for the geometry work before it, which may read what is there;
          * the setup of indirect draws is a job of its own, as the compute
          * data master reads its results.
          */
         /* The secondary command buffers' tessellation work goes with the
          * primary's: their setups after its heap reset, their shaders and
          * tessellators beside its own.
          */
         if (sub_cmd->gfx.tess_setup || sub_cmd->gfx.tess_compute ||
             util_dynarray_num_elements(&sub_cmd->gfx.tess_sec_setups,
                                        struct pvr_sub_cmd *) ||
             util_dynarray_num_elements(&sub_cmd->gfx.tess_sec_computes,
                                        struct pvr_sub_cmd *)) {
            assert(sub_cmd->gfx.tess_resets_heap);

            result = pvr_queue_tess_compute_waits(device, queue);
            if (result != VK_SUCCESS)
               break;
         }

         if (sub_cmd->gfx.tess_setup ||
             util_dynarray_num_elements(&sub_cmd->gfx.tess_sec_setups,
                                        struct pvr_sub_cmd *)) {
            if (sub_cmd->gfx.tess_resets_heap) {
               struct pvr_sub_cmd_event_barrier barrier = {
                  .wait_for_stage_mask = PVR_PIPELINE_STAGE_GEOM_BIT,
                  .wait_at_stage_mask = PVR_PIPELINE_STAGE_COMPUTE_BIT,
               };

               result = pvr_process_event_cmd_barrier(device, queue, &barrier);
               if (result != VK_SUCCESS)
                  break;

               result = pvr_queue_tess_heap_wait(device, queue);
               if (result != VK_SUCCESS)
                  break;
            }

            if (sub_cmd->gfx.tess_setup) {
               result =
                  pvr_process_compute_cmd(device,
                                          queue,
                                          &sub_cmd->gfx.tess_setup->compute);
               if (result != VK_SUCCESS)
                  break;
            }

            util_dynarray_foreach (&sub_cmd->gfx.tess_sec_setups,
                                   struct pvr_sub_cmd *,
                                   sec_setup) {
               result = pvr_process_compute_cmd(device,
                                                queue,
                                                &(*sec_setup)->compute);
               if (result != VK_SUCCESS)
                  break;
            }
            if (result != VK_SUCCESS)
               break;

            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_COMPUTE_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_COMPUTE_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         if (sub_cmd->gfx.tess_compute ||
             util_dynarray_num_elements(&sub_cmd->gfx.tess_sec_computes,
                                        struct pvr_sub_cmd *)) {
            if (sub_cmd->gfx.tess_compute) {
               result =
                  pvr_process_compute_cmd(device,
                                          queue,
                                          &sub_cmd->gfx.tess_compute->compute);
               if (result != VK_SUCCESS)
                  break;
            }

            util_dynarray_foreach (&sub_cmd->gfx.tess_sec_computes,
                                   struct pvr_sub_cmd *,
                                   sec_compute) {
               result = pvr_process_compute_cmd(device,
                                                queue,
                                                &(*sec_compute)->compute);
               if (result != VK_SUCCESS)
                  break;
            }
            if (result != VK_SUCCESS)
               break;

            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_COMPUTE_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_GEOM_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         const bool ends_at_suspend =
            pvr_render_ends_at_suspend(sub_cmd->gfx.rstate);

         if (sub_cmd->is_resume && !ends_at_suspend) {
            sub_cmd->gfx.job.view_state.rt_datasets = suspended_data->rts;
            sub_cmd->gfx.job.frag_uses_atomic_ops |=
               suspended_data->frag_uses_atomic_ops;
            sub_cmd->gfx.job.disable_compute_overlap |=
               suspended_data->disable_compute_overlap;
            sub_cmd->gfx.job.get_vis_results |= suspended_data->get_vis_results;
            if (!sub_cmd->gfx.query_pool) {
               sub_cmd->gfx.query_pool = suspended_data->query_pool;
            } else if (suspended_data->query_pool &&
                       sub_cmd->gfx.query_pool != suspended_data->query_pool) {
               pvr_finishme(
                  "Emit a barrier between suspending and resuming jobs with different query pools");
            }
         }

         if (sub_cmd->is_suspend && !ends_at_suspend) {
            suspended_data->rts = sub_cmd->gfx.job.view_state.rt_datasets;
            suspended_data->view_mask = sub_cmd->gfx.view_mask;
            suspended_data->frag_uses_atomic_ops =
               sub_cmd->gfx.job.frag_uses_atomic_ops;
            suspended_data->disable_compute_overlap =
               sub_cmd->gfx.job.disable_compute_overlap;
            suspended_data->get_vis_results = sub_cmd->gfx.job.get_vis_results;
            suspended_data->query_pool = sub_cmd->gfx.query_pool;
         } else {
            suspended_data->rts = NULL;
            suspended_data->view_mask = 0;
            suspended_data->frag_uses_atomic_ops = false;
            suspended_data->disable_compute_overlap = false;
            suspended_data->get_vis_results = false;
            suspended_data->query_pool = NULL;
         }

         assert(sub_cmd->gfx.job.view_state.rt_datasets);
         assert(queue->gfx_ctx);
         result =
            pvr_process_graphics_cmd(device, queue, cmd_buffer, &sub_cmd->gfx);
         break;
      }

      case PVR_SUB_CMD_TYPE_COMPUTE:
         result = pvr_process_compute_cmd(device, queue, &sub_cmd->compute);
         break;

      case PVR_SUB_CMD_TYPE_TRANSFER: {
         const bool serialize_with_frag = sub_cmd->transfer.serialize_with_frag;

         if (queue->geom_smp_reads_pending) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_GEOM_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;

            queue->geom_smp_reads_pending = false;
         }

         if (serialize_with_frag) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         result = pvr_process_transfer_cmds(device, queue, &sub_cmd->transfer);

         if (serialize_with_frag) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            if (result != VK_SUCCESS)
               break;

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
         }

         break;
      }

      case PVR_SUB_CMD_TYPE_QUERY:
         result = pvr_process_query_cmd(device, queue, &sub_cmd->compute);
         break;

      case PVR_SUB_CMD_TYPE_EVENT:
         result = pvr_process_event_cmd(device, queue, &sub_cmd->event);
         break;

      default:
         mesa_loge("Unsupported sub-command type %d", sub_cmd->type);
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      if (resets_tess_heap) {
         if (result == VK_SUCCESS)
            device->tess.last_queue = queue;
         else
            pvr_queue_rt_datasets_release(queue, &sub_cmd->gfx);

         simple_mtx_unlock(&device->tess.queue_mtx);

         if (result == VK_SUCCESS)
            result = pvr_queue_throttle_renders(device, queue);
      }

      if (result != VK_SUCCESS)
         return result;

      p_atomic_inc(&device->global_cmd_buffer_submit_count);
   }

   return VK_SUCCESS;
}

/* Gives the signals what the queue's signal timeline has at its last point
 * once the jobs and the waits of the types that changed since the last signal
 * are added to it: those before are on it already.
 */
static VkResult pvr_queue_timeline_signals(struct pvr_queue *queue,
                                           struct vk_sync_signal *signals,
                                           uint32_t signal_count)
{
   struct pvr_device *device = queue->device;
   VkResult result;

   result = pvr_queue_kept_timeline(device, &queue->signal_timeline);
   if (result != VK_SUCCESS)
      return result;

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      const struct vk_sync_wait held = pvr_queue_held_wait(queue, i);

      if ((queue->signal_changed_waits & BITFIELD_BIT(i)) && held.sync) {
         result = pvr_queue_timeline_add(device,
                                         queue->signal_timeline,
                                         &queue->signal_point,
                                         held.sync,
                                         held.wait_value);
         if (result != VK_SUCCESS)
            return result;
      }

      if ((queue->signal_changed_jobs & BITFIELD_BIT(i)) &&
          queue->last_job_signal_sync[i]) {
         result = pvr_queue_timeline_add(device,
                                         queue->signal_timeline,
                                         &queue->signal_point,
                                         queue->last_job_signal_sync[i],
                                         0);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   queue->signal_changed_waits = 0;
   queue->signal_changed_jobs = 0;

   struct vk_sync_wait last_point = {
      .sync = queue->signal_timeline,
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .wait_value = queue->signal_point,
   };

   for (uint32_t signal_idx = 0; signal_idx < signal_count; signal_idx++) {
      /* Nothing was submitted or waited for yet. */
      if (!queue->signal_point) {
         result = device->ws->ops->null_job_submit(device->ws,
                                                   NULL,
                                                   0,
                                                   &signals[signal_idx]);
      } else {
         result = device->ws->ops->null_job_submit(device->ws,
                                                   &last_point,
                                                   1,
                                                   &signals[signal_idx]);
      }
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static VkResult pvr_process_queue_signals(struct pvr_queue *queue,
                                          struct vk_sync_signal *signals,
                                          uint32_t signal_count)
{
   struct vk_sync_wait signal_waits[2 * PVR_JOB_TYPE_MAX];
   struct pvr_device *device = queue->device;
   uint32_t wait_count = 0;
   VkResult result;

   /* Whatever its stage mask, a signal also covers all queue operations
    * earlier in submission order, and the queue keeps the last job of every
    * stage from the submissions before this one: wait for all of them, and
    * for the waits that no job has taken yet.
    */
   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      if (queue->next_job_wait_sync[i]) {
         signal_waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->next_job_wait_sync[i],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }

      if (!queue->last_job_signal_sync[i])
         continue;

      signal_waits[wait_count++] = (struct vk_sync_wait){
         .sync = queue->last_job_signal_sync[i],
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      };
   }

   if (!signal_count)
      return VK_SUCCESS;

   if (pvr_queue_uses_timelines(device))
      return pvr_queue_timeline_signals(queue, signals, signal_count);

   result = device->ws->ops->null_job_submit(device->ws,
                                             signal_waits,
                                             wait_count,
                                             &signals[0]);
   if (result != VK_SUCCESS)
      return result;

   /* The other signals take the first one's, a transfer each. */
   const struct vk_sync_wait first_signal = {
      .sync = signals[0].sync,
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .wait_value = signals[0].signal_value,
   };

   for (uint32_t signal_idx = 1; signal_idx < signal_count; signal_idx++) {
      result =
         device->ws->ops->null_job_submit(device->ws,
                                          (struct vk_sync_wait *)&first_signal,
                                          1,
                                          &signals[signal_idx]);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static VkResult pvr_process_queue_waits(struct pvr_queue *queue,
                                        struct vk_sync_wait *waits,
                                        uint32_t wait_count)
{
   struct pvr_device *device = queue->device;
   VkResult result = VK_SUCCESS;

   STACK_ARRAY(struct vk_sync_wait, stage_waits, wait_count);
   if (!stage_waits)
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      uint32_t stage_wait_count = 0;

      for (uint32_t wait_idx = 0; wait_idx < wait_count; wait_idx++) {
         uint32_t dst_stage_mask =
            pvr_stage_mask_dst(waits[wait_idx].stage_mask);

         /* Query jobs carry out commands of any stage. */
         if (dst_stage_mask)
            dst_stage_mask |= PVR_PIPELINE_STAGE_QUERY_BIT;

         if (!(dst_stage_mask & BITFIELD_BIT(i)))
            continue;

         stage_waits[stage_wait_count++] = (struct vk_sync_wait){
            .sync = waits[wait_idx].sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = waits[wait_idx].wait_value,
         };
      }

      if (!stage_wait_count)
         continue;

      result = pvr_queue_add_job_waits(device,
                                       queue,
                                       i,
                                       stage_waits,
                                       stage_wait_count);
      if (result != VK_SUCCESS)
         break;
   }

   STACK_ARRAY_FINISH(stage_waits);

   return result;
}

static VkResult pvr_driver_queue_submit(struct vk_queue *queue,
                                        struct vk_queue_submit *submit)
{
   struct pvr_queue *driver_queue = container_of(queue, struct pvr_queue, vk);
   struct pvr_device *device = driver_queue->device;
   VkResult result = VK_SUCCESS;

   pvr_arch_tess_heap_grow(device);

   if (submit->wait_count) {
      result = pvr_process_queue_waits(driver_queue,
                                       submit->waits,
                                       submit->wait_count);
      if (result != VK_SUCCESS)
         return result;
   }

   struct pvr_suspended_data suspended_data = {0};

   for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
      result = pvr_process_cmd_buffer(
         device,
         driver_queue,
         container_of(submit->command_buffers[i], struct pvr_cmd_buffer, vk),
         &suspended_data);
      if (result != VK_SUCCESS)
         break;
   }

   assert(result != VK_SUCCESS ||
          (suspended_data.rts == NULL &&
           "suspended graphics job never resumed"));

   /* Unlock the datasets of a render that a failed batch suspended. */
   if (suspended_data.rts) {
      u_foreach_bit (view_idx, suspended_data.view_mask)
         pvr_queue_rt_dataset_release(driver_queue,
                                      suspended_data.rts[view_idx]);
   }

   if (result != VK_SUCCESS)
      return result;

   result = pvr_process_queue_signals(driver_queue,
                                      submit->signals,
                                      submit->signal_count);
   if (result != VK_SUCCESS)
      return result;

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(QueueBindSparse)(VkQueue _queue,
                                       uint32_t bindInfoCount,
                                       const VkBindSparseInfo *pBindInfo,
                                       VkFence fence)
{
   return VK_SUCCESS;
}
