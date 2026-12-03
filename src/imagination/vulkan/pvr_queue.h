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

#ifndef PVR_QUEUE_H
#define PVR_QUEUE_H

#include "pvr_macros.h"
#include "vk_queue.h"

#include "pvr_common.h"

struct vk_sync;

struct pvr_device;
struct pvr_render_ctx;
struct pvr_compute_ctx;
struct pvr_transfer_ctx;

enum pvr_queue_family {
   PVR_QUEUE_FAMILY_UNIVERSAL,
   PVR_QUEUE_FAMILY_COMPUTE,
   PVR_QUEUE_FAMILY_TRANSFER,
   PVR_QUEUE_FAMILY_COUNT,
};

struct pvr_queue {
   struct vk_queue vk;

   struct pvr_device *device;

   struct pvr_render_ctx *gfx_ctx;
   struct pvr_compute_ctx *compute_ctx;
   struct pvr_compute_ctx *query_ctx;
   struct pvr_transfer_ctx *transfer_ctx;

   /* Kept from one submission to the next: barriers and semaphore signals
    * also cover the jobs of earlier submissions. For each job type, the
    * syncobj its jobs signal, and the one its next job waits for, which the
    * waits are merged into; both made at their first use and kept, as a
    * syncobj takes the fence a job or a transfer gives it, and those who wait
    * take the fence it has then. last_job_signal_sync is NULL until a job of
    * the type was submitted, next_job_wait_sync while the next job of the
    * type has nothing to wait for.
    */
   struct vk_sync *job_signal_sync[PVR_JOB_TYPE_MAX];
   struct vk_sync *job_wait_sync[PVR_JOB_TYPE_MAX];
   struct vk_sync *last_job_signal_sync[PVR_JOB_TYPE_MAX];
   struct vk_sync *next_job_wait_sync[PVR_JOB_TYPE_MAX];

   /* With timeline syncobjs, a job type's first wait goes into job_wait_sync
    * as it is, and more are added to a timeline of the type, a point each,
    * where the waits that the type holds are once they got there: a point is
    * signalled once all those before it are, so they need not be merged again.
    * job_wait_sync takes the timeline's last point when a job of the type is
    * submitted; until then it is stale, and the waits are read from the
    * timeline. The signals of the queue take the last point of a timeline of
    * the queue in the same way, which only the jobs and waits of the types
    * marked as changed since the last signal are added to. Made at their
    * first use.
    */
   struct vk_sync *wait_timeline[PVR_JOB_TYPE_MAX];
   uint64_t wait_point[PVR_JOB_TYPE_MAX];
   bool wait_on_timeline[PVR_JOB_TYPE_MAX];
   bool wait_sync_stale[PVR_JOB_TYPE_MAX];
   struct vk_sync *signal_timeline;
   uint64_t signal_point;
   uint32_t signal_changed_jobs;
   uint32_t signal_changed_waits;

   /* The jobs of each type submitted so far, and for the jobs of each type
    * how many of each type they are after: those their next job waits for, or
    * a job of theirs before it waited for. The jobs of a type start in the
    * order of their submission, so a barrier need not make them wait again
    * for what an earlier one waited for, nor for their own type.
    */
   uint32_t job_count[PVR_JOB_TYPE_MAX];
   uint32_t jobs_waited_for[PVR_JOB_TYPE_MAX][PVR_JOB_TYPE_MAX];

   /* For each job type, the types whose last job its next job waits for, as
    * barriers made it depend on them: taken when the job is submitted, so
    * that a barrier costs no syncobj.
    */
   uint32_t job_deps[PVR_JOB_TYPE_MAX];

   /* True if a render whose vertex shaders read through the TPU was
    * submitted since a transfer job last waited for the geometry jobs.
    */
   bool geom_smp_reads_pending;

   /* The fences of the fragment jobs that ended the last two groups of
    * renders, and the renders of the group since: at the end of a group the
    * queue waits for the group two before it (pvr_queue_throttle_renders()).
    */
   struct vk_sync *render_group_syncs[2];
   uint32_t render_group_idx;
   uint32_t render_group_count;
};

VK_DEFINE_HANDLE_CASTS(pvr_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

#ifdef PVR_PER_ARCH
VkResult PVR_PER_ARCH(queues_create)(struct pvr_device *device,
                                     const VkDeviceCreateInfo *pCreateInfo);
#   define pvr_arch_queues_create PVR_PER_ARCH(queues_create)

void PVR_PER_ARCH(queues_destroy)(struct pvr_device *device);
#   define pvr_arch_queues_destroy PVR_PER_ARCH(queues_destroy)

#endif /* PVR_PER_ARCH */

#endif /* PVR_QUEUE_H */
