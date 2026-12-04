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

#ifndef PVR_FRAMEBUFFER_H
#define PVR_FRAMEBUFFER_H

#include <pthread.h>

#include "util/list.h"

#include "vk_object.h"

#include "pvr_limits.h"
#include "pvr_macros.h"

struct pvr_render_target {
   struct pvr_rt_dataset *rt_dataset[PVR_MAX_MULTIVIEW];

   pthread_mutex_t mutex;

   uint32_t valid_mask;
};

/* The render targets of the renders of one size. The device shares them
 * between the render states of that size, framebuffers' and dynamic renders'
 * alike: their datasets, each with a local free list of the minimum size, are
 * the most of a render state's memory.
 */
struct pvr_render_target_set_key {
   uint32_t width;
   uint32_t height;
   uint32_t layers;
};

struct pvr_render_target_set {
   struct pvr_render_target_set_key key;
   uint32_t ref_count;
   /* In the device's list of unused sets while no render state holds it. */
   struct list_head link;
   struct pvr_render_target targets[];
};

/* What a render state is built from: the render pass of framebuffers and
 * their size, or what a dynamic render is.
 */
struct pvr_render_state_key {
   /* pvr_render_pass::id of the framebuffers' pass, 0 for dynamic renders. */
   uint64_t render_pass_id;
   uint32_t width;
   uint32_t height;
   uint32_t layers;
   uint32_t sample_count;
   uint32_t output_regs_count;
   uint32_t tile_buffers_count;
};

struct pvr_render_state {
   /* The device keeps the state under its key, for the framebuffers and
    * dynamic renders that share it, and in its list of unused states while
    * none of them holds a reference. A state of a destroyed render pass is
    * no longer kept (uncached) and goes with its last reference.
    */
   struct list_head link;
   struct pvr_render_state_key key;
   uint32_t ref_count;
   bool uncached;

   uint32_t width;
   uint32_t height;
   uint32_t layers;

   uint32_t width_alignment;
   uint32_t height_alignment;

   /* Derived and other state. */
   struct pvr_suballoc_bo *ppp_state_bo;
   /* PPP state size in dwords. */
   size_t ppp_state_size;

   uint32_t render_targets_count;
   /* Those of the render target set of the state's size. */
   struct pvr_render_target *render_targets;
   struct pvr_render_target_set *render_target_set;

   uint64_t scratch_buffer_size;
   struct pvr_spm_scratch_buffer *scratch_buffer;

   uint32_t render_count;
   struct pvr_spm_eot_state *spm_eot_state_per_render;
   struct pvr_spm_bgobj_state *spm_bgobj_state_per_render;
};

struct pvr_framebuffer {
   struct vk_object_base base;

   uint32_t attachment_count;
   struct pvr_image_view **attachments;
   struct pvr_render_state *rstate;
};

struct pvr_device;
struct pvr_render_pass;
struct pvr_renderpass_hwsetup_render;

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(render_state_setup)(
   struct pvr_device *device,
   const VkAllocationCallbacks *pAllocator,
   struct pvr_render_state *rstate,
   uint32_t render_count,
   const struct pvr_renderpass_hwsetup_render *renders);

#   define pvr_arch_render_state_setup PVR_PER_ARCH(render_state_setup)

VkResult PVR_PER_ARCH(render_state_get)(
   struct pvr_device *device,
   const struct pvr_render_state_key *key,
   const struct pvr_render_pass *pass,
   const struct pvr_renderpass_hwsetup_render *hw_render,
   struct pvr_render_state **const rstate_out);

#   define pvr_arch_render_state_get PVR_PER_ARCH(render_state_get)
VkResult PVR_PER_ARCH(ppp_state_create)(struct pvr_device *device,
                                        uint32_t width,
                                        uint32_t height,
                                        struct pvr_suballoc_bo **const bo_out,
                                        size_t *const size_out);
#define pvr_arch_ppp_state_create PVR_PER_ARCH(ppp_state_create)

#endif

void pvr_render_state_cleanup(struct pvr_device *device,
                              const VkAllocationCallbacks *pAllocator,
                              const struct pvr_render_state *rstate);

VkResult pvr_render_state_cache_init(struct pvr_device *device);
void pvr_render_state_cache_finish(struct pvr_device *device);

void pvr_render_state_release(struct pvr_device *device,
                              struct pvr_render_state *rstate);
void pvr_render_state_cache_remove_pass(struct pvr_device *device,
                                        uint64_t render_pass_id);
void pvr_render_state_cache_trim(struct pvr_device *device);

VkResult pvr_render_target_set_get(struct pvr_device *device,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t layers,
                                   struct pvr_render_target_set **const set_out);
void pvr_render_target_set_release(struct pvr_device *device,
                                   struct pvr_render_target_set *set);

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_framebuffer,
                               base,
                               VkFramebuffer,
                               VK_OBJECT_TYPE_FRAMEBUFFER)

#endif /* PVR_FRAMEBUFFER_H */
