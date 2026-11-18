/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on v3dv driver which is:
 * Copyright © 2019 Raspberry Pi
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_framebuffer.h"

#include "util/hash_table.h"
#include "vk_util.h"

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_utils.h"

#include "pvr_cmd_buffer.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_hw_pass.h"
#include "pvr_image.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_rt_dataset.h"
#include "pvr_spm.h"

VkResult PVR_PER_ARCH(ppp_state_create)(struct pvr_device *device,
                                        uint32_t width,
                                        uint32_t height,
                                        struct pvr_suballoc_bo **const bo_out,
                                        size_t *const size_out)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);
   uint32_t region_size_x;
   uint32_t region_size_y;
   uint32_t ppp_state[3];
   VkResult result;

   pvr_csb_pack (&ppp_state[0], TA_STATE_HEADER, header) {
      header.pres_terminate = true;
   }

   /* The terminate clip is in units of the screen area of a region header. */
   rogue_get_region_size_xy(dev_info, &region_size_x, &region_size_y);

   pvr_csb_pack (&ppp_state[1], TA_STATE_TERMINATE0, term0) {
      term0.clip_right = DIV_ROUND_UP(width, region_size_x) - 1;
      term0.clip_bottom = DIV_ROUND_UP(height, region_size_y) - 1;
   }

   pvr_csb_pack (&ppp_state[2], TA_STATE_TERMINATE1, term1) {
      term1.render_target = 0;
      term1.clip_left = 0;
   }

   result = pvr_gpu_upload(device,
                           device->heaps.general_heap,
                           ppp_state,
                           sizeof(ppp_state),
                           cache_line_size,
                           bo_out);
   if (result != VK_SUCCESS)
      return result;

   /* Calculate the size of PPP state in dwords. */
   *size_out = sizeof(ppp_state) / sizeof(uint32_t);

   return VK_SUCCESS;
}

VkResult
pvr_arch_render_state_setup(struct pvr_device *device,
                            const VkAllocationCallbacks *pAllocator,
                            struct pvr_render_state *rstate,
                            uint32_t render_count,
                            const struct pvr_renderpass_hwsetup_render *renders)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_spm_bgobj_state *spm_bgobj_state_per_render;
   struct pvr_spm_eot_state *spm_eot_state_per_render;
   VkResult result;

   VK_MULTIALLOC(ma);
   vk_multialloc_add(&ma,
                     &spm_eot_state_per_render,
                     __typeof__(*spm_eot_state_per_render),
                     render_count);
   vk_multialloc_add(&ma,
                     &spm_bgobj_state_per_render,
                     __typeof__(*spm_bgobj_state_per_render),
                     render_count);

   if (!vk_multialloc_zalloc2(&ma,
                              &device->vk.alloc,
                              pAllocator,
                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT)) {
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   /* Without gs_rta_support the datasets have one layer, whatever the number
    * of layers of the render.
    */
   result = pvr_render_target_set_get(
      device,
      rstate->width,
      rstate->height,
      PVR_HAS_FEATURE(dev_info, gs_rta_support) ? rstate->layers : 1,
      &rstate->render_target_set);
   if (result != VK_SUCCESS)
      goto err_free_spm_states;

   rstate->render_targets = rstate->render_target_set->targets;
   rstate->render_targets_count = PVR_RENDER_TARGETS_PER_FRAMEBUFFER(dev_info);

   assert(rstate->scratch_buffer_size);
   result = pvr_spm_scratch_buffer_get_buffer(device,
                                              rstate->scratch_buffer_size,
                                              &rstate->scratch_buffer);
   if (result != VK_SUCCESS)
      goto err_release_render_target_set;

   result = pvr_arch_ppp_state_create(device,
                                      rstate->width,
                                      rstate->height,
                                      &rstate->ppp_state_bo,
                                      &rstate->ppp_state_size);
   if (result != VK_SUCCESS)
      goto err_release_scratch_buffer;

   for (uint32_t i = 0; i < render_count; i++) {
      result = pvr_arch_spm_init_eot_state(device,
                                           &spm_eot_state_per_render[i],
                                           rstate,
                                           &renders[i]);
      if (result != VK_SUCCESS)
         goto err_finish_eot_state;

      result = pvr_arch_spm_init_bgobj_state(device,
                                             &spm_bgobj_state_per_render[i],
                                             rstate,
                                             &renders[i]);
      if (result != VK_SUCCESS)
         goto err_finish_bgobj_state;

      continue;

err_finish_bgobj_state:
      pvr_spm_finish_eot_state(device, &spm_eot_state_per_render[i]);

      for (uint32_t j = 0; j < i; j++)
         pvr_spm_finish_bgobj_state(device, &spm_bgobj_state_per_render[j]);

err_finish_eot_state:
      for (uint32_t j = 0; j < i; j++)
         pvr_spm_finish_eot_state(device, &spm_eot_state_per_render[j]);

      goto err_free_ppp_state_bo;
   }

   rstate->render_count = render_count;
   rstate->spm_eot_state_per_render = spm_eot_state_per_render;
   rstate->spm_bgobj_state_per_render = spm_bgobj_state_per_render;

   return VK_SUCCESS;

err_free_ppp_state_bo:
   pvr_bo_suballoc_free(rstate->ppp_state_bo);

err_release_scratch_buffer:
   pvr_spm_scratch_buffer_release(device, rstate->scratch_buffer);

err_release_render_target_set:
   pvr_render_target_set_release(device, rstate->render_target_set);

err_free_spm_states:
   vk_free2(&device->vk.alloc, pAllocator, spm_eot_state_per_render);

   return result;
}

static inline uint64_t
pvr_render_pass_get_scratch_buffer_size(struct pvr_device *device,
                                        const struct pvr_render_pass *pass,
                                        const struct pvr_render_state *rstate)
{
   return pvr_arch_spm_scratch_buffer_calc_required_size(
      pass->hw_setup->renders,
      pass->hw_setup->render_count,
      pass->max_sample_count,
      rstate->width,
      rstate->height);
}

/* Takes a reference to the render state with the key if the device has one.
 * The cache's mutex is held.
 */
static struct pvr_render_state *
pvr_render_state_cache_ref_locked(struct pvr_device *device,
                                  const struct pvr_render_state_key *key)
{
   struct hash_entry *entry;
   struct pvr_render_state *rstate;

   simple_mtx_assert_locked(&device->render_states.mtx);

   entry = _mesa_hash_table_search(device->render_states.states, key);
   if (!entry)
      return NULL;

   rstate = entry->data;
   if (rstate->ref_count++ == 0) {
      list_del(&rstate->link);
      device->render_states.unused_count--;
      device->render_states.unused_scratch_size -= rstate->scratch_buffer_size;
   }

   return rstate;
}

/* Finds the render state with the key on the device, or sets one up, and
 * takes a reference to it: that of the framebuffers of pass of the key's
 * size, or without a pass that of the dynamic renders of hw_render.
 */
VkResult PVR_PER_ARCH(render_state_get)(
   struct pvr_device *device,
   const struct pvr_render_state_key *key,
   const struct pvr_render_pass *pass,
   const struct pvr_renderpass_hwsetup_render *hw_render,
   struct pvr_render_state **const rstate_out)
{
   struct pvr_render_state *rstate;
   struct pvr_render_state *other;
   VkResult result;

   if (pass) {
      assert(key->render_pass_id == pass->id && !hw_render);
   } else {
      assert(!key->render_pass_id);
      assert(hw_render->sample_count == key->sample_count &&
             hw_render->output_regs_count == key->output_regs_count &&
             hw_render->tile_buffers_count == key->tile_buffers_count);
   }

   simple_mtx_lock(&device->render_states.mtx);
   rstate = pvr_render_state_cache_ref_locked(device, key);
   simple_mtx_unlock(&device->render_states.mtx);

   if (rstate) {
      *rstate_out = rstate;
      return VK_SUCCESS;
   }

   /* Setting a state up compiles programs, so it is done without the lock;
    * another thread may set up the same state meanwhile, and the first one
    * in the cache is kept.
    */
   rstate = vk_alloc(&device->vk.alloc,
                     sizeof(*rstate),
                     8,
                     VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!rstate)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   *rstate = (struct pvr_render_state){
      .key = *key,
      .ref_count = 1,
      .width = key->width,
      .height = key->height,
      .layers = key->layers,
   };

   if (pass) {
      rstate->scratch_buffer_size =
         pvr_render_pass_get_scratch_buffer_size(device, pass, rstate);

      result = pvr_arch_render_state_setup(device,
                                           NULL,
                                           rstate,
                                           pass->hw_setup->render_count,
                                           pass->hw_setup->renders);
   } else {
      rstate->width_alignment = 1;
      rstate->height_alignment = 1;
      rstate->scratch_buffer_size =
         pvr_arch_spm_scratch_buffer_calc_required_size(hw_render,
                                                        1,
                                                        key->sample_count,
                                                        key->width,
                                                        key->height);

      result = pvr_arch_render_state_setup(device, NULL, rstate, 1, hw_render);
   }
   if (result != VK_SUCCESS)
      goto err_free_rstate;

   simple_mtx_lock(&device->render_states.mtx);

   other = pvr_render_state_cache_ref_locked(device, key);
   if (!other && !_mesa_hash_table_insert(device->render_states.states,
                                          &rstate->key,
                                          rstate)) {
      simple_mtx_unlock(&device->render_states.mtx);
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_cleanup_rstate;
   }

   simple_mtx_unlock(&device->render_states.mtx);

   if (other) {
      pvr_render_state_cleanup(device, NULL, rstate);
      vk_free(&device->vk.alloc, rstate);
      rstate = other;
   }

   *rstate_out = rstate;

   return VK_SUCCESS;

err_cleanup_rstate:
   pvr_render_state_cleanup(device, NULL, rstate);

err_free_rstate:
   vk_free(&device->vk.alloc, rstate);

   return result;
}

VkResult
PVR_PER_ARCH(CreateFramebuffer)(VkDevice _device,
                                const VkFramebufferCreateInfo *pCreateInfo,
                                const VkAllocationCallbacks *pAllocator,
                                VkFramebuffer *pFramebuffer)
{
   VK_FROM_HANDLE(pvr_render_pass, pass, pCreateInfo->renderPass);
   VK_FROM_HANDLE(pvr_device, device, _device);
   const VkFramebufferAttachmentsCreateInfoKHR *pImageless;
   struct pvr_framebuffer *framebuffer;
   struct pvr_image_view **attachments;
   VkResult result;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO);

   pImageless = vk_find_struct_const(pCreateInfo->pNext,
                                     FRAMEBUFFER_ATTACHMENTS_CREATE_INFO);

   VK_MULTIALLOC(ma);
   vk_multialloc_add(&ma, &framebuffer, __typeof__(*framebuffer), 1);
   vk_multialloc_add(&ma,
                     &attachments,
                     __typeof__(*attachments),
                     pCreateInfo->attachmentCount);

   if (!vk_multialloc_zalloc2(&ma,
                              &device->vk.alloc,
                              pAllocator,
                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT))
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&device->vk,
                       &framebuffer->base,
                       VK_OBJECT_TYPE_FRAMEBUFFER);

   framebuffer->attachments = attachments;
   if (!pImageless)
      framebuffer->attachment_count = pCreateInfo->attachmentCount;
   else
      framebuffer->attachment_count = pImageless->attachmentImageInfoCount;
   for (uint32_t i = 0; i < framebuffer->attachment_count; i++) {
      if (!pImageless) {
         framebuffer->attachments[i] =
            pvr_image_view_from_handle(pCreateInfo->pAttachments[i]);
      } else {
         assert(i < pImageless->attachmentImageInfoCount);
      }
   }

   /* The state depends on the pass and the size alone, not on the
    * attachments: an application making a framebuffer for each of many
    * images of one size, as GSK does for its offscreen images, has one.
    */
   const struct pvr_render_state_key key = {
      .render_pass_id = pass->id,
      .width = pCreateInfo->width,
      .height = pCreateInfo->height,
      .layers = pCreateInfo->layers,
   };

   result = pvr_arch_render_state_get(device,
                                      &key,
                                      pass,
                                      NULL,
                                      &framebuffer->rstate);
   if (result != VK_SUCCESS)
      goto err_free_framebuffer;

   *pFramebuffer = pvr_framebuffer_to_handle(framebuffer);

   return VK_SUCCESS;

err_free_framebuffer:
   vk_object_base_finish(&framebuffer->base);
   vk_free2(&device->vk.alloc, pAllocator, framebuffer);

   return result;
}

void PVR_PER_ARCH(DestroyFramebuffer)(VkDevice _device,
                                      VkFramebuffer _fb,
                                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_framebuffer, framebuffer, _fb);
   VK_FROM_HANDLE(pvr_device, device, _device);

   if (!framebuffer)
      return;

   pvr_render_state_release(device, framebuffer->rstate);

   vk_object_base_finish(&framebuffer->base);
   vk_free2(&device->vk.alloc, pAllocator, framebuffer);
}
