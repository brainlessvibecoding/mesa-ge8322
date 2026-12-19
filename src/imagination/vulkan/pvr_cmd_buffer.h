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

#ifndef PVR_CMD_BUFFER_H
#define PVR_CMD_BUFFER_H

#include "vk_command_buffer.h"

#include "pvr_common.h"
#include "pvr_framebuffer.h"
#include "pvr_job_render.h"
#include "pvr_hw_pass.h"
#include "pvr_pds.h"
#include "pvr_types.h"

#include "util/perf/u_trace.h"

struct pvr_pds_upload;
struct pvr_private_compute_pipeline;
struct pvr_query_info;

struct pvr_vertex_binding {
   struct pvr_buffer *buffer;
   VkDeviceSize offset;
   VkDeviceSize size;
};

#define PVR_TRANSFER_MAX_SOURCES 10U
#define PVR_TRANSFER_MAX_CUSTOM_MAPPINGS 6U

/** A surface describes a source or destination for a transfer operation. */
struct pvr_transfer_cmd_surface {
   pvr_dev_addr_t dev_addr;

   /* Memory address for extra U/V planes. */
   pvr_dev_addr_t uv_address[2];

   /* Surface width in texels. */
   uint32_t width;

   /* Surface height in texels. */
   uint32_t height;

   uint32_t depth;

   /* Z position in a 3D tecture. 0.0f <= z_position <= depth. */
   float z_position;

   /* Stride in texels. */
   uint32_t stride;

   VkFormat vk_format;

   enum pvr_memlayout mem_layout;

   uint32_t sample_count;

   /* Frame buffer compression in 8x8 tiles. */
   bool fbc;
};

struct pvr_rect_mapping {
   VkRect2D src_rect;
   VkRect2D dst_rect;
   bool flip_x;
   bool flip_y;
};

struct pvr_transfer_cmd_source {
   struct pvr_transfer_cmd_surface surface;

   uint32_t mapping_count;
   struct pvr_rect_mapping mappings[PVR_TRANSFER_MAX_CUSTOM_MAPPINGS];

   /* In the case of a simple 1:1 copy, this setting does not affect the output
    * but will affect performance. Use clamp to edge when possible.
    */
   /* This is of type enum ROGUE_TEXSTATE_ADDRMODE. */
   int addr_mode;

   /* Source filtering method. */
   enum pvr_filter filter;

   /* MSAA resolve operation. */
   enum pvr_resolve_op resolve_op;
};

struct pvr_transfer_cmd {
   /* Node to link this cmd into the transfer_cmds list in
    * pvr_sub_cmd::transfer structure.
    */
   struct list_head link;

   uint32_t flags;

   uint32_t source_count;

   struct pvr_transfer_cmd_source sources[PVR_TRANSFER_MAX_SOURCES];

   union fi clear_color[4];

   struct pvr_transfer_cmd_surface dst;

   VkRect2D scissor;

   /* Pointer to cmd buffer this transfer cmd belongs to. This is mainly used
    * to link buffer objects allocated during job submission into
    * cmd_buffer::bo_list head.
    */
   struct pvr_cmd_buffer *cmd_buffer;
};

struct pvr_unbound_deferred_clear {
   union fi clear_color[4];
   VkOffset3D offset;
   VkExtent3D extent;
   uint32_t array_layer;
   VkImageAspectFlags aspect_mask;
   uint32_t attachment_index;
};

struct pvr_color_attachment_output_map {
   uint32_t index_color;
   uint32_t index_resolve;
};

/* The multisampled image in memory of a single sampled attachment that a
 * render renders to with more samples: it holds the samples from the load to
 * the store, and the resolve writes them into the attachment.
 */
struct pvr_msrtss_image {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

struct pvr_dynamic_render_info {
   /* Inputs */
   struct pvr_render_pass_attachment *attachments;
   uint32_t attachment_count;

   /* Outputs */
   struct pvr_color_attachment_output_map *color_attachments;
   uint32_t color_attachment_count;

   struct usc_mrt_setup *mrt_setup;

   struct pvr_renderpass_hwsetup_render hw_render;

   /* The render as barriers inside it store and load it through its
    * attachments: every colour attachment stored whole, unresolved, and
    * loaded back. Made at the first such barrier.
    */
   struct pvr_renderpass_hwsetup_render *barrier_render;
};

struct pvr_sub_cmd_gfx {
   struct pvr_dynamic_render_info *dr_info;
   struct pvr_renderpass_hwsetup_render *hw_render;
   uint32_t attachment_count;

   const struct pvr_render_state *rstate;

   struct pvr_render_job job;

   struct pvr_suballoc_bo *depth_bias_bo;
   struct pvr_suballoc_bo *scissor_bo;

   /* Tracking how the loaded depth/stencil values are being used. */
   enum pvr_depth_stencil_usage depth_usage;
   enum pvr_depth_stencil_usage stencil_usage;

   /* Tracking whether the subcommand modifies depth/stencil. */
   bool modifies_depth;
   bool modifies_stencil;

   /* Store the render to a scratch buffer. */
   bool barrier_store;
   /* Load the render (stored with a `barrier_store`) as a background to the
    * current render.
    */
   bool barrier_load;
   /* The barrier store and load go through the attachments themselves, as
    * dr_info->barrier_render has them, rather than the scratch buffer: where
    * shaders read multisampled colour attachments from memory.
    */
   bool barrier_store_attachments;
   bool barrier_load_attachments;

   const struct pvr_query_pool *query_pool;
   struct util_dynarray sec_query_indices;

   /* Of a secondary command buffer that continues a render: the timestamps
    * it asked for (struct pvr_timestamp_write), which the primary writes
    * after its graphics sub command.
    */
   struct util_dynarray sec_timestamps;

   /* Control stream builder object */
   struct pvr_csb control_stream;

   struct pvr_suballoc_bo *multiview_ctrl_stream;
   uint32_t multiview_ctrl_stream_stride;

   /* Required iff pvr_sub_cmd_gfx_requires_split_submit() returns true. */
   struct pvr_suballoc_bo *terminate_ctrl_stream;

   uint32_t hw_render_idx;

   uint32_t max_tiles_in_flight;

   bool empty_cmd;

   /* True if any fragment shader used in this sub command uses atomic
    * operations.
    */
   bool frag_uses_atomic_ops;

   bool disable_compute_overlap;

   /* True if any fragment shader used in this sub command has side
    * effects.
    */
   bool frag_has_side_effects;

   /* True if any vertex shader used in this sub command contains both
    * texture reads and texture writes.
    */
   bool vertex_uses_texture_rw;

   /* True if any vertex or geometry shader used in this sub command reads
    * through the TPU.
    */
   bool vertex_uses_smp_reads;

   /* True if any fragment shader used in this sub command contains
    * both texture reads and texture writes.
    */
   bool frag_uses_texture_rw;

   bool has_query;

   /* True if this is a geometry-only kick (e.g., for XFB queries outside render
    * pass).
    */
   bool geom_only;

   bool wait_on_previous_transfer;

   bool has_depth_feedback;

   uint32_t view_mask;
   bool multiview_enabled;
   bool view_index_wanted;

   /* Whether a program of transform feedback or of a primitives generated
    * query runs in it: each view sets their view's persistent temp before the
    * control stream (PVR_XFB_VIEW_PTEMP).
    */
   bool xfb_programs;

   /* One render per layer of a render of several layers, the layer_count
    * layers being the views, which view_mask does not hold: the sub command
    * draws with vertex shaders that write gl_Layer
    * (pco_vs_data::layer_per_view).
    */
   bool layered;
   uint32_t layer_count;

   /* Of a secondary command buffer, which does not know the render's layers:
    * the sub command draws with such vertex shaders, so the primary's sub
    * command that executes it is layered.
    */
   bool layer_per_view_draws;

   /* The sub command has drawn nothing but the render's initial clears, which
    * left init_clear_transfers transfers at the end of the command buffer's
    * deferred clears for the layers after the first.
    */
   bool init_clears_only;
   uint32_t init_clear_transfers;

   /* Recorded deferred RTA clears for secondary command buffers */
   struct util_dynarray unbound_deferred_clears;

   /* Compute sub commands, not on the command buffer's list, with the work of
    * the emulated tessellation of the draws, which run before the render, one
    * after the other: tess_setup resets the tessellation heap and has the
    * setup kernels of indirect draws, whose results the compute data master
    * reads as work group counts in tess_compute, which needs them written by
    * an earlier job.
    */
   struct pvr_sub_cmd *tess_setup;
   struct pvr_sub_cmd *tess_compute;

   /* tess_setup resets the tessellation heap, so it waits for the geometry
    * work before it, which may still read what is there.
    */
   bool tess_resets_heap;

   /* The tessellation sub commands of the secondary command buffers executed
    * in the render (struct pvr_sub_cmd *, owned by them), which run after
    * tess_setup and tess_compute.
    */
   struct util_dynarray tess_sec_setups;
   struct util_dynarray tess_sec_computes;
};

struct pvr_sub_cmd_compute {
   /* Control stream builder object. */
   struct pvr_csb control_stream;

   uint32_t num_shared_regs;

   /* True if any shader used in this sub command uses atomic
    * operations.
    */
   bool uses_atomic_ops;

   bool uses_barrier;

   /* True if any shader used in this sub command reads through the TPU. */
   bool uses_smp_reads;

   bool pds_sw_barrier_requires_clearing;

   /* A query sub command that writes a timestamp to this query of this pool
    * instead of running a compute program, or NULL.
    */
   struct pvr_query_pool *timestamp_pool;
   uint32_t timestamp_query;
};

struct pvr_sub_cmd_transfer {
   bool serialize_with_frag;

   /* Pointer to the actual transfer command list, allowing primary and
    * secondary sub-commands to share the same list.
    */
   struct list_head *transfer_cmds;

   /* List of pvr_transfer_cmd type structures. Do not access the list
    * directly, but always use the transfer_cmds pointer above.
    */
   struct list_head transfer_cmds_priv;
};

struct pvr_sub_cmd_event {
   enum pvr_event_type type;

   union {
      struct pvr_sub_cmd_event_set_reset {
         struct pvr_event *event;
         /* Stages to wait for until the event is set or reset. */
         uint32_t wait_for_stage_mask;
      } set_reset;

      struct pvr_sub_cmd_event_wait {
         uint32_t count;
         /* Events to wait for before resuming. */
         struct pvr_event **events;
         /* Stages to wait at. */
         uint32_t *wait_at_stage_masks;
      } wait;

      struct pvr_sub_cmd_event_barrier {
         /* Stages to wait for. */
         uint32_t wait_for_stage_mask;
         /* Stages to wait at. */
         uint32_t wait_at_stage_mask;
      } barrier;
   };
};

struct pvr_sub_cmd {
   /* This links the subcommand in pvr_cmd_buffer:sub_cmds list. */
   struct list_head link;

   enum pvr_sub_cmd_type type;

   struct {
      /* True if the sub_cmd is owned by this command buffer. False if taken
       * from a secondary command buffer, in that case we are not supposed to
       * free any resources associated with the sub_cmd.
       */
      bool owned : 1;
      bool is_dynamic_render : 1;
      bool is_suspend : 1;
      bool is_resume : 1;
   };

   union {
      struct pvr_sub_cmd_gfx gfx;
      struct pvr_sub_cmd_compute compute;
      struct pvr_sub_cmd_transfer transfer;
      struct pvr_sub_cmd_event event;
   };
};

struct pvr_render_pass_info {
   const struct pvr_render_pass *pass;
   struct pvr_framebuffer *framebuffer;

   struct pvr_dynamic_render_info *dr_info;
   struct pvr_renderpass_hwsetup_render *hw_render;
   struct pvr_render_state *rstate;

   uint32_t attachment_count;
   struct pvr_image_view **attachments;

   uint32_t subpass_idx;
   uint32_t current_hw_subpass;
   uint32_t sample_count;

   VkRect2D render_area;

   uint32_t clear_value_count;
   VkClearValue *clear_values;

   VkPipelineBindPoint pipeline_bind_point;

   bool process_empty_tiles;
   bool enable_bg_tag;
   uint32_t isp_userpass;

   bool dynamic_render;
   bool suspend;
   bool resume;
};

struct pvr_ppp_state {
   uint32_t header;

   struct {
      /* TODO: Can we get rid of the "control" field? */
      struct ROGUE_TA_STATE_ISPCTL control_struct;
      uint32_t control;

      uint32_t front_a;
      uint32_t front_b;
      uint32_t back_a;
      uint32_t back_b;
   } isp;

   struct pvr_ppp_dbsc {
      uint16_t scissor_index;
      uint16_t depthbias_index;
   } depthbias_scissor_indices;

   struct {
      uint32_t pixel_shader_base;
      uint32_t texture_uniform_code_base;
      uint32_t size_info1;
      uint32_t size_info2;
      uint32_t varying_base;
      uint32_t texture_state_data_base;
      uint32_t uniform_state_data_base;
   } pds;

   struct {
      uint32_t word0;
      uint32_t word1;
   } region_clipping;

   struct {
      uint32_t a0;
      uint32_t m0;
      uint32_t a1;
      uint32_t m1;
      uint32_t a2;
      uint32_t m2;
   } viewports[PVR_MAX_VIEWPORTS];

   uint32_t viewport_count;

   uint32_t output_selects;

   uint32_t varying_word[2];

   uint32_t ppp_control;

   struct {
      uint32_t so0;
      uint32_t so1;
      uint32_t so2;
   } stream_out;
};

/* Represents a control stream related command that is deferred for execution in
 * a secondary command buffer.
 */
struct pvr_deferred_cs_command {
   enum pvr_deferred_cs_command_type type;
   union {
      struct {
         struct pvr_ppp_dbsc state;

         /* The deferred control stream with the VDM state words reserved for
          * the state update, and their offset in it: the stream's memory
          * moves as it grows.
          */
         struct pvr_csb *csb;
         uint32_t vdm_state_offset;
      } dbsc;

      struct {
         struct pvr_ppp_dbsc state;

         struct pvr_suballoc_bo *ppp_cs_bo;
         uint32_t patch_offset;
      } dbsc2;

      /* An ISP control word whose visibility register belongs to the occlusion
       * query that the primary command buffer has active, if any.
       */
      struct {
         uint32_t control;

         struct pvr_suballoc_bo *ppp_cs_bo;
         uint32_t patch_offset;
         uint32_t word_count;

         /* For a deferred control stream, the VDM state words that point at
          * the state update, which is copied with the control word set.
          */
         struct pvr_csb *csb;
         uint32_t vdm_state_offset;
      } ispctl;
   };
};

struct pvr_cmd_buffer_draw_state {
   uint32_t base_instance;
   uint32_t base_vertex;
   uint32_t draw_index;
   bool draw_indirect;
   bool draw_indexed;
};

struct pvr_push_constants {
   uint8_t data[PVR_MAX_PUSH_CONSTANTS_SIZE];
   unsigned bytes_updated;
   pvr_dev_addr_t dev_addr;
   bool dirty;
};

/* Spill or scratch memory: a block for each instance the USCs can hold, at
 * the instance's local address instance number. No two instances that run at
 * the same time have the same number, so the shaders of a command buffer share
 * one, with the largest block that any of them needed so far.
 */
struct pvr_instance_mem {
   struct pvr_suballoc_bo *bo;
   uint32_t block_size;
};

struct pvr_xfb_binding {
   pvr_dev_addr_t buffer_addr;
   pvr_dev_addr_t buffer_limit;
   pvr_dev_addr_t counter_buffer_addr;
   pvr_dev_addr_t last_counter_buffer_addr;
   VkDeviceSize buffer_size;
};

struct pvr_program_info {
   uint32_t temp_size;
   struct pvr_pds_upload pds_program;
};

struct pvr_cmd_buffer_xfb_state {
   /* Whether transform feedback is currently active for the cmd_buffer. */
   bool is_active;

   /* Cached output primitive vertex count used for active XFB programs. */
   uint32_t output_primitive_vertex_count;

   struct pvr_xfb_binding bindings[PVR_XFB_MAX_BUFFERS];

   uint32_t counter_buffer_count;

   /* XFB programs */
   struct pvr_program_info pds_streamout_program;
   struct pvr_program_info pds_init_program;
   struct pvr_program_info pds_end_program;
   struct pvr_program_info pds_draw_program;
   struct pvr_program_info pds_query_begin_program;
   struct pvr_program_info pds_query_end_program;

   /* The init program without counter buffers, which resumes the segment in
    * a later graphics sub command from the persistent temps that the suspend
    * program stored at the end of the last one, where it loads them from.
    */
   struct pvr_program_info pds_resume_program;
   pvr_dev_addr_t ptemps_addr[PVR_XFB_MAX_BUFFERS];
   /* Whether a graphics sub command ended inside the segment. */
   bool suspended;

   struct pvr_query_pool *pool;

   /* The active primitives generated query, if any (pdsc_xfb_pg.h). */
   struct {
      struct pvr_query_pool *pool;
      uint32_t query;
      /* Whether the count is set up in the current graphics sub command. */
      bool counting;
      /* The count program of each primitive type (by vertices, 1 to 3), once
       * uploaded in the command buffer.
       */
      struct pvr_program_info count_program[4];
   } pg;
};

struct pvr_cmd_buffer_state {
   /* Pipeline binding. */
   const struct pvr_graphics_pipeline *gfx_pipeline;

   /* The variant of the pipeline's fragment shader the draws use. */
   const struct pvr_fragment_shader_state *fs_state;
   const pco_data *fs_data;

   const struct pvr_compute_pipeline *compute_pipeline;

   struct pvr_render_pass_info render_pass_info;

   struct pvr_sub_cmd *current_sub_cmd;

   struct pvr_ppp_state ppp_state;

   struct ROGUE_TA_STATE_HEADER emit_header;

   /* Timestamps asked for in the current graphics sub command, written after
    * it: struct pvr_timestamp_write.
    */
   struct util_dynarray timestamps;

   struct pvr_vertex_binding vertex_bindings[PVR_MAX_VERTEX_INPUT_BINDINGS];

   struct {
      struct pvr_buffer *buffer;
      VkDeviceSize offset;
      VkIndexType type;
   } index_buffer_binding;

   /* Array size of barriers_needed is based on number of sync pipeline
    * stages.
    */
   uint32_t barriers_needed[PVR_NUM_SYNC_PIPELINE_STAGES];

   struct pvr_descriptor_state gfx_desc_state;
   struct pvr_descriptor_state compute_desc_state;

   struct pvr_push_constants push_consts[PVR_STAGE_ALLOCATION_COUNT];

   VkFormat depth_format;

   struct {
      bool compute_pipeline_binding : 1;
      bool compute_desc_dirty : 1;

      bool gfx_pipeline_binding : 1;
      bool gfx_desc_dirty : 1;

      bool vertex_bindings : 1;
      bool index_buffer_binding : 1;
      bool vertex_descriptors : 1;
      bool fragment_descriptors : 1;

      bool isp_userpass : 1;

      /* The draw uses the other variant of the pipeline's fragment shader. */
      bool fs_variant : 1;

      /* Some draw state needs to be tracked for changes between draw calls
       * i.e. if we get a draw with baseInstance=0, followed by a call with
       * baseInstance=1 that needs to cause us to select a different PDS
       * attrib program and update the BASE_INSTANCE PDS const. If only
       * baseInstance or the draw index changes then we just have to update
       * the data section.
       */
      bool draw_base_instance : 1;
      bool draw_variant : 1;

      bool vis_test;
   } dirty;

   struct pvr_cmd_buffer_draw_state draw_state;

   struct {
      uint32_t code_offset;
      const struct pvr_pds_info *info;
   } pds_shader;

   const struct pvr_query_pool *query_pool;
   struct pvr_cmd_buffer_xfb_state xfb_state;

   /* Query pool pointers indexed by query type */
   const struct pvr_query_pool *query_pools[PVR_QUERY_POOL_INDEX_COUNT];
   uint32_t query_pool_indices[PVR_QUERY_POOL_INDEX_COUNT];
   bool vis_test_enabled;
   uint32_t vis_reg;

   /* A secondary command buffer that may be executed while the primary has an
    * occlusion query active, and whether its visibility register is the one
    * of that query, set in vkCmdExecuteCommands().
    */
   bool vis_test_inherited;
   bool vis_reg_inherited;

   struct util_dynarray query_indices;

   uint32_t max_shared_regs;

   uint64_t cond_render_buffer_addr;
   bool cond_render_invert;

   /* Address of data segment for vertex attrib upload program. */
   uint32_t pds_vertex_attrib_offset;

   uint32_t pds_fragment_descriptor_data_offset;
   uint32_t pds_compute_descriptor_data_offset;

   /* Emulated tessellation. */
   struct {
      /* The parameter block of the draw being recorded. */
      pvr_dev_addr_t params;

      /* Whether the tessellation heap is reset in the command buffer yet. */
      bool heap_reset;
   } tess;

   struct pvr_instance_mem spill_mem;
   struct pvr_instance_mem scratch_mem;
};

/* Do not change this. This is the format used for the depth_bias_array
 * elements uploaded to the device.
 */
struct pvr_depth_bias_state {
   /* Saved information from pCreateInfo. */
   float constant_factor;
   float slope_factor;
   float clamp;
};

/* Do not change this. This is the format used for the scissor_array
 * elements uploaded to the device.
 */
struct pvr_scissor_words {
   /* Contains a packed IPF_SCISSOR_WORD_0. */
   uint32_t w0;
   /* Contains a packed IPF_SCISSOR_WORD_1. */
   uint32_t w1;
};

struct pvr_cmd_buffer {
   struct vk_command_buffer vk;

   struct pvr_device *device;

   /* Buffer usage flags */
   VkCommandBufferUsageFlags usage_flags;

   /* Array of struct pvr_depth_bias_state. */
   struct util_dynarray depth_bias_array;

   /* Array of struct pvr_scissor_words. */
   struct util_dynarray scissor_array;
   struct pvr_scissor_words scissor_words;

   struct pvr_cmd_buffer_state state;

   /* List of struct pvr_deferred_cs_command control stream related commands to
    * execute in secondary command buffer.
    */
   struct util_dynarray deferred_csb_commands;
   /* List of struct pvr_transfer_cmd used to emulate RTA clears on non RTA
    * capable cores.
    */
   struct list_head deferred_clears;

   /* List of pvr_bo structs associated with this cmd buffer. */
   struct list_head bo_list;

   /* Small uploads to the general and PDS heaps are carved out of a larger
    * sub-allocation of the heap at a time, which is on bo_list; the
    * sub-allocations handed out for them come from upload_views and are
    * never freed on their own.
    */
   struct {
      struct pvr_suballoc_bo *bo;
      uint32_t offset;
   } upload_streams[2];
   struct linear_ctx *upload_views;

   /* Render states of the dynamic renders recorded, a reference each. */
   struct util_dynarray render_states;

   /* Render infos of the dynamic renders recorded and of an inherited one:
    * the sub commands of a render share it, and it goes at the reset.
    */
   struct util_dynarray dynamic_render_infos;

   /* Multisampled images of the attachments that renders render to with more
    * samples than they have and keep in memory (struct pvr_msrtss_image),
    * freed at the reset.
    */
   struct util_dynarray msrtss_images;

   struct list_head sub_cmds;

   /* U-trace integration */
   struct u_trace trace;
};

VK_DEFINE_HANDLE_CASTS(pvr_cmd_buffer,
                       vk.base,
                       VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

/* This function is intended to be used when the error being set has been
 * returned from a function call, i.e. the error happened further down the
 * stack. `vk_command_buffer_set_error()` should be used at the point an error
 * occurs, i.e. VK_ERROR_* is being passed in.
 * This ensures we only ever get the error printed once.
 */
static inline VkResult
pvr_cmd_buffer_set_error_unwarned(struct pvr_cmd_buffer *cmd_buffer,
                                  VkResult error)
{
   assert(error != VK_SUCCESS);

   if (cmd_buffer->vk.record_result == VK_SUCCESS)
      cmd_buffer->vk.record_result = error;

   return error;
}

/* The views of a sub command are those of view_mask, or the layers of a
 * layered one.
 */
static inline uint32_t
pvr_sub_cmd_gfx_view_end(const struct pvr_sub_cmd_gfx *const sub_cmd)
{
   return sub_cmd->layered ? sub_cmd->layer_count
                           : util_last_bit(sub_cmd->view_mask);
}

static inline bool
pvr_sub_cmd_gfx_has_view(const struct pvr_sub_cmd_gfx *const sub_cmd,
                         uint32_t view_index)
{
   return sub_cmd->layered || (sub_cmd->view_mask & BITFIELD_BIT(view_index));
}

#define pvr_sub_cmd_gfx_foreach_view(sub_cmd, view_index)                     \
   for (uint32_t view_index = 0;                                              \
        view_index < pvr_sub_cmd_gfx_view_end(sub_cmd);                       \
        view_index++)                                                         \
      if (!pvr_sub_cmd_gfx_has_view(sub_cmd, view_index)) {                   \
      } else

/* A dynamic render of several layers without multiview renders each layer
 * as a view, all through one RT dataset (job.view_state.single_rt_dataset),
 * so the geometry of a part that suspends it cannot wait for the fragment
 * jobs of the part that resumes it in another command buffer: the views'
 * primitives would collect in the one dataset. Each such part runs its
 * fragment jobs and stores the attachments, and the part that resumes the
 * render loads them.
 */
static inline bool
pvr_render_ends_at_suspend(const struct pvr_render_state *rstate)
{
   return rstate->layers > 1;
}

static inline bool pvr_sub_cmd_gfx_requires_split_submit(
   const struct pvr_sub_cmd_gfx *const sub_cmd)
{
   return sub_cmd->job.run_frag && sub_cmd->rstate->layers > 1;
}

VkResult
pvr_cmd_buffer_insert_mid_frag_barrier_event(struct pvr_cmd_buffer *cmd_buffer,
                                             uint32_t src_stage_mask,
                                             uint32_t dst_stage_mask,
                                             bool through_attachments);

#define PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer)                  \
   do {                                                                      \
      struct pvr_cmd_buffer *const _cmd_buffer = (cmd_buffer);               \
      const VkResult _record_result =                                        \
         vk_command_buffer_get_record_result(&_cmd_buffer->vk);              \
                                                                             \
      if (_cmd_buffer->vk.state != MESA_VK_COMMAND_BUFFER_STATE_RECORDING) { \
         vk_errorf(_cmd_buffer,                                              \
                   VK_ERROR_OUT_OF_DEVICE_MEMORY,                            \
                   "Command buffer is not in recording state");              \
         return;                                                             \
      } else if (_record_result < VK_SUCCESS) {                              \
         vk_errorf(_cmd_buffer,                                              \
                   _record_result,                                           \
                   "Skipping function as command buffer has "                \
                   "previous build error");                                  \
         return;                                                             \
      }                                                                      \
   } while (0)

static inline
struct pvr_descriptor_state *
pvr_get_descriptors_state(struct pvr_cmd_buffer *cmd_buffer,
                         VkPipelineBindPoint bind_point)
{
   if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE)
      return &cmd_buffer->state.compute_desc_state;
   return &cmd_buffer->state.gfx_desc_state;
}

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(cmd_buffer_add_transfer_cmd)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_transfer_cmd *transfer_cmd);

#   define pvr_arch_cmd_buffer_add_transfer_cmd \
      PVR_PER_ARCH(cmd_buffer_add_transfer_cmd)

VkResult PVR_PER_ARCH(cmd_buffer_alloc_mem)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_winsys_heap *heap,
   uint64_t size,
   struct pvr_suballoc_bo **const pvr_bo_out);

#   define pvr_arch_cmd_buffer_alloc_mem PVR_PER_ARCH(cmd_buffer_alloc_mem)

VkResult PVR_PER_ARCH(cmd_buffer_upload_general)(
   struct pvr_cmd_buffer *const cmd_buffer,
   const void *const data,
   const size_t size,
   struct pvr_suballoc_bo **const pvr_bo_out);

#   define pvr_arch_cmd_buffer_upload_general \
      PVR_PER_ARCH(cmd_buffer_upload_general)

VkResult PVR_PER_ARCH(cmd_buffer_get_instance_mem)(
   struct pvr_cmd_buffer *const cmd_buffer,
   struct pvr_instance_mem *const mem,
   uint32_t block_size);

#   define pvr_arch_cmd_buffer_get_instance_mem \
      PVR_PER_ARCH(cmd_buffer_get_instance_mem)

VkResult PVR_PER_ARCH(cmd_buffer_upload_pds)(
   struct pvr_cmd_buffer *const cmd_buffer,
   const uint32_t *data,
   uint32_t data_size_dwords,
   uint32_t data_alignment,
   const uint32_t *code,
   uint32_t code_size_dwords,
   uint32_t code_alignment,
   uint64_t min_alignment,
   struct pvr_pds_upload *const pds_upload_out);

#   define pvr_arch_cmd_buffer_upload_pds PVR_PER_ARCH(cmd_buffer_upload_pds)

VkResult PVR_PER_ARCH(eot_cache_init)(struct pvr_device *device);

#   define pvr_arch_eot_cache_init PVR_PER_ARCH(eot_cache_init)

void PVR_PER_ARCH(eot_cache_finish)(struct pvr_device *device);

#   define pvr_arch_eot_cache_finish PVR_PER_ARCH(eot_cache_finish)

VkResult
   PVR_PER_ARCH(cmd_buffer_start_sub_cmd)(struct pvr_cmd_buffer *cmd_buffer,
                                          enum pvr_sub_cmd_type type);

#   define pvr_arch_cmd_buffer_start_sub_cmd \
      PVR_PER_ARCH(cmd_buffer_start_sub_cmd)

VkResult
   PVR_PER_ARCH(cmd_buffer_end_sub_cmd)(struct pvr_cmd_buffer *cmd_buffer);

VkResult PVR_PER_ARCH(cmd_buffer_set_layered)(struct pvr_cmd_buffer *cmd_buffer,
                                              bool layer_per_view);

#   define pvr_arch_cmd_buffer_set_layered PVR_PER_ARCH(cmd_buffer_set_layered)

#   define pvr_arch_cmd_buffer_end_sub_cmd PVR_PER_ARCH(cmd_buffer_end_sub_cmd)

void PVR_PER_ARCH(compute_generate_fence)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   bool deallocate_shareds);

#   define pvr_arch_compute_generate_fence PVR_PER_ARCH(compute_generate_fence)

void PVR_PER_ARCH(compute_update_shared_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline);

#   define pvr_arch_compute_update_shared_private \
      PVR_PER_ARCH(compute_update_shared_private)

void PVR_PER_ARCH(compute_update_kernel_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline,
   const uint32_t global_workgroup_size[static const PVR_WORKGROUP_DIMENSIONS]);

#   define pvr_arch_compute_update_kernel_private \
      PVR_PER_ARCH(compute_update_kernel_private)

VkResult
   PVR_PER_ARCH(add_query_program)(struct pvr_cmd_buffer *cmd_buffer,
                                   const struct pvr_query_info *query_info);

#   define pvr_arch_add_query_program PVR_PER_ARCH(add_query_program)

void PVR_PER_ARCH(reset_graphics_dirty_state)(
   struct pvr_cmd_buffer *const cmd_buffer,
   bool start_geom);

#   define pvr_arch_reset_graphics_dirty_state \
      PVR_PER_ARCH(reset_graphics_dirty_state)

void PVR_PER_ARCH(calculate_vertex_cam_size)(
   const struct pvr_device_info *dev_info,
   const uint32_t vs_output_size,
   const bool raster_enable,
   uint32_t *const cam_size_out,
   uint32_t *const vs_max_instances_out);

#   define pvr_arch_cmd_buffer_end_sub_cmd PVR_PER_ARCH(cmd_buffer_end_sub_cmd)

void PVR_PER_ARCH(compute_generate_fence)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   bool deallocate_shareds);

#   define pvr_arch_compute_generate_fence PVR_PER_ARCH(compute_generate_fence)

void PVR_PER_ARCH(compute_update_shared_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline);

#   define pvr_arch_compute_update_shared_private \
      PVR_PER_ARCH(compute_update_shared_private)

void PVR_PER_ARCH(compute_update_kernel_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline,
   const uint32_t global_workgroup_size[static const PVR_WORKGROUP_DIMENSIONS]);

#   define pvr_arch_compute_update_kernel_private \
      PVR_PER_ARCH(compute_update_kernel_private)

VkResult
   PVR_PER_ARCH(add_query_program)(struct pvr_cmd_buffer *cmd_buffer,
                                   const struct pvr_query_info *query_info);

#   define pvr_arch_add_query_program PVR_PER_ARCH(add_query_program)

void PVR_PER_ARCH(reset_graphics_dirty_state)(
   struct pvr_cmd_buffer *const cmd_buffer,
   bool start_geom);

#   define pvr_arch_reset_graphics_dirty_state \
      PVR_PER_ARCH(reset_graphics_dirty_state)

void PVR_PER_ARCH(calculate_vertex_cam_size)(
   const struct pvr_device_info *dev_info,
   const uint32_t vs_output_size,
   const bool raster_enable,
   uint32_t *const cam_size_out,
   uint32_t *const vs_max_instances_out);

#   define pvr_arch_calculate_vertex_cam_size \
      PVR_PER_ARCH(calculate_vertex_cam_size)

const struct pvr_renderpass_hwsetup_subpass *
   PVR_PER_ARCH(get_hw_subpass)(const struct pvr_render_pass *pass,
                                const uint32_t subpass);

#   define pvr_arch_get_hw_subpass PVR_PER_ARCH(get_hw_subpass)

struct pvr_renderpass_hwsetup_render *PVR_PER_ARCH(pass_info_get_hw_render)(
   const struct pvr_render_pass_info *render_pass_info,
   uint32_t idx);

#   define pvr_arch_pass_info_get_hw_render \
      PVR_PER_ARCH(pass_info_get_hw_render)

void PVR_PER_ARCH(set_xfb_main_program_ppp_state)(
   struct pvr_cmd_buffer *cmd_buffer);

#   define pvr_arch_set_xfb_main_program_ppp_state \
      PVR_PER_ARCH(set_xfb_main_program_ppp_state)

VkResult PVR_PER_ARCH(emit_xfb_sync_state)(
   struct pvr_cmd_buffer *const cmd_buffer,
   const struct pvr_program_info *pds_program_info);

#   define pvr_arch_emit_xfb_sync_state PVR_PER_ARCH(emit_xfb_sync_state)

VkResult PVR_PER_ARCH(validate_xfb_state)(struct pvr_cmd_buffer *cmd_buffer);

VkPrimitiveTopology PVR_PER_ARCH(cmd_buffer_raster_topology)(
   const struct pvr_cmd_buffer *cmd_buffer);
#   define pvr_arch_cmd_buffer_raster_topology \
      PVR_PER_ARCH(cmd_buffer_raster_topology)

#   define pvr_arch_validate_xfb_state PVR_PER_ARCH(validate_xfb_state)

#endif /* PVR_PER_ARCH */

#endif /* PVR_CMD_BUFFER_H */
