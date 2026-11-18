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

#ifndef PVR_PIPELINE_H
#define PVR_PIPELINE_H

#include "vk_object.h"
#include "vk_graphics_state.h"

#include "pvr_common.h"
#include "pvr_csb.h"
#include "pvr_pds.h"
#include "util/shader_stats.h"

struct pvr_suballoc_bo;

struct pvr_pipeline_stage_state {
   uint32_t pds_temps_count;
};

struct pvr_compute_shader_state {
   /* Pointer to a buffer object that contains the shader binary. */
   struct pvr_suballoc_bo *shader_bo;
};

struct pvr_pds_attrib_program {
   struct pvr_pds_info info;
   /* The uploaded PDS program stored here only contains the code segment,
    * meaning the data size will be 0, unlike the data size stored in the
    * 'info' member above.
    */
   struct pvr_pds_upload program;
};

struct pvr_stage_allocation_descriptor_state {
   struct pvr_pds_upload pds_code;
   /* Since we upload the code segment separately from the data segment
    * pds_code->data_size might be 0 whilst
    * pds_info->data_size_in_dwords might be >0 in the case of this struct
    * referring to the code upload.
    */
   struct pvr_pds_info pds_info;

   /* Already setup compile time static consts. */
   struct pvr_suballoc_bo *static_consts;

   /* Where the geometry shader's follow the vertex shader's. */
   uint32_t gs_static_consts_offset;
};

struct pvr_vertex_shader_state {
   /* Pointer to a buffer object that contains the shader binary. */
   struct pvr_suballoc_bo *shader_bo;

   struct pvr_pds_attrib_program
      pds_attrib_programs[PVR_PDS_VERTEX_ATTRIB_PROGRAM_COUNT];

   struct pvr_pipeline_stage_state stage_state;
   /* FIXME: Move this into stage_state? */
   struct pvr_stage_allocation_descriptor_state descriptor_state;
};

struct pvr_geometry_shader_state {
   /* Pointer to a buffer object that contains the shader binary. */
   struct pvr_suballoc_bo *shader_bo;

   /* Runs for each instance; puts the input vertices' offsets in the common
    * store into the unified store and issues the task.
    */
   struct pvr_pds_upload pds_program;
   uint32_t pds_temps_count;
};

struct pvr_fragment_shader_state {
   /* Pointer to a buffer object that contains the shader binary. */
   struct pvr_suballoc_bo *shader_bo;

   struct pvr_pipeline_stage_state stage_state;
   /* FIXME: Move this into stage_state? */
   struct pvr_stage_allocation_descriptor_state descriptor_state;
   enum ROGUE_TA_PASSTYPE pass_type;

   struct pvr_pds_coeff_loading_program pds_coeff_program;
   uint32_t *pds_coeff_program_buffer;

   struct pvr_pds_kickusc_program pds_fragment_program;
   uint32_t *pds_fragment_program_buffer;

   /* The programs that draws use, picked by their dynamic state: the fragment
    * program by whether the draw is multisampled, and the coefficient
    * loading program by the shade model of its flat iterators (vertex 0, 1 or
    * 2) and whether depth bias is on. Uploads for values a program does not
    * depend on are left empty.
    */
   struct pvr_pds_upload pds_fragment_uploads[2];
   struct pvr_pds_upload pds_coeff_uploads[3][2];

   bool is_passthrough;
};

/* The dynamic state a draw needs for the plain fragment shader. */
enum pvr_fs_plain_check {
   /* Colour writes on for every output of the shader. */
   PVR_FS_PLAIN_CHECK_CWE = BITFIELD_BIT(0),
   /* Alpha to coverage off. */
   PVR_FS_PLAIN_CHECK_A2C = BITFIELD_BIT(1),
   /* Sample 0 in the sample mask. */
   PVR_FS_PLAIN_CHECK_SAMPLE_MASK = BITFIELD_BIT(2),
   /* One sample. */
   PVR_FS_PLAIN_CHECK_SAMPLES = BITFIELD_BIT(3),
   /* Depth clipping on and depth clamping off. */
   PVR_FS_PLAIN_CHECK_DEPTH_CLAMP = BITFIELD_BIT(4),
};

struct pvr_xfb_varying {
   uint32_t register_start;
   uint32_t register_count;
   uint32_t xfb_buffer;
   uint32_t xfb_offset;
   uint32_t xfb_stride;
};

struct pvr_xfb_shader_state {
   uint32_t varying_count;
   struct pvr_xfb_varying *varyings;
   uint32_t buffer_strides[PVR_XFB_MAX_BUFFERS];

   uint32_t buffer_group_count;
   uint32_t group_varying_count[PVR_XFB_MAX_BUFFERS];

   struct pvr_suballoc_bo *counter_buffer_offsets;

   struct pvr_suballoc_bo *indirect_byte_count;
};

struct pvr_pipeline {
   struct vk_object_base base;
   enum pvr_pipeline_type type;
   struct vk_pipeline_layout *layout;
   VkPipelineCreateFlags2KHR pipeline_flags;
};

struct pvr_compute_pipeline {
   struct pvr_pipeline base;

   pco_data cs_data;

   struct pvr_compute_shader_state shader_state;
   struct pvr_stage_allocation_descriptor_state descriptor_state;

   /* Debug Info */
   struct pvr_stats *cs_stats;
   const char *cs_nir_str;
};

/* The parameter block of emulated tessellation, which the PDS loads into the
 * first shared registers of the shaders that read it: the vertex and
 * tessellation control shaders, run as compute shaders, and the tessellation
 * evaluation shader, run as the vertex shader.
 */
struct pvr_poly_params {
   uint64_t vertex_params; /* struct poly_vertex_params */
   uint64_t tess_params; /* struct poly_tess_params */
   uint64_t vertex_buffers; /* struct pvr_tess_vertex_buffer[] */
   uint32_t first_vertex;
   uint32_t base_instance;
   uint32_t draw_id;
   uint32_t pad;
};

/* A vertex buffer binding as the vertex shader of emulated tessellation reads
 * it, which loads its attributes itself.
 */
struct pvr_tess_vertex_buffer {
   uint64_t addr;
   uint32_t stride;
   uint32_t size;
};

#define PVR_POLY_PARAMS_DWORDS (sizeof(struct pvr_poly_params) / 4)

/* What draws with emulated tessellation need of the pipeline's tessellation
 * shaders, merged from both.
 */
struct pvr_tess_info {
   enum tess_primitive_mode mode;
   enum gl_tess_spacing spacing;
   bool ccw;
   bool points;

   /* The tessellation control shader's output patch, and how many patches
    * a work group of it runs.
    */
   uint32_t tcs_output_patch_size;
   uint32_t tcs_nr_patch_outputs;
   uint64_t tcs_per_vertex_outputs;
   uint32_t tcs_output_stride;
   uint32_t tcs_patches_per_group;

   /* The outputs the vertex shader writes for the tessellation control
    * shader, and the vertex buffer bindings it reads.
    */
   uint64_t vs_outputs;
   uint32_t vertex_bindings;
};

struct pvr_graphics_pipeline {
   struct pvr_pipeline base;

   struct vk_dynamic_graphics_state dynamic_state;

   /* Derived and other state */
   size_t stage_indices[MESA_SHADER_STAGES];

   pco_data vs_data;
   pco_data gs_data;
   pco_data fs_data;

   bool has_gs;

   /* With tessellation, vs_data is the tessellation evaluation shader's, which
    * runs as the vertex shader; the vertex and tessellation control shaders
    * run as compute shaders before the render.
    */
   bool has_tess;
   struct pvr_tess_info tess;
   struct pvr_compute_pipeline tess_vs;
   struct pvr_compute_pipeline tess_tcs;

   /* Where colour write enables or coverage are dynamic state, the fragment
    * shader is also compiled for all colour writes on and coverage that alpha
    * to coverage and the sample mask leave whole, which can be opaque; draws
    * whose state allows it use that one.
    */
   bool has_fs_plain;
   uint32_t fs_plain_checks;
   uint8_t fs_plain_cwe_mask;
   pco_data fs_plain_data;

   /* Once a sampler with a border address mode exists, the fragment shader is
    * also compiled to mix in the border colour of compressed images, for
    * draws whose descriptor sets pair a compressed image with such a sampler.
    */
   bool has_fs_border;
   pco_data fs_border_data;

   struct {
      struct pvr_vertex_shader_state vertex;
      struct pvr_geometry_shader_state geometry;
      struct pvr_fragment_shader_state fragment;
      struct pvr_fragment_shader_state fragment_plain;
      struct pvr_fragment_shader_state fragment_border;
      struct pvr_xfb_shader_state xfb_shader_state;
   } shader_state;

   /* Debug Info */
   struct pvr_stats *vs_stats;
   struct pvr_stats *gs_stats;
   struct pvr_stats *fs_stats;

   const char *vs_nir_str;
   const char *gs_nir_str;
   const char *fs_nir_str;
};

struct pvr_private_compute_pipeline {
   /* Used by pvr_compute_update_kernel_private(). */
   uint32_t pds_code_offset;
   uint32_t pds_data_offset;
   uint32_t pds_data_size_dw;
   uint32_t pds_temps_used;
   uint32_t coeff_regs_count;
   uint32_t unified_store_regs_count;
   VkExtent3D workgroup_size;
   /* The work group counts in memory for an indirect dispatch, or none. */
   pvr_dev_addr_t indirect_addr;

   /* Used by pvr_compute_update_shared_private(). */
   uint32_t pds_shared_update_code_offset;
   uint32_t pds_shared_update_data_offset;
   uint32_t pds_shared_update_data_size_dw;

   /* Used by both pvr_compute_update_{kernel,shared}_private(). */
   uint32_t const_shared_regs_count;

   pvr_dev_addr_t const_buffer_addr;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_pipeline,
                               base,
                               VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)

static inline struct pvr_compute_pipeline *
to_pvr_compute_pipeline(struct pvr_pipeline *pipeline)
{
   assert(pipeline->type == PVR_PIPELINE_TYPE_COMPUTE);
   return container_of(pipeline, struct pvr_compute_pipeline, base);
}

static inline struct pvr_graphics_pipeline *
to_pvr_graphics_pipeline(struct pvr_pipeline *pipeline)
{
   assert(pipeline->type == PVR_PIPELINE_TYPE_GRAPHICS);
   return container_of(pipeline, struct pvr_graphics_pipeline, base);
}

static enum pvr_pipeline_stage_bits
pvr_stage_mask(VkPipelineStageFlags2 stage_mask)
{
   enum pvr_pipeline_stage_bits stages = 0;

   if (stage_mask & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
      return PVR_PIPELINE_STAGE_ALL_BITS;

   if (stage_mask & (VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT))
      stages |= PVR_PIPELINE_STAGE_ALL_GRAPHICS_BITS;

   if (stage_mask & (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                     VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
                     VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT)) {
      stages |= PVR_PIPELINE_STAGE_GEOM_BIT;
   }

   if (stage_mask & (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)) {
      stages |= PVR_PIPELINE_STAGE_FRAG_BIT;
   }

   if (stage_mask & (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)) {
      stages |= PVR_PIPELINE_STAGE_COMPUTE_BIT;
   }

   if (stage_mask & (VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                     VK_PIPELINE_STAGE_2_COPY_BIT |
                     VK_PIPELINE_STAGE_2_BLIT_BIT |
                     VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                     VK_PIPELINE_STAGE_2_CLEAR_BIT))
      stages |= PVR_PIPELINE_STAGE_TRANSFER_BIT;

   if (stage_mask & (VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT))
      stages |= PVR_PIPELINE_STAGE_QUERY_BIT;

   return stages;
}

static inline enum pvr_pipeline_stage_bits
pvr_stage_mask_src(VkPipelineStageFlags2 stage_mask)
{
   /* If the source is bottom of pipe, all stages will need to be waited for. */
   if (stage_mask & VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)
      return PVR_PIPELINE_STAGE_ALL_BITS;

   return pvr_stage_mask(stage_mask);
}

static inline enum pvr_pipeline_stage_bits
pvr_stage_mask_dst(VkPipelineStageFlags2 stage_mask)
{
   /* If the destination is top of pipe, all stages should be blocked by prior
    * commands.
    */
   if (stage_mask & VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)
      return PVR_PIPELINE_STAGE_ALL_BITS;

   return pvr_stage_mask(stage_mask);
}

#endif /* PVR_PIPELINE_H */
