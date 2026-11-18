/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_DATA_H
#define PCO_DATA_H

/**
 * \file pco_data.h
 *
 * \brief PCO shader-specific data/compiler-driver interface.
 */

#include "common/pvr_limits.h"
#include "compiler/shader_enums.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_xfb_info.h"
#include "util/format/u_format.h"

#include <stdbool.h>

#define PCO_POINT_SAMPLER 0xffff
#define PCO_IA_SAMPLER 0xfffe

/* The point samplers: the first takes the LOD it is given, the second clamps
 * the LOD to 0.
 */
#define PCO_POINT_SAMPLER_LOD0 1
#define PCO_POINT_SAMPLER_COUNT 2

/* Compiler-specific forward-declarations. */
typedef struct _pco_shader pco_shader;

/** Generic range struct. */
typedef struct _pco_range {
   unsigned start;
   unsigned count;
   union {
      unsigned stride;
      unsigned offset;
   };
} pco_range;

/** PCO vertex shader-specific data. */
typedef struct _pco_vs_data {
   /** Attributes/input mappings. */
   pco_range attribs[VERT_ATTRIB_MAX];

   enum pipe_format attrib_formats[VERT_ATTRIB_MAX];

   /** Varyings/output mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   unsigned clip_count;
   unsigned cull_count;

   nir_xfb_info *xfb_info;

   unsigned f32_smooth; /** Number of F32 linear varyings. */
   unsigned f32_flat; /** Number of F32 flat varyings. */
   unsigned f32_npc; /** Number of F32 NPC varyings. */

   unsigned f16_smooth; /** Number of F16 linear varyings. */
   unsigned f16_flat; /** Number of F16 flat varyings. */
   unsigned f16_npc; /** Number of F16 NPC varyings. */

   unsigned vtxouts; /** How many vertex outputs are written to. */

   /** gl_Layer written, the layered render being one render per layer. */
   bool layer_per_view;
   /** Whether the outputs go to the common store, for a geometry shader. */
   bool to_gs;

   /** Whether the rasterizer draws the vertices as points, the only primitive
    * that takes its size from the vertex.
    */
   bool points;
} pco_vs_data;

enum pco_front_face_op {
   PCO_FRONT_FACE_OP_NOP,
   PCO_FRONT_FACE_OP_SWAP,
   PCO_FRONT_FACE_OP_TRUE,
};

/** PCO fragment shader-specific data. */
typedef struct _pco_fs_data {
   /** Varyings/input mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   /** Results/output mappings. */
   pco_range outputs[FRAG_RESULT_MAX];

   /** If outputs are to be placed in tile buffers. */
   uint8_t output_tile_buffers;

   /** Fragment output formats. */
   enum pipe_format output_formats[FRAG_RESULT_MAX];

   /** On-chip input attachment mappings. */
   pco_range ias_onchip[8];

   /** On-chip input attachment formats. */
   enum pipe_format ia_formats[8];

   uint8_t ia_tile_buffers;
   uint8_t ia_has_stencil;

   /** Whether input attachments are read locally, from the attachments the
    * render writes (dynamic rendering): on-chip reads are then in order.
    */
   bool local_read;

   unsigned num_tile_buffers;

   pco_range meta;

   /** Whether the shader gives the depth, as gl_FragCoord.z where it writes
    *  none, clamped to the range in depth_clamp_range: the viewport's depth
    *  range in draws with depth clamping, else [0, 1].
    */
   bool depth_clamp;
   pco_range depth_clamp_range;

   gl_frag_result z_replicate;

   /* Blend options. */
   nir_lower_blend_options blend_opts;
   pco_range blend_consts;
   uint8_t blend_consts_needed;

   /** Samples a pixel of every draw of the shader, or 0 where draws set it. */
   uint16_t rasterization_samples;

   pco_range tile_buffers;

   pco_range sample_locations;

   gl_varying_slot view_index_slot;

   struct {
      bool w; /** Whether the shader uses pos.w. */
      bool z; /** Whether the shader uses pos.z */
      bool pntc; /** Whether the shader uses point coord. */
      bool phase_change; /** Whether the shader does a phase change. */
      bool fbfetch; /** Whether the shader fetches from the framebuffer. */
      bool ia_onchip; /** Whether the shader reads input attachments on chip. */
      bool depth_feedback;
      bool discard;
      bool sample_shading;
      bool blend_sample_shading; /** Whether only blending, which reads the
                                  *  pixel's outputs, asks for sample shading.
                                  */
      bool per_sample; /** Whether multisampled draws run the shader once per
                        *  sample: for sample shading or the sample check.
                        */
      bool sample_locations;
      bool alpha_to_coverage;
      bool olchk_skip;
      bool unwritten_outputs; /** Whether the shader leaves an output with a
                               *  format unwritten.
                               */
   } uses;

   struct {
      bool color_write_enable;
      /** Whether the shader applies alpha to coverage and the sample mask
       * from the metadata; off when they cannot change the coverage.
       */
      bool coverage;
      /** Whether the shader applies alpha to one from the metadata; off
       * when no draw can have it on.
       */
      bool alpha_to_one;
   } meta_present;
} pco_fs_data;

/** PCO geometry shader-specific data. */
typedef struct _pco_gs_data {
   /** Outputs, laid out as a vertex shader's; attribs unused. */
   pco_vs_data vs;

   /** Inputs: the vertex shader's outputs, in the common store. */
   pco_range inputs[VARYING_SLOT_MAX];
   unsigned input_size; /** Dwords of one input vertex. */

   unsigned vertices_in; /** Vertices of an input primitive. */
   unsigned max_vertices; /** Most vertices one invocation emits. */
   unsigned invocations;
   enum mesa_prim output_primitive;

   /** The output of an invocation is emitted by this many hardware
    * invocations, a part each.
    */
   unsigned parts;
   unsigned part_vertices; /** Most vertices of one part. */

   /** Whether instances of a task may emit or cut where others do not; the
    * output of such tasks of more than one instance was lost.
    */
   bool divergent_emits;
} pco_gs_data;

/** Vertex input registers of a geometry shader: the invocation ID, the
 * primitive ID, then each input vertex's offset in the common store.
 */
#define PCO_GS_VTXIN_INVOCATION_ID 0
#define PCO_GS_VTXIN_PRIMITIVE_ID 1
#define PCO_GS_VTXIN_VERTEX_OFFSETS 2

/** PCO compute shader-specific data. */
typedef struct _pco_cs_data {
   unsigned workgroup_size[3]; /** Workgroup size. */

   pco_range shmem;
   /** Barrier counters, in dwords from the start of the shared memory. */
   pco_range barrier_counters;
   bool global_shmem;
   bool force_global_shmem; /** Set by the driver to have it in global memory. */
} pco_cs_data;

/** PCO image descriptor metadata. */
enum pco_image_meta {
   PCO_IMAGE_META_LAYER_SIZE,
   PCO_IMAGE_META_BUFFER_ELEMS,
   PCO_IMAGE_META_Z_SLICE,
   PCO_IMAGE_META_PCK_INFO,

   /* What a size query of a sampled image gives at its view's base level:
    * width, height (1 for 1D views) and depth for 3D views or layers for
    * arrays (cubes for cube arrays); and its level count. Zero in null
    * descriptors.
    */
   PCO_IMAGE_META_SIZE_X,
   PCO_IMAGE_META_SIZE_Y,
   PCO_IMAGE_META_SIZE_Z,
   PCO_IMAGE_META_LEVELS,

   PCO_IMAGE_META_COUNT,

   /* Buffer views have no layers; this holds the texels between the address
    * of their texture state and their start.
    */
   PCO_IMAGE_META_BUFFER_OFFSET = PCO_IMAGE_META_LAYER_SIZE,
};

/* The slice of null image descriptors, which no image view has. */
#define PCO_IMAGE_META_Z_SLICE_NULL UINT32_MAX

/* In PCO_SAMPLER_META_FBC_BORDER: the sample keeps its border modes, and the
 * colour is added to the part of the filter's footprint outside the image.
 */
#define PCO_SAMPLER_FBC_BORDER_ADD (1u << 31)

/** PCO sampler descriptor metadata. */
enum pco_sampler_meta {
   PCO_SAMPLER_META_COMPARE_OP,
   /* Of a combined image sampler of a compressed image, the bits of the
    * sampler words' second dword that the driver cleared to clamp its border
    * address modes to the edge (bit 2 of each mode). With
    * PCO_SAMPLER_FBC_BORDER_ADD, the border mode bits of an image whose border
    * colour the border table holds only roughly, which the driver left set.
    */
   PCO_SAMPLER_META_FBC_BORDER,
   /* Of the same, the border colour as the image view reads it, in half
    * floats: red and green, then blue and alpha. With
    * PCO_SAMPLER_FBC_BORDER_ADD, that colour less the one the view reads from
    * the table.
    */
   PCO_SAMPLER_META_FBC_BORDER_RG,
   PCO_SAMPLER_META_FBC_BORDER_BA,

   PCO_SAMPLER_META_COUNT,
};

/** PCO descriptor binding data. */
typedef struct _pco_binding_data {
   pco_range range; /** Descriptor location range. */
   bool used; /** Whether the descriptor binding is used by the shader. */

   /** Whether the descriptor binding is a combined image sampler. */
   bool is_img_smp;

   /** Whether the descriptor binding holds image descriptors, null ones of
    * which have PCO_IMAGE_META_Z_SLICE_NULL as their slice.
    */
   bool is_image;

   /** Whether the descriptor binding is an inline uniform block. */
   bool is_inline_ubo;
} pco_binding_data;

/** PCO descriptor set data. */
typedef struct _pco_descriptor_set_data {
   pco_range range; /** Descriptor location range. */
   pco_range dynamic_range; /** Dynamic descriptor location range. */

   unsigned binding_count; /** Number of bindings. */
   pco_binding_data *bindings; /** Descriptor set bindings. */

   bool used; /** Whether the descriptor set is used by the shader. */
} pco_descriptor_set_data;

/** PCO push constant data. */
typedef struct _pco_push_const_data {
   pco_range range; /** Push constant range. */

   unsigned used;
} pco_push_const_data;

/** Most uniform buffer ranges loaded into shared registers. */
#define PCO_MAX_UBO_RANGES 4

/** Most dwords of uniform buffer ranges loaded into shared registers. */
#define PCO_MAX_UBO_RANGE_DWORDS 128

/** Most dwords of shader constant data loaded into shared registers. */
#define PCO_MAX_CONST_DATA_DWORDS 128

/* The shared registers of constant data in memory: its 64-bit address. */
#define PCO_CONST_DATA_IN_MEMORY_DWORDS 2

/** PCO uniform buffer range loaded into shared registers. */
typedef struct _pco_ubo_range {
   unsigned desc_set;
   unsigned binding;
   unsigned elem; /** Array element. */
   unsigned offset; /** Offset in dwords into the buffer view. */

   /** Shared registers the range is loaded into; its count is in dwords. */
   pco_range range;
} pco_ubo_range;

/** PCO common data. */
typedef struct _pco_common_data {
   /** System value mappings. */
   pco_range sys_vals[SYSTEM_VALUE_MAX];

   /** Descriptor set data. */
   pco_descriptor_set_data desc_sets[PVR_MAX_DESCRIPTOR_SETS];

   /** Push constant data. */
   pco_push_const_data push_consts;

   /** Uniform buffer ranges loaded into shared registers. */
   unsigned ubo_range_count;
   pco_ubo_range ubo_ranges[PCO_MAX_UBO_RANGES];

   /** Shared registers the shader's constant data is loaded into. */
   pco_range const_data;
   /** The constant data is in memory, those shared registers hold its
    * address (PCO_CONST_DATA_IN_MEMORY_DWORDS); the rest of the buffer that
    * they are loaded from holds the data, at that address.
    */
   bool const_data_in_memory;

   pco_range point_sampler;
   pco_range ia_sampler;

   /** Shared registers that the preamble stores its results in. */
   pco_range preamble;

   /** Shared registers holding the parameter block of emulated tessellation. */
   pco_range poly_params;

   /**
    * Mesa stage bit of the shader the application gave, where that runs in
    * another stage (the shaders of emulated tessellation: the vertex and
    * tessellation control shaders as compute shaders, the tessellation
    * evaluation shader as the vertex shader); 0 otherwise.
    */
   unsigned api_stage_bit;

   unsigned temps; /** Number of allocated temp registers. */
   unsigned preamble_temps; /** Number of temp registers of the preamble. */
   unsigned vtxins; /** Number of allocated vertex input registers. */
   unsigned interns; /** Number of allocated internal registers. */

   unsigned spilled_temps;
   pco_range spill_info; /* addr_lo, addr_hi, block_size */

   unsigned scratch;
   pco_range scratch_info; /* addr_lo, addr_hi, block_size */

   unsigned coeffs; /** Number of allocated coefficient registers. */
   unsigned shareds; /** Number of allocated shared registers. */

   unsigned entry_offset; /** Offset of the shader entrypoint. */
   unsigned preamble_offset; /** Offset of the shader preamble. */

   struct {
      bool atomics; /** Whether the shader uses atomics. */
      bool barriers; /** Whether the shader uses barriers. */
      bool side_effects; /** Whether the shader has side effects. */
      bool empty; /** Whether the shader is empty. */
      bool point_sampler; /** Whether the shader uses a point sampler. */
      bool ia_sampler; /** Does the shader use an input attachment sampler? */
      bool usclib; /** Does the shader use usclib functions? */
      bool smp_reads; /** Does the shader read through the TPU? */
      bool preamble; /** Does the shader have a preamble shader? */
   } uses;

   bool robust_buffer_access;
   bool robust_image_access;
   bool robust_image_access2; /** Loads out of bounds read the format's zeros. */
   bool null_descriptor;
   bool image_2d_view_of_3d;
   bool sampler_2d_view_of_3d;

   /* Whether samples of compressed images in border address modes mix in the
    * border colour (the fragment shader variant for draws that need it).
    */
   bool fbc_border;
   bool image_sliced_view_of_3d;
   bool multiview;
} pco_common_data;

/** PCO shader data. */
typedef struct _pco_data {
   union {
      pco_vs_data vs;
      pco_gs_data gs;
      pco_fs_data fs;
      pco_cs_data cs;
   };

   pco_common_data common;
} pco_data;

/** PCO precompiled shader data. */
typedef struct PACKED _pco_precomp_data {
   uint8_t temps;
   uint8_t vtxins;

   uint16_t coeffs : 12;
   uint16_t shareds : 12;

   uint16_t size_dwords;

   uint8_t pad[1];

   uint32_t scratch; /** Scratch memory per instance in bytes. */
   uint32_t spill; /** Spill memory per instance in bytes. */

   uint32_t binary[];
} pco_precomp_data;
static_assert(sizeof(pco_precomp_data) == 16, "sizeof(pco_precomp_data) != 16");

pco_precomp_data pco_get_precomp_data(pco_shader *shader);

struct pvr_stats pco_get_pvr_stats(pco_shader *shader);
#endif /* PCO_DATA_H */
