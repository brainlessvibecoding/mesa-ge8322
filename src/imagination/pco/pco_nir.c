/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir.c
 *
 * \brief NIR-specific functions.
 */

#include "nir/nir_builder.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_schedule.h"
#include "nir/nir_xfb_info.h"
#include "pco.h"
#include "pco_internal.h"
#include "pvr_limits.h"

#include <stdio.h>
#include <string.h>

/**
 * Coefficient registers that compute shaders may need besides their shared
 * memory, for system values and barrier counters, and that their shared
 * registers take from the same allocation; the driver compiles a shader again
 * with its shared memory in global memory where this does not cover them.
 */
#define PCO_SHMEM_COEFF_RESERVE 256u

/** SPIR-V to NIR options. */
static const struct spirv_to_nir_options spirv_options = {
   .environment = NIR_SPIRV_VULKAN,

   .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .phys_ssbo_addr_format = nir_address_format_64bit_global,
   .push_const_addr_format = nir_address_format_32bit_offset,
   .shared_addr_format = nir_address_format_32bit_offset,

   .min_ubo_alignment = PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
   .min_ssbo_alignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
};

/** NIR options. */
static const nir_shader_compiler_options nir_options = {
   .discard_is_demote = true,
   .has_imad32 = true,
   .float_mul_add32 = nir_float_muladd_support_has_ffma |
                      nir_float_muladd_support_fuse,

   .has_f2i32_rtne = true,
   .has_fused_comp_and_csel = true,
   .has_icsel_eqz32 = true,

   .instance_id_includes_base_index = true,

   .lower_device_index_to_zero = true,

   .lower_fdiv = true,
   .lower_ffract = true,
   .lower_find_lsb = true,
   .lower_fquantize2f16 = true,
   .lower_flrp16 = true,
   .lower_flrp32 = true,
   .lower_fminmax_signed_zero = true,
   .lower_fmod = true,
   .lower_fpow = true,
   .lower_fsqrt = true,
   .lower_iadd_sat = true,
   .lower_ifind_msb = true,
   .lower_layer_fs_input_to_sysval = true,
   .lower_mul_2x32_64 = true,
   .compact_arrays = true,
   .scalarize_ddx = true,

   .lower_int64_options = ~0U,
   .lower_pack_64_2x32 = true,
   .lower_pack_64_2x32_split = false,
   .lower_unpack_64_2x32_split = false,

   .lower_interpolate_at = true,

   .lower_helper_invocation = true,

   .max_unroll_iterations = 16,
   .max_samples = 4,

   .io_options = nir_io_vectorizer_ignores_types,
};

/**
 * \brief Returns the SPIR-V to NIR options.
 *
 * \return The SPIR-V to NIR options.
 */
const struct spirv_to_nir_options *pco_spirv_options(void)
{
   return &spirv_options;
}

/**
 * \brief Returns the NIR options for a PCO compiler
 * context.
 *
 * \return The NIR options.
 */
const nir_shader_compiler_options *pco_nir_options(void)
{
   return &nir_options;
}

/**
 * \brief Returns the GLSL type size.
 *
 * \param[in] type Type.
 * \param[in] bindless Whether the access is bindless.
 * \return The size.
 */
static unsigned glsl_type_size(const struct glsl_type *type, UNUSED bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/**
 * \brief Returns the vectorization with for a given instruction.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return The vectorization width.
 */
static uint8_t vectorize_filter(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type == nir_instr_type_load_const)
      return 1;

   if (instr->type != nir_instr_type_alu)
      return 0;

   /* TODO */
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   default:
      break;
   }

   /* Basic for now. */
   return 2;
}

/**
 * \brief Filter for fragment shader inputs that need to be scalar.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return True if the instruction was found.
 */
static bool frag_in_scalar_filter(const nir_intrinsic_instr *intr,
                                  const void *data)
{
   nir_shader *nir = (nir_shader *)data;

   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input) {
      return false;
   }

   gl_varying_slot location = nir_intrinsic_io_semantics(intr).location;
   if (location == VARYING_SLOT_POS)
      return true;

   nir_variable *var =
      nir_find_variable_with_location(nir, nir_var_shader_in, location);
   assert(var);

   enum glsl_interp_mode interp_mode = var->data.interpolation;

   if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
      assert(bary);

      interp_mode = nir_intrinsic_interp_mode(bary);
   }

   if (interp_mode == INTERP_MODE_FLAT)
      return true;

   return false;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

/**
 * \brief Checks whether two varying variables are the same.
 *
 * \param[in] out_var The first varying being compared.
 * \param[in] in_var The second varying being compared.
 * \return True if the varyings match.
 */
static bool varyings_match(nir_variable *out_var, nir_variable *in_var)
{
   return in_var->data.location == out_var->data.location &&
          in_var->data.location_frac == out_var->data.location_frac &&
          in_var->type == out_var->type;
}

/**
 * \brief Gather fragment shader data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_fs_data_pass(struct nir_builder *b,
                                nir_intrinsic_instr *intr,
                                void *cb_data)
{
   pco_data *data = cb_data;

   switch (intr->intrinsic) {
   /* Check whether the shader accesses z/w. */
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      unsigned chans = intr->def.num_components;
      assert(component == 2 || chans == 1);

      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component + chans > 3);
      break;
   }

   case nir_intrinsic_load_fs_coeffs_pco: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      b->shader->info.inputs_read |= BITFIELD64_BIT(io_semantics.location);

      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component == 3);
      break;
   }

   case nir_intrinsic_load_blend_const_color_rgba:
   case nir_intrinsic_load_blend_const_color_r_float:
   case nir_intrinsic_load_blend_const_color_g_float:
   case nir_intrinsic_load_blend_const_color_b_float:
   case nir_intrinsic_load_blend_const_color_a_float:
      data->fs.blend_consts_needed |=
         pco_nir_blend_load_to_mask(intr->intrinsic);
      break;

   case nir_intrinsic_load_front_face_op_pco:
      BITSET_SET(b->shader->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      break;

   default:
      break;
   }

   return false;
}

/**
 * \brief Gathers fragment shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_fs_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir, gather_fs_data_pass, nir_metadata_all, data);

   /* If any inputs use smooth shading, then w is needed. */
   if (!data->fs.uses.w) {
      nir_foreach_shader_in_variable (var, nir) {
         if (var->data.interpolation > INTERP_MODE_SMOOTH)
            continue;

         data->fs.uses.w = true;
         break;
      }
   }

   data->fs.uses.fbfetch = nir->info.fs.uses_fbfetch_output;
   data->fs.uses.fbfetch |= data->fs.meta_present.color_write_enable;
   data->fs.uses.fbfetch |= data->fs.local_read && data->fs.uses.ia_onchip;

   data->fs.uses.sample_shading |= nir->info.fs.uses_sample_shading;
   data->fs.uses.sample_shading |= data->fs.uses.sample_locations;
   data->fs.uses.per_sample |= data->fs.uses.sample_shading;

   /* No output, discard or memory write left, as when all colour writes are
    * masked off: there is nothing to run.
    */
   if (!nir->info.internal) {
      data->common.uses.empty =
         nir_cf_list_is_empty_block(&nir_shader_get_entrypoint(nir)->body);
   }
}

static void gather_vs_xfb_data(nir_shader *nir, pco_vs_data *vs_data)
{
   if (nir->info.internal)
      return;

   nir_gather_xfb_info_from_intrinsics(nir);
   if (!nir->xfb_info)
      return;

   unsigned xfb_info_size = nir_xfb_info_size(nir->xfb_info->output_count);
   vs_data->xfb_info = rzalloc_size(NULL, xfb_info_size);
   memcpy(vs_data->xfb_info, nir->xfb_info, xfb_info_size);
}

/**
 * \brief Gathers vertex shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_vs_data(nir_shader *nir, pco_data *data)
{
   pco_vs_data *vs_data = &data->vs;
   gather_vs_xfb_data(nir, vs_data);

   vs_data->clip_count = nir->info.clip_distance_array_size;
   vs_data->cull_count = nir->info.cull_distance_array_size;
}

/**
 * \brief Gathers geometry shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_gs_data(nir_shader *nir, pco_data *data)
{
   pco_gs_data *gs_data = &data->gs;

   gather_vs_xfb_data(nir, &gs_data->vs);

   gs_data->vs.clip_count = nir->info.clip_distance_array_size;
   gs_data->vs.cull_count = nir->info.cull_distance_array_size;

   gs_data->vertices_in = nir->info.gs.vertices_in;
   gs_data->max_vertices = nir->info.gs.vertices_out;
   gs_data->invocations = MAX2(nir->info.gs.invocations, 1);
   gs_data->output_primitive = nir->info.gs.output_primitive;
}

/**
 * \brief Gathers compute shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_cs_data(nir_shader *nir, pco_data *data)
{
   for (unsigned u = 0; u < ARRAY_SIZE(data->cs.workgroup_size); ++u)
      data->cs.workgroup_size[u] = nir->info.workgroup_size[u];
}

/**
 * \brief Checks whether a NIR intrinsic op is atomic.
 *
 * \param[in] op The NIR intrinsic op.
 * \return True if the intrinsic op is atomic, else false.
 */
/* TODO: what about emulated atomic ops? */
static inline bool intr_op_is_atomic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_global_atomic_pco:
      return true;

   default:
      break;
   }
   return false;
}

/**
 * \brief Checks whether a NIR intrinsic op reads through the TPU.
 *
 * \param[in] op The NIR intrinsic op.
 * \return True if the intrinsic op reads through the TPU, else false.
 */
static inline bool intr_op_is_smp_read(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_smp_pco:
   case nir_intrinsic_smp_raw_pco:
   case nir_intrinsic_smp_coeffs_pco:
      return true;

   default:
      break;
   }
   return false;
}

static void gather_common_store_data(nir_intrinsic_instr *intr,
                                     pco_common_data *common)
{
   nir_src *offset_src;
   unsigned num_components;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
      offset_src = &intr->src[0];
      num_components = intr->def.num_components;
      break;

   default:
      return;
   }

   if (nir_src_is_const(*offset_src) && common->push_consts.used != ~0U) {
      unsigned offset = nir_src_as_uint(*offset_src);
      common->push_consts.used =
         MAX2(common->push_consts.used, offset + num_components);
   } else {
      common->push_consts.used = ~0U;
   }
}

/**
 * \brief Checks whether a uniform buffer load can read shared registers.
 *
 * The descriptor program can load what uniform buffer loads read into shared
 * registers where the buffer element and the offset are known; inline uniform
 * blocks are in shared registers already.
 *
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] common Shader common data.
 * \param[out] load The range of the buffer the load reads.
 * \return True if the load can read shared registers.
 */
static bool ubo_load_range(const nir_intrinsic_instr *intr,
                           const pco_common_data *common,
                           pco_ubo_range *load)
{
   if (intr->intrinsic != nir_intrinsic_load_ubo || intr->def.bit_size != 32)
      return false;

   if (!nir_src_is_const(intr->src[0]) || !nir_src_is_const(intr->src[1]))
      return false;

   unsigned desc_set;
   unsigned binding;
   pco_unpack_desc(nir_src_comp_as_uint(intr->src[0], 0), &desc_set, &binding);

   assert(desc_set < ARRAY_SIZE(common->desc_sets));
   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   assert(desc_set_data->bindings && binding < desc_set_data->binding_count);
   if (desc_set_data->bindings[binding].is_inline_ubo)
      return false;

   unsigned offset = nir_src_as_uint(intr->src[1]);
   if (offset % sizeof(uint32_t))
      return false;

   *load = (pco_ubo_range){
      .desc_set = desc_set,
      .binding = binding,
      .elem = nir_src_comp_as_uint(intr->src[0], 1),
      .offset = offset / sizeof(uint32_t),
      .range.count = intr->def.num_components,
   };

   return true;
}

/**
 * \brief Gathers the uniform buffer ranges to load into shared registers.
 *
 * Each buffer element read by loads that can read shared registers gives a
 * range that covers them all, while they fit in the shared registers set
 * aside for uniform buffers.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] common Shader common data.
 */
static void gather_ubo_ranges(nir_shader *nir, pco_common_data *common)
{
   pco_ubo_range ubos[16];
   unsigned num_ubos = 0;

   common->ubo_range_count = 0;

   if (nir->info.internal)
      return;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            pco_ubo_range load;
            if (!ubo_load_range(nir_instr_as_intrinsic(instr), common, &load))
               continue;

            pco_ubo_range *ubo = NULL;
            for (unsigned u = 0; u < num_ubos; ++u) {
               if (ubos[u].desc_set == load.desc_set &&
                   ubos[u].binding == load.binding &&
                   ubos[u].elem == load.elem) {
                  ubo = &ubos[u];
                  break;
               }
            }

            if (!ubo) {
               if (num_ubos < ARRAY_SIZE(ubos))
                  ubos[num_ubos++] = load;

               continue;
            }

            unsigned end = MAX2(ubo->offset + ubo->range.count,
                                load.offset + load.range.count);
            ubo->offset = MIN2(ubo->offset, load.offset);
            ubo->range.count = end - ubo->offset;
         }
      }
   }

   unsigned dwords = 0;
   for (unsigned u = 0; u < num_ubos; ++u) {
      if (common->ubo_range_count == ARRAY_SIZE(common->ubo_ranges))
         break;

      if (dwords + ubos[u].range.count > PCO_MAX_UBO_RANGE_DWORDS)
         continue;

      common->ubo_ranges[common->ubo_range_count++] = ubos[u];
      dwords += ubos[u].range.count;
   }
}

/**
 * \brief Gather common data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_common_data_pass(UNUSED struct nir_builder *b,
                                    nir_intrinsic_instr *intr,
                                    void *cb_data)
{
   pco_data *data = cb_data;
   data->common.uses.atomics |= intr_op_is_atomic(intr->intrinsic);
   data->common.uses.smp_reads |= intr_op_is_smp_read(intr->intrinsic);
   gather_common_store_data(intr, &data->common);

   return false;
}

/**
 * \brief Gathers data common to all shader stages.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_common_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir,
                              gather_common_data_pass,
                              nir_metadata_all,
                              data);

   gather_ubo_ranges(nir, &data->common);

   data->common.const_data_in_memory =
      nir->constant_data_size > PCO_MAX_CONST_DATA_DWORDS * sizeof(uint32_t);
   data->common.const_data.count =
      data->common.const_data_in_memory
         ? PCO_CONST_DATA_IN_MEMORY_DWORDS
         : DIV_ROUND_UP(nir->constant_data_size, sizeof(uint32_t));

   data->common.scratch = nir->scratch_size;
}

/**
 * \brief Gathers shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_data(nir_shader *nir, pco_data *data)
{
   gather_common_data(nir, data);

   switch (nir->info.stage) {
   case MESA_SHADER_FRAGMENT:
      return gather_fs_data(nir, data);

   case MESA_SHADER_VERTEX:
      return gather_vs_data(nir, data);

   case MESA_SHADER_COMPUTE:
      return gather_cs_data(nir, data);

   case MESA_SHADER_GEOMETRY:
      return gather_gs_data(nir, data);

   default:
      break;
   }

   UNREACHABLE("");
}

static inline bool is_inline_ubo(unsigned desc_set,
                                 unsigned binding,
                                 const pco_common_data *common)
{
   assert(desc_set < ARRAY_SIZE(common->desc_sets));
   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   assert(desc_set_data->bindings && binding < desc_set_data->binding_count);

   const pco_binding_data *binding_data = &desc_set_data->bindings[binding];
   return binding_data->is_inline_ubo;
}

static bool should_vectorize_mem_cb(unsigned align_mul,
                                    unsigned align_offset,
                                    unsigned bit_size,
                                    unsigned num_components,
                                    int64_t hole_size,
                                    nir_intrinsic_instr *low,
                                    nir_intrinsic_instr *high,
                                    void *data)
{
   /* Don't bother with derefs, only try to vectorize after we're lowered. */
   switch (low->intrinsic) {
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_ssbo_atomic:

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ubo:

   case nir_intrinsic_store_global:
   case nir_intrinsic_store_ssbo:
      break;

   default:
      return false;
   }

   if (bit_size > 32 || hole_size > 0)
      return false;

   if (!nir_num_components_valid(num_components))
      return false;

   /* Memory is accessed in naturally aligned units, and bytes and halves are
    * stored one at a time.
    */
   if (nir_combined_align(align_mul, align_offset) < bit_size / 8)
      return false;

   if (bit_size < 32 && num_components > 1)
      return false;

   if (low->intrinsic == nir_intrinsic_load_ubo) {
      const pco_common_data *common = data;
      unsigned desc_set;
      unsigned binding;

      nir_scalar scalar = nir_scalar_resolved(low->src[0].ssa, 0);
      uint32_t packed_desc = nir_scalar_as_uint(scalar);

      pco_unpack_desc(packed_desc, &desc_set, &binding);
      return !is_inline_ubo(desc_set, binding, common);
   }

   return true;
}

/**
 * \brief Returns the size and alignment of the pieces a memory access is split
 * into: dwords, as the hardware loads and stores.
 *
 * A load may read more than it needs. A store takes the whole dwords it covers;
 * what is left of it, and a store that is not dword aligned, goes a dword at a
 * time through atomics.
 */
static nir_mem_access_size_align
mem_access_size_align_cb(nir_intrinsic_op intrin,
                         uint8_t bytes,
                         uint8_t bit_size,
                         uint32_t align_mul,
                         uint32_t align_offset,
                         bool offset_is_const,
                         enum gl_access_qualifier access,
                         const void *cb_data)
{
   unsigned dwords = DIV_ROUND_UP(bytes, sizeof(uint32_t));

   if (!nir_intrinsic_infos[intrin].has_dest) {
      if (bytes < sizeof(uint32_t) ||
          nir_combined_align(align_mul, align_offset) < sizeof(uint32_t)) {
         dwords = 1;
      } else {
         dwords = bytes / sizeof(uint32_t);
      }
   }

   return (nir_mem_access_size_align){
      .num_components = MIN2(dwords, 4),
      .bit_size = 32,
      .align = sizeof(uint32_t),
      .shift = nir_mem_access_shift_method_scalar,
   };
}

/* 64-bit accesses of the other memory modes become 32-bit ones, so that no
 * 64-bit value reaches the translation; the others stay as they are.
 */
static nir_mem_access_size_align
mem_access_64_size_align_cb(nir_intrinsic_op intrin,
                            uint8_t bytes,
                            uint8_t bit_size,
                            uint32_t align_mul,
                            uint32_t align_offset,
                            bool offset_is_const,
                            enum gl_access_qualifier access,
                            const void *cb_data)
{
   const uint32_t align = nir_combined_align(align_mul, align_offset);

   if (bit_size != 64) {
      return (nir_mem_access_size_align){
         .num_components = bytes / (bit_size / 8),
         .bit_size = bit_size,
         .align = MIN2(align, bit_size / 8),
         .shift = nir_mem_access_shift_method_scalar,
      };
   }

   return (nir_mem_access_size_align){
      .num_components = MIN2(DIV_ROUND_UP(bytes, sizeof(uint32_t)), 4),
      .bit_size = 32,
      .align = sizeof(uint32_t),
      .shift = nir_mem_access_shift_method_scalar,
   };
}

/**
 * \brief Returns the bit size to do an 8-bit operation in, as library code
 * has them; conversions are left for the algebraic passes to fold.
 */
static unsigned lower_bit_size_cb(const nir_instr *instr, UNUSED void *data)
{
   if (instr->type == nir_instr_type_phi)
      return nir_instr_as_phi(instr)->def.bit_size == 8 ? 32 : 0;

   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (nir_op_infos[alu->op].is_conversion)
      return 0;

   /* Vectors and moves only move 8-bit values; widening them made the
    * algebraic passes and nir_lower_alu_to_scalar give back what this pass
    * had widened, and pco_nir_opt() looped until its limit.
    */
   if (nir_op_is_vec_or_mov(alu->op))
      return 0;

   if (alu->def.bit_size == 8)
      return 32;

   for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
      if (nir_src_bit_size(alu->src[s].src) == 8)
         return 32;
   }

   return 0;
}

static void pco_nir_opt(pco_ctx *ctx, nir_shader *nir, pco_data *data, bool algebraic)
{
   bool progress;

   unsigned count = 0;
   do {
      progress = false;

      if (count++ > 1000) {
         printf("WARNING! Infinite opt loop!\n");
         break;
      }

      NIR_PASS(progress, nir, nir_shrink_vec_array_vars, nir_var_function_temp);
      NIR_PASS(progress, nir, nir_opt_deref);

      bool progress_opt_memcpy = false;
      NIR_PASS(progress_opt_memcpy, nir, nir_opt_memcpy);
      progress |= progress_opt_memcpy;

      if (progress_opt_memcpy)
         NIR_PASS(progress, nir, nir_split_var_copies);

      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);

      if (!nir->info.var_copies_lowered)
         NIR_PASS(progress, nir, nir_opt_find_array_copies);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);

      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      nir_opt_peephole_select_options peep_opts = {
         .limit = 64,
         .expensive_alu_ok = true,
      };
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peep_opts);

      nir_lower_mem_access_bit_sizes_options mem_access_opts = {
         .callback = mem_access_size_align_cb,
         .modes = nir_var_mem_global | nir_var_mem_constant |
                  nir_var_function_temp | nir_var_shader_temp,
         .may_lower_unaligned_stores_to_atomics = true,
      };
      NIR_PASS(progress, nir, nir_lower_mem_access_bit_sizes, &mem_access_opts);

      nir_lower_mem_access_bit_sizes_options mem_access_64_opts = {
         .callback = mem_access_64_size_align_cb,
         .modes = nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_shared |
                  nir_var_mem_push_const,
      };
      NIR_PASS(progress, nir, nir_lower_mem_access_bit_sizes,
               &mem_access_64_opts);
      NIR_PASS(progress, nir, nir_lower_bit_size, lower_bit_size_cb, NULL);
      NIR_PASS(progress, nir, pco_nir_lower_global_64);
      NIR_PASS(progress, nir, nir_lower_64bit_phis);
      NIR_PASS(progress, nir, nir_lower_int64);

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_lower_alu);
      NIR_PASS(progress, nir, pco_nir_lower_alu);
      NIR_PASS(progress, nir, nir_lower_pack);

      if (algebraic) {
         NIR_PASS(progress, nir, nir_opt_algebraic);
         NIR_PASS(progress, nir, pco_nir_lower_algebraic);
      }

      NIR_PASS(progress, nir, nir_opt_constant_folding);

      nir_load_store_vectorize_options vectorize_opts = {
         .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_global,
         .callback = should_vectorize_mem_cb,
         .cb_data = &data->common,
      };

      if (data->common.robust_buffer_access)
         vectorize_opts.robust_modes = nir_var_mem_ubo | nir_var_mem_ssbo;

      NIR_PASS(progress, nir, nir_opt_load_store_vectorize, &vectorize_opts);

      NIR_PASS(progress, nir, nir_opt_shrink_stores, false);
      NIR_PASS(progress, nir, nir_opt_shrink_vectors, true);

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static bool has_non_32bit_constant_load(nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_constant &&
                intr->def.bit_size != 32) {
               return true;
            }
         }
      }
   }

   return false;
}

/**
 * \brief Moves constant arrays out of scratch memory.
 *
 * nir_opt_large_constants() turns arrays whose values fit a few bits into
 * arithmetic, and moves the others into the shader's constant data, which the
 * descriptor program loads into shared registers, or where it would not fit
 * them leaves in memory for the shader to load from (const_data_in_memory).
 * Shaders that load constant data of other bit sizes than 32 are left as
 * they are, their arrays in scratch memory.
 *
 * \param[in,out] nir NIR shader.
 * \return True if the pass made progress.
 */
static bool opt_large_constants(nir_shader *nir)
{
   nir_shader *clone = nir_shader_clone(NULL, nir);
   bool ok = nir_opt_large_constants(clone, NULL, 8) &&
             !has_non_32bit_constant_load(clone);
   ralloc_free(clone);

   if (!ok)
      return false;

   return nir_opt_large_constants(nir, NULL, 8);
}

/**
 * \brief Removes a printf or abort intrinsic.
 *
 * There is no printf buffer: the reports and aborts of library code, such as
 * poly's heap overflow check, are dropped.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if the instruction was removed.
 */
static bool
remove_printf(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_printf &&
       intr->intrinsic != nir_intrinsic_printf_abort) {
      return false;
   }

   if (nir_intrinsic_infos[intr->intrinsic].has_dest) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_rewrite_uses(&intr->def, nir_imm_int(b, 0));
   }

   nir_instr_remove(&intr->instr);
   return true;
}

static bool check_mem_writes(nir_builder *b,
                             nir_intrinsic_instr *intr,
                             UNUSED void *cb_data)
{
   b->shader->info.writes_memory |= nir_intrinsic_writes_external_memory(intr);
   return false;
}

/**
 * \brief Runs pre-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
/* pco_nir_lower_subgroups() passes values through the subgroup in 32 bits,
 * so a 64-bit read_invocation becomes two 32-bit ones.
 */
static bool split_64bit_read_invocation(nir_builder *b,
                                        nir_intrinsic_instr *intr,
                                        UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_read_invocation ||
       intr->def.bit_size != 64)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = intr->src[0].ssa;
   nir_def *index = intr->src[1].ssa;
   nir_def *lo = nir_read_invocation(b, nir_unpack_64_2x32_split_x(b, value), index);
   nir_def *hi = nir_read_invocation(b, nir_unpack_64_2x32_split_y(b, value), index);
   nir_def_replace(&intr->def, nir_pack_64_2x32_split(b, lo, hi));
   return true;
}

/**
 * \brief Returns the I/O modes whose indirect derefs are lowered to if-else
 * trees.
 *
 * The tessellation control shader's inputs and outputs and the evaluation
 * shader's inputs become memory accesses that take the vertex and the offset
 * as sources; a tree would load every element of an input array, the
 * gl_MaxPatchVertices vertices after the patch's first one.
 *
 * \param[in] stage Shader stage.
 * \return The modes to lower.
 */
static nir_variable_mode indirect_io_modes_to_lower(mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_TESS_CTRL:
      return 0;

   case MESA_SHADER_TESS_EVAL:
      return nir_var_shader_out;

   default:
      return nir_var_shader_in | nir_var_shader_out;
   }
}

void pco_preprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   bool internal = nir->info.internal;

   /* Kept from here, as image writes are lowered to intrinsics that
    * nir_shader_gather_info() does not count as memory writes.
    */
   if (nir->info.stage == MESA_SHADER_VERTEX ||
       nir->info.stage == MESA_SHADER_FRAGMENT) {
      nir_shader_intrinsics_pass(nir, check_mem_writes, nir_metadata_all, NULL);
      data->common.uses.side_effects = nir->info.writes_memory;
   }

   if (nir->info.stage == MESA_SHADER_COMPUTE && !internal)
      NIR_PASS(_, nir, pco_nir_compute_instance_check);

   if (internal)
      NIR_PASS(_, nir, nir_lower_returns);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const struct nir_lower_sysvals_to_varyings_options sysvals_to_varyings = {
         .frag_coord = true,
         .point_coord = true,
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals_to_varyings);
      NIR_PASS(_, nir, nir_lower_system_values);
      NIR_PASS(_, nir, nir_lower_terminate_to_demote);
      NIR_PASS(_, nir, nir_lower_halt_to_return);
      NIR_PASS(_, nir, nir_lower_returns);
   }

   NIR_PASS(_, nir, nir_lower_system_values);

   NIR_PASS(_,
            nir,
            nir_shader_intrinsics_pass,
            remove_printf,
            nir_metadata_control_flow,
            NULL);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_,
               nir,
               nir_lower_compute_system_values,
               &(nir_lower_compute_system_values_options){
                  .lower_cs_local_id_to_index = true,
               });
   }

   NIR_PASS(_, nir, nir_lower_subgroups, &(nir_lower_subgroups_options){
         .subgroup_size = ROGUE_MAX_INSTANCES_PER_TASK,
         .ballot_bit_size = 32,
         .ballot_components = 1,
         .lower_to_scalar = true,
         .lower_vote_feq = true,
         .lower_vote_ieq = true,
         .lower_vote_bool_eq = true,
         .lower_read_first_invocation = true,
         .lower_subgroup_masks = true,
         .lower_relative_shuffle = true,
         .lower_shuffle_to_32bit = true,
         .lower_quad_vote = true,
         .lower_elect = true,
         .lower_rotate_to_shuffle = true,
         .lower_rotate_clustered_to_shuffle = true,
         .lower_inverse_ballot = true,
         .lower_boolean_reduce = true,
         .lower_boolean_shuffle = true,
      });

   /* 64-bit reductions, scans and reads of other invocations in 32 bits. */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, split_64bit_read_invocation,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_int64);

   NIR_PASS(_, nir, pco_nir_lower_subgroups);

   NIR_PASS(_,
            nir,
            nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir),
            nir_var_shader_out | nir_var_shader_in);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_, nir, pco_nir_widen_16bit_io);
   NIR_PASS(_,
            nir,
            nir_split_struct_vars,
            nir_var_function_temp | nir_var_shader_temp);
   NIR_PASS(_,
            nir,
            nir_split_array_vars,
            nir_var_function_temp | nir_var_shader_temp);

   pco_nir_opt(ctx, nir, data, true);

   if (!internal)
      NIR_PASS(_, nir, opt_large_constants);

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            indirect_io_modes_to_lower(nir->info.stage),
            UINT32_MAX);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   if (!internal) {
      /* TODO: test with different size_threshold values. */
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_scratch,
               8,
               glsl_get_natural_size_align_bytes,
               glsl_get_word_size_align_bytes);
   }

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp,
            UINT32_MAX);

   pco_nir_opt(ctx, nir, data, true);
   NIR_PASS(_, nir, nir_opt_idiv_const, 32);
   NIR_PASS(_,
            nir,
            nir_lower_idiv,
            &(nir_lower_idiv_options){
               .allow_fp16 = false,
            });

   NIR_PASS(_, nir, nir_scale_fdiv);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32, true);

   NIR_PASS(_, nir, nir_remove_dead_derefs);
   NIR_PASS(_, nir, nir_opt_undef);
   NIR_PASS(_, nir, nir_lower_undef_to_zero, NULL);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_,
            nir,
            nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp,
            NULL);

   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   /* The pass takes every array index for a constant, so it is left out for
    * the inputs and outputs that keep their indirect derefs.
    */
   const nir_variable_mode indirect_io =
      (nir_var_shader_in | nir_var_shader_out) &
      ~indirect_io_modes_to_lower(nir->info.stage);
   if (!(indirect_io & nir_var_shader_out)) {
      NIR_PASS(_,
               nir,
               nir_lower_io_array_vars_to_elements_no_indirects,
               nir->info.stage == MESA_SHADER_VERTEX ||
                  (indirect_io & nir_var_shader_in));
   }

   pco_nir_opt(ctx, nir, data, true);

   if (pco_should_print_nir(nir)) {
      puts("after pco_preprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}

static bool can_remove_var(nir_variable *var, UNUSED void *data)
{
   return !var->data.always_active_io;
}

/**
 * \brief Performs linking optimizations on consecutive NIR shader stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 * \param[in,out] producer_data Producer shader data.
 * \param[in,out] consumer_data Consumer shader data.
 */
void pco_link_nir(pco_ctx *ctx,
                  nir_shader *producer,
                  nir_shader *consumer,
                  pco_data *producer_data,
                  pco_data *consumer_data)
{
   pco_nir_link_multiview(producer, consumer, consumer_data);
   pco_nir_link_clip_cull_vars(producer, consumer);

   nir_lower_io_array_vars_to_elements(producer, consumer);
   nir_validate_shader(producer, "after nir_lower_io_array_vars_to_elements");
   nir_validate_shader(consumer, "after nir_lower_io_array_vars_to_elements");

   NIR_PASS(_, producer, nir_lower_io_vars_to_scalar, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_lower_io_vars_to_scalar, nir_var_shader_in);

   pco_nir_opt(ctx, producer, producer_data, true);
   pco_nir_opt(ctx, consumer, consumer_data, true);

   if (nir_link_opt_varyings(producer, consumer))
      pco_nir_opt(ctx, consumer, consumer_data, true);

   nir_remove_dead_variables_options rdv = {
      .can_remove_var = can_remove_var,
   };

   NIR_PASS(_, producer, nir_remove_dead_variables, nir_var_shader_out, &rdv);
   NIR_PASS(_, consumer, nir_remove_dead_variables, nir_var_shader_in, &rdv);

   bool progress = nir_remove_unused_varyings(producer, consumer);
   nir_compact_varyings(producer, consumer, true);

   if (progress) {
      NIR_PASS(_, producer, nir_lower_global_vars_to_local);
      NIR_PASS(_, consumer, nir_lower_global_vars_to_local);

      NIR_PASS(_,
               producer,
               nir_lower_indirect_derefs_to_if_else_trees,
               indirect_io_modes_to_lower(producer->info.stage),
               UINT32_MAX);
      NIR_PASS(_,
               consumer,
               nir_lower_indirect_derefs_to_if_else_trees,
               indirect_io_modes_to_lower(consumer->info.stage),
               UINT32_MAX);

      pco_nir_opt(ctx, producer, producer_data, true);
      pco_nir_opt(ctx, consumer, consumer_data, true);
   }

   NIR_PASS(_, producer, nir_opt_vectorize_io_vars, nir_var_shader_out);
   NIR_PASS(_, producer, nir_opt_combine_stores, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_opt_vectorize_io_vars, nir_var_shader_in);

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

/**
 * \brief Performs reverse linking optimizations on consecutive NIR shader
 * stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 */
void pco_rev_link_nir(pco_ctx *ctx, nir_shader *producer, nir_shader *consumer)
{
   /* Propagate back/adjust the interpolation qualifiers. */
   nir_foreach_shader_in_variable (in_var, consumer) {
      if (in_var->data.location == VARYING_SLOT_POS ||
          in_var->data.location == VARYING_SLOT_PNTC) {
         in_var->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      } else if (in_var->data.interpolation == INTERP_MODE_NONE) {
         in_var->data.interpolation = INTERP_MODE_SMOOTH;
      }

      nir_foreach_shader_out_variable (out_var, producer) {
         if (!varyings_match(out_var, in_var))
            continue;

         out_var->data.interpolation = in_var->data.interpolation;
         break;
      }
   }

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_rev_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_rev_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

/* Whether an image load has no format, so that the components its format
 * lacks are known only from the descriptor.
 */
static bool image_load_needs_format_zeros(const nir_intrinsic_instr *intr)
{
   enum glsl_sampler_dim image_dim = nir_intrinsic_image_dim(intr);
   if (image_dim == GLSL_SAMPLER_DIM_SUBPASS ||
       image_dim == GLSL_SAMPLER_DIM_SUBPASS_MS ||
       image_dim == GLSL_SAMPLER_DIM_MS) {
      return false;
   }

   if (nir_intrinsic_format(intr) != PIPE_FORMAT_NONE)
      return false;

   nir_variable *var =
      nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));

   return !var || var->data.image.format == PIPE_FORMAT_NONE;
}

static bool robustness_filter(const nir_intrinsic_instr *intr, const void *data)
{
   const pco_common_data *common = data;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      return common->robust_buffer_access;

   /* Image stores out of bounds are dropped already, by the hardware or by
    * pco_nir_lower_images().
    */
   /* With robustImageAccess2 the loads without a format are lowered by
    * pco_nir_lower_robust_image_loads2(), which knows the format's components
    * from the descriptor.
    */
   case nir_intrinsic_image_deref_load:
      return common->robust_image_access &&
             !(common->robust_image_access2 &&
               image_load_needs_format_zeros(intr));

   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      return common->robust_image_access;

   case nir_intrinsic_load_ubo: {
      if (!common->robust_buffer_access)
         return false;

      nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
      nir_intrinsic_instr *load_vk_desc = nir_scalar_as_intrinsic(scalar);
      assert(load_vk_desc->intrinsic == nir_intrinsic_load_vulkan_descriptor);

      nir_intrinsic_instr *vk_res_idx = nir_src_as_intrinsic(load_vk_desc->src[0]);
      assert(vk_res_idx->intrinsic == nir_intrinsic_vulkan_resource_index);

      unsigned desc_set = nir_intrinsic_desc_set(vk_res_idx);
      unsigned binding = nir_intrinsic_binding(vk_res_idx);

      return !is_inline_ubo(desc_set, binding, common);
   }

   default:
      break;
   }

   return false;
}

/**
 * \brief Returns if shared memory should be spilled to global memory.
 *
 * Shared memory in coefficient registers is read and written as registers,
 * in global memory with a load or store each; it is spilled where it would
 * not fit next to what else the shader keeps in those registers. A work group
 * of one task that takes more than a quarter of them runs with few others,
 * none of its own tasks to cover its latencies, while in global memory a work
 * group can run in each slot: its shared memory is spilled from there on.
 *
 * \param[in,out] ctx PCO compiler context.
 * \param[in] shared_size The shared memory size in bytes.
 * \param[in] wg_size The work group size in invocations.
 * \return True if shared memory should be spilled, else false.
 */
static inline bool
should_spill_shmem(const pco_ctx *ctx, unsigned shared_size, unsigned wg_size)
{
   if (!shared_size)
      return false;

   const unsigned max_shmem_regs =
      ctx->dev_runtime_info->cdm_max_local_mem_size_regs;
   assert(max_shmem_regs);

   const unsigned shmem_regs = DIV_ROUND_UP(shared_size, sizeof(uint32_t));

   if (wg_size <= ROGUE_MAX_INSTANCES_PER_TASK)
      return shmem_regs > max_shmem_regs / 4;

   return shmem_regs + PCO_SHMEM_COEFF_RESERVE > max_shmem_regs;
}

/* The interpolation of each output component, which pco_rev_link_nir() took
 * from the fragment shader's inputs.
 */
struct pco_output_interp {
   uint8_t mode[VARYING_SLOT_MAX][4];
};

static void pco_save_output_interp(nir_shader *nir,
                                   struct pco_output_interp *interp)
{
   memset(interp, INTERP_MODE_NONE, sizeof(*interp));

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      return;

   nir_foreach_shader_out_variable (var, nir) {
      if (var->data.location < 0 || var->data.location >= VARYING_SLOT_MAX)
         continue;

      const unsigned slots = glsl_count_attribute_slots(var->type, false);
      for (unsigned s = 0; s < slots; s++) {
         const unsigned loc = var->data.location + s;
         if (loc >= VARYING_SLOT_MAX)
            break;

         for (unsigned c = var->data.location_frac; c < 4; c++)
            interp->mode[loc][c] = var->data.interpolation;
      }
   }
}

/* nir_unlower_io_to_vars() makes the output variables anew, without their
 * interpolation; the varying counts of the PPP state need it, or the clipper
 * interpolates flat outputs (pvr_alloc_vs_varyings()).
 */
static void pco_restore_output_interp(nir_shader *nir,
                                      const struct pco_output_interp *interp)
{
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      return;

   nir_foreach_shader_out_variable (var, nir) {
      if (var->data.location < 0 || var->data.location >= VARYING_SLOT_MAX)
         continue;

      if (var->data.interpolation == INTERP_MODE_NONE) {
         var->data.interpolation =
            interp->mode[var->data.location][var->data.location_frac];
      }
   }
}

static void
nir_remove_non_entrypoints_or_preamble(nir_shader *nir)
{
   nir_foreach_function_safe(func, nir) {
      if (!func->is_entrypoint && !func->is_preamble)
         exec_node_remove(&func->node);
   }
}

/**
 * \brief Lowers a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
/* A sum of two products of which one is uniform and the other is not: fuse
 * the product that is not uniform, so that the uniform one can go into the
 * preamble, instead of the first one the late optimizations would take.
 */
static bool fuse_divergent_product(nir_builder *b,
                                   nir_alu_instr *alu,
                                   UNUSED void *cb_data)
{
   if (alu->op != nir_op_fadd || alu->def.bit_size != 32 ||
       alu->def.num_components != 1 || nir_alu_instr_is_exact(alu) ||
       nir_alu_instr_no_contract(alu) || !alu->def.divergent) {
      return false;
   }

   for (unsigned u = 0; u < 2; u++) {
      nir_alu_instr *uniform = nir_def_as_alu_or_null(alu->src[u].src.ssa);
      nir_alu_instr *divergent = nir_def_as_alu_or_null(alu->src[!u].src.ssa);

      if (!uniform || !divergent || uniform->op != nir_op_fmul ||
          divergent->op != nir_op_fmul || uniform->def.divergent ||
          !divergent->def.divergent ||
          !list_is_singular(&divergent->def.uses) ||
          nir_alu_instr_is_exact(divergent) ||
          nir_alu_instr_no_contract(divergent)) {
         continue;
      }

      b->cursor = nir_before_instr(&alu->instr);
      nir_def *fma = nir_ffma(b,
                              nir_ssa_for_alu_src(b, divergent, 0),
                              nir_ssa_for_alu_src(b, divergent, 1),
                              nir_ssa_for_alu_src(b, alu, u));
      nir_def_as_alu(fma)->fp_math_ctrl = alu->fp_math_ctrl;
      nir_def_replace(&alu->def, fma);
      return true;
   }

   return false;
}

static bool pco_nir_fuse_divergent_products(nir_shader *nir)
{
   nir_divergence_analysis(nir);
   return nir_shader_alu_pass(nir, fuse_divergent_product,
                              nir_metadata_control_flow, NULL);
}

/* Advanced blend equations divide by alpha to unpremultiply the colours and
 * compare the quotients with 1.0 (colorburn's Cd >= 1), but the quotient
 * through the reciprocal is not exact: x / x came out below 1.0 for a
 * premultiplied colour whose components equal its alpha. A Newton-Raphson
 * step does not help with multiply-adds that round the product, so equal
 * operands give 1.0 directly (a zero alpha is the blend's own case).
 */
static bool exact_advanced_blend_div(nir_builder *b,
                                      nir_alu_instr *alu,
                                      UNUSED void *cb_data)
{
   if (alu->op != nir_op_fdiv || alu->def.bit_size != 32)
      return false;

   /* An infinite x makes x / x a NaN. */
   if (alu->fp_math_ctrl & (nir_fp_preserve_inf | nir_fp_preserve_nan))
      return false;

   b->cursor = nir_after_instr(&alu->instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *y = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *one = nir_imm_floatN_t(b, 1.0, alu->def.bit_size);
   nir_def *exact = nir_bcsel(b, nir_feq(b, x, y), one, &alu->def);
   nir_def_rewrite_uses_after(&alu->def, exact);
   return true;
}

static bool pco_nir_exact_advanced_blend_div(nir_shader *nir,
                                              const nir_lower_blend_options *opts)
{
   bool advanced = false;
   for (unsigned u = 0; u < ARRAY_SIZE(opts->rt); u++)
      advanced |= opts->rt[u].advanced_blend;

   if (!advanced)
      return false;

   return nir_shader_alu_pass(nir, exact_advanced_blend_div,
                              nir_metadata_control_flow, NULL);
}

/**
 * \brief Returns whether the USC does an atomic, for nir_lower_atomics().
 *
 * \param[in] instr NIR instruction.
 * \param[in] data Unused.
 * \return True if the atomic needs no lowering.
 */
static bool atomic_supported_cb(const nir_instr *instr, UNUSED const void *data)
{
   return nir_intrinsic_atomic_op(nir_instr_as_intrinsic(instr)) !=
          nir_atomic_op_fadd;
}

void pco_lower_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   bool internal = nir->info.internal;

   if (nir->info.stage == MESA_SHADER_GEOMETRY)
      pco_nir_gs_divergent_emits(nir, &data->gs);

   /* Shaders of other stages made compute shaders after pco_preprocess_nir()
    * get their instance check here.
    */
   if (nir->info.stage == MESA_SHADER_COMPUTE && data->common.api_stage_bit) {
      NIR_PASS(_, nir, pco_nir_compute_instance_check);
      NIR_PASS(_,
               nir,
               nir_lower_compute_system_values,
               &(nir_lower_compute_system_values_options){
                  .lower_cs_local_id_to_index = true,
               });
   }

   if (nir->info.stage == MESA_SHADER_VERTEX && nir->xfb_info)
      pco_nir_link_clip_cull_vars(nir, NULL);

   NIR_PASS(_,
            nir,
            nir_opt_access,
            &(nir_opt_access_options){ .is_vulkan = true });

   NIR_PASS(_, nir, nir_opt_barrier_modes);
   NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);

   NIR_PASS(_, nir, nir_lower_memory_model);

   NIR_PASS(_, nir, nir_opt_licm, NULL);

   NIR_PASS(_, nir, nir_lower_memcpy);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_opt_vectorize_io_vars, nir_var_shader_out);

   NIR_PASS(_, nir, pco_nir_prop_access);

   bool progress = false;
   NIR_PASS(progress,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_vec2_index_32bit_offset);

   if (progress)
      NIR_PASS(_, nir, nir_opt_idiv_const, 32);

   /* 64-bit addresses, so that the constant offsets of the members of a
    * structure fold into one before nir_lower_int64() splits the additions
    * with their carries; pco_nir_lower_global_64() then gives the accesses
    * their 2x32 forms.
    */
   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_algebraic);

   nir_move_options move_options = nir_move_load_global | nir_move_load_ubo |
                                   nir_move_load_ssbo | nir_move_load_input |
                                   nir_move_load_frag_coord | nir_move_alu |
                                   nir_move_comparisons | nir_move_copies;

   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   NIR_PASS(_,
            nir,
            nir_lower_vars_to_explicit_types,
            nir_var_mem_shared,
            shared_var_info);

   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_push_const | nir_var_mem_shared,
            nir_address_format_32bit_offset);
   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_mem_push_const | nir_var_mem_shared,
            NULL,
            NULL);

   /* The USC has no float atomic add: compare and swap in a loop. */
   NIR_PASS(_, nir, nir_lower_atomics, atomic_supported_cb);

   /* Shared memory the shader asks to be zeroed is zeroed by its work group,
    * in parallel and before a barrier, as each work group needs it and in
    * global memory too.
    */
   if (nir->info.stage == MESA_SHADER_COMPUTE &&
       nir->info.zero_initialize_shared_memory && nir->info.shared_size) {
      nir->info.shared_size = ALIGN_POT(nir->info.shared_size, sizeof(uint32_t));
      NIR_PASS(_,
               nir,
               nir_zero_initialize_shared_memory,
               nir->info.shared_size,
               sizeof(uint32_t));
      nir->info.zero_initialize_shared_memory = false;
   }

   /* After the shared memory has its layout: the barrier counters follow it. */
   NIR_PASS(_, nir, pco_nir_lower_barriers, data);

   if (data->common.robust_buffer_access ||
       data->common.robust_image_access) {
      NIR_PASS(_,
               nir,
               nir_lower_robust_access,
               robustness_filter,
               &data->common);
   }

   /* With robustImageAccess2 pco_nir_lower_robust_txf2() checks the fetches,
    * once their descriptors are known.
    */
   if (data->common.robust_image_access &&
       !data->common.robust_image_access2) {
      NIR_PASS(_, nir, pco_nir_lower_robust_txf);
   }

   /* After the bounds checks, which see the 8- and 16-bit accesses as they
    * are: the dword access they become reaches past the end of a buffer whose
    * size is not a multiple of four.
    */
   NIR_PASS(_, nir, pco_nir_lower_small_bits);

   if (nir->info.stage == MESA_SHADER_COMPUTE &&
       (PCO_DEBUG(GLOBAL_SHMEM) || data->cs.force_global_shmem ||
        should_spill_shmem(ctx,
                           nir->info.shared_size,
                           nir->info.workgroup_size[0] *
                              nir->info.workgroup_size[1] *
                              nir->info.workgroup_size[2]))) {
      unsigned usc_slots = PVR_GET_FEATURE_VALUE(ctx->dev_info, usc_slots, 0U);
      NIR_PASS(_, nir, pco_nir_lower_shared_io_to_global, usc_slots);
      data->cs.global_shmem = true;
   }

   if (data->common.null_descriptor) {
      pco_nir_lower_null_descriptor_options null_desc_options =
         pco_nir_lower_null_descriptor_all;

      /* Robust buffer access already gives null buffer descriptors what they
       * need: their size is 0, so loads go to offset 0 of the zero page they
       * point at, and stores and atomics are skipped.
       */
      if (data->common.robust_buffer_access) {
         null_desc_options &= ~(pco_nir_lower_null_descriptor_ubo |
                                pco_nir_lower_null_descriptor_ssbo);
      }

      NIR_PASS(_,
               nir,
               pco_nir_lower_null_descriptors,
               null_desc_options);
   }

   NIR_PASS(_, nir, pco_nir_lower_vk, data);

   if (data->common.robust_image_access2) {
      NIR_PASS(_, nir, pco_nir_lower_robust_image_loads2, data);
      NIR_PASS(_, nir, pco_nir_lower_robust_txf2, data);
   }

   NIR_PASS(_, nir, pco_nir_lower_io, data);

   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            glsl_type_size,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   nir_variable_mode vec_modes = nir->info.stage == MESA_SHADER_FRAGMENT
                                    ? nir_var_shader_out
                                    : nir_var_shader_in;
   NIR_PASS(_, nir, nir_lower_io_to_scalar, vec_modes, NULL, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_vectorize_io, vec_modes, false);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_constant_folding);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && !internal)
      NIR_PASS(_, nir, nir_lower_helper_writes, true);

   /* Internal shaders will be using invalid32 types at this stage. */
   if (!internal) {
      struct pco_output_interp interp;

      pco_save_output_interp(nir, &interp);
      NIR_PASS(_, nir, nir_unlower_io_to_vars, true);
      pco_restore_output_interp(nir, &interp);
   }

   if ((nir->info.stage == MESA_SHADER_VERTEX ||
        nir->info.stage == MESA_SHADER_GEOMETRY) &&
       !internal) {
      pco_nir_lower_clip_cull_vars(nir);
   }

   NIR_PASS(_, nir, pco_nir_lower_images, data, ctx);
   /* The atomics of 8- and 16-bit stores through 64-bit addresses, after the
    * 64-bit accesses are split, which their 2x32 forms no longer are.
    */
   const nir_lower_mem_access_bit_sizes_options global_64_opts = {
      .callback = mem_access_64_size_align_cb,
      .modes = nir_var_mem_global | nir_var_mem_constant,
   };
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &global_64_opts);
   NIR_PASS(_, nir, pco_nir_lower_global_64);
   NIR_PASS(_, nir, pco_nir_lower_atomics, data);
   NIR_PASS(_,
            nir,
            nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_txd_cube_map = true,
               .lower_tg4_offsets = true,
            });
   NIR_PASS(_, nir, pco_nir_lower_tex, data, ctx);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      if (!internal && data->fs.meta_present.coverage)
         NIR_PASS(_, nir, pco_nir_lower_alpha_to_coverage);

      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      const bool sample_shading =
         nir->info.fs.uses_sample_shading ||
         nir->info.fs.uses_sample_qualifier ||
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID) ||
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_POS);
      NIR_PASS(_, nir, nir_lower_blend, &data->fs.blend_opts);
      NIR_PASS(_, nir, pco_nir_exact_advanced_blend_div, &data->fs.blend_opts);
      data->fs.uses.blend_sample_shading =
         !sample_shading && nir->info.fs.uses_sample_shading;

      nir_opt_peephole_select_options peep_opts = {
         .limit = 0,
         .discard_ok = true,
      };
      NIR_PASS(_, nir, nir_opt_peephole_select, &peep_opts);
      NIR_PASS(_, nir, pco_nir_lower_interpolation, &data->fs);
      if (!internal)
         NIR_PASS(_, nir, pco_nir_lower_sample_mask_out, &data->fs);
      NIR_PASS(_, nir, pco_nir_pfo, &data->fs);
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);
      NIR_PASS(_, nir, pco_nir_lower_fs_intrinsics);
   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* If needed, duplicate the point size for xfb prior to it being clamped.
       */
      NIR_PASS(_, nir, pco_nir_point_size_xfb);

      if (data->vs.points) {
         NIR_PASS(_,
                  nir,
                  nir_lower_point_size,
                  PVR_POINT_SIZE_RANGE_MIN,
                  PVR_POINT_SIZE_RANGE_MAX);

         if (!internal)
            NIR_PASS(_, nir, pco_nir_point_size);
      }

      NIR_PASS(_, nir, pco_nir_pvi, &data->vs);
      NIR_PASS(_, nir, pco_nir_lower_vs_intrinsics);
   } else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      NIR_PASS(_,
               nir,
               nir_lower_point_size,
               PVR_POINT_SIZE_RANGE_MIN,
               PVR_POINT_SIZE_RANGE_MAX);

      if (!internal)
         NIR_PASS(_, nir, pco_nir_point_size_gs);

      NIR_PASS(_, nir, pco_nir_lower_gs_emit, &data->gs);
      NIR_PASS(_, nir, nir_opt_idiv_const, 32);
      NIR_PASS(_,
               nir,
               nir_lower_idiv,
               &(nir_lower_idiv_options){
                  .allow_fp16 = false,
               });
   }

   if (data->common.uses.usclib) {
      assert(ctx->usclib);

      nir_link_shader_functions(nir, ctx->usclib);
      NIR_PASS(_, nir, nir_inline_functions);
      nir_remove_non_entrypoints_or_preamble(nir);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_derefs);
      NIR_PASS(_,
               nir,
               nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp,
               NULL);
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_explicit_types,
               nir_var_shader_temp | nir_var_function_temp,
               glsl_get_cl_type_size_align);

      NIR_PASS(_, nir, nir_opt_idiv_const, 32);
      NIR_PASS(_,
               nir,
               nir_lower_idiv,
               &(nir_lower_idiv_options){
                  .allow_fp16 = false,
               });
   }

   NIR_PASS(_,
            nir,
            nir_shader_intrinsics_pass,
            remove_printf,
            nir_metadata_control_flow,
            NULL);

   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_shader_in | nir_var_shader_out,
            NULL,
            NULL);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dead_write_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   pco_nir_opt(ctx, nir, data, true);

   NIR_PASS(_, nir, nir_opt_vectorize_io, nir_var_shader_in, false);

   /* Special case for frag coords:
    * - x,y come from (non-consecutive) special regs - always scalar.
    * - z,w are iterated and driver will make sure they're consecutive.
    *   - TODO: keep scalar for now, but add pass to vectorize.
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_,
               nir,
               nir_lower_io_to_scalar,
               nir_var_shader_in,
               frag_in_scalar_filter,
               nir);
   }

   pco_nir_opt(ctx, nir, data, true);

   if (pco_should_print_nir(nir)) {
      puts("after pco_lower_nir:");
      nir_print_shader(nir, stdout);
   }
}

static bool
lower_phi_with_undefs(nir_builder *b, nir_phi_instr *phi, UNUSED void *cb_data)
{
   bool progress = false;
   nir_foreach_phi_src (phi_src, phi) {
      if (nir_src_is_undef(phi_src->src)) {
         b->cursor = nir_after_block(phi_src->pred);
         nir_src_rewrite(&phi_src->src,
                         nir_imm_intN_t(b, 0, phi_src->src.ssa->bit_size));
         progress = true;
      }
   }

   return progress;
}

static bool
remat_load_const(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   if (instr->type != nir_instr_type_load_const)
      return false;

   nir_load_const_instr *nconst = nir_instr_as_load_const(instr);

   if (list_is_singular(&nconst->def.uses))
      return false;

   nir_foreach_use_safe (src, &nconst->def) {
      nir_instr *use_instr = nir_src_use_instr(src);
      b->cursor = nir_before_instr(use_instr);

      nir_def *remat_const = nir_build_imm(b,
                                           nconst->def.num_components,
                                           nconst->def.bit_size,
                                           nconst->value);

      nir_src_rewrite(src, remat_const);
   }

   nir_instr_remove(instr);

   return true;
}

/** Dependency classes of the intrinsics nir_schedule() does not order. */
enum sched_class {
   SCHED_CLASS_PIXOUT,
   SCHED_CLASS_SHARED,
};

/**
 * \brief Adds the dependencies of an intrinsic that nir_schedule() does not
 *        know of.
 *
 * Accesses to pixel outputs and tile buffers keep their order among
 * themselves and with the ISP feedback, which pco_nir_pfo() puts before the
 * first output write, as pco's own passes keep it (pixout_access_can_move()):
 * nir_schedule() orders store_output with nothing but discards. The vertex
 * emits and primitive ends of geometry shaders keep their order with the
 * output writes, as each emit takes the outputs written before it. Accesses
 * to shared memory keep their order with the mutexes, so that usclib's
 * barrier reads its counter under the lock.
 *
 * \param[in] intr NIR intrinsic instruction.
 * \param[out] dep The dependency.
 * \param[in] data User data.
 * \return True if the intrinsic has a dependency.
 */
static bool sched_intrinsic_dep(nir_intrinsic_instr *intr,
                                nir_schedule_dependency *dep,
                                UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_output:
   case nir_intrinsic_load_output:
   case nir_intrinsic_frag_store_pco:
   case nir_intrinsic_dummy_load_store_pco:
   case nir_intrinsic_flush_tile_buffer_pco:
   case nir_intrinsic_dma_st_tiled_pco:
   case nir_intrinsic_isp_feedback_pco:
   case nir_intrinsic_emitpix_pco:
   case nir_intrinsic_wop_pco:
   case nir_intrinsic_emit_vertex:
   case nir_intrinsic_end_primitive:
      dep->klass = SCHED_CLASS_PIXOUT;
      dep->type = NIR_SCHEDULE_WRITE_DEPENDENCY;
      return true;

   case nir_intrinsic_mutex_pco:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      dep->klass = SCHED_CLASS_SHARED;
      dep->type = NIR_SCHEDULE_WRITE_DEPENDENCY;
      return true;

   case nir_intrinsic_load_shared:
      dep->klass = SCHED_CLASS_SHARED;
      dep->type = NIR_SCHEDULE_READ_DEPENDENCY;
      return true;

   default:
      return false;
   }
}

/**
 * \brief Returns the delay of an instruction for nir_schedule().
 *
 * Samples and loads from memory get long delays, as nir_schedule() gives
 * textures and memory loads when the driver gives none, so that they are
 * issued early and the waits for their data, placed by pco_schedule_waits(),
 * come late. Uniform buffer loads mostly read shared registers, and shared
 * memory is in coefficient registers, so they get none.
 *
 * \param[in] instr NIR instruction.
 * \param[in] data User data.
 * \return The delay.
 */
static unsigned sched_instr_delay(nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return 1;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_decl_reg:
   case nir_intrinsic_load_reg:
   case nir_intrinsic_store_reg:
      return 0;

   case nir_intrinsic_smp_pco:
   case nir_intrinsic_smp_coeffs_pco:
   case nir_intrinsic_smp_raw_pco:
      return 100;

   case nir_intrinsic_dma_ld_pco:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_global_2x32:
   case nir_intrinsic_load_scratch:
      return 50;

   default:
      return 1;
   }
}

/**
 * \brief Moves the arithmetic that only computes a value for an instruction
 *        to just before it, within the block.
 *
 * \param[in] def The value.
 * \param[in] user Its only user.
 * \param[in] depth How many more levels to follow.
 * \return True if an instruction was moved.
 */
static bool
sink_single_use_alu(nir_def *def, nir_instr *user, unsigned depth)
{
   nir_instr *instr = nir_def_instr(def);

   if (!depth || instr->type != nir_instr_type_alu ||
       instr->block != user->block || !list_is_singular(&def->uses) ||
       nir_src_use_instr(list_first_entry(&def->uses, nir_src, use_link)) !=
          user) {
      return false;
   }

   bool progress = false;
   if (instr->node.next != &user->node) {
      nir_instr_move(nir_before_instr(user), instr);
      progress = true;
   }

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s)
      progress |= sink_single_use_alu(alu->src[s].src.ssa, instr, depth - 1);

   return progress;
}

/**
 * \brief Checks whether a value is a short chain of arithmetic, cheap to
 *        compute again where it is used.
 *
 * \param[in] def The value.
 * \param[in] depth How many more levels to follow.
 * \param[in,out] count The ALU instructions counted so far.
 * \return True if the value can be computed again.
 */
static bool can_remat_address(nir_def *def, unsigned depth, unsigned *count)
{
   nir_instr *instr = nir_def_instr(def);

   /* The values it starts from, a buffer address in push constants or one
    * loaded from memory, are used again as they are: one such address kept
    * live costs less than every address computed from it.
    */
   if (instr->type != nir_instr_type_alu)
      return true;

   if (!depth || ++*count > 32)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
      if (!can_remat_address(alu->src[s].src.ssa, depth - 1, count))
         return false;
   }

   return true;
}

/**
 * \brief Computes a value that can_remat_address() accepts again, before an
 *        instruction.
 *
 * \param[in] shader NIR shader.
 * \param[in] def The value.
 * \param[in] user The instruction to put the copy before.
 * \return The copy.
 */
static nir_def *
remat_address(nir_shader *shader, nir_def *def, nir_instr *user)
{
   nir_instr *instr = nir_def_instr(def);

   if (instr->type == nir_instr_type_load_const) {
      nir_instr *copy = nir_instr_clone(shader, instr);
      nir_instr_insert(nir_before_instr(user), copy);
      return &nir_instr_as_load_const(copy)->def;
   }

   if (instr->type != nir_instr_type_alu)
      return def;

   nir_alu_instr *alu = nir_instr_as_alu(nir_instr_clone(shader, instr));
   nir_instr_insert(nir_before_instr(user), &alu->instr);

   for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
      nir_src_rewrite(&alu->src[s].src,
                      remat_address(shader, alu->src[s].src.ssa, &alu->instr));
   }

   return &alu->def;
}

/**
 * \brief Puts the address arithmetic of global memory accesses back before
 *        the accesses.
 *
 * nir_schedule() counts constants as live values, so the 64-bit additions of
 * constant offsets to a buffer address look to it as if they freed
 * registers, and under pressure it issues them all first: a shader reading
 * many members through a physical storage buffer pointer then kept hundreds
 * of addresses of two registers each live, more than register allocation
 * could spill (dEQP-VK.ssbo.phys.layout.random.scalar.3).
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
static bool pco_nir_sink_global_addresses(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader) {
      bool impl_progress = false;

      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            unsigned addr_src;

            switch (intr->intrinsic) {
            case nir_intrinsic_load_global_2x32:
            case nir_intrinsic_global_atomic_2x32:
            case nir_intrinsic_global_atomic_swap_2x32:
               addr_src = 0;
               break;

            case nir_intrinsic_store_global_2x32:
               addr_src = 1;
               break;

            default:
               continue;
            }

            nir_src *addr = &intr->src[addr_src];
            unsigned count = 0;

            /* Parts of an address shared with accesses elsewhere, as CSE
             * leaves those of a load and a later store of the same member,
             * would stay live in between: compute the address again here,
             * from the push constants it starts from.
             */
            if (can_remat_address(addr->ssa, 16, &count)) {
               nir_src_rewrite(addr, remat_address(shader, addr->ssa, instr));
               impl_progress = true;
            }

            impl_progress |= sink_single_use_alu(addr->ssa, instr, 8);
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

/**
 * \brief Runs post-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
void pco_postprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   bool internal = nir->info.internal;

   nir_move_options move_options = nir_move_const_undef | nir_move_copies |
                                   nir_move_comparisons | nir_move_alu;
   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   NIR_PASS(_, nir, pco_nir_opt_vector_extracts);

   /* Before the late optimizations and the preamble, so that they see the
    * parts of arithmetic chains that are common or uniform.
    */
   nir_opt_reassociate_loop(nir,
                            nir_reassociate_cse_heuristic |
                               nir_reassociate_scalar_math);

   NIR_PASS(_, nir, pco_nir_fuse_divergent_products);

   bool progress;
   do {
      progress = false;

      NIR_PASS(_, nir, nir_opt_algebraic_late);
      NIR_PASS(_, nir, pco_nir_lower_algebraic_late);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
      NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
   } while (progress);

   NIR_PASS(_, nir, nir_opt_uadd_carry, 32);

   pco_nir_opt(ctx, nir, data, false);

   /* The parameter loads of emulated tessellation name shared registers from
    * the first, where the preamble's are counted from the preamble's own.
    */
   if (!internal && !PCO_DEBUG(NO_PREAMBLE) &&
       !data->common.poly_params.count &&
       (nir->info.stage == MESA_SHADER_FRAGMENT ||
        nir->info.stage == MESA_SHADER_VERTEX)) {
      progress = false;
      NIR_PASS(progress, nir, pco_nir_opt_preamble, data);
      if (progress) {
         /* What the preamble took out of a branch can leave it empty, and
          * removing it can leave the branch that computed its condition empty.
          */
         NIR_PASS(_, nir, nir_opt_copy_prop);
         do {
            progress = false;
            NIR_PASS(_, nir, nir_opt_dce);
            NIR_PASS(progress, nir, nir_opt_dead_cf);
         } while (progress);
      }
   }

   /* After the last nir_opt_peephole_select(), which would turn the branches
    * back into selects.
    */
   if (!PCO_DEBUG(NO_BRANCH_SELECTS)) {
      progress = false;
      NIR_PASS(progress, nir, pco_nir_branch_selects);
      if (progress)
         NIR_PASS(_, nir, nir_opt_dce);
   }

   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);

   /* Temporary: lower phi undefs to zero because at this stage we don't want to
    * lower *all* undefs to zero, but still want to avoid undefined behaviour...
    */
   nir_shader_phi_pass(nir,
                       lower_phi_with_undefs,
                       nir_metadata_control_flow,
                       NULL);

   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_move_vec_src_uses_to_dest, false);
   NIR_PASS(_, nir, nir_opt_dce);

   progress = false;
   NIR_PASS(progress, nir, nir_opt_rematerialize_compares);
   if (progress)
      NIR_PASS(_, nir, nir_opt_dce);

   if (!PCO_DEBUG(NO_NIR_SCHED)) {
      const nir_schedule_options schedule_options = {
         .threshold = 24,
         .intrinsic_cb = sched_intrinsic_dep,
         .instr_delay_cb = sched_instr_delay,
      };
      NIR_PASS(_, nir, nir_schedule, &schedule_options);

      /* nir_schedule() counts constants as live values, which pco folds into
       * the instructions that use them, so a uniform buffer load at a
       * constant offset looks to it as if it freed registers, and under
       * pressure it issues all of them first. Put them and the constants back
       * before their first use.
       */
      NIR_PASS(_, nir, nir_opt_move, nir_move_load_ubo | nir_move_const_undef);
      NIR_PASS(_, nir, pco_nir_sink_global_addresses);
   }

   NIR_PASS(_, nir, nir_trivialize_registers);

   if (!internal) {
      nir_shader_instructions_pass(nir,
                                   remat_load_const,
                                   nir_metadata_none,
                                   NULL);
   }

   /* Re-index everything. */
   nir_foreach_function_with_impl (_, impl, nir) {
      nir_index_blocks(impl);
      nir_index_instrs(impl);
      nir_index_ssa_defs(impl);
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   gather_data(nir, data);

   if (pco_should_print_nir(nir)) {
      puts("after pco_postprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}
