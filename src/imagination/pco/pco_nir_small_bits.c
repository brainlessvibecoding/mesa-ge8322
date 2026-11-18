/*
 * Copyright © 2026 Constantino
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_small_bits.c
 *
 * \brief 8- and 16-bit values in 32-bit registers.
 *
 * The USC loads only whole dwords, so 8- and 16-bit loads take the dwords
 * that hold the data and shift it out. Stores write whole dwords where they
 * cover them and bytes and halves elsewhere; stores to shared memory, which
 * is in dwords, become atomic and/or on the dword instead. The ALU then
 * works in 32 bits, and what is left of 8- and 16-bit values (conversions,
 * vectors, phis, constants) is carried in 32-bit values whose low bits are the
 * value; the bits above are left undefined, and every conversion to 32 bits
 * masks, sign extends or unpacks them.
 */

#include "nir.h"
#include "nir_builder.h"
#include "pco.h"
#include "pco_internal.h"
#include "util/hash_table.h"
#include "util/macros.h"

static nir_mem_access_size_align
mem_access_size_align(nir_intrinsic_op intrin,
                      uint8_t bytes,
                      uint8_t bit_size,
                      uint32_t align_mul,
                      uint32_t align_offset,
                      bool offset_is_const,
                      enum gl_access_qualifier access,
                      const void *cb_data)
{
   /* Accesses of dwords or more stay as they are, but for 64-bit ones aligned
    * to a dword only, which become dwords: NIR would write them as atomics,
    * which take a dword at most.
    */
   if (bit_size >= 32) {
      const bool dword_aligned_64 =
         bit_size == 64 && nir_combined_align(align_mul, align_offset) < 8;
      const unsigned access_bit_size = dword_aligned_64 ? 32 : bit_size;

      return (nir_mem_access_size_align){
         .num_components = MAX2(1, MIN2(bytes / (access_bit_size / 8), 4)),
         .bit_size = access_bit_size,
         .align = access_bit_size / 8,
         .shift = nir_mem_access_shift_method_scalar,
      };
   }

   unsigned num_dwords = MAX2(1, MIN2(DIV_ROUND_UP(bytes, 4), 4));

   /* A store writes whole dwords where it covers them. The rest of a store
    * to memory is a byte or a half at a time; of a store to shared memory or
    * scratch, which are accessed in dwords, one dword at a time, which
    * becomes atomic and/or on it, or a load and a store of it for scratch.
    */
   if (!nir_intrinsic_infos[intrin].has_dest) {
      uint32_t align = nir_combined_align(align_mul, align_offset);
      if (align >= 4 && bytes >= 4) {
         num_dwords = MIN2(bytes / 4, 4);
      } else if (intrin != nir_intrinsic_store_shared &&
                 intrin != nir_intrinsic_store_scratch) {
         unsigned unit = align >= 2 && bytes >= 2 ? 16 : 8;

         return (nir_mem_access_size_align){
            .num_components = 1,
            .bit_size = unit,
            .align = unit / 8,
            .shift = nir_mem_access_shift_method_scalar,
         };
      } else {
         num_dwords = 1;
      }
   }

   return (nir_mem_access_size_align){
      .num_components = num_dwords,
      .bit_size = 32,
      .align = 4,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

static unsigned lower_alu_bit_size(const nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);

   if (nir_op_infos[alu->op].is_conversion)
      return 0;

   if (alu->def.bit_size == 8 || alu->def.bit_size == 16)
      return 32;

   for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; s++) {
      unsigned src_bits = nir_src_bit_size(alu->src[s].src);
      if (src_bits == 8 || src_bits == 16)
         return 32;
   }

   return 0;
}

static bool is_small(unsigned bit_size)
{
   return bit_size == 8 || bit_size == 16;
}

/* The 32-bit values that carry an 8- or 16-bit one, with its size. */
static void set_carried(struct hash_table *carried, nir_def *def, unsigned bits)
{
   _mesa_hash_table_insert(carried, def, (void *)(uintptr_t)bits);
}

/* The size of the value a source holds: 8 or 16 for a carried one. */
static unsigned src_bits(struct hash_table *carried, nir_src *src)
{
   struct hash_entry *entry = _mesa_hash_table_search(carried, src->ssa);
   return entry ? (unsigned)(uintptr_t)entry->data : nir_src_bit_size(*src);
}

/* A 32-bit value from a carried 8- or 16-bit one. */
static nir_def *
widen(nir_builder *b, nir_def *src, unsigned src_bits, nir_alu_type type)
{
   switch (type) {
   case nir_type_int:
      return nir_ibfe_imm(b, src, 0, src_bits);
   case nir_type_uint:
      return nir_iand_imm(b, src, BITFIELD_MASK(src_bits));
   case nir_type_float:
      assert(src_bits == 16);
      return nir_channel(b, nir_unpack_half_2x16(b, src), 0);
   default:
      UNREACHABLE("");
   }
}

static bool
lower_conversion(nir_builder *b, struct hash_table *carried, nir_alu_instr *alu)
{
   unsigned dst_bits = alu->def.bit_size;
   unsigned in_bits = src_bits(carried, &alu->src[0].src);
   nir_alu_type src_type =
      nir_alu_type_get_base_type(nir_op_infos[alu->op].input_types[0]);
   nir_alu_type dst_type =
      nir_alu_type_get_base_type(nir_op_infos[alu->op].output_type);

   if (!is_small(dst_bits) && !is_small(in_bits))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);

   /* From a carried value: widen it to 32 bits first; from a boolean: its
    * 32-bit integer.
    */
   if (is_small(in_bits)) {
      src = widen(b, src, in_bits, src_type);
   } else if (src_type == nir_type_bool) {
      src = nir_b2i32(b, src);
      src_type = nir_type_int;
   }

   nir_def *res;
   if (!is_small(dst_bits)) {
      /* To 32 bits or more: the widened value, converted as the op says. */
      nir_op op = nir_type_conversion_op(src_type | 32,
                                         dst_type | dst_bits,
                                         nir_rounding_mode_undef);
      res = nir_build_alu(b, op, src, NULL, NULL, NULL);
   } else if (dst_type == nir_type_float) {
      assert(dst_bits == 16);
      if (src_type != nir_type_float)
         src = nir_build_alu(b,
                             nir_type_conversion_op(src_type | 32,
                                                    nir_type_float32,
                                                    nir_rounding_mode_undef),
                             src,
                             NULL,
                             NULL,
                             NULL);

      /* Rounded as the conversion or the shader asks, else to nearest. */
      bool rtz = alu->op == nir_op_f2f16_rtz ||
                 (alu->op != nir_op_f2f16_rtne &&
                  nir_is_rounding_mode_rtz(
                     b->shader->info.float_controls_execution_mode,
                     16));
      nir_def *zero = nir_imm_float(b, 0.0f);
      res = rtz ? nir_pack_half_2x16_rtz_split(b, src, zero)
                : nir_pack_half_2x16_split(b, src, zero);
   } else if (src_type == nir_type_float) {
      /* Float to a small integer: through the 32-bit integer. */
      res = nir_build_alu(b,
                          nir_type_conversion_op(nir_type_float32,
                                                 dst_type | 32,
                                                 nir_rounding_mode_undef),
                          src,
                          NULL,
                          NULL,
                          NULL);
   } else {
      /* Integer narrowing: the low bits are the value. */
      res = nir_mov(b, src);
   }

   if (is_small(dst_bits))
      set_carried(carried, res, dst_bits);

   nir_def_replace(&alu->def, res);
   return true;
}

static bool
lower_pack(nir_builder *b, struct hash_table *carried, nir_alu_instr *alu)
{
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *res;
   unsigned res_bits = 32;

   switch (alu->op) {
   case nir_op_unpack_32_2x16: {
      nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
      res = nir_vec2(b, x, nir_ushr_imm(b, x, 16));
      res_bits = 16;
      break;
   }

   case nir_op_unpack_32_2x16_split_x:
      res = nir_mov(b, nir_ssa_for_alu_src(b, alu, 0));
      res_bits = 16;
      break;

   case nir_op_unpack_32_2x16_split_y:
      res = nir_ushr_imm(b, nir_ssa_for_alu_src(b, alu, 0), 16);
      res_bits = 16;
      break;

   case nir_op_unpack_32_4x8: {
      nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
      res = nir_vec4(b,
                     x,
                     nir_ushr_imm(b, x, 8),
                     nir_ushr_imm(b, x, 16),
                     nir_ushr_imm(b, x, 24));
      res_bits = 8;
      break;
   }

   case nir_op_pack_32_2x16: {
      nir_def *v = nir_ssa_for_alu_src(b, alu, 0);
      res = nir_ior(b,
                    nir_iand_imm(b, nir_channel(b, v, 0), 0xffff),
                    nir_ishl_imm(b, nir_channel(b, v, 1), 16));
      break;
   }

   case nir_op_pack_32_2x16_split:
      res = nir_ior(b,
                    nir_iand_imm(b, nir_ssa_for_alu_src(b, alu, 0), 0xffff),
                    nir_ishl_imm(b, nir_ssa_for_alu_src(b, alu, 1), 16));
      break;

   case nir_op_pack_32_4x8: {
      nir_def *v = nir_ssa_for_alu_src(b, alu, 0);
      res = nir_iand_imm(b, nir_channel(b, v, 0), 0xff);
      for (unsigned c = 1; c < 4; c++)
         res = nir_ior(b,
                       res,
                       nir_ishl_imm(b,
                                    nir_iand_imm(b, nir_channel(b, v, c), 0xff),
                                    8 * c));
      break;
   }

   case nir_op_unpack_64_4x16: {
      nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *lo = nir_unpack_64_2x32_split_x(b, x);
      nir_def *hi = nir_unpack_64_2x32_split_y(b, x);
      res = nir_vec4(b,
                     lo,
                     nir_ushr_imm(b, lo, 16),
                     hi,
                     nir_ushr_imm(b, hi, 16));
      res_bits = 16;
      break;
   }

   case nir_op_pack_64_4x16: {
      nir_def *v = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *halves[2];
      for (unsigned h = 0; h < 2; h++) {
         halves[h] =
            nir_ior(b,
                    nir_iand_imm(b, nir_channel(b, v, 2 * h), 0xffff),
                    nir_ishl_imm(b, nir_channel(b, v, 2 * h + 1), 16));
      }
      res = nir_pack_64_2x32_split(b, halves[0], halves[1]);
      res_bits = 64;
      break;
   }

   case nir_op_pack_32_4x8_split:
      res = nir_iand_imm(b, nir_ssa_for_alu_src(b, alu, 0), 0xff);
      for (unsigned c = 1; c < 4; c++)
         res = nir_ior(b,
                       res,
                       nir_ishl_imm(b,
                                    nir_iand_imm(b,
                                                 nir_ssa_for_alu_src(b, alu, c),
                                                 0xff),
                                    8 * c));
      break;

   default:
      return false;
   }

   if (is_small(res_bits))
      set_carried(carried, res, res_bits);

   nir_def_replace(&alu->def, res);
   return true;
}

static bool
retype_instr(nir_builder *b, struct hash_table *carried, nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);

      if (lower_pack(b, carried, alu))
         return true;

      if (nir_op_infos[alu->op].is_conversion)
         return lower_conversion(b, carried, alu);

      /* Moves, vectors and selects of carried values carry them on. */
      if (is_small(alu->def.bit_size)) {
         set_carried(carried, &alu->def, alu->def.bit_size);
         alu->def.bit_size = 32;
         return true;
      }

      return false;
   }

   case nir_instr_type_phi: {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      if (!is_small(phi->def.bit_size))
         return false;

      set_carried(carried, &phi->def, phi->def.bit_size);
      phi->def.bit_size = 32;
      return true;
   }

   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      unsigned bits = lc->def.bit_size;
      if (!is_small(bits))
         return false;

      b->cursor = nir_before_instr(instr);
      nir_const_value vals[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < lc->def.num_components; c++)
         vals[c] = nir_const_value_for_uint(
            nir_const_value_as_uint(lc->value[c], bits),
            32);

      nir_def *res = nir_build_imm(b, lc->def.num_components, 32, vals);
      set_carried(carried, res, bits);
      nir_def_replace(&lc->def, res);
      return true;
   }

   case nir_instr_type_intrinsic: {
      /* A store of a carried value stores its low bits. */
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_store_ssbo &&
          intr->intrinsic != nir_intrinsic_store_global)
         return false;

      unsigned bits = src_bits(carried, &intr->src[0]);
      if (!is_small(bits) || nir_src_bit_size(intr->src[0]) != 32)
         return false;

      b->cursor = nir_before_instr(instr);
      nir_src_rewrite(&intr->src[0], nir_u2uN(b, intr->src[0].ssa, bits));
      return true;
   }

   case nir_instr_type_undef: {
      nir_undef_instr *undef = nir_instr_as_undef(instr);
      if (!is_small(undef->def.bit_size))
         return false;

      set_carried(carried, &undef->def, undef->def.bit_size);
      undef->def.bit_size = 32;
      return true;
   }

   default:
      return false;
   }
}

static bool retype_small_values(nir_function_impl *impl)
{
   bool progress = false;
   nir_builder b = nir_builder_create(impl);
   struct hash_table *carried = _mesa_pointer_hash_table_create(NULL);

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         progress |= retype_instr(&b, carried, instr);
      }
   }

   _mesa_hash_table_destroy(carried, NULL);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/**
 * \brief Lowers 8- and 16-bit memory access and values to 32 bits.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
static bool is_mem_store_or_atomic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      return true;

   default:
      return false;
   }
}

static unsigned count_atomics(nir_shader *shader)
{
   unsigned count = 0;

   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (is_mem_store_or_atomic(intr->intrinsic) &&
                nir_intrinsic_infos[intr->intrinsic].has_dest)
               count++;
         }
      }
   }

   return count;
}

/* An atomic on a dword that stores have left in the cache in lazy write-back
 * mode sees zeros in the bytes the stores did not write, and writes them back
 * (seen on a GE8322). Like the stores to a variable that atomics access, all
 * stores then write through, so that the atomics that store parts of a dword
 * see what is in memory; as buffers may alias, all of them.
 */
static bool write_through(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!is_mem_store_or_atomic(intr->intrinsic) ||
                !nir_intrinsic_has_access(intr) ||
                nir_intrinsic_access(intr) & ACCESS_COHERENT)
               continue;

            nir_intrinsic_set_access(intr,
                                     nir_intrinsic_access(intr) |
                                        ACCESS_COHERENT);
            progress = true;
         }
      }
   }

   return progress;
}

static const struct glsl_type *widen_io_type(const struct glsl_type *type)
{
   if (glsl_type_is_array(type)) {
      return glsl_array_type(widen_io_type(glsl_get_array_element(type)),
                             glsl_get_length(type),
                             glsl_get_explicit_stride(type));
   }

   if (glsl_type_is_struct(type)) {
      unsigned num_fields = glsl_get_length(type);
      struct glsl_struct_field *fields =
         malloc(num_fields * sizeof(*fields));

      for (unsigned i = 0; i < num_fields; i++) {
         fields[i] = *glsl_get_struct_field_data(type, i);
         fields[i].type = widen_io_type(fields[i].type);
      }

      const struct glsl_type *wide =
         glsl_struct_type(fields,
                          num_fields,
                          glsl_get_type_name(type),
                          glsl_struct_type_is_packed(type));
      free(fields);
      return wide;
   }

   switch (glsl_get_base_type(type)) {
   case GLSL_TYPE_FLOAT16:
      return glsl_simple_type(GLSL_TYPE_FLOAT,
                              glsl_get_vector_elements(type),
                              glsl_get_matrix_columns(type));
   case GLSL_TYPE_INT16:
      return glsl_simple_type(GLSL_TYPE_INT,
                              glsl_get_vector_elements(type),
                              glsl_get_matrix_columns(type));
   case GLSL_TYPE_UINT16:
      return glsl_simple_type(GLSL_TYPE_UINT,
                              glsl_get_vector_elements(type),
                              glsl_get_matrix_columns(type));
   default:
      return type;
   }
}

static nir_def *
convert_io_value(nir_builder *b, nir_def *value, unsigned bit_size, bool is_float, bool is_signed)
{
   if (is_float)
      return nir_f2fN(b, value, bit_size);

   return is_signed ? nir_i2iN(b, value, bit_size)
                    : nir_u2uN(b, value, bit_size);
}

static bool widen_io_access(nir_builder *b, nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_interp_deref_at_centroid:
   case nir_intrinsic_interp_deref_at_sample:
   case nir_intrinsic_interp_deref_at_offset:
   case nir_intrinsic_interp_deref_at_vertex:
   case nir_intrinsic_store_deref:
      break;
   default:
      return false;
   }

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!nir_deref_mode_is_one_of(deref, nir_var_shader_in | nir_var_shader_out))
      return false;

   enum glsl_base_type base_type = glsl_get_base_type(deref->type);
   bool is_float = base_type == GLSL_TYPE_FLOAT;
   bool is_signed = base_type == GLSL_TYPE_INT;

   if (intr->intrinsic == nir_intrinsic_store_deref) {
      nir_def *value = intr->src[1].ssa;
      if (value->bit_size != 16)
         return false;

      b->cursor = nir_before_instr(&intr->instr);
      nir_src_rewrite(&intr->src[1],
                      convert_io_value(b, value, 32, is_float, is_signed));
      return true;
   }

   if (intr->def.bit_size != 16)
      return false;

   intr->def.bit_size = 32;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *narrow =
      convert_io_value(b, &intr->def, 16, is_float, is_signed);
   nir_def_rewrite_uses_after(&intr->def, narrow);
   return true;
}

/**
 * \brief Widens 16-bit shader inputs and outputs to 32 bits.
 *
 * Varyings are iterated, vertex attributes fetched and pixel outputs packed
 * in dwords, so 16-bit inputs and outputs take a dword per component, and
 * accesses convert from and to 16 bits.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_widen_16bit_io(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_variable_with_modes (var,
                                    shader,
                                    nir_var_shader_in | nir_var_shader_out) {
      const struct glsl_type *wide = widen_io_type(var->type);
      if (wide != var->type) {
         var->type = wide;
         progress = true;
      }
   }

   if (!progress)
      return false;

   nir_foreach_function_impl (impl, shader) {
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *deref = nir_instr_as_deref(instr);
               if (nir_deref_mode_is_one_of(deref,
                                            nir_var_shader_in |
                                               nir_var_shader_out)) {
                  deref->type = widen_io_type(deref->type);
               }
            } else if (instr->type == nir_instr_type_intrinsic) {
               widen_io_access(&b, nir_instr_as_intrinsic(instr));
            }
         }
      }

      nir_progress(true, impl, nir_metadata_control_flow);
   }

   return true;
}

bool pco_nir_lower_small_bits(nir_shader *shader)
{
   bool progress = false;

   const nir_lower_mem_access_bit_sizes_options mem_options = {
      .callback = mem_access_size_align,
      .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_global |
               nir_var_mem_constant | nir_var_mem_push_const |
               nir_var_mem_shared |
               nir_var_function_temp | nir_var_shader_temp,
      .may_lower_unaligned_stores_to_atomics = true,
   };
   unsigned num_atomics = count_atomics(shader);
   NIR_PASS(progress, shader, nir_lower_mem_access_bit_sizes, &mem_options);
   if (count_atomics(shader) != num_atomics)
      progress |= write_through(shader);

   NIR_PASS(progress, shader, nir_lower_bit_size, lower_alu_bit_size, NULL);

   nir_foreach_function_impl (impl, shader)
      progress |= retype_small_values(impl);

   return progress;
}
