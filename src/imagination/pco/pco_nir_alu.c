/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_alu.c
 *
 * \brief PCO NIR per-ALU instruction pass.
 */
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builder_opcodes.h"
#include "compiler/nir/nir_opcodes.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "nir_defines.h"
#include "pco_internal.h"

/**
 * \brief Lowers ALU instructions with float_controls2 decorations.
 *
 * \param[in,out] b NIR builder.
 * \param[in,out] alu ALU instruction to lower.
 * \param[in,out] cb_data additional data.
 * \return True if the pass made progress.
 */
static bool
pco_nir_lower_alu_instr(nir_builder *b, nir_alu_instr *alu, void *cb_data)
{
   if (!nir_alu_instr_is_signed_zero_inf_nan_preserve(alu))
      return false;

   uint32_t old_fp_math_ctrl = b->fp_math_ctrl;
   switch (alu->op) {
   case nir_op_fsign:
      /* fsign of a zero is that zero, -0.0 included; equal to either zero,
       * the input is the result.
       */
      if (!nir_alu_instr_is_signed_zero_preserve(alu))
         break;

      b->fp_math_ctrl = alu->fp_math_ctrl;
      b->cursor = nir_after_instr(&alu->instr);
      nir_def *alu_src = nir_ssa_for_alu_src(b, alu, 0);
      unsigned bit_size = alu->def.bit_size;
      nir_def *fsign_sz = nir_bcsel(b,
                                    nir_feq(b,
                                            alu_src,
                                            nir_imm_floatN_t(b, 0.0, bit_size)),
                                    alu_src,
                                    &alu->def);
      alu->fp_math_ctrl &= ~nir_fp_preserve_signed_zero;
      nir_def_rewrite_uses_after(&alu->def, fsign_sz);
      b->fp_math_ctrl = old_fp_math_ctrl;
      return true;

   default:
      break;
   }

   return false;
}

/**
 * \brief Pass that lowers ALU instructions based on special conditions.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_alu(nir_shader *shader)
{
   return nir_shader_alu_pass(shader,
                              pco_nir_lower_alu_instr,
                              nir_metadata_control_flow,
                              NULL);
}

/** Dynamic vector extract found in a tree of selects. */
struct vector_extract {
   nir_alu_instr *root;
   nir_scalar index;
   nir_scalar elems[NIR_MAX_VEC_COMPONENTS];
   unsigned num_elems;
   nir_alu_instr *selects[NIR_MAX_VEC_COMPONENTS];
   unsigned num_selects;
   bool clamp_index;
};

/**
 * \brief Matches a select that splits the elements of a dynamic vector
 *        extract.
 *
 * nir_vector_extract() splits elements [lo, hi) at mid = lo + (hi - lo) / 2
 * with bcsel(ilt(index, mid), [lo, mid), [mid, hi)).
 *
 * \param[in] s Scalar to match.
 * \param[in] index The extract's index.
 * \param[in] mid Where the select should split the elements.
 * \param[out] lo_half Elements below mid.
 * \param[out] hi_half Elements from mid on.
 * \return True if the scalar is such a select.
 */
static bool match_extract_select(nir_scalar s,
                                 nir_scalar index,
                                 unsigned mid,
                                 nir_scalar *lo_half,
                                 nir_scalar *hi_half)
{
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_bcsel)
      return false;

   nir_scalar cond = nir_scalar_chase_alu_src(s, 0);
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_op op = nir_scalar_alu_op(cond);
   if (op != nir_op_ilt && op != nir_op_ige)
      return false;

   nir_scalar lhs = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar rhs = nir_scalar_chase_alu_src(cond, 1);
   if (!nir_scalar_equal(lhs, index) || !nir_scalar_is_const(rhs) ||
       nir_scalar_as_int(rhs) != mid) {
      return false;
   }

   *lo_half = nir_scalar_chase_alu_src(s, op == nir_op_ilt ? 1 : 2);
   *hi_half = nir_scalar_chase_alu_src(s, op == nir_op_ilt ? 2 : 1);

   return true;
}

/**
 * \brief Matches the subtree of a dynamic vector extract that selects
 *        elements [lo, hi).
 *
 * A scalar that is not a matching select is the value of all elements in
 * [lo, hi): for any index, the tree reaches the subtree whose range holds
 * the index clamped to [0, n), so the extract stays exact.
 *
 * \param[in] s Scalar to match.
 * \param[in] lo First element.
 * \param[in] hi Element past the last one.
 * \param[in,out] extract The extract.
 */
static void match_extract_subtree(nir_scalar s,
                                  unsigned lo,
                                  unsigned hi,
                                  struct vector_extract *extract)
{
   unsigned mid = lo + (hi - lo) / 2;
   nir_scalar lo_half;
   nir_scalar hi_half;

   if (hi - lo > 1 &&
       match_extract_select(s, extract->index, mid, &lo_half, &hi_half)) {
      extract->selects[extract->num_selects++] =
         nir_instr_as_alu(nir_def_instr(s.def));

      match_extract_subtree(lo_half, lo, mid, extract);
      match_extract_subtree(hi_half, mid, hi, extract);
      return;
   }

   for (unsigned u = lo; u < hi; ++u)
      extract->elems[u] = s;
}

/**
 * \brief Matches a dynamic vector extract at the root of a tree of selects.
 *
 * \param[in] alu The ALU instruction at the root.
 * \param[out] extract The extract.
 * \return True if the instruction is the root of such a tree.
 */
static bool match_vector_extract(nir_alu_instr *alu,
                                 struct vector_extract *extract)
{
   if (alu->op != nir_op_bcsel || alu->def.num_components != 1 ||
       alu->def.bit_size != 32) {
      return false;
   }

   nir_scalar root = nir_get_scalar(&alu->def, 0);
   nir_scalar cond = nir_scalar_chase_alu_src(root, 0);
   if (!nir_scalar_is_alu(cond) || (nir_scalar_alu_op(cond) != nir_op_ilt &&
                                    nir_scalar_alu_op(cond) != nir_op_ige)) {
      return false;
   }

   nir_scalar index = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar root_mid = nir_scalar_chase_alu_src(cond, 1);
   if (index.def->bit_size != 32 || nir_scalar_is_const(index) ||
       !nir_scalar_is_const(root_mid)) {
      return false;
   }

   /* The root splits n elements at n / 2, so n is 2 * mid or 2 * mid + 1;
    * take the one that matches more selects, the smaller one if both match
    * as many.
    */
   int64_t mid = nir_scalar_as_int(root_mid);
   if (mid < 1 || mid > NIR_MAX_VEC_COMPONENTS / 2)
      return false;

   *extract = (struct vector_extract){ 0 };
   for (unsigned n = 2 * mid; n <= 2 * mid + 1; ++n) {
      if (!nir_num_components_valid(n))
         continue;

      struct vector_extract candidate = {
         .root = alu,
         .index = index,
         .num_elems = n,
      };
      match_extract_subtree(root, 0, n, &candidate);

      if (candidate.num_selects > extract->num_selects)
         *extract = candidate;
   }

   return extract->num_selects > 0;
}

/**
 * \brief Returns whether two dynamic vector extracts read the same vector.
 *
 * \param[in] a First extract.
 * \param[in] b Second extract.
 * \return True if both extracts read the same vector.
 */
static bool extracts_share_vector(const struct vector_extract *a,
                                  const struct vector_extract *b)
{
   if (a->num_elems != b->num_elems)
      return false;

   for (unsigned u = 0; u < a->num_elems; ++u)
      if (!nir_scalar_equal(a->elems[u], b->elems[u]))
         return false;

   return true;
}

/**
 * \brief Returns whether an element is copied into the vector that an
 *        extract reads.
 *
 * Register allocation copies the vector sources that are not values of
 * their own in temporaries (constants, the channels of other vectors, the
 * inputs and shared registers that pco reads with a mov), and values that
 * feed more than one vector or one vector more than once, before each of
 * those uses.
 *
 * \param[in] extract The extract.
 * \param[in] u Element index.
 * \return True if the element is copied.
 */
static bool vector_elem_is_copied(const struct vector_extract *extract,
                                  unsigned u)
{
   nir_scalar s = extract->elems[u];

   for (unsigned v = 0; v < extract->num_elems; ++v)
      if (v != u && nir_scalar_equal(s, extract->elems[v]))
         return true;

   if (s.def->num_components > 1 || nir_scalar_is_const(s) ||
       nir_def_instr_type(s.def) == nir_instr_type_undef) {
      return true;
   }

   if (nir_def_instr_type(s.def) == nir_instr_type_intrinsic) {
      nir_intrinsic_op op = nir_scalar_intrinsic_op(s);
      if (op == nir_intrinsic_load_input || op == nir_intrinsic_load_preamble)
         return true;
   }

   nir_foreach_use (src, s.def) {
      nir_instr *instr = nir_src_use_instr(src);
      if (instr->type == nir_instr_type_alu &&
          nir_op_is_vec(nir_instr_as_alu(instr)->op)) {
         return true;
      }
   }

   return false;
}

/**
 * \brief Returns the number of copies that building an extract's vector
 *        costs.
 *
 * \param[in] extract The extract.
 * \return The number of copies.
 */
static unsigned vector_copies(const struct vector_extract *extract)
{
   /* A vector that exists already is read where it is. */
   nir_scalar first = extract->elems[0];
   bool existing = !nir_scalar_is_const(first) &&
                   first.def->num_components == extract->num_elems;
   for (unsigned u = 0; u < extract->num_elems; ++u) {
      existing &= extract->elems[u].def == first.def &&
                  extract->elems[u].comp == u;
   }

   if (existing)
      return 0;

   unsigned copies = 0;
   for (unsigned u = 0; u < extract->num_elems; ++u)
      copies += vector_elem_is_copied(extract, u);

   return copies;
}

/** State of the dynamic vector extract pass in a function. */
struct vector_extract_ctx {
   nir_builder b;
   struct vector_extract *extracts;

   /** Selects and comparisons of the trees replaced so far. */
   struct set *dead;

   /** Roots replaced so far, with their replacements. */
   struct hash_table *replaced;
};

/**
 * \brief Returns whether one extract's root comes before another's on every
 *        path to it, so that what is built before both is shared.
 *
 * Needs dominance and instruction indices.
 *
 * \param[in] a First extract.
 * \param[in] b Second extract.
 * \return True if a's root dominates b's.
 */
static bool root_dominates(const struct vector_extract *a,
                           const struct vector_extract *b)
{
   nir_block *block_a = a->root->instr.block;
   nir_block *block_b = b->root->instr.block;

   if (block_a == block_b)
      return a->root->instr.index < b->root->instr.index;

   return nir_block_dominates(block_a, block_b);
}

/**
 * \brief Returns whether a value's uses are all in one of two sets of
 *        instructions.
 *
 * \param[in] def The value.
 * \param[in] a First set.
 * \param[in] b Second set.
 * \return True if each use is in a or in b.
 */
static bool uses_all_in(nir_def *def, struct set *a, struct set *b)
{
   nir_foreach_use_including_if (src, def) {
      if (nir_src_is_if(src))
         return false;

      nir_instr *instr = nir_src_use_instr(src);
      if (!_mesa_set_search(a, instr) && !_mesa_set_search(b, instr))
         return false;
   }

   return true;
}

/**
 * \brief Returns the number of instruction groups that replacing extracts
 *        saves.
 *
 * The roots go, and with them the selects and comparisons whose uses all go,
 * except selects that are elements of the vectors, which read them.
 *
 * \param[in,out] ctx Pass context.
 * \param[in] list Indices of the extracts.
 * \param[in] count Number of extracts.
 * \param[in,out] dying Gets the instructions that go.
 * \return The number of groups saved.
 */
static unsigned extracts_saving(struct vector_extract_ctx *ctx,
                                const unsigned *list,
                                unsigned count,
                                struct set *dying)
{
   struct set *roots = _mesa_pointer_set_create(NULL);
   struct set *elems = _mesa_pointer_set_create(NULL);
   for (unsigned i = 0; i < count; ++i) {
      const struct vector_extract *extract = &ctx->extracts[list[i]];
      _mesa_set_add(roots, &extract->root->instr);

      for (unsigned s = 0; s < extract->num_selects; ++s)
         _mesa_set_add(dying, &extract->selects[s]->instr);

      for (unsigned u = 0; u < extract->num_elems; ++u)
         _mesa_set_add(elems, nir_def_instr(extract->elems[u].def));
   }

   bool changed;
   do {
      changed = false;
      set_foreach (dying, entry) {
         nir_instr *instr = (nir_instr *)entry->key;
         if (_mesa_set_search(roots, instr))
            continue;

         if (_mesa_set_search(elems, instr) ||
             !uses_all_in(nir_instr_def(instr), dying, ctx->dead)) {
            _mesa_set_remove(dying, entry);
            changed = true;
         }
      }
   } while (changed);

   unsigned saved = dying->entries;

   struct set *compares = _mesa_pointer_set_create(NULL);
   set_foreach (dying, entry) {
      nir_alu_instr *alu = nir_instr_as_alu((nir_instr *)entry->key);
      _mesa_set_add(compares, nir_def_instr(alu->src[0].src.ssa));
   }

   set_foreach (compares, entry) {
      nir_instr *instr = (nir_instr *)entry->key;
      if (uses_all_in(nir_instr_def(instr), dying, ctx->dead)) {
         _mesa_set_add(dying, instr);
         ++saved;
      }
   }

   _mesa_set_destroy(compares, NULL);
   _mesa_set_destroy(elems, NULL);
   _mesa_set_destroy(roots, NULL);

   return saved;
}

/**
 * \brief Returns the number of instruction groups that replacing extracts
 *        costs.
 *
 * Each extract writes the index register and reads through it, after the
 * index is clamped at zero where it can be negative, from its vector once
 * that is built. Extracts that read the same vector or the same index share
 * what an extract that comes before them on every path builds, as CSE then
 * leaves one copy of it.
 *
 * \param[in,out] ctx Pass context.
 * \param[in] list Indices of the extracts.
 * \param[in] count Number of extracts.
 * \return The number of groups it costs.
 */
static unsigned extracts_cost(struct vector_extract_ctx *ctx,
                              const unsigned *list,
                              unsigned count)
{
   unsigned cost = 0;

   for (unsigned i = 0; i < count; ++i) {
      const struct vector_extract *extract = &ctx->extracts[list[i]];
      bool builds_vector = true;
      bool clamps_index = extract->clamp_index;

      for (unsigned j = 0; j < count; ++j) {
         const struct vector_extract *other = &ctx->extracts[list[j]];
         if (j == i || !root_dominates(other, extract))
            continue;

         if (extracts_share_vector(other, extract))
            builds_vector = false;

         if (nir_scalar_equal(other->index, extract->index))
            clamps_index = false;
      }

      cost += 2;

      if (builds_vector)
         cost += vector_copies(extract);

      if (clamps_index)
         ++cost;
   }

   return cost;
}

/**
 * \brief Returns a scalar, or the replacement of the tree whose root it is.
 *
 * \param[in] replaced Roots replaced so far, with their replacements.
 * \param[in] s Scalar.
 * \return The scalar to use in its place.
 */
static nir_scalar replaced_scalar(struct hash_table *replaced, nir_scalar s)
{
   struct hash_entry *entry = _mesa_hash_table_search(replaced, s.def);
   return entry ? nir_get_scalar(entry->data, 0) : s;
}

/**
 * \brief Replaces the tree of selects of a dynamic vector extract with a
 *        vector_extract_pco intrinsic.
 *
 * Elements and the index can be the roots of other trees, replaced before.
 *
 * \param[in,out] ctx Pass context.
 * \param[in] extract The extract.
 */
static void replace_vector_extract(struct vector_extract_ctx *ctx,
                                   const struct vector_extract *extract)
{
   nir_builder *b = &ctx->b;

   nir_scalar elems[NIR_MAX_VEC_COMPONENTS];
   for (unsigned u = 0; u < extract->num_elems; ++u)
      elems[u] = replaced_scalar(ctx->replaced, extract->elems[u]);

   nir_scalar index = replaced_scalar(ctx->replaced, extract->index);

   nir_alu_instr *root = extract->root;
   b->cursor = nir_before_instr(&root->instr);

   nir_def *vec = nir_vec_scalars(b, elems, extract->num_elems);
   nir_def *index_def = nir_mov_scalar(b, index);
   if (extract->clamp_index)
      index_def = nir_imax(b, index_def, nir_imm_int(b, 0));

   nir_def *elem = nir_vector_extract_pco(b, vec, index_def);

   _mesa_hash_table_insert(ctx->replaced, &root->def, elem);
   nir_def_replace(&root->def, elem);
}

/**
 * \brief Replaces dynamic vector extracts if that saves instruction groups.
 *
 * \param[in,out] ctx Pass context.
 * \param[in] list Indices of the extracts.
 * \param[in] count Number of extracts.
 * \return True if the extracts were replaced.
 */
static bool try_replace_vector_extracts(struct vector_extract_ctx *ctx,
                                        const unsigned *list,
                                        unsigned count)
{
   struct set *dying = _mesa_pointer_set_create(NULL);
   bool replace =
      extracts_saving(ctx, list, count, dying) > extracts_cost(ctx, list, count);

   if (replace) {
      set_foreach (dying, entry)
         _mesa_set_add(ctx->dead, entry->key);

      for (unsigned i = 0; i < count; ++i)
         replace_vector_extract(ctx, &ctx->extracts[list[i]]);
   }

   _mesa_set_destroy(dying, NULL);

   return replace;
}

/**
 * \brief Pass that turns the select trees of dynamic vector extracts into
 *        vector_extract_pco intrinsics.
 *
 * A select and the comparison it tests take an instruction group each. A
 * vector_extract_pco takes two after register allocation, one more where its
 * index is clamped at zero, and copies to build its vector. Extracts that
 * read the same vector or test the same index are weighed together, then,
 * if that does not pay, those of each vector.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_opt_vector_extracts(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader) {
      struct util_dynarray extracts;
      util_dynarray_init(&extracts, NULL);
      struct set *matched = _mesa_pointer_set_create(NULL);
      struct hash_table *range_ht = _mesa_pointer_hash_table_create(NULL);

      /* Roots come after the selects they use. */
      nir_foreach_block_reverse (block, impl) {
         nir_foreach_instr_reverse (instr, block) {
            if (instr->type != nir_instr_type_alu ||
                _mesa_set_search(matched, instr)) {
               continue;
            }

            struct vector_extract extract;
            if (!match_vector_extract(nir_instr_as_alu(instr), &extract))
               continue;

            for (unsigned s = 0; s < extract.num_selects; ++s)
               _mesa_set_add(matched, &extract.selects[s]->instr);

            extract.clamp_index =
               nir_unsigned_upper_bound(shader, range_ht, extract.index) >
               INT32_MAX;

            util_dynarray_append(&extracts, extract);
         }
      }

      _mesa_hash_table_destroy(range_ht, NULL);

      unsigned num_extracts =
         util_dynarray_num_elements(&extracts, struct vector_extract);
      if (!num_extracts) {
         _mesa_set_destroy(matched, NULL);
         util_dynarray_fini(&extracts);
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_dominance);
      nir_index_instrs(impl);

      struct vector_extract_ctx ctx = {
         .b = nir_builder_create(impl),
         .extracts = extracts.data,
         .dead = _mesa_pointer_set_create(NULL),
         .replaced = _mesa_pointer_hash_table_create(NULL),
      };

      unsigned *list = malloc(2 * num_extracts * sizeof(*list));
      unsigned *sublist = list + num_extracts;
      BITSET_WORD *done = BITSET_CALLOC(num_extracts);
      bool impl_progress = false;

      for (unsigned u = 0; u < num_extracts; ++u) {
         if (BITSET_TEST(done, u))
            continue;

         /* The extracts linked to this one by vectors and indices. */
         unsigned count = 0;
         list[count++] = u;
         BITSET_SET(done, u);
         for (unsigned i = 0; i < count; ++i) {
            const struct vector_extract *extract = &ctx.extracts[list[i]];

            for (unsigned v = u + 1; v < num_extracts; ++v) {
               const struct vector_extract *other = &ctx.extracts[v];
               if (BITSET_TEST(done, v) ||
                   (!extracts_share_vector(extract, other) &&
                    !nir_scalar_equal(extract->index, other->index))) {
                  continue;
               }

               list[count++] = v;
               BITSET_SET(done, v);
            }
         }

         if (try_replace_vector_extracts(&ctx, list, count)) {
            impl_progress = true;
            continue;
         }

         /* Those of each vector on their own. */
         for (unsigned i = 0; i < count; ++i) {
            const struct vector_extract *extract = &ctx.extracts[list[i]];
            if (!extract->root)
               continue;

            unsigned subcount = 0;
            for (unsigned j = i; j < count; ++j) {
               struct vector_extract *other = &ctx.extracts[list[j]];
               if (other->root && extracts_share_vector(extract, other))
                  sublist[subcount++] = list[j];
            }

            bool replaced = subcount < count &&
                            try_replace_vector_extracts(&ctx, sublist, subcount);
            impl_progress |= replaced;

            for (unsigned j = 0; j < subcount; ++j)
               ctx.extracts[sublist[j]].root = NULL;
         }
      }

      free(done);
      free(list);
      _mesa_hash_table_destroy(ctx.replaced, NULL);
      _mesa_set_destroy(ctx.dead, NULL);
      _mesa_set_destroy(matched, NULL);
      util_dynarray_fini(&extracts);

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
