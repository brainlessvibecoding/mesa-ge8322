/*
 * Copyright © 2026 Constantino
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_branch.c
 *
 * \brief PCO NIR pass that computes an operand of a select only where the
 *        select takes it.
 *
 * A shader that computes several costly values and then selects one of them
 * by a condition of each pixel, such as GSK's distance to a rounded rectangle
 * (the distance to each of the four corner ellipses, of which a pixel uses the
 * one of the corner it lies in), computes all of them for every pixel. Where a
 * value is used by the select alone, the code that computes it moves into a
 * branch on the select's condition, and the select becomes a phi: tasks in
 * which no instance takes the value skip that code.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "pco_internal.h"
#include "util/set.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>

/* pco predicates if bodies of up to this many instructions instead of
 * branching over them, so smaller code gains nothing from a branch.
 */
#define PCO_NIR_BRANCH_MIN_INSTRS 16

struct branch_state {
   /* The direct children of the CF list that holds the select. */
   struct set *children;
   /* The candidate parts of that list that compute the operand: instructions
    * of its blocks and its ifs and loops (with the phis after them).
    */
   struct set *units;
   struct util_dynarray worklist;
   nir_alu_instr *sel;
   unsigned src;
};

/**
 * \brief Returns the part of the select's CF list that holds an instruction.
 *
 * \param[in] state Pass state.
 * \param[in] instr NIR instruction.
 * \return The instruction if it is in a block of the list (but for the phis
 *         after an if or a loop, which are the if's or the loop's), the if or
 *         loop of the list that holds it otherwise, or NULL if it is outside
 *         the list.
 */
static void *unit_of(const struct branch_state *state, nir_instr *instr)
{
   nir_cf_node *node = &instr->block->cf_node;

   while (!_mesa_set_search(state->children, node)) {
      node = node->parent;
      if (!node)
         return NULL;
   }

   if (node->type != nir_cf_node_block)
      return node;

   if (instr->type != nir_instr_type_phi)
      return instr;

   /* The phis after an if or a loop are the if's or the loop's. */
   nir_cf_node *prev = nir_cf_node_prev(node);
   return prev && prev->type != nir_cf_node_block ? prev : NULL;
}

/* An instruction unit is in a block of the list, a CF node unit is one of the
 * list's children.
 */
/* The exec_list that holds a node. */
static struct exec_list *list_of(struct exec_node *node)
{
   while (!exec_node_is_head_sentinel(node))
      node = node->prev;

   return exec_node_data(struct exec_list, node, head_sentinel);
}

static bool unit_is_instr(const struct branch_state *state, const void *unit)
{
   return !_mesa_set_search(state->children, unit);
}

static bool instr_movable(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
      return true;

   case nir_instr_type_tex:
      return !nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(instr));

   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_preamble:
         return true;

      default:
         return false;
      }

   default:
      return false;
   }
}

static bool cf_movable(nir_cf_node *node)
{
   nir_foreach_block_in_cf_node (block, node) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_jump) {
            /* A loop's own breaks and continues move with it. */
            nir_jump_type type = nir_instr_as_jump(instr)->type;
            if (node->type == nir_cf_node_loop &&
                (type == nir_jump_break || type == nir_jump_continue)) {
               continue;
            }

            return false;
         }

         if (!instr_movable(instr))
            return false;
      }
   }

   return true;
}

static void push_def(struct branch_state *state, nir_def *def)
{
   util_dynarray_append_typed(&state->worklist, nir_def *, def);
}

static bool push_src(nir_src *src, void *data)
{
   push_def(data, src->ssa);
   return true;
}

/**
 * \brief Collects the parts of the list that could compute the operand: the
 *        one that defines it, and those that define their sources.
 */
static void collect(struct branch_state *state)
{
   push_def(state, state->sel->src[state->src].src.ssa);

   while (util_dynarray_num_elements(&state->worklist, nir_def *)) {
      nir_def *def = util_dynarray_pop(&state->worklist, nir_def *);
      void *unit = unit_of(state, nir_def_instr(def));

      if (!unit || _mesa_set_search(state->units, unit))
         continue;

      if (unit_is_instr(state, unit)) {
         nir_instr *instr = unit;
         if (!instr_movable(instr))
            continue;

         _mesa_set_add(state->units, unit);
         nir_foreach_src (instr, push_src, state);
         continue;
      }

      nir_cf_node *node = unit;
      if (!cf_movable(node))
         continue;

      _mesa_set_add(state->units, unit);

      if (node->type == nir_cf_node_if)
         push_def(state, nir_cf_node_as_if(node)->condition.ssa);

      nir_foreach_block_in_cf_node (block, node) {
         nir_foreach_instr (instr, block)
            nir_foreach_src (instr, push_src, state);
      }

      nir_block *after = nir_cf_node_as_block(nir_cf_node_next(node));
      nir_foreach_phi (phi, after)
         nir_foreach_src (&phi->instr, push_src, state);
   }
}

/**
 * \brief Checks that every use of a value is in one of the candidate units or
 *        is the select's operand.
 */
static bool uses_in_units(const struct branch_state *state, nir_def *def)
{
   if (!def)
      return true;

   nir_foreach_use_including_if (use, def) {
      nir_instr *user;

      if (nir_src_is_if(use)) {
         /* The if's unit is the if, or the CF node of the list that holds
          * it; its condition is read in the block before it.
          */
         nir_if *nif = nir_src_use_if(use);
         nir_cf_node *node = &nif->cf_node;
         while (!_mesa_set_search(state->children, node)) {
            node = node->parent;
            if (!node)
               return false;
         }

         if (!_mesa_set_search(state->units, node))
            return false;

         continue;
      }

      user = nir_src_use_instr(use);
      if (user == &state->sel->instr) {
         if (use != &state->sel->src[state->src].src)
            return false;

         continue;
      }

      void *unit = unit_of(state, user);
      if (!unit || !_mesa_set_search(state->units, unit))
         return false;
   }

   return true;
}

static bool unit_exclusive(const struct branch_state *state, void *unit)
{
   if (unit_is_instr(state, unit))
      return uses_in_units(state, nir_instr_def(unit));

   nir_cf_node *node = unit;
   nir_foreach_block_in_cf_node (block, node) {
      nir_foreach_instr (instr, block) {
         if (!uses_in_units(state, nir_instr_def(instr)))
            return false;
      }
   }

   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(node));
   nir_foreach_phi (phi, after) {
      if (!uses_in_units(state, &phi->def))
         return false;
   }

   return true;
}

static unsigned instr_size(const nir_instr *instr)
{
   return instr->type == nir_instr_type_load_const ||
                instr->type == nir_instr_type_undef
             ? 0
             : 1;
}

static unsigned unit_size(const struct branch_state *state, void *unit)
{
   if (unit_is_instr(state, unit))
      return instr_size(unit);

   unsigned size = 0;
   nir_foreach_block_in_cf_node (block, (nir_cf_node *)unit) {
      nir_foreach_instr (instr, block)
         size += instr_size(instr);
   }

   return size;
}

/**
 * \brief Moves the computation of one operand of a select into a branch.
 *
 * \param[in,out] sel The select.
 * \param[in] src The operand (1 or 2).
 * \param[in] mem_ctx Memory context.
 * \return True if the select was replaced.
 */
static bool branch_select_src(nir_alu_instr *sel, unsigned src, void *mem_ctx)
{
   nir_def *val = sel->src[src].src.ssa;

   if (sel->src[src].swizzle[0] != 0 || val->num_components != 1 ||
       sel->src[0].swizzle[0] != 0 || sel->src[0].src.ssa->num_components != 1) {
      return false;
   }

   nir_cf_node *parent = sel->instr.block->cf_node.parent;
   struct exec_list *list = list_of(&sel->instr.block->cf_node.node);
   struct branch_state state = {
      .children = _mesa_pointer_set_create(mem_ctx),
      .units = _mesa_pointer_set_create(mem_ctx),
      .sel = sel,
      .src = src,
   };
   util_dynarray_init(&state.worklist, mem_ctx);

   foreach_list_typed (nir_cf_node, node, node, list) {
      assert(node->parent == parent);
      _mesa_set_add(state.children, node);
   }

   collect(&state);

   /* Leave out the units that have a value something else uses, until none is
    * left out.
    */
   bool removed;
   do {
      removed = false;
      set_foreach (state.units, entry) {
         if (!unit_exclusive(&state, (void *)entry->key)) {
            _mesa_set_remove(state.units, entry);
            removed = true;
         }
      }
   } while (removed);

   void *val_unit = unit_of(&state, nir_def_instr(val));
   if (!val_unit || !_mesa_set_search(state.units, val_unit))
      return false;

   unsigned size = 0;
   set_foreach (state.units, entry)
      size += unit_size(&state, (void *)entry->key);

   if (size <= PCO_NIR_BRANCH_MIN_INSTRS)
      return false;

   /* The units in program order. */
   void **units = ralloc_array(mem_ctx, void *, state.units->entries);
   unsigned num_units = 0;
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr (instr, nir_cf_node_as_block(node)) {
            if (instr->type != nir_instr_type_phi &&
                _mesa_set_search(state.units, instr)) {
               units[num_units++] = instr;
            }
         }
      } else if (_mesa_set_search(state.units, node)) {
         units[num_units++] = node;
      }
   }
   assert(num_units == state.units->entries);

   nir_builder b = nir_builder_at(nir_before_instr(&sel->instr));
   nir_def *other = nir_mov_alu(&b, sel->src[3 - src], 1);

   nir_if *nif = nir_push_if(&b, sel->src[0].src.ssa);
   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);

   struct exec_list *body = src == 1 ? &nif->then_list : &nif->else_list;
   for (unsigned u = 0; u < num_units; ++u) {
      if (unit_is_instr(&state, units[u])) {
         nir_instr_move(nir_after_cf_list(body), units[u]);
         continue;
      }

      /* With the phis after it. */
      nir_cf_node *node = units[u];
      nir_cursor end =
         nir_after_phis(nir_cf_node_as_block(nir_cf_node_next(node)));

      nir_cf_list extracted;
      nir_cf_extract(&extracted, nir_before_cf_node(node), end);
      nir_cf_reinsert(&extracted, nir_after_cf_list(body));
   }

   b.cursor = nir_after_cf_node(&nif->cf_node);
   nir_def *phi = src == 1 ? nir_if_phi(&b, val, other)
                           : nir_if_phi(&b, other, val);
   nir_def_replace(&sel->def, phi);

   return true;
}

/**
 * \brief Computes costly operands of selects only where they are taken.
 *
 * Runs after the last nir_opt_peephole_select(), which would turn the new
 * branches back into selects.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_branch_selects(nir_shader *shader)
{
   bool progress = false;
   void *mem_ctx = ralloc_context(NULL);

   nir_foreach_function_impl (impl, shader) {
      bool impl_progress = false;
      struct util_dynarray sels;
      util_dynarray_init(&sels, mem_ctx);

      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bcsel && alu->def.num_components == 1)
               util_dynarray_append_typed(&sels, nir_alu_instr *, alu);
         }
      }

      util_dynarray_foreach (&sels, nir_alu_instr *, psel) {
         if (branch_select_src(*psel, 1, mem_ctx) ||
             branch_select_src(*psel, 2, mem_ctx)) {
            impl_progress = true;
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   ralloc_free(mem_ctx);
   return progress;
}
