/*
 * Copyright © 2026 Constantino
 * SPDX-License-Identifier: MIT
 */

#include "libcl.h"
#include "common/pvr_tess_heap.h"
#include "poly/cl/tessellator.h"

#define TESS_WG_SIZE 32

static inline global struct pvr_tess_heap_ext *
tess_heap_ext(global struct poly_heap *heap)
{
   return (global struct pvr_tess_heap_ext *)(heap + 1);
}

/* Records what a draw asked of the heap that did not fit, for the driver to
 * grow the heap; draws that run at the same time may each keep the other's
 * from being recorded, which only one of them needs.
 */
static inline void
tess_heap_want(global struct poly_heap *heap, uint64_t asked_B)
{
   global struct pvr_tess_heap_ext *ext = tess_heap_ext(heap);
   uint asked = (uint)min(asked_B, (uint64_t)0xffffffffu);

   if (asked > ext->wanted)
      ext->wanted = asked;
}

/* TODO: cl_global_id.x once the work group ID and the local invocation index
 * of precompiled kernels are hooked up.
 */
static inline uint
tess_global_id(void)
{
   uint local_invoc_index = nir_load_vtxin_pco(1, 0) & (TESS_WG_SIZE - 1);
   uint wg_id = nir_load_coeff_pco(1, 0);
   return nir_imad(wg_id, TESS_WG_SIZE, local_invoc_index);
}

KERNEL(TESS_WG_SIZE)
cs_tess_isoline_common(constant struct poly_tess_params *p, uint mode)
{
   uint patch = tess_global_id();

   /* The draw's prefix sum found no room for it in the heap. */
   if (mode == POLY_TESS_MODE_WITH_COUNTS && !p->index_buffer)
      return;

   if (patch < p->nr_patches)
      poly_tess_isoline_process(p, patch, mode);
}

KERNEL(TESS_WG_SIZE)
cs_tess_tri_common(constant struct poly_tess_params *p, uint mode)
{
   uint patch = tess_global_id();

   /* The draw's prefix sum found no room for it in the heap. */
   if (mode == POLY_TESS_MODE_WITH_COUNTS && !p->index_buffer)
      return;

   if (patch < p->nr_patches)
      poly_tess_tri_process(p, patch, mode);
}

KERNEL(TESS_WG_SIZE)
cs_tess_quad_common(constant struct poly_tess_params *p, uint mode)
{
   uint patch = tess_global_id();

   /* The draw's prefix sum found no room for it in the heap. */
   if (mode == POLY_TESS_MODE_WITH_COUNTS && !p->index_buffer)
      return;

   if (patch < p->nr_patches)
      poly_tess_quad_process(p, patch, mode);
}

/* The inclusive prefix sum of the per-patch counts of a large draw runs in
 * three steps over PREFIX_RUNS runs of patches: a work group of an invocation
 * a run sums each run in place (cs_tess_prefix_runs_common), one invocation
 * turns the runs' sums into their offsets (cs_tess_prefix_sum_common with
 * runs), and the work group adds each run's offset to its counts
 * (cs_tess_prefix_fixup_common).
 */
#define PREFIX_RUNS 32

/* The inclusive prefix sum of counts[begin, end) from sum; returns the last. */
static inline uint
prefix_sum_range(global uint32_t *counts, uint begin, uint end, uint sum)
{
   /* Four counts an iteration keep four loads in flight. */
   uint i = begin;

   for (; i + 4 <= end; i += 4) {
      uint c0 = counts[i];
      uint c1 = counts[i + 1];
      uint c2 = counts[i + 2];
      uint c3 = counts[i + 3];

      c0 += sum;
      c1 += c0;
      c2 += c1;
      c3 += c2;

      counts[i] = c0;
      counts[i + 1] = c1;
      counts[i + 2] = c2;
      counts[i + 3] = c3;
      sum = c3;
   }

   for (; i < end; ++i) {
      sum += counts[i];
      counts[i] = sum;
   }

   return sum;
}

static inline void
prefix_run(constant struct poly_tess_params *p, uint run, uint *begin,
           uint *end)
{
   uint per_run = (p->nr_patches + PREFIX_RUNS - 1) / PREFIX_RUNS;

   *begin = min(run * per_run, p->nr_patches);
   *end = min(*begin + per_run, p->nr_patches);
}

KERNEL(PREFIX_RUNS)
cs_tess_prefix_runs_common(constant struct poly_tess_params *p,
                           global uint32_t *runs)
{
   uint run = nir_load_vtxin_pco(1, 0) & (PREFIX_RUNS - 1);
   uint begin, end;

   prefix_run(p, run, &begin, &end);
   runs[run] = prefix_sum_range(p->counts, begin, end, 0);
}

KERNEL(PREFIX_RUNS)
cs_tess_prefix_fixup_common(constant struct poly_tess_params *p,
                            constant uint32_t *runs)
{
   uint run = nir_load_vtxin_pco(1, 0) & (PREFIX_RUNS - 1);
   uint offset = runs[run];
   uint begin, end;

   prefix_run(p, run, &begin, &end);

   global uint32_t *counts = p->counts;
   for (uint i = begin; i < end; ++i)
      counts[i] += offset;
}

/* Run as one invocation: the inclusive prefix sum of the per-patch index
 * counts, or with runs the offsets of the runs, then the index buffer
 * allocation and the indexed draw that consumes it.
 */
KERNEL(1)
cs_tess_prefix_sum_common(global struct poly_tess_params *p,
                          global uint32_t *runs)
{
   /* The work group is padded to a task. */
   if (nir_load_vtxin_pco(1, 0) != 0)
      return;

   /* The stores to the counts could alias the parameters, which the loop
    * would load again in each iteration: it reads them once.
    */
   uint nr_patches = p->nr_patches;
   uint sum = 0;

   if (runs) {
      for (uint run = 0; run < PREFIX_RUNS; ++run) {
         uint run_sum = runs[run];

         runs[run] = sum;
         sum += run_sum;
      }
   } else {
      sum = prefix_sum_range(p->counts, 0, nr_patches, 0);
   }

   uint32_t elsize_B = sizeof(uint32_t);
   global uint32_t *desc = p->out_draws;

   /* What the draw's points take at most: a patch of triangles has no more
    * points than triangles plus two (a planar triangulation), points and
    * isolines no more points than indices. If the heap cannot take the
    * indices and those, the draw is dropped rather than written past the heap.
    * Each allocation, the indices' and the points' of each patch, takes 16
    * bytes more to align itself.
    */
   uint64_t max_points = (p->points_mode || p->isolines)
                            ? sum
                            : sum / 3 + 2 * (uint64_t)nr_patches;
   uint64_t need_B = (uint64_t)sum * elsize_B +
                     max_points * sizeof(struct poly_tess_point) +
                     16 * ((uint64_t)nr_patches + 1) + 64;
   if (p->heap->bottom + need_B > p->heap->size) {
      tess_heap_want(p->heap, p->heap->bottom + need_B);
      p->index_buffer = 0;
      desc[0] = 0;
      desc[1] = 0;
      desc[2] = 0;
      desc[3] = 0;
      desc[4] = 0;
      return;
   }

   uint alloc_B = poly_heap_alloc_offs(p->heap, sum * elsize_B, 16);
   p->index_buffer = (global uint32_t *)(((uintptr_t)p->heap->base) + alloc_B);

   desc[0] = sum;                /* count */
   desc[1] = 1;                  /* instance_count */
   desc[2] = alloc_B / elsize_B; /* start */
   desc[3] = 0;                  /* index_bias */
   desc[4] = 0;                  /* start_instance */
}

/* Frees all that was allocated from the heap, and gives it the size that the
 * driver grew it to.
 */
KERNEL(1)
cs_tess_heap_reset_common(global struct poly_heap *heap)
{
   if (nir_load_vtxin_pco(1, 0) == 0) {
      heap->size = tess_heap_ext(heap)->size;
      heap->bottom = 0;
   }
}

/* For an indirect draw: reads its arguments, allocates its memory from the
 * heap, and writes the work group counts of the dispatches that make its
 * points, in groups of three: the vertex shader, the tessellation control
 * shader, the tessellator.
 */
KERNEL(1)
cs_tess_setup_indirect_common(global struct poly_tess_params *p,
                              global struct poly_vertex_params *vp,
                              global uint32_t *draw_params,
                              constant uint32_t *indirect,
                              global uint32_t *grids,
                              uint64_t index_buffer,
                              uint32_t index_buffer_range_el,
                              uint32_t index_size_B,
                              uint32_t tcs_patches_per_group)
{
   if (nir_load_vtxin_pco(1, 0) != 0)
      return;

   uint count = indirect[0];
   uint instance_count = indirect[1];
   uint first = indirect[2];
   uint first_vertex = index_size_B ? indirect[3] : first;
   uint first_instance = index_size_B ? indirect[4] : indirect[3];

   uint patches = count / p->input_patch_size;
   uint unrolled_patches = patches * instance_count;

   /* In 64 bits, as the arguments come from the application. */
   uint64_t alloc = 0;
   uint64_t tcs_out_offs = alloc;
   alloc += (uint64_t)unrolled_patches * p->tcs_stride_el * 4;
   uint64_t coord_allocs_offs = alloc;
   alloc += (uint64_t)unrolled_patches * 4;
   uint64_t counts_offs = alloc;
   alloc += (uint64_t)unrolled_patches * 4;
   uint64_t vs_out_offs = alloc;
   alloc += (uint64_t)count * instance_count *
            util_bitcount64(vp->outputs) * 16;

   /* A draw whose outputs do not fit the heap is left out, as the prefix sum
    * leaves out one whose indices do not: its shaders would write past the
    * sink behind the heap.
    */
   bool tried = alloc <= p->heap->size;
   uint offs = tried ? poly_heap_alloc_offs(p->heap, (uint)alloc, 16)
                     : p->heap->size;
   if (offs + alloc > p->heap->size) {
      /* Once tried, the heap's bottom has the allocation in it. */
      tess_heap_want(p->heap, p->heap->bottom + (tried ? 0 : alloc));
      p->patches_per_instance = 0;
      p->nr_patches = 0;

      for (uint i = 0; i < 9; ++i)
         grids[i] = 0;

      return;
   }

   global uchar *blob = p->heap->base + offs;

   p->tcs_buffer = (global float *)(blob + tcs_out_offs);
   p->coord_allocs = (global uint32_t *)(blob + coord_allocs_offs);
   p->counts = (global uint32_t *)(blob + counts_offs);
   p->patches_per_instance = patches;
   p->nr_patches = unrolled_patches;

   poly_vertex_params_set_draw(vp, count, instance_count);
   vp->output_buffer = (uintptr_t)(blob + vs_out_offs);

   /* Out of range the vertex shader reads the first index. */
   if (index_size_B) {
      vp->index_buffer = index_buffer;
      if (first < index_buffer_range_el)
         vp->index_buffer += (uint64_t)first * index_size_B;

      vp->index_buffer_range_el =
         poly_index_buffer_range_el(index_buffer_range_el, first);
   }

   draw_params[0] = first_vertex;
   draw_params[1] = first_instance;

   grids[0] = (count + TESS_WG_SIZE - 1) / TESS_WG_SIZE;
   grids[1] = instance_count;
   grids[2] = 1;

   grids[3] = (patches + tcs_patches_per_group - 1) / tcs_patches_per_group;
   grids[4] = instance_count;
   grids[5] = 1;

   grids[6] = (unrolled_patches + TESS_WG_SIZE - 1) / TESS_WG_SIZE;
   grids[7] = 1;
   grids[8] = 1;
}
