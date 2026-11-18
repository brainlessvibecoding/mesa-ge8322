/*
 * Copyright © 2026 Constantino
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_XFB_PG_H
#define PDSC_XFB_PG_H

#include "common/pvr_iface.h"
#include "common/pvr_limits.h"
#include "pdsc/pdsc.h"
#include "pdsc/pdsc_internal.h"
#include "pdsc/programs/pdsc_xfb_view.h"
#include "util/macros.h"

#include <stdint.h>

/* Primitives generated queries count with STMs of their own, which write
 * one dword of every primitive to an address they do not move on from, below
 * a limit that is never reached. An STM that ends a primitive counts it as
 * written, a test that ends one as needed: the test after the write makes the
 * count of primitives needed that of the primitives the last stage before the
 * rasterizer gives, whether transform feedback is active or not. The count
 * lives in the persistent temps PVR_XFB_PG_PTEMP_SRC0 and
 * PVR_XFB_PG_PTEMP_SRC1 for a graphics sub command; the store program adds it
 * to the query's result.
 */

/* The program the TA runs for each primitive while a primitives generated
 * query is active and transform feedback is not.
 */
static inline pdsc_program *pdsc_xfb_pg_count_gen(void *mem_ctx,
                                                  enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "xfb_pg_count");

   pdsc_xfb_view_guard(p);

   DECL_PTEMP64_ALIAS(p, pg_src0, PVR_XFB_PG_PTEMP_SRC0);
   DECL_PTEMP64_ALIAS(p, pg_src1, PVR_XFB_PG_PTEMP_SRC1);

   ALLOC_CONST32(p, src2, PVR_XFB_PG_COUNT_PATCH_ID_STM_SRC2);
   ALLOC_CONST64(p, src3_value, PVR_XFB_PG_COUNT_PATCH_ID_STM_SRC3);

   /* STM takes its source 3 from a temp. */
   ALLOC_TEMP64(p, src3);
   pdsc_mov64(p, src3, src3_value);

   pdsc_stm(p, pg_src0, pg_src1, src2, src3);
   pdsc_stm(p, pg_src0, pg_src1, src2, src3, .tst = true);

   pdsc_halt(p);

   return p;
}

/* The state update program that starts the count: it sets the counting
 * persistent temps up and, where their patches are not zero, zeroes the
 * query's result and availability.
 */
static inline pdsc_program *pdsc_xfb_pg_init_gen(void *mem_ctx,
                                                 enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "xfb_pg_init");

   pdsc_xfb_view_guard(p);

   DECL_PTEMP64_ALIAS(p, pg_src0, PVR_XFB_PG_PTEMP_SRC0);
   DECL_PTEMP64_ALIAS(p, pg_src1, PVR_XFB_PG_PTEMP_SRC1);

   ALLOC_CONST64(p, src0_value, PVR_XFB_PG_INIT_PATCH_ID_STM_SRC0);

   ALLOC_TEMP64(p, tzero);
   pdsc_limm(p, pdsc_ref_lo32(tzero), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(tzero), pdsc_ref_imm(0));

   ALLOC_TEMP32_ARRAY(p, zeros, 2);
   pdsc_limm(p, pdsc_ref_elem32(zeros, 0), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_elem32(zeros, 1), pdsc_ref_imm(0));

   pdsc_mov64(p, pg_src0, src0_value);
   pdsc_mov64(p, pg_src1, tzero);

   pdsc_instr_t cmp = pdsc_cmp(p, tzero, pdsc_ref_null(), .cop = PDSC_COP_NE);
   pdsc_setc(p, PDSC_PRED_P0);
   pdsc_instr_t st = pdsc_st(p,
                             pdsc_ref_elem32(zeros, 0),
                             PVR_XFB_PG_INIT_REF_ID_RESULT_ST_SRC0,
                             PVR_XFB_PG_INIT_PATCH_ID_RESULT_ST_SRC0,
                             false,
                             .mods.cc = true);
   pdsc_src_set(p, cmp, 1, pdsc_src_get(p, st, 0));
   pdsc_wdf(p);

   cmp = pdsc_cmp(p, tzero, pdsc_ref_null(), .cop = PDSC_COP_NE);
   pdsc_setc(p, PDSC_PRED_P0);
   st = pdsc_st(p,
                pdsc_ref_elem32(zeros, 1),
                PVR_XFB_PG_INIT_REF_ID_AVAILABILITY_ST_SRC0,
                PVR_XFB_PG_INIT_PATCH_ID_AVAILABILITY_ST_SRC0,
                false,
                .mods.cc = true);
   pdsc_src_set(p, cmp, 1, pdsc_src_get(p, st, 0));
   pdsc_wdf(p);

   pdsc_halt(p);

   return p;
}

/* The state update program that adds the primitives counted to the query's
 * result and starts the count again, each skipped where its patches are
 * zero, then marks the query available where that patch is not zero.
 */
static inline pdsc_program *pdsc_xfb_pg_store_gen(void *mem_ctx,
                                                  enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "xfb_pg_store");

   pdsc_xfb_view_guard(p);

   DECL_PTEMP64_ALIAS(p, pg_src1, PVR_XFB_PG_PTEMP_SRC1);

   ALLOC_TEMP64(p, tzero);
   pdsc_limm(p, pdsc_ref_lo32(tzero), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(tzero), pdsc_ref_imm(0));

   ALLOC_TEMP64(p, prev);
   pdsc_limm(p, pdsc_ref_lo32(prev), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(prev), pdsc_ref_imm(0));

   ALLOC_TEMP64(p, needed);
   ALLOC_TEMP32_ARRAY(p, result, 2);

   ALLOC_TEMP32(p, availability);
   pdsc_limm(p, availability, pdsc_ref_imm(1));

   pdsc_instr_t cmp = pdsc_cmp(p, tzero, pdsc_ref_null(), .cop = PDSC_COP_NE);
   pdsc_setc(p, PDSC_PRED_P0);
   pdsc_instr_t ld = pdsc_ld(p,
                             prev,
                             PVR_XFB_PG_STORE_REF_ID_RESULT_LD_DEST,
                             PVR_XFB_PG_STORE_PATCH_ID_RESULT_LD_SRC0,
                             false,
                             .mods.cc = true);
   pdsc_src_set(p, cmp, 1, pdsc_src_get(p, ld, 0));
   pdsc_wdf(p);

   /* The primitives needed are in the high dword of SRC1. */
   pdsc_mov32(p, pdsc_ref_lo32(needed), pdsc_ref_hi32(pg_src1));
   pdsc_limm(p, pdsc_ref_hi32(needed), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(prev), pdsc_ref_imm(0));
   pdsc_add64(p, prev, prev, needed);
   pdsc_mov32(p, pdsc_ref_elem32(result, 0), pdsc_ref_lo32(prev));
   pdsc_limm(p, pdsc_ref_elem32(result, 1), pdsc_ref_imm(0));

   cmp = pdsc_cmp(p, tzero, pdsc_ref_null(), .cop = PDSC_COP_NE);
   pdsc_setc(p, PDSC_PRED_P0);
   pdsc_instr_t st = pdsc_st(p,
                             pdsc_ref_elem32(result, 0),
                             PVR_XFB_PG_STORE_REF_ID_RESULT_ST_SRC0,
                             PVR_XFB_PG_STORE_PATCH_ID_RESULT_ST_SRC0,
                             false,
                             .mods.cc = true);
   pdsc_src_set(p, cmp, 1, pdsc_src_get(p, st, 0));
   pdsc_wdf(p);

   pdsc_mov64(p, pg_src1, tzero);

   cmp = pdsc_cmp(p, tzero, pdsc_ref_null(), .cop = PDSC_COP_NE);
   pdsc_setc(p, PDSC_PRED_P0);
   st = pdsc_st(p,
                availability,
                PVR_XFB_PG_STORE_REF_ID_AVAILABILITY_ST_SRC0,
                PVR_XFB_PG_STORE_PATCH_ID_AVAILABILITY_ST_SRC0,
                false,
                .mods.cc = true);
   pdsc_src_set(p, cmp, 1, pdsc_src_get(p, st, 0));
   pdsc_wdf(p);

   pdsc_halt(p);

   return p;
}

#endif /* PDSC_XFB_PG_H */
