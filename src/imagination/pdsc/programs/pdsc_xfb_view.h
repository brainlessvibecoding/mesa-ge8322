/*
 * Copyright © 2026 Constantino
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_XFB_VIEW_H
#define PDSC_XFB_VIEW_H

#include "common/pvr_iface.h"
#include "common/pvr_limits.h"
#include "pdsc/pdsc.h"
#include "pdsc/pdsc_internal.h"

#include <assert.h>

static_assert(PVR_XFB_VIEW_PTEMP < 32U, "the view's persistent temp fits");

/* Ends the program at once in a view of a layered render other than the
 * first, as PVR_XFB_VIEW_PTEMP says.
 */
static inline void pdsc_xfb_view_guard(pdsc_program *p)
{
   DECL_PTEMP32_ALIAS(p, view, PVR_XFB_VIEW_PTEMP);

   ALLOC_TEMP64(p, view64);
   pdsc_mov32(p, pdsc_ref_lo32(view64), view);
   pdsc_limm(p, pdsc_ref_hi32(view64), pdsc_ref_imm(0));

   ALLOC_TEMP64(p, vzero);
   pdsc_limm(p, pdsc_ref_lo32(vzero), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(vzero), pdsc_ref_imm(0));

   pdsc_cmp(p, view64, vzero, .cop = PDSC_COP_NE);
   pdsc_setc(p, PDSC_PRED_P0);
   pdsc_halt(p, .cc = true);
}

/* The state update program that each view of a render with transform
 * feedback or primitives generated queries runs before its control stream:
 * it sets PVR_XFB_VIEW_PTEMP to its patch, the view's index in a layered
 * render and 0 otherwise.
 */
static inline pdsc_program *pdsc_xfb_view_gen(void *mem_ctx,
                                              enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "xfb_view");

   DECL_PTEMP32_ALIAS(p, view, PVR_XFB_VIEW_PTEMP);
   ALLOC_CONST32(p, view_value, PVR_XFB_VIEW_PATCH_ID_INDEX);

   pdsc_mov32(p, view, view_value);

   pdsc_halt(p);

   return p;
}

#endif /* PDSC_XFB_VIEW_H */
