/*
 * Copyright © 2026 Constantino
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_XFB_SUSPEND_H
#define PDSC_XFB_SUSPEND_H

#include "common/pvr_iface.h"
#include "common/pvr_limits.h"
#include "pdsc/pdsc.h"
#include "pdsc/pdsc_internal.h"
#include "pdsc/programs/pdsc_xfb_view.h"
#include "util/macros.h"

#include <stdint.h>
#include <stdio.h>

/* The state update program that ends a graphics sub command inside a
 * transform feedback segment. A geometry job does not hand its persistent
 * temps on to the next, so this stores those of each buffer group, the
 * sources 0, 1 and 3 of its STMs, where the init program loads them from:
 * the next sub command resumes the segment with them. Each store is skipped
 * where its patch is zero.
 */
static inline pdsc_program *pdsc_xfb_suspend_gen(void *mem_ctx,
                                                 enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "xfb_suspend");

   pdsc_xfb_view_guard(p);

   char buf[64];

   pdsc_ref so_ptemps64[PVR_XFB_MAX_PTEMPS_SETS];
   for (uint32_t i = 0; i < ARRAY_SIZE(so_ptemps64); i++) {
      snprintf(buf, sizeof(buf), "so_ptemps64_%u", i * 2);
      so_ptemps64[i] = pdsc_decl_ptemp64(p, buf, i * 2, true);
   }

   ALLOC_TEMP64(p, tzero);
   pdsc_limm(p, pdsc_ref_lo32(tzero), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(tzero), pdsc_ref_imm(0));

   ALLOC_TEMP32_ARRAY(p, group, PVR_XFB_PTEMP_ENTRIES_PER_VARYING * 2);

   for (uint32_t g = 0; g < PVR_XFB_MAX_BUFFERS; g++) {
      for (uint32_t e = 0; e < PVR_XFB_PTEMP_ENTRIES_PER_VARYING; e++) {
         const pdsc_ref ptemp =
            so_ptemps64[g * PVR_XFB_PTEMP_ENTRIES_PER_VARYING + e];

         pdsc_mov32(p, pdsc_ref_elem32(group, e * 2), pdsc_ref_lo32(ptemp));
         pdsc_mov32(p, pdsc_ref_elem32(group, e * 2 + 1), pdsc_ref_hi32(ptemp));
      }

      pdsc_instr_t cmp =
         pdsc_cmp(p, tzero, pdsc_ref_null(), .cop = PDSC_COP_NE);
      pdsc_setc(p, PDSC_PRED_P0);
      pdsc_instr_t st = pdsc_st(p,
                                pdsc_ref_elem32(group, 0),
                                PVR_XFB_SUSPEND_REF_ID_PTEMPS_ST_SRC0_0 + g,
                                PVR_XFB_SUSPEND_PATCH_ID_PTEMPS_ST_SRC0_0 + g,
                                false,
                                .mods.cc = true);
      pdsc_src_set(p, cmp, 1, pdsc_src_get(p, st, 0));
      pdsc_wdf(p);
   }

   pdsc_halt(p);

   return p;
}

#endif /* PDSC_XFB_SUSPEND_H */
