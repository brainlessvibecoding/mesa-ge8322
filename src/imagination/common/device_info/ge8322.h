/*
 * Copyright © 2026 Constantino
 *
 * SPDX-License-Identifier: MIT
 */

/* GE8322 (22.86.104.218) running its own firmware (DDK 1.13, rgx.fw.22.86.104.218): the features of GE8320,
 * the same core design, and the enhancements and quirks as the GE8320 firmware gives them. That firmware
 * leaves the sample position of 3D transfers at 0, the pixel corner, where the GE8320 firmware has the centre.
 */

#ifndef GE8322_H
#define GE8322_H

#include <stdbool.h>

#include "pvr_device_info.h"
#include "device_info/ge8320.h"

#define PVR_DEVICE_IDENT_22_V_104_218 \
   .device_id = 0x22104218, .series_name = "Rogue", \
   .public_name = "GE8322", .arch = PVR_DEVICE_ARCH_ROGUE

static const struct pvr_device_features pvr_device_features_22_V_104_218 = {
   PVR_DEVICE_FEATURES_22_V_104
   .has_tq_corner_sample_pos = true,
};

static const struct pvr_device_info pvr_device_info_22_86_104_218 = {
   .ident = {
      PVR_DEVICE_IDENT_22_V_104_218,
      .b = 22,
      .v = 86,
      .n = 104,
      .c = 218,
   },
   .features = pvr_device_features_22_V_104_218,
   .enhancements = pvr_device_enhancements_22_87_104_18,
   .quirks = pvr_device_quirks_22_87_104_18,
};

#endif /* GE8322_H */
