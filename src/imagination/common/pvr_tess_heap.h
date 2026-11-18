/*
 * Copyright © 2026 Constantino
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_TESS_HEAP_H
#define PVR_TESS_HEAP_H

#include "compiler/libcl/libcl.h"

/* What follows the struct poly_heap in the header of the tessellation heap,
 * between the driver and the tessellation kernels: the size the heap takes at
 * its next reset, which the driver raises as it grows the heap, and the most
 * that a draw asked of the heap that did not fit, from which it grows.
 */
struct pvr_tess_heap_ext {
   uint32_t size;
   uint32_t wanted;
};

#endif /* PVR_TESS_HEAP_H */
