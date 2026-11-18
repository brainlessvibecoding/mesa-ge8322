/*
 * Copyright © 2026 Constantino
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_TESS_H
#define PVR_TESS_H

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "pvr_device.h"
#include "pvr_macros.h"
#include "pvr_types.h"

struct pvr_cmd_buffer;
struct pvr_sub_cmd_compute;

/* The tessellation heap's header: a struct poly_heap, then a struct
 * pvr_tess_heap_ext.
 */
#define PVR_TESS_HEAP_HEADER_SIZE 64U

/* The size of the tessellation heap at first, the one it keeps without the
 * winsys's vma_map_range, more than the tessellation cases of the Khronos
 * suites ask of it (11 MB at most); it grows by a factor of four up to the
 * largest size, as draws ask for more.
 */
#define PVR_TESS_HEAP_MIN_SIZE (64U * 1024U * 1024U)
#define PVR_TESS_HEAP_MAX_SIZE (256U * 1024U * 1024U)
#define PVR_TESS_HEAP_FIXED_SIZE (64U * 1024U * 1024U)

/* Job submissions after which a heap size whose chunk failed is tried again. */
#define PVR_TESS_HEAP_RETRY 256U

/* Behind the heap, where allocations that do not fit go (usclib is built with
 * POLY_HEAP_OVERFLOW_SINK): more than the points of one patch at the highest
 * tessellation level.
 */
#define PVR_TESS_HEAP_SINK_SIZE (64U * 1024U)

/* The runs of the prefix sum of the patches' index counts
 * (cs_tess_prefix_runs_common), and the patches a direct draw has at least
 * for them; fewer are summed in one go.
 */
#define PVR_TESS_PREFIX_RUNS 32U
#define PVR_TESS_PREFIX_RUN_MIN_PATCHES 256U

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(device_init_tess)(struct pvr_device *device);
#   define pvr_arch_device_init_tess PVR_PER_ARCH(device_init_tess)

void PVR_PER_ARCH(device_finish_tess)(struct pvr_device *device);
#   define pvr_arch_device_finish_tess PVR_PER_ARCH(device_finish_tess)

void PVR_PER_ARCH(tess_heap_grow)(struct pvr_device *device);
#   define pvr_arch_tess_heap_grow PVR_PER_ARCH(tess_heap_grow)

VkResult PVR_PER_ARCH(tess_dispatch)(struct pvr_cmd_buffer *cmd_buffer,
                                     struct pvr_sub_cmd_compute *sub_cmd,
                                     enum pvr_tess_program program,
                                     const void *args,
                                     uint32_t args_size,
                                     uint32_t workgroups,
                                     pvr_dev_addr_t indirect_addr);
#   define pvr_arch_tess_dispatch PVR_PER_ARCH(tess_dispatch)

#endif

#endif /* PVR_TESS_H */
