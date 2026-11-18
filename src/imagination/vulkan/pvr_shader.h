/*
 * Copyright © 2026 Constantino
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_SHADER_H
#define PVR_SHADER_H

#include <stdint.h>

#include "pco/pco.h"
#include "pco/pco_data.h"
#include "util/mesa-blake3.h"
#include "util/shader_stats.h"
#include "vk_pipeline_cache.h"

struct pvr_device;
struct vk_pipeline_layout;

/** A compiled shader as pipeline caches keep it. */
struct pvr_shader {
   struct vk_pipeline_cache_object base;

   blake3_hash key;

   /* The descriptor set bindings of the data are only used while compiling,
    * and are NULL here.
    */
   pco_data data;
   struct pvr_stats stats;

   /* What the pipeline needs of the shader's NIR, laid out by the stage. */
   uint32_t extra_size;
   const void *extra;

   uint32_t binary_size;
   const void *binary;

   /* The constant data the descriptor program loads into shared registers. */
   uint32_t const_data_size;
   const void *const_data;
};

struct pvr_shader *pvr_shader_create(struct pvr_device *device,
                                     const blake3_hash key,
                                     pco_shader *shader,
                                     const void *extra,
                                     uint32_t extra_size);

struct pvr_shader *pvr_shader_lookup(struct pvr_device *device,
                                     struct vk_pipeline_cache *cache,
                                     const blake3_hash key,
                                     bool *application_cache_hit);

struct pvr_shader *pvr_shader_add(struct pvr_device *device,
                                  struct vk_pipeline_cache *cache,
                                  struct pvr_shader *shader);

void pvr_shader_unref(struct pvr_device *device, struct pvr_shader *shader);

void pvr_hash_pipeline_layout(struct mesa_blake3 *ctx,
                              const struct vk_pipeline_layout *layout);

void pvr_hash_compile_state(struct mesa_blake3 *ctx,
                            const struct pvr_device *device);

#endif /* PVR_SHADER_H */
