/*
 * Copyright © 2026 Constantino
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_shader.h"

#include <assert.h>
#include <string.h>

#include "pvr_device.h"
#include "pvr_physical_device.h"
#include "util/blob.h"
#include "util/macros.h"
#include "vk_alloc.h"
#include "vk_descriptor_set_layout.h"
#include "vk_pipeline_layout.h"

static const struct vk_pipeline_cache_object_ops pvr_shader_ops;

static struct pvr_shader *pvr_shader_alloc(struct pvr_device *device,
                                           const void *key_data,
                                           size_t key_size,
                                           const pco_data *data,
                                           const struct pvr_stats *stats,
                                           const void *extra,
                                           uint32_t extra_size,
                                           const void *binary,
                                           uint32_t binary_size,
                                           const void *const_data,
                                           uint32_t const_data_size)
{
   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct pvr_shader, shader, 1);
   VK_MULTIALLOC_DECL_SIZE(&ma, uint64_t, shader_extra, extra_size);
   VK_MULTIALLOC_DECL_SIZE(&ma, uint8_t, shader_binary, binary_size);
   VK_MULTIALLOC_DECL_SIZE(&ma, uint32_t, shader_const_data, const_data_size);

   assert(key_size == sizeof(shader->key));

   if (!vk_multialloc_alloc(&ma,
                            &device->vk.alloc,
                            VK_SYSTEM_ALLOCATION_SCOPE_DEVICE)) {
      return NULL;
   }

   memcpy(shader->key, key_data, sizeof(shader->key));
   vk_pipeline_cache_object_init(&device->vk,
                                 &shader->base,
                                 &pvr_shader_ops,
                                 shader->key,
                                 sizeof(shader->key));

   shader->data = *data;
   for (unsigned u = 0; u < ARRAY_SIZE(shader->data.common.desc_sets); ++u)
      shader->data.common.desc_sets[u].bindings = NULL;

   shader->stats = *stats;

   if (extra_size)
      memcpy(shader_extra, extra, extra_size);
   shader->extra = shader_extra;
   shader->extra_size = extra_size;

   memcpy(shader_binary, binary, binary_size);
   shader->binary = shader_binary;
   shader->binary_size = binary_size;

   if (const_data_size)
      memcpy(shader_const_data, const_data, const_data_size);
   shader->const_data = shader_const_data;
   shader->const_data_size = const_data_size;

   return shader;
}

/* Copies what pipelines need from a compiled shader, and the stage's data
 * from its NIR.
 */
struct pvr_shader *pvr_shader_create(struct pvr_device *device,
                                     const blake3_hash key,
                                     pco_shader *shader,
                                     const void *extra,
                                     uint32_t extra_size)
{
   const struct pvr_stats stats = pco_get_pvr_stats(shader);

   return pvr_shader_alloc(device,
                           key,
                           sizeof(blake3_hash),
                           pco_shader_data(shader),
                           &stats,
                           extra,
                           extra_size,
                           pco_shader_binary_data(shader),
                           pco_shader_binary_size(shader),
                           pco_shader_const_data(shader),
                           pco_shader_const_data_size(shader));
}

static bool pvr_shader_serialize(struct vk_pipeline_cache_object *object,
                                 struct blob *blob)
{
   const struct pvr_shader *shader =
      container_of(object, struct pvr_shader, base);

   blob_write_uint32(blob, shader->extra_size);
   blob_write_uint32(blob, shader->binary_size);
   blob_write_uint32(blob, shader->const_data_size);
   blob_write_bytes(blob, &shader->data, sizeof(shader->data));
   blob_write_bytes(blob, &shader->stats, sizeof(shader->stats));
   blob_write_bytes(blob, shader->extra, shader->extra_size);
   blob_write_bytes(blob, shader->binary, shader->binary_size);
   blob_write_bytes(blob, shader->const_data, shader->const_data_size);

   return !blob->out_of_memory;
}

static struct vk_pipeline_cache_object *
pvr_shader_deserialize(struct vk_pipeline_cache *cache,
                       const void *key_data,
                       size_t key_size,
                       struct blob_reader *blob)
{
   struct pvr_device *device =
      container_of(cache->base.device, struct pvr_device, vk);
   struct pvr_stats stats;
   const void *const_data;
   const void *binary;
   const void *extra;
   pco_data data;

   if (key_size != sizeof(blake3_hash))
      return NULL;

   const uint32_t extra_size = blob_read_uint32(blob);
   const uint32_t binary_size = blob_read_uint32(blob);
   const uint32_t const_data_size = blob_read_uint32(blob);
   blob_copy_bytes(blob, &data, sizeof(data));
   blob_copy_bytes(blob, &stats, sizeof(stats));
   extra = blob_read_bytes(blob, extra_size);
   binary = blob_read_bytes(blob, binary_size);
   const_data = blob_read_bytes(blob, const_data_size);
   if (blob->overrun)
      return NULL;

   struct pvr_shader *shader = pvr_shader_alloc(device,
                                                key_data,
                                                key_size,
                                                &data,
                                                &stats,
                                                extra,
                                                extra_size,
                                                binary,
                                                binary_size,
                                                const_data,
                                                const_data_size);

   return shader ? &shader->base : NULL;
}

static void pvr_shader_destroy(struct vk_device *vk_device,
                               struct vk_pipeline_cache_object *object)
{
   struct pvr_shader *shader = container_of(object, struct pvr_shader, base);

   vk_pipeline_cache_object_finish(&shader->base);
   vk_free(&vk_device->alloc, shader);
}

static const struct vk_pipeline_cache_object_ops pvr_shader_ops = {
   .serialize = pvr_shader_serialize,
   .deserialize = pvr_shader_deserialize,
   .destroy = pvr_shader_destroy,
};

/* Pipelines created without a cache use the device's, which keeps no
 * reference of its own and so only shares shaders that are still in use.
 */
static struct vk_pipeline_cache *pvr_shader_cache(struct pvr_device *device,
                                                  struct vk_pipeline_cache *cache)
{
   return cache ? cache : device->vk.mem_cache;
}

/* Looks a shader up, and says whether the application's pipeline cache held
 * it, rather than the disk cache or the device's.
 */
struct pvr_shader *pvr_shader_lookup(struct pvr_device *device,
                                     struct vk_pipeline_cache *cache,
                                     const blake3_hash key,
                                     bool *application_cache_hit)
{
   bool cache_hit = false;
   struct vk_pipeline_cache_object *object =
      vk_pipeline_cache_lookup_object(pvr_shader_cache(device, cache),
                                      key,
                                      sizeof(blake3_hash),
                                      &pvr_shader_ops,
                                      &cache_hit);

   *application_cache_hit = object && cache_hit && cache;

   return object ? container_of(object, struct pvr_shader, base) : NULL;
}

/* Adds a shader to the cache, which may return one it already has instead;
 * the reference passed in is taken over either way.
 */
struct pvr_shader *pvr_shader_add(struct pvr_device *device,
                                  struct vk_pipeline_cache *cache,
                                  struct pvr_shader *shader)
{
   struct vk_pipeline_cache_object *object =
      vk_pipeline_cache_add_object(pvr_shader_cache(device, cache),
                                   &shader->base);

   return container_of(object, struct pvr_shader, base);
}

void pvr_shader_unref(struct pvr_device *device, struct pvr_shader *shader)
{
   vk_pipeline_cache_object_unref(&device->vk, &shader->base);
}

/* Hashes what shaders are compiled from in a pipeline layout. */
void pvr_hash_pipeline_layout(struct mesa_blake3 *ctx,
                              const struct vk_pipeline_layout *layout)
{
   static const blake3_hash no_set_layout = { 0 };

   _mesa_blake3_update(ctx, &layout->create_flags, sizeof(layout->create_flags));
   _mesa_blake3_update(ctx, &layout->set_count, sizeof(layout->set_count));
   _mesa_blake3_update(ctx,
                       &layout->push_descriptor_idx,
                       sizeof(layout->push_descriptor_idx));

   for (uint32_t i = 0; i < layout->set_count; i++) {
      const struct vk_descriptor_set_layout *set_layout =
         layout->set_layouts[i];

      _mesa_blake3_update(ctx,
                          set_layout ? set_layout->blake3 : no_set_layout,
                          sizeof(blake3_hash));
      _mesa_blake3_update(ctx,
                          &layout->dynamic_descriptor_offset[i],
                          sizeof(layout->dynamic_descriptor_offset[i]));
   }

   _mesa_blake3_update(ctx,
                       &layout->push_range_count,
                       sizeof(layout->push_range_count));
   _mesa_blake3_update(ctx,
                       layout->push_ranges,
                       layout->push_range_count *
                          sizeof(layout->push_ranges[0]));
}

/* Hashes the device state that shaders are compiled for beyond what their
 * pipeline gives: the features that change their code, the core's limits
 * that the compiler reads and the compiler's debug options.
 */
void pvr_hash_compile_state(struct mesa_blake3 *ctx,
                            const struct pvr_device *device)
{
   const struct vk_features *features = &device->vk.enabled_features;
   const bool compile_features[] = {
      features->nullDescriptor,
      features->image2DViewOf3D,
      features->sampler2DViewOf3D,
      features->imageSlicedViewOf3D,
   };

   _mesa_blake3_update(ctx, compile_features, sizeof(compile_features));
   _mesa_blake3_update(
      ctx,
      &device->pdevice->dev_runtime_info.cdm_max_local_mem_size_regs,
      sizeof(device->pdevice->dev_runtime_info.cdm_max_local_mem_size_regs));
   pco_hash_debug_options(ctx);
}
