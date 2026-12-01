/**
 * @file re_character_internal.h
 * @brief Private storage for the character mesh upload registry.
 *
 * Shared by the Vulkan backend (re_vk_internal.h), the null backend
 * (re_null_internal.h) and re_character.c. Nothing here is part of the
 * public ABI.
 */
#ifndef RE_CHARACTER_INTERNAL_H
#define RE_CHARACTER_INTERNAL_H

#include "re_renderer.h"

#if defined(RE_HAS_VULKAN)
#include "re_vk.h"
#endif

/** Fixed number of live character mesh slots per renderer. */
#define RE_CHARACTER_MESH_SLOTS 256u

/**
 * @brief One live (or free, when handle == 0) mesh slot.
 */
typedef struct ReCharacterMeshSlot {
    ReCharacterMesh handle;                     /**< 0 when free. */
    uint32_t vertex_count;                      /**< Copied V. */
    uint32_t index_count;                       /**< Copied I. */
    uint32_t submesh_count;                     /**< Copied S. */
    ReSubmesh submeshes[RE_CHARACTER_MAX_SUBMESHES]; /**< Copied ranges. */
#if defined(RE_HAS_VULKAN)
    VkBuffer vertex_buffer;                     /**< GPU vertex buffer. */
    VkBuffer index_buffer;                      /**< GPU index buffer. */
    VkDeviceMemory vertex_memory;               /**< Vertex memory. */
    VkDeviceMemory index_memory;                /**< Index memory. */
#endif
} ReCharacterMeshSlot;

/**
 * @brief Per-renderer character mesh registry.
 */
typedef struct ReCharacterMeshTable {
    ReCharacterMesh next_handle;                /**< Monotonic; 0 = exhausted. */
    ReCharacterMeshStatus last_status;          /**< Last create/destroy code. */
    uint32_t material_count;                    /**< Current registry size. */
    uint32_t bone_count;                        /**< Current skin capacity. */
    uint32_t live_count;                        /**< Occupied slots. */
    ReCharacterMeshSlot slots[RE_CHARACTER_MESH_SLOTS];
} ReCharacterMeshTable;

/**
 * @brief Initializes the registry (counts, handle counter, slots).
 * @param t Table to initialize.
 */
void re_character_mesh_table_init(ReCharacterMeshTable *t);

/**
 * @brief Frees every live mesh; used by renderer teardown.
 * @param r Renderer.
 */
void re_character_mesh_release_all(struct ReRenderer *r);

/**
 * @brief Returns the live slot for a handle, or NULL when stale/destroyed.
 *
 * Internal render-thread helper for the frame layer: it never mutates
 * state and never creates a new handle.
 * @param r Renderer.
 * @param mesh Character mesh handle.
 */
ReCharacterMeshSlot *re_character_mesh_find_live(struct ReRenderer *r,
                                                ReCharacterMesh mesh);

/**
 * @brief Returns the null backend's registry.
 * @param r Null renderer.
 */
ReCharacterMeshTable *re_null_character_table(struct ReRenderer *r);

#endif /* RE_CHARACTER_INTERNAL_H */
