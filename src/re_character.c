/**
 * @file re_character.c
 * @brief Character mesh upload: canonical layout, validation, GPU buffers.
 *
 * Implements CONTRACT_MESH.md. Validation is a pure read of the
 * descriptor and runs in the C1..C17 order; buffers are created only
 * after every check passes. Buffers are host-visible coherent and are
 * filled immediately, so no frame command buffer is required.
 *
 * The null backend accepts nothing: create returns 0 and destroy is a
 * no-op, matching the renderer-wide fallback rule.
 */
#include "re_core.h"
#include "re_thread.h"

#if defined(RE_HAS_VULKAN)
#include "re_vk_internal.h"
#else
#include "re_null_internal.h"
#endif

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** Canonical fixed-point weight scale (2^20). */
#define RE_WEIGHT_SCALE 1048576.0

/** Canonical fixed-point weight scale as an integer. */
#define RE_WEIGHT_SCALE_INT INT64_C(1048576)


/**
 * @brief Initializes the character mesh registry.
 * @param t Table to initialize.
 */
void re_character_mesh_table_init(ReCharacterMeshTable *t) {
    if (t == NULL) {
        return;
    }
    memset(t, 0, sizeof *t);
    t->next_handle = 1u;
    t->last_status = RE_CHARACTER_MESH_OK;
    t->material_count = RE_CHARACTER_MAX_MATERIALS;
    t->bone_count = RE_CHARACTER_MAX_BONES;
}

/**
 * @brief Returns the calling renderer's registry.
 * @param r Renderer.
 */
static ReCharacterMeshTable *character_table(ReRenderer *r) {
#if defined(RE_HAS_VULKAN)
    if (r->is_null) {
        return re_null_character_table(r);
    }
    return &r->character_meshes;
#else
    return &r->character_meshes;
#endif
}

/**
 * @brief Const-qualified variant of character_table.
 * @param r Renderer.
 */
static const ReCharacterMeshTable *character_table_const(const ReRenderer *r) {
    return character_table((ReRenderer *)(void *)r);
}

/**
 * @brief True when the caller is on the renderer's owning thread.
 * @param r Renderer.
 */
static bool on_render_thread(const ReRenderer *r) {
    return r->render_thread == re_thread_current_id();
}

/**
 * @brief IEEE-754 binary32 finiteness test without float arithmetic.
 * @param value Value to test.
 * @return True when the exponent field is not 0xFF.
 */
static bool finite_f32(float value) {
    union {
        float f;
        uint32_t u;
    } bits;

    bits.f = value;
    return (bits.u & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000);
}

/**
 * @brief Extracts the canonical 2^20 integer weight, rejecting off-grid.
 * @param w Weight.
 * @param[out] q Receives the integer image.
 * @return True when w is finite, non-negative and exactly q/2^20.
 */
static bool weight_to_q20(float w, int64_t *q) {
    double scaled;

    if (!finite_f32(w) || w < 0.0f) {
        return false;
    }
    scaled = (double)w * RE_WEIGHT_SCALE;
    if (scaled < 0.0 || scaled > (double)RE_WEIGHT_SCALE_INT) {
        return false;
    }
    if (scaled != (double)(int64_t)scaled) {
        return false;
    }
    *q = (int64_t)scaled;
    return true;
}

/**
 * @brief C10: every position/normal/uv lane is finite.
 * @param v Vertex.
 * @return True when finite.
 */
static bool vertex_is_finite(const ReCharacterVertex *v) {
    return finite_f32(v->position.x) && finite_f32(v->position.y) &&
           finite_f32(v->position.z) && finite_f32(v->normal.x) &&
           finite_f32(v->normal.y) && finite_f32(v->normal.z) &&
           finite_f32(v->uv[0]) && finite_f32(v->uv[1]);
}

/**
 * @brief C11: weights are on the exact 2^20 grid and partition unity (or 0).
 * @param v Vertex.
 * @return True when every weight is canonical.
 */
static bool vertex_weights_ok(const ReCharacterVertex *v) {
    int64_t sum = 0;
    uint32_t k;

    for (k = 0u; k < 4u; ++k) {
        int64_t q = 0;

        if (!weight_to_q20(v->weight[k], &q)) {
            return false;
        }
        sum += q;
    }
    return sum == 0 || sum == RE_WEIGHT_SCALE_INT;
}

/**
 * @brief C12: every joint is below the live bone capacity.
 * @param v Vertex.
 * @param bone_count Live bone capacity.
 * @return True when all joints are in range.
 */
static bool vertex_joints_ok(const ReCharacterVertex *v, uint32_t bone_count) {
    uint32_t k;

    for (k = 0u; k < 4u; ++k) {
        if (v->joint[k] >= bone_count) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Validates index range and submesh range, material and overlap.
 * @param d Descriptor.
 * @param material_count Live material capacity.
 * @return OK or the first failing status.
 */
static ReCharacterMeshStatus validate_indices_and_submeshes(
    const ReCharacterMeshDesc *d, uint32_t material_count) {
    uint32_t t;
    uint32_t i;
    uint32_t j;

    for (t = 0u; t < d->index_count; ++t) {
        if (d->indices[t] >= d->vertex_count) {
            return RE_CHARACTER_MESH_ERR_INDEX_RANGE;
        }
    }
    for (i = 0u; i < d->submesh_count; ++i) {
        uint64_t end = (uint64_t)d->submeshes[i].first_index +
                       (uint64_t)d->submeshes[i].index_count;

        if (end > (uint64_t)d->index_count) {
            return RE_CHARACTER_MESH_ERR_SUBMESH_RANGE;
        }
    }
    for (i = 0u; i < d->submesh_count; ++i) {
        if (d->submeshes[i].material >= material_count) {
            return RE_CHARACTER_MESH_ERR_MATERIAL_RANGE;
        }
    }
    for (i = 0u; i < d->submesh_count; ++i) {
        for (j = i + 1u; j < d->submesh_count; ++j) {
            uint64_t a0;
            uint64_t a1;
            uint64_t b0;
            uint64_t b1;

            if (d->submeshes[i].index_count == 0u ||
                d->submeshes[j].index_count == 0u) {
                continue;
            }
            a0 = (uint64_t)d->submeshes[i].first_index;
            a1 = a0 + (uint64_t)d->submeshes[i].index_count;
            b0 = (uint64_t)d->submeshes[j].first_index;
            b1 = b0 + (uint64_t)d->submeshes[j].index_count;
            if (!(a1 <= b0 || b1 <= a0)) {
                return RE_CHARACTER_MESH_ERR_SUBMESH_OVERLAP;
            }
        }
    }
    return RE_CHARACTER_MESH_OK;
}

/**
 * @brief Validates C3..C16 (C1/C2 are handled by the caller).
 * @param t Registry (limit source).
 * @param d Descriptor.
 * @return OK or the first failing status.
 */
static ReCharacterMeshStatus validate_desc(const ReCharacterMeshTable *t,
                                           const ReCharacterMeshDesc *d) {
    uint32_t v;

    if (d->vertex_count == 0u || d->index_count == 0u) {
        return RE_CHARACTER_MESH_ERR_EMPTY;
    }
    if (d->vertex_count > RE_CHARACTER_MAX_VERTICES) {
        return RE_CHARACTER_MESH_ERR_TOO_MANY_VERTICES;
    }
    if (d->index_count > RE_CHARACTER_MAX_INDICES) {
        return RE_CHARACTER_MESH_ERR_TOO_MANY_INDICES;
    }
    if (d->submesh_count == 0u) {
        return RE_CHARACTER_MESH_ERR_NO_SUBMESH;
    }
    if (d->submesh_count > RE_CHARACTER_MAX_SUBMESHES) {
        return RE_CHARACTER_MESH_ERR_TOO_MANY_SUBMESHES;
    }
    if (d->vertices == NULL || d->indices == NULL || d->submeshes == NULL) {
        return RE_CHARACTER_MESH_ERR_NULL_ARRAY;
    }
    if (t->material_count == 0u ||
        t->material_count > RE_CHARACTER_MAX_MATERIALS) {
        return RE_CHARACTER_MESH_ERR_MATERIAL_COUNT;
    }
    if (t->bone_count == 0u || t->bone_count > RE_CHARACTER_MAX_BONES) {
        return RE_CHARACTER_MESH_ERR_BONE_COUNT;
    }
    for (v = 0u; v < d->vertex_count; ++v) {
        if (!vertex_is_finite(&d->vertices[v])) {
            return RE_CHARACTER_MESH_ERR_NONFINITE;
        }
    }
    for (v = 0u; v < d->vertex_count; ++v) {
        if (!vertex_weights_ok(&d->vertices[v])) {
            return RE_CHARACTER_MESH_ERR_WEIGHTS;
        }
    }
    for (v = 0u; v < d->vertex_count; ++v) {
        if (!vertex_joints_ok(&d->vertices[v], t->bone_count)) {
            return RE_CHARACTER_MESH_ERR_JOINT_RANGE;
        }
    }
    return validate_indices_and_submeshes(d, t->material_count);
}

#if defined(RE_HAS_VULKAN)
/**
 * @brief Picks a host-visible coherent memory type for a buffer.
 * @param r Renderer.
 * @param type_bits Allowed type bits.
 * @param[out] type_index Receives the chosen index.
 * @return True on success.
 */
static bool choose_memory_type(ReRenderer *r, uint32_t type_bits,
                               uint32_t *type_index) {
    VkPhysicalDeviceMemoryProperties props;
    uint32_t i;

    if (r->phys == VK_NULL_HANDLE ||
        r->api.vkGetPhysicalDeviceMemoryProperties == NULL) {
        return false;
    }
    memset(&props, 0, sizeof props);
    r->api.vkGetPhysicalDeviceMemoryProperties(r->phys, &props);
    for (i = 0u; i < props.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags flags = props.memoryTypes[i].propertyFlags;

        if ((type_bits & (UINT32_C(1) << i)) == 0u) {
            continue;
        }
        if ((flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            *type_index = i;
            return true;
        }
    }
    return false;
}

/**
 * @brief Destroys one buffer and its memory.
 * @param r Renderer.
 * @param buffer Buffer (may be VK_NULL_HANDLE).
 * @param memory Memory (may be VK_NULL_HANDLE).
 */
static void release_buffer(ReRenderer *r, VkBuffer *buffer,
                           VkDeviceMemory *memory) {
    if (r == NULL || r->device == VK_NULL_HANDLE) {
        return;
    }
    if (*buffer != VK_NULL_HANDLE && r->api.vkDestroyBuffer != NULL) {
        r->api.vkDestroyBuffer(r->device, *buffer, NULL);
    }
    *buffer = VK_NULL_HANDLE;
    if (*memory != VK_NULL_HANDLE && r->api.vkFreeMemory != NULL) {
        r->api.vkFreeMemory(r->device, *memory, NULL);
    }
    *memory = VK_NULL_HANDLE;
}

/**
 * @brief Creates a host-visible coherent buffer and copies data into it.
 * @param r Renderer.
 * @param size Byte size.
 * @param usage Buffer usage.
 * @param data Source bytes.
 * @param[out] out_buffer Receives the buffer.
 * @param[out] out_memory Receives the memory.
 * @return True on success; on failure nothing is left allocated.
 */
static bool create_upload_buffer(ReRenderer *r, VkDeviceSize size,
                                 VkBufferUsageFlags usage, const void *data,
                                 VkBuffer *out_buffer,
                                 VkDeviceMemory *out_memory) {
    VkBufferCreateInfo buffer_info;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkMemoryRequirements req;
    VkMemoryAllocateInfo alloc_info;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint32_t type_index = 0u;
    void *mapped = NULL;
    VkResult res;

    if (size == 0u || data == NULL || r->device == VK_NULL_HANDLE) {
        return false;
    }
    memset(&buffer_info, 0, sizeof buffer_info);
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size;
    buffer_info.usage = usage;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    res = r->api.vkCreateBuffer(r->device, &buffer_info, NULL, &buffer);
    if (res != VK_SUCCESS) {
        re_log_error("character mesh: vkCreateBuffer failed (%d)", (int)res);
        return false;
    }
    memset(&req, 0, sizeof req);
    r->api.vkGetBufferMemoryRequirements(r->device, buffer, &req);
    if (!choose_memory_type(r, req.memoryTypeBits, &type_index)) {
        re_log_error("character mesh: no host-visible coherent memory type");
        r->api.vkDestroyBuffer(r->device, buffer, NULL);
        return false;
    }
    memset(&alloc_info, 0, sizeof alloc_info);
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = req.size;
    alloc_info.memoryTypeIndex = type_index;
    res = r->api.vkAllocateMemory(r->device, &alloc_info, NULL, &memory);
    if (res != VK_SUCCESS) {
        re_log_error("character mesh: vkAllocateMemory failed (%d)", (int)res);
        r->api.vkDestroyBuffer(r->device, buffer, NULL);
        return false;
    }
    res = r->api.vkBindBufferMemory(r->device, buffer, memory, 0u);
    if (res != VK_SUCCESS) {
        re_log_error("character mesh: vkBindBufferMemory failed (%d)", (int)res);
        r->api.vkDestroyBuffer(r->device, buffer, NULL);
        r->api.vkFreeMemory(r->device, memory, NULL);
        return false;
    }
    res = r->api.vkMapMemory(r->device, memory, 0u, VK_WHOLE_SIZE, 0u, &mapped);
    if (res != VK_SUCCESS || mapped == NULL) {
        re_log_error("character mesh: vkMapMemory failed (%d)", (int)res);
        r->api.vkDestroyBuffer(r->device, buffer, NULL);
        r->api.vkFreeMemory(r->device, memory, NULL);
        return false;
    }
    memcpy(mapped, data, (size_t)size);
    r->api.vkUnmapMemory(r->device, memory);
    *out_buffer = buffer;
    *out_memory = memory;
    return true;
}
#endif /* RE_HAS_VULKAN */

/**
 * @brief Finds the slot holding a live handle.
 * @param t Registry.
 * @param mesh Handle.
 * @return Slot, or NULL when the handle is not live.
 */
static ReCharacterMeshSlot *find_slot(ReCharacterMeshTable *t,
                                      ReCharacterMesh mesh) {
    uint32_t i;

    if (mesh == RE_CHARACTER_MESH_INVALID) {
        return NULL;
    }
    for (i = 0u; i < RE_CHARACTER_MESH_SLOTS; ++i) {
        if (t->slots[i].handle == mesh) {
            return &t->slots[i];
        }
    }
    return NULL;
}

/**
 * @brief Finds a free slot.
 * @param t Registry.
 * @return Slot, or NULL when the table is full.
 */
static ReCharacterMeshSlot *find_free_slot(ReCharacterMeshTable *t) {
    uint32_t i;

    for (i = 0u; i < RE_CHARACTER_MESH_SLOTS; ++i) {
        if (t->slots[i].handle == RE_CHARACTER_MESH_INVALID) {
            return &t->slots[i];
        }
    }
    return NULL;
}

ReCharacterMeshSlot *re_character_mesh_find_live(ReRenderer *r,
                                                ReCharacterMesh mesh) {
    ReCharacterMeshTable *t;

    if (r == NULL || mesh == RE_CHARACTER_MESH_INVALID) {
        return NULL;
    }
    t = character_table(r);
    if (t == NULL) {
        return NULL;
    }
    return find_slot(t, mesh);
}

/**
 * @brief Releases the GPU resources of one slot (Vulkan builds).
 * @param r Renderer.
 * @param slot Slot.
 */
static void release_slot_buffers(ReRenderer *r, ReCharacterMeshSlot *slot) {
#if defined(RE_HAS_VULKAN)
    release_buffer(r, &slot->vertex_buffer, &slot->vertex_memory);
    release_buffer(r, &slot->index_buffer, &slot->index_memory);
#else
    (void)r;
    (void)slot;
#endif
}

/**
 * @brief Frees every live character mesh (renderer teardown).
 * @param r Renderer.
 */
void re_character_mesh_release_all(ReRenderer *r) {
    ReCharacterMeshTable *t;
    uint32_t i;

    if (r == NULL) {
        return;
    }
    t = character_table(r);
    if (t == NULL) {
        return;
    }
    for (i = 0u; i < RE_CHARACTER_MESH_SLOTS; ++i) {
        ReCharacterMeshSlot *slot = &t->slots[i];

        if (slot->handle != RE_CHARACTER_MESH_INVALID) {
            release_slot_buffers(r, slot);
            slot->handle = RE_CHARACTER_MESH_INVALID;
            slot->vertex_count = 0u;
            slot->index_count = 0u;
            slot->submesh_count = 0u;
        }
    }
    t->live_count = 0u;
}

ReCharacterMesh re_character_mesh_create(ReRenderer *r,
                                         const ReCharacterMeshDesc *desc) {
    ReCharacterMeshTable *t;
    ReCharacterMeshStatus st;
    ReCharacterMeshSlot *slot;
    ReCharacterMesh next;

    if (r == NULL) {
        return RE_CHARACTER_MESH_INVALID;
    }
    t = character_table(r);
    if (t == NULL) {
        return RE_CHARACTER_MESH_INVALID;
    }
    if (r->is_null) {
        t->last_status = RE_CHARACTER_MESH_OK;
        return RE_CHARACTER_MESH_INVALID;
    }
    if (!on_render_thread(r)) {
        return RE_CHARACTER_MESH_INVALID; /* T2: no state mutation. */
    }
    if (desc == NULL) {
        t->last_status = RE_CHARACTER_MESH_ERR_ARGUMENT;
        return RE_CHARACTER_MESH_INVALID;
    }
    st = validate_desc(t, desc);
    if (st != RE_CHARACTER_MESH_OK) {
        t->last_status = st;
        return RE_CHARACTER_MESH_INVALID;
    }
    slot = find_free_slot(t);
    if (slot == NULL) {
        t->last_status = RE_CHARACTER_MESH_ERR_NO_SLOT;
        return RE_CHARACTER_MESH_INVALID;
    }
    next = t->next_handle;
    if (next == RE_CHARACTER_MESH_INVALID) {
        t->last_status = RE_CHARACTER_MESH_ERR_NO_HANDLE;
        return RE_CHARACTER_MESH_INVALID;
    }

#if defined(RE_HAS_VULKAN)
    {
        VkBuffer vertex_buffer = VK_NULL_HANDLE;
        VkBuffer index_buffer = VK_NULL_HANDLE;
        VkDeviceMemory vertex_memory = VK_NULL_HANDLE;
        VkDeviceMemory index_memory = VK_NULL_HANDLE;
        VkDeviceSize vertex_bytes =
            (VkDeviceSize)desc->vertex_count * sizeof(ReCharacterVertex);
        VkDeviceSize index_bytes =
            (VkDeviceSize)desc->index_count * sizeof(uint32_t);
        uint32_t i;

        if (!create_upload_buffer(r, vertex_bytes,
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                  desc->vertices, &vertex_buffer,
                                  &vertex_memory)) {
            t->last_status = RE_CHARACTER_MESH_ERR_NO_SLOT;
            return RE_CHARACTER_MESH_INVALID;
        }
        if (!create_upload_buffer(r, index_bytes,
                                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                  desc->indices, &index_buffer,
                                  &index_memory)) {
            release_buffer(r, &vertex_buffer, &vertex_memory);
            t->last_status = RE_CHARACTER_MESH_ERR_NO_SLOT;
            return RE_CHARACTER_MESH_INVALID;
        }
        for (i = 0u; i < desc->submesh_count; ++i) {
            slot->submeshes[i] = desc->submeshes[i];
        }
        slot->vertex_count = desc->vertex_count;
        slot->index_count = desc->index_count;
        slot->submesh_count = desc->submesh_count;
        slot->vertex_buffer = vertex_buffer;
        slot->index_buffer = index_buffer;
        slot->vertex_memory = vertex_memory;
        slot->index_memory = index_memory;
        slot->handle = next;
    }
#else
    (void)slot;
    (void)next;
    t->last_status = RE_CHARACTER_MESH_ERR_ARGUMENT;
    return RE_CHARACTER_MESH_INVALID;
#endif
    t->live_count++;
    t->next_handle = next == UINT32_MAX ? RE_CHARACTER_MESH_INVALID
                                         : next + 1u;
    t->last_status = RE_CHARACTER_MESH_OK;
    return next;
}

void re_character_mesh_destroy(ReRenderer *r, ReCharacterMesh mesh) {
    ReCharacterMeshTable *t;
    ReCharacterMeshSlot *slot;

    if (r == NULL) {
        return;
    }
    t = character_table(r);
    if (t == NULL) {
        return;
    }
    if (r->is_null) {
        t->last_status = RE_CHARACTER_MESH_OK;
        return;
    }
    if (!on_render_thread(r)) {
        return; /* T2: no state mutation, not even the status. */
    }
    if (mesh == RE_CHARACTER_MESH_INVALID) {
        t->last_status = RE_CHARACTER_MESH_ERR_ARGUMENT;
        return;
    }
    slot = find_slot(t, mesh);
    if (slot == NULL) {
        t->last_status = RE_CHARACTER_MESH_ERR_ARGUMENT;
        return;
    }
    release_slot_buffers(r, slot);
    slot->handle = RE_CHARACTER_MESH_INVALID;
    slot->vertex_count = 0u;
    slot->index_count = 0u;
    slot->submesh_count = 0u;
    if (t->live_count > 0u) {
        t->live_count--;
    }
    t->last_status = RE_CHARACTER_MESH_OK;
}

ReCharacterMeshStatus re_character_mesh_last_status(const ReRenderer *r) {
    const ReCharacterMeshTable *t;

    if (r == NULL) {
        return RE_CHARACTER_MESH_ERR_ARGUMENT;
    }
    if (!r->is_null && !on_render_thread(r)) {
        return RE_CHARACTER_MESH_ERR_THREAD; /* pure read, no mutation. */
    }
    t = character_table_const(r);
    if (t == NULL) {
        return RE_CHARACTER_MESH_ERR_ARGUMENT;
    }
    return t->last_status;
}

uint32_t re_character_mesh_submesh_count(const ReRenderer *r,
                                         ReCharacterMesh mesh) {
    const ReCharacterMeshTable *t;
    const ReCharacterMeshSlot *slot;

    if (r == NULL || r->is_null || mesh == RE_CHARACTER_MESH_INVALID ||
        !on_render_thread(r)) {
        return 0u;
    }
    t = character_table_const(r);
    if (t == NULL) {
        return 0u;
    }
    for (uint32_t i = 0u; i < RE_CHARACTER_MESH_SLOTS; ++i) {
        slot = &t->slots[i];
        if (slot->handle == mesh) {
            return slot->submesh_count;
        }
    }
    return 0u;
}

bool re_character_mesh_submesh_get(const ReRenderer *r,
                                   ReCharacterMesh mesh,
                                   uint32_t index,
                                   ReSubmesh *out) {
    const ReCharacterMeshTable *t;
    const ReCharacterMeshSlot *slot;

    if (r == NULL || out == NULL || r->is_null ||
        mesh == RE_CHARACTER_MESH_INVALID || !on_render_thread(r)) {
        return false;
    }
    t = character_table_const(r);
    if (t == NULL) {
        return false;
    }
    for (uint32_t i = 0u; i < RE_CHARACTER_MESH_SLOTS; ++i) {
        slot = &t->slots[i];
        if (slot->handle == mesh) {
            if (index >= slot->submesh_count) {
                return false;
            }
            *out = slot->submeshes[index];
            return true;
        }
    }
    return false;
}
