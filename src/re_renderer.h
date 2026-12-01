/**
 * @file re_renderer.h
 * @brief Renderer front end: scene snapshot API plus the Vulkan
 *        implementation (bindless clustered forward+, CSM, GPU culling)
 *        and the null fallback used when Vulkan is unavailable.
 *
 * The engine only ever sees the opaque ReRenderer and the
 * ReSceneSnapshot it fills each render tick; re_renderer_create
 * transparently falls back to the null renderer when no Vulkan device
 * can be created, so the simulation always runs.
 *
 * Descriptor set contract (set 0, shared by every pipeline):
 *   binding 0: camera UBO (std140, see ReRenderCameraUbo)
 *   binding 1: light UBO (std140, see ReRenderLightUbo)
 *   binding 2: cluster grid SSBO (RE_CLUSTER_COUNT uvec2: offset, count)
 *   binding 3: shadow cascade sampler array (sampler2DArray,
 *              RE_SHADOW_CASCADES layers)
 *   binding 4: bindless textures (sampler2D array, RE_BINDLESS_COUNT,
 *              update-after-bind, partially bound, variable count)
 *   binding 5: instance SSBO (ReRenderInstance records)
 *   binding 6: visible list SSBO (uint32 instance indices)
 *   binding 7: draw args SSBO (indirect args + atomic drawCount)
 *   binding 8: light list SSBO (ReRenderPointLightGpu records)
 *   binding 9: bone palette SSBO (mat4 palettes for skinned characters)
 */
#ifndef RE_RENDERER_H
#define RE_RENDERER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "re_vec.h"

/** Descriptor set index shared by every pipeline. */
#define RE_BIND_GLOBAL 0u

/** Camera UBO binding. */
#define RE_BIND_CAMERA_UBO 0u
/** Light UBO binding. */
#define RE_BIND_LIGHT_UBO 1u
/** Cluster grid SSBO binding. */
#define RE_BIND_CLUSTER_SSBO 2u
/** Shadow cascade samplers binding. */
#define RE_BIND_SHADOW_SAMPLERS 3u
/** Bindless texture array binding. */
#define RE_BIND_BINDLESS_TEXTURES 4u
/** Instance SSBO binding. */
#define RE_BIND_INSTANCE_SSBO 5u
/** Visible list SSBO binding. */
#define RE_BIND_VISIBLE_SSBO 6u
/** Draw args SSBO binding. */
#define RE_BIND_DRAW_ARGS_SSBO 7u
/** Light list SSBO binding. */
#define RE_BIND_LIGHT_LIST_SSBO 8u
/** Bone palette SSBO binding. */
#define RE_BIND_BONE_PALETTE 9u

/** Maximum instances the renderer accepts per frame. */
#define RE_MAX_INSTANCES 16384u

/** Maximum skinned characters per frame. */
#define RE_MAX_CHARACTERS 8u

/** Bindless texture descriptor count. */
#define RE_BINDLESS_COUNT 1024u

/** Shadow cascade count. */
#define RE_SHADOW_CASCADES 2u

/** Shadow map resolution (square). */
#define RE_SHADOW_DIM 2048u

/** Cluster grid dimensions. */
#define RE_CLUSTER_X 16u
#define RE_CLUSTER_Y 8u
#define RE_CLUSTER_Z 16u

/** Cluster grid size (16 * 8 * 16). */
#define RE_CLUSTER_COUNT (RE_CLUSTER_X * RE_CLUSTER_Y * RE_CLUSTER_Z)

/** Maximum point lights. */
#define RE_MAX_POINT_LIGHTS 128u

/**
 * @brief Reinterprets a 32-bit word as a float without changing its bits.
 *
 * The GPU instance record stores the uint32 material id and flags words
 * in the w lanes of two vec4 fields (std430 has no padding between a
 * vec3 and the following scalar). This helper makes that packing
 * explicit on the host side.
 * @param bits Raw 32-bit pattern.
 * @return The same pattern viewed as a float.
 */
static inline float re_bits_to_f32(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = bits;
    return v.f;
}

/**
 * @brief One renderable instance (96 bytes, std430-compatible).
 *
 * The two vec4 fields are deliberate: ReVec3 is 16-byte aligned, so
 * spelling aabb_min as a vec3 followed by a uint32 would insert 12
 * bytes of padding before aabb_max. The GPU shaders read a tightly
 * packed array with a 96-byte stride, which is why the layout is
 * expressed exactly as the std430 record:
 *
 *   mat4 model | vec4 (aabb_min.xyz, material) | vec4 (aabb_max.xyz, flags)
 *
 * The material and flags words are uint32 bit patterns stored in the
 * float lanes; use re_bits_to_f32 when writing them.
 */
typedef struct ReSceneInstance {
    ReMat4 model;              /**< Model matrix. */
    ReVec4 aabb_min_material;  /**< xyz AABB min, w material bits. */
    ReVec4 aabb_max_flags;     /**< xyz AABB max, w flags bits. */
} ReSceneInstance;

_Static_assert(sizeof(ReSceneInstance) == 96u,
               "ReSceneInstance must match the 96-byte std430 GPU record");
_Static_assert(offsetof(ReSceneInstance, aabb_min_material) == 64u,
               "instance AABB min/material must start at byte 64");
_Static_assert(offsetof(ReSceneInstance, aabb_max_flags) == 80u,
               "instance AABB max/flags must start at byte 80");

/** Instance flag: cast shadows. */
#define RE_INSTANCE_SHADOW_CASTER 1u

/**
 * @brief Camera for the frame.
 */
typedef struct ReSceneCamera {
    ReMat4 view;        /**< View matrix. */
    ReMat4 proj;        /**< Projection matrix (reverse Z). */
    ReVec3 position;    /**< Camera position. */
    float far_plane;    /**< Far plane distance. */
} ReSceneCamera;

/**
 * @brief Directional sun light.
 */
typedef struct ReSceneLight {
    ReVec3 direction; /**< Direction the light travels (will be normalized). */
    ReVec3 color;     /**< Radiance. */
    float intensity;  /**< Multiplier. */
    float ambient;    /**< Ambient term added everywhere. */
} ReSceneLight;

/**
 * @brief Point light.
 */
typedef struct RePointLight {
    ReVec3 position; /**< Center. */
    float radius;    /**< Influence radius. */
    ReVec3 color;    /**< Radiance. */
    float intensity; /**< Multiplier. */
} RePointLight;

/**
 * @brief One skinned character draw. Defined after the mesh types below.
 */
typedef struct ReCharacterInstance ReCharacterInstance;

/**
 * @brief Everything the renderer needs for one frame.
 */
typedef struct ReSceneSnapshot {
    const ReSceneInstance *instances; /**< Instance array. */
    uint32_t instance_count;          /**< Instances (<= RE_MAX_INSTANCES). */
    ReSceneCamera camera;             /**< Frame camera. */
    ReSceneLight sun;                 /**< Sun light. */
    const RePointLight *point_lights; /**< Point lights. */
    uint32_t point_light_count;       /**< Point lights (<= RE_MAX_POINT_LIGHTS). */
    ReVec3 clear_color;               /**< Sky color. */
    const ReCharacterInstance *characters; /**< Skinned characters. */
    uint32_t character_count;         /**< Characters (<= RE_MAX_CHARACTERS). */
} ReSceneSnapshot;

/**
 * @brief Keyboard keys exposed to the game layer.
 *
 * The renderer owns the window, so it is the natural place to collect
 * keyboard state. Games poll a snapshot once per frame; the engine does
 * not interpret the keys.
 */
typedef enum ReKey {
    RE_KEY_W = 0,   /**< W. */
    RE_KEY_A,       /**< A. */
    RE_KEY_S,       /**< S. */
    RE_KEY_D,       /**< D. */
    RE_KEY_UP,      /**< Up arrow. */
    RE_KEY_DOWN,    /**< Down arrow. */
    RE_KEY_LEFT,    /**< Left arrow. */
    RE_KEY_RIGHT,   /**< Right arrow. */
    RE_KEY_SPACE,   /**< Space. */
    RE_KEY_LSHIFT,  /**< Left shift. */
    RE_KEY_RSHIFT,  /**< Right shift. */
    RE_KEY_ENTER,   /**< Return / Enter. */
    RE_KEY_R,       /**< R. */
    RE_KEY_COUNT    /**< Number of tracked keys. */
} ReKey;

/**
 * @brief Keyboard snapshot for one frame.
 *
 * Keys are reported as held (down) rather than as edge events, which is
 * what continuous movement needs. Escape is handled by
 * re_renderer_should_close instead of appearing here.
 */
typedef struct ReInput {
    bool down[RE_KEY_COUNT]; /**< True while the key is held. */
} ReInput;

/* --------------------------------------------------------------------- */
/* Character mesh upload (canonical 64-byte vertex)                      */
/* --------------------------------------------------------------------- */

/** Opaque renderer handle (full definition is backend-private). */
typedef struct ReRenderer ReRenderer;

/** Invalid character mesh handle. */
#define RE_CHARACTER_MESH_INVALID 0u

/** Maximum vertices accepted by the upload validator. */
#define RE_CHARACTER_MAX_VERTICES (1u << 24)

/** Maximum indices accepted by the upload validator. */
#define RE_CHARACTER_MAX_INDICES (1u << 26)

/** Maximum submeshes per character mesh. */
#define RE_CHARACTER_MAX_SUBMESHES 64u

/** Maximum engine character materials. */
#define RE_CHARACTER_MAX_MATERIALS 256u

/** Maximum bones addressable by a character mesh joint. */
#define RE_CHARACTER_MAX_BONES 256u

/**
 * @brief Character mesh handle (0 is the only invalid value).
 *
 * Handles are monotonic for a renderer's lifetime and are never reused.
 */
typedef uint32_t ReCharacterMesh;

/**
 * @brief Canonical character vertex (64 bytes, align 16).
 *
 * Weights are float32 on the exact 2^20 grid; the GPU attribute is
 * R32_FLOAT. Joint indices are bounded by bone_count at upload time.
 */
typedef struct ReCharacterVertex {
    ReVec3 position;    /**< Offset 0. */
    ReVec3 normal;      /**< Offset 16. */
    float uv[2];        /**< Offset 32. */
    uint16_t joint[4];  /**< Offset 40. */
    float weight[4];    /**< Offset 48. */
} ReCharacterVertex;

_Static_assert(sizeof(ReCharacterVertex) == 64u,
               "ReCharacterVertex must be 64 bytes");
_Static_assert(offsetof(ReCharacterVertex, position) == 0u,
               "position must start at byte 0");
_Static_assert(offsetof(ReCharacterVertex, normal) == 16u,
               "normal must start at byte 16");
_Static_assert(offsetof(ReCharacterVertex, uv) == 32u,
               "uv must start at byte 32");
_Static_assert(offsetof(ReCharacterVertex, joint) == 40u,
               "joint must start at byte 40");
_Static_assert(offsetof(ReCharacterVertex, weight) == 48u,
               "weight must start at byte 48");

/**
 * @brief One draw range of a character mesh.
 */
typedef struct ReSubmesh {
    uint32_t first_index; /**< First index of the range. */
    uint32_t index_count; /**< Number of indices (may be 0). */
    uint32_t material;    /**< Engine material id (< material_count). */
} ReSubmesh;

/**
 * @brief One skinned character submitted for a frame.
 *
 * The renderer copies @c bone_matrices into its per-frame palette SSBO
 * (binding 9) before drawing. Each entry is the already composed palette
 * matrix @c G_b * IB_b for bone @c b; root motion must be excluded and is
 * applied once through @c root. The palette pointer is borrowed for the
 * duration of re_renderer_render only.
 */
typedef struct ReCharacterInstance {
    ReCharacterMesh mesh;          /**< Live character mesh handle. */
    ReMat4 root;                   /**< Instance root (root motion). */
    const ReMat4 *bone_matrices;   /**< bone_count palette matrices, or NULL. */
    uint32_t bone_count;           /**< 1..RE_CHARACTER_MAX_BONES. */
} ReCharacterInstance;

/**
 * @brief Upload descriptor; the caller owns all three arrays.
 */
typedef struct ReCharacterMeshDesc {
    const ReCharacterVertex *vertices; /**< Vertex array. */
    uint32_t vertex_count;             /**< V (<= RE_CHARACTER_MAX_VERTICES). */
    const uint32_t *indices;           /**< Index array. */
    uint32_t index_count;              /**< I (<= RE_CHARACTER_MAX_INDICES). */
    const ReSubmesh *submeshes;        /**< Submesh array. */
    uint32_t submesh_count;            /**< S (<= RE_CHARACTER_MAX_SUBMESHES). */
} ReCharacterMeshDesc;

/**
 * @brief Result of the last character mesh operation.
 */
typedef enum ReCharacterMeshStatus {
    RE_CHARACTER_MESH_OK = 0,
    RE_CHARACTER_MESH_ERR_ARGUMENT,
    RE_CHARACTER_MESH_ERR_THREAD,
    RE_CHARACTER_MESH_ERR_EMPTY,
    RE_CHARACTER_MESH_ERR_TOO_MANY_VERTICES,
    RE_CHARACTER_MESH_ERR_TOO_MANY_INDICES,
    RE_CHARACTER_MESH_ERR_TOO_MANY_SUBMESHES,
    RE_CHARACTER_MESH_ERR_NO_SUBMESH,
    RE_CHARACTER_MESH_ERR_NULL_ARRAY,
    RE_CHARACTER_MESH_ERR_MATERIAL_COUNT,
    RE_CHARACTER_MESH_ERR_BONE_COUNT,
    RE_CHARACTER_MESH_ERR_NONFINITE,
    RE_CHARACTER_MESH_ERR_WEIGHTS,
    RE_CHARACTER_MESH_ERR_JOINT_RANGE,
    RE_CHARACTER_MESH_ERR_INDEX_RANGE,
    RE_CHARACTER_MESH_ERR_SUBMESH_RANGE,
    RE_CHARACTER_MESH_ERR_MATERIAL_RANGE,
    RE_CHARACTER_MESH_ERR_SUBMESH_OVERLAP,
    RE_CHARACTER_MESH_ERR_NO_SLOT,
    RE_CHARACTER_MESH_ERR_NO_HANDLE
} ReCharacterMeshStatus;

/**
 * @brief Uploads a character mesh. Render thread only.
 *
 * Validation follows CONTRACT_MESH.md C1..C17 in order. Failure returns
 * 0 and commits nothing; inspect re_character_mesh_last_status.
 * @param r Renderer.
 * @param desc Descriptor, read only for the duration of the call.
 * @return A non-zero handle, or 0 on failure.
 */
ReCharacterMesh re_character_mesh_create(struct ReRenderer *r,
                                         const ReCharacterMeshDesc *desc);

/**
 * @brief Destroys a character mesh. Render thread only.
 *
 * destroy(r, 0), a stale handle and a foreign id are no-ops.
 * @param r Renderer.
 * @param mesh Handle returned by re_character_mesh_create.
 */
void re_character_mesh_destroy(struct ReRenderer *r, ReCharacterMesh mesh);

/**
 * @brief Reads the status of the last create/destroy. Render thread only.
 * @param r Renderer (NULL yields ERR_ARGUMENT).
 */
ReCharacterMeshStatus re_character_mesh_last_status(const struct ReRenderer *r);

/**
 * @brief Number of submeshes stored for a live mesh, else 0.
 * @param r Renderer.
 * @param mesh Character mesh handle.
 */
uint32_t re_character_mesh_submesh_count(const struct ReRenderer *r,
                                         ReCharacterMesh mesh);

/**
 * @brief Copies one stored submesh. Writes *out only on success.
 * @param r Renderer.
 * @param mesh Character mesh handle.
 * @param index Submesh index (must be < submesh_count).
 * @param out Destination (must be non-NULL).
 * @return True on success.
 */
bool re_character_mesh_submesh_get(const struct ReRenderer *r,
                                   ReCharacterMesh mesh,
                                   uint32_t index,
                                   ReSubmesh *out);

/**
 * @brief Renderer configuration.
 */
typedef struct ReRenderConfig {
    bool windowed;    /**< True = create a window + swapchain. */
    uint32_t width;   /**< Window / render width. */
    uint32_t height;  /**< Window / render height. */
    const char *title; /**< Window title. */
    int32_t window_x; /**< Initial window x, or -1 for the default. */
    int32_t window_y; /**< Initial window y, or -1 for the default. */
} ReRenderConfig;

/**
 * @brief Creates the best available renderer.
 *
 * Tries the Vulkan backend (when compiled in and a device exists),
 * otherwise falls back to the null renderer, which keeps frame pacing
 * but performs no rasterization. Returns NULL only on catastrophic
 * allocation failure.
 * @param cfg Configuration.
 */
ReRenderer *re_renderer_create(const ReRenderConfig *cfg);

/**
 * @brief Renders one frame of the snapshot.
 * @param r Renderer.
 * @param scene Scene to draw.
 * @return False on a device-loss-class error.
 */
bool re_renderer_render(ReRenderer *r, const ReSceneSnapshot *scene);

/**
 * @brief True when the user closed the window (always false headless).
 *
 * Also pumps pending window events, so calling it once per frame keeps
 * the input snapshot fresh.
 * @param r Renderer.
 */
bool re_renderer_should_close(const ReRenderer *r);

/**
 * @brief Reports the presentation extent of the current frame.
 *
 * This can differ from ReRenderConfig::width/height: XWayland and
 * fractional desktop scaling make the swapchain larger than the logical
 * window. Games building their projection from the window size should
 * use this extent instead.
 * @param r Renderer.
 * @param width Receives the width, or 0 when unavailable (null backend).
 * @param height Receives the height, or 0 when unavailable.
 */
void re_renderer_extent(const ReRenderer *r, uint32_t *width, uint32_t *height);

/**
 * @brief True when the renderer is the no-window null fallback.
 *
 * Games use this to switch to an autopilot/demo mode on machines where
 * Vulkan or a display is unavailable.
 * @param r Renderer (NULL counts as null).
 */
bool re_renderer_is_null(const ReRenderer *r);

/**
 * @brief Copies the current keyboard snapshot.
 *
 * Pumps pending window events first. Null and headless backends report
 * every key as up. Unknown renderer pointers are treated as headless.
 * @param r Renderer.
 * @param out Receives the snapshot (zeroed first).
 */
void re_renderer_poll_input(ReRenderer *r, ReInput *out);

/**
 * @brief Tears the renderer down.
 * @param r Renderer.
 */
void re_renderer_destroy(ReRenderer *r);

/**
 * @brief Creates the null renderer directly (no Vulkan at all).
 * @param cfg Configuration (windowed is ignored).
 */
ReRenderer *re_null_renderer_create(const ReRenderConfig *cfg);

#endif /* RE_RENDERER_H */
