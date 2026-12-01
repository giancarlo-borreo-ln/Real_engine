/**
 * @file re_import.h
 * @brief glTF 2.0 (GLB) and OBJ character importer.
 *
 * Implements verify/engine_character/CONTRACT_IMPORT.md: bounded parsing,
 * exact q20 weights, mandatory R_y(+90) frame conversion, inverse-bind
 * conjugation and strictly increasing animation keys.  An accepted asset
 * owns every buffer it references; release it exactly once with
 * re_import_destroy().
 */
#ifndef RE_IMPORT_H
#define RE_IMPORT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "re_anim.h"
#include "re_renderer.h"

/** Maximum accepted input size (CONTRACT_IMPORT P1). */
#define RE_IMPORT_MAX_FILE_SIZE (1ull << 30)

/** Absent PBR texture slot sentinel. */
#define RE_TEXTURE_NONE UINT32_MAX

/** Maximum clips produced by one import. */
#define RE_IMPORT_MAX_CLIPS 128u

/** Total, closed set of import results (CONTRACT_IMPORT §0). */
typedef enum ReImportStatus {
    RE_IMPORT_OK = 0,
    RE_IMPORT_ERR_ARG = 1,
    RE_IMPORT_ERR_TOO_LARGE = 2,
    RE_IMPORT_ERR_BOUNDS = 3,
    RE_IMPORT_ERR_COUNT = 4,
    RE_IMPORT_ERR_ACCESSOR = 5,
    RE_IMPORT_ERR_NOT_TRIANGLES = 6,
    RE_IMPORT_ERR_INDEX_RANGE = 7,
    RE_IMPORT_ERR_WEIGHT = 8,
    RE_IMPORT_ERR_JOINT = 9,
    RE_IMPORT_ERR_MATERIAL = 10,
    RE_IMPORT_ERR_TEXTURE = 11,
    RE_IMPORT_ERR_UV = 12,
    RE_IMPORT_ERR_COORD = 13,
    RE_IMPORT_ERR_HIERARCHY = 14,
    RE_IMPORT_ERR_ANIM = 15,
    RE_IMPORT_ERR_OOM = 16,
    RE_IMPORT_ERR_BUSY = 17,
    RE_IMPORT_ERR_DESTROYED = 18,
    RE_IMPORT_ERR_COORD_RANGE = 19,
    RE_IMPORT_ERR_METADATA = 20
} ReImportStatus;

/** One imported PBR material.  Texture fields use RE_TEXTURE_NONE. */
typedef struct ReImportMaterial {
    float base_color[4];  /**< Linear base-colour RGBA. */
    float metallic;       /**< Metallic factor in [0,1]. */
    float roughness;      /**< Roughness factor in [0,1]. */
    float emissive[3];    /**< Emissive factor, non-negative. */
    uint32_t base_color_texture;         /**< Texture index or sentinel. */
    uint32_t metallic_roughness_texture; /**< Texture index or sentinel. */
    uint32_t normal_texture;             /**< Texture index or sentinel. */
    uint32_t occlusion_texture;          /**< Texture index or sentinel. */
    uint32_t emissive_texture;           /**< Texture index or sentinel. */
} ReImportMaterial;

/**
 * @brief Imported character asset.
 *
 * @c mesh points at the owned vertex/index/submesh arrays.  @c state is
 * private bookkeeping; callers must not modify it.
 */
typedef struct ReImportedAsset {
    uint32_t state;                        /**< Private lifecycle marker. */
    ReCharacterMeshDesc mesh;              /**< Borrowed-at-upload descriptor. */
    ReCharacterVertex *vertices;           /**< Owned V vertices. */
    uint32_t *indices;                     /**< Owned I indices. */
    ReSubmesh *submeshes;                  /**< Owned S submeshes. */
    uint32_t material_count;               /**< M <= 256. */
    ReImportMaterial materials[RE_CHARACTER_MAX_MATERIALS];
    uint32_t texture_count;                /**< T <= RE_BINDLESS_COUNT. */
    bool has_skeleton;                     /**< True when a skin was imported. */
    ReAnimSkeleton skeleton;               /**< Validated, topologically sorted. */
    uint32_t clip_count;                   /**< Number of imported clips. */
    ReAnimClip *clips;                     /**< Owned clip array. */
} ReImportedAsset;

/**
 * @brief Imports GLB/glTF 2.0 bytes, or an OBJ text file.
 *
 * The format is selected from the bytes: GLB magic, a leading '{' for glTF
 * JSON, otherwise OBJ.  On success the caller owns @p out and must call
 * re_import_destroy() exactly once.  On failure @p out is untouched.
 * @param bytes Input bytes, copied before return.
 * @param n Input length in bytes.
 * @param out Destination asset (must be non-NULL).
 * @return RE_IMPORT_OK or a deterministic error code.
 */
ReImportStatus re_import(const void *bytes, size_t n, ReImportedAsset *out);

/**
 * @brief Imports an OBJ with an optional plain-text skin sidecar.
 *
 * Sidecar grammar (one record per line, '#' comments allowed):
 * @code
 * bone <parent> <tx> <ty> <tz> <qx> <qy> <qz> <qw>
 * joint <vertex> <j0> <q0> <j1> <q1> <j2> <q2> <j3> <q3>
 * @endcode
 * Parents must precede children; q values are exact 2^20 weights.
 * @param obj OBJ bytes.
 * @param obj_n OBJ length.
 * @param sidecar Sidecar bytes or NULL.
 * @param sidecar_n Sidecar length (ignored when sidecar is NULL).
 * @param out Destination asset.
 * @return RE_IMPORT_OK or a deterministic error code.
 */
ReImportStatus re_import_obj(const void *obj, size_t obj_n,
                             const void *sidecar, size_t sidecar_n,
                             ReImportedAsset *out);

/**
 * @brief Releases an imported asset exactly once.
 *
 * A second call is a no-op; a never-initialised asset is left untouched.
 * @param asset Asset returned by re_import().
 */
void re_import_destroy(ReImportedAsset *asset);

#endif /* RE_IMPORT_H */
