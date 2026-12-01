/**
 * @file re_null_internal.h
 * @brief Concrete null renderer state.
 *
 * re_renderer.h keeps ReRenderer opaque. The null backend and the
 * character mesh upload path share this single definition so both see
 * the same layout.
 */
#ifndef RE_NULL_INTERNAL_H
#define RE_NULL_INTERNAL_H

#include "re_character_internal.h"
#include "re_renderer.h"

/**
 * @brief Private state of the null renderer.
 *
 * is_null is the first field and the character table follows it, so the
 * shared dispatch code can identify a null renderer by the leading tag.
 */
struct ReRenderer {
    bool is_null;                    /**< Backend tag (always true here). */
    ReCharacterMeshTable character_meshes; /**< Mesh registry. */
    uintptr_t render_thread;         /**< Thread that created the renderer. */
    uint64_t start_ns;               /**< Creation timestamp. */
    uint64_t frame_count;            /**< Frames paced so far. */
    uint64_t last_report_ns;         /**< Timestamp of the last report line. */
    uint32_t width;                  /**< Requested width (informational). */
    uint32_t height;                 /**< Requested height (informational). */
    const char *title;               /**< Requested title (not owned). */
    bool windowed;                   /**< Requested windowing (ignored). */
    bool should_close;               /**< Close request; never set here. */
};

#endif /* RE_NULL_INTERNAL_H */
