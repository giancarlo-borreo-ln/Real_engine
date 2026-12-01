/**
 * @file re_anim.h
 * @brief Skeleton, keyframe-clip and root-motion runtime.
 *
 * This module implements the runtime obligations of
 * verify/engine_character/CONTRACT_ANIM.md:
 *
 *  - a single-rooted, topologically ordered skeleton with at most 256 bones
 *    and depth at most 64;
 *  - strictly increasing key times, clamped sampling and looping wrap;
 *  - quaternion slerp with shortest-arc correction and unit renormalisation;
 *  - canonical weighted blending on the 2^20 fixed-point grid;
 *  - optional per-joint rotation limits;
 *  - finite-input fallback to the rigid bind pose;
 *  - root motion split out of the pelvis channel and applied exactly once to
 *    the instance root matrix;
 *  - the 64-byte palette entry M_b = G_b * IB_b handed to ReCharacterInstance.
 *
 * Ownership: skeleton, clip and pose storage are caller-owned. Clip channels
 * point at caller-owned key arrays; the runtime never allocates and never
 * retains a pointer after a call returns. All entry points are render-thread
 * only (CONTRACT_ANIM TH1) and read-only with respect to validated inputs.
 */
#ifndef RE_ANIM_H
#define RE_ANIM_H

#include <stdbool.h>
#include <stdint.h>

#include "re_renderer.h"
#include "re_vec.h"

/** Maximum bones in one skeleton. */
#define RE_ANIM_MAX_BONES 256u
/** Maximum hierarchy depth. */
#define RE_ANIM_MAX_DEPTH 64u
/** Maximum keys per animated channel. */
#define RE_ANIM_MAX_KEYS 4096u
/** Maximum clips in a runtime registry. */
#define RE_ANIM_MAX_CLIPS 128u
/** Maximum events per clip. */
#define RE_ANIM_MAX_EVENTS 256u

/** Canonical weight fixed-point scale W = 2^20. */
#define RE_ANIM_WEIGHT_SCALE 1048576u

/** Finite-value cap from CONTRACT_ANIM §0. */
#define RE_ANIM_CAP 1000000.0f

/** Palette entries are the 64-byte column-major matrices of re_vec.h. */
_Static_assert(sizeof(ReMat4) == 64u,
               "bone palette entries must be 64 bytes");

/** Sentinel returned by the event collector when the output is too small. */
#define RE_ANIM_EVENT_OVERFLOW UINT32_MAX

/**
 * @brief One skeleton bone: parent index, rigid bind local, optional limit.
 *
 * parent == -1 is the unique root. For b >= 1 the validator requires
 * 0 <= parent < b, which makes the array a topological order.
 */
typedef struct ReAnimBone {
    int32_t parent;             /**< Parent bone, or -1 for the root. */
    ReQuat bind_rotation;       /**< Unit bind local rotation. */
    ReVec3 bind_translation;    /**< Bind local translation. */
    ReVec3 limit_axis;          /**< Normalised twist axis when limited. */
    float limit_lo;             /**< Minimum signed twist angle (radians). */
    float limit_hi;             /**< Maximum signed twist angle (radians). */
    bool has_limit;             /**< True when the joint limit is active. */
} ReAnimBone;

/**
 * @brief Validated skeleton plus derived inverse-bind data.
 */
typedef struct ReAnimSkeleton {
    uint32_t bone_count;                        /**< 1..RE_ANIM_MAX_BONES. */
    ReAnimBone bones[RE_ANIM_MAX_BONES];         /**< Topological bone array. */
    uint8_t depth[RE_ANIM_MAX_BONES];            /**< Derived depth per bone. */
    ReMat4 inverse_bind[RE_ANIM_MAX_BONES];      /**< IB_b = G_bind,b^-1. */
} ReAnimSkeleton;

/**
 * @brief One key: strictly increasing time plus local rotation/translation.
 */
typedef struct ReAnimKey {
    float time;          /**< Key time in seconds. */
    ReQuat rotation;     /**< Local rotation (normalised on sampling). */
    ReVec3 translation;  /**< Local translation. */
} ReAnimKey;

/**
 * @brief One bone channel.
 *
 * An animated channel has key_count >= 2 and strictly increasing times.
 * A constant channel stores one key and sets constant = true.
 */
typedef struct ReAnimChannel {
    uint32_t bone;            /**< Target bone index. */
    uint32_t key_count;       /**< 1 (constant) or 2..RE_ANIM_MAX_KEYS. */
    bool constant;            /**< True for the one-key constant form. */
    const ReAnimKey *keys;    /**< Caller-owned key array. */
} ReAnimChannel;

/**
 * @brief One clip event (time, id). Times are sorted and clamped to the clip.
 */
typedef struct ReAnimEvent {
    float time;   /**< Event time. */
    uint32_t id;  /**< Event identifier (caller-defined). */
} ReAnimEvent;

/**
 * @brief Validated clip. Channel/event storage is inline; keys are borrowed.
 */
typedef struct ReAnimClip {
    bool looping;                              /**< Loop or clamp. */
    uint32_t channel_count;                    /**< 0..RE_ANIM_MAX_BONES. */
    uint32_t event_count;                      /**< 0..RE_ANIM_MAX_EVENTS. */
    float start_time;                          /**< Filled by validation. */
    float end_time;                            /**< Filled by validation. */
    ReAnimChannel channels[RE_ANIM_MAX_BONES]; /**< One channel per bone. */
    ReAnimEvent events[RE_ANIM_MAX_EVENTS];    /**< Sorted events. */
} ReAnimClip;

/**
 * @brief Local pose: one rotation and translation per bone.
 */
typedef struct ReAnimPose {
    uint32_t bone_count;              /**< Number of valid entries. */
    ReQuat rotation[RE_ANIM_MAX_BONES]; /**< Local rotations. */
    ReVec3 translation[RE_ANIM_MAX_BONES]; /**< Local translations. */
} ReAnimPose;

/**
 * @brief Root motion extracted from the pelvis root channel.
 *
 * The translation carries the horizontal displacement and the vertical
 * jump/serve component; yaw is the rotation about the world Y axis.
 */
typedef struct ReAnimRootMotion {
    ReVec3 translation; /**< Full pelvis translation. */
    float yaw;          /**< Yaw about +Y, radians. */
} ReAnimRootMotion;

/**
 * @brief Root-motion data class used by the R4 validator.
 */
typedef enum ReAnimRootKind {
    RE_ANIM_ROOT_LOOP = 0, /**< Loop: returns to start, bounded yaw. */
    RE_ANIM_ROOT_JUMP,     /**< Jump: 0 <= t_y <= 0.60 m. */
    RE_ANIM_ROOT_SERVE     /**< Serve: 0 <= t_y <= 0.10 m. */
} ReAnimRootKind;

/**
 * @brief Validates a skeleton and computes depth and inverse-bind matrices.
 *
 * Enforces T1 (single rooted tree), T2 (parent < child), T3 (depth <= 64),
 * finite bind data and well-formed limits (lo <= hi, finite axis).
 * @param s Skeleton to validate and complete (non-NULL).
 * @return True when every invariant holds; false leaves no partial claim.
 */
bool re_anim_skeleton_validate(ReAnimSkeleton *s);

/**
 * @brief Fills a pose with the skeleton's rigid bind locals.
 * @param s Validated skeleton.
 * @param out Receives bone_count and bind rotations/translations.
 */
void re_anim_bind_pose(const ReAnimSkeleton *s, ReAnimPose *out);

/**
 * @brief Validates a clip against a skeleton.
 *
 * Enforces C1 (strictly increasing key times), N1/N2 (counts and bone
 * indices), E1 (event times in range) and the constant-channel form. Sets
 * start_time/end_time and rejects a looping clip with duration <= 0.
 * @param s Validated skeleton that bounds the channel bone indices.
 * @param c Clip to validate and complete (non-NULL).
 * @return True on success.
 */
bool re_anim_clip_validate(const ReAnimSkeleton *s, ReAnimClip *c);

/**
 * @brief Clamps one animated angle into its joint interval and rebuilds q.
 *
 * The rotation is decomposed into axis and magnitude; the magnitude is
 * clamped to [lo, hi] before the quaternion is rebuilt. The axis is taken
 * from the input rotation and falls back to +Y for the identity rotation.
 * @param q Input rotation (normalised on entry).
 * @param has_limit Whether a limit applies.
 * @param axis Normalised twist axis (zero falls back to +Y).
 * @param lo Minimum signed twist angle (radians).
 * @param hi Maximum signed twist angle (radians).
 * @return Limited unit quaternion.
 */
ReQuat re_anim_limit_apply(ReQuat q, bool has_limit, ReVec3 axis, float lo,
                           float hi);

/**
 * @brief Samples one channel at a tick (clamped, loop handled by caller).
 *
 * Non-finite tick/key data or a malformed interval returns false. The phase
 * is clamped to [0,1] and a zero-length interval is never divided.
 * @param ch Validated channel.
 * @param s Skeleton that owns the joint limits (may be NULL to skip limits).
 * @param tick Query time.
 * @param out_rotation Receives the sampled rotation.
 * @param out_translation Receives the sampled translation.
 * @return True when the sample is finite and valid.
 */
bool re_anim_sample_channel(const ReAnimChannel *ch, const ReAnimSkeleton *s,
                            float tick, ReQuat *out_rotation,
                            ReVec3 *out_translation);

/**
 * @brief Evaluates a clip into a full local pose.
 *
 * Bones without a channel keep their bind local. The root channel is
 * consumed by the root-motion output, not written into pose[0]. Any
 * non-finite input produces the complete bind pose and returns false (F2).
 * @param s Validated skeleton.
 * @param c Validated clip.
 * @param tick Clip-local time.
 * @param out_pose Receives the local pose.
 * @param out_root Optional root motion; zero when the clip has no root channel.
 * @return True on success.
 */
bool re_anim_evaluate(const ReAnimSkeleton *s, const ReAnimClip *c, float tick,
                      ReAnimPose *out_pose, ReAnimRootMotion *out_root);

/**
 * @brief Blends n poses with canonical weights on the 2^20 grid.
 *
 * Weights must be non-negative and sum to W, or all be zero for the rigid
 * bind-local fallback (identity rotation, zero translation). Rotations use a
 * hemisphere-corrected weighted nlerp in the fixed input order (B4).
 * @param n Number of poses (>= 1).
 * @param poses Pose array with a common bone_count.
 * @param weights Weight array; q_i in [0, W].
 * @param out Receives the blended pose.
 * @return True when the weight vector is valid and all inputs are finite.
 */
bool re_anim_blend_pose(uint32_t n, const ReAnimPose *poses,
                        const uint32_t *weights, ReAnimPose *out);

/**
 * @brief Splits root motion out of the pelvis (bone 0) channel.
 * @param s Validated skeleton.
 * @param c Validated clip.
 * @param tick Clip-local time.
 * @param out Receives the pelvis translation and yaw.
 * @return False on non-finite input; out is then the zero root motion.
 */
bool re_anim_split_root_motion(const ReAnimSkeleton *s, const ReAnimClip *c,
                               float tick, ReAnimRootMotion *out);

/**
 * @brief Applies root motion once to an instance root matrix C.
 *
 * C = translate(t_root) * R_y(yaw). On non-finite input C becomes the
 * identity matrix and the function returns false (R3). This is the only
 * writer of C in this module.
 * @param instance_root Receives C.
 * @param root Root motion.
 * @return True when the transform is finite.
 */
bool re_anim_apply_root_motion(ReMat4 *instance_root,
                               const ReAnimRootMotion *root);

/**
 * @brief Checks the R4 root-motion data bounds for a clip.
 *
 * Horizontal displacement per key is at most 0.02 m, the vertical component
 * lies in the jump/serve interval, endpoints return to bind within 1 mm and a
 * looping clip's yaw delta is at most 0.5 degrees.
 * @param s Validated skeleton.
 * @param c Validated clip.
 * @param kind Root-motion data class.
 * @return True when the clip satisfies the class bounds.
 */
bool re_anim_root_motion_validate(const ReAnimSkeleton *s,
                                  const ReAnimClip *c, ReAnimRootKind kind);

/**
 * @brief Computes world bone transforms in one increasing pass (T2).
 * @param s Validated skeleton.
 * @param pose Local pose matching s.
 * @param out Receives bone_count matrices.
 * @param capacity Output capacity (>= s->bone_count).
 * @return False on size mismatch or non-finite pose data.
 */
bool re_anim_world_matrices(const ReAnimSkeleton *s, const ReAnimPose *pose,
                            ReMat4 *out, uint32_t capacity);

/**
 * @brief Builds the palette M_b = G_b * IB_b (64 bytes per entry).
 * @param s Validated skeleton.
 * @param pose Local pose matching s.
 * @param out Receives bone_count palette matrices.
 * @param capacity Output capacity (>= s->bone_count).
 * @return False on size mismatch or non-finite pose data.
 */
bool re_anim_build_palette(const ReAnimSkeleton *s, const ReAnimPose *pose,
                           ReMat4 *out, uint32_t capacity);

/**
 * @brief Collects events firing in the interval (prev, cur].
 *
 * Implements E2 for non-looping clips and E3 for the wrapped interval. When
 * the matching set exceeds capacity the function returns
 * RE_ANIM_EVENT_OVERFLOW and writes nothing (E4).
 * @param c Validated clip.
 * @param prev Previous frame time.
 * @param cur Current frame time.
 * @param out Event-id output array (may be NULL only when no events fire).
 * @param capacity Output capacity.
 * @return Number of fired ids, or RE_ANIM_EVENT_OVERFLOW.
 */
uint32_t re_anim_collect_events(const ReAnimClip *c, float prev, float cur,
                                uint32_t *out, uint32_t capacity);

/**
 * @brief Builds the palette and fills a ReCharacterInstance in one call.
 *
 * The palette already contains G_b * IB_b and excludes root motion; @p root
 * is copied into ReCharacterInstance::root, which the renderer applies once.
 * @param s Validated skeleton.
 * @param pose Local pose matching s.
 * @param palette Caller buffer of at least s->bone_count matrices.
 * @param palette_capacity Buffer capacity.
 * @param mesh Live character mesh handle.
 * @param root Optional root motion; NULL is the identity.
 * @param out Receives the character instance.
 * @return False on invalid sizes, non-finite pose or non-finite root.
 */
bool re_anim_character_instance(const ReAnimSkeleton *s,
                                const ReAnimPose *pose, ReMat4 *palette,
                                uint32_t palette_capacity,
                                ReCharacterMesh mesh,
                                const ReAnimRootMotion *root,
                                ReCharacterInstance *out);

#endif /* RE_ANIM_H */
