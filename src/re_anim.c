/**
 * @file re_anim.c
 * @brief Skeleton, keyframe sampling, blending, root motion and palette.
 *
 * See re_anim.h and verify/engine_character/CONTRACT_ANIM.md.
 */
#include "re_anim.h"

#include <math.h>
#include <string.h>

/** @brief True when v is finite and inside the contract cap. */
static bool anim_finite(float v)
{
    return isfinite(v) && v >= -RE_ANIM_CAP && v <= RE_ANIM_CAP;
}

/** @brief True when every quaternion component is a finite contract value. */
static bool anim_quat_finite(ReQuat q)
{
    return anim_finite(q.x) && anim_finite(q.y) && anim_finite(q.z) &&
           anim_finite(q.w);
}

/** @brief True when every vector component is a finite contract value. */
static bool anim_vec_finite(ReVec3 v)
{
    return anim_finite(v.x) && anim_finite(v.y) && anim_finite(v.z);
}

/** @brief Clamps t to [0,1]; NaN maps to 0 (defensive). */
static float anim_clamp01(float t)
{
    if (!(t >= 0.0f)) {
        return 0.0f;
    }
    if (t > 1.0f) {
        return 1.0f;
    }
    return t;
}

/** @brief Clamps v to [lo,hi] with lo <= hi. */
static float anim_clamp(float v, float lo, float hi)
{
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

/** @brief Largest key index i in [0, count-2] with keys[i].time <= s. */
static uint32_t anim_find_interval(const ReAnimKey *keys, uint32_t count,
                                   float s)
{
    uint32_t lo = 0u;
    uint32_t hi = count - 1u;

    while (lo + 1u < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;

        if (keys[mid].time <= s) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/**
 * @brief Maps a tick into the clip range, wrapping a looping clip (C3/C4).
 * @return False when the tick or the clip range is non-finite/empty.
 */
static bool anim_local_time(const ReAnimClip *c, float tick, float *out)
{
    float start = c->start_time;
    float end = c->end_time;
    float duration;
    float rel;

    if (!anim_finite(tick) || !anim_finite(start) || !anim_finite(end) ||
        !(end >= start)) {
        return false;
    }
    if (!c->looping) {
        *out = anim_clamp(tick, start, end);
        return true;
    }
    if (!(end > start)) {
        return false;
    }
    duration = end - start;
    rel = fmodf(tick - start, duration);
    if (rel < 0.0f) {
        rel += duration;
    }
    *out = start + rel;
    return true;
}

/** @brief Finds a channel for bone b, or NULL. */
static const ReAnimChannel *anim_find_channel(const ReAnimClip *c,
                                              uint32_t bone)
{
    uint32_t i;

    for (i = 0u; i < c->channel_count; ++i) {
        if (c->channels[i].bone == bone) {
            return &c->channels[i];
        }
    }
    return NULL;
}

/** @brief Returns the root (bone 0) channel, or NULL. */
static const ReAnimChannel *anim_root_channel(const ReAnimClip *c)
{
    return anim_find_channel(c, 0u);
}

bool re_anim_skeleton_validate(ReAnimSkeleton *s)
{
    uint32_t n;
    uint32_t b;
    ReMat4 world[RE_ANIM_MAX_BONES];

    if (s == NULL) {
        return false;
    }
    n = s->bone_count;
    if (n == 0u || n > RE_ANIM_MAX_BONES) {
        return false;
    }
    for (b = 0u; b < n; ++b) {
        ReAnimBone *bone = &s->bones[b];

        if (b == 0u) {
            if (bone->parent != -1) {
                return false;
            }
        } else if (bone->parent < 0 || (uint32_t)bone->parent >= b) {
            return false;
        }
        if (!anim_quat_finite(bone->bind_rotation) ||
            !anim_vec_finite(bone->bind_translation)) {
            return false;
        }
        bone->bind_rotation = re_quat_normalize(bone->bind_rotation);
        if (bone->has_limit) {
            if (!anim_vec_finite(bone->limit_axis) ||
                !anim_finite(bone->limit_lo) || !anim_finite(bone->limit_hi) ||
                bone->limit_lo > bone->limit_hi) {
                return false;
            }
            bone->limit_axis = re_vec3_normalize(bone->limit_axis);
        }
    }
    for (b = 0u; b < n; ++b) {
        if (b == 0u) {
            s->depth[b] = 0u;
        } else {
            uint32_t parent = (uint32_t)s->bones[b].parent;

            s->depth[b] = (uint8_t)(s->depth[parent] + 1u);
            if (s->depth[b] > RE_ANIM_MAX_DEPTH) {
                return false;
            }
        }
    }
    for (b = 0u; b < n; ++b) {
        ReVec3 one = re_vec3_make(1.0f, 1.0f, 1.0f);
        ReMat4 local = re_mat4_compose(s->bones[b].bind_translation,
                                       s->bones[b].bind_rotation, one);

        if (b == 0u) {
            world[b] = local;
        } else {
            world[b] = re_mat4_mul(world[(uint32_t)s->bones[b].parent], local);
        }
        s->inverse_bind[b] = re_mat4_affine_inverse(world[b]);
    }
    return true;
}

void re_anim_bind_pose(const ReAnimSkeleton *s, ReAnimPose *out)
{
    uint32_t b;

    if (s == NULL || out == NULL) {
        return;
    }
    out->bone_count = s->bone_count;
    for (b = 0u; b < s->bone_count; ++b) {
        out->rotation[b] = s->bones[b].bind_rotation;
        out->translation[b] = s->bones[b].bind_translation;
    }
}

bool re_anim_clip_validate(const ReAnimSkeleton *s, ReAnimClip *c)
{
    bool seen[RE_ANIM_MAX_BONES] = {false};
    float start = RE_ANIM_CAP;
    float end = -RE_ANIM_CAP;
    uint32_t i;

    if (s == NULL || c == NULL || s->bone_count == 0u ||
        c->channel_count > RE_ANIM_MAX_BONES ||
        c->event_count > RE_ANIM_MAX_EVENTS) {
        return false;
    }
    for (i = 0u; i < c->channel_count; ++i) {
        const ReAnimChannel *ch = &c->channels[i];
        uint32_t k;

        if (ch->bone >= s->bone_count || seen[ch->bone]) {
            return false;
        }
        seen[ch->bone] = true;
        if (ch->keys == NULL || ch->key_count == 0u ||
            ch->key_count > RE_ANIM_MAX_KEYS) {
            return false;
        }
        if (ch->constant && ch->key_count != 1u) {
            return false;
        }
        if (!ch->constant && ch->key_count < 2u) {
            return false;
        }
        for (k = 0u; k < ch->key_count; ++k) {
            const ReAnimKey *key = &ch->keys[k];

            if (!anim_finite(key->time) ||
                !anim_quat_finite(key->rotation) ||
                !anim_vec_finite(key->translation)) {
                return false;
            }
            if (k > 0u && !(ch->keys[k - 1u].time < key->time)) {
                return false;
            }
            if (key->time < start) {
                start = key->time;
            }
            if (key->time > end) {
                end = key->time;
            }
        }
    }
    if (start > end) {
        start = 0.0f;
        end = 0.0f;
    }
    for (i = 0u; i < c->event_count; ++i) {
        const ReAnimEvent *event = &c->events[i];

        if (!anim_finite(event->time) || event->time < start ||
            event->time > end) {
            return false;
        }
        if (i > 0u && event->time < c->events[i - 1u].time) {
            return false;
        }
    }
    if (c->looping && !(end > start)) {
        return false;
    }
    c->start_time = start;
    c->end_time = end;
    return true;
}

/** @brief Wraps an angle into [-pi, pi]. */
static float anim_wrap_pi(float angle)
{
    while (angle > 3.14159265358979323846f) {
        angle -= 6.28318530717958647692f;
    }
    while (angle < -3.14159265358979323846f) {
        angle += 6.28318530717958647692f;
    }
    return angle;
}

ReQuat re_anim_limit_apply(ReQuat q, bool has_limit, ReVec3 axis, float lo,
                           float hi)
{
    ReQuat twist;
    ReQuat swing;
    float w;
    float v;
    float len;
    float original;
    float angle;

    if (!has_limit) {
        return re_quat_normalize(q);
    }
    q = re_quat_normalize(q);
    if (!anim_quat_finite(q)) {
        return re_quat_identity();
    }
    axis = re_vec3_normalize(axis);
    if (re_vec3_length_sq(axis) < 1e-12f) {
        axis = re_vec3_make(0.0f, 1.0f, 0.0f);
    }
    /* Twist component of q about the limit axis: (dot(q.xyz, axis), q.w). */
    v = q.x * axis.x + q.y * axis.y + q.z * axis.z;
    w = q.w;
    len = sqrtf(v * v + w * w);
    if (!(len > 1e-8f)) {
        return q;
    }
    original = anim_wrap_pi(2.0f * atan2f(v / len, w / len));
    angle = anim_clamp(original, lo, hi);
    twist = re_quat_from_axis_angle(axis, angle);
    swing = re_quat_mul(re_quat_conjugate(
                            re_quat_from_axis_angle(axis, original)),
                        q);
    return re_quat_normalize(re_quat_mul(twist, swing));
}

bool re_anim_sample_channel(const ReAnimChannel *ch, const ReAnimSkeleton *s,
                            float tick, ReQuat *out_rotation,
                            ReVec3 *out_translation)
{
    const ReAnimKey *keys;
    uint32_t count;
    uint32_t i;
    float s_time;
    float denom;
    float u;
    ReQuat rot;
    ReVec3 trans;

    if (ch == NULL || out_rotation == NULL || out_translation == NULL ||
        ch->keys == NULL || ch->key_count == 0u ||
        !anim_finite(tick)) {
        return false;
    }
    keys = ch->keys;
    count = ch->key_count;
    if (count == 1u || ch->constant) {
        rot = re_quat_normalize(keys[0].rotation);
        trans = keys[0].translation;
        if (!anim_quat_finite(rot) || !anim_vec_finite(trans)) {
            return false;
        }
        *out_rotation = rot;
        *out_translation = trans;
        return true;
    }
    if (!anim_finite(keys[0].time) || !anim_finite(keys[count - 1u].time)) {
        return false;
    }
    s_time = anim_clamp(tick, keys[0].time, keys[count - 1u].time);
    i = anim_find_interval(keys, count, s_time);
    denom = keys[i + 1u].time - keys[i].time;
    if (!(denom > 0.0f) || !anim_finite(denom)) {
        /* C1 defence in depth: never divide by a zero interval. */
        i = 0u;
        denom = 0.0f;
    }
    u = (denom > 0.0f) ? anim_clamp01((s_time - keys[i].time) / denom) : 0.0f;
    rot = re_quat_slerp(keys[i].rotation, keys[i + 1u].rotation, u);
    rot = re_quat_normalize(rot);
    trans = re_vec3_lerp(keys[i].translation, keys[i + 1u].translation, u);
    if (!anim_quat_finite(rot) || !anim_vec_finite(trans)) {
        return false;
    }
    if (s != NULL && ch->bone > 0u && ch->bone < s->bone_count) {
        const ReAnimBone *bone = &s->bones[ch->bone];

        rot = re_anim_limit_apply(rot, bone->has_limit, bone->limit_axis,
                                  bone->limit_lo, bone->limit_hi);
    }
    *out_rotation = rot;
    *out_translation = trans;
    return true;
}

bool re_anim_evaluate(const ReAnimSkeleton *s, const ReAnimClip *c, float tick,
                      ReAnimPose *out_pose, ReAnimRootMotion *out_root)
{
    float local;
    uint32_t i;
    ReAnimPose pose;
    ReAnimRootMotion root = {re_vec3_zero(), 0.0f};

    if (s == NULL || c == NULL || out_pose == NULL) {
        return false;
    }
    re_anim_bind_pose(s, &pose);
    if (!anim_local_time(c, tick, &local)) {
        *out_pose = pose;
        if (out_root != NULL) {
            *out_root = root;
        }
        return false;
    }
    for (i = 0u; i < c->channel_count; ++i) {
        const ReAnimChannel *ch = &c->channels[i];
        ReQuat rot;
        ReVec3 trans;

        if (!re_anim_sample_channel(ch, s, local, &rot, &trans)) {
            *out_pose = pose;
            if (out_root != NULL) {
                *out_root = root;
            }
            return false;
        }
        if (ch->bone == 0u) {
            ReVec3 fwd;

            root.translation = trans;
            fwd = re_quat_rotate_vec3(re_quat_normalize(rot),
                                      re_vec3_make(0.0f, 0.0f, 1.0f));
            root.yaw = atan2f(fwd.x, fwd.z);
        } else {
            pose.rotation[ch->bone] = rot;
            pose.translation[ch->bone] = trans;
        }
    }
    if (!anim_vec_finite(root.translation) || !anim_finite(root.yaw)) {
        re_anim_bind_pose(s, out_pose);
        if (out_root != NULL) {
            *out_root = root;
        }
        return false;
    }
    *out_pose = pose;
    if (out_root != NULL) {
        *out_root = root;
    }
    return true;
}

bool re_anim_blend_pose(uint32_t n, const ReAnimPose *poses,
                        const uint32_t *weights, ReAnimPose *out)
{
    uint64_t sum = 0u;
    uint32_t bone_count;
    uint32_t i;
    uint32_t b;

    if (n == 0u || poses == NULL || weights == NULL || out == NULL) {
        return false;
    }
    bone_count = poses[0].bone_count;
    if (bone_count == 0u || bone_count > RE_ANIM_MAX_BONES) {
        return false;
    }
    for (i = 0u; i < n; ++i) {
        if (poses[i].bone_count != bone_count ||
            weights[i] > RE_ANIM_WEIGHT_SCALE) {
            return false;
        }
        sum += weights[i];
    }
    if (sum != 0u && sum != (uint64_t)RE_ANIM_WEIGHT_SCALE) {
        return false;
    }
    out->bone_count = bone_count;
    for (b = 0u; b < bone_count; ++b) {
        ReQuat acc = {0.0f, 0.0f, 0.0f, 0.0f};
        ReVec3 tacc = re_vec3_zero();
        ReQuat ref;
        bool any = false;

        for (i = 0u; i < n; ++i) {
            float w;

            if (!anim_quat_finite(poses[i].rotation[b]) ||
                !anim_vec_finite(poses[i].translation[b])) {
                return false;
            }
            if (weights[i] == 0u) {
                continue;
            }
            if (!any) {
                ref = re_quat_normalize(poses[i].rotation[b]);
                any = true;
            }
            w = (float)weights[i] / (float)RE_ANIM_WEIGHT_SCALE;
            if (re_vec4_dot(re_vec4_make(ref.x, ref.y, ref.z, ref.w),
                            re_vec4_make(poses[i].rotation[b].x,
                                         poses[i].rotation[b].y,
                                         poses[i].rotation[b].z,
                                         poses[i].rotation[b].w)) < 0.0f) {
                w = -w;
            }
            acc.x += w * poses[i].rotation[b].x;
            acc.y += w * poses[i].rotation[b].y;
            acc.z += w * poses[i].rotation[b].z;
            acc.w += w * poses[i].rotation[b].w;
            tacc = re_vec3_add_scaled(tacc, poses[i].translation[b],
                                      (float)weights[i] /
                                          (float)RE_ANIM_WEIGHT_SCALE);
        }
        if (!any) {
            out->rotation[b] = re_quat_identity();
            out->translation[b] = re_vec3_zero();
        } else {
            out->rotation[b] = re_quat_normalize(acc);
            out->translation[b] = tacc;
        }
    }
    return true;
}

bool re_anim_split_root_motion(const ReAnimSkeleton *s, const ReAnimClip *c,
                               float tick, ReAnimRootMotion *out)
{
    const ReAnimChannel *ch;
    float local;
    ReQuat rot;
    ReVec3 trans;
    ReVec3 fwd;

    if (out == NULL) {
        return false;
    }
    out->translation = re_vec3_zero();
    out->yaw = 0.0f;
    if (s == NULL || c == NULL || !anim_local_time(c, tick, &local)) {
        return false;
    }
    ch = anim_root_channel(c);
    if (ch == NULL) {
        return true;
    }
    if (!re_anim_sample_channel(ch, s, local, &rot, &trans)) {
        return false;
    }
    fwd = re_quat_rotate_vec3(re_quat_normalize(rot),
                              re_vec3_make(0.0f, 0.0f, 1.0f));
    out->translation = trans;
    out->yaw = atan2f(fwd.x, fwd.z);
    return anim_vec_finite(out->translation) && anim_finite(out->yaw);
}

bool re_anim_apply_root_motion(ReMat4 *instance_root,
                               const ReAnimRootMotion *root)
{
    ReMat4 translation;
    ReMat4 rotation;
    ReQuat yaw;

    if (instance_root == NULL) {
        return false;
    }
    if (root == NULL || !anim_vec_finite(root->translation) ||
        !anim_finite(root->yaw)) {
        *instance_root = re_mat4_identity();
        return false;
    }
    yaw = re_quat_from_axis_angle(re_vec3_make(0.0f, 1.0f, 0.0f), root->yaw);
    rotation = re_quat_to_mat4(re_quat_normalize(yaw));
    translation = re_mat4_translate(root->translation);
    *instance_root = re_mat4_mul(translation, rotation);
    return true;
}

/** @brief Yaw of a local rotation as a signed angle in [-pi, pi]. */
static float anim_quat_yaw(ReQuat q)
{
    ReVec3 fwd = re_quat_rotate_vec3(re_quat_normalize(q),
                                     re_vec3_make(0.0f, 0.0f, 1.0f));

    return atan2f(fwd.x, fwd.z);
}

/** @brief Shortest signed difference a - b, wrapped to [-pi, pi]. */
static float anim_angle_delta(float a, float b)
{
    float d = a - b;

    while (d > 3.14159265358979323846f) {
        d -= 6.28318530717958647692f;
    }
    while (d < -3.14159265358979323846f) {
        d += 6.28318530717958647692f;
    }
    return d;
}

bool re_anim_root_motion_validate(const ReAnimSkeleton *s,
                                  const ReAnimClip *c, ReAnimRootKind kind)
{
    const ReAnimChannel *ch;
    float max_y = 0.60f;
    uint32_t i;

    if (s == NULL || c == NULL || c->channel_count > RE_ANIM_MAX_BONES) {
        return false;
    }
    if (kind == RE_ANIM_ROOT_SERVE) {
        max_y = 0.10f;
    } else if (kind == RE_ANIM_ROOT_LOOP) {
        max_y = 0.60f;
    }
    ch = anim_root_channel(c);
    if (ch == NULL || ch->keys == NULL || ch->key_count == 0u) {
        return true;
    }
    for (i = 0u; i < ch->key_count; ++i) {
        const ReAnimKey *key = &ch->keys[i];
        float horizontal;

        if (!anim_vec_finite(key->translation) ||
            !anim_quat_finite(key->rotation)) {
            return false;
        }
        horizontal = sqrtf(key->translation.x * key->translation.x +
                           key->translation.z * key->translation.z);
        if (horizontal > 0.02f || key->translation.y < 0.0f ||
            key->translation.y > max_y) {
            return false;
        }
    }
    if (fabsf(ch->keys[0].translation.y) > 0.001f ||
        fabsf(ch->keys[ch->key_count - 1u].translation.y) > 0.001f) {
        return false;
    }
    if (kind == RE_ANIM_ROOT_LOOP) {
        float first = anim_quat_yaw(ch->keys[0].rotation);
        float last = anim_quat_yaw(ch->keys[ch->key_count - 1u].rotation);
        float delta = anim_angle_delta(last, first);

        if (fabsf(delta) > 0.008726646f) {
            return false;
        }
    }
    return true;
}

bool re_anim_world_matrices(const ReAnimSkeleton *s, const ReAnimPose *pose,
                            ReMat4 *out, uint32_t capacity)
{
    uint32_t b;
    uint32_t n;

    if (s == NULL || pose == NULL || out == NULL) {
        return false;
    }
    n = s->bone_count;
    if (pose->bone_count != n || capacity < n) {
        return false;
    }
    for (b = 0u; b < n; ++b) {
        ReVec3 one = re_vec3_make(1.0f, 1.0f, 1.0f);
        ReMat4 local;
        ReQuat rot;

        if (!anim_quat_finite(pose->rotation[b]) ||
            !anim_vec_finite(pose->translation[b])) {
            return false;
        }
        rot = re_quat_normalize(pose->rotation[b]);
        local = re_mat4_compose(pose->translation[b], rot, one);
        if (b == 0u) {
            out[b] = local;
        } else {
            out[b] = re_mat4_mul(out[(uint32_t)s->bones[b].parent], local);
        }
    }
    return true;
}

bool re_anim_build_palette(const ReAnimSkeleton *s, const ReAnimPose *pose,
                           ReMat4 *out, uint32_t capacity)
{
    ReMat4 world[RE_ANIM_MAX_BONES];
    uint32_t b;

    if (!re_anim_world_matrices(s, pose, world, RE_ANIM_MAX_BONES)) {
        return false;
    }
    if (out == NULL || capacity < s->bone_count) {
        return false;
    }
    for (b = 0u; b < s->bone_count; ++b) {
        out[b] = re_mat4_mul(world[b], s->inverse_bind[b]);
    }
    return true;
}

uint32_t re_anim_collect_events(const ReAnimClip *c, float prev, float cur,
                                uint32_t *out, uint32_t capacity)
{
    uint32_t count = 0u;
    uint32_t i;
    bool wrapped;

    if (c == NULL || !anim_finite(prev) || !anim_finite(cur)) {
        return RE_ANIM_EVENT_OVERFLOW;
    }
    wrapped = c->looping && cur < prev;
    for (i = 0u; i < c->event_count; ++i) {
        float t = c->events[i].time;
        bool fires;

        if (wrapped) {
            fires = (t > prev && t <= c->end_time) ||
                    (t >= c->start_time && t <= cur);
        } else {
            fires = (t > prev && t <= cur);
        }
        if (!fires) {
            continue;
        }
        count += 1u;
        if (count > capacity || out == NULL) {
            return RE_ANIM_EVENT_OVERFLOW;
        }
        out[count - 1u] = c->events[i].id;
    }
    return count;
}

bool re_anim_character_instance(const ReAnimSkeleton *s,
                                const ReAnimPose *pose, ReMat4 *palette,
                                uint32_t palette_capacity,
                                ReCharacterMesh mesh,
                                const ReAnimRootMotion *root,
                                ReCharacterInstance *out)
{
    ReAnimRootMotion identity = {re_vec3_zero(), 0.0f};
    ReMat4 instance_root;

    if (out == NULL || mesh == RE_CHARACTER_MESH_INVALID) {
        return false;
    }
    if (!re_anim_build_palette(s, pose, palette, palette_capacity)) {
        return false;
    }
    if (!re_anim_apply_root_motion(&instance_root,
                                   (root != NULL) ? root : &identity)) {
        return false;
    }
    out->mesh = mesh;
    out->root = instance_root;
    out->bone_matrices = palette;
    out->bone_count = s->bone_count;
    return true;
}
