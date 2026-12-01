/**
 * @file test_anim.c
 * @brief Unit tests for the re_anim skeleton/clip runtime.
 *
 * Covers sampling (C2/C3), joint limits (J1), blending (B1/B2), root-motion
 * split and application (R1-R4), finite fallback (F2), events (E2/E3),
 * palette construction (M_b = G_b * IB_b) and ReCharacterInstance handoff.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "re_anim.h"

static int failures;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            failures += 1;                                                   \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, eps) CHECK(fabsf((a) - (b)) <= (eps))

/** @brief Rotation magnitude of a quaternion in [0, pi]. */
static float quat_angle(ReQuat q)
{
    float w = fabsf(re_quat_normalize(q).w);

    if (w > 1.0f) {
        w = 1.0f;
    }
    return 2.0f * acosf(w);
}

/* Root channel: identity -> yaw 0.2 + 0.3 m jump -> identity. */
static const ReAnimKey ROOT_KEYS[3] = {
    {0.0f, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
    {0.5f, {0.0f, 0.09983341664682815f, 0.0f, 0.9950041652780258f},
     {0.0f, 0.3f, 0.0f}},
    {1.0f, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
};

/* Bone 1: 0.4 rad about X. */
static const ReAnimKey BONE1_KEYS[2] = {
    {0.0f, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}},
    {1.0f, {0.19866933079506122f, 0.0f, 0.0f, 0.9800665778412416f},
     {0.0f, 1.0f, 0.0f}},
};

/* Bone 2: 2.0 rad about Y, limited to 0.5 rad. */
static const ReAnimKey BONE2_KEYS[2] = {
    {0.0f, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 2.0f, 0.0f}},
    {1.0f, {0.0f, 0.8414709848078965f, 0.0f, 0.5403023058681398f},
     {0.0f, 2.0f, 0.0f}},
};

/** @brief Builds the three-bone procedural test skeleton. */
static ReAnimSkeleton make_skeleton(void)
{
    ReAnimSkeleton s = {0};

    s.bone_count = 3u;
    s.bones[0].parent = -1;
    s.bones[0].bind_rotation = re_quat_identity();
    s.bones[0].bind_translation = re_vec3_zero();
    s.bones[1].parent = 0;
    s.bones[1].bind_rotation = re_quat_identity();
    s.bones[1].bind_translation = re_vec3_make(0.0f, 1.0f, 0.0f);
    s.bones[2].parent = 1;
    s.bones[2].bind_rotation = re_quat_identity();
    s.bones[2].bind_translation = re_vec3_make(0.0f, 1.0f, 0.0f);
    s.bones[2].has_limit = true;
    s.bones[2].limit_axis = re_vec3_make(0.0f, 1.0f, 0.0f);
    s.bones[2].limit_lo = 0.0f;
    s.bones[2].limit_hi = 0.5f;
    return s;
}

/** @brief Builds the procedural test clip over make_skeleton. */
static ReAnimClip make_clip(void)
{
    ReAnimClip c = {0};

    c.looping = false;
    c.channel_count = 3u;
    c.channels[0].bone = 0u;
    c.channels[0].key_count = 3u;
    c.channels[0].keys = ROOT_KEYS;
    c.channels[1].bone = 1u;
    c.channels[1].key_count = 2u;
    c.channels[1].keys = BONE1_KEYS;
    c.channels[2].bone = 2u;
    c.channels[2].key_count = 2u;
    c.channels[2].keys = BONE2_KEYS;
    c.event_count = 2u;
    c.events[0].time = 0.25f;
    c.events[0].id = 10u;
    c.events[1].time = 0.75f;
    c.events[1].id = 20u;
    return c;
}

static void test_skeleton_and_clip(void)
{
    ReAnimSkeleton s = make_skeleton();
    ReAnimClip c = make_clip();

    CHECK(re_anim_skeleton_validate(&s));
    CHECK(s.depth[0] == 0u);
    CHECK(s.depth[2] == 2u);
    CHECK(re_anim_clip_validate(&s, &c));
    CHECK_NEAR(c.start_time, 0.0f, 1e-6f);
    CHECK_NEAR(c.end_time, 1.0f, 1e-6f);

    /* T1: parent must be < child. */
    s.bones[2].parent = 2;
    CHECK(!re_anim_skeleton_validate(&s));
    s = make_skeleton();
    s.bones[0].parent = 0;
    CHECK(!re_anim_skeleton_validate(&s));
    s = make_skeleton();
    CHECK(re_anim_skeleton_validate(&s));

    /* C1: duplicate key times are rejected. */
    {
        static const ReAnimKey bad_keys[3] = {
            {0.0f, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
            {1.0f, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
            {1.0f, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
        };
        c.channels[0].key_count = 3u;
        c.channels[0].keys = bad_keys;
        CHECK(!re_anim_clip_validate(&s, &c));
    }
}

static void test_sampling_and_limits(void)
{
    ReAnimSkeleton s = make_skeleton();
    ReAnimClip c = make_clip();
    ReQuat rot;
    ReVec3 trans;

    CHECK(re_anim_skeleton_validate(&s));
    CHECK(re_anim_clip_validate(&s, &c));

    CHECK(re_anim_sample_channel(&c.channels[1], &s, 0.5f, &rot, &trans));
    CHECK_NEAR(quat_angle(rot), 0.2f, 1e-4f);
    CHECK_NEAR(trans.y, 1.0f, 1e-5f);

    /* Clamp below the first and above the last key (C2/C3). */
    CHECK(re_anim_sample_channel(&c.channels[1], &s, -2.0f, &rot, &trans));
    CHECK_NEAR(quat_angle(rot), 0.0f, 1e-5f);
    CHECK(re_anim_sample_channel(&c.channels[1], &s, 9.0f, &rot, &trans));
    CHECK_NEAR(quat_angle(rot), 0.4f, 1e-4f);

    /* J1: the 2.0 rad key is clipped to the 0.5 rad joint limit. */
    CHECK(re_anim_sample_channel(&c.channels[2], &s, 0.5f, &rot, &trans));
    CHECK_NEAR(quat_angle(rot), 0.5f, 1e-4f);
    CHECK(re_anim_sample_channel(&c.channels[2], &s, 1.0f, &rot, &trans));
    CHECK_NEAR(quat_angle(rot), 0.5f, 1e-4f);
}

static void test_blend(void)
{
    ReAnimSkeleton s = make_skeleton();
    ReAnimPose a;
    ReAnimPose b;
    ReAnimPose out;
    uint32_t w[2];

    CHECK(re_anim_skeleton_validate(&s));
    re_anim_bind_pose(&s, &a);
    b = a;
    b.translation[1] = re_vec3_make(0.0f, 3.0f, 0.0f);
    b.rotation[1] = re_quat_from_axis_angle(re_vec3_make(1.0f, 0.0f, 0.0f),
                                            0.4f);
    w[0] = RE_ANIM_WEIGHT_SCALE / 4u;
    w[1] = 3u * (RE_ANIM_WEIGHT_SCALE / 4u);
    CHECK(re_anim_blend_pose(2u, (const ReAnimPose[]){a, b}, w, &out));
    CHECK_NEAR(out.translation[1].y, 2.5f, 1e-5f);
    CHECK_NEAR(re_quat_normalize(out.rotation[1]).x, out.rotation[1].x, 1e-6f);

    /* B1: a partial zero vector / wrong sum is rejected. */
    w[0] = RE_ANIM_WEIGHT_SCALE / 2u;
    w[1] = 0u;
    CHECK(!re_anim_blend_pose(2u, (const ReAnimPose[]){a, b}, w, &out));

    /* All-zero is the rigid bind-local fallback. */
    w[0] = 0u;
    w[1] = 0u;
    CHECK(re_anim_blend_pose(2u, (const ReAnimPose[]){a, b}, w, &out));
    CHECK_NEAR(quat_angle(out.rotation[0]), 0.0f, 1e-6f);
    CHECK_NEAR(out.translation[0].y, 0.0f, 1e-6f);
}

static void test_root_motion(void)
{
    ReAnimSkeleton s = make_skeleton();
    ReAnimClip c = make_clip();
    ReAnimRootMotion root;
    ReMat4 instance;
    ReVec3 fwd;

    CHECK(re_anim_skeleton_validate(&s));
    CHECK(re_anim_clip_validate(&s, &c));
    CHECK(re_anim_split_root_motion(&s, &c, 0.5f, &root));
    CHECK_NEAR(root.translation.y, 0.3f, 1e-5f);
    CHECK_NEAR(root.translation.x, 0.0f, 1e-6f);
    CHECK_NEAR(root.yaw, 0.2f, 1e-4f);

    CHECK(re_anim_apply_root_motion(&instance, &root));
    CHECK_NEAR(instance.col[3].x, 0.0f, 1e-6f);
    CHECK_NEAR(instance.col[3].y, 0.3f, 1e-5f);
    fwd = re_mat4_transform_dir(instance, re_vec3_make(0.0f, 0.0f, 1.0f));
    CHECK_NEAR(atan2f(fwd.x, fwd.z), 0.2f, 1e-4f);

    /* R3: non-finite root motion falls back to the identity matrix. */
    root.translation.y = NAN;
    CHECK(!re_anim_apply_root_motion(&instance, &root));
    CHECK_NEAR(instance.col[3].y, 0.0f, 1e-6f);
    CHECK_NEAR(instance.col[0].x, 1.0f, 1e-6f);

    /* R4: jump bounds accept the test clip and reject a 0.7 m rise. */
    CHECK(re_anim_root_motion_validate(&s, &c, RE_ANIM_ROOT_JUMP));
    {
        static const ReAnimKey high_keys[3] = {
            {0.0f, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
            {0.5f, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.7f, 0.0f}},
            {1.0f, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
        };
        ReAnimClip bad = c;

        bad.channels[0].keys = high_keys;
        CHECK(!re_anim_root_motion_validate(&s, &bad, RE_ANIM_ROOT_JUMP));
        CHECK(!re_anim_root_motion_validate(&s, &bad, RE_ANIM_ROOT_SERVE));
    }
}

static void test_evaluate_and_palette(void)
{
    ReAnimSkeleton s = make_skeleton();
    ReAnimClip c = make_clip();
    ReAnimPose bind;
    ReAnimPose pose;
    ReAnimRootMotion root;
    ReMat4 palette[RE_ANIM_MAX_BONES];
    ReCharacterInstance instance;
    ReMat4 ident = re_mat4_identity();
    uint32_t b;

    CHECK(re_anim_skeleton_validate(&s));
    CHECK(re_anim_clip_validate(&s, &c));
    re_anim_bind_pose(&s, &bind);

    CHECK(re_anim_evaluate(&s, &c, 0.5f, &pose, &root));
    CHECK(pose.bone_count == 3u);
    /* The root bone stays at bind; root motion is not in the pose. */
    CHECK_NEAR(pose.translation[0].y, 0.0f, 1e-6f);
    CHECK_NEAR(quat_angle(pose.rotation[0]), 0.0f, 1e-6f);
    CHECK_NEAR(quat_angle(pose.rotation[1]), 0.2f, 1e-4f);
    CHECK_NEAR(quat_angle(pose.rotation[2]), 0.5f, 1e-4f);

    /* F2: a non-finite tick yields the complete bind pose. */
    CHECK(!re_anim_evaluate(&s, &c, NAN, &pose, &root));
    for (b = 0u; b < 3u; ++b) {
        CHECK_NEAR(pose.translation[b].y, bind.translation[b].y, 0.0f);
        CHECK_NEAR(pose.rotation[b].w, bind.rotation[b].w, 0.0f);
    }

    /* At bind, M_b = G_b * IB_b is the identity for every bone. */
    CHECK(re_anim_build_palette(&s, &bind, palette, RE_ANIM_MAX_BONES));
    for (b = 0u; b < 3u; ++b) {
        uint32_t col;
        uint32_t row;

        for (col = 0u; col < 4u; ++col) {
            const float *got = &palette[b].col[col].x;
            const float *want = &ident.col[col].x;

            for (row = 0u; row < 4u; ++row) {
                CHECK_NEAR(got[row], want[row], 1e-4f);
            }
        }
    }

    /* Posed palette stays finite and bounded. */
    CHECK(re_anim_evaluate(&s, &c, 0.5f, &pose, &root));
    CHECK(re_anim_build_palette(&s, &pose, palette, RE_ANIM_MAX_BONES));
    for (b = 0u; b < 3u; ++b) {
        uint32_t col;
        uint32_t row;

        for (col = 0u; col < 4u; ++col) {
            const float *v = &palette[b].col[col].x;

            for (row = 0u; row < 4u; ++row) {
                CHECK(isfinite(v[row]));
                CHECK(fabsf(v[row]) <= RE_ANIM_CAP);
            }
        }
    }

    /* ReCharacterInstance handoff: palette plus the single root matrix. */
    CHECK(re_anim_character_instance(&s, &pose, palette, RE_ANIM_MAX_BONES,
                                     7u, &root, &instance));
    CHECK(instance.mesh == 7u);
    CHECK(instance.bone_count == 3u);
    CHECK(instance.bone_matrices == palette);
    CHECK_NEAR(instance.root.col[3].y, 0.3f, 1e-5f);
    CHECK(!re_anim_character_instance(&s, &pose, palette, 2u, 7u, &root,
                                      &instance));
}

static void test_events(void)
{
    ReAnimSkeleton s = make_skeleton();
    ReAnimClip c = make_clip();
    uint32_t out[4];

    CHECK(re_anim_skeleton_validate(&s));
    CHECK(re_anim_clip_validate(&s, &c));
    CHECK(re_anim_collect_events(&c, 0.0f, 0.5f, out, 4u) == 1u);
    CHECK(out[0] == 10u);
    CHECK(re_anim_collect_events(&c, 0.5f, 1.0f, out, 4u) == 1u);
    CHECK(out[0] == 20u);
    CHECK(re_anim_collect_events(&c, 0.0f, 0.5f, out, 0u) ==
          RE_ANIM_EVENT_OVERFLOW);

    /* E3: a wrapped interval fires the event in the tail of the clip. */
    c.looping = true;
    CHECK(re_anim_collect_events(&c, 0.9f, 0.3f, out, 4u) == 1u);
    CHECK(out[0] == 10u);
}

static void test_constant_and_loop(void)
{
    ReAnimSkeleton s = make_skeleton();
    ReAnimClip c = make_clip();
    ReAnimPose pose;
    ReAnimRootMotion root;
    static const ReAnimKey const_key[1] = {
        {5.0f, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}},
    };

    CHECK(re_anim_skeleton_validate(&s));
    CHECK(re_anim_clip_validate(&s, &c));

    /* Constant channel: one key with the constant flag, duration zero. */
    {
        ReAnimClip cc = {0};

        cc.channel_count = 1u;
        cc.channels[0].bone = 1u;
        cc.channels[0].key_count = 1u;
        cc.channels[0].constant = true;
        cc.channels[0].keys = const_key;
        CHECK(re_anim_clip_validate(&s, &cc));
        CHECK(re_anim_evaluate(&s, &cc, 0.0f, &pose, &root));
        CHECK_NEAR(quat_angle(pose.rotation[1]), 0.0f, 1e-6f);
    }

    /* Looping wrap: t + duration samples the same local time (C4). */
    c.looping = true;
    CHECK(re_anim_clip_validate(&s, &c));
    CHECK(re_anim_evaluate(&s, &c, 0.25f, &pose, &root));
    CHECK_NEAR(root.translation.y, 0.15f, 1e-5f);
    CHECK(re_anim_evaluate(&s, &c, 1.25f, &pose, &root));
    CHECK_NEAR(root.translation.y, 0.15f, 1e-5f);
}

int main(void)
{
    test_skeleton_and_clip();
    test_sampling_and_limits();
    test_constant_and_loop();
    test_blend();
    test_root_motion();
    test_evaluate_and_palette();
    test_events();

    if (failures != 0) {
        printf("%d animation test(s) failed\n", failures);
        return 1;
    }
    return 0;
}
