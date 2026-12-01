/**
 * @file character.vert
 * @brief Skinned character forward vertex stage (canonical 64-byte vertex).
 *
 * Linear-blend skinning:
 *   p_local = sum_k w_k * M_{j_k} * p_bind
 *   p_world = root * p_local
 *
 * M_b is the palette entry G_b * IB_b supplied by the caller; the inverse
 * bind and the root transform are each applied exactly once. The normal uses
 * the inverse-transpose of the palette linear block (or the block itself for
 * a rigid bone) and the root rotation. Weights are canonical float32 values
 * on the 2^20 grid; joints are uint16 indices below bone_count.
 *
 * Descriptor set 0:
 *   binding 0 camera UBO
 *   binding 9 bone palette SSBO (mat4 per bone, std430)
 *
 * Push constant: ReRenderCharacterPush (80 bytes) -- root at 0,
 * bone_base/bone_count/material at 64.
 */
#version 460

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in uvec4 a_joint;
layout(location = 4) in vec4 a_weight;

layout(location = 0) out vec3 v_world_position;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) flat out uint v_material_id;

layout(std140, set = 0, binding = 0) uniform Camera {
    mat4 view;
    mat4 proj;
    mat4 view_proj;
    vec4 frustum_planes[6];
    vec4 cam_pos_far;
    uint instance_count;
    uint point_light_count;
    vec2 padding;
} camera;

layout(std430, set = 0, binding = 9) readonly buffer BonePalette {
    mat4 bones[];
} bone_palette;

layout(push_constant) uniform PushCharacter {
    mat4 root;
    uint bone_base;
    uint bone_count;
    uint material;
    uint cascade;
} pc;

/** @brief Inverse-transpose of the linear block, with a rigid fallback. */
mat3 normal_matrix(mat4 m) {
    mat3 a = mat3(m);
    float d = determinant(a);
    if (abs(d) < 1e-8) {
        return a;
    }
    return transpose(inverse(a));
}

void main() {
    vec4 skinned = vec4(0.0);
    vec3 blended_normal = vec3(0.0);
    float wsum = 0.0;

    for (int k = 0; k < 4; ++k) {
        float w = a_weight[k];
        if (w == 0.0) {
            continue;
        }
        uint joint = a_joint[k];
        if (joint >= pc.bone_count) {
            continue;
        }
        mat4 bone = bone_palette.bones[pc.bone_base + joint];
        skinned += w * (bone * vec4(a_position, 1.0));
        blended_normal += w * (normal_matrix(bone) * a_normal);
        wsum += w;
    }

    /* Bind fallback: all weights zero (or every joint out of range). */
    if (wsum <= 0.0) {
        skinned = vec4(a_position, 1.0);
        blended_normal = a_normal;
    }

    vec4 world_position = pc.root * skinned;
    vec3 world_normal = mat3(pc.root) * blended_normal;
    if (dot(world_normal, world_normal) < 1e-20) {
        world_normal = mat3(pc.root) * a_normal;
    }

    v_world_position = world_position.xyz;
    v_world_normal = normalize(world_normal);
    v_material_id = pc.material;
    gl_Position = camera.view_proj * world_position;
}
