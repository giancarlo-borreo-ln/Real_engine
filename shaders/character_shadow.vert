/**
 * @file character_shadow.vert
 * @brief Skinned depth-only vertex stage for the cascade shadow pass.
 *
 * Same skinning algebra as character.vert: p_local = sum_k w_k M_{j_k} p,
 * then the instance root is applied once, then the cascade light view-
 * projection selected from the light UBO. The palette is the same binding
 * 9 array uploaded once per frame. No fragment stage; reverse-Z depth is
 * written unchanged.
 *
 * Descriptor set 0:
 *   binding 1 light UBO (light_vp[cascade])
 *   binding 9 bone palette SSBO
 *
 * Push constant: ReRenderCharacterPush (80 bytes) -- root at 0,
 * bone_base/bone_count/cascade at 64.
 */
#version 460

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in uvec4 a_joint;
layout(location = 4) in vec4 a_weight;

layout(std140, set = 0, binding = 1) uniform Lights {
    vec4 sun_dir_intensity;
    vec4 sun_color_ambient;
    vec4 cascade_splits;
    mat4 light_vp[2];
} light_data;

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

void main() {
    vec4 skinned = vec4(0.0);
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
        wsum += w;
    }
    if (wsum <= 0.0) {
        skinned = vec4(a_position, 1.0);
    }

    gl_Position = light_data.light_vp[pc.cascade] * (pc.root * skinned);
}
