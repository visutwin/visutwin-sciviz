// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Components of the volume raymarch shader (composed by volumeShaderComposer.h). Sample-slot order:
// 250 channel values, 300 isosurface, 310 channel isosurfaces, 400 classify, 410 gradient opacity,
// 420 channel mix, 430 detail, 450 lit, 500 composite, 900 keep channel values.
// volumeShade() is one of two: a headlight (VolumeShadingComponent: light at the eye) or the scene's
// lights with shadows (VolumeSceneShadingComponent). Gradients touching missing data leave samples
// unshaded (headlight) or lit from all sides alike (scene lights).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <span>
#include <string>
#include <vector>

#include "volumeShaderComposer.h"

namespace vis
{
    /// Direct volume rendering, composited front to back.
    class VolumeCompositeComponent final : public VolumeShaderComponent
    {
    public:
        [[nodiscard]] std::string id() const override { return "composite"; }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            return {
                {VolumeShaderSlot::Sample, 400, R"slang(        {
            const float ramp = density * max(s - threshold, 0.0) / (1.0 - threshold);
            if (alphaFromTransfer || ramp > 0.0) {
                const float4 mapped = VIZ_TRANSFER(s);
                sampleColor = mapped.rgb;
                sampleOpacity = alphaFromTransfer ? density * mapped.a : ramp;
            }
        }
)slang"},
                {VolumeShaderSlot::Sample, 500, R"slang(        if (sampleOpacity > 0.0) {
            const float alpha = 1.0 - exp(-sampleOpacity * stepLength);
            color += transmittance * alpha * sampleColor;
            transmittance *= 1.0 - alpha;
        }
)slang"},
            };
        }
    };

    /// Maximum intensity projection; opaque above the threshold (or per the transfer alpha).
    class VolumeMaximumComponent final : public VolumeShaderComponent
    {
    public:
        [[nodiscard]] std::string id() const override { return "maximum"; }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            return {
                {VolumeShaderSlot::Setup, 500, "    float best = -1.0;\n"},
                {VolumeShaderSlot::Sample, 400, "        best = max(best, s);\n"},
                {VolumeShaderSlot::Post, 500, R"slang(    if (best >= 0.0) {
        const float4 mapped = VIZ_TRANSFER(best);
        const float alpha = alphaFromTransfer ? saturate(mapped.a) : (best > threshold ? 1.0 : 0.0);
        color = mapped.rgb * alpha;
        transmittance = 1.0 - alpha;
    }
)slang"},
            };
        }
    };

    namespace detail_volumeShader
    {
        inline constexpr const char* kGradient = R"slang(// The field's gradient at a texture coordinate, in the entity's space: central differences a
// voxel either way. Zero when one of them touches missing data.
float3 volumeGradient(float3 uvw)
{
    const float3 dims = volumeData.volumeDims.xyz;
    const float3 h = 1.0 / dims;
    const float3 lo = float3(VIZ_VOLUME(uvw - float3(h.x, 0.0, 0.0)), VIZ_VOLUME(uvw - float3(0.0, h.y, 0.0)),
        VIZ_VOLUME(uvw - float3(0.0, 0.0, h.z)));
    const float3 hi = float3(VIZ_VOLUME(uvw + float3(h.x, 0.0, 0.0)), VIZ_VOLUME(uvw + float3(0.0, h.y, 0.0)),
        VIZ_VOLUME(uvw + float3(0.0, 0.0, h.z)));
    if (min(min(lo.x, lo.y), min(lo.z, min(hi.x, min(hi.y, hi.z)))) < -1.0e30) {
        return float3(0.0, 0.0, 0.0);
    }
    const float3 boxSize = volumeData.boxMax.xyz - volumeData.boxMin.xyz;
    return (hi - lo) / (2.0 * h) * (dims - 1.0) / (dims * boxSize);
}
)slang";
    }

    /// Gradient and headlight shading functions shared by lit samples and isosurfaces.
    class VolumeShadingComponent final : public VolumeShaderComponent
    {
    public:
        float ambient = 0.3f;
        float specular = 0.3f;
        float shininess = 32.0f;

        [[nodiscard]] std::string id() const override { return "shading"; }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            return {{VolumeShaderSlot::Declarations, 490, detail_volumeShader::kGradient},
                {VolumeShaderSlot::Declarations, 500, R"slang(// A colour lit from where the eye is, on a surface across `gradient` (either side of it): unlit
// where there is no gradient. `place` is where it is in the world.
float3 volumeShade(float3 base, float3 gradient, float3 viewDir, float3 place)
{
    const float steep = length(gradient);
    if (steep < 1.0e-12) {
        return base;
    }
    const float facing = abs(dot(gradient / steep, viewDir));
    const float ambient = volumeData.vizLight.x;
    return base * (ambient + (1.0 - ambient) * facing) + volumeData.vizLight.y * pow(facing, max(volumeData.vizLight.z, 1.0));
}
)slang"}};
        }

        [[nodiscard]] std::vector<std::string> uniforms() const override { return {"vizLight"}; }

        void writeUniforms(const std::span<float> out) const override
        {
            out[0] = ambient;
            out[1] = specular;
            out[2] = shininess;
            out[3] = 0.0f;
        }
    };

    /// VolumeShadingComponent's functions with the scene's lights in place of the headlight, their
    /// light dimmed by what they pass through in the volume (a texture made with volumeLightGrid.h)
    /// and, with `receives`, by the shadow maps of up to two directional lights and the atlas of up to
    /// four point and spot lights.
    class VolumeSceneShadingComponent final : public VolumeShaderComponent
    {
    public:
        static constexpr size_t kMaxLights = 8;
        static constexpr size_t kMaxSuns = 2;
        static constexpr size_t kSunFloats = 36;
        static constexpr size_t kMaxLamps = 4;
        static constexpr size_t kLightTexels = 6;

        enum class LightKind { Directional, Point, Spot };

        struct Light
        {
            LightKind kind = LightKind::Directional;
            std::array<float, 3> place{0.0f, 1.0f, 0.0f};       ///< World position; towards it, for a directional one.
            std::array<float, 3> radiance{1.0f, 1.0f, 1.0f};    ///< Colour times intensity.
            float range = 10.0f;
            std::array<float, 3> direction{0.0f, -1.0f, 0.0f};  ///< Where a spot points.
            bool linearFalloff = true;
            float innerCos = 1.0f, outerCos = 0.0f;
            int gridChannel = -1;   ///< Of the light texture; -1: the volume does not shadow it.
            int sun = -1;           ///< Which shadow map; -1: none.
            int lamp = -1;          ///< Which of `lamps`, for a point or spot light; -1: none.
            /// Of its shadow camera: across the picture, as long as the cotangent of half its angle.
            std::array<float, 3> right{1.0f, 0.0f, 0.0f};
            float shadowStrength = 1.0f;
            float shadowBias = 0.0f;                            ///< A point light's: a fraction of its range.
        };

        /// Where a lamp's shadow is in the engine's atlas, in fractions of it. Settled as it is drawn.
        struct AtlasRect
        {
            float x = 0.0f, y = 0.0f;
            float size = 0.0f;      ///< 0: no shadow, all lit.
        };

        /// As the engine's forward pass has it, filled when drawn: the renderer fits the cascades
        /// to the camera after the components are updated.
        struct Sun
        {
            std::array<float, 64> matrices{};       ///< World to shadow map, one for each of four cascades.
            std::array<float, 4> distances{};       ///< Where each cascade ends, along the view.
            float cascades = 0.0f;                  ///< 0: no map, all lit.
            float bias = 0.0f, mapSize = 1.0f, strength = 1.0f;
        };

        explicit VolumeSceneShadingComponent(const bool receives = false) : _receives(receives) {}

        float ambient = 0.3f, specular = 0.3f, shininess = 32.0f;
        std::vector<Light> lights;                          ///< The first kMaxLights are used.
        std::array<Sun, kMaxSuns> suns{};
        std::array<AtlasRect, kMaxLamps> lamps{};
        float atlasTexels = 2048.0f, atlasEdge = 0.0f;      ///< Along a side; around each face of a point light.
        std::array<float, 3> gridCells{1.0f, 1.0f, 1.0f};
        bool shadows = false;                               ///< The light texture is set.

        [[nodiscard]] static std::string textureName() { return "LIGHT"; }
        /// Of lightTexels(): float4 texels, kLightTexels across for each of kMaxLights rows.
        [[nodiscard]] static std::string lightsName() { return "LIGHTS"; }
        [[nodiscard]] bool receives() const { return _receives; }

        [[nodiscard]] std::string id() const override { return _receives ? "sceneShadingReceiving" : "sceneShading"; }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            std::string sun = R"slang(float vizSunShadow(int sun, float3 place)
{
    return 1.0;
}

float vizLampShadow(int i, float3 place)
{
    return 1.0;
}
)slang";
            if (_receives) {
                sun = R"slang(#if defined(VT_TARGET_METAL)
[[vk::binding(1, 3)]] DepthTexture2D shadowMap0 : register(t6);
[[vk::binding(22, 3)]] DepthTexture2D shadowMap1 : register(t35);
[[vk::binding(14, 3)]] DepthTexture2D clusterShadowAtlas : register(t26);
#define VIZ_SHADOW_DEPTH(map, uv) map.SampleLevel(nearestClampSampler, uv, 0.0)
#else
VT_DECLARE_shadowMap0
VT_DECLARE_shadowMap1
VT_DECLARE_clusterShadowAtlas
#define VIZ_SHADOW_DEPTH(map, uv) map.SampleLevel(nearestClampSampler, uv, 0.0).r
#endif

// How much of a directional light the scene's geometry lets through: the forward pass's cascades,
// four texels blended.
float vizSunShadow(int sun, float3 place)
{
    const int at = sun * 9;
    const float4 distances = volumeData.vizSuns[at + 7];
    const float4 params = volumeData.vizSuns[at + 8];
    const int cascades = int(params.x + 0.5);
    const float viewDepth = dot(place - volumeData.viewPosition.xyz, volumeData.cameraForward.xyz);
    if (cascades < 1 || viewDepth > distances[cascades - 1]) {
        return 1.0;
    }
    int cascade = 0;
    for (int i = 0; i < cascades - 1; ++i) {
        if (viewDepth > distances[i]) {
            cascade = i + 1;
        }
    }
    const float4 p4 = float4(place, 1.0);
    float3 coord = float3(dot(volumeData.vizSuns[at], p4), dot(volumeData.vizSuns[at + 1], p4), dot(volumeData.vizSuns[at + 2], p4));
    if (cascade > 0) {
        const float4 other = volumeData.vizSuns[at + 2 + cascade];
        coord = float3(coord.xy * other.x + other.yz, coord.z * other.w + volumeData.vizSuns[at + 6][cascade - 1]);
    }
    if (any(coord.xy < float2(0.0, 0.0)) || any(coord.xy > float2(1.0, 1.0))) {
        return 1.0;
    }
    const float receiver = saturate(coord.z) - params.y;
    const float2 p = coord.xy * params.z - 0.5;
    const float2 low = floor(p);
    const float2 t = p - low;
    float lit = 0.0;
    for (int k = 0; k < 4; ++k) {
        const float2 corner = float2(k & 1, k >> 1);
        const float2 uv = (low + corner + 0.5) / params.z;
        const float depth = sun == 0 ? VIZ_SHADOW_DEPTH(shadowMap0, uv) : VIZ_SHADOW_DEPTH(shadowMap1, uv);
        const float2 each = lerp(1.0 - t, t, corner);
        lit += each.x * each.y * (receiver <= depth ? 1.0 : 0.0);
    }
    return lerp(1.0, lit, params.w);
}

// The face of a cube a direction goes through, as the engine lays the six out in a 3 x 3 grid.
float2 vizCubeFace(float3 d, out float2 tile)
{
    const float3 a = abs(d);
    if (a.z >= a.x && a.z >= a.y) {
        tile = float2(2.0, d.z < 0.0 ? 1.0 : 0.0);
        return float2(d.z < 0.0 ? -d.x : d.x, d.y) * (0.5 / a.z) + 0.5;
    }
    if (a.y >= a.x) {
        tile = float2(1.0, d.y < 0.0 ? 1.0 : 0.0);
        return float2(d.x, d.y < 0.0 ? d.z : -d.z) * (0.5 / a.y) + 0.5;
    }
    tile = float2(0.0, d.x < 0.0 ? 1.0 : 0.0);
    return float2(d.x < 0.0 ? d.z : -d.z, d.y) * (0.5 / a.x) + 0.5;
}

// How much of light i, a point or spot light, the scene's geometry lets through: its place in the
// engine's shadow atlas, four texels blended.
float vizLampShadow(int i, float3 place)
{
    const float4 more = VIZ_LIGHT(5);
    const int lamp = int(more.x + 0.5);
    // Two floats of 24 bits: x and y in 16 each, the size in the 8 left of both.
    const float4 four = volumeData.vizLamps[lamp >> 1];
    const float2 packed = (lamp & 1) != 0 ? four.zw : four.xy;
    if (packed.x < 0.0) {
        return 1.0;
    }
    const float2 high = floor(packed / 65536.0);
    const float2 corner = (packed - high * 65536.0) / 65536.0;
    const float size = (high.x * 256.0 + high.y + 1.0) / 65536.0;

    const float4 where = VIZ_LIGHT(0);
    const float4 across = VIZ_LIGHT(4);
    const float far = max(VIZ_LIGHT(1).w, 0.1);
    const float near = far / 1000.0;
    const float3 d = place - where.xyz;
    float2 uv;
    float along;
    if (where.w > 1.5) {
        const float3 aim = VIZ_LIGHT(2).xyz;
        along = dot(aim, d);
        const float2 ndc = float2(dot(across.xyz, d), -dot(cross(across.xyz, aim), d)) / max(along, 1.0e-6);
        if (along <= near || any(abs(ndc) > float2(1.0, 1.0))) {
            return 1.0;
        }
        uv = corner + size * (0.5 + 0.5 * ndc);
    } else {
        const float3 a = abs(d);
        along = max(a.x, max(a.y, a.z)) * max(1.0 - more.y * far / max(length(d), 1.0e-6), 0.0);
        float2 tile;
        const float2 inFace = vizCubeFace(d, tile);
        const float face = size / 3.0;
        const float edge = more.w / max(more.z * face, 1.0);
        uv = corner + (tile + inFace * (1.0 - 2.0 * edge) + edge) * face;
    }
    const float receiver = far * (along - near) / max((far - near) * along, 1.0e-6);
    const float2 p = uv * more.z - 0.5;
    const float2 low = floor(p);
    const float2 t = p - low;
    float lit = 0.0;
    for (int k = 0; k < 4; ++k) {
        const float2 at = float2(k & 1, k >> 1);
        const float2 each = lerp(1.0 - t, t, at);
        lit += each.x * each.y * (receiver <= VIZ_SHADOW_DEPTH(clusterShadowAtlas, (low + at + 0.5) / more.z) ? 1.0 : 0.0);
    }
    return lerp(1.0, lit, across.w);
}
)slang";
            }
            sun.insert(0, "#define VIZ_LIGHT(k) VIZ_TEXTURE_LIGHTS(float2((float(k) + 0.5) / 6.0, (float(i) + 0.5) / 8.0))\n\n");
            return {{VolumeShaderSlot::Declarations, 490, detail_volumeShader::kGradient},
                {VolumeShaderSlot::Declarations, 495, std::move(sun)},
                {VolumeShaderSlot::Declarations, 500, R"slang(
// A colour lit by the scene's lights, on a surface across `gradient` that faces the eye. With no
// gradient light comes through from every side alike. `place` is where it is in the world.
float3 volumeShade(float3 base, float3 gradient, float3 viewDir, float3 place)
{
    // A gradient goes to the world as a normal does: by the transpose of world-to-local.
    const float3 across = mul((float3x3)volumeData.worldToLocal, gradient);
    const float steep = length(across);
    const bool surface = steep > 1.0e-12;
    const float3 toEye = normalize(volumeData.viewPosition.xyz - place);
    float3 normal = surface ? across / steep : float3(0.0, 0.0, 0.0);
    if (dot(normal, toEye) < 0.0) {
        normal = -normal;
    }
    const float3 boxSize = volumeData.boxMax.xyz - volumeData.boxMin.xyz;
    const float3 f = (mul(float4(place, 1.0), volumeData.worldToLocal).xyz - volumeData.boxMin.xyz) / boxSize;

    float3 color = base * volumeData.vizLight.x;
    const int count = int(volumeData.vizLight.w + 0.5);
    for (int i = 0; i < count; ++i) {
        const float4 where = VIZ_LIGHT(0);
        const float4 radiance = VIZ_LIGHT(1);
        const float4 aim = VIZ_LIGHT(2);
        const float4 more = VIZ_LIGHT(3);
        float3 toLight = where.xyz;
        float strength = 1.0;
        if (where.w > 0.5) {
            // The engine's falloffs.
            toLight = where.xyz - place;
            const float distance = length(toLight);
            toLight /= max(distance, 1.0e-6);
            const float r = saturate(distance / radiance.w);
            const float window = 1.0 - r * r * r * r;
            strength = aim.w > 0.5 ? 1.0 - r : 16.0 / (distance * distance + 1.0) * window * window;
            if (where.w > 1.5) {
                strength *= smoothstep(more.y, more.x, dot(aim.xyz, -toLight));
            }
        }
        const float facing = surface ? dot(normal, toLight) : 1.0;
        if (facing <= 0.0 || strength <= 0.0) {
            continue;
        }
        if (more.z > -0.5 && volumeData.vizLightGrid.w > 0.5) {
            // Read a cell and a half out of the surface, so that it does not shadow itself.
            const float3 away = mul(float4(normal + toLight, 0.0), volumeData.worldToLocal).xyz / boxSize;
            const float3 cells = abs(away) * volumeData.vizLightGrid.xyz;
            const float step = 1.5 / max(max(cells.x, max(cells.y, cells.z)), 1.0e-20);
            strength *= VIZ_TEXTURE_LIGHT(saturate(f + away * step))[int(more.z + 0.5)];
        }
        if (more.w > -0.5) {
            strength *= vizSunShadow(int(more.w + 0.5), place);
        }
        if (where.w > 0.5 && VIZ_LIGHT(5).x > -0.5) {
            strength *= vizLampShadow(i, place);
        }
        color += base * radiance.rgb * (strength * facing);
        if (surface) {
            const float highlight = pow(max(dot(normal, normalize(toLight + toEye)), 0.0), max(volumeData.vizLight.z, 1.0));
            color += radiance.rgb * (strength * volumeData.vizLight.y * highlight);
        }
    }
    return color;
}
)slang"}};
        }

        [[nodiscard]] std::vector<VolumeShaderTexture> textures() const override
        {
            return {{textureName(), VolumeShaderTexture::Kind::Grid}, {lightsName(), VolumeShaderTexture::Kind::Data}};
        }

        [[nodiscard]] std::vector<std::string> uniforms() const override
        {
            std::vector<std::string> names{"vizLight", "vizLightGrid"};
            if (_receives) names.push_back("vizSuns[" + std::to_string(kMaxSuns * kSunFloats / 4) + "]");
            if (_receives) names.push_back("vizLamps[" + std::to_string(kMaxLamps / 2) + "]");
            return names;
        }

        [[nodiscard]] std::array<float, kMaxLights * kLightTexels * 4> lightTexels() const
        {
            std::array<float, kMaxLights * kLightTexels * 4> texels{};
            const size_t count = std::min(lights.size(), kMaxLights);
            for (size_t i = 0; i < count; ++i) {
                float* o = texels.data() + i * kLightTexels * 4;
                const Light& light = lights[i];
                for (size_t k = 0; k < 3; ++k) {
                    o[k] = light.place[k];
                    o[4 + k] = light.radiance[k];
                    o[8 + k] = light.direction[k];
                }
                o[3] = static_cast<float>(light.kind);
                o[7] = std::max(light.range, 1.0e-4f);
                o[11] = light.linearFalloff ? 1.0f : 0.0f;
                o[12] = light.innerCos;
                o[13] = light.outerCos;
                o[14] = static_cast<float>(light.gridChannel);
                o[15] = _receives ? static_cast<float>(light.sun) : -1.0f;
                std::copy(light.right.begin(), light.right.end(), o + 16);
                o[19] = light.shadowStrength;
                o[20] = _receives ? static_cast<float>(light.lamp) : -1.0f;
                o[21] = light.shadowBias;
                o[22] = atlasTexels;
                o[23] = atlasEdge;
            }
            return texels;
        }

        /// Where writeSuns() writes, among this component's floats.
        [[nodiscard]] static constexpr size_t sunsAt() { return 8; }

        /// Where writeLamps() does.
        [[nodiscard]] static constexpr size_t lampsAt() { return sunsAt() + kMaxSuns * kSunFloats; }

        /// Two floats each, whole numbers below 2^24: all the room a draw's uniforms have left.
        void writeLamps(const std::span<float> out) const
        {
            for (size_t i = 0; i < kMaxLamps && i * 2 + 2 <= out.size(); ++i) {
                const AtlasRect& r = lamps[i];
                const auto whole = [](const float f) { return static_cast<int>(std::lround(std::clamp(f, 0.0f, 1.0f) * 65536.0f)); };
                const int size = whole(r.size) - 1;
                out[i * 2] = size < 0 ? -1.0f : static_cast<float>((size >> 8) * 65536 + std::min(whole(r.x), 65535));
                out[i * 2 + 1] = size < 0 ? 0.0f : static_cast<float>((size & 255) * 65536 + std::min(whole(r.y), 65535));
            }
        }

        void writeSuns(const std::span<float> out) const
        {
            for (size_t i = 0; i < kMaxSuns && (i + 1) * kSunFloats <= out.size(); ++i) {
                float* o = out.data() + i * kSunFloats;
                const Sun& sun = suns[i];
                // u, v and depth of the first cascade; the others look the same way, so each is a scale
                // and an offset of it: a draw's uniforms have no room for four matrices.
                const auto row = [&sun](const size_t cascade, const size_t axis) {
                    const float* m = sun.matrices.data() + cascade * 16 + axis;
                    return std::array<float, 4>{m[0], m[4], m[8], m[12]};
                };
                for (size_t axis = 0; axis < 3; ++axis) {
                    const auto first = row(0, axis);
                    std::copy(first.begin(), first.end(), o + axis * 4);
                    const float squared = std::max(first[0] * first[0] + first[1] * first[1] + first[2] * first[2], 1.0e-30f);
                    for (size_t c = 1; c < 4; ++c) {
                        const auto other = row(c, axis);
                        const float scale = (other[0] * first[0] + other[1] * first[1] + other[2] * first[2]) / squared;
                        const float offset = other[3] - scale * first[3];
                        float* packed = o + 8 + c * 4;
                        if (axis == 0) packed[0] = scale;
                        if (axis < 2) packed[1 + axis] = offset;
                        if (axis == 2) {
                            packed[3] = scale;
                            o[24 + c - 1] = offset;
                        }
                    }
                }
                std::copy(sun.distances.begin(), sun.distances.end(), o + 28);
                o[32] = sun.cascades;
                o[33] = sun.bias;
                o[34] = sun.mapSize;
                o[35] = sun.strength;
            }
        }

        void writeUniforms(const std::span<float> out) const override
        {
            std::fill(out.begin(), out.end(), 0.0f);
            const size_t count = std::min(lights.size(), kMaxLights);
            out[0] = ambient;
            out[1] = specular;
            out[2] = shininess;
            out[3] = static_cast<float>(count);
            std::copy(gridCells.begin(), gridCells.end(), out.begin() + 4);
            out[7] = shadows ? 1.0f : 0.0f;
            if (_receives) {
                writeSuns(out.subspan(sunsAt()));
                writeLamps(out.subspan(lampsAt()));
            }
        }

    private:
        bool _receives = false;
    };

    /// Shades each composited sample by the field's gradient. Needs a shading component.
    class VolumeLitComponent final : public VolumeShaderComponent
    {
    public:
        [[nodiscard]] std::string id() const override { return "lit"; }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            return {{VolumeShaderSlot::Sample, 450, R"slang(        if (sampleOpacity > 0.0) {
            sampleColor = volumeShade(sampleColor, volumeGradient(uvw), viewDir, eye + rayDir * t);
        }
)slang"}};
        }
    };

    /// Scales the first volume's opacity by a lookup on gradient magnitude (0..gradientMax).
    /// Needs VolumeCompositeComponent and VolumeShadingComponent.
    class VolumeGradientOpacityComponent final : public VolumeShaderComponent
    {
    public:
        float gradientMax = 1.0f;   ///< Gradient magnitude of the table's last entry.
        float tableSize = 256.0f;

        [[nodiscard]] static std::string textureName() { return "GRADIENT_OPACITY"; }

        [[nodiscard]] std::string id() const override { return "gradientOpacity"; }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            return {{VolumeShaderSlot::Sample, 410, R"slang(        if (sampleOpacity > 0.0) {
            const float steep = saturate(length(volumeGradient(uvw)) * volumeData.vizGradientOpacity.x);
            // Entry i of the table is read at i / (size - 1): at its texel's middle.
            const float size = volumeData.vizGradientOpacity.y;
            sampleOpacity *= VIZ_TEXTURE_GRADIENT_OPACITY(float2((steep * (size - 1.0) + 0.5) / size, 0.5)).r;
        }
)slang"}};
        }

        [[nodiscard]] std::vector<VolumeShaderTexture> textures() const override
        {
            return {{textureName(), VolumeShaderTexture::Kind::Flat}};
        }

        /// vizGradientOpacity: 1 / gradientMax, the table's size.
        [[nodiscard]] std::vector<std::string> uniforms() const override { return {"vizGradientOpacity"}; }

        void writeUniforms(const std::span<float> out) const override
        {
            out[0] = 1.0f / std::max(gradientMax, 1.0e-30f);
            out[1] = tableSize;
            out[2] = out[3] = 0.0f;
        }
    };

    /// Isosurface drawn inside the march at the linearly interpolated crossing between samples.
    /// Needs VolumeShadingComponent.
    class VolumeIsosurfaceComponent final : public VolumeShaderComponent
    {
    public:
        float isovalue = 0.0f;
        std::array<float, 4> color{1.0f, 1.0f, 1.0f, 1.0f};  ///< rgb + opacity.

        [[nodiscard]] std::string id() const override { return "isosurface"; }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            return {{VolumeShaderSlot::Sample, 300, R"slang(        // One side of the isovalue to the other: a sample exactly on it belongs to the side
        // above, so a crossing is counted once however the samples fall.
        if (havePrevious && (previousValue < volumeData.vizIso.x) != (value < volumeData.vizIso.x)) {
            // The sample before was a step back along the ray; the crossing is between the two.
            const float along = (volumeData.vizIso.x - previousValue) / (value - previousValue);
            const float tCross = t - (1.0 - along) * stepLength;
            const float3 fCross = (origin + dir * tCross - volumeData.boxMin.xyz) / boxSize;
            const float3 uvwCross = (fCross * (volumeData.volumeDims.xyz - 1.0) + 0.5) / volumeData.volumeDims.xyz;
            const float alpha = saturate(volumeData.vizIsoColor.a);
            color += transmittance * alpha * volumeShade(volumeData.vizIsoColor.rgb, volumeGradient(uvwCross), viewDir,
                eye + rayDir * tCross);
            transmittance *= 1.0 - alpha;
        }
)slang"}};
        }

        [[nodiscard]] std::vector<std::string> uniforms() const override { return {"vizIso", "vizIsoColor"}; }

        void writeUniforms(const std::span<float> out) const override
        {
            out[0] = isovalue;
            out[1] = out[2] = out[3] = 0.0f;
            out[4] = color[0];
            out[5] = color[1];
            out[6] = color[2];
            out[7] = color[3];
        }
    };

    /// Modulates each sample's colour and opacity by a second volume over the same box
    /// (e.g. LIC streaks over a speed field). Needs VolumeCompositeComponent.
    class VolumeDetailComponent final : public VolumeShaderComponent
    {
    public:
        float windowMin = 0.0f, windowMax = 1.0f;
        float colorStrength = 1.0f;     ///< 0: untouched; 1: black at window start, 2x at its end.
        float opacityStrength = 0.5f;   ///< 0: untouched; 1: transparent at window start.
        std::array<float, 3> dims{2.0f, 2.0f, 2.0f};

        [[nodiscard]] static std::string textureName() { return "DETAIL"; }

        [[nodiscard]] std::string id() const override { return "detail"; }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            return {{VolumeShaderSlot::Sample, 430, R"slang(        if (sampleOpacity > 0.0) {
            const float3 uvwD = (f * (volumeData.vizDetailDims.xyz - 1.0) + 0.5) / volumeData.vizDetailDims.xyz;
            const float rawD = VIZ_TEXTURE_DETAIL(uvwD);
            if (rawD > -1.0e30) {
                const float d = saturate((rawD - volumeData.vizDetail.x) * volumeData.vizDetail.y);
                sampleColor *= lerp(1.0, 2.0 * d, volumeData.vizDetail.z);
                sampleOpacity *= lerp(1.0, d, volumeData.vizDetail.w);
            }
        }
)slang"}};
        }

        [[nodiscard]] std::vector<VolumeShaderTexture> textures() const override
        {
            return {{textureName(), VolumeShaderTexture::Kind::Volume}};
        }

        /// vizDetail (window min, 1 / window width, colour strength, opacity strength) and
        /// vizDetailDims (samples on each axis).
        [[nodiscard]] std::vector<std::string> uniforms() const override { return {"vizDetail", "vizDetailDims"}; }

        void writeUniforms(const std::span<float> out) const override
        {
            out[0] = windowMin;
            out[1] = 1.0f / std::max(windowMax - windowMin, 1.0e-20f);
            out[2] = colorStrength;
            out[3] = opacityStrength;
            out[4] = dims[0];
            out[5] = dims[1];
            out[6] = dims[2];
            out[7] = 0.0f;
        }
    };

    /// Empty-space skipping over a coarse occupancy grid (volumeOccupancy.h). It jumps to the last
    /// sample in an empty cell, so the previous sample is always one step back and the image is unchanged.
    class VolumeSkipComponent final : public VolumeShaderComponent
    {
    public:
        std::array<float, 3> cells{1.0f, 1.0f, 1.0f};

        [[nodiscard]] static std::string textureName() { return "OCCUPANCY"; }

        [[nodiscard]] std::string id() const override { return "skip"; }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            return {{VolumeShaderSlot::Step, 500, R"slang(        {
            const float3 skipCells = volumeData.vizSkip.xyz;
            const float3 cell = clamp(floor(f * skipCells), float3(0.0, 0.0, 0.0), skipCells - 1.0);
            // Read at the cell's centre: its own value, however the texture is filtered.
            if (VIZ_TEXTURE_OCCUPANCY((cell + 0.5) / skipCells) < 0.5) {
                // Where the ray leaves the cell, and the last sample before that.
                const float3 cellLo = volumeData.boxMin.xyz + boxSize * (cell / skipCells);
                const float3 cellHi = volumeData.boxMin.xyz + boxSize * ((cell + 1.0) / skipCells);
                const float3 along = float3(abs(dir.x) > 1.0e-20 ? invDir.x : 1.0e30, abs(dir.y) > 1.0e-20 ? invDir.y : 1.0e30,
                    abs(dir.z) > 1.0e-20 ? invDir.z : 1.0e30);
                const float3 tFar = max((cellLo - origin) * along, (cellHi - origin) * along);
                const float tLeave = min(min(tFar.x, tFar.y), tFar.z);
                const float last = floor((tLeave - tEnter) / stepLength - jitter);
                next = max(next, int(clamp(last, 0.0, float(steps))));
            }
        }
)slang"}};
        }

        [[nodiscard]] std::vector<VolumeShaderTexture> textures() const override
        {
            return {{textureName(), VolumeShaderTexture::Kind::Volume, true}};
        }

        [[nodiscard]] std::vector<std::string> uniforms() const override { return {"vizSkip"}; }

        void writeUniforms(const std::span<float> out) const override
        {
            out[0] = cells[0];
            out[1] = cells[1];
            out[2] = cells[2];
            out[3] = 0.0f;
        }
    };

    /// Further volumes over the first volume's box, each with its own window and transfer row,
    /// mixed into each sample: opacities add, colours are opacity-weighted. Needs VolumeCompositeComponent.
    /// A shaded component (also needs VolumeShadingComponent, replaces VolumeLitComponent) lights
    /// each field by its own gradient and can draw per-channel isosurfaces.
    class VolumeChannelsComponent final : public VolumeShaderComponent
    {
    public:
        struct Channel
        {
            float windowMin = 0.0f, windowMax = 1.0f;
            float density = 4.0f;               ///< Opacity per unit of distance at the window's top.
            float threshold = 0.1f;             ///< Fraction of the window below which it is transparent.
            bool alphaFromTransfer = false;     ///< Opacity = density * transfer alpha.
            std::array<float, 3> dims{2.0f, 2.0f, 2.0f};
            bool isosurface = false;            ///< Drawn only by a shaded component.
            float isovalue = 0.0f;
            std::array<float, 4> isoColor{1.0f, 1.0f, 1.0f, 1.0f};   ///< rgb + opacity.
        };
        std::vector<Channel> channels;
        /// Shaded component only.
        bool lit = false;

        explicit VolumeChannelsComponent(const size_t count, const bool shaded = false) : channels(count), _shaded(shaded) {}

        [[nodiscard]] bool shaded() const { return _shaded; }

        /// Channel i is 0-based; the transfer texture has one row per channel, first at the top.
        [[nodiscard]] static std::string volumeName(const size_t i) { return "CHANNEL" + std::to_string(i + 1); }
        [[nodiscard]] static std::string transferName() { return "CHANNELS_TRANSFER"; }

        [[nodiscard]] std::string id() const override
        {
            return "channels" + std::to_string(channels.size()) + (_shaded ? "s" : "");
        }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            std::vector<VolumeShaderSegment> out;
            std::string gradients, setup, values, surfaces, keep;
            std::string mix = "        {\n";
            // No channels: no vizChannelIso1 to read the lit flag from.
            if (_shaded && !channels.empty()) {
                mix += "            if (volumeData.vizChannelIso1.z > 0.5 && sampleOpacity > 0.0) {\n"
                       "                sampleColor = volumeShade(sampleColor, volumeGradient(uvw), viewDir, eye + rayDir * t);\n"
                       "            }\n";
            }
            mix += "            float mixedOpacity = sampleOpacity;\n"
                   "            float3 mixedColor = sampleColor * sampleOpacity;\n";
            for (size_t i = 0; i < channels.size(); ++i) {
                const std::string n = std::to_string(i + 1);
                const std::string look = "volumeData.vizChannel" + n;
                const std::string dims = "volumeData.vizChannelDims" + n;
                const std::string iso = "volumeData.vizChannelIso" + n;
                const std::string isoColor = "volumeData.vizChannelIsoColor" + n;
                // std::format ignores the locale; std::to_string would write a decimal comma.
                const std::string row = std::format("{:.6f}", (static_cast<double>(i) + 0.5) / static_cast<double>(channels.size()));
                values += "        const float channelValue" + n + " = VIZ_TEXTURE_CHANNEL" + n + "((f * (" + dims +
                          ".xyz - 1.0) + 0.5) / " + dims + ".xyz);\n";
                if (_shaded) {
                    gradients += "// Channel " + n + "'s gradient at a place given as fractions of the box, in the entity's space;\n"
                                 "// zero where it touches missing data.\n"
                                 "float3 vizChannelGradient" + n + "(float3 f)\n"
                                 "{\n"
                                 "    const float3 dims = " + dims + ".xyz;\n"
                                 "    const float3 h = 1.0 / dims;\n"
                                 "    const float3 uvw = (f * (dims - 1.0) + 0.5) / dims;\n"
                                 "    const float3 lo = float3(VIZ_TEXTURE_CHANNEL" + n + "(uvw - float3(h.x, 0.0, 0.0)), VIZ_TEXTURE_CHANNEL" + n +
                                 "(uvw - float3(0.0, h.y, 0.0)),\n"
                                 "        VIZ_TEXTURE_CHANNEL" + n + "(uvw - float3(0.0, 0.0, h.z)));\n"
                                 "    const float3 hi = float3(VIZ_TEXTURE_CHANNEL" + n + "(uvw + float3(h.x, 0.0, 0.0)), VIZ_TEXTURE_CHANNEL" + n +
                                 "(uvw + float3(0.0, h.y, 0.0)),\n"
                                 "        VIZ_TEXTURE_CHANNEL" + n + "(uvw + float3(0.0, 0.0, h.z)));\n"
                                 "    if (min(min(lo.x, lo.y), min(lo.z, min(hi.x, min(hi.y, hi.z)))) < -1.0e30) {\n"
                                 "        return float3(0.0, 0.0, 0.0);\n"
                                 "    }\n"
                                 "    const float3 boxSize = volumeData.boxMax.xyz - volumeData.boxMin.xyz;\n"
                                 "    return (hi - lo) / (2.0 * h) * (dims - 1.0) / (dims * boxSize);\n"
                                 "}\n";
                    setup += "    float channelPrevious" + n + " = 0.0;\n"
                             "    bool channelHadPrevious" + n + " = false;\n";
                    // Also gated on havePrevious: after a gap in the first volume, channelPrevious is not one step back.
                    surfaces += "        if (" + iso + ".y > 0.5 && havePrevious && channelHadPrevious" + n + " && channelValue" + n +
                                " > -1.0e30 &&\n"
                                "            (channelPrevious" + n + " < " + iso + ".x) != (channelValue" + n + " < " + iso + ".x)) {\n"
                                "            const float along = (" + iso + ".x - channelPrevious" + n + ") / (channelValue" + n +
                                " - channelPrevious" + n + ");\n"
                                "            const float3 fCross = (origin + dir * (t - (1.0 - along) * stepLength) - volumeData.boxMin.xyz) / boxSize;\n"
                                "            const float alpha = saturate(" + isoColor + ".a);\n"
                                "            color += transmittance * alpha * volumeShade(" + isoColor + ".rgb, vizChannelGradient" + n +
                                "(fCross), viewDir,\n"
                                "                eye + rayDir * (t - (1.0 - along) * stepLength));\n"
                                "            transmittance *= 1.0 - alpha;\n"
                                "        }\n";
                    keep += "        channelPrevious" + n + " = channelValue" + n + ";\n"
                            "        channelHadPrevious" + n + " = channelValue" + n + " > -1.0e30;\n";
                }
                mix += "            if (channelValue" + n + " > -1.0e30) {\n"
                       "                const float sC = saturate((channelValue" + n + " - " + look + ".x) * " + look + ".y);\n"
                       "                const bool fromTransfer = " + look + ".w > 0.5;\n"
                       "                const float rampC = " + look + ".z * max(sC - " + dims + ".w, 0.0) / (1.0 - " + dims + ".w);\n"
                       "                if (fromTransfer || rampC > 0.0) {\n"
                       "                    const float4 mappedC = VIZ_TEXTURE_CHANNELS_TRANSFER(float2(sC, " + row + "));\n"
                       "                    const float opacityC = fromTransfer ? " + look + ".z * mappedC.a : rampC;\n";
                if (_shaded) {
                    mix += "                    float3 colorC = mappedC.rgb;\n"
                           "                    if (volumeData.vizChannelIso1.z > 0.5 && opacityC > 0.0) {\n"
                           "                        colorC = volumeShade(colorC, vizChannelGradient" + n + "(f), viewDir, eye + rayDir * t);\n"
                           "                    }\n"
                           "                    mixedColor += colorC * opacityC;\n";
                } else {
                    mix += "                    mixedColor += mappedC.rgb * opacityC;\n";
                }
                mix += "                    mixedOpacity += opacityC;\n"
                       "                }\n"
                       "            }\n";
            }
            mix += "            if (mixedOpacity > 0.0) {\n"
                   "                sampleColor = mixedColor / mixedOpacity;\n"
                   "                sampleOpacity = mixedOpacity;\n"
                   "            }\n"
                   "        }\n";
            if (!gradients.empty()) out.push_back({VolumeShaderSlot::Declarations, 600, std::move(gradients)});
            if (!setup.empty()) out.push_back({VolumeShaderSlot::Setup, 500, std::move(setup)});
            out.push_back({VolumeShaderSlot::Sample, 250, std::move(values)});
            if (!surfaces.empty()) out.push_back({VolumeShaderSlot::Sample, 310, std::move(surfaces)});
            out.push_back({VolumeShaderSlot::Sample, 420, std::move(mix)});
            if (!keep.empty()) out.push_back({VolumeShaderSlot::Sample, 900, std::move(keep)});
            return out;
        }

        [[nodiscard]] std::vector<VolumeShaderTexture> textures() const override
        {
            std::vector<VolumeShaderTexture> out;
            for (size_t i = 0; i < channels.size(); ++i) {
                out.push_back({volumeName(i), VolumeShaderTexture::Kind::Volume});
            }
            if (!channels.empty()) {
                out.push_back({transferName(), VolumeShaderTexture::Kind::Flat});
            }
            return out;
        }

        /// Per channel: vizChannelN (min, 1/width, density, alphaFromTransfer), vizChannelDimsN
        /// (dims, threshold), vizChannelIsoN (isovalue, iso on, lit), vizChannelIsoColorN.
        [[nodiscard]] std::vector<std::string> uniforms() const override
        {
            std::vector<std::string> names;
            for (size_t i = 0; i < channels.size(); ++i) {
                const std::string n = std::to_string(i + 1);
                names.push_back("vizChannel" + n);
                names.push_back("vizChannelDims" + n);
                names.push_back("vizChannelIso" + n);
                names.push_back("vizChannelIsoColor" + n);
            }
            return names;
        }

        void writeUniforms(const std::span<float> out) const override
        {
            for (size_t i = 0; i < channels.size() && (i + 1) * 16 <= out.size(); ++i) {
                const Channel& c = channels[i];
                float* o = out.data() + i * 16;
                o[0] = c.windowMin;
                o[1] = 1.0f / std::max(c.windowMax - c.windowMin, 1.0e-20f);
                o[2] = c.density;
                o[3] = c.alphaFromTransfer ? 1.0f : 0.0f;
                o[4] = c.dims[0];
                o[5] = c.dims[1];
                o[6] = c.dims[2];
                o[7] = std::min(c.threshold, 0.999f);
                o[8] = c.isovalue;
                o[9] = _shaded && c.isosurface ? 1.0f : 0.0f;
                o[10] = _shaded && lit ? 1.0f : 0.0f;
                o[11] = 0.0f;
                for (size_t k = 0; k < 4; ++k) o[12 + k] = c.isoColor[k];
            }
        }

    private:
        bool _shaded = false;
    };
}
