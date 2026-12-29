// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Composes the volume raymarch shader from components (volumeShaderComponents.h): one Slang
// template with slots, each component adding pieces, float4 uniforms and textures. Pieces run by
// priority (lowest first), ties in component order; a component id given twice counts once.
// After Inviwo's raycasting ShaderComponents; no Inviwo code is included.
//
// Slot contract (positions in entity space):
//   every slot   volumeData, VIZ_VOLUME(uvw), VIZ_TRANSFER(s), VIZ_TEXTURE_<name>(uvw | uv)
//   Setup        eye, rayDir (world space), origin, dir, viewDir, tEnter, tExit, steps, stepLength, boxSize, density,
//                brightness, threshold, alphaFromTransfer; writes color (premultiplied), transmittance
//   Step         i, t, f (box fractions), uvw, invDir, jitter; may raise `next` to skip known-empty
//                samples, but the sample it lands on must be processed normally
//   Sample       value, s (0..1 across the window), previousValue, havePrevious; writes
//                sampleColor, sampleOpacity (per unit distance), color, transmittance.
//                Never `continue`: later pieces would be skipped.
//   Post         color, transmittance
//
// Component textures use the material's free map lanes in component order; beyond
// kTextureSlotCount the shader reports `error` and extra textures read nothing.
#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "floatTexelBlend.h"

namespace vis
{
    enum class VolumeShaderSlot
    {
        Declarations,
        Setup,
        Step,
        Sample,
        Post
    };

    /// A piece of Slang for one slot of the template.
    struct VolumeShaderSegment
    {
        VolumeShaderSlot slot = VolumeShaderSlot::Sample;
        int priority = 500;     ///< Lower runs first.
        std::string code;
    };

    /// A texture a component reads, beyond the volume and the transfer function.
    struct VolumeShaderTexture
    {
        enum class Kind
        {
            Volume,     ///< A 3D texture, read VIZ_TEXTURE_<name>(uvw): one float.
            Grid,       ///< A 3D texture read as it is, VIZ_TEXTURE_<name>(uvw): a float4.
            Flat,       ///< A 2D texture, read VIZ_TEXTURE_<name>(uv): a float4.
            Data        ///< A 2D texture of values, read texel by texel, VIZ_TEXTURE_<name>(uv): a float4.
        };
        std::string name;   ///< Names its macro: letters, digits and underscores.
        Kind kind = Kind::Volume;
        bool nearest = false;   ///< A volume read texel by texel, never blended in the shader.
    };

    class VolumeShaderComponent
    {
    public:
        virtual ~VolumeShaderComponent() = default;

        /// Names it in the variant's key; two components of one id are one.
        [[nodiscard]] virtual std::string id() const = 0;

        [[nodiscard]] virtual std::vector<VolumeShaderSegment> segments() const = 0;

        /// The float4 uniforms it adds to volumeData, by field name; "name[count]" is an array.
        [[nodiscard]] virtual std::vector<std::string> uniforms() const { return {}; }

        /// Their values now: four floats for each float4, in order.
        virtual void writeUniforms(std::span<float> /*out*/) const {}

        /// The textures it reads; whoever draws with the shader sets them (ComposedVolumeShader::textures).
        [[nodiscard]] virtual std::vector<VolumeShaderTexture> textures() const { return {}; }
    };

    struct ComposedVolumeShader
    {
        std::string source;
        /// The components' ids, joined: two component lists of one key give one source.
        std::string key;

        struct Uniforms
        {
            const VolumeShaderComponent* component = nullptr;
            size_t firstFloat = 0;      ///< Among the components' floats (after the template's own).
            size_t floatCount = 0;
        };
        std::vector<Uniforms> uniforms;
        size_t uniformFloatCount = 0;   ///< All the components' floats: four for each float4.

        struct Texture
        {
            const VolumeShaderComponent* component = nullptr;
            std::string name;
            VolumeShaderTexture::Kind kind = VolumeShaderTexture::Kind::Volume;
            int slot = -1;      ///< The material slot to set it under; -1 when the lanes ran out.
        };
        std::vector<Texture> textures;
        /// Empty, or why the shader will not draw what was asked (more textures than lanes).
        std::string error;

        /// The material slot of a component's texture, or -1.
        [[nodiscard]] int textureSlot(const std::string_view name) const
        {
            for (const auto& texture : textures) {
                if (texture.name == name) return texture.slot;
            }
            return -1;
        }

        /// Which of the template's `decode` entries a component's volume texture uses, or -1.
        [[nodiscard]] int decodeIndex(const std::string_view name) const
        {
            for (size_t i = 0; i < textures.size(); ++i) {
                if (textures[i].name == name) return textures[i].slot < 0 ? -1 : static_cast<int>(i) + 2;
            }
            return -1;
        }

        /// Writes every component's uniforms into `out` (uniformFloatCount floats).
        void writeUniforms(const std::span<float> out) const
        {
            for (const auto& u : uniforms) {
                if (u.firstFloat + u.floatCount <= out.size()) {
                    u.component->writeUniforms(out.subspan(u.firstFloat, u.floatCount));
                }
            }
        }
    };

    namespace detail_volumeShader
    {
        /// Material map lanes the template leaves free (it uses base colour and emissive itself).
        struct TextureLane
        {
            const char* lane;
            int slot;
        };
        inline constexpr TextureLane kTextureLanes[] = {
            {"normalMap", 1}, {"metalRoughMap", 3}, {"occlusionMap", 4}, {"clearCoatMap", 7},
            {"clearCoatGlossMap", 13}, {"clearCoatNormalMap", 14}, {"heightMap", 17}, {"detailNormalMap", 23},
            {"thicknessMap", 32},
        };

        inline constexpr const char* kTemplate = R"slang(
#include "bindings.slang"
import vtsrgb;

struct VolumeData
{
    float4x4 invViewProjection;
    float4x4 worldToLocal;
    float4 boxMin;          // xyz: the volume's box in the entity's space, w: density
    float4 boxMax;          // xyz, w: brightness
    float4 viewPosition;    // xyz: the camera, w: steps
    float4 cameraForward;   // xyz, w: threshold
    float4 cameraParams;    // x: near clip, y: far clip, z: window min, w: 1 / window width
    float4 volumeDims;      // xyz: samples along each axis, w: 1 when opacity is the transfer function's alpha
    float4 clipMin;         // xyz: the part of the box rays march through, in the entity's space, w: 1 / exposure into a linear target, else 0
    float4 clipMax;         // xyz, w: how far towards the next frame (0: none)
    float4 decode[11];      // texels to values: the volume, the next frame, then the components' textures in order;
                            // w, of the first two: where their bricks begin in the index, along z
    float4 bricks;          // xyz: bricks along each axis, w: cells along a brick
    float4 brickAtlas;      // xyz: 1 / the atlas's texels, w: 1 / the index's depth
//@UNIFORMS
};
VT_DECLARE_MATERIAL_UNIFORMS(VolumeData, volumeData)
// base colour lane: the volume (one float per voxel); emissive lane: the transfer function;
// gloss lane: the next frame's volume, read when clipMax.w > 0
VT_DECLARE_BINDLESS_TABLE
VT_DECLARE_MAP_LANES
VT_DECLARE_sceneDepthGrab
[[vk::binding(13, 3)]] SamplerState nearestClampSampler : register(s8);
//@FILTER

//@VOLUME
float vizVolume(float3 uvw)
{
    const float value = vizOwn(uvw);
    if (volumeData.clipMax.w <= 0.0) {
        return value;
    }
    // Between two frames: missing where either is.
    const float next = vizNext(uvw);
    return min(value, next) < -1.0e30 ? min(value, next) : lerp(value, next, volumeData.clipMax.w);
}
#define VIZ_VOLUME(uvw) vizVolume(uvw)
#define VIZ_TRANSFER(s) vizSampleFlat(VT_MAP_LANE_emissiveMap, float2(s, 0.5))
//@TEXTURES

//@DECLARATIONS

struct VertexIn
{
    [[vk::location(0)]] float3 position : POSITION;
};

struct Varyings
{
    float4 position : SV_Position;
    float3 farPosition : TEXCOORD0;
    float2 ndc : TEXCOORD1;
};

[shader("vertex")]
Varyings volumeRenderVertex(VertexIn input)
{
    Varyings output;
    const float2 ndc = input.position.xy * 2.0;
    const float4 far = mul(float4(ndc, 1.0, 1.0), volumeData.invViewProjection);
    output.farPosition = far.xyz / far.w;
    output.ndc = ndc;
    output.position = float4(ndc, 0.5, 1.0);
    return output;
}

[shader("fragment")]
float4 volumeRenderFragment(Varyings input) : SV_Target0
{
    const float3 eye = volumeData.viewPosition.xyz;
    const float3 rayDir = normalize(input.farPosition - eye);

    // the distance to the scene's geometry along the ray
    const float2 screenUv = input.ndc * float2(0.5, -0.5) + 0.5;
    const float rawDepth = sceneDepthGrab.SampleLevel(nearestClampSampler, screenUv, 0.0).r;
    const float near = volumeData.cameraParams.x;
    const float far = volumeData.cameraParams.y;
    const float linearDepth = (near * far) / (far + rawDepth * (near - far));
    const float sceneDistance = linearDepth / dot(rayDir, volumeData.cameraForward.xyz);

    // the ray in the entity's space: the same parameter t, an affine map keeps it
    const float3 origin = mul(float4(eye, 1.0), volumeData.worldToLocal).xyz;
    const float3 dir = mul(float4(rayDir, 0.0), volumeData.worldToLocal).xyz;
    const float3 viewDir = -normalize(dir);
    const float3 invDir = 1.0 / dir;
    const float3 t0 = (volumeData.clipMin.xyz - origin) * invDir;
    const float3 t1 = (volumeData.clipMax.xyz - origin) * invDir;
    const float3 tMin = min(t0, t1);
    const float3 tMax = max(t0, t1);
    const float tEnter = max(max(max(tMin.x, tMin.y), tMin.z), 0.0);
    const float tExit = min(min(min(tMax.x, tMax.y), tMax.z), sceneDistance);
    if (tExit <= tEnter) {
        discard;
    }

    const int steps = max(int(volumeData.viewPosition.w), 1);
    const float stepLength = (tExit - tEnter) / float(steps);
    const float jitter = frac(52.9829189 * frac(dot(input.position.xy, float2(0.06711056, 0.00583715))));
    const float3 boxSize = volumeData.boxMax.xyz - volumeData.boxMin.xyz;
    const float density = volumeData.boxMin.w;
    const float brightness = volumeData.boxMax.w;
    const float threshold = volumeData.cameraForward.w;
    const bool alphaFromTransfer = volumeData.volumeDims.w > 0.5;
    float3 color = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;
    float previousValue = 0.0;
    bool havePrevious = false;
//@SETUP
    int next = 0;
    for (int i = 0; i < steps; i = next) {
        next = i + 1;
        const float t = tEnter + (float(i) + jitter) * stepLength;
        // The box runs from the first sample's centre to the last's; texture coordinates 0 and
        // 1 are the outer faces of the first and last voxels, half a voxel further out.
        const float3 f = (origin + dir * t - volumeData.boxMin.xyz) / boxSize;
        const float3 uvw = (f * (volumeData.volumeDims.xyz - 1.0) + 0.5) / volumeData.volumeDims.xyz;
//@STEP
        const float value = VIZ_VOLUME(uvw);
        // A missing sample is uploaded far below any data, and filtering drags every sample
        // that touches one down with it: those are skipped, and what follows has no sample
        // before it.
        if (value < -1.0e30) {
            havePrevious = false;
            continue;
        }
        const float s = saturate((value - volumeData.cameraParams.z) * volumeData.cameraParams.w);
        float3 sampleColor = float3(0.0, 0.0, 0.0);
        float sampleOpacity = 0.0;
//@SAMPLE
        previousValue = value;
        havePrevious = true;
        if (transmittance < 0.005) {
            break;
        }
    }
//@POST

    // premultiplied alpha; gamma encoded, but for a camera frame, which encodes and exposes it itself
    const float3 lit = color * brightness;
    return float4(volumeData.clipMin.w > 0.0 ? lit * volumeData.clipMin.w : linearToSrgb(lit), 1.0 - transmittance);
}
)slang";

        // Each defines vizOwn(uvw) and vizNext(uvw), the next frame's.
        inline constexpr const char* kOneTexture = R"slang(#define vizOwn(uvw) vizSampleVolume(VT_MAP_LANE_baseColorMap, uvw, volumeData.decode[0])
#define vizNext(uvw) vizSampleVolume(VT_MAP_LANE_glossMap, uvw, volumeData.decode[1])
)slang";

        /// base colour lane: the atlas; gloss lane: the index (brickedVolume.h).
        inline constexpr const char* kBrickAtlas = R"slang(float vizBricks(float3 uvw, float4 decode)
{
    const float3 dims = volumeData.volumeDims.xyz;
    const float3 p = clamp(uvw * dims - 0.5, float3(0.0, 0.0, 0.0), dims - 1.0);
    const float3 brick = min(floor(p / volumeData.bricks.w), volumeData.bricks.xyz - 1.0);
    const float3 at = float3((brick.xy + 0.5) / volumeData.bricks.xy, (brick.z + decode.w + 0.5) * volumeData.brickAtlas.w);
    const float4 entry = VT_MAP_VOLUME_SAMPLE_LEVEL(VT_MAP_LANE_glossMap, at, 0.0);
    if (entry.w <= 0.0) {
        return entry.x;     // not kept, since nothing in it shows: a value from its range
    }
    // w: the scale of a coarser brick, that holds this one among others (streamedBricks.h).
    const float3 texel = entry.xyz + (p - brick * volumeData.bricks.w) * entry.w + 0.5;
    return vizSampleVolume(VT_MAP_LANE_baseColorMap, texel * volumeData.brickAtlas.xyz, decode);
}
#define vizOwn(uvw) vizBricks(uvw, volumeData.decode[0])
#define vizNext(uvw) vizBricks(uvw, volumeData.decode[1])
)slang";

        /// Of a uniform's name: four, times the count in "name[count]".
        inline size_t uniformFloats(const std::string& name)
        {
            const size_t bracket = name.find('[');
            return bracket == std::string::npos ? 4 : 4 * std::stoul(name.substr(bracket + 1));
        }

        inline void replace(std::string& source, const std::string& marker, const std::string& with)
        {
            const size_t at = source.find(marker);
            if (at != std::string::npos) {
                source.replace(at, marker.size(), with);
            }
        }
    }

    /// How many textures the components of one shader can add between them.
    inline constexpr size_t kVolumeShaderTextureSlotCount = std::size(detail_volumeShader::kTextureLanes);
    static_assert(kVolumeShaderTextureSlotCount + 2 == 11, "the template's decode array");

    /// The shader source for a list of components (null entries skipped); nothing is compiled here.
    /// `blendFloatTexels` is for a device that cannot filter float textures (floatTexelBlend.h);
    /// `bricked` reads the volume from a brick atlas (brickedVolume.h).
    [[nodiscard]] inline ComposedVolumeShader composeVolumeShader(
        const std::span<const std::shared_ptr<VolumeShaderComponent>> components, const bool blendFloatTexels = false,
        const bool bricked = false)
    {
        ComposedVolumeShader out;

        std::vector<const VolumeShaderComponent*> unique;
        std::vector<std::string> ids;
        for (const auto& component : components) {
            if (!component) continue;
            std::string id = component->id();
            if (std::find(ids.begin(), ids.end(), id) != ids.end()) continue;
            ids.push_back(std::move(id));
            unique.push_back(component.get());
        }

        struct Placed
        {
            VolumeShaderSlot slot;
            int priority;
            size_t owner;
            std::string code;
        };
        std::vector<Placed> pieces;
        std::string uniformFields;
        std::string textureDefines;
        for (size_t c = 0; c < unique.size(); ++c) {
            out.key += (c ? "+" : "") + ids[c];
            for (auto& segment : unique[c]->segments()) {
                pieces.push_back({segment.slot, segment.priority, c, std::move(segment.code)});
            }
            for (auto& texture : unique[c]->textures()) {
                const size_t lane = out.textures.size();
                const bool volume = texture.kind == VolumeShaderTexture::Kind::Volume;
                if (lane < kVolumeShaderTextureSlotCount) {
                    const auto& [laneName, slot] = detail_volumeShader::kTextureLanes[lane];
                    if (texture.kind == VolumeShaderTexture::Kind::Data) {
                        textureDefines += "#define VIZ_TEXTURE_" + texture.name + "(uv) VT_MAP_SAMPLE_LEVEL(VT_MAP_LANE_" +
                                          laneName + ", uv, 0.0)    // " + ids[c] + "\n";
                    } else if (texture.kind == VolumeShaderTexture::Kind::Grid) {
                        textureDefines += "#define VIZ_TEXTURE_" + texture.name + "(uvw) VT_MAP_VOLUME_SAMPLE_LEVEL(VT_MAP_LANE_" +
                                          laneName + ", uvw, 0.0)    // " + ids[c] + "\n";
                    } else if (volume && texture.nearest) {
                        textureDefines += "#define VIZ_TEXTURE_" + texture.name + "(uvw) VT_MAP_VOLUME_SAMPLE_LEVEL(VT_MAP_LANE_" +
                                          laneName + ", uvw, 0.0).r    // " + ids[c] + "\n";
                    } else {
                        textureDefines += volume
                            ? "#define VIZ_TEXTURE_" + texture.name + "(uvw) vizSampleVolume(VT_MAP_LANE_" + laneName +
                                  ", uvw, volumeData.decode[" + std::to_string(lane + 2) + "])    // " + ids[c] + "\n"
                            : "#define VIZ_TEXTURE_" + texture.name + "(uv) vizSampleFlat(VT_MAP_LANE_" + laneName +
                                  ", uv)    // " + ids[c] + "\n";
                    }
                    out.textures.push_back({unique[c], std::move(texture.name), texture.kind, slot});
                } else {
                    // Past the last lane: it reads nothing, so the shader still compiles.
                    textureDefines += "#define VIZ_TEXTURE_" + texture.name + (volume ? "(uvw) 0.0\n" : "(uv) float4(0.0, 0.0, 0.0, 0.0)\n");
                    out.textures.push_back({unique[c], std::move(texture.name), texture.kind, -1});
                    out.error = "the components ask for more textures than the " +
                                std::to_string(kVolumeShaderTextureSlotCount) + " a volume shader can read";
                }
            }
            const auto names = unique[c]->uniforms();
            if (!names.empty()) {
                size_t floats = 0;
                for (const auto& name : names) floats += detail_volumeShader::uniformFloats(name);
                out.uniforms.push_back({unique[c], out.uniformFloatCount, floats});
                out.uniformFloatCount += floats;
                for (const auto& name : names) {
                    uniformFields += "    float4 " + name + ";    // " + ids[c] + "\n";
                }
            }
        }
        // Stable: pieces of one priority stay in the order their components were given.
        std::stable_sort(pieces.begin(), pieces.end(),
            [](const Placed& a, const Placed& b) { return a.priority < b.priority; });

        const auto slotText = [&pieces, &ids](const VolumeShaderSlot slot) {
            std::string text;
            for (const auto& piece : pieces) {
                if (piece.slot != slot) continue;
                text += "// -- " + ids[piece.owner] + " (" + std::to_string(piece.priority) + ")\n" + piece.code;
                if (!piece.code.empty() && piece.code.back() != '\n') text += '\n';
            }
            return text;
        };

        out.source = detail_volumeShader::kTemplate;
        detail_volumeShader::replace(out.source, "//@FILTER\n", floatSamplingSlang(blendFloatTexels));
        detail_volumeShader::replace(out.source, "//@VOLUME\n", bricked ? detail_volumeShader::kBrickAtlas : detail_volumeShader::kOneTexture);
        if (blendFloatTexels) out.key += "+blend";
        if (bricked) out.key += "+bricks";
        detail_volumeShader::replace(out.source, "//@UNIFORMS\n", uniformFields);
        detail_volumeShader::replace(out.source, "//@TEXTURES\n", textureDefines);
        detail_volumeShader::replace(out.source, "//@DECLARATIONS\n", slotText(VolumeShaderSlot::Declarations));
        detail_volumeShader::replace(out.source, "//@SETUP\n", slotText(VolumeShaderSlot::Setup));
        detail_volumeShader::replace(out.source, "//@STEP\n", slotText(VolumeShaderSlot::Step));
        detail_volumeShader::replace(out.source, "//@SAMPLE\n", slotText(VolumeShaderSlot::Sample));
        detail_volumeShader::replace(out.source, "//@POST\n", slotText(VolumeShaderSlot::Post));
        return out;
    }
}
