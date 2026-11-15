// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// The volume raymarch shader, put together from components. One Slang template holds what every
// variant shares: the ray through the volume's box in front of the scene, the march, a sample
// that touches missing data skipped, the premultiplied result. What happens to a sample is the
// components' (volumeShaderComponents.h): each gives pieces of Slang for the template's slots,
// and may add float4 uniforms and textures of its own.
//
//   Declarations   functions, after the uniforms and bindings
//   Setup          once a ray, before the march
//   Step           once a sample, before the volume is read there
//   Sample         once a sample that holds data
//   Post           once a ray, after the march
//
// Within a slot the pieces run in the order of their priorities, lowest first, and pieces of one
// priority in the order their components were given: a stable order, so a variant is the same
// shader however often it is composed. A component given twice (by id) counts once.
//
// What a piece may use (the contract; all positions in the entity's own space):
//
//   every slot     volumeData (the uniforms), VIZ_VOLUME(uvw), VIZ_TRANSFER(s), and for each
//                  texture a component added VIZ_TEXTURE_<name>(uvw) (a volume: its first
//                  channel) or VIZ_TEXTURE_<name>(uv) (a flat one: all four)
//   Setup on       origin, dir (the ray: origin + dir * t), viewDir (unit, toward the eye),
//                  tEnter, tExit, steps, stepLength, boxSize, density, brightness, threshold,
//                  alphaFromTransfer; to write: color (premultiplied), transmittance
//   Step on        i (the sample's number along the ray, from 0), t, f (the sample as
//                  fractions of the box, 0 to 1 on each axis), uvw (the same as the volume's
//                  texture coordinate), invDir, jitter; to write: next (the sample marched to
//                  after this one, i + 1 as it comes: a piece that knows nothing lies between may
//                  raise it, and must leave the samples it lands on to be taken as any other)
//   Sample         value, s (value across the
//                  window, 0 to 1), previousValue and
//                  havePrevious (the sample before, when it held data); to write: sampleColor,
//                  sampleOpacity (per unit of distance), color, transmittance. Never `continue`:
//                  the pieces after it would be skipped.
//   Post           color, transmittance
//
// A component's uniforms are float4 fields of volumeData, after the template's own, in the order
// the components were given; ComposedVolumeShader::uniforms says where each one's values go.
//
// A component's textures (another volume, a lookup table) are read through the material's map
// lanes the template leaves free, handed out in the order the components were given;
// ComposedVolumeShader::textures says which material slot each one is to be set under. There are
// kTextureSlotCount of them: a list that asks for more composes with `error` saying so, and the
// textures past the last lane read nothing.
//
// Follows the design of Inviwo's raycasting ShaderComponents (segments with priorities placed
// into a template); no Inviwo code is included.
//
#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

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
            Flat        ///< A 2D texture, read VIZ_TEXTURE_<name>(uv): a float4.
        };
        std::string name;   ///< Names its macro: letters, digits and underscores.
        Kind kind = Kind::Volume;
    };

    class VolumeShaderComponent
    {
    public:
        virtual ~VolumeShaderComponent() = default;

        /// Names it in the variant's key; two components of one id are one.
        [[nodiscard]] virtual std::string id() const = 0;

        [[nodiscard]] virtual std::vector<VolumeShaderSegment> segments() const = 0;

        /// The float4 uniforms it adds to volumeData, by field name.
        [[nodiscard]] virtual std::vector<std::string> uniforms() const { return {}; }

        /// Their values now: four floats for each name, in order.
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
        /// The material's map lanes the template does not use itself (the volume is the base
        /// colour's, the transfer function the emissive's), by lane name and material slot.
        struct TextureLane
        {
            const char* lane;
            int slot;
        };
        inline constexpr TextureLane kTextureLanes[] = {
            {"normalMap", 1}, {"metalRoughMap", 3}, {"occlusionMap", 4}, {"clearCoatMap", 7},
            {"clearCoatGlossMap", 13}, {"clearCoatNormalMap", 14}, {"heightMap", 17}, {"detailNormalMap", 23},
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
    float4 clipMin;         // xyz: the part of the box rays march through, in the entity's space
    float4 clipMax;
//@UNIFORMS
};
VT_DECLARE_MATERIAL_UNIFORMS(VolumeData, volumeData)
// base colour lane: the volume (one float per voxel); emissive lane: the transfer function
VT_DECLARE_BINDLESS_TABLE
VT_DECLARE_MAP_LANES
VT_DECLARE_sceneDepthGrab
[[vk::binding(13, 3)]] SamplerState nearestClampSampler : register(s8);

#define VIZ_VOLUME(uvw) VT_MAP_VOLUME_SAMPLE_LEVEL(VT_MAP_LANE_baseColorMap, uvw, 0.0).r
#define VIZ_TRANSFER(s) VT_MAP_SAMPLE_LEVEL(VT_MAP_LANE_emissiveMap, float2(s, 0.5), 0.0)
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

    // premultiplied alpha, gamma encoded
    return float4(linearToSrgb(color * brightness), 1.0 - transmittance);
}
)slang";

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

    /// The shader for a list of components (null entries are passed over). Text alone: nothing
    /// is compiled here.
    [[nodiscard]] inline ComposedVolumeShader composeVolumeShader(
        const std::span<const std::shared_ptr<VolumeShaderComponent>> components)
    {
        ComposedVolumeShader out;

        // Each component once, in the order given.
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
                    textureDefines += volume
                        ? "#define VIZ_TEXTURE_" + texture.name + "(uvw) VT_MAP_VOLUME_SAMPLE_LEVEL(VT_MAP_LANE_" + laneName +
                              ", uvw, 0.0).r    // " + ids[c] + "\n"
                        : "#define VIZ_TEXTURE_" + texture.name + "(uv) VT_MAP_SAMPLE_LEVEL(VT_MAP_LANE_" + laneName +
                              ", uv, 0.0)    // " + ids[c] + "\n";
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
                out.uniforms.push_back({unique[c], out.uniformFloatCount, names.size() * 4});
                out.uniformFloatCount += names.size() * 4;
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
