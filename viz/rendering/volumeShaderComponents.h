// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// The components the volume raymarch shader is composed of (volumeShaderComposer.h says how, and
// what a piece of Slang may use). A sample's pieces run in this order:
//
//   300  isosurface   a surface crossed since the sample before is drawn at the crossing
//   400  classify     the sample's colour and opacity from the transfer function (composite),
//                     or the largest value so far kept (maximum)
//   450  lit          the sample's colour shaded by the field's gradient
//   500  composite    the sample laid over what the ray has gathered, front to back
//
// Shading is a headlight: the light is where the eye is, so a surface facing the viewer is
// brightest, and it needs nothing of the scene's lights. A gradient that meets missing data is
// no gradient, and what has none is left unshaded.
//
#pragma once

#include <array>
#include <span>
#include <string>
#include <vector>

#include "volumeShaderComposer.h"

namespace vis
{
    /// Direct volume rendering: each sample's colour and opacity from the transfer function,
    /// composited front to back.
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

    /// Maximum intensity projection: the largest value a ray meets, through the transfer
    /// function. Opaque where that is above the threshold (or as the transfer function's alpha
    /// says).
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

    /// The gradient and the headlight shading the lit samples and the isosurface share, and the
    /// light's numbers.
    class VolumeShadingComponent final : public VolumeShaderComponent
    {
    public:
        float ambient = 0.3f;       ///< The part of a colour that shows whatever the surface faces.
        float specular = 0.3f;      ///< The highlight's strength.
        float shininess = 32.0f;    ///< And how tight it is.

        [[nodiscard]] std::string id() const override { return "shading"; }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            return {{VolumeShaderSlot::Declarations, 500, R"slang(// The field's gradient at a texture coordinate, in the entity's space: central differences a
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

// A colour lit from where the eye is, on a surface across `gradient` (either side of it): unlit
// where there is no gradient.
float3 volumeShade(float3 base, float3 gradient, float3 viewDir)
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

    /// Shades each composited sample by the field's gradient. Needs VolumeShadingComponent.
    class VolumeLitComponent final : public VolumeShaderComponent
    {
    public:
        [[nodiscard]] std::string id() const override { return "lit"; }

        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            return {{VolumeShaderSlot::Sample, 450, R"slang(        if (sampleOpacity > 0.0) {
            sampleColor = volumeShade(sampleColor, volumeGradient(uvw), viewDir);
        }
)slang"}};
        }
    };

    /// An isosurface drawn inside the march: where the value crosses `isovalue` between two
    /// samples that both hold data, the surface is placed at the crossing (linear between them),
    /// shaded, and laid over what the ray has gathered. Needs VolumeShadingComponent.
    class VolumeIsosurfaceComponent final : public VolumeShaderComponent
    {
    public:
        float isovalue = 0.0f;                              ///< A data value.
        std::array<float, 4> color{1.0f, 1.0f, 1.0f, 1.0f};  ///< rgb, and the surface's opacity.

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
            color += transmittance * alpha * volumeShade(volumeData.vizIsoColor.rgb, volumeGradient(uvwCross), viewDir);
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
}
