// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Components of the volume raymarch shader (composed by volumeShaderComposer.h). Sample-slot order:
// 250 channel values, 300 isosurface, 310 channel isosurfaces, 400 classify, 410 gradient opacity,
// 420 channel mix, 430 detail, 450 lit, 500 composite, 900 keep channel values.
// Shading is a headlight (light at the eye); gradients touching missing data leave samples unshaded.
#pragma once

#include <algorithm>
#include <array>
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
                       "                sampleColor = volumeShade(sampleColor, volumeGradient(uvw), viewDir);\n"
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
                                "(fCross), viewDir);\n"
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
                           "                        colorC = volumeShade(colorC, vizChannelGradient" + n + "(f), viewDir);\n"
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
