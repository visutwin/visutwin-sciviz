// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The GPU slice: one quad laid in the plane by uniforms, coloured per pixel from the volume
// texture through the transfer function, cut to the box and contoured in the fragment shader.
// Moving the plane, the window, the colours or the contours changes uniforms only. A surface LIC
// image of a vector field over the plane (a 2D texture, sliceLicFrame) can modulate the colours.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <string_view>

#include "floatTexelBlend.h"
#include "../bridge/volumeEncoding.h"
#include "../types/gridHelpers3d.h"
#include "../types/vectorTypes.h"

namespace vis
{
    /// The shader's uniform block (SliceData below), in the volume's coordinates.
    struct alignas(16) SliceShaderData
    {
        float center[4] = {0, 0, 0, 0};         // xyz: a point on the plane
        float axisU[4] = {1, 0, 0, 0};          // xyz: the quad's sides, long enough to cover the box
        float axisV[4] = {0, 1, 0, 0};
        float boxMin[4] = {0, 0, 0, 0};         // w: window min
        float boxMax[4] = {1, 1, 1, 1};         // w: 1 / window width
        float dims[4] = {2, 2, 2, 0};           // xyz: samples along each axis, w: contour levels
        float contour[4] = {0, 0, 0, 0};        // rgb, a: half-width in the volume's units
        float look[4] = {1, 0, 0, 0};           // x: opacity, y: how far towards the next frame (0: none), z: set as it is drawn
        float licOrigin[4] = {0, 0, 0, 0};      // xyz: the images' corner, w: the LIC's strength (0: none)
        float licU[4] = {1, 0, 0, 0};           // xyz: its x axis over its width
        float licV[4] = {0, 1, 0, 0};           // xyz: its y axis over its height
        float decode[4] = {1, 0, -1.0e30f, 0};      // texels to values: the volume's (VolumeDecode)
        float nextDecode[4] = {1, 0, -1.0e30f, 0};  // and the next frame's
        float image[4] = {0, 0, 0, 0};          // xy: pixels of the image in the volume's place (0: none), zw: of the next frame's
    };

    struct SliceShaderParams
    {
        Domain3D domain{};
        Vec3i dims{2, 2, 2};
        Vec3f position{0.5f, 0.5f, 0.5f};       ///< Fractions of the box.
        Vec3f normal{0.0f, 0.0f, 1.0f};         ///< Any length, not zero.
        float windowMin = 0.0f, windowMax = 1.0f;
        int contours = 0;
        Vec3f contourColor{0.0f, 0.0f, 0.0f};
        float contourWidth = 0.002f;            ///< Half-width, as a fraction of the box's longest side.
        float opacity = 1.0f;
        float blend = 0.0f;                     ///< 0-1 towards the next frame's volume.
        float licStrength = 0.0f;               ///< 0 draws no LIC image.
        VolumeDecode decode{}, nextDecode{};    ///< Of the two volumes' textures.
        /// Pixels of a 2D texture over sliceLicFrame() that is there instead of the volume's, the first
        /// and last on its edges; 0 for the volume itself.
        std::array<int, 2> image{0, 0}, nextImage{0, 0};
    };

    /// The plane's in-plane axes, the same for a normal wherever the plane is.
    inline void slicePlaneAxes(const Vec3f& normal, Vec3f& u, Vec3f& v)
    {
        using namespace vecmath;
        const Vec3f n = normalize(normal);
        // The helper is the axis the normal leans on least, so the cross product is well away from zero.
        Vec3f helper{1.0f, 0.0f, 0.0f};
        if (std::abs(n[1]) <= std::abs(n[0]) && std::abs(n[1]) <= std::abs(n[2])) helper = {0.0f, 1.0f, 0.0f};
        else if (std::abs(n[2]) <= std::abs(n[0]) && std::abs(n[2]) <= std::abs(n[1])) helper = {0.0f, 0.0f, 1.0f};
        u = normalize(cross(helper, n));
        v = cross(n, u);
    }

    /// Where an image (of LIC, or of the samples at full resolution) lies on the plane: the rectangle along its axes that holds the box's cut.
    struct SliceLicFrame
    {
        Vec3f origin{0.0f, 0.0f, 0.0f};
        Vec3f u{1.0f, 0.0f, 0.0f}, v{0.0f, 1.0f, 0.0f};   // unit
        float width = 0.0f, height = 0.0f;
        /// The point at fractions (s, t) of the rectangle.
        [[nodiscard]] Vec3f at(const float s, const float t) const
        {
            return {origin[0] + u[0] * s * width + v[0] * t * height, origin[1] + u[1] * s * width + v[1] * t * height,
                origin[2] + u[2] * s * width + v[2] * t * height};
        }
    };

    [[nodiscard]] inline SliceLicFrame sliceLicFrame(const SliceShaderParams& p)
    {
        SliceLicFrame f;
        slicePlaneAxes(p.normal, f.u, f.v);
        Vec3f centre;
        for (size_t a = 0; a < 3; ++a) centre[a] = p.domain.min[a] + p.position[a] * (p.domain.max[a] - p.domain.min[a]);
        // The box's corners, projected: a little more than the cut, never less.
        float u0 = 0.0f, u1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const Vec3f c{(i & 1 ? p.domain.max[0] : p.domain.min[0]) - centre[0], (i & 2 ? p.domain.max[1] : p.domain.min[1]) - centre[1],
                (i & 4 ? p.domain.max[2] : p.domain.min[2]) - centre[2]};
            const float cu = c[0] * f.u[0] + c[1] * f.u[1] + c[2] * f.u[2];
            const float cv = c[0] * f.v[0] + c[1] * f.v[1] + c[2] * f.v[2];
            u0 = std::min(u0, cu), u1 = std::max(u1, cu), v0 = std::min(v0, cv), v1 = std::max(v1, cv);
        }
        for (size_t a = 0; a < 3; ++a) f.origin[a] = centre[a] + f.u[a] * u0 + f.v[a] * v0;
        f.width = u1 - u0;
        f.height = v1 - v0;
        return f;
    }

    [[nodiscard]] inline SliceShaderData sliceShaderData(const SliceShaderParams& p)
    {
        using namespace vecmath;
        SliceShaderData d;
        const Vec3f size{p.domain.extentX(), p.domain.extentY(), p.domain.extentZ()};
        Vec3f u, v;
        slicePlaneAxes(p.normal, u, v);
        // Corners sit at +-0.5 of each axis: a half-extent of one diagonal reaches the box from any point in it.
        const float reach = 2.0f * length(size);
        for (size_t a = 0; a < 3; ++a) {
            d.center[a] = p.domain.min[a] + p.position[a] * size[a];
            d.axisU[a] = u[a] * reach;
            d.axisV[a] = v[a] * reach;
            d.boxMin[a] = p.domain.min[a];
            d.boxMax[a] = p.domain.max[a];
            d.dims[a] = static_cast<float>(std::max(p.dims[a], 2));
            d.contour[a] = p.contourColor[a];
        }
        const bool window = p.windowMax > p.windowMin;
        d.boxMin[3] = p.windowMin;
        d.boxMax[3] = window ? 1.0f / (p.windowMax - p.windowMin) : 1.0f;
        d.dims[3] = window ? static_cast<float>(std::max(p.contours, 0)) : 0.0f;
        d.contour[3] = p.contourWidth * std::max({size[0], size[1], size[2]});
        const auto store = [](float (&out)[4], const VolumeDecode& from) {
            out[0] = from.scale;
            out[1] = from.offset;
            out[2] = from.missingBelow;
        };
        store(d.decode, p.decode);
        store(d.nextDecode, p.nextDecode);
        d.look[0] = std::clamp(p.opacity, 0.0f, 1.0f);
        d.look[1] = std::clamp(p.blend, 0.0f, 1.0f);
        for (size_t a = 0; a < 2; ++a) {
            d.image[a] = static_cast<float>(p.image[a]);
            d.image[a + 2] = static_cast<float>(p.nextImage[a]);
        }
        if (p.licStrength > 0.0f || p.image[0] > 0 || p.nextImage[0] > 0) {
            const SliceLicFrame f = sliceLicFrame(p);
            for (size_t a = 0; a < 3; ++a) {
                d.licOrigin[a] = f.origin[a];
                d.licU[a] = f.width > 0.0f ? f.u[a] / f.width : 0.0f;
                d.licV[a] = f.height > 0.0f ? f.v[a] / f.height : 0.0f;
            }
            d.licOrigin[3] = std::clamp(p.licStrength, 0.0f, 1.0f);
        }
        return d;
    }

    /// The box of what is drawn: the plane's cut through the domain (the plane's point alone
    /// where it only touches).
    [[nodiscard]] inline Domain3D sliceBounds(const SliceShaderParams& p)
    {
        using namespace vecmath;
        const Vec3f n = normalize(p.normal);
        Vec3f point;
        for (size_t a = 0; a < 3; ++a) {
            point[a] = p.domain.min[a] + p.position[a] * (p.domain.max[a] - p.domain.min[a]);
        }
        Domain3D box{point, point, p.domain.origin};
        const auto corner = [&p](const int i) {
            return Vec3f{i & 1 ? p.domain.max[0] : p.domain.min[0], i & 2 ? p.domain.max[1] : p.domain.min[1],
                i & 4 ? p.domain.max[2] : p.domain.min[2]};
        };
        const auto side = [&](const Vec3f& c) {
            return (c[0] - point[0]) * n[0] + (c[1] - point[1]) * n[1] + (c[2] - point[2]) * n[2];
        };
        // Where each of the box's twelve edges crosses the plane.
        for (int i = 0; i < 8; ++i) {
            for (int axis = 0; axis < 3; ++axis) {
                if (i & (1 << axis)) continue;
                const Vec3f a = corner(i), b = corner(i | (1 << axis));
                const float da = side(a), db = side(b);
                if ((da > 0.0f) == (db > 0.0f) && da != 0.0f && db != 0.0f) continue;
                const float t = da == db ? 0.0f : da / (da - db);
                for (size_t k = 0; k < 3; ++k) {
                    const float x = a[k] + (b[k] - a[k]) * t;
                    box.min[k] = std::min(box.min[k], x);
                    box.max[k] = std::max(box.max[k], x);
                }
            }
        }
        return box;
    }

    /// Base colour lane: the volume (one float per voxel, missing far below any data); emissive
    /// lane: the transfer function; gloss lane: the next frame's volume, read when look.y > 0;
    /// opacity lane: the LIC image, read when licOrigin.w > 0. Colours are written as the table has them (display space),
    /// unlit, so they match the legend. A camera frame takes linear colour and applies exposure and gamma
    /// itself: look.z undoes both there.
    inline constexpr const char* kSliceShaderTemplate = R"slang(
import vtdraw;
import vtsrgb;
#include "bindings.slang"

struct SliceData
{
    float4 center;
    float4 axisU;
    float4 axisV;
    float4 boxMin;      // w: window min
    float4 boxMax;      // w: 1 / window width
    float4 dims;        // w: contour levels
    float4 contour;     // rgb, a: half-width in the volume's units
    float4 look;        // x: opacity, y: towards the next frame, z: 1 / exposure into a linear target, else 0
    float4 licOrigin;   // w: LIC strength
    float4 licU;
    float4 licV;
    float4 decode;      // texels to values
    float4 nextDecode;
    float4 image;       // xy: pixels of the image in the volume's place (0: none), zw: of the next frame's
};
VT_DECLARE_MATERIAL_UNIFORMS(SliceData, sliceData)
VT_DECLARE_BINDLESS_TABLE
VT_DECLARE_MAP_LANES
//@FILTER

struct VertexIn
{
    [[vk::location(0)]] float3 position : POSITION;
};

struct Varyings
{
    float4 position : SV_Position;
    float3 local : TEXCOORD0;
};

[shader("vertex")]
Varyings sliceVertex(VertexIn input)
{
    Varyings output;
    output.local = sliceData.center.xyz + input.position.x * sliceData.axisU.xyz + input.position.y * sliceData.axisV.xyz;
    const float4 world = mul(float4(output.local, 1.0), drawModel());
    float4 clip = mul(world, drawViewProjection());
    clip.z = 0.5 * (clip.z + clip.w);
    output.position = clip;
    return output;
}

float sampleImage(uint lane, float2 at, float2 pixels, float4 decode)
{
    return vizDecode(vizSampleFlat(lane, (saturate(at) * (pixels - 1.0) + 0.5) / pixels).r, decode);
}

// Discards outside the box and where data is missing.
float sliceValue(Varyings input, out float2 st)
{
    const float3 boxSize = sliceData.boxMax.xyz - sliceData.boxMin.xyz;
    const float3 f = (input.local - sliceData.boxMin.xyz) / boxSize;
    // A plane lying in a face keeps that face: the tolerance takes the interpolation's rounding.
    if (any(f < -1.0e-4) || any(f > 1.0 + 1.0e-4)) {
        discard;
    }
    // Texture coordinates 0 and 1 are the outer faces of the first and last voxels.
    const float3 uvw = (saturate(f) * (sliceData.dims.xyz - 1.0) + 0.5) / sliceData.dims.xyz;
    const float3 onPlane = input.local - sliceData.licOrigin.xyz;
    st = float2(dot(onPlane, sliceData.licU.xyz), dot(onPlane, sliceData.licV.xyz));
    float value;
    if (sliceData.image.x > 0.0) {
        value = sampleImage(VT_MAP_LANE_baseColorMap, st, sliceData.image.xy, sliceData.decode);
    } else {
        value = vizSampleVolume(VT_MAP_LANE_baseColorMap, uvw, sliceData.decode);
    }
    if (sliceData.look.y > 0.0) {
        // Between two frames: missing where either is.
        float next;
        if (sliceData.image.z > 0.0) {
            next = sampleImage(VT_MAP_LANE_glossMap, st, sliceData.image.zw, sliceData.nextDecode);
        } else {
            next = vizSampleVolume(VT_MAP_LANE_glossMap, uvw, sliceData.nextDecode);
        }
        value = min(value, next) < -1.0e30 ? min(value, next) : lerp(value, next, sliceData.look.y);
    }
    if (value < -1.0e30) {
        discard;    // missing, or touching a missing sample
    }
    return value;
}

//@COLOR
[shader("fragment")]
float4 sliceFragment(Varyings input) : SV_Target0
{
    float2 st;
    const float value = sliceValue(input, st);
    const float x = (value - sliceData.boxMin.w) * sliceData.boxMax.w;
    float3 color = vizSampleFlat(VT_MAP_LANE_emissiveMap, float2(saturate(x), 0.5)).rgb;

    const float levels = sliceData.dims.w;
    // Level k of n is where x * (n + 1) = k. Derivatives are taken out here: inside a branch
    // that differs across a 2x2 quad they are undefined.
    const float c = x * (levels + 1.0);
    const float perPixel = 0.5 * (length(ddx(input.local)) + length(ddy(input.local)));
    const float slope = max(length(float2(ddx(c), ddy(c))), 1.0e-20);
    if (levels > 0.5) {
        const float k = round(c);
        if (k >= 1.0 && k <= levels) {
            const float distance = abs(c - k) / slope * perPixel;
            // Never thinner than a pixel, and a pixel of falloff.
            const float halfWidth = max(sliceData.contour.a, 0.5 * perPixel);
            color = lerp(color, sliceData.contour.rgb, saturate((halfWidth - distance) / max(perPixel, 1.0e-20) + 0.5));
        }
    }
    if (sliceData.licOrigin.w > 0.0) {
        // Streaks around mid-grey: brightness is kept on average.
        const float lic = VT_MAP_SAMPLE_LEVEL(VT_MAP_LANE_opacityMap, st, 0.0).r;
        color = saturate(color * lerp(1.0, 2.0 * lic, sliceData.licOrigin.w));
    }
    if (sliceData.look.z > 0.0) {
        color = srgbToLinear(color) * sliceData.look.z;
    }
    return float4(color, sliceData.look.x);
}
)slang";

    /// The slice shader; `blendFloatTexels` for a device that cannot filter float textures,
    /// `depthOnly` for the one that writes the slice's depth and no colour.
    [[nodiscard]] inline std::string sliceShaderSource(const bool blendFloatTexels = false, const bool depthOnly = false)
    {
        std::string source = kSliceShaderTemplate;
        constexpr std::string_view colour = "//@COLOR\n";
        const size_t at = source.find(colour);
        if (depthOnly) {
            source.replace(at, std::string::npos,
                "[shader(\"fragment\")]\nvoid sliceDepthFragment(Varyings input)\n{\n    float2 st;\n    sliceValue(input, st);\n}\n");
        } else {
            source.erase(at, colour.size());
        }
        constexpr std::string_view marker = "//@FILTER\n";
        source.replace(source.find(marker), marker.size(), floatSamplingSlang(blendFloatTexels));
        return source;
    }
}
