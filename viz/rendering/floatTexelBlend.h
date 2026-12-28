// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Float textures on a device that cannot filter them (many mobile GPUs, over Vulkan): the engine's
// sampler then reads the nearest texel, so the shaders here blend the texels themselves. Volumes
// and lookup tables keep their 32-bit float formats either way.
#pragma once

#include <atomic>
#include <cstdlib>
#include <string>
#include <string_view>

namespace vis
{
    enum class FloatTexelBlending
    {
        Auto,     ///< As the device answers.
        Always    ///< In the shader whatever the device can do: for testing the fallback.
    };

    namespace detail_floatTexelBlend
    {
        /// Starts from VISUTWIN_VIZ_FLOAT_FILTER=manual, so an app can be tried without a rebuild.
        inline std::atomic<FloatTexelBlending>& mode()
        {
            static std::atomic<FloatTexelBlending> value = [] {
                const char* set = std::getenv("VISUTWIN_VIZ_FLOAT_FILTER");
                return set && std::string_view(set) == "manual" ? FloatTexelBlending::Always : FloatTexelBlending::Auto;
            }();
            return value;
        }

        /// An engine from before the query filters them, as it was taken to.
        template <class Device>
        [[nodiscard]] bool filterable(const Device& device)
        {
            if constexpr (requires { device.textureFloatFilterable(); }) {
                return device.textureFloatFilterable();
            } else {
                return true;
            }
        }
    }

    inline void setFloatTexelBlending(const FloatTexelBlending mode) { detail_floatTexelBlend::mode() = mode; }

    /// Whether shaders drawn on `device` must blend float texels themselves. Asked when a shader
    /// is built: one already built keeps what it had.
    template <class Device>
    [[nodiscard]] bool blendsFloatTexels(const Device* device)
    {
        return detail_floatTexelBlend::mode() == FloatTexelBlending::Always ||
               (device && !detail_floatTexelBlend::filterable(*device));
    }

    /// Slang for vizSampleVolume(lane, uvw, decode), one float of a 3D map lane, and
    /// vizSampleFlat(lane, uv), a float4 of a 2D one; it goes after VT_DECLARE_MAP_LANES. `decode`
    /// is a VolumeDecode in a float4. Blended, a volume sample is missing (far below any data)
    /// where a texel that counts is, as a filtered one comes out.
    [[nodiscard]] inline std::string floatSamplingSlang(const bool blend)
    {
        const std::string decoding = R"slang(float vizDecode(float texel, float4 decode)
{
    return texel < decode.z ? -3.0e38 : texel * decode.x + decode.y;
}
)slang";
        if (!blend) {
            return decoding + "#define vizSampleVolume(lane, uvw, decode) vizDecode(VT_MAP_VOLUME_SAMPLE_LEVEL(lane, uvw, 0.0).r, decode)\n"
                   "#define vizSampleFlat(lane, uv) VT_MAP_SAMPLE_LEVEL(lane, uv, 0.0)\n";
        }
        return decoding + R"slang(// No float filtering on this device: each sampler reads one texel, blended here.
float vizSampleVolume(uint lane, float3 uvw, float4 decode)
{
    uint nx, ny, nz;
    VT_BINDLESS_VOLUME(VT_MATERIAL_LANE(lane)).GetDimensions(nx, ny, nz);
    const float3 dims = float3(nx, ny, nz);
    const float3 p = uvw * dims - 0.5;
    const float3 low = floor(p);
    const float3 t = p - low;
    float sum = 0.0;
    float lowest = decode.z;
    for (int k = 0; k < 8; ++k) {
        const float3 corner = float3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        const float3 each = lerp(1.0 - t, t, corner);
        const float weight = each.x * each.y * each.z;
        if (weight > 0.0) {
            const float3 texel = clamp(low + corner, float3(0.0, 0.0, 0.0), dims - 1.0);
            const float value = VT_MAP_VOLUME_SAMPLE_LEVEL(lane, (texel + 0.5) / dims, 0.0).r;
            sum += weight * value;
            lowest = min(lowest, value);
        }
    }
    return lowest < decode.z ? -3.0e38 : sum * decode.x + decode.y;
}

float4 vizSampleFlat(uint lane, float2 uv)
{
    uint nx, ny;
    VT_BINDLESS_TEXTURE(VT_MATERIAL_LANE(lane)).GetDimensions(nx, ny);
    const float2 dims = float2(nx, ny);
    const float2 p = uv * dims - 0.5;
    const float2 low = floor(p);
    const float2 t = p - low;
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    for (int k = 0; k < 4; ++k) {
        const float2 corner = float2(k & 1, k >> 1);
        const float2 each = lerp(1.0 - t, t, corner);
        const float2 texel = clamp(low + corner, float2(0.0, 0.0), dims - 1.0);
        sum += each.x * each.y * VT_MAP_SAMPLE_LEVEL(lane, (texel + 0.5) / dims, 0.0);
    }
    return sum;
}
)slang";
    }
}
