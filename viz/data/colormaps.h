// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The perceptually uniform colormaps (viridis, plasma, inferno), one table each for all of viz:
// the transfer-function presets, the mesh generators' vertex colours and the colourise node read
// these. Generated from matplotlib 3.10.8 (whose maps are CC0) by sampling each at 33 even points;
// linear interpolation between them stays within 0.0162 of matplotlib's 256-entry tables.
//
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "../types/vectorTypes.h"

namespace vis::colormaps
{
    /// A colormap's even-spaced RGB stops, 0 to 1.
    using Table = std::array<std::array<float, 3>, 33>;

    inline constexpr Table kViridis = {{
        {0.2670f, 0.0049f, 0.3294f},
        {0.2770f, 0.0503f, 0.3757f},
        {0.2823f, 0.0950f, 0.4173f},
        {0.2829f, 0.1359f, 0.4534f},
        {0.2788f, 0.1755f, 0.4834f},
        {0.2706f, 0.2141f, 0.5071f},
        {0.2590f, 0.2515f, 0.5247f},
        {0.2450f, 0.2877f, 0.5373f},
        {0.2297f, 0.3224f, 0.5457f},
        {0.2143f, 0.3556f, 0.5512f},
        {0.1994f, 0.3876f, 0.5546f},
        {0.1856f, 0.4186f, 0.5568f},
        {0.1727f, 0.4488f, 0.5579f},
        {0.1607f, 0.4785f, 0.5581f},
        {0.1490f, 0.5081f, 0.5573f},
        {0.1378f, 0.5375f, 0.5549f},
        {0.1276f, 0.5669f, 0.5506f},
        {0.1206f, 0.5964f, 0.5436f},
        {0.1206f, 0.6258f, 0.5335f},
        {0.1323f, 0.6550f, 0.5197f},
        {0.1579f, 0.6838f, 0.5017f},
        {0.1966f, 0.7118f, 0.4792f},
        {0.2461f, 0.7389f, 0.4520f},
        {0.3041f, 0.7647f, 0.4199f},
        {0.3692f, 0.7889f, 0.3829f},
        {0.4401f, 0.8111f, 0.3410f},
        {0.5160f, 0.8312f, 0.2943f},
        {0.5958f, 0.8487f, 0.2433f},
        {0.6785f, 0.8637f, 0.1895f},
        {0.7624f, 0.8764f, 0.1371f},
        {0.8456f, 0.8873f, 0.0997f},
        {0.9261f, 0.8973f, 0.1041f},
        {0.9932f, 0.9062f, 0.1439f},
    }};

    inline constexpr Table kPlasma = {{
        {0.0504f, 0.0298f, 0.5280f},
        {0.1324f, 0.0223f, 0.5633f},
        {0.1934f, 0.0184f, 0.5903f},
        {0.2480f, 0.0144f, 0.6129f},
        {0.2999f, 0.0096f, 0.6316f},
        {0.3502f, 0.0044f, 0.6463f},
        {0.3994f, 0.0009f, 0.6561f},
        {0.4477f, 0.0021f, 0.6602f},
        {0.4949f, 0.0120f, 0.6579f},
        {0.5406f, 0.0350f, 0.6486f},
        {0.5844f, 0.0686f, 0.6328f},
        {0.6260f, 0.1033f, 0.6113f},
        {0.6651f, 0.1386f, 0.5856f},
        {0.7018f, 0.1740f, 0.5573f},
        {0.7360f, 0.2094f, 0.5279f},
        {0.7681f, 0.2448f, 0.4985f},
        {0.7982f, 0.2802f, 0.4695f},
        {0.8266f, 0.3157f, 0.4413f},
        {0.8533f, 0.3516f, 0.4137f},
        {0.8784f, 0.3879f, 0.3866f},
        {0.9018f, 0.4251f, 0.3597f},
        {0.9233f, 0.4633f, 0.3328f},
        {0.9426f, 0.5026f, 0.3058f},
        {0.9594f, 0.5434f, 0.2787f},
        {0.9734f, 0.5858f, 0.2515f},
        {0.9842f, 0.6297f, 0.2246f},
        {0.9914f, 0.6754f, 0.1985f},
        {0.9945f, 0.7227f, 0.1744f},
        {0.9930f, 0.7717f, 0.1548f},
        {0.9865f, 0.8224f, 0.1436f},
        {0.9744f, 0.8746f, 0.1441f},
        {0.9568f, 0.9282f, 0.1524f},
        {0.9400f, 0.9752f, 0.1313f},
    }};

    inline constexpr Table kInferno = {{
        {0.0015f, 0.0005f, 0.0139f},
        {0.0140f, 0.0112f, 0.0719f},
        {0.0423f, 0.0281f, 0.1411f},
        {0.0820f, 0.0433f, 0.2153f},
        {0.1293f, 0.0473f, 0.2908f},
        {0.1834f, 0.0403f, 0.3550f},
        {0.2383f, 0.0366f, 0.3964f},
        {0.2908f, 0.0456f, 0.4186f},
        {0.3415f, 0.0623f, 0.4294f},
        {0.3915f, 0.0809f, 0.4331f},
        {0.4412f, 0.0993f, 0.4316f},
        {0.4910f, 0.1172f, 0.4256f},
        {0.5409f, 0.1347f, 0.4151f},
        {0.5907f, 0.1526f, 0.4003f},
        {0.6401f, 0.1714f, 0.3811f},
        {0.6887f, 0.1922f, 0.3576f},
        {0.7357f, 0.2159f, 0.3302f},
        {0.7805f, 0.2433f, 0.2995f},
        {0.8224f, 0.2752f, 0.2661f},
        {0.8605f, 0.3119f, 0.2306f},
        {0.8943f, 0.3534f, 0.1936f},
        {0.9232f, 0.3994f, 0.1552f},
        {0.9470f, 0.4492f, 0.1153f},
        {0.9654f, 0.5022f, 0.0739f},
        {0.9784f, 0.5579f, 0.0349f},
        {0.9860f, 0.6158f, 0.0256f},
        {0.9879f, 0.6753f, 0.0653f},
        {0.9841f, 0.7361f, 0.1295f},
        {0.9746f, 0.7977f, 0.2063f},
        {0.9606f, 0.8591f, 0.2980f},
        {0.9476f, 0.9174f, 0.4107f},
        {0.9545f, 0.9659f, 0.5404f},
        {0.9884f, 0.9984f, 0.6449f},
    }};

    /// The colour of `table` at t (clamped to [0, 1]), linearly interpolated, opaque.
    inline Vec4f sample(const Table& table, const float t)
    {
        const float x = std::clamp(std::isfinite(t) ? t : 0.0f, 0.0f, 1.0f) * static_cast<float>(table.size() - 1);
        const size_t i = std::min(static_cast<size_t>(x), table.size() - 2);
        const float f = x - static_cast<float>(i);
        const auto& a = table[i];
        const auto& b = table[i + 1];
        return {a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f, 1.0f};
    }

    inline Vec4f viridis(const float t) { return sample(kViridis, t); }
    inline Vec4f plasma(const float t) { return sample(kPlasma, t); }
    inline Vec4f inferno(const float t) { return sample(kInferno, t); }
}
