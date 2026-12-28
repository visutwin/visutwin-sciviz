// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// Volume samples as smaller texels (volumeEncoding.h): how far a decoded sample is off, and gaps kept apart from data.

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include "support/check.h"
#include "viz/bridge/volumeEncoding.h"

using namespace vis;
using namespace vis::test;

namespace
{
    float texel(const std::vector<uint8_t>& bytes, const VolumePrecision precision, const size_t i)
    {
        if (precision == VolumePrecision::Normalized8) return float(bytes[i]) / 255.0f;
        if (precision == VolumePrecision::Full) {
            float v;
            std::memcpy(&v, bytes.data() + i * 4, 4);
            return v;
        }
        uint16_t v;
        std::memcpy(&v, bytes.data() + i * 2, 2);
        return precision == VolumePrecision::Half ? floatFromHalf(v) : float(v) / 65535.0f;
    }

    /// The largest error across [lo, hi], as a part of the range.
    float worst(const VolumePrecision precision, const float lo, const float hi)
    {
        constexpr size_t n = 10007;
        const VolumeDecode decode = volumeDecodeFor(precision, lo, hi);
        const auto value = [&](const size_t i) {
            const float t = float(i) / float(n - 1);
            return lo * (1.0f - t) + hi * t;
        };
        const auto bytes = encodeSamples(n, precision, decode, value);
        float most = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float t = texel(bytes, precision, i);
            if (t < decode.missingBelow) return 1.0e30f;
            const float back = t * decode.scale + decode.offset;
            most = std::max(most, std::abs(back * 0.5f - value(i) * 0.5f) / (hi * 0.5f - lo * 0.5f));
        }
        return most;
    }
}

int main()
{
    std::cout << "half floats\n";
    {
        bool same = true;
        for (uint32_t h = 0; h < 65536; ++h) {
            const float f = floatFromHalf(uint16_t(h));
            if (!std::isnan(f)) same = same && halfFromFloat(f) == h;
        }
        check(same, "every half float comes back from a float as it was");
        check(halfFromFloat(1.0f) == 0x3C00 && halfFromFloat(-2.0f) == 0xC000 && halfFromFloat(65504.0f) == 0x7BFF &&
                  halfFromFloat(1.0e6f) == 0x7C00 && std::isnan(floatFromHalf(halfFromFloat(std::numeric_limits<float>::quiet_NaN()))),
            "known ones, infinity and NaN");
        check(halfFromFloat(1.0f + 1.0f / 2048.0f) == 0x3C00 && halfFromFloat(1.0f + 3.0f / 2048.0f) == 0x3C02, "ties go to even");
    }

    std::cout << "\nerrors\n";
    {
        for (const auto& [lo, hi] : {std::pair{0.0f, 1.0f}, {-40.0f, 1300.0f}, {1.0e-20f, 3.0e-20f}, {-1.0e25f, 2.0e25f}, {287.0f, 288.0f}}) {
            check(worst(VolumePrecision::Half, lo, hi) < 1.0f / 4096.0f + 1.0e-5f && worst(VolumePrecision::Normalized16, lo, hi) < 1.0f / 131070.0f + 1.0e-5f &&
                      worst(VolumePrecision::Normalized8, lo, hi) < 1.0f / 510.0f + 1.0e-5f,
                "each format is as near as it says, whatever the data's magnitude");
        }
        const VolumeDecode flat = volumeDecodeFor(VolumePrecision::Normalized8, 5.0f, 5.0f);
        const auto bytes = encodeSamples(3, VolumePrecision::Normalized8, flat, [](size_t) { return 5.0f; });
        check(float(bytes[1]) / 255.0f * flat.scale + flat.offset == 5.0f, "a constant volume keeps its value");
    }

    std::cout << "\ngaps\n";
    {
        const VolumeDecode decode = volumeDecodeFor(VolumePrecision::Half, 0.0f, 1.0f);
        const float values[4] = {0.0f, kVolumeMissingValue, std::numeric_limits<float>::quiet_NaN(), 1.0f};
        const auto bytes = encodeSamples(4, VolumePrecision::Half, decode, [&](const size_t i) { return values[i]; });
        const float t[4] = {texel(bytes, VolumePrecision::Half, 0), texel(bytes, VolumePrecision::Half, 1),
            texel(bytes, VolumePrecision::Half, 2), texel(bytes, VolumePrecision::Half, 3)};
        check(t[0] >= decode.missingBelow && t[3] >= decode.missingBelow && t[1] < decode.missingBelow && t[2] < decode.missingBelow,
            "missing and not-a-number samples read as gaps, the lowest data does not");
        check(t[3] * 255.0f / 256.0f + t[1] / 256.0f < decode.missingBelow, "and so does a sample filtered a 256th towards one");
    }

    std::cout << "\nwhat is used\n";
    {
        using P = VolumePrecision;
        const VolumeFormatSupport all{true, true}, none{};
        check(usablePrecision(P::Normalized16, false, all) == P::Normalized16 && usablePrecision(P::Normalized16, false, {true, false}) == P::Half &&
                  usablePrecision(P::Normalized16, false, none) == P::Full && usablePrecision(P::Half, false, none) == P::Full &&
                  usablePrecision(P::Normalized8, false, none) == P::Normalized8,
            "a format the device lacks gives way to the next that holds as much");
        check(usablePrecision(P::Normalized8, true, all) == P::Half && usablePrecision(P::Normalized16, true, all) == P::Half &&
                  usablePrecision(P::Normalized8, true, none) == P::Full,
            "integers hold no gaps");
        Volume3D v;
        v.resize({3, 3, 3});
        const bool before = hasGaps(v);
        v.data[4] = std::numeric_limits<float>::infinity();
        check(!before && hasGaps(v), "a sample that is not finite is a gap");
    }
    return finish("volume-encoding");
}
