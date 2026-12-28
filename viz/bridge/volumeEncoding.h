// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// A volume's samples as texels smaller than a float. The volume's range is laid across the range a
// format holds, and the shaders undo it (VolumeDecode), so data of any magnitude fits.
//
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#include "../algorithms/parallel.h"
#include "../volume.h"

namespace vis
{
    /// The texels a volume is drawn from. The volume itself keeps its floats.
    enum class VolumePrecision
    {
        Full = 0,           ///< 32-bit float: the samples as they are.
        Half = 1,           ///< 16-bit float: within 1/4096 of the range.
        Normalized16 = 2,   ///< 16-bit integer: within 1/131070 of the range.
        Normalized8 = 3     ///< 8-bit integer: within 1/510 of the range.
    };

    /// What missing samples read as in the shaders: far below any data, so a shader can tell them
    /// (and samples filtered against them) apart. Real data below -1e30 would read as missing.
    inline constexpr float kVolumeMissingValue = -3.0e38f;

    /// value = texel * scale + offset; a texel below `missingBelow` is, or touches, a missing sample.
    struct VolumeDecode
    {
        float scale = 1.0f;
        float offset = 0.0f;
        float missingBelow = -1.0e30f;
    };

    [[nodiscard]] constexpr size_t bytesPerSample(const VolumePrecision precision)
    {
        return precision == VolumePrecision::Full ? 4 : (precision == VolumePrecision::Normalized8 ? 1 : 2);
    }

    /// Which of the smaller formats a device has; float and R8 always.
    struct VolumeFormatSupport
    {
        bool half = false;
        bool normalized16 = false;
    };

    /// The nearest to `wanted` the device has that can hold the volume: an integer texel has no
    /// room for a missing sample a filter could not blur into data, so those become half floats.
    [[nodiscard]] inline VolumePrecision usablePrecision(VolumePrecision wanted, const bool hasGaps, const VolumeFormatSupport& has)
    {
        if (wanted == VolumePrecision::Normalized16 && (hasGaps || !has.normalized16)) wanted = VolumePrecision::Half;
        if (wanted == VolumePrecision::Normalized8 && hasGaps) wanted = VolumePrecision::Half;
        if (wanted == VolumePrecision::Half && !has.half) wanted = VolumePrecision::Full;
        return wanted;
    }

    /// Nearest half float, ties to even; beyond its range, infinity.
    [[nodiscard]] inline uint16_t halfFromFloat(const float value)
    {
        const uint32_t bits = std::bit_cast<uint32_t>(value);
        const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
        const uint32_t magnitude = bits & 0x7FFFFFFFu;
        if (magnitude >= 0x47800000u) {     // 65536 and up, infinity, NaN
            return static_cast<uint16_t>(sign | (magnitude > 0x7F800000u ? 0x7E00u : 0x7C00u));
        }
        if (magnitude < 0x38800000u) {      // below 2^-14: units of 2^-24
            const float units = std::bit_cast<float>(magnitude) * 16777216.0f;
            return static_cast<uint16_t>(sign | static_cast<uint32_t>(std::nearbyint(units)));
        }
        uint32_t half = (magnitude - 0x38000000u) >> 13;
        const uint32_t rest = magnitude & 0x1FFFu;
        half += rest > 0x1000u || (rest == 0x1000u && (half & 1u)) ? 1u : 0u;
        return static_cast<uint16_t>(sign | half);
    }

    [[nodiscard]] inline float floatFromHalf(const uint16_t half)
    {
        const float sign = half & 0x8000u ? -1.0f : 1.0f;
        const uint32_t exponent = (half >> 10) & 0x1Fu;
        const uint32_t fraction = half & 0x3FFu;
        if (exponent == 0) return sign * std::ldexp(static_cast<float>(fraction), -24);
        if (exponent == 31) return std::bit_cast<float>((half & 0x8000u ? 0xFF800000u : 0x7F800000u) | (fraction << 13));
        return sign * std::ldexp(static_cast<float>(fraction | 0x400u), static_cast<int>(exponent) - 25);
    }

    namespace detail_volumeEncoding
    {
        // Data fills [-2^-8, 2^-8] of the half floats and a gap is their lowest value: a filter that
        // gives the gap a 2^-23rd still lands below the data.
        inline constexpr float kHalfReach = 1.0f / 256.0f;
        inline constexpr uint16_t kHalfLowest = 0xFBFFu;   // -65504
    }

    /// Lays [min, max] across the format's range.
    [[nodiscard]] inline VolumeDecode volumeDecodeFor(const VolumePrecision precision, const float min, const float max)
    {
        using namespace detail_volumeEncoding;
        if (precision == VolumePrecision::Full) {
            return {};
        }
        // Halved first: the span of a range as wide as float itself would overflow.
        const float halfSpan = max > min ? max * 0.5f - min * 0.5f : 0.0f;
        if (precision == VolumePrecision::Half) {
            return {halfSpan / kHalfReach, min * 0.5f + max * 0.5f, -1.5f * kHalfReach};
        }
        return {std::min(halfSpan, 0.5f * 3.4e38f) * 2.0f, min, -1.0f};
    }

    /// The samples `at(i)` for i < count as texels. Missing (kVolumeMissingValue) and non-finite
    /// ones become gaps in half floats.
    template <class At>
    [[nodiscard]] std::vector<uint8_t> encodeSamples(const size_t count, const VolumePrecision precision, const VolumeDecode& decode,
        const At& at)
    {
        using namespace detail_volumeEncoding;
        std::vector<uint8_t> bytes(count * bytesPerSample(precision));
        const float inverse = decode.scale > 0.0f ? 1.0f / decode.scale : 0.0f;
        constexpr size_t kBlock = size_t{1} << 16;
        const auto each = [&](const auto& write) {
            parallelFor((count + kBlock - 1) / kBlock, [&](const size_t block) {
                for (size_t i = block * kBlock; i < std::min(count, (block + 1) * kBlock); ++i) write(i);
            }, 4);
        };
        const auto store = [&bytes]<class T>(const size_t i, const T texel) { std::memcpy(bytes.data() + i * sizeof(T), &texel, sizeof(T)); };
        switch (precision) {
            case VolumePrecision::Full:
                each([&](const size_t i) { store(i, static_cast<float>(at(i))); });
                break;
            case VolumePrecision::Half:
                each([&](const size_t i) {
                    const float value = at(i);
                    store(i, std::isfinite(value) && value > -1.0e30f
                        ? halfFromFloat(std::clamp((value - decode.offset) * inverse, -kHalfReach, kHalfReach)) : kHalfLowest);
                });
                break;
            case VolumePrecision::Normalized16:
                each([&](const size_t i) {
                    store(i, static_cast<uint16_t>(std::lround(std::clamp((at(i) - decode.offset) * inverse, 0.0f, 1.0f) * 65535.0f)));
                });
                break;
            case VolumePrecision::Normalized8:
                each([&](const size_t i) {
                    store(i, static_cast<uint8_t>(std::lround(std::clamp((at(i) - decode.offset) * inverse, 0.0f, 1.0f) * 255.0f)));
                });
                break;
        }
        return bytes;
    }

    /// Whether some samples have no value to encode: missing, or not finite.
    [[nodiscard]] inline bool hasGaps(const Volume3D& volume)
    {
        return volume.hasMissing() ||
               std::any_of(volume.data.begin(), volume.data.end(), [](const float v) { return !std::isfinite(v); });
    }
}
