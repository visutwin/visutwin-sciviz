// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Axis ticks at "nice" round numbers (1, 2 or 5 x 10^n) with labels; very large or small values
// share a power of 1000 moved into the caption, e.g. "pressure (x10^3 Pa)".
// Step choice after Heckbert, "nice numbers" (Graphics Gems, 1990); exponent scaling after Inviwo.
//
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace vis
{
    struct AxisTick
    {
        double value = 0.0;
        float position = 0.0f;  ///< Fraction of the range: 0 at lo, 1 at hi.
        std::string label;      ///< value / 10^exponent.
    };

    struct AxisScale
    {
        std::vector<AxisTick> ticks;
        double step = 0.0;      ///< Between two ticks; 0 when there is one tick or none.
        int exponent = 0;       ///< The labels are values over 10^exponent (a multiple of 3, or 0).
        int decimals = 0;       ///< Digits after the point in every label.
    };

    namespace detail_axisTicks
    {
        /// The round number nearest x among 1, 2, 5 and 10 times its power of ten.
        inline double niceNumber(const double x)
        {
            const double power = std::pow(10.0, std::floor(std::log10(x)));
            const double fraction = x / power;
            const double nice = fraction < 1.5 ? 1.0 : fraction < 3.0 ? 2.0 : fraction < 7.0 ? 5.0 : 10.0;
            return nice * power;
        }

        inline std::string format(const double value, const int decimals)
        {
            char text[64];
            std::snprintf(text, sizeof(text), "%.*f", decimals, value);
            std::string label = text;
            // "-0.00" says nothing "0.00" does not.
            if (label.find_first_not_of("-0.") == std::string::npos && !label.empty() && label[0] == '-') {
                label.erase(0, 1);
            }
            return label;
        }
    }

    /// About `targetCount` round-number ticks from `lo` to `hi` (a descending axis is fine).
    /// A single-value range gets one tick; a non-finite one gets none.
    [[nodiscard]] inline AxisScale niceTicks(const double lo, const double hi, const int targetCount = 5)
    {
        using namespace detail_axisTicks;
        AxisScale scale;
        if (!std::isfinite(lo) || !std::isfinite(hi)) {
            return scale;
        }
        const double low = std::min(lo, hi), high = std::max(lo, hi);
        const double largest = std::max(std::abs(low), std::abs(high));

        // Beyond 4 integer digits or 2 leading fractional zeros, factor out a power of 1000.
        if (largest >= 1.0e4 || (largest > 0.0 && largest < 1.0e-2)) {
            scale.exponent = 3 * static_cast<int>(std::floor(std::log10(largest) / 3.0 + 1.0e-9));
        }
        const double unit = std::pow(10.0, scale.exponent);

        if (!(high > low)) {
            scale.ticks.push_back({low, 0.0f, format(low / unit, 0)});
            return scale;
        }

        const int count = std::clamp(targetCount, 2, 50);
        const double divisor = static_cast<double>(count - 1);
        const bool wide = !std::isfinite(high - low);   // overflows: divide before subtracting
        scale.step = niceNumber(wide ? high / divisor - low / divisor : (high - low) / divisor);
        // Ticks are whole multiples of the step (no accumulated error); slack keeps round ends.
        const double slack = 1.0e-9 * (wide ? high / scale.step - low / scale.step : (high - low) / scale.step);
        const double firstIndex = std::ceil(low / scale.step - slack);
        const double lastIndex = std::floor(high / scale.step + slack);
        // A step lost to underflow, or indices past exact integers: one tick, as a single value.
        constexpr double exact = 9.0e15;
        if (!(scale.step > 0.0) || !std::isfinite(scale.step) || !(std::abs(firstIndex) <= exact) ||
            !(std::abs(lastIndex) <= exact) || !(lastIndex - firstIndex <= 1000.0)) {
            scale.step = 0.0;
            scale.ticks.push_back({low, lo <= hi ? 0.0f : 1.0f, format(low / unit, 0)});
            return scale;
        }
        const auto first = static_cast<long long>(firstIndex);
        const auto last = static_cast<long long>(lastIndex);
        scale.decimals = std::max(0, -static_cast<int>(std::floor(std::log10(scale.step / unit) + 1.0e-9)));
        for (long long i = first; i <= last; ++i) {
            const double value = static_cast<double>(i) * scale.step;
            const double position = wide ? (value / 2 - lo / 2) / (hi / 2 - lo / 2) : (value - lo) / (hi - lo);
            scale.ticks.push_back({value, static_cast<float>(std::clamp(position, 0.0, 1.0)),
                format(value / unit, scale.decimals)});
        }
        return scale;
    }

    /// Axis title: quantity, then "(x10^e unit)" for whichever parts exist, e.g. "pressure (x10^3 Pa)".
    [[nodiscard]] inline std::string axisCaption(const std::string_view quantity, const std::string_view unit,
                                                 const int exponent = 0)
    {
        std::string inside;
        if (exponent != 0) {
            inside = "x10^" + std::to_string(exponent);
        }
        if (!unit.empty()) {
            if (!inside.empty()) inside += ' ';
            inside += unit;
        }
        std::string caption(quantity);
        if (!inside.empty()) {
            if (!caption.empty()) caption += ' ';
            caption += '(' + inside + ')';
        }
        return caption;
    }
}
