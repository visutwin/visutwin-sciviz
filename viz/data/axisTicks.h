// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Where an axis is ticked and what the ticks say: for a colour legend, a plot axis, the edges of
// a volume's box. Given the range an axis covers, the ticks are the round numbers in it (1, 2 or
// 5 times a power of ten apart, about as many as asked for), each with its label; the range
// itself is left as it is, so the ticks need not sit on its ends.
//
// Numbers too large or too small to read as they are share a power of a thousand, which goes
// into the caption once instead of into every label: 0 to 250000 Pa is ticked 0, 50, ... 250
// under "pressure (x10^3 Pa)".
//
// The step is Heckbert's "nice numbers" (Graphics Gems, 1990); taking a common exponent out of
// the labels and into the caption follows Inviwo's axis label scaling. No code of either is
// included.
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
        double value = 0.0;     ///< Where it is, in the axis's own numbers.
        float position = 0.0f;  ///< The same as a fraction of the range: 0 at its start, 1 at its end.
        std::string label;      ///< The value over ten to the scale's exponent.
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

    /// The ticks of an axis from `lo` to `hi`: round numbers, about `targetCount` of them. An
    /// axis running downward (hi below lo) is ticked the same, its positions counted from `lo`.
    /// A range of one value has that value as its one tick; one that is not finite has none.
    [[nodiscard]] inline AxisScale niceTicks(const double lo, const double hi, const int targetCount = 5)
    {
        using namespace detail_axisTicks;
        AxisScale scale;
        if (!std::isfinite(lo) || !std::isfinite(hi)) {
            return scale;
        }
        const double low = std::min(lo, hi), high = std::max(lo, hi);
        const double largest = std::max(std::abs(low), std::abs(high));

        // Past four digits before the point, or more than two zeros after it, a power of a
        // thousand comes out of the labels.
        if (largest >= 1.0e4 || (largest > 0.0 && largest < 1.0e-2)) {
            scale.exponent = 3 * static_cast<int>(std::floor(std::log10(largest) / 3.0 + 1.0e-9));
        }
        const double unit = std::pow(10.0, scale.exponent);

        if (!(high > low)) {
            scale.ticks.push_back({low, 0.0f, format(low / unit, 0)});
            return scale;
        }

        const int count = std::clamp(targetCount, 2, 50);
        scale.step = niceNumber((high - low) / static_cast<double>(count - 1));
        // The ticks are whole multiples of the step, counted so that no error builds up along
        // the axis; a hair of slack keeps an end that is itself a round number.
        const double slack = 1.0e-9 * (high - low) / scale.step;
        const auto first = static_cast<long long>(std::ceil(low / scale.step - slack));
        const auto last = static_cast<long long>(std::floor(high / scale.step + slack));
        scale.decimals = std::max(0, -static_cast<int>(std::floor(std::log10(scale.step / unit) + 1.0e-9)));
        for (long long i = first; i <= last; ++i) {
            const double value = static_cast<double>(i) * scale.step;
            scale.ticks.push_back({value, static_cast<float>(std::clamp((value - lo) / (hi - lo), 0.0, 1.0)),
                format(value / unit, scale.decimals)});
        }
        return scale;
    }

    /// What an axis is titled: the quantity, then in brackets the exponent taken out of the
    /// labels and the unit, whichever of the three there are. "temperature (K)",
    /// "pressure (x10^3 Pa)", "(x10^-3)", "density".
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
