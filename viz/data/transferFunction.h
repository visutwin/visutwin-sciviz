// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// 1D transfer functions (scalar -> RGBA via linearly interpolated stops) and opacity functions.
// Loosely after Inviwo's TFPrimitiveSet, without UI, serialization or observers.
//

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "../types/vectorTypes.h"

namespace vis
{
    struct TFStop
    {
        float position;   ///< In [0, 1].
        Vec4f color;      ///< RGBA, each channel in [0, 1].
    };

    /// Maps t in [0, 1] (clamped) to RGBA by linear interpolation between sorted stops.
    ///
    ///   TransferFunction1D tf;
    ///   tf.addStop(0.0f, {0, 0, 1, 1});
    ///   tf.addStop(1.0f, {1, 0, 0, 1});
    ///   Vec4f color = tf.sample(0.5f);
    class TransferFunction1D
    {
    public:
        TransferFunction1D() = default;

        /// Stops are sorted by position.
        explicit TransferFunction1D(std::vector<TFStop> stops, std::string name = {})
            : _stops(std::move(stops))
            , _name(std::move(name))
        {
            sortStops();
        }

        /// Samples a legacy `Vec4f(*)(float t)` transfer function into `numStops` stops.
        explicit TransferFunction1D(Vec4f(*legacyFn)(float), int numStops = 256,
                                    std::string name = {})
            : _name(std::move(name))
        {
            assert(legacyFn);
            _stops.reserve(static_cast<size_t>(numStops));
            for (int i = 0; i < numStops; ++i) {
                const float t = (numStops > 1)
                    ? static_cast<float>(i) / static_cast<float>(numStops - 1)
                    : 0.5f;
                _stops.push_back({t, legacyFn(t)});
            }
        }

        /// Position is clamped to [0, 1]; stops are kept sorted.
        void addStop(float position, const Vec4f& color)
        {
            _stops.push_back({std::clamp(position, 0.0f, 1.0f), color});
            sortStops();
        }

        void clear() { _stops.clear(); }

        [[nodiscard]] size_t stopCount() const { return _stops.size(); }

        [[nodiscard]] const std::vector<TFStop>& stops() const { return _stops; }

        /// White with no stops.
        [[nodiscard]] Vec4f sample(float t) const
        {
            if (_stops.empty()) {
                return {1.0f, 1.0f, 1.0f, 1.0f};
            }

            t = std::clamp(t, 0.0f, 1.0f);

            // Negated so NaN takes the first stop.
            if (!(t > _stops.front().position)) {
                return _stops.front().color;
            }
            if (t >= _stops.back().position) {
                return _stops.back().color;
            }

            auto it = std::upper_bound(
                _stops.begin(), _stops.end(), t,
                [](float val, const TFStop& stop) { return val < stop.position; });

            assert(it != _stops.begin() && it != _stops.end());

            const auto& high = *it;
            const auto& low  = *std::prev(it);

            const float span = high.position - low.position;
            const float frac = (span > 1.0e-8f) ? (t - low.position) / span : 0.0f;

            return lerpColor(low.color, high.color, frac);
        }

        Vec4f operator()(float t) const { return sample(t); }

        /// Uniform RGBA lookup table, e.g. for a 1D texture.
        [[nodiscard]] std::vector<Vec4f> generateLUT(int resolution = 256) const
        {
            assert(resolution > 0);
            std::vector<Vec4f> lut;
            lut.reserve(static_cast<size_t>(resolution));

            for (int i = 0; i < resolution; ++i) {
                const float t = (resolution > 1)
                    ? static_cast<float>(i) / static_cast<float>(resolution - 1)
                    : 0.5f;
                lut.push_back(sample(t));
            }
            return lut;
        }

        /// Flat [R,G,B,A, R,G,B,A, ...] lookup table for direct texture upload.
        [[nodiscard]] std::vector<float> generateLUTFlat(int resolution = 256) const
        {
            assert(resolution > 0);
            std::vector<float> flat;
            flat.reserve(static_cast<size_t>(resolution) * 4);

            for (int i = 0; i < resolution; ++i) {
                const float t = (resolution > 1)
                    ? static_cast<float>(i) / static_cast<float>(resolution - 1)
                    : 0.5f;
                const Vec4f c = sample(t);
                flat.push_back(c[0]);
                flat.push_back(c[1]);
                flat.push_back(c[2]);
                flat.push_back(c[3]);
            }
            return flat;
        }

        [[nodiscard]] const std::string& name() const { return _name; }
        void setName(const std::string& name) { _name = name; }

    private:
        void sortStops()
        {
            std::sort(_stops.begin(), _stops.end(),
                [](const TFStop& a, const TFStop& b) { return a.position < b.position; });
        }

        [[nodiscard]] static Vec4f lerpColor(const Vec4f& a, const Vec4f& b, float t)
        {
            return {
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
                a[3] + (b[3] - a[3]) * t
            };
        }

        std::vector<TFStop> _stops;
        std::string _name;
    };

    struct OpacityStop
    {
        float position;
        float opacity;
    };

    /// Opacity as a function of one value (data value or gradient magnitude): linear between stops,
    /// held constant beyond the ends, 1 everywhere with no stops.
    class OpacityFunction1D
    {
    public:
        OpacityFunction1D() = default;

        /// Any order; non-finite positions are dropped.
        explicit OpacityFunction1D(std::vector<OpacityStop> stops)
            : _stops(std::move(stops))
        {
            std::erase_if(_stops, [](const OpacityStop& stop) { return !std::isfinite(stop.position); });
            std::stable_sort(_stops.begin(), _stops.end(),
                [](const OpacityStop& a, const OpacityStop& b) { return a.position < b.position; });
        }

        [[nodiscard]] const std::vector<OpacityStop>& stops() const { return _stops; }
        [[nodiscard]] bool empty() const { return _stops.empty(); }

        [[nodiscard]] float sample(const float position) const
        {
            if (_stops.empty()) {
                return 1.0f;
            }
            if (!(position > _stops.front().position)) {
                return _stops.front().opacity;
            }
            if (position >= _stops.back().position) {
                return _stops.back().opacity;
            }
            const auto high = std::upper_bound(_stops.begin(), _stops.end(), position,
                [](const float value, const OpacityStop& stop) { return value < stop.position; });
            const auto low = std::prev(high);
            const float span = high->position - low->position;
            const float t = span > 0.0f ? (position - low->position) / span : 0.0f;
            return low->opacity + (high->opacity - low->opacity) * t;
        }

    private:
        std::vector<OpacityStop> _stops;
    };

}  // namespace vis
