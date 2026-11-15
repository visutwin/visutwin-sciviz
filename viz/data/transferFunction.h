//
// Transfer function system for mapping scalar values to RGBA colors.
//
// Inspired by Inviwo's TFPrimitive / TFPrimitiveSet architecture, but
// simplified to a single header with no UI, no serialization, and no
// observer pattern.  Focuses on:
//   - Ordered color/opacity stops with linear interpolation
//   - Presets (viridis, plasma, inferno, coolwarm, rainbow, heat, etc.)
//   - GPU-side lookup via 1D texture (see transferFunctionTexture.h)
//   - Backward compatibility with the legacy TransferFunction function pointer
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
    /// A single color/opacity stop in a transfer function.
    struct TFStop
    {
        float position;   ///< Parameter value in [0, 1]
        Vec4f color;      ///< RGBA color at this stop (each channel in [0, 1])
    };

    /// 1D transfer function: maps a normalized scalar [0,1] to an RGBA color.
    ///
    /// Internally stored as a sorted array of TFStop values.  Sampling at
    /// any parameter t linearly interpolates between the two nearest stops.
    /// Values outside [0,1] are clamped.
    ///
    /// Usage:
    ///   TransferFunction1D tf;
    ///   tf.addStop(0.0f, {0, 0, 1, 1});  // blue at 0
    ///   tf.addStop(1.0f, {1, 0, 0, 1});  // red  at 1
    ///   Vec4f color = tf.sample(0.5f);    // purple
    ///
    class TransferFunction1D
    {
    public:
        TransferFunction1D() = default;

        /// Construct from a list of stops (will be sorted by position).
        explicit TransferFunction1D(std::vector<TFStop> stops, std::string name = {})
            : _stops(std::move(stops))
            , _name(std::move(name))
        {
            sortStops();
        }

        /// Construct from a legacy function pointer (sampled into N stops).
        /// This allows backward compatibility with the existing
        /// `Vec4f(*)(float t)` transfer function type.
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

        // ── stops management ──────────────────────────────────────────────

        /// Add a color/opacity stop.  Stops are kept sorted by position.
        void addStop(float position, const Vec4f& color)
        {
            _stops.push_back({std::clamp(position, 0.0f, 1.0f), color});
            sortStops();
        }

        /// Clear all stops.
        void clear() { _stops.clear(); }

        /// Number of stops.
        [[nodiscard]] size_t stopCount() const { return _stops.size(); }

        /// Access stops (read-only).
        [[nodiscard]] const std::vector<TFStop>& stops() const { return _stops; }

        // ── sampling ──────────────────────────────────────────────────────

        /// Sample the transfer function at parameter t ∈ [0, 1].
        /// Returns linearly interpolated RGBA between the two nearest stops.
        [[nodiscard]] Vec4f sample(float t) const
        {
            if (_stops.empty()) {
                return {1.0f, 1.0f, 1.0f, 1.0f};
            }

            t = std::clamp(t, 0.0f, 1.0f);

            // Before first stop
            if (t <= _stops.front().position) {
                return _stops.front().color;
            }
            // After last stop
            if (t >= _stops.back().position) {
                return _stops.back().color;
            }

            // Binary search for the interval containing t
            // Find first stop with position > t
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

        /// Sample the transfer function as a function object.
        /// Allows `tf(0.5f)` syntax alongside `tf.sample(0.5f)`.
        Vec4f operator()(float t) const { return sample(t); }

        // ── lookup table generation ───────────────────────────────────────

        /// Pre-sample the transfer function into a uniform lookup table.
        /// Each entry is Vec4f (RGBA).  Suitable for GPU 1D texture upload.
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

        /// Pre-sample into a flat float array [R,G,B,A, R,G,B,A, ...].
        /// Suitable for direct upload to a RGBA32F or RGBA8 texture.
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

        // ── metadata ──────────────────────────────────────────────────────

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

    /// One stop of an opacity function: the opacity (0 to 1) at a position.
    struct OpacityStop
    {
        float position;
        float opacity;
    };

    /// An opacity as a function of one number (a data value, a gradient magnitude): stops, linear
    /// between them, the first and the last held beyond. What a volume rendering's opacity is
    /// taken from when it is given apart from the colours, and what gradient opacity scales a
    /// sample by. With no stops it is 1 everywhere.
    class OpacityFunction1D
    {
    public:
        OpacityFunction1D() = default;

        /// From stops in any order; those whose position is not finite are dropped.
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
