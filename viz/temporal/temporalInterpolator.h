//
// Interpolation between cached timesteps (Nearest, Linear, C1 Catmull-Rom), for Volume3D and
// VectorField3D.
//

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>

#include "../volume.h"
#include "../types/vectorField3d.h"
#include "timestepCache.h"

namespace vis
{
    enum class TemporalInterpolation : uint8_t
    {
        Nearest,
        Linear,
        CatmullRom
    };

    template <typename T>
    class TemporalInterpolator
    {
    public:
        explicit TemporalInterpolator(
            TimestepCache<T>* cache,
            int totalTimesteps,
            double timestepDuration = 1.0)
            : cache_(cache)
            , totalTimesteps_(totalTimesteps)
            , dt_(timestepDuration)
        {
            assert(cache_);
            assert(totalTimesteps_ > 0);
        }

        void setMode(TemporalInterpolation mode) { mode_ = mode; }
        [[nodiscard]] TemporalInterpolation mode() const { return mode_; }

        /// t in timestep units (5.3 = 30% between steps 5 and 6).
        [[nodiscard]] std::shared_ptr<T> interpolate(double t) const
        {
            t = std::clamp(t, 0.0, static_cast<double>(totalTimesteps_ - 1));

            switch (mode_) {
                case TemporalInterpolation::Nearest:
                    return interpolateNearest(t);
                case TemporalInterpolation::Linear:
                    return interpolateLinear(t);
                case TemporalInterpolation::CatmullRom:
                    return interpolateCatmullRom(t);
            }
            return interpolateLinear(t);
        }

        [[nodiscard]] std::pair<int, int> bracketingIndices(double t) const
        {
            const int lo = std::clamp(static_cast<int>(std::floor(t)), 0, totalTimesteps_ - 1);
            const int hi = std::clamp(lo + 1, 0, totalTimesteps_ - 1);
            return {lo, hi};
        }

    private:
        [[nodiscard]] std::shared_ptr<T> interpolateNearest(double t) const
        {
            const int idx = std::clamp(static_cast<int>(std::round(t)), 0, totalTimesteps_ - 1);
            return cache_->getTimestep(idx);
        }

        [[nodiscard]] std::shared_ptr<T> interpolateLinear(double t) const
        {
            const auto [lo, hi] = bracketingIndices(t);
            const float alpha = static_cast<float>(t - std::floor(t));

            if (lo == hi || alpha < 1.0e-6f) {
                return cache_->getTimestep(lo);
            }

            auto dataA = cache_->getTimestep(lo);
            auto dataB = cache_->getTimestep(hi);

            if (!dataA) return dataB;
            if (!dataB) return dataA;
            // Grids that differ cannot be blended: the nearer one.
            if (!sameGrid(*dataA, *dataB)) return alpha < 0.5f ? dataA : dataB;

            return blendLinear(*dataA, *dataB, alpha);
        }

        [[nodiscard]] std::shared_ptr<T> interpolateCatmullRom(double t) const
        {
            const int i1 = std::clamp(static_cast<int>(std::floor(t)), 0, totalTimesteps_ - 1);
            const int i2 = std::clamp(i1 + 1, 0, totalTimesteps_ - 1);
            const int i0 = std::clamp(i1 - 1, 0, totalTimesteps_ - 1);
            const int i3 = std::clamp(i2 + 1, 0, totalTimesteps_ - 1);

            // Needs 4 distinct timesteps, else linear
            if (i0 == i1 || i2 == i3) {
                return interpolateLinear(t);
            }

            auto d0 = cache_->getTimestep(i0);
            auto d1 = cache_->getTimestep(i1);
            auto d2 = cache_->getTimestep(i2);
            auto d3 = cache_->getTimestep(i3);

            if (!d0 || !d1 || !d2 || !d3) {
                return interpolateLinear(t);
            }
            if (!sameGrid(*d1, *d0) || !sameGrid(*d1, *d2) || !sameGrid(*d1, *d3)) {
                return interpolateLinear(t);
            }

            const float a = static_cast<float>(t - std::floor(t));
            return blendCatmullRom(*d0, *d1, *d2, *d3, a);
        }

        /// Both valid and of the same dimensions, so one's sample count holds for the other.
        [[nodiscard]] static bool sameGrid(const T& a, const T& b)
        {
            return a.valid() && b.valid() &&
                   a.dims[0] == b.dims[0] && a.dims[1] == b.dims[1] && a.dims[2] == b.dims[2];
        }

        static std::shared_ptr<Volume3D> blendLinear(
            const Volume3D& a, const Volume3D& b, float alpha)
        {
            assert(a.dims[0] == b.dims[0] && a.dims[1] == b.dims[1] && a.dims[2] == b.dims[2]);

            auto result = std::make_shared<Volume3D>();
            result->dims = a.dims;
            result->spacing = a.spacing;
            result->domain = a.domain;
            result->data.resize(a.data.size());

            const float oneMinusAlpha = 1.0f - alpha;
            const size_t count = a.data.size();

            for (size_t i = 0; i < count; ++i) {
                result->data[i] = oneMinusAlpha * a.data[i] + alpha * b.data[i];
            }

            result->touch();
            return result;
        }

        static std::shared_ptr<VectorField3D> blendLinear(
            const VectorField3D& a, const VectorField3D& b, float alpha)
        {
            assert(a.dims[0] == b.dims[0] && a.dims[1] == b.dims[1] && a.dims[2] == b.dims[2]);

            auto result = std::make_shared<VectorField3D>();
            result->dims = a.dims;
            result->domain = a.domain;
            result->resize(a.dims);

            const float oneMinusAlpha = 1.0f - alpha;
            const size_t count = a.values.size();

            for (size_t i = 0; i < count; ++i) {
                result->values[i] = {
                    oneMinusAlpha * a.values[i][0] + alpha * b.values[i][0],
                    oneMinusAlpha * a.values[i][1] + alpha * b.values[i][1],
                    oneMinusAlpha * a.values[i][2] + alpha * b.values[i][2]
                };
            }

            ++result->version;
            return result;
        }

        static std::shared_ptr<Volume3D> blendCatmullRom(
            const Volume3D& d0, const Volume3D& d1,
            const Volume3D& d2, const Volume3D& d3, float a)
        {
            auto result = std::make_shared<Volume3D>();
            result->dims = d1.dims;
            result->spacing = d1.spacing;
            result->domain = d1.domain;
            result->data.resize(d1.data.size());

            // Catmull-Rom weights
            const float a2 = a * a;
            const float a3 = a2 * a;
            const float w0 = 0.5f * (-a + 2.0f * a2 - a3);
            const float w1 = 0.5f * (2.0f - 5.0f * a2 + 3.0f * a3);
            const float w2 = 0.5f * (a + 4.0f * a2 - 3.0f * a3);
            const float w3 = 0.5f * (-a2 + a3);

            const size_t count = d1.data.size();
            for (size_t i = 0; i < count; ++i) {
                result->data[i] = w0 * d0.data[i] + w1 * d1.data[i] +
                                  w2 * d2.data[i] + w3 * d3.data[i];
            }

            result->touch();
            return result;
        }

        static std::shared_ptr<VectorField3D> blendCatmullRom(
            const VectorField3D& d0, const VectorField3D& d1,
            const VectorField3D& d2, const VectorField3D& d3, float a)
        {
            auto result = std::make_shared<VectorField3D>();
            result->dims = d1.dims;
            result->domain = d1.domain;
            result->resize(d1.dims);

            const float a2 = a * a;
            const float a3 = a2 * a;
            const float w0 = 0.5f * (-a + 2.0f * a2 - a3);
            const float w1 = 0.5f * (2.0f - 5.0f * a2 + 3.0f * a3);
            const float w2 = 0.5f * (a + 4.0f * a2 - 3.0f * a3);
            const float w3 = 0.5f * (-a2 + a3);

            const size_t count = d1.values.size();
            for (size_t i = 0; i < count; ++i) {
                for (int c = 0; c < 3; ++c) {
                    result->values[i][c] = w0 * d0.values[i][c] + w1 * d1.values[i][c] +
                                           w2 * d2.values[i][c] + w3 * d3.values[i][c];
                }
            }

            ++result->version;
            return result;
        }

        TimestepCache<T>* cache_;
        int totalTimesteps_;
        double dt_;
        TemporalInterpolation mode_ = TemporalInterpolation::Linear;
    };

} // namespace vis
