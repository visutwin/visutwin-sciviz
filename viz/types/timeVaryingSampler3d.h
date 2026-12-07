//
// Time-varying 3D samplers v(x, t) for pathline tracing, from an analytic field, snapshot pairs,
// snapshot vectors or a TimestepCache. Interpolation is pointwise (trilinear in space, linear in
// time); full grids are never blended. One RK4 step can touch up to three timesteps.
//

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "../temporal/timeSeries.h"
#include "../volume.h"
#include "vectorField3d.h"
#include "vectorTypes.h"

namespace vis
{

    using TimeVaryingSampler3D = std::function<Vec3f(const Vec3f& pos, float time)>;

    [[nodiscard]] inline TimeVaryingSampler3D makeTimeVaryingSampler(
        const AnalyticVectorField3D& field,
        bool normalize = false)
    {
        auto fn       = field.sampleFn;
        auto userData = field.userData;

        return [fn, userData, normalize](const Vec3f& pos, float time) -> Vec3f {
            Vec3f v = fn(pos, time, userData);
            if (normalize) {
                const float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
                if (l > 0.0f) {
                    v[0] /= l;  v[1] /= l;  v[2] /= l;
                }
            }
            return v;
        };
    }

    /// Two snapshots at t0 and t1, linear in time.
    [[nodiscard]] inline TimeVaryingSampler3D makeTimeVaryingSampler(
        std::shared_ptr<const VectorField3D> fieldA, float tA,
        std::shared_ptr<const VectorField3D> fieldB, float tB,
        bool normalize = false)
    {
        assert(fieldA && fieldB);
        assert(std::abs(tB - tA) > 1.0e-12f);

        return [fieldA, fieldB, tA, tB, normalize](const Vec3f& pos, float time) -> Vec3f {
            const float alpha = std::clamp(
                (time - tA) / (tB - tA), 0.0f, 1.0f);

            const Vec3f vA = fieldA->sampleTrilinear(pos);
            const Vec3f vB = fieldB->sampleTrilinear(pos);

            Vec3f v = {
                vA[0] + (vB[0] - vA[0]) * alpha,
                vA[1] + (vB[1] - vA[1]) * alpha,
                vA[2] + (vB[2] - vA[2]) * alpha
            };

            if (normalize) {
                const float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
                if (l > 0.0f) {
                    v[0] /= l;  v[1] /= l;  v[2] /= l;
                }
            }
            return v;
        };
    }

    /// Backed by a TimestepCache; a sample is zero when neither bracketing timestep is loaded.
    template <typename CacheT>
    [[nodiscard]] TimeVaryingSampler3D makeTimeVaryingSamplerFromCache(
        CacheT* cache,
        int totalTimesteps,
        float timestepDuration = 1.0f,
        bool normalize = false)
    {
        assert(cache);
        assert(totalTimesteps > 0);
        assert(timestepDuration > 0.0f);

        return [cache, totalTimesteps, timestepDuration, normalize](
                   const Vec3f& pos, float time) -> Vec3f {

            const float tUnits = time / timestepDuration;
            const float maxT   = static_cast<float>(totalTimesteps - 1);
            const float clamped = std::isnan(tUnits) ? 0.0f : std::clamp(tUnits, 0.0f, maxT);

            const int i0 = std::clamp(static_cast<int>(std::floor(clamped)), 0, totalTimesteps - 1);
            const int i1 = std::clamp(i0 + 1, 0, totalTimesteps - 1);
            const float alpha = clamped - static_cast<float>(i0);

            auto snap0 = cache->getTimestep(i0);
            auto snap1 = (i0 != i1) ? cache->getTimestep(i1) : snap0;

            if (!snap0 && !snap1) {
                return {0.0f, 0.0f, 0.0f};
            }

            if (!snap0) snap0 = snap1;
            if (!snap1) snap1 = snap0;

            const Vec3f v0 = snap0->sampleTrilinear(pos);
            const Vec3f v1 = snap1->sampleTrilinear(pos);

            Vec3f v = {
                v0[0] + (v1[0] - v0[0]) * alpha,
                v0[1] + (v1[1] - v0[1]) * alpha,
                v0[2] + (v1[2] - v0[2]) * alpha
            };

            if (normalize) {
                const float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
                if (l > 0.0f) {
                    v[0] /= l;  v[1] /= l;  v[2] /= l;
                }
            }
            return v;
        };
    }

    /// Pre-loaded snapshots; timestep i is at time i * timestepDuration.
    [[nodiscard]] inline TimeVaryingSampler3D makeTimeVaryingSampler(
        const std::vector<std::shared_ptr<const VectorField3D>>& snapshots,
        float timestepDuration = 1.0f,
        bool normalize = false)
    {
        assert(!snapshots.empty());
        assert(timestepDuration > 0.0f);

        return [snapshots, timestepDuration, normalize](
                   const Vec3f& pos, float time) -> Vec3f {

            const float tUnits = time / timestepDuration;
            const float maxT   = static_cast<float>(snapshots.size() - 1);
            const float clamped = std::isnan(tUnits) ? 0.0f : std::clamp(tUnits, 0.0f, maxT);

            const int i0 = std::clamp(static_cast<int>(std::floor(clamped)), 0,
                                      static_cast<int>(snapshots.size()) - 1);
            const int i1 = std::min(i0 + 1, static_cast<int>(snapshots.size()) - 1);
            const float alpha = clamped - static_cast<float>(i0);

            if (!snapshots[i0]) {
                return {0.0f, 0.0f, 0.0f};
            }

            const Vec3f v0 = snapshots[i0]->sampleTrilinear(pos);

            if (i0 == i1 || alpha < 1.0e-6f || !snapshots[i1]) {
                Vec3f v = v0;
                if (normalize) {
                    const float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
                    if (l > 0.0f) { v[0] /= l;  v[1] /= l;  v[2] /= l; }
                }
                return v;
            }

            const Vec3f v1 = snapshots[i1]->sampleTrilinear(pos);

            Vec3f v = {
                v0[0] + (v1[0] - v0[0]) * alpha,
                v0[1] + (v1[1] - v0[1]) * alpha,
                v0[2] + (v1[2] - v0[2]) * alpha
            };

            if (normalize) {
                const float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
                if (l > 0.0f) { v[0] /= l;  v[1] /= l;  v[2] /= l; }
            }
            return v;
        };
    }

    // Scalar samplers: same scheme; missing samples are skipped as in Volume3D::sampleTrilinear.

    using TimeVaryingScalarSampler3D = std::function<float(const Vec3f& pos, float time)>;

    /// A steady field: the same volume at every time.
    [[nodiscard]] inline TimeVaryingScalarSampler3D makeTimeVaryingScalarSampler(
        std::shared_ptr<const Volume3D> volume)
    {
        assert(volume);
        return [volume](const Vec3f& pos, float) { return volume->sampleTrilinear(pos); };
    }

    /// Two snapshots at tA and tB, linear between, held beyond.
    [[nodiscard]] inline TimeVaryingScalarSampler3D makeTimeVaryingScalarSampler(
        std::shared_ptr<const Volume3D> volumeA, const float tA,
        std::shared_ptr<const Volume3D> volumeB, const float tB)
    {
        assert(volumeA && volumeB);
        assert(std::abs(tB - tA) > 1.0e-12f);
        return [volumeA, volumeB, tA, tB](const Vec3f& pos, const float time) {
            const float alpha = std::clamp((time - tA) / (tB - tA), 0.0f, 1.0f);
            const float a = volumeA->sampleTrilinear(pos);
            const float b = volumeB->sampleTrilinear(pos);
            return a + (b - a) * alpha;
        };
    }

    /// Backed by a TimestepCache<Volume3D> (timestep i at i * timestepDuration). An unloaded timestep
    /// falls back to its neighbour; with neither loaded the sample is 0.
    template <typename CacheT>
    [[nodiscard]] TimeVaryingScalarSampler3D makeTimeVaryingScalarSamplerFromCache(
        CacheT* cache, const int totalTimesteps, const float timestepDuration = 1.0f)
    {
        assert(cache);
        assert(totalTimesteps > 0);
        assert(timestepDuration > 0.0f);
        return [cache, totalTimesteps, timestepDuration](const Vec3f& pos, const float time) -> float {
            const float t = std::isnan(time) ? 0.0f
                : std::clamp(time / timestepDuration, 0.0f, static_cast<float>(totalTimesteps - 1));
            const int i0 = std::clamp(static_cast<int>(std::floor(t)), 0, totalTimesteps - 1);
            const int i1 = std::min(i0 + 1, totalTimesteps - 1);
            const float alpha = t - static_cast<float>(i0);
            auto snap0 = cache->getTimestep(i0);
            auto snap1 = i1 != i0 ? cache->getTimestep(i1) : snap0;
            if (!snap0 && !snap1) {
                return 0.0f;
            }
            if (!snap0) snap0 = snap1;
            if (!snap1) snap1 = snap0;
            const float a = snap0->sampleTrilinear(pos);
            const float b = snap1->sampleTrilinear(pos);
            return a + (b - a) * alpha;
        };
    }

    // Over the frames of a TimeSeries (taken once: frames appended later are not seen), at their
    // own times: linear between two frames, held before the first and after the last.

    /// Zero with no frames.
    [[nodiscard]] inline TimeVaryingSampler3D makeTimeVaryingSampler(std::vector<TimeSeries<VectorField3D>::Frame> frames)
    {
        return [frames = std::move(frames)](const Vec3f& pos, const float time) -> Vec3f {
            if (frames.empty()) {
                return {0.0f, 0.0f, 0.0f};
            }
            const auto b = TimeSeries<VectorField3D>::bracket(frames, static_cast<double>(time));
            const Vec3f lower = frames[b.lower].data->sampleTrilinear(pos);
            if (b.upper == b.lower) {
                return lower;
            }
            const Vec3f upper = frames[b.upper].data->sampleTrilinear(pos);
            return {lower[0] + (upper[0] - lower[0]) * b.alpha, lower[1] + (upper[1] - lower[1]) * b.alpha,
                lower[2] + (upper[2] - lower[2]) * b.alpha};
        };
    }

    /// Zero with no frames.
    [[nodiscard]] inline TimeVaryingScalarSampler3D makeTimeVaryingScalarSampler(std::vector<TimeSeries<Volume3D>::Frame> frames)
    {
        return [frames = std::move(frames)](const Vec3f& pos, const float time) -> float {
            if (frames.empty()) {
                return 0.0f;
            }
            const auto b = TimeSeries<Volume3D>::bracket(frames, static_cast<double>(time));
            const float lower = frames[b.lower].data->sampleTrilinear(pos);
            if (b.upper == b.lower) {
                return lower;
            }
            return lower + (frames[b.upper].data->sampleTrilinear(pos) - lower) * b.alpha;
        };
    }
} // namespace vis
