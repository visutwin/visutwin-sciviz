//
// Time-varying 3D velocity sampler for pathline tracing.
//
// A pathline integrates dx/dt = v(x(t), t) — physical time advances
// with the particle.  Unlike the steady-state VelocitySampler3D
// (which ignores time), this sampler takes both position and time.
//
// Factory functions build samplers from:
//   - AnalyticVectorField3D  (procedural: tornado, ABC, Lorenz)
//   - A pair of VectorField3D snapshots  (linear temporal interpolation)
//   - TimestepCache<VectorField3D>  (arbitrary time, 3+ cached snapshots)
//
// Design:
//   - Pointwise sampling: interpolates spatially AND temporally at the
//     requested (x, t) without ever constructing full blended grids.
//   - A single RK4 step at t=5.8 with h=0.4 samples at {5.8, 6.0, 6.0, 6.2},
//     touching up to 3 timesteps — TimestepCache handles this naturally.
//

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "vectorField3d.h"
#include "vectorTypes.h"

namespace vis
{
    // ── Core type ───────────────────────────────────────────────────────

    /// Samples a 3D velocity field at a given spatial position and time.
    /// This is the fundamental building block for pathline integration.
    using TimeVaryingSampler3D = std::function<Vec3f(const Vec3f& pos, float time)>;

    // ── Factory: analytic field ─────────────────────────────────────────

    /// Build a time-varying sampler from an AnalyticVectorField3D.
    /// The analytic field's SampleFn already accepts a time parameter,
    /// so this is a straightforward adapter.
    [[nodiscard]] inline TimeVaryingSampler3D makeTimeVaryingSampler(
        const AnalyticVectorField3D& field,
        bool normalize = false)
    {
        // Capture by value: SampleFn and userData are small and long-lived.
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

    // ── Factory: two-snapshot linear interpolation ──────────────────────

    /// Build a time-varying sampler from two discrete VectorField3D
    /// snapshots at times t0 and t1.  Temporal interpolation is linear;
    /// spatial interpolation uses trilinear (VectorField3D::sampleTrilinear).
    ///
    /// Useful for simple cases where you only have two consecutive timesteps.
    [[nodiscard]] inline TimeVaryingSampler3D makeTimeVaryingSampler(
        std::shared_ptr<const VectorField3D> fieldA, float tA,
        std::shared_ptr<const VectorField3D> fieldB, float tB,
        bool normalize = false)
    {
        assert(fieldA && fieldB);
        assert(std::abs(tB - tA) > 1.0e-12f);

        return [fieldA, fieldB, tA, tB, normalize](const Vec3f& pos, float time) -> Vec3f {
            // Temporal interpolation weight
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

    // ── Factory: TimestepCache-backed ───────────────────────────────────

    /// Build a time-varying sampler backed by a TimestepCache<VectorField3D>.
    ///
    /// At each sample, this:
    ///   1. Maps continuous time t to bracketing integer timesteps i0, i1
    ///   2. Retrieves both from the cache (returns zero if not loaded)
    ///   3. Interpolates spatially (trilinear) on each snapshot
    ///   4. Interpolates temporally (linear) between the two results
    ///
    /// This is more efficient than blending entire grids: only the
    /// requested voxel neighborhood is touched per sample.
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

            // Map continuous time to timestep units
            const float tUnits = time / timestepDuration;
            const float maxT   = static_cast<float>(totalTimesteps - 1);
            const float clamped = std::clamp(tUnits, 0.0f, maxT);

            const int i0 = std::clamp(static_cast<int>(std::floor(clamped)), 0, totalTimesteps - 1);
            const int i1 = std::clamp(i0 + 1, 0, totalTimesteps - 1);
            const float alpha = clamped - static_cast<float>(i0);

            // Get cached snapshots
            auto snap0 = cache->getTimestep(i0);
            auto snap1 = (i0 != i1) ? cache->getTimestep(i1) : snap0;

            if (!snap0 && !snap1) {
                return {0.0f, 0.0f, 0.0f};
            }

            // If only one is available, use it directly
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

    // ── Factory: vector of snapshots (indexed by timestep) ─────────────

    /// Build a time-varying sampler from a pre-loaded vector of VectorField3D
    /// snapshots.  Timestep i is at time i * timestepDuration.
    /// Linear temporal + trilinear spatial interpolation.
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
            const float clamped = std::clamp(tUnits, 0.0f, maxT);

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

} // namespace vis
