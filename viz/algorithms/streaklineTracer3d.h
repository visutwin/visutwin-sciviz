// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// 3D streakline tracer: each global timestep injects a particle at every seed, advects all
// particles with sub-stepped RK4, and culls those that leave the domain or grow too old.
// LineVertex3D.time holds particle age (0 = just injected), which drives the opacity fade.
//
// After Weiskopf & Erlebacher, "Overview of Flow Visualization" (2005).
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../types/lineSet3d.h"
#include "../types/seedSet3d.h"
#include "../types/timeVaryingSampler3d.h"
#include "../types/vectorTypes.h"
#include "odeIntegrator3d.h"

namespace vis
{
    struct StreakParticle
    {
        Vec3f position{0.0f, 0.0f, 0.0f};
        Vec3f velocity{0.0f, 0.0f, 0.0f};
        float speed    = 0.0f;
        float birthTime = 0.0f;             ///< Global time when injected.
        float age      = 0.0f;
        bool  alive    = true;
    };

    struct StreaklineParams
    {
        /// RK4 sub-steps per global timestep; raise when timesteps are far apart.
        int subSteps = 6;

        /// Maximum particle age in global time units; 0 = unlimited.
        float maxAge = 0.0f;

        /// Particles slower than this are killed.
        float minVelocity = 1.0e-8f;

        /// Integrate unit-speed velocity.
        bool normalizeSamples = false;

        size_t minPoints = 2;

        /// False stops injection (drain mode).
        bool injecting = true;
    };

    class StreaklineTracer3D
    {
    public:
        /// Call once before the simulation loop.
        void initialize(
            const SeedSet3D& seeds,
            const Domain3D& domain)
        {
            domain_ = domain;
            seedPositions_.clear();
            seedPositions_.reserve(seeds.positions.size());

            for (const auto& s : seeds.positions) {
                Vec3f worldSeed = s;
                if (seeds.space == SeedSpace3D::Data) {
                    worldSeed = dataToWorld(domain, s);
                }
                seedPositions_.push_back(worldSeed);
            }

            particleBuffers_.resize(seedPositions_.size());
            for (auto& buf : particleBuffers_) {
                buf.clear();
            }
        }

        void reset()
        {
            for (auto& buf : particleBuffers_) {
                buf.clear();
            }
        }

        /// Advances by one global timestep of length `dt` starting at `globalTime`.
        void advance(
            const TimeVaryingSampler3D& sampler,
            float globalTime,
            float dt,
            const StreaklineParams& params)
        {
            const int nSub = std::max(1, params.subSteps);
            const float subDt = dt / static_cast<float>(nSub);

            const bool normalize = params.normalizeSamples;
            const TimedSampler3D f = [&sampler, normalize](const Vec3f& p, float t) -> Vec3f {
                Vec3f v = sampler(p, t);
                if (normalize) {
                    const float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
                    if (l > 0.0f) { v[0] /= l; v[1] /= l; v[2] /= l; }
                }
                return v;
            };

            const RK4Integrator3D rk4;
            const OdeStepParams3D stepParams{};

            if (params.injecting) {
                for (size_t si = 0; si < seedPositions_.size(); ++si) {
                    const Vec3f& seedPos = seedPositions_[si];
                    if (!domain_.contains(seedPos)) continue;

                    Vec3f v = f(seedPos, globalTime);
                    const float spd = vecLength(v);

                    if (spd >= params.minVelocity) {
                        particleBuffers_[si].push_back(StreakParticle{
                            .position  = seedPos,
                            .velocity  = v,
                            .speed     = spd,
                            .birthTime = globalTime,
                            .age       = 0.0f,
                            .alive     = true
                        });
                    }
                }
            }

            for (auto& buf : particleBuffers_) {
                for (auto& p : buf) {
                    if (!p.alive) continue;

                    float t = globalTime;

                    for (int sub = 0; sub < nSub; ++sub) {
                        const OdeStepResult3D r = rk4.step(f, p.position, t, subDt, stepParams);

                        if (!domain_.contains(r.xNext)) {
                            p.alive = false;
                            break;
                        }

                        Vec3f newV = f(r.xNext, r.tNext);
                        const float newSpd = vecLength(newV);

                        if (newSpd < params.minVelocity) {
                            p.alive = false;
                            break;
                        }

                        p.position = r.xNext;
                        p.velocity = newV;
                        p.speed    = newSpd;
                        t = r.tNext;
                    }

                    if (p.alive) {
                        p.age += dt;
                    }
                }
            }

            for (auto& buf : particleBuffers_) {
                if (params.maxAge > 0.0f) {
                    for (auto& p : buf) {
                        if (p.age > params.maxAge) {
                            p.alive = false;
                        }
                    }
                }

                std::erase_if(buf, [](const StreakParticle& p) { return !p.alive; });
            }
        }

        /// Each seed's line runs from its oldest living particle to the newest injection.
        [[nodiscard]] LineSet3D extractLineSet(const StreaklineParams& params) const
        {
            LineSet3D out{};

            for (size_t si = 0; si < particleBuffers_.size(); ++si) {
                const auto& buf = particleBuffers_[si];
                if (buf.size() < params.minPoints) continue;

                Polyline3D line;
                line.seedIndex = si;
                line.vertices.reserve(buf.size());

                for (const auto& p : buf) {
                    line.vertices.push_back(LineVertex3D{
                        .position = p.position,
                        .velocity = p.velocity,
                        .speed    = p.speed,
                        .time     = p.age
                    });
                }

                out.add(std::move(line));
            }

            return out;
        }

        [[nodiscard]] size_t totalParticleCount() const
        {
            size_t total = 0;
            for (const auto& buf : particleBuffers_) {
                total += buf.size();
            }
            return total;
        }

        [[nodiscard]] size_t seedCount() const { return seedPositions_.size(); }

        [[nodiscard]] const std::vector<StreakParticle>& particles(size_t seedIdx) const
        {
            return particleBuffers_[seedIdx];
        }

    private:
        [[nodiscard]] static float vecLength(const Vec3f& v)
        {
            return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        }

        [[nodiscard]] static Vec3f dataToWorld(const Domain3D& domain, const Vec3f& data)
        {
            const float u = std::clamp(data[0], 0.0f, 1.0f);
            const float v = std::clamp(data[1], 0.0f, 1.0f);
            const float w = std::clamp(data[2], 0.0f, 1.0f);
            return {
                domain.min[0] + u * domain.extentX(),
                domain.min[1] + v * domain.extentY(),
                domain.min[2] + w * domain.extentZ()
            };
        }

        Domain3D domain_{};
        std::vector<Vec3f> seedPositions_;

        /// Per seed, ordered by birth time (oldest first).
        std::vector<std::vector<StreakParticle>> particleBuffers_;
    };

} // namespace vis
