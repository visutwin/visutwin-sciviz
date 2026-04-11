//
// 3D streakline tracer with inject-advect-cull particle management.
//
// A streakline connects all particles that have passed through a fixed
// seed point at different injection times — the physical analogue of
// continuous dye injection in a wind tunnel.
//
// Algorithm (called each global timestep):
//   1. INJECT — spawn one new particle at each seed position
//   2. ADVECT — advance all living particles via time-coupled RK4
//              (with sub-stepping for accuracy)
//   3. CULL   — remove particles that exit the domain or exceed max age
//   4. EXTRACT — gather ordered particle positions into Polyline3D
//
// Output is a LineSet3D compatible with the existing downstream pipeline:
//   LineSet3D → TubeMeshGenerator → TubeMeshBridge
//
// LineVertex3D.time stores particle age (0 = just injected).
// This drives age-based opacity fade in the tube rendering.
//
// Memory: at 48 timesteps × 50 seeds × ~32 bytes/particle ≈ 77 KB.
//
// References:
//   - Weiskopf & Erlebacher, "Overview of Flow Visualization" (2005)
//   - McLoughlin et al., "Over Two Decades of Integration-Based,
//     Geometric Flow Visualization" (2010)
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
    // ── Particle data ───────────────────────────────────────────────────

    struct StreakParticle
    {
        Vec3f position{0.0f, 0.0f, 0.0f};  ///< Current world position.
        Vec3f velocity{0.0f, 0.0f, 0.0f};  ///< Current velocity.
        float speed    = 0.0f;              ///< |velocity|.
        float birthTime = 0.0f;             ///< Global time when injected.
        float age      = 0.0f;              ///< Time since injection.
        bool  alive    = true;              ///< False → will be culled.
    };

    // ── Parameters ──────────────────────────────────────────────────────

    struct StreaklineParams
    {
        /// Number of RK4 sub-steps per global timestep during advection.
        /// Higher values improve accuracy when the timestep gap is large.
        /// 4–10 recommended for Isabel's dt=1 hour timesteps.
        int subSteps = 6;

        /// Maximum particle age (in global time units) before culling.
        /// Set to 0 for unlimited age (particles die only by leaving domain).
        float maxAge = 0.0f;

        /// Minimum velocity magnitude below which a particle is killed.
        float minVelocity = 1.0e-8f;

        /// Whether to normalize velocity samples (unit-speed integration).
        bool normalizeSamples = false;

        /// Minimum points in a polyline to keep it in the output.
        size_t minPoints = 2;

        /// Whether to inject a new particle each timestep.
        /// Set to false to stop injection (drain mode).
        bool injecting = true;
    };

    // ── StreaklineTracer3D ───────────────────────────────────────────────

    class StreaklineTracer3D
    {
    public:
        // ── Setup ────────────────────────────────────────────────────

        /// Initialize the tracer with seed positions and domain.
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

            // One particle buffer per seed
            particleBuffers_.resize(seedPositions_.size());
            for (auto& buf : particleBuffers_) {
                buf.clear();
            }
        }

        /// Reset all particles (clear all buffers).
        void reset()
        {
            for (auto& buf : particleBuffers_) {
                buf.clear();
            }
        }

        // ── Per-frame update ─────────────────────────────────────────

        /// Advance the streakline system by one global timestep.
        ///
        /// @param sampler   Time-varying velocity field.
        /// @param globalTime Current global time (in timestep units).
        /// @param dt        Duration of this global timestep.
        /// @param params    Streakline parameters.
        void advance(
            const TimeVaryingSampler3D& sampler,
            float globalTime,
            float dt,
            const StreaklineParams& params)
        {
            const int nSub = std::max(1, params.subSteps);
            const float subDt = dt / static_cast<float>(nSub);

            // Sampler wrapper with optional normalization baked in — the
            // unified RK4Integrator3D is field-agnostic and the lambda is
            // inlined so there is no per-step cost.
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

            // 1. INJECT — spawn new particles at each seed position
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

            // 2. ADVECT — advance all living particles with sub-stepping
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

                    // Update age
                    if (p.alive) {
                        p.age += dt;
                    }
                }
            }

            // 3. CULL — remove dead particles and those exceeding max age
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

        // ── Extract output ───────────────────────────────────────────

        /// Extract current streaklines as a LineSet3D.
        /// Particles within each seed are ordered by birth time (oldest first),
        /// which gives a connected polyline from the oldest still-living
        /// particle to the newest injection point.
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
                        .time     = p.age    // age drives opacity fade
                    });
                }

                out.add(std::move(line));
            }

            return out;
        }

        // ── Query ────────────────────────────────────────────────────

        /// Total number of living particles across all seeds.
        [[nodiscard]] size_t totalParticleCount() const
        {
            size_t total = 0;
            for (const auto& buf : particleBuffers_) {
                total += buf.size();
            }
            return total;
        }

        /// Number of seed emitters.
        [[nodiscard]] size_t seedCount() const { return seedPositions_.size(); }

        /// Get a specific seed's particle buffer (read-only).
        [[nodiscard]] const std::vector<StreakParticle>& particles(size_t seedIdx) const
        {
            return particleBuffers_[seedIdx];
        }

    private:
        // ── Helpers ──────────────────────────────────────────────────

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

        // ── State ────────────────────────────────────────────────────

        Domain3D domain_{};
        std::vector<Vec3f> seedPositions_;

        /// One particle buffer per seed.  Particles are ordered by birth
        /// time (oldest first → newest last), which gives a natural
        /// polyline ordering for tube rendering.
        std::vector<std::vector<StreakParticle>> particleBuffers_;
    };

} // namespace vis
