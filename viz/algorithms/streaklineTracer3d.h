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

            // 1. INJECT — spawn new particles at each seed position
            if (params.injecting) {
                for (size_t si = 0; si < seedPositions_.size(); ++si) {
                    const Vec3f& seedPos = seedPositions_[si];
                    if (!domain_.contains(seedPos)) continue;

                    Vec3f v = sampler(seedPos, globalTime);
                    if (params.normalizeSamples) {
                        normalizeVec(v);
                    }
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
                        const Vec3f newPos = advectRk4(sampler, p.position, t, subDt,
                                                       params.normalizeSamples);

                        if (!domain_.contains(newPos)) {
                            p.alive = false;
                            break;
                        }

                        Vec3f newV = sampler(newPos, t + subDt);
                        if (params.normalizeSamples) {
                            normalizeVec(newV);
                        }
                        const float newSpd = vecLength(newV);

                        if (newSpd < params.minVelocity) {
                            p.alive = false;
                            break;
                        }

                        p.position = newPos;
                        p.velocity = newV;
                        p.speed    = newSpd;
                        t += subDt;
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
        // ── Time-coupled RK4 ─────────────────────────────────────────
        //
        // Classical 4th-order Runge-Kutta with time advancing at each stage:
        //   k1 = v(x, t)
        //   k2 = v(x + h/2*k1, t + h/2)
        //   k3 = v(x + h/2*k2, t + h/2)
        //   k4 = v(x + h*k3,   t + h)

        [[nodiscard]] static Vec3f advectRk4(
            const TimeVaryingSampler3D& sampler,
            const Vec3f& pos, float t, float h,
            bool normalize)
        {
            const float h2 = h * 0.5f;

            Vec3f k1 = sampler(pos, t);
            if (normalize) normalizeVec(k1);
            const Vec3f p1 = {pos[0]+k1[0]*h2, pos[1]+k1[1]*h2, pos[2]+k1[2]*h2};

            Vec3f k2 = sampler(p1, t + h2);
            if (normalize) normalizeVec(k2);
            const Vec3f p2 = {pos[0]+k2[0]*h2, pos[1]+k2[1]*h2, pos[2]+k2[2]*h2};

            Vec3f k3 = sampler(p2, t + h2);
            if (normalize) normalizeVec(k3);
            const Vec3f p3 = {pos[0]+k3[0]*h, pos[1]+k3[1]*h, pos[2]+k3[2]*h};

            Vec3f k4 = sampler(p3, t + h);
            if (normalize) normalizeVec(k4);

            return {
                pos[0] + (k1[0] + 2.0f*(k2[0]+k3[0]) + k4[0]) * h / 6.0f,
                pos[1] + (k1[1] + 2.0f*(k2[1]+k3[1]) + k4[1]) * h / 6.0f,
                pos[2] + (k1[2] + 2.0f*(k2[2]+k3[2]) + k4[2]) * h / 6.0f
            };
        }

        // ── Helpers ──────────────────────────────────────────────────

        [[nodiscard]] static float vecLength(const Vec3f& v)
        {
            return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        }

        static void normalizeVec(Vec3f& v)
        {
            const float l = vecLength(v);
            if (l > 0.0f) { v[0] /= l;  v[1] /= l;  v[2] /= l; }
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
