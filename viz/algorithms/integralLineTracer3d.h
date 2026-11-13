//
// 3D integral line tracer (streamline tracer).
// Supports both discrete VectorField3D (trilinear sampling) and AnalyticVectorField3D.
// Integration is delegated to IOdeIntegrator3D (Euler, RK2, RK4, Dormand-Prince45).
// Inspired by Inviwo IntegralLineTracer / VTK vtkStreamTracer.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

#include "../types/lineSet3d.h"
#include "../types/seedSet3d.h"
#include "../types/vectorField3d.h"
#include "odeIntegrator3d.h"

namespace vis
{
    enum class TraceIntegrationScheme3D
    {
        Euler,
        RK4
    };

    enum class TraceDirection3D
    {
        Forward,
        Backward,
        Bidirectional
    };

    struct IntegralLineTrace3DParams
    {
        int steps = 200;
        float stepSize = 0.01f;
        TraceDirection3D direction = TraceDirection3D::Bidirectional;
        TraceIntegrationScheme3D scheme = TraceIntegrationScheme3D::RK4;
        bool normalizeSamples = false;
        float minVelocity = 1.0e-8f;
        size_t minPoints = 2;

        /// Minimum distance a single step must actually advance the position,
        /// as a fraction of `stepSize`, measured on the integrator's output
        /// rather than on the sampled velocity. A step below this ends the
        /// trace. Set to 0 to disable.
        ///
        /// This catches two stalls `minVelocity` cannot see:
        ///   • RK4 cancellation near stagnation points, where the sampled
        ///     speed is comfortably above minVelocity but the weighted sum of
        ///     the four slopes nets out to nothing.
        ///   • Steps smaller than the float ULP at the current coordinate.
        ///     With normalizeSamples off, displacement is stepSize·‖v‖; at
        ///     ‖v‖ = 1e-5 and stepSize = 3.5e-3 that is 3.5e-8, below the ULP
        ///     (~6e-8) at a coordinate near 1.0 — the position stops changing
        ///     while the loop happily emits hundreds of coincident vertices.
        ///
        /// With normalizeSamples on every step advances ≈ stepSize, so the
        /// default never fires. With it off, the default ends traces once the
        /// field drops below 1e-4 of the step scale, which is where a line
        /// stops being geometry and becomes a pile of duplicate points.
        float minProgressFraction = 1.0e-4f;

        /// End a line that comes back to its seed: once it has gone more than a few steps away,
        /// a step that lands within a step's length of the seed closes it there (the seed is its
        /// last point) instead of going round again until `steps` runs out. A closed line traced
        /// both ways is the forward loop alone. Off by default.
        bool closeLoops = false;
    };

    /// Generic 3D sampler function type.
    /// Allows the tracer to work with both VectorField3D (discrete) and
    /// AnalyticVectorField3D (procedural) fields via a uniform interface.
    using VelocitySampler3D = std::function<Vec3f(const Vec3f&)>;

    class IntegralLineTracer3D
    {
    public:
        // ── Trace from a single seed with a generic sampler ─────────────

        [[nodiscard]] Polyline3D trace(const VelocitySampler3D& sampler, const Domain3D& domain,
                                       const Vec3f& seedWorld, const IntegralLineTrace3DParams& params,
                                       const size_t seedIndex = 0) const
        {
            Polyline3D line{};
            line.seedIndex = seedIndex;

            IntegralLineTrace3DParams cfg = params;
            cfg.steps = std::max(1, cfg.steps);
            cfg.stepSize = std::max(cfg.stepSize, 1.0e-8f);
            cfg.minVelocity = std::max(cfg.minVelocity, 0.0f);

            switch (cfg.direction) {
                case TraceDirection3D::Forward:
                    line.vertices = traceOneDirection(sampler, domain, seedWorld, cfg, +1.0f);
                    break;
                case TraceDirection3D::Backward:
                    line.vertices = traceOneDirection(sampler, domain, seedWorld, cfg, -1.0f);
                    break;
                case TraceDirection3D::Bidirectional:
                default: {
                    bool closed = false;
                    auto forward = traceOneDirection(sampler, domain, seedWorld, cfg, +1.0f, &closed);
                    if (closed) {
                        line.vertices = std::move(forward);   // the loop: the backward trace would retrace it
                        break;
                    }
                    auto backward = traceOneDirection(sampler, domain, seedWorld, cfg, -1.0f);

                    if (!backward.empty()) {
                        std::reverse(backward.begin(), backward.end());
                        if (!forward.empty()) {
                            backward.pop_back();
                        }
                    }
                    line.vertices = std::move(backward);
                    line.vertices.insert(line.vertices.end(), forward.begin(), forward.end());
                    break;
                }
            }

            return line;
        }

        // ── Trace from a seed set with a generic sampler ────────────────

        [[nodiscard]] LineSet3D trace(const VelocitySampler3D& sampler, const Domain3D& domain,
                                      const SeedSet3D& seeds, const IntegralLineTrace3DParams& params) const
        {
            LineSet3D out{};
            if (seeds.empty()) {
                return out;
            }

            for (size_t i = 0; i < seeds.positions.size(); ++i) {
                Vec3f seed = seeds.positions[i];
                if (seeds.space == SeedSpace3D::Data) {
                    seed = dataToWorld(domain, seed);
                }

                Polyline3D line = trace(sampler, domain, seed, params, i);
                if (line.vertices.size() >= params.minPoints) {
                    out.add(std::move(line));
                }
            }

            return out;
        }

        // ── Convenience: trace on a discrete VectorField3D ──────────────

        [[nodiscard]] Polyline3D trace(const VectorField3D& field, const Vec3f& seedWorld,
                                       const IntegralLineTrace3DParams& params,
                                       const size_t seedIndex = 0) const
        {
            if (!field.valid()) {
                return Polyline3D{};
            }
            auto sampler = makeSampler(field, params.normalizeSamples);
            return trace(sampler, field.domain, seedWorld, params, seedIndex);
        }

        [[nodiscard]] LineSet3D trace(const VectorField3D& field, const SeedSet3D& seeds,
                                      const IntegralLineTrace3DParams& params) const
        {
            if (!field.valid()) {
                return LineSet3D{};
            }
            auto sampler = makeSampler(field, params.normalizeSamples);
            return trace(sampler, field.domain, seeds, params);
        }

        // ── Convenience: trace on an AnalyticVectorField3D ──────────────

        [[nodiscard]] Polyline3D trace(const AnalyticVectorField3D& field, const Vec3f& seedWorld,
                                       const IntegralLineTrace3DParams& params,
                                       const size_t seedIndex = 0) const
        {
            if (!field.valid()) {
                return Polyline3D{};
            }
            auto sampler = makeAnalyticSampler(field, params.normalizeSamples);
            return trace(sampler, field.domain, seedWorld, params, seedIndex);
        }

        [[nodiscard]] LineSet3D trace(const AnalyticVectorField3D& field, const SeedSet3D& seeds,
                                      const IntegralLineTrace3DParams& params) const
        {
            if (!field.valid()) {
                return LineSet3D{};
            }
            auto sampler = makeAnalyticSampler(field, params.normalizeSamples);
            return trace(sampler, field.domain, seeds, params);
        }

    private:
        // ── Sampler factories ───────────────────────────────────────────

        [[nodiscard]] static VelocitySampler3D makeSampler(const VectorField3D& field, const bool normalize)
        {
            return [&field, normalize](const Vec3f& pos) -> Vec3f {
                Vec3f v = field.sampleTrilinear(pos);
                if (normalize) {
                    const float l = length(v);
                    if (l > 0.0f) {
                        v[0] /= l;
                        v[1] /= l;
                        v[2] /= l;
                    }
                }
                return v;
            };
        }

        [[nodiscard]] static VelocitySampler3D makeAnalyticSampler(const AnalyticVectorField3D& field,
                                                                    const bool normalize)
        {
            return [&field, normalize](const Vec3f& pos) -> Vec3f {
                Vec3f v = field.sample(pos);
                if (normalize) {
                    const float l = length(v);
                    if (l > 0.0f) {
                        v[0] /= l;
                        v[1] /= l;
                        v[2] /= l;
                    }
                }
                return v;
            };
        }

        // ── Core integration loop ──────────────────────────────────────

        [[nodiscard]] static std::vector<LineVertex3D> traceOneDirection(
            const VelocitySampler3D& sampler, const Domain3D& domain,
            const Vec3f& seedWorld, const IntegralLineTrace3DParams& params,
            const float sign, bool* closed = nullptr)
        {
            if (closed) {
                *closed = false;
            }
            std::vector<LineVertex3D> out;
            if (!domain.contains(seedWorld)) {
                return out;
            }

            Vec3f pos = seedWorld;
            float t = 0.0f;

            Vec3f v = sampler(pos);
            float speed = length(v);
            if (speed < params.minVelocity) {
                return out;
            }

            out.push_back(LineVertex3D{.position = pos, .velocity = v, .speed = speed, .time = t});

            // Wrap the steady sampler as a time-aware sampler for the
            // unified IOdeIntegrator3D interface. The lambda is inlined by
            // the compiler — no per-step cost.
            const TimedSampler3D f = [&sampler](const Vec3f& p, float /*tt*/) -> Vec3f {
                return sampler(p);
            };

            // Stack-allocate both integrators (stateless, trivially
            // constructible) and pick one by reference. The unused
            // instance costs nothing.
            const EulerIntegrator3D euler;
            const RK4Integrator3D   rk4;
            const IOdeIntegrator3D& integrator =
                (params.scheme == TraceIntegrationScheme3D::RK4)
                    ? static_cast<const IOdeIntegrator3D&>(rk4)
                    : static_cast<const IOdeIntegrator3D&>(euler);

            const OdeStepParams3D stepParams{}; // unused for fixed-step integrators

            // Absolute world-space distance a step must cover to count as
            // progress. Measured on the integrator output, so it also traps
            // steps that round away entirely in float.
            float farthest = 0.0f;   // from the seed, for closeLoops

            const float minProgress =
                std::max(params.minProgressFraction, 0.0f) * params.stepSize;

            for (int i = 0; i < params.steps; ++i) {
                const float h = sign * params.stepSize;
                const OdeStepResult3D r = integrator.step(f, pos, t, h, stepParams);

                if (!domain.contains(r.xNext)) {
                    break;
                }

                if (minProgress > 0.0f) {
                    const float dx = r.xNext[0] - pos[0];
                    const float dy = r.xNext[1] - pos[1];
                    const float dz = r.xNext[2] - pos[2];
                    if (std::sqrt(dx * dx + dy * dy + dz * dz) < minProgress) {
                        break;  // stalled — emitting more vertices here would
                                // only pile duplicates on the same point
                    }
                }

                const Vec3f nextV = sampler(r.xNext);
                const float nextSpeed = length(nextV);
                if (nextSpeed < params.minVelocity) {
                    break;
                }

                // For streamlines `t` is arc-length (distance along the
                // line), not physical time — accumulate magnitude, not
                // the signed step used for backward integration.
                if (params.closeLoops) {
                    const float stepLength = length(Vec3f{r.xNext[0] - pos[0], r.xNext[1] - pos[1], r.xNext[2] - pos[2]});
                    const float toSeed = length(Vec3f{r.xNext[0] - seedWorld[0], r.xNext[1] - seedWorld[1],
                        r.xNext[2] - seedWorld[2]});
                    farthest = std::max(farthest, toSeed);
                    if (farthest > 4.0f * stepLength && toSeed <= stepLength) {
                        // Back at the seed: the loop is closed there.
                        out.push_back(LineVertex3D{.position = seedWorld, .velocity = out.front().velocity,
                            .speed = out.front().speed, .time = t + toSeed});
                        if (closed) {
                            *closed = true;
                        }
                        break;
                    }
                }

                t += params.stepSize;
                out.push_back(
                    LineVertex3D{.position = r.xNext, .velocity = nextV, .speed = nextSpeed, .time = t});
                pos = r.xNext;
            }

            return out;
        }

        // ── Coordinate conversion ──────────────────────────────────────

        [[nodiscard]] static Vec3f dataToWorld(const Domain3D& domain, const Vec3f& data)
        {
            const float u = std::clamp(data[0], 0.0f, 1.0f);
            const float v = std::clamp(data[1], 0.0f, 1.0f);
            const float w = std::clamp(data[2], 0.0f, 1.0f);
            return {
                domain.min[0] + u * domain.extentX(),
                domain.min[1] + v * domain.extentY(),
                domain.min[2] + w * domain.extentZ(),
            };
        }

        // ── Math helpers ───────────────────────────────────────────────

        [[nodiscard]] static float length(const Vec3f& v)
        {
            return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }
    };
}
