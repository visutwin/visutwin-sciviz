// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Pathlines of a time-varying velocity field, dx/dt = v(x(t), t): time advances with each step.
// The integrators live in odeIntegrator3d.h; this is the outer loop and termination.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "../types/lineSet3d.h"
#include "../types/seedSet3d.h"
#include "../types/timeVaryingSampler3d.h"
#include "../types/vectorTypes.h"
#include "integralLineTracer3d.h"   // TraceDirection3D
#include "odeIntegrator3d.h"

namespace vis
{
    enum class PathlineIntegrationScheme
    {
        RK4,                ///< Fixed step.
        DormandPrince45     ///< Adaptive.
    };

    struct PathlineTraceParams
    {
        int maxSteps = 500;

        /// In time units: RK4's fixed step, or Dormand-Prince's first step.
        float initialStepSize = 0.05f;

        float minStepSize = 1.0e-6f;

        float maxStepSize = 1.0f;

        float tolerance = 1.0e-5f;

        /// In (0, 1).
        float safetyFactor = 0.9f;

        /// Tracing stops below this speed (stagnation).
        float minVelocity = 1.0e-8f;

        size_t minPoints = 2;

        PathlineIntegrationScheme scheme = PathlineIntegrationScheme::DormandPrince45;

        TraceDirection3D direction = TraceDirection3D::Forward;

        /// Unit-speed pathlines.
        bool normalizeSamples = false;

        /// Seeding time.
        float startTime = 0.0f;

        /// Tracing stops when |t - startTime| > maxTimeSpan.
        float maxTimeSpan = 48.0f;
    };

    class PathlineTracer3D
    {
    public:
        [[nodiscard]] Polyline3D trace(
            const TimeVaryingSampler3D& sampler,
            const Domain3D& domain,
            const Vec3f& seedWorld,
            const PathlineTraceParams& params,
            size_t seedIndex = 0) const
        {
            Polyline3D line{};
            line.seedIndex = seedIndex;

            PathlineTraceParams cfg = params;
            cfg.maxSteps = std::max(1, cfg.maxSteps);
            cfg.initialStepSize = std::max(cfg.initialStepSize, 1.0e-8f);
            cfg.minVelocity = std::max(cfg.minVelocity, 0.0f);

            switch (cfg.direction) {
                case TraceDirection3D::Forward:
                    line.vertices = traceOneDirection(sampler, domain, seedWorld, cfg, +1.0f, &line.endForward);
                    break;
                case TraceDirection3D::Backward:
                    line.vertices = traceOneDirection(sampler, domain, seedWorld, cfg, -1.0f, &line.endBackward);
                    break;
                case TraceDirection3D::Bidirectional:
                default: {
                    auto backward = traceOneDirection(sampler, domain, seedWorld, cfg, -1.0f, &line.endBackward);
                    auto forward  = traceOneDirection(sampler, domain, seedWorld, cfg, +1.0f, &line.endForward);

                    line.seedVertex = backward.empty() ? 0 : backward.size() - 1;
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

        [[nodiscard]] LineSet3D trace(
            const TimeVaryingSampler3D& sampler,
            const Domain3D& domain,
            const SeedSet3D& seeds,
            const PathlineTraceParams& params) const
        {
            LineSet3D out{};
            if (seeds.empty()) return out;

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

        [[nodiscard]] Polyline3D trace(
            const AnalyticVectorField3D& field,
            const Vec3f& seedWorld,
            const PathlineTraceParams& params,
            size_t seedIndex = 0) const
        {
            if (!field.valid()) return Polyline3D{};
            auto sampler = makeTimeVaryingSampler(field, params.normalizeSamples);
            return trace(sampler, field.domain, seedWorld, params, seedIndex);
        }

        [[nodiscard]] LineSet3D trace(
            const AnalyticVectorField3D& field,
            const SeedSet3D& seeds,
            const PathlineTraceParams& params) const
        {
            if (!field.valid()) return LineSet3D{};
            auto sampler = makeTimeVaryingSampler(field, params.normalizeSamples);
            return trace(sampler, field.domain, seeds, params);
        }

    private:
        [[nodiscard]] static std::vector<LineVertex3D> traceOneDirection(
            const TimeVaryingSampler3D& sampler,
            const Domain3D& domain,
            const Vec3f& seedWorld,
            const PathlineTraceParams& params,
            float sign, LineEnd* end = nullptr)
        {
            LineEnd why = LineEnd::StepLimit;   // what it is when no step below says otherwise
            const auto ended = [&](const LineEnd reason) { if (end) *end = reason; };
            std::vector<LineVertex3D> out;
            if (!domain.contains(seedWorld)) { ended(LineEnd::SeedOutside); return out; }

            Vec3f pos = seedWorld;
            float t   = params.startTime;

            Vec3f v = sampler(pos, t);
            float speed = vecLength(v);
            if (speed < params.minVelocity) { ended(LineEnd::SlowSample); return out; }

            out.push_back(LineVertex3D{
                .position = pos, .velocity = v, .speed = speed, .time = t});

            const TimedSampler3D& f = sampler;

            const RK4Integrator3D              rk4;
            const DormandPrince45Integrator3D  dp45;
            const IOdeIntegrator3D& integrator =
                (params.scheme == PathlineIntegrationScheme::DormandPrince45)
                    ? static_cast<const IOdeIntegrator3D&>(dp45)
                    : static_cast<const IOdeIntegrator3D&>(rk4);

            const OdeStepParams3D stepParams{
                .tolerance    = params.tolerance,
                .safetyFactor = params.safetyFactor,
                .minStepSize  = params.minStepSize,
                .maxStepSize  = params.maxStepSize,
            };

            float h = sign * params.initialStepSize;

            for (int step = 0; step < params.maxSteps; ++step) {
                const float elapsed = std::abs(t - params.startTime);
                if (elapsed >= params.maxTimeSpan) { why = LineEnd::TimeLimit; break; }

                const float remaining = params.maxTimeSpan - elapsed;
                if (std::abs(h) > remaining) {
                    h = sign * remaining;
                }

                const OdeStepResult3D r = integrator.step(f, pos, t, h, stepParams);

                if (!r.accepted) {
                    // hNext 0: non-finite samples, no step size can pass.
                    if (r.hNext == 0.0f) { why = LineEnd::SlowSample; break; }
                    h = r.hNext;
                    continue;
                }

                if (!domain.contains(r.xNext)) { why = LineEnd::LeftDomain; break; }

                const Vec3f nextV = sampler(r.xNext, r.tNext);
                const float nextSpeed = vecLength(nextV);
                if (nextSpeed < params.minVelocity) { why = LineEnd::SlowSample; break; }

                pos = r.xNext;
                t   = r.tNext;
                h   = r.hNext;
                out.push_back(LineVertex3D{
                    .position = pos, .velocity = nextV,
                    .speed = nextSpeed, .time = t});
            }

            // The last step allowed may also be the one that used the time up.
            if (why == LineEnd::StepLimit && std::abs(t - params.startTime) >= params.maxTimeSpan) {
                why = LineEnd::TimeLimit;
            }
            ended(why);
            return out;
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

        [[nodiscard]] static float vecLength(const Vec3f& v)
        {
            return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        }
    };

} // namespace vis
