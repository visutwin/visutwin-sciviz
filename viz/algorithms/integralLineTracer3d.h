//
// 3D integral line tracer (streamline tracer) with Euler and RK4 integration.
// Direct 3D port of integralLineTracer2d.h.
// Supports both discrete VectorField3D (trilinear sampling) and AnalyticVectorField3D.
// Inspired by Inviwo IntegralLineTracer / StreamLine3DTracer.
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
                    auto backward = traceOneDirection(sampler, domain, seedWorld, cfg, -1.0f);
                    auto forward = traceOneDirection(sampler, domain, seedWorld, cfg, +1.0f);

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
            const float sign)
        {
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

            for (int i = 0; i < params.steps; ++i) {
                const float h = sign * params.stepSize;
                const Vec3f next = (params.scheme == TraceIntegrationScheme3D::RK4)
                                       ? advectRk4(sampler, pos, h)
                                       : advectEuler(sampler, pos, h);

                if (!domain.contains(next)) {
                    break;
                }

                const Vec3f nextV = sampler(next);
                const float nextSpeed = length(nextV);
                if (nextSpeed < params.minVelocity) {
                    break;
                }

                t += params.stepSize;
                out.push_back(
                    LineVertex3D{.position = next, .velocity = nextV, .speed = nextSpeed, .time = t});
                pos = next;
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

        // ── Integration methods ────────────────────────────────────────

        [[nodiscard]] static Vec3f advectEuler(const VelocitySampler3D& sampler,
                                                const Vec3f& pos, const float step)
        {
            const Vec3f k1 = sampler(pos);
            return {pos[0] + k1[0] * step,
                    pos[1] + k1[1] * step,
                    pos[2] + k1[2] * step};
        }

        [[nodiscard]] static Vec3f advectRk4(const VelocitySampler3D& sampler,
                                              const Vec3f& pos, const float step)
        {
            const float h2 = step * 0.5f;

            const Vec3f k1 = sampler(pos);
            const Vec3f p1{pos[0] + k1[0] * h2, pos[1] + k1[1] * h2, pos[2] + k1[2] * h2};

            const Vec3f k2 = sampler(p1);
            const Vec3f p2{pos[0] + k2[0] * h2, pos[1] + k2[1] * h2, pos[2] + k2[2] * h2};

            const Vec3f k3 = sampler(p2);
            const Vec3f p3{pos[0] + k3[0] * step, pos[1] + k3[1] * step, pos[2] + k3[2] * step};

            const Vec3f k4 = sampler(p3);

            return {
                pos[0] + (k1[0] + 2.0f * (k2[0] + k3[0]) + k4[0]) * step / 6.0f,
                pos[1] + (k1[1] + 2.0f * (k2[1] + k3[1]) + k4[1]) * step / 6.0f,
                pos[2] + (k1[2] + 2.0f * (k2[2] + k3[2]) + k4[2]) * step / 6.0f,
            };
        }

        // ── Math helpers ───────────────────────────────────────────────

        [[nodiscard]] static float length(const Vec3f& v)
        {
            return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }
    };
}
