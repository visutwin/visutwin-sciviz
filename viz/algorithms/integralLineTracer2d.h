// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "../types/lineSet2d.h"
#include "../types/seedSet2d.h"
#include "../types/vectorField2d.h"
#include "integralLineCore.h"

namespace vis
{
    enum class TraceIntegrationScheme2D
    {
        Euler,
        RK4
    };

    enum class TraceDirection2D
    {
        Forward,
        Backward,
        Bidirectional
    };

    struct IntegralLineTrace2DParams
    {
        int steps = 80;
        float stepSize = 0.009f;
        TraceDirection2D direction = TraceDirection2D::Bidirectional;
        TraceIntegrationScheme2D scheme = TraceIntegrationScheme2D::RK4;
        bool normalizeSamples = false;
        float minVelocity = 1.0e-8f;
        size_t minPoints = 2;
        /// As in 3D (IntegralLineTrace3DParams): a step advancing less than this fraction of
        /// stepSize ends the line (stagnation, float resolution); 0 turns it off.
        float minProgressFraction = 1.0e-4f;
        /// End a line that comes back to its seed there (an orbit drawn once round).
        bool closeLoops = false;
    };

    class IntegralLineTracer2D
    {
    public:
        [[nodiscard]] Polyline2D trace(const VectorField2D& field, const Vec2f seedWorld,
                                       const IntegralLineTrace2DParams& params,
                                       const size_t seedIndex = 0) const
        {
            Polyline2D line{};
            line.seedIndex = seedIndex;
            if (!field.valid()) {
                return line;
            }

            IntegralLineTrace2DParams cfg = params;
            cfg.steps = std::max(1, cfg.steps);
            cfg.stepSize = std::max(cfg.stepSize, 1.0e-8f);
            cfg.minVelocity = std::max(cfg.minVelocity, 0.0f);

            switch (cfg.direction) {
                case TraceDirection2D::Forward:
                    line.vertices = traceOneDirection(field, seedWorld, cfg, +1.0f, &line.endForward);
                    break;
                case TraceDirection2D::Backward:
                    line.vertices = traceOneDirection(field, seedWorld, cfg, -1.0f, &line.endBackward);
                    break;
                case TraceDirection2D::Bidirectional:
                default: {
                    auto forward = traceOneDirection(field, seedWorld, cfg, +1.0f, &line.endForward);
                    if (line.endForward == LineEnd::Closed) {
                        line.vertices = std::move(forward);   // the loop: the backward trace would retrace it
                        break;
                    }
                    line.vertices = lines::joinHalves(
                        traceOneDirection(field, seedWorld, cfg, -1.0f, &line.endBackward), forward, &line.seedVertex);
                    break;
                }
            }

            return line;
        }

        [[nodiscard]] LineSet2D trace(const VectorField2D& field, const SeedSet2D& seeds,
                                      const IntegralLineTrace2DParams& params) const
        {
            LineSet2D out{};
            if (!field.valid() || seeds.empty()) {
                return out;
            }

            for (size_t i = 0; i < seeds.positions.size(); ++i) {
                Vec2f seed = seeds.positions[i];
                if (seeds.space == SeedSpace2D::Data) {
                    seed = dataToWorld(field, seed);
                }

                Polyline2D line = trace(field, seed, params, i);
                if (line.vertices.size() >= params.minPoints) {
                    out.add(std::move(line));
                }
            }

            return out;
        }

    private:
        // One direction: the loop shared with 3D (integralLineCore.h).
        [[nodiscard]] static std::vector<LineVertex2D> traceOneDirection(
            const VectorField2D& field, const Vec2f seedWorld, const IntegralLineTrace2DParams& params,
            const float sign, LineEnd* end = nullptr)
        {
            const bool normalize = params.normalizeSamples;
            const auto sample = [&field, normalize](const Vec2f& p) { return sampleVelocity(field, p, normalize); };
            const auto steady = [&sample](const Vec2f& p, float) { return sample(p); };
            const bool rk4 = params.scheme == TraceIntegrationScheme2D::RK4;
            const lines::LoopParams loop{params.steps, params.stepSize, params.minVelocity, params.minProgressFraction,
                params.closeLoops};
            return lines::traceOneDirection<LineVertex2D, 2>(
                sample,
                [&](const Vec2f& x, const float h) {
                    return rk4 ? lines::rk4Step<2>(steady, x, 0.0f, h) : lines::eulerStep<2>(steady, x, 0.0f, h);
                },
                [&field](const Vec2f& p) { return insideDomain(field, p); }, seedWorld, loop, sign, end);
        }

        [[nodiscard]] static Vec2f dataToWorld(const VectorField2D& field, const Vec2f data)
        {
            const float u = std::clamp(data[0], 0.0f, 1.0f);
            const float v = std::clamp(data[1], 0.0f, 1.0f);
            return {
                field.domain.min[0] + u * field.domain.width(),
                field.domain.min[1] + v * field.domain.height(),
            };
        }

        [[nodiscard]] static bool insideDomain(const VectorField2D& field, const Vec2f p)
        {
            return p[0] >= field.domain.min[0] && p[0] <= field.domain.max[0] &&
                   p[1] >= field.domain.min[1] && p[1] <= field.domain.max[1];
        }

        [[nodiscard]] static Vec2f sampleVelocity(const VectorField2D& field, const Vec2f worldPos,
                                                  const bool normalize)
        {
            Vec2f v = sampleVelocityBilinear(field, worldPos);
            if (normalize) {
                const float l = length(v);
                if (l > 0.0f) {
                    v[0] /= l;
                    v[1] /= l;
                }
            }
            return v;
        }

        [[nodiscard]] static Vec2f sampleVelocityBilinear(const VectorField2D& field,
                                                          const Vec2f worldPos)
        {
            const float spanX = std::max(field.domain.width(), 1.0e-20f);
            const float spanY = std::max(field.domain.height(), 1.0e-20f);

            float u = (worldPos[0] - field.domain.min[0]) / spanX;
            float v = (worldPos[1] - field.domain.min[1]) / spanY;
            u = std::clamp(u, 0.0f, 1.0f);
            v = std::clamp(v, 0.0f, 1.0f);

            const float fx = u * static_cast<float>(field.dims[0] - 1);
            const float fy = v * static_cast<float>(field.dims[1] - 1);

            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, field.dims[0] - 1);
            const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, field.dims[1] - 1);
            const int x1 = std::clamp(x0 + 1, 0, field.dims[0] - 1);
            const int y1 = std::clamp(y0 + 1, 0, field.dims[1] - 1);

            const float tx = fx - static_cast<float>(x0);
            const float ty = fy - static_cast<float>(y0);

            const Vec2f v00 = field.at(x0, y0);
            const Vec2f v10 = field.at(x1, y0);
            const Vec2f v01 = field.at(x0, y1);
            const Vec2f v11 = field.at(x1, y1);

            const Vec2f a{lerp(v00[0], v10[0], tx), lerp(v00[1], v10[1], tx)};
            const Vec2f b{lerp(v01[0], v11[0], tx), lerp(v01[1], v11[1], tx)};
            return {lerp(a[0], b[0], ty), lerp(a[1], b[1], ty)};
        }

        [[nodiscard]] static float lerp(const float a, const float b, const float t)
        {
            return a + (b - a) * t;
        }

        [[nodiscard]] static float length(const Vec2f v)
        {
            return std::sqrt(v[0] * v[0] + v[1] * v[1]);
        }
    };
}
