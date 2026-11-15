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
#include "integralLineCore.h"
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

    /// What a step size is measured in.
    enum class StepUnit3D
    {
        Length,         ///< A distance (times the sample's speed, unless samples are normalized).
        CellLength      ///< A fraction of the grid cell the step starts in (its diagonal).
    };

    struct IntegralLineTrace3DParams
    {
        int steps = 200;
        float stepSize = 0.01f;
        /// With CellLength, stepSize is a fraction of the cell the step starts in (0.5: two
        /// steps to a cell), so a line takes small steps where the grid is fine and large ones
        /// where it is coarse: what a stretched curvilinear grid or a refined mesh needs, where
        /// no one length suits every cell. Needs `cellLength`, which trace(IVectorField3D) sets;
        /// without it (or where the field has no cells) a step is a length.
        StepUnit3D stepUnit = StepUnit3D::Length;
        /// The size of the grid cell at a position (IVectorField3D::cellLengthAt), 0 for none.
        std::function<float(const Vec3f&)> cellLength;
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
                    line.vertices = traceOneDirection(sampler, domain, seedWorld, cfg, +1.0f, &line.endForward);
                    break;
                case TraceDirection3D::Backward:
                    line.vertices = traceOneDirection(sampler, domain, seedWorld, cfg, -1.0f, &line.endBackward);
                    break;
                case TraceDirection3D::Bidirectional:
                default: {
                    auto forward = traceOneDirection(sampler, domain, seedWorld, cfg, +1.0f, &line.endForward);
                    if (line.endForward == LineEnd::Closed) {
                        line.vertices = std::move(forward);   // the loop: the backward trace would retrace it
                        break;
                    }
                    line.vertices = lines::joinHalves(
                        traceOneDirection(sampler, domain, seedWorld, cfg, -1.0f, &line.endBackward), forward,
                        &line.seedVertex);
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
            return trace(sampler, field.domain, seedWorld, withCells(field, params), seedIndex);
        }

        [[nodiscard]] LineSet3D trace(const VectorField3D& field, const SeedSet3D& seeds,
                                      const IntegralLineTrace3DParams& params) const
        {
            if (!field.valid()) {
                return LineSet3D{};
            }
            auto sampler = makeSampler(field, params.normalizeSamples);
            return trace(sampler, field.domain, seeds, withCells(field, params));
        }

        // ── Any field, through its interface ────────────────────────────

        /// Traces on any vector field (a rectilinear, curvilinear or unstructured grid among
        /// them). For a step in cell lengths the field's own cells are asked.
        [[nodiscard]] Polyline3D trace(const IVectorField3D& field, const Vec3f& seedWorld,
                                       const IntegralLineTrace3DParams& params, const size_t seedIndex = 0) const
        {
            if (!field.isValid()) {
                return Polyline3D{};
            }
            return trace(makeSampler(field, params.normalizeSamples), field.bounds(), seedWorld, withCells(field, params), seedIndex);
        }

        [[nodiscard]] LineSet3D trace(const IVectorField3D& field, const SeedSet3D& seeds,
                                      const IntegralLineTrace3DParams& params) const
        {
            if (!field.isValid()) {
                return LineSet3D{};
            }
            return trace(makeSampler(field, params.normalizeSamples), field.bounds(), seeds, withCells(field, params));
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

        [[nodiscard]] static VelocitySampler3D makeSampler(const IVectorField3D& field, const bool normalize)
        {
            return [&field, normalize](const Vec3f& pos) -> Vec3f {
                Vec3f v = field.sampleAt(pos);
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

        /// The params with the field's cells to measure steps by, when none were given.
        [[nodiscard]] static IntegralLineTrace3DParams withCells(const IVectorField3D& field, IntegralLineTrace3DParams params)
        {
            if (params.stepUnit == StepUnit3D::CellLength && !params.cellLength) {
                params.cellLength = [&field](const Vec3f& pos) { return field.cellLengthAt(pos); };
            }
            return params;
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

        // ── One direction: the shared loop (integralLineCore.h) ───────────

        [[nodiscard]] static std::vector<LineVertex3D> traceOneDirection(
            const VelocitySampler3D& sampler, const Domain3D& domain,
            const Vec3f& seedWorld, const IntegralLineTrace3DParams& params,
            const float sign, LineEnd* end = nullptr)
        {
            const auto steady = [&sampler](const Vec3f& p, float) { return sampler(p); };
            const bool rk4 = params.scheme == TraceIntegrationScheme3D::RK4;
            const lines::LoopParams loop{params.steps, params.stepSize, params.minVelocity, params.minProgressFraction,
                params.closeLoops};
            const auto step = [&](const Vec3f& x, const float h) {
                return rk4 ? lines::rk4Step<3>(steady, x, 0.0f, h) : lines::eulerStep<3>(steady, x, 0.0f, h);
            };
            const auto inside = [&domain](const Vec3f& x) { return domain.contains(x); };
            if (params.stepUnit == StepUnit3D::CellLength && params.cellLength) {
                return lines::traceOneDirection<LineVertex3D, 3>(sampler, step, inside, seedWorld, loop, sign, end, params.cellLength);
            }
            return lines::traceOneDirection<LineVertex3D, 3>(sampler, step, inside, seedWorld, loop, sign, end);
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
