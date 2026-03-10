//
// 3D pathline tracer with Dormand-Prince RK4(5) adaptive integration.
//
// Pathlines trace particle trajectories through time-varying velocity fields:
//   dx/dt = v(x(t), t)
//
// Unlike streamlines (which integrate with time frozen), pathlines advance
// physical time with each integration step, so the velocity field may change
// as the particle moves.
//
// Supports:
//   - Fixed-step RK4 (same as IntegralLineTracer3D but time-coupled)
//   - Adaptive Dormand-Prince RK4(5) with error-controlled step sizing
//   - Forward, backward, and bidirectional tracing
//   - Both analytic and cache-backed discrete time-varying fields
//
// References:
//   - Dormand & Prince, "A family of embedded Runge-Kutta formulae" (1980)
//   - McLoughlin et al., "Over Two Decades of Integration-Based, Geometric
//     Flow Visualization" (2010) — Table 1: pathline vs streamline
//   - VTK vtkParticlePathFilter / vtkStreamTracer internals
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

namespace vis
{
    // ── Integration scheme ──────────────────────────────────────────────

    enum class PathlineIntegrationScheme
    {
        RK4,                ///< Fixed-step classical RK4 (time-coupled).
        DormandPrince45     ///< Adaptive Dormand-Prince RK4(5).
    };

    // ── Parameters ──────────────────────────────────────────────────────

    struct PathlineTraceParams
    {
        /// Maximum number of integration steps.
        int maxSteps = 500;

        /// Initial step size (in time units).
        /// For RK4: used as fixed step size.
        /// For Dormand-Prince: used as initial step, then adapted.
        float initialStepSize = 0.05f;

        /// Minimum step size for adaptive integrators.
        float minStepSize = 1.0e-6f;

        /// Maximum step size for adaptive integrators.
        float maxStepSize = 1.0f;

        /// Local error tolerance for adaptive step control.
        /// Smaller values give more accurate trajectories but use more steps.
        float tolerance = 1.0e-5f;

        /// Safety factor for adaptive step sizing (0 < S < 1).
        float safetyFactor = 0.9f;

        /// Minimum velocity magnitude below which tracing stops (stagnation).
        float minVelocity = 1.0e-8f;

        /// Minimum number of points for a valid pathline.
        size_t minPoints = 2;

        /// Integration scheme.
        PathlineIntegrationScheme scheme = PathlineIntegrationScheme::DormandPrince45;

        /// Tracing direction in time.
        TraceDirection3D direction = TraceDirection3D::Forward;

        /// Whether to normalize velocity samples (unit-speed pathlines).
        bool normalizeSamples = false;

        /// Start time for the pathline.  Particles are seeded at this time.
        float startTime = 0.0f;

        /// Maximum integration time span (absolute).
        /// Tracing stops when |t - startTime| > maxTimeSpan.
        float maxTimeSpan = 48.0f;
    };

    // ── PathlineTracer3D ────────────────────────────────────────────────

    class PathlineTracer3D
    {
    public:
        // ── Trace single seed ────────────────────────────────────────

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
                    line.vertices = traceOneDirection(sampler, domain, seedWorld, cfg, +1.0f);
                    break;
                case TraceDirection3D::Backward:
                    line.vertices = traceOneDirection(sampler, domain, seedWorld, cfg, -1.0f);
                    break;
                case TraceDirection3D::Bidirectional:
                default: {
                    auto backward = traceOneDirection(sampler, domain, seedWorld, cfg, -1.0f);
                    auto forward  = traceOneDirection(sampler, domain, seedWorld, cfg, +1.0f);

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

        // ── Trace from seed set ──────────────────────────────────────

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

        // ── Convenience: trace with AnalyticVectorField3D ────────────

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
        // ── Core integration loop ────────────────────────────────────

        [[nodiscard]] static std::vector<LineVertex3D> traceOneDirection(
            const TimeVaryingSampler3D& sampler,
            const Domain3D& domain,
            const Vec3f& seedWorld,
            const PathlineTraceParams& params,
            float sign)
        {
            std::vector<LineVertex3D> out;
            if (!domain.contains(seedWorld)) return out;

            Vec3f pos = seedWorld;
            float t   = params.startTime;

            Vec3f v = sampler(pos, t);
            float speed = vecLength(v);
            if (speed < params.minVelocity) return out;

            out.push_back(LineVertex3D{
                .position = pos, .velocity = v, .speed = speed, .time = t});

            float h = sign * params.initialStepSize;

            for (int step = 0; step < params.maxSteps; ++step) {
                // Check time bounds
                const float elapsed = std::abs(t - params.startTime);
                if (elapsed >= params.maxTimeSpan) break;

                // Clamp step to not exceed maxTimeSpan
                const float remaining = params.maxTimeSpan - elapsed;
                if (std::abs(h) > remaining) {
                    h = sign * remaining;
                }

                Vec3f nextPos;
                float nextT;
                bool accepted;

                if (params.scheme == PathlineIntegrationScheme::DormandPrince45) {
                    accepted = stepDormandPrince(
                        sampler, pos, t, h, params,
                        nextPos, nextT, h);
                } else {
                    // Fixed-step RK4
                    nextPos = advectRk4(sampler, pos, t, h);
                    nextT = t + h;
                    accepted = true;
                }

                if (!accepted) {
                    // Step was rejected and h was reduced — retry
                    continue;
                }

                if (!domain.contains(nextPos)) break;

                const Vec3f nextV = sampler(nextPos, nextT);
                const float nextSpeed = vecLength(nextV);
                if (nextSpeed < params.minVelocity) break;

                pos = nextPos;
                t   = nextT;
                out.push_back(LineVertex3D{
                    .position = pos, .velocity = nextV,
                    .speed = nextSpeed, .time = t});
            }

            return out;
        }

        // ── Fixed-step RK4 (time-coupled) ────────────────────────────
        //
        // Classical 4th-order Runge-Kutta where each stage evaluates
        // the velocity field at an advanced time:
        //   k1 = v(x, t)
        //   k2 = v(x + h/2*k1, t + h/2)
        //   k3 = v(x + h/2*k2, t + h/2)
        //   k4 = v(x + h*k3,   t + h)

        [[nodiscard]] static Vec3f advectRk4(
            const TimeVaryingSampler3D& sampler,
            const Vec3f& pos, float t, float h)
        {
            const float h2 = h * 0.5f;

            const Vec3f k1 = sampler(pos, t);
            const Vec3f p1 = {pos[0] + k1[0]*h2, pos[1] + k1[1]*h2, pos[2] + k1[2]*h2};

            const Vec3f k2 = sampler(p1, t + h2);
            const Vec3f p2 = {pos[0] + k2[0]*h2, pos[1] + k2[1]*h2, pos[2] + k2[2]*h2};

            const Vec3f k3 = sampler(p2, t + h2);
            const Vec3f p3 = {pos[0] + k3[0]*h, pos[1] + k3[1]*h, pos[2] + k3[2]*h};

            const Vec3f k4 = sampler(p3, t + h);

            return {
                pos[0] + (k1[0] + 2.0f*(k2[0]+k3[0]) + k4[0]) * h / 6.0f,
                pos[1] + (k1[1] + 2.0f*(k2[1]+k3[1]) + k4[1]) * h / 6.0f,
                pos[2] + (k1[2] + 2.0f*(k2[2]+k3[2]) + k4[2]) * h / 6.0f
            };
        }

        // ── Dormand-Prince RK4(5) adaptive step ─────────────────────
        //
        // Embedded 4th/5th order pair for local error estimation.
        // Butcher tableau (Dormand & Prince, 1980):
        //
        //   c  |  A
        //   ---|--------
        //   0  |
        //  1/5 | 1/5
        //  3/10| 3/40       9/40
        //  4/5 | 44/45      -56/15       32/9
        //  8/9 | 19372/6561 -25360/2187  64448/6561  -212/729
        //  1   | 9017/3168  -355/33      46732/5247   49/176    -5103/18656
        //  1   | 35/384     0            500/1113     125/192   -2187/6784    11/84
        //      |
        //  y4  | 5179/57600 0            7571/16695   393/640   -92097/339200 187/2100  1/40
        //
        // The 5th-order solution is used as the propagated value;
        // the difference between 4th and 5th order gives the error estimate.

        [[nodiscard]] static bool stepDormandPrince(
            const TimeVaryingSampler3D& sampler,
            const Vec3f& pos, float t, float h,
            const PathlineTraceParams& params,
            Vec3f& outPos, float& outT, float& outH)
        {
            // ── Butcher tableau coefficients ─────────────────────────
            // Nodes (c_i)
            constexpr float c2 = 1.0f / 5.0f;
            constexpr float c3 = 3.0f / 10.0f;
            constexpr float c4 = 4.0f / 5.0f;
            constexpr float c5 = 8.0f / 9.0f;
            // c6 = 1, c7 = 1

            // Matrix (a_ij)
            constexpr float a21 = 1.0f / 5.0f;
            constexpr float a31 = 3.0f / 40.0f;
            constexpr float a32 = 9.0f / 40.0f;
            constexpr float a41 = 44.0f / 45.0f;
            constexpr float a42 = -56.0f / 15.0f;
            constexpr float a43 = 32.0f / 9.0f;
            constexpr float a51 = 19372.0f / 6561.0f;
            constexpr float a52 = -25360.0f / 2187.0f;
            constexpr float a53 = 64448.0f / 6561.0f;
            constexpr float a54 = -212.0f / 729.0f;
            constexpr float a61 = 9017.0f / 3168.0f;
            constexpr float a62 = -355.0f / 33.0f;
            constexpr float a63 = 46732.0f / 5247.0f;
            constexpr float a64 = 49.0f / 176.0f;
            constexpr float a65 = -5103.0f / 18656.0f;

            // 5th-order weights (b_i) — used as the propagated solution
            constexpr float b1 = 35.0f / 384.0f;
            // b2 = 0
            constexpr float b3 = 500.0f / 1113.0f;
            constexpr float b4 = 125.0f / 192.0f;
            constexpr float b5 = -2187.0f / 6784.0f;
            constexpr float b6 = 11.0f / 84.0f;

            // Error weights: e_i = b_i - b_i_star  (difference between 5th and 4th order)
            constexpr float e1 = 35.0f/384.0f   - 5179.0f/57600.0f;
            // e2 = 0
            constexpr float e3 = 500.0f/1113.0f - 7571.0f/16695.0f;
            constexpr float e4 = 125.0f/192.0f  - 393.0f/640.0f;
            constexpr float e5 = -2187.0f/6784.0f - (-92097.0f/339200.0f);
            constexpr float e6 = 11.0f/84.0f    - 187.0f/2100.0f;
            constexpr float e7 = 0.0f           - 1.0f/40.0f;

            // ── Compute 7 stages ─────────────────────────────────────
            const Vec3f k1 = sampler(pos, t);

            Vec3f p2 = addScaled(pos, k1, h * a21);
            const Vec3f k2 = sampler(p2, t + c2 * h);

            Vec3f p3 = addScaled3(pos, k1, h * a31, k2, h * a32);
            const Vec3f k3 = sampler(p3, t + c3 * h);

            Vec3f p4 = addScaled4(pos, k1, h*a41, k2, h*a42, k3, h*a43);
            const Vec3f k4 = sampler(p4, t + c4 * h);

            Vec3f p5 = addScaled5(pos, k1, h*a51, k2, h*a52, k3, h*a53, k4, h*a54);
            const Vec3f k5 = sampler(p5, t + c5 * h);

            Vec3f p6 = addScaled6(pos, k1, h*a61, k2, h*a62, k3, h*a63, k4, h*a64, k5, h*a65);
            const Vec3f k6 = sampler(p6, t + h);

            // 5th-order solution (the propagated value)
            const Vec3f y5 = {
                pos[0] + h * (b1*k1[0] + b3*k3[0] + b4*k4[0] + b5*k5[0] + b6*k6[0]),
                pos[1] + h * (b1*k1[1] + b3*k3[1] + b4*k4[1] + b5*k5[1] + b6*k6[1]),
                pos[2] + h * (b1*k1[2] + b3*k3[2] + b4*k4[2] + b5*k5[2] + b6*k6[2])
            };

            // 7th stage (FSAL — First Same As Last optimization:
            // k7 at the new point would be k1 of the next step)
            const Vec3f k7 = sampler(y5, t + h);

            // ── Error estimate ───────────────────────────────────────
            const Vec3f errVec = {
                h * (e1*k1[0] + e3*k3[0] + e4*k4[0] + e5*k5[0] + e6*k6[0] + e7*k7[0]),
                h * (e1*k1[1] + e3*k3[1] + e4*k4[1] + e5*k5[1] + e6*k6[1] + e7*k7[1]),
                h * (e1*k1[2] + e3*k3[2] + e4*k4[2] + e5*k5[2] + e6*k6[2] + e7*k7[2])
            };

            const float err = vecLength(errVec);

            if (err < 1.0e-30f) {
                // Error essentially zero — accept and grow step
                outPos = y5;
                outT   = t + h;
                outH   = std::clamp(h * 2.0f, signedMin(h, params.minStepSize),
                                    signedMax(h, params.maxStepSize));
                return true;
            }

            // ── Step size control ────────────────────────────────────
            // Optimal step factor: S * (tol / err)^(1/5)  [5th order]
            const float ratio = params.tolerance / err;
            const float factor = params.safetyFactor * std::pow(ratio, 0.2f);

            // Clamp growth/shrink factor
            const float clampedFactor = std::clamp(factor, 0.2f, 5.0f);

            if (err <= params.tolerance) {
                // Accept step, compute new step size
                outPos = y5;
                outT   = t + h;
                outH   = std::clamp(h * clampedFactor,
                                    signedMin(h, params.minStepSize),
                                    signedMax(h, params.maxStepSize));
                return true;
            } else {
                // Reject step, shrink h and signal retry
                float newH = h * std::max(clampedFactor, 0.2f);
                newH = std::clamp(newH, signedMin(h, params.minStepSize),
                                  signedMax(h, params.maxStepSize));

                // If step is already at minimum, accept it anyway to avoid
                // infinite loop.
                if (std::abs(newH) <= params.minStepSize * 1.01f) {
                    outPos = y5;
                    outT   = t + h;
                    outH   = newH;
                    return true;
                }

                outH = newH;
                return false;
            }
        }

        // ── Coordinate conversion ────────────────────────────────────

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

        // ── Vector math helpers ──────────────────────────────────────

        [[nodiscard]] static float vecLength(const Vec3f& v)
        {
            return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        }

        [[nodiscard]] static Vec3f addScaled(const Vec3f& base, const Vec3f& k, float s)
        {
            return {base[0]+k[0]*s, base[1]+k[1]*s, base[2]+k[2]*s};
        }

        [[nodiscard]] static Vec3f addScaled3(const Vec3f& base,
            const Vec3f& k1, float s1, const Vec3f& k2, float s2)
        {
            return {base[0]+k1[0]*s1+k2[0]*s2,
                    base[1]+k1[1]*s1+k2[1]*s2,
                    base[2]+k1[2]*s1+k2[2]*s2};
        }

        [[nodiscard]] static Vec3f addScaled4(const Vec3f& base,
            const Vec3f& k1, float s1, const Vec3f& k2, float s2,
            const Vec3f& k3, float s3)
        {
            return {base[0]+k1[0]*s1+k2[0]*s2+k3[0]*s3,
                    base[1]+k1[1]*s1+k2[1]*s2+k3[1]*s3,
                    base[2]+k1[2]*s1+k2[2]*s2+k3[2]*s3};
        }

        [[nodiscard]] static Vec3f addScaled5(const Vec3f& base,
            const Vec3f& k1, float s1, const Vec3f& k2, float s2,
            const Vec3f& k3, float s3, const Vec3f& k4, float s4)
        {
            return {base[0]+k1[0]*s1+k2[0]*s2+k3[0]*s3+k4[0]*s4,
                    base[1]+k1[1]*s1+k2[1]*s2+k3[1]*s3+k4[1]*s4,
                    base[2]+k1[2]*s1+k2[2]*s2+k3[2]*s3+k4[2]*s4};
        }

        [[nodiscard]] static Vec3f addScaled6(const Vec3f& base,
            const Vec3f& k1, float s1, const Vec3f& k2, float s2,
            const Vec3f& k3, float s3, const Vec3f& k4, float s4,
            const Vec3f& k5, float s5)
        {
            return {base[0]+k1[0]*s1+k2[0]*s2+k3[0]*s3+k4[0]*s4+k5[0]*s5,
                    base[1]+k1[1]*s1+k2[1]*s2+k3[1]*s3+k4[1]*s4+k5[1]*s5,
                    base[2]+k1[2]*s1+k2[2]*s2+k3[2]*s3+k4[2]*s4+k5[2]*s5};
        }

        /// Return ±minStep with the same sign as h.
        [[nodiscard]] static float signedMin(float h, float minStep)
        {
            return (h >= 0.0f) ? minStep : -minStep;
        }

        /// Return ±maxStep with the same sign as h.
        [[nodiscard]] static float signedMax(float h, float maxStep)
        {
            return (h >= 0.0f) ? maxStep : -maxStep;
        }
    };

} // namespace vis
