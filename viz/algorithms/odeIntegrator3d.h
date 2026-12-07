// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// ODE integrators (Euler, RK2, RK4, Dormand-Prince 4(5)) shared by the streamline, pathline,
// streakline and FTLE algorithms. The sampler is always time-aware, v = f(x, t).
//

#pragma once

#include <algorithm>
#include <cmath>
#include <functional>

#include "../types/vectorTypes.h"
#include "integralLineCore.h"

namespace vis
{
    /// v = f(x, t); steady fields ignore `t`.
    using TimedSampler3D = std::function<Vec3f(const Vec3f&, float)>;

    struct OdeStepResult3D
    {
        Vec3f xNext{0.0f, 0.0f, 0.0f};
        float tNext    = 0.0f;           ///< t + h.
        float hNext    = 0.0f;           ///< Suggested next step size.
        float error    = 0.0f;           ///< Local error estimate (adaptive only).
        bool  accepted = true;           ///< If false, retry with hNext (0: failed, do not retry).
    };

    /// Used by adaptive integrators only; the caller enforces step bounds for fixed-step ones.
    struct OdeStepParams3D
    {
        float tolerance    = 1.0e-5f;   ///< Local error tolerance.
        float safetyFactor = 0.9f;      ///< Step-size safety factor (0 < S < 1).
        float minStepSize  = 1.0e-6f;   ///< Minimum |h| allowed.
        float maxStepSize  = 1.0f;      ///< Maximum |h| allowed.
    };

    /// Stateless; step() is const so one instance can be shared across particles without locks.
    class IOdeIntegrator3D
    {
    public:
        virtual ~IOdeIntegrator3D() = default;

        /// One step from (x, t) with step h (negative integrates backward). Adaptive integrators
        /// may return accepted=false when the error exceeds the tolerance; retry with result.hNext.
        [[nodiscard]] virtual OdeStepResult3D step(
            const TimedSampler3D& f,
            const Vec3f& x, float t, float h,
            const OdeStepParams3D& params) const = 0;

        [[nodiscard]] virtual bool isAdaptive() const { return false; }

        /// "Euler", "RK2", "RK4", "DormandPrince45".
        [[nodiscard]] virtual const char* name() const = 0;
    };

    /// Explicit Euler.
    class EulerIntegrator3D final : public IOdeIntegrator3D
    {
    public:
        [[nodiscard]] OdeStepResult3D step(
            const TimedSampler3D& f,
            const Vec3f& x, const float t, const float h,
            const OdeStepParams3D& /*params*/) const override
        {
            OdeStepResult3D r;
            r.xNext = lines::eulerStep<3>(f, x, t, h);
            r.tNext = t + h;
            r.hNext = h;
            return r;
        }

        [[nodiscard]] const char* name() const override { return "Euler"; }
    };

    /// Midpoint RK2.
    class RK2Integrator3D final : public IOdeIntegrator3D
    {
    public:
        [[nodiscard]] OdeStepResult3D step(
            const TimedSampler3D& f,
            const Vec3f& x, const float t, const float h,
            const OdeStepParams3D& /*params*/) const override
        {
            OdeStepResult3D r;
            r.xNext = lines::midpointStep<3>(f, x, t, h);
            r.tNext = t + h;
            r.hNext = h;
            return r;
        }

        [[nodiscard]] const char* name() const override { return "RK2"; }
    };

    /// Classical RK4, time-coupled (stages at t, t + h/2, t + h/2, t + h).
    class RK4Integrator3D final : public IOdeIntegrator3D
    {
    public:
        [[nodiscard]] OdeStepResult3D step(
            const TimedSampler3D& f,
            const Vec3f& x, const float t, const float h,
            const OdeStepParams3D& /*params*/) const override
        {
            OdeStepResult3D r;
            r.xNext = lines::rk4Step<3>(f, x, t, h);
            r.tNext = t + h;
            r.hNext = h;
            return r;
        }

        [[nodiscard]] const char* name() const override { return "RK4"; }
    };

    /// Adaptive Dormand-Prince RK4(5), embedded error estimate; a step whose error exceeds
    /// `params.tolerance` is rejected (retry with `result.hNext`).
    /// Dormand & Prince, "A family of embedded Runge-Kutta formulae" (1980).
    class DormandPrince45Integrator3D final : public IOdeIntegrator3D
    {
    public:
        [[nodiscard]] bool isAdaptive() const override { return true; }
        [[nodiscard]] const char* name() const override { return "DormandPrince45"; }

        [[nodiscard]] OdeStepResult3D step(
            const TimedSampler3D& f,
            const Vec3f& x, const float t, const float h,
            const OdeStepParams3D& params) const override
        {
            // Butcher tableau
            constexpr float c2 = 1.0f / 5.0f;
            constexpr float c3 = 3.0f / 10.0f;
            constexpr float c4 = 4.0f / 5.0f;
            constexpr float c5 = 8.0f / 9.0f;

            constexpr float a21 =  1.0f / 5.0f;
            constexpr float a31 =  3.0f / 40.0f;
            constexpr float a32 =  9.0f / 40.0f;
            constexpr float a41 =  44.0f / 45.0f;
            constexpr float a42 = -56.0f / 15.0f;
            constexpr float a43 =  32.0f / 9.0f;
            constexpr float a51 =  19372.0f / 6561.0f;
            constexpr float a52 = -25360.0f / 2187.0f;
            constexpr float a53 =  64448.0f / 6561.0f;
            constexpr float a54 = -212.0f / 729.0f;
            constexpr float a61 =  9017.0f / 3168.0f;
            constexpr float a62 = -355.0f / 33.0f;
            constexpr float a63 =  46732.0f / 5247.0f;
            constexpr float a64 =  49.0f / 176.0f;
            constexpr float a65 = -5103.0f / 18656.0f;

            // 5th-order weights (b_i) — the propagated solution.
            constexpr float b1 =  35.0f / 384.0f;
            constexpr float b3 =  500.0f / 1113.0f;
            constexpr float b4 =  125.0f / 192.0f;
            constexpr float b5 = -2187.0f / 6784.0f;
            constexpr float b6 =  11.0f / 84.0f;

            // Error weights: e_i = b_i - b_i* (5th minus 4th order).
            constexpr float e1 =  35.0f / 384.0f    -  5179.0f / 57600.0f;
            constexpr float e3 =  500.0f / 1113.0f  -  7571.0f / 16695.0f;
            constexpr float e4 =  125.0f / 192.0f   -   393.0f / 640.0f;
            constexpr float e5 = -2187.0f / 6784.0f - (-92097.0f / 339200.0f);
            constexpr float e6 =  11.0f / 84.0f     -   187.0f / 2100.0f;
            constexpr float e7 =  0.0f              -     1.0f / 40.0f;

            const Vec3f k1 = f(x, t);
            const Vec3f p2 = axpy(x, k1, h * a21);
            const Vec3f k2 = f(p2, t + c2 * h);

            const Vec3f p3 = axpy2(x, k1, h * a31, k2, h * a32);
            const Vec3f k3 = f(p3, t + c3 * h);

            const Vec3f p4 = axpy3(x, k1, h * a41, k2, h * a42, k3, h * a43);
            const Vec3f k4 = f(p4, t + c4 * h);

            const Vec3f p5 = axpy4(x, k1, h * a51, k2, h * a52, k3, h * a53, k4, h * a54);
            const Vec3f k5 = f(p5, t + c5 * h);

            const Vec3f p6 = axpy5(x, k1, h * a61, k2, h * a62, k3, h * a63,
                                      k4, h * a64, k5, h * a65);
            const Vec3f k6 = f(p6, t + h);

            const Vec3f y5 = {
                x[0] + h * (b1 * k1[0] + b3 * k3[0] + b4 * k4[0] + b5 * k5[0] + b6 * k6[0]),
                x[1] + h * (b1 * k1[1] + b3 * k3[1] + b4 * k4[1] + b5 * k5[1] + b6 * k6[1]),
                x[2] + h * (b1 * k1[2] + b3 * k3[2] + b4 * k4[2] + b5 * k5[2] + b6 * k6[2]),
            };

            // FSAL stage: recomputed each step, not reused as the next k1.
            const Vec3f k7 = f(y5, t + h);

            const Vec3f errVec = {
                h * (e1 * k1[0] + e3 * k3[0] + e4 * k4[0] + e5 * k5[0] + e6 * k6[0] + e7 * k7[0]),
                h * (e1 * k1[1] + e3 * k3[1] + e4 * k4[1] + e5 * k5[1] + e6 * k6[1] + e7 * k7[1]),
                h * (e1 * k1[2] + e3 * k3[2] + e4 * k4[2] + e5 * k5[2] + e6 * k6[2] + e7 * k7[2]),
            };
            const float err = std::sqrt(errVec[0] * errVec[0]
                                      + errVec[1] * errVec[1]
                                      + errVec[2] * errVec[2]);

            OdeStepResult3D r;
            r.xNext = y5;
            r.tNext = t + h;
            r.error = err;

            // NaN or infinite samples: fail the step; shrinking h cannot fix it.
            if (!std::isfinite(err)) {
                r.xNext = x;
                r.tNext = t;
                r.hNext = 0.0f;
                r.accepted = false;
                return r;
            }

            if (err < 1.0e-30f) {
                // Zero error: accept and grow.
                r.hNext = clampSignedMagnitude(h * 2.0f, params.minStepSize, params.maxStepSize);
                r.accepted = true;
                return r;
            }

            // Optimal factor for a 5th-order method: S * (tol/err)^(1/5).
            const float ratio  = params.tolerance / err;
            const float factor = std::clamp(params.safetyFactor * std::pow(ratio, 0.2f),
                                            0.2f, 5.0f);

            if (err <= params.tolerance) {
                r.hNext = clampSignedMagnitude(h * factor, params.minStepSize, params.maxStepSize);
                r.accepted = true;
                return r;
            }

            // Reject; a step already at the minimum is accepted, to avoid looping at a stagnation point.
            r.hNext = clampSignedMagnitude(h * std::max(factor, 0.2f),
                                           params.minStepSize, params.maxStepSize);
            r.accepted = std::abs(h) <= params.minStepSize * 1.01f;
            return r;
        }

    private:
        // x + sum_i k_i * s_i
        [[nodiscard]] static Vec3f axpy(const Vec3f& x, const Vec3f& k, float s)
        {
            return {x[0] + k[0] * s, x[1] + k[1] * s, x[2] + k[2] * s};
        }

        [[nodiscard]] static Vec3f axpy2(const Vec3f& x,
            const Vec3f& k1, float s1, const Vec3f& k2, float s2)
        {
            return {x[0] + k1[0] * s1 + k2[0] * s2,
                    x[1] + k1[1] * s1 + k2[1] * s2,
                    x[2] + k1[2] * s1 + k2[2] * s2};
        }

        [[nodiscard]] static Vec3f axpy3(const Vec3f& x,
            const Vec3f& k1, float s1, const Vec3f& k2, float s2,
            const Vec3f& k3, float s3)
        {
            return {x[0] + k1[0] * s1 + k2[0] * s2 + k3[0] * s3,
                    x[1] + k1[1] * s1 + k2[1] * s2 + k3[1] * s3,
                    x[2] + k1[2] * s1 + k2[2] * s2 + k3[2] * s3};
        }

        [[nodiscard]] static Vec3f axpy4(const Vec3f& x,
            const Vec3f& k1, float s1, const Vec3f& k2, float s2,
            const Vec3f& k3, float s3, const Vec3f& k4, float s4)
        {
            return {x[0] + k1[0] * s1 + k2[0] * s2 + k3[0] * s3 + k4[0] * s4,
                    x[1] + k1[1] * s1 + k2[1] * s2 + k3[1] * s3 + k4[1] * s4,
                    x[2] + k1[2] * s1 + k2[2] * s2 + k3[2] * s3 + k4[2] * s4};
        }

        [[nodiscard]] static Vec3f axpy5(const Vec3f& x,
            const Vec3f& k1, float s1, const Vec3f& k2, float s2,
            const Vec3f& k3, float s3, const Vec3f& k4, float s4,
            const Vec3f& k5, float s5)
        {
            return {x[0] + k1[0] * s1 + k2[0] * s2 + k3[0] * s3 + k4[0] * s4 + k5[0] * s5,
                    x[1] + k1[1] * s1 + k2[1] * s2 + k3[1] * s3 + k4[1] * s4 + k5[1] * s5,
                    x[2] + k1[2] * s1 + k2[2] * s2 + k3[2] * s3 + k4[2] * s4 + k5[2] * s5};
        }

        /// Clamp |h| to [minMag, maxMag] while preserving sign.
        [[nodiscard]] static float clampSignedMagnitude(float h, float minMag, float maxMag)
        {
            const float sign = (h >= 0.0f) ? 1.0f : -1.0f;
            const float mag  = std::clamp(std::abs(h), minMag, maxMag);
            return sign * mag;
        }
    };

} // namespace vis
