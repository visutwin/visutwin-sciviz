// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Abstract 2D ODE integrator — steady-field sibling of odeIntegrator3d.h.
// Only Euler and classical RK4 are provided; no 2D call site currently needs
// adaptive step control. Add DormandPrince45Integrator2D when one does.
//

#pragma once

#include <functional>

#include "../types/vectorTypes.h"
#include "odeIntegrator3d.h"  // for OdeStepParams3D reuse

namespace vis
{
    /// Steady 2D velocity sampler: v = f(x).
    /// 2D has no time-dependent callers yet, so we keep the sampler steady
    /// and skip the time argument from the 3D interface.
    using Sampler2D = std::function<Vec2f(const Vec2f&)>;

    struct OdeStepResult2D
    {
        Vec2f xNext{0.0f, 0.0f};
        float hNext    = 0.0f;
        bool  accepted = true;
    };

    /// 2D ODE integrator (Strategy).
    class IOdeIntegrator2D
    {
    public:
        virtual ~IOdeIntegrator2D() = default;

        [[nodiscard]] virtual OdeStepResult2D step(
            const Sampler2D& f,
            const Vec2f& x, float h) const = 0;

        [[nodiscard]] virtual const char* name() const = 0;
    };

    /// Explicit Euler: 1st-order, 1 eval/step.
    class EulerIntegrator2D final : public IOdeIntegrator2D
    {
    public:
        [[nodiscard]] OdeStepResult2D step(
            const Sampler2D& f, const Vec2f& x, const float h) const override
        {
            const Vec2f k1 = f(x);
            OdeStepResult2D r;
            r.xNext = {x[0] + h * k1[0], x[1] + h * k1[1]};
            r.hNext = h;
            return r;
        }

        [[nodiscard]] const char* name() const override { return "Euler"; }
    };

    /// Classical 4th-order Runge-Kutta: 4 evals/step.
    class RK4Integrator2D final : public IOdeIntegrator2D
    {
    public:
        [[nodiscard]] OdeStepResult2D step(
            const Sampler2D& f, const Vec2f& x, const float h) const override
        {
            const float h2 = h * 0.5f;

            const Vec2f k1 = f(x);
            const Vec2f p1{x[0] + k1[0] * h2, x[1] + k1[1] * h2};

            const Vec2f k2 = f(p1);
            const Vec2f p2{x[0] + k2[0] * h2, x[1] + k2[1] * h2};

            const Vec2f k3 = f(p2);
            const Vec2f p3{x[0] + k3[0] * h, x[1] + k3[1] * h};

            const Vec2f k4 = f(p3);

            OdeStepResult2D r;
            r.xNext = {
                x[0] + (k1[0] + 2.0f * (k2[0] + k3[0]) + k4[0]) * h / 6.0f,
                x[1] + (k1[1] + 2.0f * (k2[1] + k3[1]) + k4[1]) * h / 6.0f,
            };
            r.hNext = h;
            return r;
        }

        [[nodiscard]] const char* name() const override { return "RK4"; }
    };

} // namespace vis
