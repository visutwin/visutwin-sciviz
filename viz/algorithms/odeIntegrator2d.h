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
#include "integralLineCore.h"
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
            OdeStepResult2D r;
            r.xNext = lines::eulerStep<2>([&f](const Vec2f& p, float) { return f(p); }, x, 0.0f, h);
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
            OdeStepResult2D r;
            r.xNext = lines::rk4Step<2>([&f](const Vec2f& p, float) { return f(p); }, x, 0.0f, h);
            r.hNext = h;
            return r;
        }

        [[nodiscard]] const char* name() const override { return "RK4"; }
    };

} // namespace vis
