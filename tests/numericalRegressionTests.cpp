// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Numerical regressions: the FTLE definition and its eigenvalue under strong stretching, the
// adaptive integrator's step control, axis ticks at the ends of double's range.

#include <cmath>
#include <iostream>
#include <limits>

#include "support/check.h"
#include "viz/algorithms/ftleComputer3d.h"
#include "viz/algorithms/odeIntegrator3d.h"
#include "viz/algorithms/pathlineTracer3d.h"
#include "viz/data/axisTicks.h"

using namespace vis;
using namespace vis::test;

namespace
{
    Vec3f tinySaddle(const Vec3f& p, float, const void*) { return {1.0e-3f * p[0], -1.0e-3f * p[1], 0.0f}; }
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "FTLE\n";
    {
        // u = (x, -y, 0): the flow map stretches x by e^T, so the FTLE is exactly 1.
        const TimeVaryingSampler3D saddle = [](const Vec3f& p, float) { return Vec3f{p[0], -p[1], 0.0f}; };
        FTLEParams params;
        params.resolution = {21, 21, 5};
        params.integrationTime = 0.1f;   // short, so the middle of the grid stays inside
        params.stepsPerUnitTime = 100;
        const auto result = FTLEComputer3D::compute(saddle, Domain3D{{-1, -1, -1}, {1, 1, 1}}, params);
        const float centre = result.volume.at(10, 10, 2);
        check(near(centre, 1.0f, 1.0e-3f), "a linear saddle (rate 1) has FTLE 1, not 1/2");
    }
    {
        // Shear x' = 1e4 y: lambda_max is about 1e8, whose cube overflows float.
        const TimeVaryingSampler3D shear = [](const Vec3f& p, float) { return Vec3f{1.0e4f * p[1], 0.0f, 0.0f}; };
        FTLEParams params;
        params.resolution = {5, 11, 3};
        params.integrationTime = 1.0f;
        const auto result = FTLEComputer3D::compute(shear, Domain3D{{-1.0e5f, -1, -1}, {1.0e5f, 1, 1}}, params);
        const float value = result.volume.at(2, 7, 1);
        check(std::isfinite(value) && near(value, std::log(1.0e4f), 1.0e-2f),
            "strong shear (flow-map gradient 1e4): FTLE is ln(1e4)");
    }
    {
        // Slower than minVelocity everywhere: nothing may move, normalized or not.
        AnalyticVectorField3D field;
        field.domain = Domain3D{{-1, -1, -1}, {1, 1, 1}};
        field.sampleFn = &tinySaddle;
        FTLEParams params;
        params.resolution = {9, 9, 3};
        params.integrationTime = 0.2f;
        params.minVelocity = 1.0e-2f;
        params.normalizeSamples = true;
        const auto result = FTLEComputer3D::compute(field, params);
        check(!result.volume.data.empty() && result.maxValue == 0.0f,
            "an analytic field below minVelocity stays put though samples are normalized");
    }

    std::cout << "\nDormand-Prince step control\n";
    {
        const DormandPrince45Integrator3D dp45;
        OdeStepParams3D params;
        params.minStepSize = 0.1f;
        params.maxStepSize = 1.0f;
        const TimedSampler3D wild = [](const Vec3f&, const float t) { return Vec3f{10.0f * std::cos(40.0f * t), 0.0f, 0.0f}; };
        const auto big = dp45.step(wild, {0, 0, 0}, 0.0f, 0.4f, params);
        check(big.error > params.tolerance && !big.accepted && near(big.hNext, 0.1f, 1.0e-6f),
            "a failed step above the minimum is rejected even when the retry clamps to the minimum");
        const auto small = dp45.step(wild, {0, 0, 0}, 0.0f, 0.1f, params);
        check(small.error > params.tolerance && small.accepted, "at the minimum step it is accepted, so the trace moves on");
        const auto backward = dp45.step(wild, {0, 0, 0}, 0.0f, -0.4f, params);
        check(!backward.accepted && near(backward.hNext, -0.1f, 1.0e-6f), "the same backward");

        const float nan = std::numeric_limits<float>::quiet_NaN();
        const TimedSampler3D hole = [nan](const Vec3f& p, float) { return p[0] > 0.5f ? Vec3f{nan, nan, nan} : Vec3f{1.0f, 0.0f, 0.0f}; };
        const auto failed = dp45.step(hole, {0.6f, 0, 0}, 0.0f, 0.1f, params);
        check(!failed.accepted && failed.hNext == 0.0f && failed.xNext[0] == 0.6f,
            "NaN samples fail the step (hNext 0) and leave the position alone");

        PathlineTraceParams trace;
        trace.maxSteps = 100000;
        trace.maxTimeSpan = 1.0e6f;
        const auto line = PathlineTracer3D{}.trace(hole, Domain3D{{-1, -1, -1}, {1, 1, 1}}, Vec3f{0, 0, 0}, trace);
        bool finite = !line.vertices.empty();
        for (const auto& v : line.vertices) {
            finite = finite && std::isfinite(v.position[0]) && v.position[0] <= 0.5f;
        }
        check(finite && line.vertices.size() < 1000 && line.endForward == LineEnd::SlowSample,
            "a pathline running into NaN data ends there instead of spinning to the step limit");
    }

    std::cout << "\naxis ticks at the ends of double\n";
    {
        const double huge = std::numeric_limits<double>::max();
        const auto whole = niceTicks(-huge, huge);
        bool finite = !whole.ticks.empty() && whole.ticks.size() <= 12;
        for (const auto& tick : whole.ticks) {
            finite = finite && std::isfinite(tick.value) && tick.position >= 0.0f && tick.position <= 1.0f;
        }
        check(finite, "the whole of double: a few finite ticks (high - low overflows)");

        const auto denormal = niceTicks(0.0, std::numeric_limits<double>::denorm_min());
        check(denormal.ticks.size() == 1 && denormal.step == 0.0, "a range whose step underflows: one tick");

        const auto narrow = niceTicks(1.0e300, std::nextafter(1.0e300, 2.0e300));
        check(!narrow.ticks.empty() && narrow.ticks.size() <= 100 && std::isfinite(narrow.ticks.front().value),
            "one ulp at 1e300: no runaway tick count");

        check(niceTicks(0.0, 1.0).ticks.size() == 6 && niceTicks(273.15, 310.0).ticks.size() == 4, "ordinary ranges are unchanged");
    }

    return finish("numericalRegression");
}
