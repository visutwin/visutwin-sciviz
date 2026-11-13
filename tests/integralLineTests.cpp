// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// The 2D and 3D integral-line tracers and integrators share one core (integralLineCore.h): the
// steps, the loop and the ways a line ends. So a flow in the plane traced in 2D and the same
// flow in a 3D field traced in its z = 0 plane give the same line, point for point; and the
// steps match their textbook polynomials on dx/dt = -x, where one step of an order-p method
// multiplies x by the first p + 1 terms of exp(-h).

#include <cmath>
#include <iostream>

#include "support/check.h"
#include "viz/algorithms/integralLineTracer2d.h"
#include "viz/algorithms/integralLineTracer3d.h"
#include "viz/algorithms/odeIntegrator2d.h"
#include "viz/algorithms/odeIntegrator3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    constexpr int n = 33;

    /// (-y, x) on [-1, 1]^2, plus a shrink toward the origin of strength `sink`.
    VectorField2D plane(const float sink)
    {
        VectorField2D f;
        f.domain = {{-1.0f, -1.0f}, {1.0f, 1.0f}};
        f.resize({n, n});
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                const float px = -1.0f + 2.0f * x / (n - 1), py = -1.0f + 2.0f * y / (n - 1);
                f.at(x, y) = {-py - sink * px, px - sink * py};
            }
        }
        return f;
    }

    /// The same flow in every z-slice of [-1, 1]^3, no z component.
    VectorField3D space(const float sink)
    {
        VectorField3D f;
        f.domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        f.resize({n, n, 5});
        for (int z = 0; z < 5; ++z) {
            for (int y = 0; y < n; ++y) {
                for (int x = 0; x < n; ++x) {
                    const float px = -1.0f + 2.0f * x / (n - 1), py = -1.0f + 2.0f * y / (n - 1);
                    f.at(x, y, z) = {-py - sink * px, px - sink * py, 0.0f};
                }
            }
        }
        f.touch();
        return f;
    }

    /// The two lines are the same, point for point (z of the 3D one is 0).
    bool same(const Polyline2D& a, const Polyline3D& b, const float tolerance = 1e-5f)
    {
        if (a.vertices.size() != b.vertices.size() || a.vertices.empty()) return false;
        for (size_t i = 0; i < a.vertices.size(); ++i) {
            const auto& p = a.vertices[i].position;
            const auto& q = b.vertices[i].position;
            if (std::abs(p[0] - q[0]) > tolerance || std::abs(p[1] - q[1]) > tolerance || std::abs(q[2]) > tolerance ||
                std::abs(a.vertices[i].time - b.vertices[i].time) > tolerance) {
                return false;
            }
        }
        return true;
    }
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "2D and 3D trace alike\n";
    {
        const VectorField2D f2 = plane(0.0f);
        const VectorField3D f3 = space(0.0f);
        for (const bool rk4 : {true, false}) {
            for (const int way : {0, 1, 2}) {
                IntegralLineTrace2DParams p2;
                p2.steps = 150;
                p2.stepSize = 0.01f;
                p2.scheme = rk4 ? TraceIntegrationScheme2D::RK4 : TraceIntegrationScheme2D::Euler;
                p2.direction = way == 0 ? TraceDirection2D::Forward : way == 1 ? TraceDirection2D::Backward
                                                                               : TraceDirection2D::Bidirectional;
                IntegralLineTrace3DParams p3;
                p3.steps = p2.steps;
                p3.stepSize = p2.stepSize;
                p3.scheme = rk4 ? TraceIntegrationScheme3D::RK4 : TraceIntegrationScheme3D::Euler;
                p3.direction = way == 0 ? TraceDirection3D::Forward : way == 1 ? TraceDirection3D::Backward
                                                                               : TraceDirection3D::Bidirectional;
                const auto a = IntegralLineTracer2D{}.trace(f2, Vec2f{0.4f, 0.1f}, p2);
                const auto b = IntegralLineTracer3D{}.trace(f3, Vec3f{0.4f, 0.1f, 0.0f}, p3);
                check(same(a, b), std::string(rk4 ? "RK4" : "Euler") +
                    (way == 0 ? ", forward" : way == 1 ? ", backward" : ", both ways") + ": the same line, point for point");
            }
        }
    }

    std::cout << "\nwhat the 2D tracer gained from the shared loop\n";
    {
        IntegralLineTrace2DParams p;
        p.steps = 2000;
        p.stepSize = 0.01f;
        p.normalizeSamples = true;
        p.closeLoops = true;
        const auto circle = IntegralLineTracer2D{}.trace(plane(0.0f), Vec2f{0.5f, 0.0f}, p);
        const float once = 2.0f * 3.14159265f * 0.5f / 0.01f;
        check(circle.vertices.front().position == circle.vertices.back().position &&
                  std::abs(static_cast<float>(circle.vertices.size()) - once) < 3.0f,
            "closeLoops: a circle ends where it started, once round (not 2000 steps each way)");

        // Spiralling into a sink at the origin: the field vanishes there, so steps shrink until
        // they stop advancing; the line ends instead of piling up points.
        IntegralLineTrace2DParams q;
        q.steps = 20000;
        q.stepSize = 0.05f;
        q.direction = TraceDirection2D::Forward;
        const auto spiral = IntegralLineTracer2D{}.trace(plane(1.0f), Vec2f{0.8f, 0.0f}, q);
        check(!spiral.vertices.empty() && spiral.vertices.size() < 20000,
            "stall detection: a line into a sink stops when its steps stop advancing");
        IntegralLineTrace3DParams q3;
        q3.steps = q.steps;
        q3.stepSize = q.stepSize;
        q3.direction = TraceDirection3D::Forward;
        check(same(spiral, IntegralLineTracer3D{}.trace(space(1.0f), Vec3f{0.8f, 0.0f, 0.0f}, q3)),
            "and stops where the 3D tracer does");
    }

    std::cout << "\nthe steps, on dx/dt = -x from x = 1 with h = 0.1\n";
    {
        const float h = 0.1f;
        const auto f2 = [](const Vec2f& x) { return Vec2f{-x[0], -x[1]}; };
        const auto f3 = [](const Vec3f& x, float) { return Vec3f{-x[0], -x[1], -x[2]}; };
        const float euler = 1.0f - h;
        const float rk2 = 1.0f - h + h * h / 2.0f;
        const float rk4 = 1.0f - h + h * h / 2.0f - h * h * h / 6.0f + h * h * h * h / 24.0f;
        const OdeStepParams3D none{};
        check(near(EulerIntegrator2D{}.step(f2, Vec2f{1, 1}, h).xNext[0], euler, 1e-7f) &&
                  near(EulerIntegrator3D{}.step(f3, Vec3f{1, 1, 1}, 0.0f, h, none).xNext[2], euler, 1e-7f),
            "Euler, 2D and 3D: 1 - h");
        check(near(RK2Integrator3D{}.step(f3, Vec3f{1, 1, 1}, 0.0f, h, none).xNext[0], rk2, 1e-7f),
            "midpoint (3D): 1 - h + h^2/2");
        check(near(RK4Integrator2D{}.step(f2, Vec2f{1, 1}, h).xNext[1], rk4, 1e-7f) &&
                  near(RK4Integrator3D{}.step(f3, Vec3f{1, 1, 1}, 0.0f, h, none).xNext[0], rk4, 1e-7f),
            "RK4, 2D and 3D: 1 - h + h^2/2 - h^3/6 + h^4/24");
    }
    return finish("integral-lines");
}
