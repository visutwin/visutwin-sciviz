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
#include "viz/algorithms/pathlineTracer3d.h"
#include "viz/types/curvilinearGrid3d.h"
#include "viz/types/lineScalars.h"
#include "viz/types/rectilinearGrid3d.h"
#include "viz/volume.h"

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
    std::cout << "\nwhy a line ends\n";
    {
        const VectorField2D turn2 = plane(0.0f);
        const VectorField3D turn3 = space(0.0f);
        IntegralLineTrace3DParams p;
        p.steps = 150;
        p.stepSize = 0.01f;
        p.direction = TraceDirection3D::Forward;
        const Vec3f seed{0.4f, 0.1f, 0.0f};
        const auto forward = IntegralLineTracer3D{}.trace(turn3, seed, p);
        check(forward.endForward == LineEnd::StepLimit && forward.endBackward == LineEnd::NotTraced && forward.seedVertex == 0,
            "forward only: out of steps that way, the other not traced, the seed first");
        p.direction = TraceDirection3D::Backward;
        const auto backward = IntegralLineTracer3D{}.trace(turn3, seed, p);
        check(backward.endBackward == LineEnd::StepLimit && backward.endForward == LineEnd::NotTraced && backward.seedVertex == 0,
            "backward only: the same, the other way round");
        p.direction = TraceDirection3D::Bidirectional;
        const auto both = IntegralLineTracer3D{}.trace(turn3, seed, p);
        check(both.endForward == LineEnd::StepLimit && both.endBackward == LineEnd::StepLimit && both.seedVertex == 150 &&
                  both.vertices[both.seedVertex].position == seed,
            "both ways: a reason for each, and seedVertex is where the halves join");

        IntegralLineTrace2DParams loop;
        loop.steps = 2000;
        loop.stepSize = 0.01f;
        loop.normalizeSamples = true;
        loop.closeLoops = true;
        const auto circle = IntegralLineTracer2D{}.trace(turn2, Vec2f{0.5f, 0.0f}, loop);
        check(circle.endForward == LineEnd::Closed && circle.endBackward == LineEnd::NotTraced && circle.seedVertex == 0,
            "a closed loop is its forward half: closed, the backward way not traced");

        IntegralLineTrace3DParams out;
        out.steps = 20000;
        out.stepSize = 0.01f;
        out.direction = TraceDirection3D::Forward;
        const auto leaving = IntegralLineTracer3D{}.trace(space(-1.0f), Vec3f{0.3f, 0.0f, 0.0f}, out);
        check(leaving.endForward == LineEnd::LeftDomain && leaving.vertices.size() < 20000,
            "a line spiralling out of a source leaves the domain");
        IntegralLineTrace2DParams out2;
        out2.steps = out.steps;
        out2.stepSize = out.stepSize;
        out2.direction = TraceDirection2D::Forward;
        check(IntegralLineTracer2D{}.trace(plane(-1.0f), Vec2f{0.3f, 0.0f}, out2).endForward == LineEnd::LeftDomain,
            "in 2D as in 3D");

        IntegralLineTrace3DParams in;
        in.steps = 20000;
        in.stepSize = 0.05f;
        in.direction = TraceDirection3D::Forward;
        check(IntegralLineTracer3D{}.trace(space(1.0f), Vec3f{0.8f, 0.0f, 0.0f}, in).endForward == LineEnd::Stalled,
            "one spiralling into a sink stalls");
        in.minProgressFraction = 0.0f;
        in.minVelocity = 1.0e-3f;
        check(IntegralLineTracer3D{}.trace(space(1.0f), Vec3f{0.8f, 0.0f, 0.0f}, in).endForward == LineEnd::SlowSample,
            "or, with stall detection off, ends where the field is slower than minVelocity");

        const auto none = IntegralLineTracer3D{}.trace(turn3, Vec3f{2.0f, 0.0f, 0.0f}, p);
        check(none.vertices.empty() && none.endForward == LineEnd::SeedOutside && none.endBackward == LineEnd::SeedOutside,
            "a seed outside the domain gives no line, and says so both ways");
        check(std::string(lineEndName(LineEnd::LeftDomain)) == "leftDomain", "the reasons have names");

        // A pathline in a uniform wind (1, 0, 0) over [-1, 1]^3: it may span 0.5 of time, or
        // blow out of the box at x = 1 first.
        const TimeVaryingSampler3D wind = [](const Vec3f&, float) { return Vec3f{1.0f, 0.0f, 0.0f}; };
        const Domain3D box{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        PathlineTraceParams q;
        q.scheme = PathlineIntegrationScheme::RK4;
        q.initialStepSize = 0.1f;
        q.direction = TraceDirection3D::Forward;
        q.maxTimeSpan = 0.5f;
        const auto timed = PathlineTracer3D{}.trace(wind, box, Vec3f{0.0f, 0.0f, 0.0f}, q);
        check(timed.endForward == LineEnd::TimeLimit && near(timed.vertices.back().position[0], 0.5f, 1e-4f),
            "a pathline ends when its time span is used up");
        q.maxTimeSpan = 10.0f;
        check(PathlineTracer3D{}.trace(wind, box, Vec3f{0.0f, 0.0f, 0.0f}, q).endForward == LineEnd::LeftDomain,
            "or when it is blown out of the box");
        q.maxSteps = 3;
        check(PathlineTracer3D{}.trace(wind, box, Vec3f{0.0f, 0.0f, 0.0f}, q).endForward == LineEnd::StepLimit,
            "or out of steps");
    }

    std::cout << "\nchannels\n";
    {
        const VectorField3D turn = space(0.0f);
        IntegralLineTrace3DParams p;
        p.steps = 50;
        p.stepSize = 0.01f;
        p.direction = TraceDirection3D::Forward;
        LineSet3D set;
        set.add(IntegralLineTracer3D{}.trace(turn, Vec3f{0.3f, 0.0f, 0.0f}, p, 0));
        set.add(IntegralLineTracer3D{}.trace(turn, Vec3f{0.6f, 0.0f, 0.0f}, p, 1));
        const size_t total = set.totalVertexCount();

        const LineChannel& along = computeChannel(set, "along", lineScalars::arcFraction());
        check(total == 102 && along.values.size() == total && along.min == 0.0f && along.max == 1.0f &&
                  set.firstVertexOf(1) == 51 && along.values[50] == 1.0f && along.values[51] == 0.0f,
            "computeChannel: a scalar at every vertex, the lines one after another, with its range");

        // A volume holding x over the same box: linear, so trilinear sampling gives it back.
        Volume3D xs;
        xs.domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        xs.resize({5, 5, 5});
        for (int z = 0; z < 5; ++z) {
            for (int y = 0; y < 5; ++y) {
                for (int x = 0; x < 5; ++x) xs.at(x, y, z) = -1.0f + 0.5f * x;
            }
        }
        const LineChannel& sampled = sampleChannel(set, "x", xs, "m");
        bool matches = sampled.values.size() == total && sampled.unit == "m";
        size_t next = 0;
        for (const auto& line : set.lines) {
            for (const auto& v : line.vertices) matches = matches && near(sampled.values[next++], v.position[0], 1e-5f);
        }
        check(matches && set.channels.size() == 2 && set.channel("x") && set.channel("along") && !set.channel("y"),
            "sampleChannel: a scalar field's value where each vertex is, kept by name beside the first");
        const auto before = set.version;
        computeChannel(set, "x", [](const Polyline3D&, size_t) { return 7.0f; });
        check(set.channels.size() == 2 && set.channel("x")->min == 7.0f && set.channel("x")->unit.empty() && set.version != before,
            "a channel of the same name is replaced, and the set's version moves");
        LineChannel wrong;
        wrong.name = "short";
        wrong.values = {1.0f, 2.0f};
        check(!set.setChannel(wrong) && set.channels.size() == 2 && set.channelsFit(),
            "one that does not hold a value per vertex is refused");
        set.add(IntegralLineTracer3D{}.trace(turn, Vec3f{0.1f, 0.0f, 0.0f}, p, 2));
        check(set.channels.empty(), "adding a line drops the channels: they described the lines as they were");
    }

    std::cout << "\nsteps in cell lengths\n";
    {
        // A grid 24 cells long in x, each 1.3 times the one before (the last some 400 times the
        // first), thin in y and z so that a cell's length is mostly its width in x; the flow along x.
        RectilinearVectorField3D graded;
        float x = 0.0f, width = 1.0f;
        graded.xCoords.push_back(0.0f);
        for (int i = 0; i < 24; ++i) {
            x += width;
            width *= 1.3f;
            graded.xCoords.push_back(x);
        }
        for (auto& c : graded.xCoords) c /= x;
        graded.yCoords = {0.0f, 1.0e-4f};
        graded.zCoords = {0.0f, 1.0e-4f};
        graded.values.assign(graded.xCoords.size() * 4, Vec3f{1.0f, 0.0f, 0.0f});
        graded.updateDomain();
        const float first = graded.xCoords[1] - graded.xCoords[0], last = graded.xCoords[24] - graded.xCoords[23];
        auto diagonalOf = [](const float w) { return std::sqrt(w * w + 2.0e-8f); };
        check(near(graded.cellLengthAt({0.5f * first, 5.0e-5f, 5.0e-5f}), diagonalOf(first), 1e-4f * first) &&
                  near(graded.cellLengthAt({1.0f - 0.5f * last, 5.0e-5f, 5.0e-5f}), diagonalOf(last), 1e-4f * last) &&
                  graded.cellLengthAt({2.0f, 0.0f, 0.0f}) == 0.0f,
            "a rectilinear grid's cell length is the diagonal of the cell there, 0 outside it");

        IntegralLineTrace3DParams p;
        p.direction = TraceDirection3D::Forward;
        p.normalizeSamples = true;
        p.steps = 100000;
        p.stepUnit = StepUnit3D::CellLength;
        p.stepSize = 0.5f;
        const Vec3f seed{1.0e-6f, 5.0e-5f, 5.0e-5f};
        const IVectorField3D& asField = graded;
        const Polyline3D line = IntegralLineTracer3D{}.trace(asField, seed, p);
        bool byCell = line.vertices.size() > 2;
        for (size_t i = 0; i + 1 < line.vertices.size(); ++i) {
            const float step = line.vertices[i + 1].position[0] - line.vertices[i].position[0];
            const float cell = graded.cellLengthAt(line.vertices[i].position);
            byCell = byCell && near(step, 0.5f * cell, 1e-3f * cell);
        }
        check(byCell, "half a cell length a step: every step half the length of the cell it starts in");
        const float firstStep = line.vertices[1].position[0] - line.vertices[0].position[0];
        const float lastStep = line.vertices.back().position[0] - line.vertices[line.vertices.size() - 2].position[0];
        check(line.endForward == LineEnd::LeftDomain && line.vertices.size() >= 24 && line.vertices.size() <= 60 &&
                  lastStep > 100.0f * firstStep && near(line.vertices.back().time, line.vertices.back().position[0] - seed[0], 1e-4f),
            "the line crosses the grid in about two steps a cell, small where cells are small, its time the length gone");
        p.stepUnit = StepUnit3D::Length;
        p.stepSize = 0.5f * first;
        const Polyline3D even = IntegralLineTracer3D{}.trace(asField, seed, p);
        check(even.vertices.size() > 20 * line.vertices.size(), "a length fit for the smallest cell takes many times the steps");

        // The other grids know their cells too.
        const VectorField3D uniform = space(0.0f);
        const float diagonal = std::sqrt(2.0f * (2.0f / 32.0f) * (2.0f / 32.0f) + 0.5f * 0.5f);
        check(near(uniform.cellLengthAt({0.1f, 0.2f, 0.3f}), diagonal, 1e-5f) && uniform.cellLengthAt({3.0f, 0.0f, 0.0f}) == 0.0f,
            "a uniform grid's cells are all one size");
        CurvilinearVectorField3D bent;
        bent.dims = {5, 3, 3};
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j)
                for (int i = 0; i < 5; ++i) {
                    bent.positions.push_back({float(i * i), float(j), float(k)});   // cells 1, 3, 5, 7 wide
                    bent.values.push_back({1.0f, 0.0f, 0.0f});
                }
        bent.updateDomain();
        check(near(bent.cellLengthAt({0.5f, 0.5f, 0.5f}), std::sqrt(3.0f), 1e-4f) &&
                  near(bent.cellLengthAt({12.0f, 1.5f, 0.5f}), std::sqrt(51.0f), 1e-4f) && bent.cellLengthAt({-1.0f, 0.0f, 0.0f}) == 0.0f,
            "a curvilinear grid's cell length is the diagonal of the box about the cell's corners");
        p.stepUnit = StepUnit3D::CellLength;
        p.stepSize = 0.25f;
        const Polyline3D across = IntegralLineTracer3D{}.trace(static_cast<const IVectorField3D&>(bent), Vec3f{0.01f, 1.0f, 1.0f}, p);
        check(across.endForward == LineEnd::LeftDomain && across.vertices.size() > 8 && across.vertices.size() < 40 &&
                  near(across.vertices[1].position[0] - across.vertices[0].position[0], 0.25f * std::sqrt(3.0f), 1e-3f),
            "and a line across it steps by them");

        // A field with no cells: the step is a length, as if never asked otherwise.
        AnalyticVectorField3D analytic;
        analytic.domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        analytic.sampleFn = [](const Vec3f&, float, const void*) { return Vec3f{1.0f, 0.0f, 0.0f}; };
        IntegralLineTrace3DParams q;
        q.direction = TraceDirection3D::Forward;
        q.stepSize = 0.1f;
        const Polyline3D plain = IntegralLineTracer3D{}.trace(static_cast<const IVectorField3D&>(analytic), Vec3f{-0.95f, 0.0f, 0.0f}, q);
        q.stepUnit = StepUnit3D::CellLength;
        const Polyline3D asked = IntegralLineTracer3D{}.trace(static_cast<const IVectorField3D&>(analytic), Vec3f{-0.95f, 0.0f, 0.0f}, q);
        check(analytic.cellLengthAt({0.0f, 0.0f, 0.0f}) == 0.0f && plain.vertices.size() == asked.vertices.size() && plain.vertices.size() > 10 &&
                  asked.vertices.back().position == plain.vertices.back().position,
            "a field with no cells is stepped by length whatever was asked");
    }
    return finish("integral-lines");
}
