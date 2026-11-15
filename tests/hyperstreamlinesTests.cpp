// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// Hyperstreamlines (viz/algorithms/hyperstreamlines3d.h) on tensor fields whose eigenvectors are
// known: a uniform tensor (straight lines, a constant elliptical cross-section), one whose major
// eigenvector runs in circles about the z axis (the line must stay on its circle, which it does
// only if the eigenvector's sign, which means nothing, is kept the way the line is going), and
// one whose two largest eigenvalues meet on a plane (the line must end there).

#include <cmath>
#include <iostream>

#include "support/check.h"
#include "support/meshChecks.h"
#include "viz/algorithms/hyperstreamlines3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    /// The tensor f(position) at every sample of an n^3 grid over [-1, 1]^3.
    template <class F>
    TensorField3D fieldOf(const int n, F&& f)
    {
        TensorField3D field;
        field.dims = {n, n, n};
        field.domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        field.values.resize(static_cast<size_t>(n) * n * n);
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    field.values[field.index(x, y, z)] =
                        f(Vec3f{-1.0f + 2.0f * x / (n - 1), -1.0f + 2.0f * y / (n - 1), -1.0f + 2.0f * z / (n - 1)});
                }
        field.version = 1;
        return field;
    }

    /// l0 a a' + l1 b b' + l2 c c' for an orthonormal a, b, c, as Voigt components.
    Vec6f tensorOf(const Vec3f& a, const float l0, const Vec3f& b, const float l1, const Vec3f& c, const float l2)
    {
        auto entry = [&](const size_t i, const size_t j) { return l0 * a[i] * a[j] + l1 * b[i] * b[j] + l2 * c[i] * c[j]; };
        return {entry(0, 0), entry(1, 1), entry(2, 2), entry(0, 1), entry(0, 2), entry(1, 2)};
    }

    IsosurfaceMesh asSurface(const TubeMesh& tubes)
    {
        IsosurfaceMesh mesh;
        for (const auto& v : tubes.vertices) mesh.vertices.push_back({v.position, v.normal});
        mesh.indices = tubes.indices;
        return mesh;
    }
}

int main()
{
    std::cout << "a uniform tensor\n";
    {
        // Eigenvalues 3, 2, 1 along x, y, z.
        const TensorField3D field = fieldOf(9, [](const Vec3f&) { return Vec6f{3.0f, 2.0f, 1.0f, 0.0f, 0.0f, 0.0f}; });
        HyperStreamlineParams params;
        params.stepSize = 0.05f;
        const HyperStreamline line = HyperStreamlineTracer3D{}.trace(field, {0.2f, 0.3f, -0.4f}, params);
        bool straight = !line.vertices.empty(), frame = true, oneWay = true;
        for (size_t i = 0; i < line.vertices.size(); ++i) {
            const auto& v = line.vertices[i];
            straight = straight && near(v.position[1], 0.3f, 1e-5f) && near(v.position[2], -0.4f, 1e-5f);
            frame = frame && std::abs(v.direction[0]) > 0.999f && std::abs(v.axes[0][1]) > 0.999f && std::abs(v.axes[1][2]) > 0.999f &&
                    near(v.eigenvalue, 3.0f, 1e-4f) && near(v.crossEigenvalues[0], 2.0f, 1e-4f) && near(v.crossEigenvalues[1], 1.0f, 1e-4f) &&
                    vecmath::dot(vecmath::cross(v.axes[0], v.axes[1]), v.direction) > 0.999f;
            if (i > 0) {
                oneWay = oneWay && vecmath::dot(vecmath::sub(v.position, line.vertices[i - 1].position), v.direction) > 0.0f &&
                         vecmath::dot(v.axes[0], line.vertices[i - 1].axes[0]) > 0.999f;
            }
        }
        check(straight && line.vertices.size() > 30, "the major hyperstreamline runs straight along x");
        check(line.endForward == LineEnd::LeftDomain && line.endBackward == LineEnd::LeftDomain &&
                  near(std::abs(line.vertices.front().position[0]), 1.0f, 0.06f) && near(std::abs(line.vertices.back().position[0]), 1.0f, 0.06f),
            "from face to face of the box, both ways from the seed");
        check(frame, "every vertex carries the eigenvalue followed and the other two, with their axes, right-handed");
        check(oneWay && near(line.vertices[line.seedVertex].position[0], 0.2f, 1e-5f) &&
                  near(line.vertices.back().distance, 0.05f * float(line.vertices.size() - 1), 1e-3f),
            "the whole line runs one way, its axes never turning over, the seed and the distances along it known");

        params.along = TensorEigenvector::Minor;
        const HyperStreamline minor = HyperStreamlineTracer3D{}.trace(field, {0.2f, 0.3f, -0.4f}, params);
        check(!minor.vertices.empty() && std::abs(minor.vertices[3].direction[2]) > 0.999f && near(minor.vertices[3].eigenvalue, 1.0f, 1e-4f) &&
                  near(minor.vertices[3].crossEigenvalues[0], 3.0f, 1e-4f),
            "the minor one runs along z");
        params.along = TensorEigenvector::Major;
        params.direction = TraceDirection3D::Forward;
        const HyperStreamline forward = HyperStreamlineTracer3D{}.trace(field, {0.2f, 0.3f, -0.4f}, params);
        check(forward.seedVertex == 0 && forward.endBackward == LineEnd::NotTraced && forward.vertices.size() < line.vertices.size(),
            "one way only when asked");
        HyperStreamline outside = HyperStreamlineTracer3D{}.trace(field, {2.0f, 0.0f, 0.0f}, params);
        check(outside.vertices.empty() && outside.endForward == LineEnd::SeedOutside, "a seed outside the field gives no line");
        check(HyperStreamlineTracer3D{}.trace(TensorField3D{}, {0, 0, 0}, params).vertices.empty(), "nor does an empty field");

        // The tube: an ellipse 2 : 1 across, closed at both ends.
        HyperStreamlineSet set;
        set.lines.push_back(line);
        HyperStreamTubeParams tube;
        tube.radius = 0.1f;
        tube.segments = 16;
        const TubeMesh tubes = hyperStreamTubes(set, tube);
        float widest[3] = {0, 0, 0};
        for (const auto& v : tubes.vertices) {
            widest[1] = std::max(widest[1], std::abs(v.position[1] - 0.3f));
            widest[2] = std::max(widest[2], std::abs(v.position[2] + 0.4f));
        }
        check(near(widest[1], 0.1f, 1e-5f) && near(widest[2], 0.05f, 1e-5f),
            "its tube is as wide each way as that eigenvalue is large: the largest gets the radius");
        const IsosurfaceMesh surface = asSurface(tubes);
        const double length = line.vertices.back().distance;
        check(isClosed(surface) && normalsAgree(surface) == 1.0 && std::abs(meshVolume(surface) - 3.14159265 * 0.1 * 0.05 * length) < 0.03 * 3.14159265 * 0.1 * 0.05 * length,
            "a closed surface facing out, with the elliptic cylinder's volume");
        check(tubes.vertices[0].uv1[0] == 3.0f && tubes.vertices[0].color[3] == 1.0f, "its vertices carry the eigenvalue followed, and a colour");
        // Widths evened out: the largest still the radius, the other by the square root of its
        // share (1 / 2), not the share itself.
        tube.widthExponent = 0.5f;
        const TubeMesh evened = hyperStreamTubes(set, tube);
        float evenedWidest[3] = {0, 0, 0};
        for (const auto& v : evened.vertices) {
            evenedWidest[1] = std::max(evenedWidest[1], std::abs(v.position[1] - 0.3f));
            evenedWidest[2] = std::max(evenedWidest[2], std::abs(v.position[2] + 0.4f));
        }
        check(near(evenedWidest[1], 0.1f, 1e-5f) && near(evenedWidest[2], 0.1f * std::sqrt(0.5f), 1e-5f) && isClosed(asSurface(evened)),
            "with a width exponent of 0.5 the widths go by the eigenvalues' square roots");
        // Two lines, one with cross eigenvalues a hundredth of the other's: a thread in
        // proportion, a tenth as wide by square roots.
        HyperStreamlineSet uneven = set;
        uneven.lines.push_back(line);
        for (auto& v : uneven.lines[1].vertices) {
            v.position[2] += 0.5f;
            v.crossEigenvalues = {0.02f, 0.01f};
        }
        auto widthOfSecond = [&](const float exponent) {
            HyperStreamTubeParams p = tube;
            p.widthExponent = exponent;
            p.minRadiusFraction = 0.0f;
            float w = 0.0f;
            for (const auto& v : hyperStreamTubes(uneven, p).vertices) {
                if (v.position[2] > -0.15f) w = std::max(w, std::abs(v.position[1] - 0.3f));
            }
            return w;
        };
        check(near(widthOfSecond(1.0f), 0.001f, 1e-5f) && near(widthOfSecond(0.5f), 0.01f, 1e-5f) &&
                  widthOfSecond(0.25f) > widthOfSecond(0.5f),
            "a tube a hundredth as wide in proportion is a tenth as wide by square roots, wider still below");
        tube.widthExponent = 1.0f;
        // Colours by the same kind of exponent: of two lines following eigenvalues 0 and 4 with
        // one of 1 between, the one between sits a quarter of the way across, and is coloured
        // from halfway along the transfer function by square roots.
        {
            HyperStreamlineSet three;
            for (const float value : {0.0f, 1.0f, 4.0f}) {
                three.lines.push_back(line);
                for (auto& v : three.lines.back().vertices) v.eigenvalue = value;
            }
            HyperStreamTubeParams colored;
            colored.transferFn = TransferFunction1D({{0.0f, {0, 0, 0, 1}}, {1.0f, {1, 1, 1, 1}}});
            auto colorOfMiddle = [&](const float exponent) {
                colored.colorExponent = exponent;
                for (const auto& v : hyperStreamTubes(three, colored).vertices) {
                    if (v.uv1[0] == 1.0f) return v.color[0];
                }
                return -1.0f;
            };
            check(near(colorOfMiddle(1.0f), 0.25f, 1e-5f) && near(colorOfMiddle(0.5f), 0.5f, 1e-5f),
                "with a colour exponent of 0.5 a value a quarter of the way across is coloured from halfway");
            const TransferFunction1D shown = hyperStreamColors(colored.transferFn, 0.5f);
            bool legend = true;
            for (const float p : {0.0f, 0.01f, 0.25f, 0.49f, 1.0f}) {
                legend = legend && near(shown.sample(p)[0], std::sqrt(p), 0.01f);
            }
            check(legend && hyperStreamColors(colored.transferFn, 1.0f).stopCount() == 2,
                "hyperStreamColors gives the transfer function that comes to, over the values themselves, for a legend");
        }
        tube.capEnds = false;
        check(openEdges(asSurface(hyperStreamTubes(set, tube))) == 32, "without caps the two ends are open");
        check(hyperStreamTubes(HyperStreamlineSet{}, tube).empty(), "no lines, no mesh");
    }

    std::cout << "\nan eigenvector that turns\n";
    {
        // Major along the circle about z, medium along the radius, minor along z.
        const TensorField3D field = fieldOf(41, [](const Vec3f& p) {
            const float rho = std::max(std::sqrt(p[0] * p[0] + p[1] * p[1]), 1.0e-6f);
            const Vec3f around{-p[1] / rho, p[0] / rho, 0.0f}, out{p[0] / rho, p[1] / rho, 0.0f};
            return tensorOf(around, 3.0f, out, 2.0f, {0.0f, 0.0f, 1.0f}, 1.0f);
        });
        HyperStreamlineParams params;
        params.stepSize = 0.02f;
        params.steps = 150;
        params.direction = TraceDirection3D::Forward;
        const HyperStreamline line = HyperStreamlineTracer3D{}.trace(field, {0.6f, 0.0f, 0.1f}, params);
        float worst = 0.0f, turned = 0.0f;
        bool level = true, steady = true;
        for (size_t i = 0; i < line.vertices.size(); ++i) {
            const auto& v = line.vertices[i];
            worst = std::max(worst, std::abs(std::sqrt(v.position[0] * v.position[0] + v.position[1] * v.position[1]) - 0.6f));
            level = level && near(v.position[2], 0.1f, 1e-4f);
            if (i > 0) {
                const auto& before = line.vertices[i - 1];
                turned += std::acos(std::clamp(vecmath::dot(v.direction, before.direction), -1.0f, 1.0f));
                steady = steady && vecmath::dot(v.direction, before.direction) > 0.9f && vecmath::dot(v.axes[0], before.axes[0]) > 0.9f;
            }
        }
        check(line.vertices.size() == 151 && line.endForward == LineEnd::StepLimit, "the line takes all its steps");
        check(worst < 0.01f && level, "and stays on its circle about the axis");
        check(turned > 4.5f && steady, "going three quarters of the way round without once turning back, its axes turning with it");
    }

    std::cout << "\na degenerate point\n";
    {
        // Eigenvalues 2 + x and 2 - x along x and y, 1 along z: equal on the plane x = 0.
        const TensorField3D field = fieldOf(33, [](const Vec3f& p) { return Vec6f{2.0f + p[0], 2.0f - p[0], 1.0f, 0.0f, 0.0f, 0.0f}; });
        HyperStreamlineParams params;
        params.stepSize = 0.02f;
        params.minSeparation = 0.01f;
        const HyperStreamline line = HyperStreamlineTracer3D{}.trace(field, {0.5f, 0.1f, 0.0f}, params);
        float least = 1.0f;
        for (const auto& v : line.vertices) least = std::min(least, v.position[0]);
        const bool backwardEnded = line.endBackward == LineEnd::SlowSample;
        check(backwardEnded && least > 0.0f && least < 0.08f, "the line ends where the eigenvalue it follows meets another");
        check(line.endForward == LineEnd::LeftDomain, "and leaves the box the other way");
        const TensorField3D nothing = fieldOf(5, [](const Vec3f&) { return Vec6f{0, 0, 0, 0, 0, 0}; });
        const HyperStreamline none = HyperStreamlineTracer3D{}.trace(nothing, {0, 0, 0}, params);
        check(none.vertices.empty() && none.endForward == LineEnd::SlowSample, "a tensor that vanishes gives no line");

        SeedSet3D seeds;
        seeds.space = SeedSpace3D::World;
        seeds.positions = {{0.5f, 0.1f, 0.0f}, {5.0f, 0.0f, 0.0f}, {0.7f, -0.3f, 0.2f}};
        const HyperStreamlineSet set = HyperStreamlineTracer3D{}.trace(field, seeds, params);
        check(set.size() == 2 && set.lines[0].seedIndex == 0 && set.lines[1].seedIndex == 2, "a seed set: a line for each seed that has one");
        const TubeMesh tubes = hyperStreamTubes(set);
        check(isClosed(asSurface(tubes)) && meshRegions(asSurface(tubes)).count() == 2, "and a closed tube for each");
    }

    return finish("hyperstreamlines");
}
