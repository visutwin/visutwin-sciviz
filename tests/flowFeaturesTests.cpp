// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Flow features against fields whose answers are known in closed form:
//   - solid-body rotation u = (-y, x, 0): Q = 1, lambda2 = -1 (a vortex everywhere);
//   - pure strain u = (x, -y, 0): Q = -1, lambda2 = 1 (no vortex);
//   - linear fields u = A (x - c): one critical point at c, its type that of A's eigenvalues;
//   - the symmetric eigensolver on repeated eigenvalues, which the tensor glyphs need;
//   - stream surfaces of a uniform and of a spreading flow.

#include <cmath>
#include <iostream>
#include <string>

#include "support/check.h"
#include "viz/algorithms/flowFeatures3d.h"
#include "viz/algorithms/streamSurface3d.h"
#include "viz/types/tensorField3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    /// u(x) sampled on a 17^3 grid over [-1, 1]^3.
    template <class F>
    VectorField3D gridField(F&& u)
    {
        VectorField3D f;
        f.domain = {{-1, -1, -1}, {1, 1, 1}};
        f.resize({17, 17, 17});
        for (int z = 0; z < 17; ++z)
            for (int y = 0; y < 17; ++y)
                for (int x = 0; x < 17; ++x)
                    f.at(x, y, z) = u(Vec3f{-1.0f + x / 8.0f, -1.0f + y / 8.0f, -1.0f + z / 8.0f});
        return f;
    }

    /// u = A (x - c) for a row-major A.
    VectorField3D linearField(const std::array<float, 9>& A, const Vec3f& c)
    {
        return gridField([&](const Vec3f& p) {
            const Vec3f d{p[0] - c[0], p[1] - c[1], p[2] - c[2]};
            return Vec3f{A[0] * d[0] + A[1] * d[1] + A[2] * d[2], A[3] * d[0] + A[4] * d[1] + A[5] * d[2],
                A[6] * d[0] + A[7] * d[1] + A[8] * d[2]};
        });
    }

    bool allNear(const Volume3D& v, const float value, const float tol)
    {
        for (const float x : v.data) {
            if (!near(x, value, tol)) return false;
        }
        return !v.data.empty();
    }

    Vec3f uniformFlow(const Vec3f&, float, const void*) { return {1.0f, 0.0f, 0.0f}; }
    Vec3f spreadingFlow(const Vec3f& p, float, const void*) { return {1.0f, p[1], 0.0f}; }
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "vortex criteria\n";
    {
        const auto rotation = gridField([](const Vec3f& p) { return Vec3f{-p[1], p[0], 0.0f}; });
        const auto strain = gridField([](const Vec3f& p) { return Vec3f{p[0], -p[1], 0.0f}; });
        check(allNear(FlowFeatures3D::qCriterion(rotation), 1.0f, 1e-4f), "solid-body rotation: Q = 1 everywhere");
        check(allNear(FlowFeatures3D::lambda2(rotation), -1.0f, 1e-4f), "and lambda2 = -1 (a vortex)");
        check(allNear(FlowFeatures3D::qCriterion(strain), -1.0f, 1e-4f), "pure strain: Q = -1");
        check(allNear(FlowFeatures3D::lambda2(strain), 1.0f, 1e-4f), "and lambda2 = 1 (no vortex)");
    }

    std::cout << "\ncritical points\n";
    struct Case { const char* name; std::array<float, 9> A; CriticalPointType type; };
    const Case cases[] = {
        {"a source", {1, 0, 0, 0, 2, 0, 0, 0, 3}, CriticalPointType::Source},
        {"a sink", {-1, 0, 0, 0, -2, 0, 0, 0, -3}, CriticalPointType::Sink},
        {"a saddle", {1, 0, 0, 0, -2, 0, 0, 0, 3}, CriticalPointType::Saddle},
        {"a spiral sink", {-0.2f, -1, 0, 1, -0.2f, 0, 0, 0, -1}, CriticalPointType::SpiralSink},
        {"a spiral saddle", {0.3f, -1, 0, 1, 0.3f, 0, 0, 0, -1}, CriticalPointType::SpiralSaddle},
        {"a sheared saddle", {0.5f, 2, 0, 0, -1, 1, 0, 0, 2}, CriticalPointType::Saddle},
    };
    const Vec3f centre{0.23f, -0.31f, 0.47f};   // off the grid's nodes and faces
    for (const auto& c : cases) {
        const auto points = FlowFeatures3D::criticalPoints(linearField(c.A, centre));
        const bool one = points.size() == 1;
        check(one && vecmath::length(vecmath::sub(points[0].position, centre)) < 1e-4f && points[0].type == c.type,
            std::string(c.name) + ": found once, where it is, of its type");
    }
    {
        // Exactly on a grid node: the eight cells around it all hold it; it is reported once.
        const auto points = FlowFeatures3D::criticalPoints(linearField({1, 0, 0, 0, -1, 0, 0, 0, 1}, {0.25f, 0.5f, -0.75f}));
        check(points.size() == 1, "a point on a grid node, shared by eight cells, is reported once");
    }
    check(FlowFeatures3D::criticalPoints(gridField([](const Vec3f&) { return Vec3f{1, 0.5f, 0}; })).empty(),
        "a uniform flow has none");

    std::cout << "\nsymmetric eigenvalues\n";
    {
        const auto e = vecmath::symmetricEigen(2, 1, 1, 0, 0, 0);
        check(near(e.values[0], 2, 1e-6f) && near(e.values[1], 1, 1e-6f) && near(e.values[2], 1, 1e-6f),
            "diag(2, 1, 1): 2, 1, 1 exactly (the repeated pair used to come out as their mean with 2)");
        const auto& v = e.vectors;
        check(near(std::abs(v[0][0]), 1, 1e-5f) && near(vecmath::dot(v[1], v[2]), 0, 1e-5f) &&
                  near(vecmath::length(v[1]), 1, 1e-5f) && near(vecmath::length(v[2]), 1, 1e-5f) &&
                  near(vecmath::dot(v[0], v[1]), 0, 1e-5f),
            "with an orthonormal basis: (1, 0, 0) and two in the plane of the repeated pair");
        const auto iso = tensor::eigendecompose({3, 3, 3, 0, 0, 0});
        check(iso.eigenvalues == std::array<float, 3>{3, 3, 3} &&
                  near(std::abs(vecmath::dot(vecmath::cross(iso.eigenvectors[0], iso.eigenvectors[1]), iso.eigenvectors[2])), 1, 1e-5f),
            "an isotropic tensor: three equal eigenvalues and a full basis (a sphere glyph, not a line)");
        // A general symmetric matrix: A v = lambda v for all three.
        const float a00 = 4, a11 = -1, a22 = 2, a01 = 1.5f, a02 = -0.7f, a12 = 0.3f;
        const auto g = vecmath::symmetricEigen(a00, a11, a22, a01, a02, a12);
        bool solves = g.values[0] >= g.values[1] && g.values[1] >= g.values[2];
        for (int k = 0; k < 3; ++k) {
            const Vec3f& x = g.vectors[k];
            const Vec3f Ax{a00 * x[0] + a01 * x[1] + a02 * x[2], a01 * x[0] + a11 * x[1] + a12 * x[2], a02 * x[0] + a12 * x[1] + a22 * x[2]};
            solves = solves && vecmath::length(vecmath::sub(Ax, vecmath::scale(x, g.values[k]))) < 1e-4f;
        }
        check(solves, "a general matrix: A v = lambda v for each pair, descending");
        // A tensor of entries near 1e-6 (a strain rate in SI units): its eigenvectors used to come
        // out zero (cross products under normalize()'s threshold). Found by the Eigen cross-check.
        const float s = 1e-6f;
        const auto tiny = vecmath::symmetricEigen(a00 * s, a11 * s, a22 * s, a01 * s, a02 * s, a12 * s);
        bool unit = true;
        for (int k = 0; k < 3; ++k) {
            unit = unit && near(vecmath::length(tiny.vectors[k]), 1, 1e-5f) &&
                   near(std::abs(vecmath::dot(tiny.vectors[k], g.vectors[k])), 1, 1e-4f);
        }
        check(unit, "the same matrix times 1e-6: the same unit eigenvectors, not zero ones");
    }

    std::cout << "\nstream surfaces\n";
    {
        AnalyticVectorField3D uniform;
        uniform.domain = {{0, -1, -1}, {2, 1, 1}};
        uniform.sampleFn = &uniformFlow;
        std::vector<Vec3f> seeds;
        for (int i = 0; i <= 10; ++i) seeds.push_back({0.1f, -0.5f + i * 0.1f, 0.0f});
        StreamSurfaceParams params;
        params.steps = 100;
        params.stepSize = 0.01f;
        params.maxGap = 0.15f;
        const auto s = StreamSurface3D::compute(uniform, seeds, params);
        float area = 0.0f;
        bool flat = true, facing = true;
        for (size_t t = 0; t + 2 < s.indices.size(); t += 3) {
            const auto& a = s.positions[s.indices[t]];
            const Vec3f n = vecmath::cross(vecmath::sub(s.positions[s.indices[t + 1]], a), vecmath::sub(s.positions[s.indices[t + 2]], a));
            area += 0.5f * vecmath::length(n);
            facing = facing && n[2] < 0.0f;   // (along the seeds: +y) x (along the flow: +x) = -z
        }
        for (const auto& p : s.positions) flat = flat && near(p[2], 0.0f, 1e-6f);
        check(flat && near(area, 1.0f, 1e-3f), "a uniform flow sweeps the 1 x 1 rectangle, flat");
        check(facing, "every triangle wound the same way");
        check(s.positions.size() == 11u * 101u, "with no refinement where the front does not spread");
    }
    {
        AnalyticVectorField3D spreading;
        spreading.domain = {{0, -3, -1}, {1.5f, 3, 1}};
        spreading.sampleFn = &spreadingFlow;
        std::vector<Vec3f> seeds;
        for (int i = 0; i <= 4; ++i) seeds.push_back({0.0f, -0.1f + i * 0.05f, 0.0f});
        StreamSurfaceParams params;
        params.steps = 100;
        params.stepSize = 0.01f;   // y grows by e^1 over the run: the 0.2 front becomes 0.54
        params.maxGap = 0.06f;
        const auto s = StreamSurface3D::compute(spreading, seeds, params);
        check(s.positions.size() > 5u * 101u, "a spreading flow is refined: streamlines are added");
        // The last front: the vertices at the final time, sorted along y, no gap above maxGap.
        std::vector<float> ys;
        for (size_t i = 0; i < s.positions.size(); ++i) {
            if (near(s.times[i], 1.0f, 1e-4f)) ys.push_back(s.positions[i][1]);
        }
        std::sort(ys.begin(), ys.end());
        bool dense = ys.size() >= 9;
        for (size_t i = 1; i < ys.size(); ++i) dense = dense && ys[i] - ys[i - 1] <= params.maxGap * 1.1f;
        check(dense, "and its final front keeps every gap near maxGap");
    }

    return finish("flow-features");
}
