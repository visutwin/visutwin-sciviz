// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Rectilinear and curvilinear grids. Trilinear interpolation reproduces fields linear in x, y, z
// exactly, so f = x + 2y + 3z and (x, 2y, -z) need no tolerance beyond rounding.
//
// The curvilinear grid is also placed near 1000, where float spacing is ~1e-4: guards against
// the Newton inversion using an absolute residual threshold (it must be relative).

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <iostream>
#include <limits>
#include <vector>

#include "support/check.h"
#include "viz/algorithms/resampleGrid3d.h"
#include "viz/types/curvilinearGrid3d.h"
#include "viz/types/rectilinearGrid3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    float scalarAt(const Vec3f& p) { return p[0] + 2.0f * p[1] + 3.0f * p[2]; }
    Vec3f vectorAt(const Vec3f& p) { return {p[0], 2.0f * p[1], -p[2]}; }

    bool nearVec(const Vec3f& a, const Vec3f& b, const float tol)
    {
        return near(a[0], b[0], tol) && near(a[1], b[1], tol) && near(a[2], b[2], tol);
    }

    // Sheared and bent 6x5x4 grid, so cells are genuinely trilinear (not one-step parallelepipeds).
    template <class Grid>
    Grid curvilinear(const Vec3f& offset)
    {
        Grid g;
        g.dims = {6, 5, 4};
        for (int k = 0; k < 4; ++k) {
            for (int j = 0; j < 5; ++j) {
                for (int i = 0; i < 6; ++i) {
                    const float x = 0.5f * i, y = 0.4f * j, z = 0.6f * k;
                    g.positions.push_back({offset[0] + x + 0.3f * y + 0.05f * y * z, offset[1] + y,
                        offset[2] + z + 0.2f * x + 0.04f * x * y});
                }
            }
        }
        g.updateDomain();
        return g;
    }

    template <class Grid>
    Vec3f pointIn(const Grid& g, const int i, const int j, const int k, const float u, const float v, const float w)
    {
        Vec3f p{0.0f, 0.0f, 0.0f};
        for (int c = 0; c < 8; ++c) {
            const int di = c & 1, dj = (c >> 1) & 1, dk = c >> 2;
            const float weight = (di ? u : 1 - u) * (dj ? v : 1 - v) * (dk ? w : 1 - w);
            const Vec3f& q = g.positionAt(i + di, j + dj, k + dk);
            for (int a = 0; a < 3; ++a) {
                p[a] += weight * q[a];
            }
        }
        return p;
    }
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "rectilinear\n";
    {
        const std::vector<float> xs{0.0f, 0.1f, 0.5f, 2.0f}, ys{-1.0f, 0.0f, 3.0f}, zs{0.0f, 0.2f, 0.25f, 1.0f, 4.0f};
        RectilinearScalarField3D scalar;
        RectilinearVectorField3D vector;
        scalar.xCoords = vector.xCoords = xs;
        scalar.yCoords = vector.yCoords = ys;
        scalar.zCoords = vector.zCoords = zs;
        for (const float z : zs) {
            for (const float y : ys) {
                for (const float x : xs) {
                    scalar.values.push_back(scalarAt({x, y, z}));
                    vector.values.push_back(vectorAt({x, y, z}));
                }
            }
        }
        scalar.updateDomain();
        vector.updateDomain();
        bool exact = true;
        for (const Vec3f& p : {Vec3f{0.05f, -0.5f, 0.1f}, Vec3f{1.3f, 2.2f, 3.5f}, Vec3f{0.3f, 0.0f, 0.22f}}) {
            exact = exact && near(scalar.sampleAt(p), scalarAt(p), 1e-4f) && nearVec(vector.sampleAt(p), vectorAt(p), 1e-4f);
        }
        check(exact, "a linear field on stretched axes is reproduced, scalar and vector alike");
        check(near(scalar.sampleAt({9.0f, 9.0f, 9.0f}), scalarAt({2.0f, 3.0f, 4.0f}), 1e-4f),
            "a point outside clamps to the boundary");
        check(near(scalar.sampleNearest({0.45f, 2.0f, 0.24f}), scalarAt({0.5f, 3.0f, 0.25f}), 1e-5f) &&
                  nearVec(vector.sampleNearest({0.45f, 2.0f, 0.24f}), vectorAt({0.5f, 3.0f, 0.25f}), 1e-5f),
            "sampleNearest picks the nearest node, for the scalar field too");
    }

    std::cout << "\ncurvilinear\n";
    for (const Vec3f offset : {Vec3f{0.0f, 0.0f, 0.0f}, Vec3f{1234.567f, -555.55f, 777.7f}}) {
        auto scalar = curvilinear<CurvilinearScalarField3D>(offset);
        auto vector = curvilinear<CurvilinearVectorField3D>(offset);
        for (const auto& p : scalar.positions) {
            scalar.values.push_back(scalarAt(p));
            vector.values.push_back(vectorAt(p));
        }
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> unit(0.05f, 0.95f);
        bool exact = true;
        for (int sample = 0; sample < 1000; ++sample) {
            const int i = static_cast<int>(rng() % 5), j = static_cast<int>(rng() % 4), k = static_cast<int>(rng() % 3);
            const float u = unit(rng), v = unit(rng), w = unit(rng);
            const Vec3f p = pointIn(vector, i, j, k, u, v, w);
            // A float position near 1000 is only good to ~1e-4, so the values are too.
            const float tolerance = std::max(2e-6f * std::abs(scalarAt(p)), 1e-4f);
            exact = exact && near(scalar.sampleAt(p), scalarAt(p), 10 * tolerance) &&
                    nearVec(vector.sampleAt(p), vectorAt(p), 10 * tolerance);
        }
        const std::string where = offset[0] == 0.0f ? " at the origin" : " around (1235, -556, 778)";
        check(exact, "a linear field on a curved grid is reproduced at 1000 points" + where);
        check(scalar.sampleAt({offset[0] - 5.0f, offset[1], offset[2]}) == 0.0f, "and is zero outside it" + where);
    }

    std::cout << "resampled onto a uniform grid\n";
    {
        // Each axis as fine as its finest step: x 1, y 2, z 0.5.
        RectilinearScalarField3D scalar;
        RectilinearVectorField3D vector;
        scalar.xCoords = vector.xCoords = {0.0f, 1.0f, 3.0f};
        scalar.yCoords = vector.yCoords = {0.0f, 2.0f};
        scalar.zCoords = vector.zCoords = {0.0f, 0.5f, 2.0f};
        for (const float z : scalar.zCoords) {
            for (const float y : scalar.yCoords) {
                for (const float x : scalar.xCoords) {
                    scalar.values.push_back(scalarAt({x, y, z}));
                    vector.values.push_back(vectorAt({x, y, z}));
                }
            }
        }
        scalar.updateDomain();
        vector.updateDomain();
        check(resampleDims(scalar) == Vec3i{4, 2, 5}, "rectilinear: each axis as fine as its finest step");
        const auto v = resampleToVolume(scalar);
        bool exact = v && v->valid() && v->missing.empty() && v->domain.max == Vec3f{3, 2, 2} && near(v->spacing[2], 0.5f, 1e-6f);
        for (int k = 0; exact && k < 5; ++k) {
            for (int j = 0; j < 2; ++j) {
                for (int i = 0; i < 4; ++i) {
                    exact = exact && near(v->data[size_t((k * 2 + j) * 4 + i)], scalarAt({float(i), 2.0f * float(j), 0.5f * float(k)}), 1e-5f);
                }
            }
        }
        check(exact, "and a linear field comes through exactly");
        const auto f = resampleToVectorField(vector, {3, 3, 3});
        check(f && f->valid() && nearVec(f->values[13], vectorAt({1.5f, 1.0f, 1.0f}), 1e-5f), "its vectors at dims asked for");

        RectilinearScalarField3D layer;
        layer.xCoords = {0.0f, 1.0e-4f, 1.0f};
        layer.yCoords = {0.0f, 1.0f};
        layer.zCoords = {0.0f, 1.0f};
        layer.values.assign(12, 1.0f);
        layer.updateDomain();
        const Vec3i capped = resampleDims(layer, 1000);
        check(capped[0] == 250 && capped[1] == 2 && capped[2] == 2, "a boundary layer: the fine axis is capped, the others kept");
        check(!resampleToVolume(scalar, {1, 4, 4}), "dims below 2 are refused");
        const auto kinds = resampleToVolume(scalar, {7, 6, 5}, Resampling::Nearest);
        bool own = kinds != nullptr;
        for (size_t i = 0; own && i < kinds->data.size(); ++i) {
            own = kinds->isMissing(i) || std::find(scalar.values.begin(), scalar.values.end(), kinds->data[i]) != scalar.values.end();
        }
        check(own, "nearest: only values the grid has");
    }
    {
        auto scalar = curvilinear<CurvilinearScalarField3D>({0.0f, 0.0f, 0.0f});
        auto vector = curvilinear<CurvilinearVectorField3D>({0.0f, 0.0f, 0.0f});
        for (const auto& p : scalar.positions) {
            scalar.values.push_back(scalarAt(p));
            vector.values.push_back(vectorAt(p));
        }
        const Vec3i d = resampleDims(scalar);
        const size_t points = size_t(d[0]) * size_t(d[1]) * size_t(d[2]);
        check(points >= 60 && points <= 240, "curvilinear: about as many points as the grid's " + std::to_string(points));
        const auto v = resampleToVolume(scalar, {9, 7, 8});
        size_t inside = 0, outside = 0;
        bool exact = v && v->valid() && v->domain.min == scalar.domain.min && v->domain.max == scalar.domain.max;
        for (size_t n = 0; exact && n < v->data.size(); ++n) {
            if (!v->missing.empty() && v->missing[n]) {
                ++outside;
                continue;
            }
            ++inside;
            const int i = int(n % 9), j = int(n / 9 % 7), k = int(n / 63);
            const Vec3f p{v->domain.min[0] + float(i) * v->spacing[0], v->domain.min[1] + float(j) * v->spacing[1],
                v->domain.min[2] + float(k) * v->spacing[2]};
            // Newton's point location stops within a fraction of a cell: ~0.1% here.
            exact = near(v->data[n], scalarAt(p), 1e-2f);
        }
        check(exact && inside > 0 && outside > 0, "a sheared grid: samples in its cells exact (" + std::to_string(inside) +
                                                      "), those of its box outside them missing (" + std::to_string(outside) + ")");
        const auto kinds = resampleToVolume(scalar, {9, 7, 8}, Resampling::Nearest);
        bool own = v && kinds && kinds->missing == v->missing;
        for (size_t n = 0; own && n < kinds->data.size(); ++n) {
            own = kinds->isMissing(n) || std::find(scalar.values.begin(), scalar.values.end(), kinds->data[n]) != scalar.values.end();
        }
        check(own, "nearest: only values the grid has, in the same cells");
        const auto f = resampleToVectorField(vector, {9, 7, 8});
        size_t firstOutside = 0;
        while (v && firstOutside < v->missing.size() && !v->missing[firstOutside]) ++firstOutside;
        check(f && f->valid() && v && firstOutside < f->values.size() && f->values[firstOutside] == Vec3f{0, 0, 0},
            "its vectors, zero outside the cells");
    }

    std::cout << "\nupright columns\n";
    {
        // Turned in x and y over a sloping floor, 1000 times deeper than wide; downwards, too.
        for (const bool down : {false, true}) {
            CurvilinearScalarField3D g;
            g.dims = {12, 9, 6};
            for (int k = 0; k < 6; ++k) for (int j = 0; j < 9; ++j) for (int i = 0; i < 12; ++i) {
                const float x = 0.8f * float(i) - 0.6f * float(j), y = 0.6f * float(i) + 0.8f * float(j);
                const float z = -(2000.0f + 700.0f * float(i)) * float(down ? k : 5 - k) / 5.0f;
                g.positions.push_back({x, y, z});
                g.values.push_back(x + 2.0f * y + 0.001f * z);
            }
            const float none = std::numeric_limits<float>::quiet_NaN();
            for (int k = 0; k < 6; ++k) g.positions[g.index(4, 4, k)] = {none, none, none};
            for (int k = 0; k < 6; ++k) g.values[g.index(8, 5, k)] = none;
            g.updateDomain();
            const Vec3i d = resampleDims(g);
            const auto v = resampleToVolume(g);
            if (!check(v && v->dims == d && d[2] > 6 && d[2] <= 256, "a sensible size")) continue;
            size_t inside = 0, wrong = 0, holes = 0;
            for (int k = 0; k < d[2]; ++k) for (int j = 0; j < d[1]; ++j) for (int i = 0; i < d[0]; ++i) {
                const Vec3f p{v->domain.min[0] + float(i) * v->spacing[0], v->domain.min[1] + float(j) * v->spacing[1],
                    v->domain.min[2] + float(k) * v->spacing[2]};
                const float a = 0.8f * p[0] + 0.6f * p[1], b = -0.6f * p[0] + 0.8f * p[1];   // i and j
                const bool missing = !v->missing.empty() && v->missing[size_t(k * d[1] + j) * size_t(d[0]) + size_t(i)];
                const float floor = -(2000.0f + 700.0f * a), margin = v->spacing[2];
                const bool in = a > 0.01f && a < 10.99f && b > 0.01f && b < 7.99f && p[2] > floor + margin;
                const bool out = a < -0.01f || a > 11.01f || b < -0.01f || b > 8.01f || p[2] < floor - margin;
                const bool hole = (a > 3.01f && a < 4.99f && b > 3.01f && b < 4.99f) || (a > 7.01f && a < 8.99f && b > 4.01f && b < 5.99f);
                const bool nearHole = (a > 2.99f && a < 5.01f && b > 2.99f && b < 5.01f) || (a > 6.99f && a < 9.01f && b > 3.99f && b < 6.01f);
                if (out) wrong += !missing;
                else if (in && hole) { wrong += !missing; ++holes; }
                else if (in && !nearHole) { wrong += missing || !near(v->at(i, j, k), p[0] + 2.0f * p[1] + 0.001f * p[2], 2e-2f); ++inside; }
            }
            check(inside > 200 && holes > 0 && wrong == 0, std::string(down ? "downwards" : "upwards") + ": exact in the cells (" + std::to_string(inside) +
                "), missing outside, without a position and at missing values; wrong " + std::to_string(wrong));
        }
    }

    return finish("structured-grid");
}
