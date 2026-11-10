// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The rectilinear and curvilinear grids, each one implementation over a float or a Vec3f.
//
// Trilinear interpolation reproduces any field linear in x, y and z exactly, on any cell shape
// the mapping is trilinear for, so the checks need no tolerance beyond rounding: f = x + 2y + 3z
// and its vector (x, 2y, -z), sampled on stretched axes and on a sheared, translated grid.
//
// The curvilinear grid is also placed far from the origin. Its Newton iteration used to stop on a
// residual under 1e-6 in world units, which float positions near 1000 resolve only by luck (their
// spacing there is about 1e-4): 15% of the points inside such a grid sampled as zero. The test is
// now relative to the cell and to the positions' own precision.

#include <cmath>
#include <random>
#include <string>
#include <iostream>
#include <vector>

#include "support/check.h"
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

    // A curved, translated 6x5x4 grid: sheared and bent (x' = x + 0.3y + 0.05yz, z' = z + 0.2x +
    // 0.04xy), so its cells are genuinely trilinear, not parallelepipeds Newton solves in one step.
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

    // The point at parametric (u, v, w) of cell (i, j, k): the trilinear blend of its corners.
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
        // 1000 points inside the curved cells, at random interior parameters of random cells.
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

    return finish("structured-grid");
}
