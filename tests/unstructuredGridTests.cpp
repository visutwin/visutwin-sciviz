// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Sampling an unstructured scalar field: the cell locator must find the cell that holds the
// point. A containment test that accepts any hexahedron returns the first one in the
// locator's bucket, and interpolation then clamps the point into that wrong cell; so these
// grids have several cells per bucket and a field whose value says which cell answered.

#include <array>
#include <cstdint>
#include <iostream>
#include <string>

#include "support/check.h"
#include "viz/types/unstructuredGrid3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    /// `count` unit hexahedra in a row along x, from x = 0; the value at a vertex is its x.
    UnstructuredScalarField3D hexRow(const int count)
    {
        UnstructuredScalarField3D grid;
        const int nx = count + 1;
        for (int k = 0; k < 2; ++k) {
            for (int j = 0; j < 2; ++j) {
                for (int i = 0; i < nx; ++i) {
                    grid.positions.push_back({float(i), float(j), float(k)});
                    grid.values.push_back(float(i));
                }
            }
        }
        auto id = [nx](const int i, const int j, const int k) { return static_cast<uint32_t>((k * 2 + j) * nx + i); };
        // The corner order of the hexahedron's shape functions: (r, s, t) =
        // (-,-,-) (+,-,-) (+,+,-) (-,+,-) then the same at +t.
        constexpr std::array<std::array<int, 3>, 8> corners{{
            {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
        for (int c = 0; c < count; ++c) {
            grid.cells.push_back({CellType::Hexahedron, static_cast<uint32_t>(grid.connectivity.size())});
            for (const auto& [i, j, k] : corners) {
                grid.connectivity.push_back(id(c + i, j, k));
            }
        }
        grid.updateDomain();
        grid.buildLocator();
        return grid;
    }
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "hexahedra\n";
    {
        const auto grid = hexRow(2);
        bool exact = true;
        for (const float x : {0.25f, 0.75f, 1.25f, 1.75f}) {
            const float got = grid.sampleAt({x, 0.5f, 0.5f});
            if (!near(got, x, 1e-4f)) {
                exact = false;
                std::cout << "    x = " << x << " gave " << got << '\n';
            }
        }
        check(exact, "two cells side by side: a point in either is sampled from its own cell");
    }
    {
        const auto grid = hexRow(8);
        bool exact = true;
        for (int i = 0; i < 64; ++i) {
            const float x = 0.0625f + 0.125f * float(i);
            exact = exact && near(grid.sampleAt({x, 0.3f, 0.7f}), x, 1e-4f);
        }
        check(exact, "eight cells in a row: every sample comes from the cell around it");
    }
    {
        const auto grid = hexRow(2);
        check(near(grid.sampleAt({1.0f, 0.5f, 0.5f}), 1.0f, 1e-4f),
            "a point on the shared face takes the face's value from either cell");
        check(grid.sampleAt({3.0f, 0.5f, 0.5f}) == 0.0f, "a point outside the grid samples as 0");
    }

    std::cout << "\nthe vector field (the same code over Vec3f)\n";
    {
        const auto scalar = hexRow(3);
        UnstructuredVectorField3D field;
        field.positions = scalar.positions;
        field.cells = scalar.cells;
        field.connectivity = scalar.connectivity;
        for (const auto& p : field.positions) {
            field.values.push_back({p[0], 2.0f * p[1], -p[2]});
        }
        field.updateDomain();
        bool exact = true;
        for (const float x : {0.3f, 1.4f, 2.6f}) {
            const Vec3f v = field.sampleAt({x, 0.25f, 0.75f});
            exact = exact && near(v[0], x, 1e-4f) && near(v[1], 0.5f, 1e-4f) && near(v[2], -0.75f, 1e-4f);
        }
        check(exact, "a linear vector field over hexahedra is reproduced, each sample from its own cell");
        check(field.sampleAt({5.0f, 0.5f, 0.5f}) == Vec3f{0.0f, 0.0f, 0.0f}, "and is zero outside the grid");
    }

    std::cout << "\nthe locator\n";
    {
        // Never versioned (version 0) and buildLocator never called: sampling builds it.
        auto grid = hexRow(2);
        UnstructuredScalarField3D fresh;
        fresh.positions = grid.positions;
        fresh.values = grid.values;
        fresh.cells = grid.cells;
        fresh.connectivity = grid.connectivity;
        fresh.updateDomain();
        check(fresh.version == 0 && near(fresh.sampleAt({1.5f, 0.5f, 0.5f}), 1.5f, 1e-4f),
            "a field at version 0 is sampled without an explicit buildLocator");
        // Moving the geometry and bumping the version rebuilds it.
        for (auto& p : fresh.positions) {
            p[0] += 10.0f;
        }
        fresh.updateDomain();
        ++fresh.version;
        check(near(fresh.sampleAt({11.5f, 0.5f, 0.5f}), 1.5f, 1e-4f), "and a version bump rebuilds it for moved geometry");
    }

    std::cout << "\ntetrahedra\n";
    {
        // The unit cube split into five tetrahedra; the value is x + 2y + 3z, linear, so any
        // containing tetrahedron reproduces it exactly.
        UnstructuredScalarField3D grid;
        for (int k = 0; k < 2; ++k) {
            for (int j = 0; j < 2; ++j) {
                for (int i = 0; i < 2; ++i) {
                    grid.positions.push_back({float(i), float(j), float(k)});
                    grid.values.push_back(float(i) + 2.0f * float(j) + 3.0f * float(k));
                }
            }
        }
        // Vertex index = i + 2j + 4k.
        constexpr std::array<std::array<uint32_t, 4>, 5> tets{{
            {0, 1, 2, 4}, {1, 3, 2, 7}, {1, 4, 5, 7}, {2, 4, 6, 7}, {1, 2, 4, 7}}};
        for (const auto& t : tets) {
            grid.cells.push_back({CellType::Tetrahedron, static_cast<uint32_t>(grid.connectivity.size())});
            grid.connectivity.insert(grid.connectivity.end(), t.begin(), t.end());
        }
        grid.updateDomain();
        grid.buildLocator();
        bool exact = true;
        for (const auto& p : {Vec3f{0.1f, 0.2f, 0.3f}, Vec3f{0.9f, 0.8f, 0.1f}, Vec3f{0.5f, 0.5f, 0.5f},
                 Vec3f{0.2f, 0.9f, 0.9f}}) {
            exact = exact && near(grid.sampleAt(p), p[0] + 2.0f * p[1] + 3.0f * p[2], 1e-4f);
        }
        check(exact, "a linear field over five tetrahedra is reproduced exactly");
    }

    return finish("unstructured-grid");
}
