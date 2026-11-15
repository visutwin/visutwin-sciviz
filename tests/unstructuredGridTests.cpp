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

#include <random>
#include <numeric>
#include "support/check.h"
#include "support/mixedGrid.h"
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

    std::cout << "\nwedges and pyramids\n";
    {
        // A linear field is reproduced by every cell kind, so wherever a point of the cube is
        // found, and in whichever cell, it must sample exactly: a point that no cell claims
        // samples as 0, one interpolated wrongly as something else.
        auto linear = [](const Vec3f& p) { return 3.0f + p[0] + 2.0f * p[1] - 1.5f * p[2]; };
        std::mt19937 random(3);
        std::uniform_real_distribution<float> inCube(-1.0f, 1.0f);
        struct Case { MixedCells kinds; const char* what; };
        for (const Case& c : {Case{MixedCells::Wedges, "wedges"}, Case{MixedCells::Pyramids, "pyramids"},
                 Case{MixedCells::All, "hexahedra, wedges and pyramids together"}}) {
            const auto grid = mixedGrid<UnstructuredScalarField3D>(linear, 4, c.kinds);
            float worst = 0.0f;
            for (int i = 0; i < 4000; ++i) {
                const Vec3f p{inCube(random), inCube(random), inCube(random)};
                worst = std::max(worst, std::abs(grid.sampleAt(p) - linear(p)));
            }
            check(worst < 1e-4f, std::string("a linear field is reproduced everywhere in a cube of ") + c.what);
            // On vertices, faces and edges: the grid's own points and the cells' centres.
            float onVertices = 0.0f;
            for (size_t v = 0; v < grid.vertexCount(); ++v) {
                onVertices = std::max(onVertices, std::abs(grid.sampleAt(grid.positions[v]) - grid.values[v]));
            }
            check(onVertices < 1e-4f, "and at its vertices (a pyramid's apex among them)");
        }
        const auto all = mixedGrid<UnstructuredScalarField3D>(linear, 4);
        check(cellCount(all, CellType::Wedge) > 0 && cellCount(all, CellType::Pyramid) > 0 && cellCount(all, CellType::Hexahedron) > 0 &&
                  near(float(cellVolume(all)), 8.0f, 1e-4f),
            "the mixed cube holds every kind, and they fill it");
        check(all.sampleAt({1.5f, 0.0f, 0.0f}) == 0.0f, "outside it samples as 0");

        // One wedge and one pyramid, not axis-aligned, with a field that is not linear: the
        // value is the cell's own interpolation of its vertices'.
        UnstructuredScalarField3D wedge;
        wedge.positions = {{0, 0, 0}, {2, 0, 0.2f}, {0, 1.5f, 0}, {0.1f, 0, 1}, {2.2f, 0.1f, 1.3f}, {0, 1.4f, 1.1f}};
        wedge.values = {0, 1, 2, 3, 5, 8};
        wedge.cells.push_back({CellType::Wedge, 0});
        wedge.connectivity = {0, 1, 2, 3, 4, 5};
        wedge.updateDomain();
        {
            const float r = 0.3f, s = 0.25f, t = 0.6f, l = 1 - r - s;
            const float w[6] = {l * (1 - t), r * (1 - t), s * (1 - t), l * t, r * t, s * t};
            Vec3f p{0, 0, 0};
            float value = 0.0f;
            for (int i = 0; i < 6; ++i) {
                p = vecmath::add(p, vecmath::scale(wedge.positions[size_t(i)], w[i]));
                value += w[i] * wedge.values[size_t(i)];
            }
            check(near(wedge.sampleAt(p), value, 1e-4f), "a skewed wedge interpolates by its shape functions");
            check(wedge.cellContains(0, p) && !wedge.cellContains(0, {1.9f, 1.3f, 0.5f}),
                "and holds the points inside it only (not all of its bounding box)");
        }
        UnstructuredScalarField3D pyramid;
        pyramid.positions = {{0, 0, 0}, {2, 0, 0}, {2.2f, 1.8f, 0.3f}, {0, 2, 0}, {0.8f, 0.9f, 1.5f}};
        pyramid.values = {1, 2, 4, 3, 10};
        pyramid.cells.push_back({CellType::Pyramid, 0});
        pyramid.connectivity = {0, 1, 2, 3, 4};
        pyramid.updateDomain();
        {
            bool exact = true;
            for (const auto [r, s, t] : {std::array{0.3f, 0.6f, 0.2f}, {0.9f, 0.1f, 0.5f}, {0.5f, 0.5f, 0.97f}, {0.2f, 0.8f, 0.0f}}) {
                const float w[5] = {(1 - r) * (1 - s) * (1 - t), r * (1 - s) * (1 - t), r * s * (1 - t), (1 - r) * s * (1 - t), t};
                Vec3f p{0, 0, 0};
                float value = 0.0f;
                for (int i = 0; i < 5; ++i) {
                    p = vecmath::add(p, vecmath::scale(pyramid.positions[size_t(i)], w[i]));
                    value += w[i] * pyramid.values[size_t(i)];
                }
                exact = exact && near(pyramid.sampleAt(p), value, 2e-4f);
            }
            check(exact, "a pyramid with a warped base interpolates by its shape functions, near its apex too");
            check(near(pyramid.sampleAt(pyramid.positions[4]), 10.0f, 1e-4f) && !pyramid.cellContains(0, {0.1f, 0.1f, 1.4f}),
                "at the apex it has the apex's value; beside the apex, in the box, it holds nothing");
        }
        const auto flow = mixedGrid<UnstructuredVectorField3D>([](const Vec3f& p) { return Vec3f{p[1], -p[0], 0.5f * p[2]}; }, 4);
        const Vec3f at{0.31f, -0.52f, 0.77f};
        const Vec3f sampled = flow.sampleAt(at);
        check(near(sampled[0], at[1], 1e-4f) && near(sampled[1], -at[0], 1e-4f) && near(sampled[2], 0.5f * at[2], 1e-4f),
            "a vector field over the mixed cube likewise");
    }

    std::cout << "\ncells of very different sizes\n";
    {
        // 24^3 hexahedra, each 1.25 times the one before along every axis: the first corner's
        // cells are thousands of times smaller than the last's, and thousands of them fall into
        // one bucket of a uniform grid.
        auto build = [](const float ratio) {
            constexpr int n = 24;
            std::vector<float> c{0.0f};
            float x = 0.0f, width = 1.0f;
            for (int i = 0; i < n; ++i) {
                x += width;
                width *= ratio;
                c.push_back(x);
            }
            for (auto& v : c) v /= x;
            UnstructuredScalarField3D g;
            for (int k = 0; k <= n; ++k)
                for (int j = 0; j <= n; ++j)
                    for (int i = 0; i <= n; ++i) {
                        g.positions.push_back({c[size_t(i)], c[size_t(j)], c[size_t(k)]});
                        g.values.push_back(c[size_t(i)] + 2.0f * c[size_t(j)] + 3.0f * c[size_t(k)]);
                    }
            auto id = [](const int i, const int j, const int k) { return static_cast<uint32_t>((k * (n + 1) + j) * (n + 1) + i); };
            constexpr std::array<std::array<int, 3>, 8> corner{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
            for (int k = 0; k < n; ++k)
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < n; ++i) {
                        g.cells.push_back({CellType::Hexahedron, static_cast<uint32_t>(g.connectivity.size())});
                        for (const auto& o : corner) g.connectivity.push_back(id(i + o[0], j + o[1], k + o[2]));
                    }
            g.updateDomain();
            return g;
        };
        const auto even = build(1.0f);
        const auto graded = build(1.25f);
        check(even.locatorKind() == CellLocatorKind::Buckets, "cells of one size are found through buckets");
        check(graded.locatorKind() == CellLocatorKind::Tree, "a mesh refined toward a corner through a tree");
        std::mt19937 random(9);
        for (const auto* grid : {&even, &graded}) {
            float worst = 0.0f;
            // Everywhere, and in the corner where the small cells are.
            for (const float span : {1.0f, 0.01f}) {
                std::uniform_real_distribution<float> in(0.0f, span);
                for (int i = 0; i < 3000; ++i) {
                    const Vec3f p{in(random), in(random), in(random)};
                    worst = std::max(worst, std::abs(grid->sampleAt(p) - (p[0] + 2.0f * p[1] + 3.0f * p[2])));
                }
            }
            for (size_t v = 0; v < grid->vertexCount(); v += 7) {
                worst = std::max(worst, std::abs(grid->sampleAt(grid->positions[v]) - grid->values[v]));
            }
            check(worst < 1e-4f, grid == &even ? "every point is found and sampled (buckets)" : "every point is found and sampled (tree)");
        }
        const Vec3f inSmall{0.5f * graded.positions[1][0], 0.5f * graded.positions[1][0], 0.5f * graded.positions[1][0]};
        const auto cell = graded.findCell(inSmall);
        check(cell && *cell == 0 && near(graded.cellLengthAt(inSmall), std::sqrt(3.0f) * graded.positions[1][0], 1e-6f) &&
                  !graded.findCell({2.0f, 0.0f, 0.0f}) && graded.cellLengthAt({2.0f, 0.0f, 0.0f}) == 0.0f,
            "findCell names the cell at a point, cellLengthAt its diagonal; neither finds one outside");
        auto moved = graded;
        for (auto& p : moved.positions) p[0] += 5.0f;
        moved.updateDomain();
        ++moved.version;
        check(moved.locatorKind() == CellLocatorKind::Tree && near(moved.sampleAt({5.5f, 0.5f, 0.5f}), 0.5f + 1.0f + 1.5f, 1e-4f),
            "a version bump rebuilds the tree for moved geometry");
    }

    std::cout << "\nsplitting into tetrahedra\n";
    {
        // Each kind's tetrahedra fill it: their volume is the cell's.
        auto one = [](const CellType type, std::vector<Vec3f> positions, const double volume, const size_t count) {
            UnstructuredScalarField3D g;
            g.positions = std::move(positions);
            g.values.assign(g.positions.size(), 0.0f);
            g.cells.push_back({type, 0});
            g.connectivity.resize(g.positions.size());
            std::iota(g.connectivity.begin(), g.connectivity.end(), 0u);
            bool every = true;
            // Whatever the vertices' numbers: every way of numbering the same cell.
            std::vector<uint32_t> numbers(g.positions.size());
            std::iota(numbers.begin(), numbers.end(), 0u);
            std::mt19937 random(5);
            for (int trial = 0; trial < 50; ++trial) {
                std::shuffle(numbers.begin(), numbers.end(), random);
                UnstructuredScalarField3D h = g;
                for (size_t v = 0; v < numbers.size(); ++v) h.positions[numbers[v]] = g.positions[v];
                h.connectivity = numbers;
                size_t tets = 0;
                cellTetrahedra(type, h.connectivity.data(), [&](const std::array<uint32_t, 4>&) { ++tets; });
                every = every && tets == count && near(float(cellVolume(h)), float(volume), 1e-5f);
            }
            return every;
        };
        check(one(CellType::Pyramid, {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0.5f, 0.5f, 1}}, 1.0 / 3.0, 2),
            "a pyramid: two tetrahedra with its volume, however its vertices are numbered");
        check(one(CellType::Wedge, {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}}, 0.5, 3),
            "a wedge: three");
        check(one(CellType::Hexahedron, {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}, 1.0, 6),
            "a hexahedron: six");
        check(vtkCellType(CellType::Wedge) == 13 && vtkCellType(CellType::Pyramid) == 14 && cellTypeFromVtk(13) == CellType::Wedge &&
                  cellTypeFromVtk(14) == CellType::Pyramid && cellTypeFromVtk(10) == CellType::Tetrahedron && !cellTypeFromVtk(5) &&
                  cellVertexCount(CellType::Pyramid) == 5 && cellVertexCount(CellType::Wedge) == 6,
            "the kinds have VTK's numbers and their vertex counts");
    }

    return finish("unstructured-grid");
}
