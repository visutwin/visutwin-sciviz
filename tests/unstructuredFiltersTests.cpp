// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// Threshold, clip and boundary surface of unstructured grids (viz/algorithms/unstructuredFilters.h)
// on a cube of hexahedra, and of the tetrahedra they split into. What a filter keeps is measured:
// the cells' volume against the part of the cube it should be, and its boundary surface must be
// closed with that part's area, which holds only when neighbouring cells were cut the same way
// along the faces they share.

#include <cmath>
#include <iostream>
#include <string>

#include "support/check.h"
#include "support/meshChecks.h"
#include "support/mixedGrid.h"
#include "viz/algorithms/unstructuredFilters.h"

using namespace vis;
using namespace vis::test;

namespace
{
    constexpr int N = 8;   // cells per axis over [-1, 1]
    constexpr double pi = 3.14159265358979323846;
    constexpr std::array<std::array<int, 4>, 6> kTets{{{0, 1, 2, 6}, {0, 1, 5, 6}, {0, 3, 2, 6}, {0, 3, 7, 6}, {0, 4, 5, 6}, {0, 4, 7, 6}}};

    template <class Grid, class F>
    Grid grid(F&& f, const bool asTetrahedra, const int n = N)
    {
        Grid g;
        for (int k = 0; k <= n; ++k)
            for (int j = 0; j <= n; ++j)
                for (int i = 0; i <= n; ++i) {
                    const Vec3f p{-1.0f + 2.0f * i / n, -1.0f + 2.0f * j / n, -1.0f + 2.0f * k / n};
                    g.positions.push_back(p);
                    g.values.push_back(f(p));
                }
        auto id = [n](const int i, const int j, const int k) { return static_cast<uint32_t>((k * (n + 1) + j) * (n + 1) + i); };
        constexpr std::array<std::array<int, 3>, 8> corner{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) {
                    std::array<uint32_t, 8> c{};
                    for (size_t v = 0; v < 8; ++v) c[v] = id(i + corner[v][0], j + corner[v][1], k + corner[v][2]);
                    if (asTetrahedra) {
                        for (const auto& t : kTets) {
                            g.cells.push_back({CellType::Tetrahedron, static_cast<uint32_t>(g.connectivity.size())});
                            for (const int v : t) g.connectivity.push_back(c[size_t(v)]);
                        }
                    } else {
                        g.cells.push_back({CellType::Hexahedron, static_cast<uint32_t>(g.connectivity.size())});
                        g.connectivity.insert(g.connectivity.end(), c.begin(), c.end());
                    }
                }
        g.updateDomain();
        return g;
    }

    bool rel(const double value, const double expected, const double tolerance)
    {
        return std::abs(value - expected) <= tolerance * std::abs(expected);
    }
}

int main()
{
    auto xOf = [](const Vec3f& p) { return p[0]; };

    std::cout << "threshold\n";
    {
        const auto g = grid<UnstructuredScalarField3D>(xOf, false);
        const auto all = thresholdCells(g, -0.5f, 0.5f);
        check(all.cellCount() == 4 * N * N && all.vertexCount() == 5 * (N + 1) * (N + 1),
            "the cells with every vertex in the range, and the vertices they use");
        check(all.valid() && near(all.domain.min[0], -0.5f, 1e-6f) && near(all.domain.max[0], 0.5f, 1e-6f) &&
                  near(all.domain.max[1], 1.0f, 1e-6f),
            "its box the slab's");
        bool values = true;
        for (size_t i = 0; i < all.vertexCount(); ++i) values = values && all.values[i] == all.positions[i][0];
        check(values, "each vertex with its value");
        check(near(all.sampleAt({0.3f, 0.2f, -0.7f}), 0.3f, 1e-5f) && all.sampleAt({0.8f, 0.0f, 0.0f}) == 0.0f,
            "it samples as a grid: the field inside, nothing where cells were dropped");
        const auto any = thresholdCells(g, -0.5f, 0.5f, ThresholdMode::AnyVertex);
        check(any.cellCount() == 6 * N * N, "AnyVertex takes the cells that reach into the range too");
        check(thresholdCells(g, 5.0f, 6.0f).cellCount() == 0 && !thresholdCells(g, 5.0f, 6.0f).valid(), "a range with nothing in it: no cells");
        check(thresholdCells(grid<UnstructuredScalarField3D>(xOf, true), -0.5f, 0.5f).cellCount() == 6 * 4 * N * N,
            "tetrahedra likewise");

        // A vector field by a scalar of the caller's: its speed.
        const auto flow = grid<UnstructuredVectorField3D>([](const Vec3f& p) { return Vec3f{p[0], 0.0f, 0.0f}; }, false);
        std::vector<float> speed(flow.vertexCount());
        for (size_t i = 0; i < speed.size(); ++i) speed[i] = std::abs(flow.values[i][0]);
        const auto slow = thresholdCells(flow, std::span<const float>(speed), 0.0f, 0.25f);
        check(slow.cellCount() == 2 * N * N && slow.values.size() == slow.positions.size(), "a vector field thresholded by its speed");

        Volume3D volume;
        volume.domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        volume.resize({N + 1, N + 1, N + 1});
        for (int z = 0; z <= N; ++z)
            for (int y = 0; y <= N; ++y)
                for (int x = 0; x <= N; ++x) volume.at(x, y, z) = -1.0f + 2.0f * x / N;
        const auto fromVolume = thresholdVolume(volume, -0.5f, 0.5f);
        check(fromVolume.cellCount() == 4 * N * N && cellCount(fromVolume, CellType::Hexahedron) == fromVolume.cellCount() &&
                  rel(cellVolume(fromVolume), 4.0, 1e-5) && near(fromVolume.sampleAt({0.3f, 0.2f, -0.7f}), 0.3f, 1e-5f),
            "a uniform volume's cells in the range, as hexahedra at their places");
        volume.missing.assign(volume.data.size(), 0);
        volume.missing[volume.index(4, 4, 4)] = 1;
        check(thresholdVolume(volume, -0.5f, 0.5f).cellCount() == 4 * N * N - 8, "without the cells at a missing sample");
    }

    std::cout << "\nboundary surface\n";
    for (const bool tets : {false, true}) {
        const auto g = grid<UnstructuredScalarField3D>(xOf, tets);
        const UnstructuredSlice surface = boundarySurface(g);
        const IsosurfaceMesh mesh = toIsosurfaceMesh(surface);
        const std::string which = tets ? " (tetrahedra)" : " (hexahedra)";
        check(surface.triangleCount() == 12 * N * N, "the cube's outer faces only" + which);
        check(isClosed(mesh) && rel(meshArea(mesh), 24.0, 1e-5) && rel(meshVolume(mesh), 8.0, 1e-5),
            "closed, facing out, with the cube's area and volume");
        bool carried = true;
        for (size_t i = 0; i < surface.positions.size(); ++i) {
            carried = carried && surface.values[i] == surface.positions[i][0];
        }
        check(carried && normalsAgree(mesh) == 1.0, "the field's value and the face's normal at each vertex");
    }

    std::cout << "\nclip by a plane\n";
    for (const bool tets : {false, true}) {
        const std::string which = tets ? " (tetrahedra)" : " (hexahedra)";
        const auto g = grid<UnstructuredScalarField3D>(xOf, tets);
        // x >= 0.1, between the grid's planes: a 0.9 x 2 x 2 box.
        const auto part = clipByPlane(g, {{0.1f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}});
        check(rel(cellVolume(part), 3.6, 1e-4), "the cells' volume is the kept part's" + which);
        if (!tets) {
            check(cellCount(part, CellType::Hexahedron) == 3 * N * N && cellCount(part, CellType::Tetrahedron) > 0,
                "cells wholly kept stay hexahedra, the cut ones become tetrahedra");
        }
        float lowest = 1.0f;
        bool values = true;
        for (size_t i = 0; i < part.vertexCount(); ++i) {
            lowest = std::min(lowest, part.positions[i][0]);
            values = values && near(part.values[i], part.positions[i][0], 1e-5f);
        }
        check(near(lowest, 0.1f, 1e-5f) && values, "cut at the plane, the field interpolated to the cut");
        const IsosurfaceMesh skin = toIsosurfaceMesh(boundarySurface(part));
        check(isClosed(skin), "its boundary surface is closed: the cut is capped");
        check(rel(meshArea(skin), 2 * 4.0 + 4 * 1.8, 1e-4) && rel(meshVolume(skin), 3.6, 1e-4),
            "with the box's area and volume: no face inside it left over");
        check(near(part.sampleAt({0.5f, 0.3f, -0.2f}), 0.5f, 1e-5f) && near(part.sampleAt({0.15f, 0.3f, -0.2f}), 0.15f, 1e-4f) &&
                  part.sampleAt({-0.5f, 0.0f, 0.0f}) == 0.0f,
            "it samples as a grid, in the cut cells too");

        // An oblique plane through the centre: half the cube, whatever its direction.
        const auto half = clipByPlane(g, {{0.0f, 0.0f, 0.0f}, {1.0f, 2.0f, 3.0f}});
        const IsosurfaceMesh halfSkin = toIsosurfaceMesh(boundarySurface(half));
        check(rel(cellVolume(half), 4.0, 1e-4) && isClosed(halfSkin) && rel(meshVolume(halfSkin), 4.0, 1e-4),
            "an oblique plane through the centre keeps half, closed");
        check(clipByPlane(g, {{5.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}}).cellCount() == 0, "a plane past the grid keeps nothing");
        check(clipByPlane(g, {{-5.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}}).cellCount() == g.cellCount(), "one before it, every cell as it was");
    }
    {
        const auto flow = grid<UnstructuredVectorField3D>([](const Vec3f& p) { return Vec3f{p[0], p[1], 0.0f}; }, false);
        const auto part = clipByPlane(flow, {{0.1f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}});
        bool values = true;
        for (size_t i = 0; i < part.vertexCount(); ++i) {
            values = values && near(part.values[i][0], part.positions[i][0], 1e-5f) && near(part.values[i][1], part.positions[i][1], 1e-5f);
        }
        check(rel(cellVolume(part), 3.6, 1e-4) && values, "a vector field is clipped the same, its vectors interpolated");
    }

    std::cout << "\nclip by the field's value\n";
    for (const bool tets : {false, true}) {
        const std::string which = tets ? " (tetrahedra)" : " (hexahedra)";
        const auto g = grid<UnstructuredScalarField3D>([](const Vec3f& p) { return vecmath::length(p); }, tets, 16);
        const auto ball = clipByScalar(g, 0.8f, false);
        const double expected = 4.0 / 3.0 * pi * 0.512;
        check(rel(cellVolume(ball), expected, 0.03), "the part below 0.8 of a distance field is the ball" + which);
        const IsosurfaceMesh skin = toIsosurfaceMesh(boundarySurface(ball));
        check(isClosed(skin) && rel(meshVolume(skin), cellVolume(ball), 1e-4) && rel(meshArea(skin), 4 * pi * 0.64, 0.03),
            "its boundary surface closed, the sphere");
        const auto rest = clipByScalar(g, 0.8f);
        check(rel(cellVolume(rest) + cellVolume(ball), 8.0, 1e-4), "what is above and what is below make up the cube");
    }

    std::cout << "\nevery kind of cell\n";
    for (const bool shuffled : {false, true}) {
        const std::string which = shuffled ? " (vertices numbered at random)" : "";
        const auto g = mixedGrid<UnstructuredScalarField3D>(xOf, N, MixedCells::All, shuffled);
        const IsosurfaceMesh whole = toIsosurfaceMesh(boundarySurface(g));
        check(isClosed(whole) && rel(meshArea(whole), 24.0, 1e-5) && rel(meshVolume(whole), 8.0, 1e-5),
            "the boundary surface of hexahedra, wedges and pyramids together is the cube's" + which);
        const auto slab = thresholdCells(g, -0.5f, 0.5f);
        check(rel(cellVolume(slab), 4.0, 1e-5) && cellCount(slab, CellType::Wedge) > 0 &&
                  cellCount(slab, CellType::Pyramid) > 0 && cellCount(slab, CellType::Hexahedron) > 0,
            "a threshold keeps the slab's cells, of every kind");
        const auto part = clipByPlane(g, {{0.1f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}});
        const IsosurfaceMesh skin = toIsosurfaceMesh(boundarySurface(part));
        check(rel(cellVolume(part), 3.6, 1e-4) && cellCount(part, CellType::Wedge) > 0 &&
                  cellCount(part, CellType::Pyramid) > 0,
            "a plane's clip keeps the part's volume, the cells it does not cross as they were");
        check(isClosed(skin) && rel(meshArea(skin), 15.2, 1e-4) && rel(meshVolume(skin), 3.6, 1e-4),
            "and its boundary surface is the box, closed: cut cells of every kind agree on their faces");
        const auto half = clipByPlane(g, {{0.0f, 0.0f, 0.0f}, {1.0f, 2.0f, 3.0f}});
        const IsosurfaceMesh halfSkin = toIsosurfaceMesh(boundarySurface(half));
        check(rel(cellVolume(half), 4.0, 1e-4) && isClosed(halfSkin) && rel(meshVolume(halfSkin), 4.0, 1e-4),
            "an oblique plane through the centre keeps half, closed");
        check(near(part.sampleAt({0.5f, 0.3f, -0.2f}), 0.5f, 1e-4f) && near(part.sampleAt({0.13f, -0.6f, 0.4f}), 0.13f, 1e-4f),
            "the clipped grid samples as a grid");
    }
    {
        const auto g = mixedGrid<UnstructuredScalarField3D>([](const Vec3f& p) { return vecmath::length(p); }, 16, MixedCells::All, true);
        const auto ball = clipByScalar(g, 0.8f, false);
        const IsosurfaceMesh skin = toIsosurfaceMesh(boundarySurface(ball));
        check(rel(cellVolume(ball), 4.0 / 3.0 * pi * 0.512, 0.03) && isClosed(skin) && rel(meshVolume(skin), cellVolume(ball), 1e-4),
            "clipped by the field's value: the ball, its boundary surface closed");
    }

    return finish("unstructured filters");
}
