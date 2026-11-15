// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// A cube of cells of every kind, for the tests of unstructured grids: n^3 boxes over [-1, 1]^3,
// each a hexahedron, two wedges, or six pyramids about a vertex at its centre. Whole columns
// (along z) are wedges, so that wedges meet in triangles; the other columns alternate hexahedra
// and pyramids. Every face between two cells is one both have: wedges meet hexahedra and pyramids
// in quadrilaterals, hexahedra meet pyramids in quadrilaterals, wedges meet wedges in both.
//
// Its vertices can be numbered at random, which a grid from a mesh generator's are: how cells are
// split into tetrahedra depends on the numbers.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "viz/types/gridHelpers3d.h"
#include "viz/types/unstructuredGrid3d.h"

namespace vis::test
{
    enum class MixedCells
    {
        All,          ///< hexahedra, wedges and pyramids
        Hexahedra,
        Wedges,
        Pyramids
    };

    /// The grid with value f(position) at every vertex.
    template <class Grid, class F>
    Grid mixedGrid(F&& f, const int n, const MixedCells kinds = MixedCells::All, const bool shuffled = false)
    {
        Grid g;
        auto vertex = [&](const Vec3f& p) {
            g.positions.push_back(p);
            g.values.push_back(f(p));
            return static_cast<uint32_t>(g.positions.size() - 1);
        };
        for (int k = 0; k <= n; ++k)
            for (int j = 0; j <= n; ++j)
                for (int i = 0; i <= n; ++i) {
                    vertex({-1.0f + 2.0f * i / n, -1.0f + 2.0f * j / n, -1.0f + 2.0f * k / n});
                }
        auto id = [n](const int i, const int j, const int k) { return static_cast<uint32_t>((k * (n + 1) + j) * (n + 1) + i); };
        constexpr std::array<std::array<int, 3>, 8> corner{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
        constexpr std::array<std::array<int, 4>, 6> faces{{{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}}};
        auto cell = [&](const CellType type, const std::initializer_list<uint32_t> vertices) {
            g.cells.push_back({type, static_cast<uint32_t>(g.connectivity.size())});
            g.connectivity.insert(g.connectivity.end(), vertices);
        };
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) {
                    std::array<uint32_t, 8> c{};
                    for (size_t v = 0; v < 8; ++v) c[v] = id(i + corner[v][0], j + corner[v][1], k + corner[v][2]);
                    MixedCells kind = kinds;
                    if (kind == MixedCells::All) {
                        kind = (i + j) % 2 == 0 ? MixedCells::Wedges : (k % 2 == 0 ? MixedCells::Hexahedra : MixedCells::Pyramids);
                    }
                    if (kind == MixedCells::Hexahedra) {
                        cell(CellType::Hexahedron, {c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]});
                    } else if (kind == MixedCells::Wedges) {
                        // Across one diagonal of the bottom or the other, by the column.
                        if (i % 2 == 0) {
                            cell(CellType::Wedge, {c[0], c[1], c[2], c[4], c[5], c[6]});
                            cell(CellType::Wedge, {c[0], c[2], c[3], c[4], c[6], c[7]});
                        } else {
                            cell(CellType::Wedge, {c[1], c[2], c[3], c[5], c[6], c[7]});
                            cell(CellType::Wedge, {c[1], c[3], c[0], c[5], c[7], c[4]});
                        }
                    } else {
                        const uint32_t centre = vertex({-1.0f + (2.0f * i + 1.0f) / n, -1.0f + (2.0f * j + 1.0f) / n,
                            -1.0f + (2.0f * k + 1.0f) / n});
                        for (const auto& face : faces) {
                            cell(CellType::Pyramid, {c[size_t(face[0])], c[size_t(face[1])], c[size_t(face[2])], c[size_t(face[3])], centre});
                        }
                    }
                }
        if (shuffled) {
            std::vector<uint32_t> to(g.positions.size());
            std::iota(to.begin(), to.end(), 0u);
            std::mt19937 random(11);
            std::shuffle(to.begin(), to.end(), random);
            auto positions = g.positions;
            auto values = g.values;
            for (size_t v = 0; v < to.size(); ++v) {
                positions[to[v]] = g.positions[v];
                values[to[v]] = g.values[v];
            }
            g.positions = std::move(positions);
            g.values = std::move(values);
            for (auto& v : g.connectivity) v = to[v];
        }
        g.updateDomain();
        return g;
    }

    /// The cells' volume, as that of the tetrahedra they split into.
    template <class Grid>
    double cellVolume(const Grid& g)
    {
        using namespace vecmath;
        double volume = 0.0;
        for (const auto& cell : g.cells) {
            cellTetrahedra(cell.type, &g.connectivity[cell.offset], [&](const std::array<uint32_t, 4>& t) {
                volume += std::abs(double(dot(sub(g.positions[t[1]], g.positions[t[0]]),
                              cross(sub(g.positions[t[2]], g.positions[t[0]]), sub(g.positions[t[3]], g.positions[t[0]]))))) / 6.0;
            });
        }
        return volume;
    }

    inline size_t cellCount(const auto& g, const CellType type)
    {
        size_t count = 0;
        for (const auto& cell : g.cells) count += cell.type == type;
        return count;
    }
}
