// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Isosurfaces and slices of unstructured fields (marching tetrahedra, hexahedra split six ways).
//
// A sphere inside the grid must come out closed and consistently wound: every edge shared by
// exactly two triangles, once in each direction. That holds only if neighbouring hexahedra split
// their shared faces the same way, which is what splitting from the lowest-numbered vertex is for
// (and holds for cells of every kind, however the vertices are numbered). The same grid given as
// hexahedra and as their tetrahedra must give the same surface. A slice of a linear field lies on
// its plane, covers the cross-section and carries the field's exact values.

#include <cmath>
#include <iostream>
#include <map>
#include <utility>

#include <string>

#include "support/check.h"
#include "support/mixedGrid.h"
#include "viz/algorithms/unstructuredContour3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    constexpr int N = 12;   // cells per axis over [-1, 1]

    /// N^3 hexahedra over [-1, 1]^3 (or their 6 N^3 tetrahedra), value f(position).
    template <class F>
    UnstructuredScalarField3D grid(F&& f, const bool asTetrahedra)
    {
        UnstructuredScalarField3D g;
        for (int k = 0; k <= N; ++k)
            for (int j = 0; j <= N; ++j)
                for (int i = 0; i <= N; ++i) {
                    const Vec3f p{-1.0f + 2.0f * i / N, -1.0f + 2.0f * j / N, -1.0f + 2.0f * k / N};
                    g.positions.push_back(p);
                    g.values.push_back(f(p));
                }
        auto id = [](const int i, const int j, const int k) { return static_cast<uint32_t>((k * (N + 1) + j) * (N + 1) + i); };
        constexpr std::array<std::array<int, 3>, 8> corner{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
        constexpr std::array<std::array<int, 4>, 6> tets{{{0, 1, 2, 6}, {0, 1, 5, 6}, {0, 3, 2, 6}, {0, 3, 7, 6}, {0, 4, 5, 6}, {0, 4, 7, 6}}};
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < N; ++i) {
                    std::array<uint32_t, 8> c{};
                    for (int v = 0; v < 8; ++v) {
                        c[v] = id(i + corner[v][0], j + corner[v][1], k + corner[v][2]);
                    }
                    if (asTetrahedra) {
                        for (const auto& t : tets) {
                            g.cells.push_back({CellType::Tetrahedron, static_cast<uint32_t>(g.connectivity.size())});
                            for (const int v : t) g.connectivity.push_back(c[v]);
                        }
                    } else {
                        g.cells.push_back({CellType::Hexahedron, static_cast<uint32_t>(g.connectivity.size())});
                        g.connectivity.insert(g.connectivity.end(), c.begin(), c.end());
                    }
                }
        g.updateDomain();
        return g;
    }

    float radius(const Vec3f& p) { return std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]); }

    /// Closed and consistently wound: each directed edge once, and its reverse once.
    bool closedAndOriented(const std::vector<uint32_t>& indices)
    {
        std::map<std::pair<uint32_t, uint32_t>, int> directed;
        for (size_t t = 0; t + 2 < indices.size(); t += 3) {
            for (int e = 0; e < 3; ++e) {
                ++directed[{indices[t + e], indices[t + (e + 1) % 3]}];
            }
        }
        for (const auto& [edge, count] : directed) {
            if (count != 1 || directed.count({edge.second, edge.first}) == 0 || directed.at({edge.second, edge.first}) != 1) {
                return false;
            }
        }
        return !directed.empty();
    }
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "isosurface\n";
    const auto hexes = grid(radius, false);
    MarchingCubesParams params;
    params.isovalue = 0.6f;
    const auto sphere = UnstructuredContour3D::isosurface(hexes, params);
    {
        float worst = 0.0f;
        for (const auto& v : sphere.vertices) {
            worst = std::max(worst, std::abs(radius(v.position) - 0.6f));
        }
        check(sphere.triangleCount() > 500 && worst < 0.03f, "the sphere of radius 0.6, within the tetrahedra's linear error");
        check(closedAndOriented(sphere.indices), "closed and consistently wound across the hexahedra's shared faces");
        size_t inward = 0, faces = 0;
        for (size_t t = 0; t + 2 < sphere.indices.size(); t += 3) {
            const auto& a = sphere.vertices[sphere.indices[t]].position;
            const auto& b = sphere.vertices[sphere.indices[t + 1]].position;
            const auto& c = sphere.vertices[sphere.indices[t + 2]].position;
            const Vec3f n = vecmath::cross(vecmath::sub(b, a), vecmath::sub(c, a));
            ++faces;
            inward += vecmath::dot(n, a) < 0.0f ? 1 : 0;
        }
        bool normalsInward = true;
        for (const auto& v : sphere.vertices) {
            normalsInward = normalsInward && vecmath::dot(v.normal, v.position) < 0.0f;
        }
        check(inward == faces && normalsInward, "facing toward lower values (into the distance field's sphere), fronts and normals");
        params.flipNormals = true;
        const auto flipped = UnstructuredContour3D::isosurface(hexes, params);
        params.flipNormals = false;
        check(!flipped.vertices.empty() && vecmath::dot(flipped.vertices[0].normal, flipped.vertices[0].position) > 0.0f &&
                  closedAndOriented(flipped.indices),
            "flipNormals turns it outward");
    }
    {
        const auto tets = grid(radius, true);
        const auto same = UnstructuredContour3D::isosurface(tets, params);
        check(same.triangleCount() == sphere.triangleCount() && same.vertexCount() == sphere.vertexCount(),
            "the same grid as explicit tetrahedra gives the same surface");
    }

    std::cout << "\nevery kind of cell\n";
    {
        struct Case { MixedCells kinds; bool shuffled; const char* what; };
        for (const Case& c : {Case{MixedCells::All, false, "hexahedra, wedges and pyramids together"},
                 Case{MixedCells::All, true, "the same with its vertices numbered at random"},
                 Case{MixedCells::Hexahedra, true, "hexahedra numbered at random"},
                 Case{MixedCells::Wedges, true, "wedges numbered at random"},
                 Case{MixedCells::Pyramids, true, "pyramids numbered at random"}}) {
            const auto field = mixedGrid<UnstructuredScalarField3D>(radius, N, c.kinds, c.shuffled);
            const auto surface = UnstructuredContour3D::isosurface(field, params);
            float worst = 0.0f;
            for (const auto& v : surface.vertices) {
                worst = std::max(worst, std::abs(radius(v.position) - 0.6f));
            }
            check(surface.triangleCount() > 500 && worst < 0.03f && closedAndOriented(surface.indices),
                std::string("the sphere, closed across every shared face: ") + c.what);
        }
        const auto mixed = mixedGrid<UnstructuredScalarField3D>([](const Vec3f& p) { return p[0] + 2.0f * p[1]; }, N, MixedCells::All, true);
        const auto cut = UnstructuredContour3D::slice(mixed, {0.3f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f});
        float area = 0.0f;
        bool exact = true;
        for (size_t t = 0; t + 2 < cut.indices.size(); t += 3) {
            const Vec3f& a = cut.positions[cut.indices[t]];
            area += 0.5f * vecmath::length(vecmath::cross(vecmath::sub(cut.positions[cut.indices[t + 1]], a),
                              vecmath::sub(cut.positions[cut.indices[t + 2]], a)));
        }
        for (size_t i = 0; i < cut.positions.size(); ++i) {
            exact = exact && near(cut.values[i], cut.positions[i][0] + 2.0f * cut.positions[i][1], 1e-4f);
        }
        check(near(area, 4.0f, 1e-3f) && exact, "a slice of the mixed cube covers its cross-section, with the field's values");
    }

    std::cout << "\nslice\n";
    {
        auto linear = [](const Vec3f& p) { return p[0] + 2.0f * p[1] + 3.0f * p[2]; };
        const auto field = grid(linear, false);
        const auto cut = UnstructuredContour3D::slice(field, {0.3f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f});
        bool onPlane = !cut.empty(), exactValues = true;
        for (size_t i = 0; i < cut.positions.size(); ++i) {
            onPlane = onPlane && near(cut.positions[i][0], 0.3f, 1e-5f) && cut.normals[i] == Vec3f{1, 0, 0};
            exactValues = exactValues && near(cut.values[i], linear(cut.positions[i]), 1e-4f);
        }
        float area = 0.0f;
        bool facing = true;
        for (size_t t = 0; t + 2 < cut.indices.size(); t += 3) {
            const auto& a = cut.positions[cut.indices[t]];
            const Vec3f n = vecmath::cross(vecmath::sub(cut.positions[cut.indices[t + 1]], a), vecmath::sub(cut.positions[cut.indices[t + 2]], a));
            area += 0.5f * vecmath::length(n);
            facing = facing && n[0] > 0.0f;
        }
        check(onPlane, "a slice at x = 0.3 lies on its plane, its normal the plane's");
        check(near(area, 4.0f, 1e-3f) && facing, "covers the 2 x 2 cross-section, every triangle facing along the normal");
        check(exactValues, "and carries the field's values (exact for a linear field)");
        check(UnstructuredContour3D::slice(field, {5.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}).empty(), "a plane missing the grid gives nothing");
    }

    return finish("unstructured-contour");
}
