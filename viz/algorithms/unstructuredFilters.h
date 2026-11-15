// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// Filters over the cells of an unstructured grid (tetrahedra and hexahedra with a value at every
// vertex), each giving a grid of the same kind:
//
//   thresholdCells    the cells whose vertex values lie in a range
//   thresholdVolume   the same of a uniform volume's cells, as hexahedra
//   clipCells         the part where a level at the vertices is not negative: cells wholly in it
//                     as they are, the crossed ones cut, as tetrahedra
//   clipByPlane       ... the part on a plane's normal side
//   clipByScalar      ... the part where the field is above (or below) a value
//   boundarySurface   the outer faces, as triangles with the field's value at each vertex: what
//                     is drawn of a thresholded or clipped grid, the cut closed by the cells' own
//                     faces
//
// A crossed hexahedron is split into the six tetrahedra around its 0-6 diagonal first (as
// unstructuredContour3d.h splits it), and what a cut leaves of a tetrahedron (a tetrahedron or a
// prism) into tetrahedra whose diagonals start at the lowest-numbered vertex of each face, so
// neighbouring cells agree on the faces they share (Dompierre et al., "How to subdivide pyramids,
// prisms and hexahedra into tetrahedra", 1999).
//
// They follow VTK's vtkThreshold, vtkClipDataSet and vtkDataSetSurfaceFilter in what they do; no
// VTK code is included.
//
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "cuttingPlane3d.h"          // Plane3D
#include "unstructuredContour3d.h"   // UnstructuredSlice, IsosurfaceMesh
#include "../types/gridHelpers3d.h"
#include "../types/unstructuredGrid3d.h"
#include "../volume.h"

namespace vis
{
    /// Which cells a threshold keeps.
    enum class ThresholdMode
    {
        AllVertices,   ///< Those with every vertex in the range.
        AnyVertex      ///< Those with at least one.
    };

    namespace detail_filters
    {
        using namespace vecmath;

        inline float scalarOf(const float v) { return v; }
        inline float scalarOf(const Vec3f& v) { return length(v); }

        inline int vertexCountOf(const CellType type) { return static_cast<int>(type); }

        /// Adds vertices of `from` to `to` as they are first used.
        template <class Grid>
        struct VertexCopier
        {
            const Grid& from;
            Grid& to;
            std::vector<uint32_t> remap;

            VertexCopier(const Grid& source, Grid& target) : from(source), to(target), remap(source.positions.size(), UINT32_MAX) {}

            uint32_t operator()(const uint32_t v)
            {
                if (remap[v] == UINT32_MAX) {
                    remap[v] = static_cast<uint32_t>(to.positions.size());
                    to.positions.push_back(from.positions[v]);
                    to.values.push_back(from.values[v]);
                }
                return remap[v];
            }
        };

        /// The level with the values within a millionth of its largest set to zero: a vertex the
        /// cut passes that close to is on it, and no sliver is cut off beside it.
        inline std::vector<float> snappedLevel(const std::span<const float> level)
        {
            float largest = 0.0f;
            for (const float l : level) {
                if (std::isfinite(l)) largest = std::max(largest, std::abs(l));
            }
            std::vector<float> out(level.begin(), level.end());
            for (float& l : out) {
                if (std::abs(l) <= 1.0e-6f * largest) l = 0.0f;
            }
            return out;
        }

        template <class Grid>
        void finish(Grid& grid)
        {
            grid.updateDomain();
            ++grid.version;
        }

        /// The six tetrahedra of a hexahedron (VTK corner order) around its 0-6 diagonal.
        inline constexpr std::array<std::array<int, 4>, 6> kHexTets{{
            {0, 1, 2, 6}, {0, 1, 5, 6}, {0, 3, 2, 6}, {0, 3, 7, 6}, {0, 4, 5, 6}, {0, 4, 7, 6}}};
    }

    // ── Threshold ───────────────────────────────────────────────────────

    /// The cells of `field` whose `scalars` (one for each vertex) lie from `lo` to `hi`, with the
    /// vertices they use. The scalars need not be the field's own values: a vector field is
    /// thresholded by its speed, say.
    template <class Grid>
    [[nodiscard]] Grid thresholdCells(const Grid& field, const std::span<const float> scalars, const float lo, const float hi,
        const ThresholdMode mode = ThresholdMode::AllVertices)
    {
        using namespace detail_filters;
        Grid out;
        if (!field.valid() || scalars.size() < field.positions.size()) {
            return out;
        }
        VertexCopier<Grid> copy(field, out);
        for (const auto& cell : field.cells) {
            const int n = vertexCountOf(cell.type);
            const uint32_t* c = &field.connectivity[cell.offset];
            int in = 0;
            for (int i = 0; i < n; ++i) {
                in += scalars[c[i]] >= lo && scalars[c[i]] <= hi;
            }
            if (mode == ThresholdMode::AllVertices ? in != n : in == 0) {
                continue;
            }
            out.cells.push_back({cell.type, static_cast<uint32_t>(out.connectivity.size())});
            for (int i = 0; i < n; ++i) {
                out.connectivity.push_back(copy(c[i]));
            }
        }
        finish(out);
        return out;
    }

    /// The cells of a scalar field whose values lie from `lo` to `hi`.
    [[nodiscard]] inline UnstructuredScalarField3D thresholdCells(const UnstructuredScalarField3D& field, const float lo,
        const float hi, const ThresholdMode mode = ThresholdMode::AllVertices)
    {
        return thresholdCells(field, std::span<const float>(field.values), lo, hi, mode);
    }

    /// The cells of a uniform volume whose corner values lie from `lo` to `hi`, as hexahedra.
    /// A cell that touches a missing sample is left out.
    [[nodiscard]] inline UnstructuredScalarField3D thresholdVolume(const Volume3D& volume, const float lo, const float hi,
        const ThresholdMode mode = ThresholdMode::AllVertices)
    {
        using namespace detail_filters;
        UnstructuredScalarField3D out;
        if (!volume.valid() || volume.dims[0] < 2 || volume.dims[1] < 2 || volume.dims[2] < 2) {
            return out;
        }
        constexpr std::array<std::array<int, 3>, 8> corner{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1},
            {1, 1, 1}, {0, 1, 1}}};
        const Vec3f step{volume.domain.extentX() / static_cast<float>(volume.dims[0] - 1),
            volume.domain.extentY() / static_cast<float>(volume.dims[1] - 1),
            volume.domain.extentZ() / static_cast<float>(volume.dims[2] - 1)};
        std::vector<uint32_t> remap(volume.data.size(), UINT32_MAX);
        for (int z = 0; z + 1 < volume.dims[2]; ++z) {
            for (int y = 0; y + 1 < volume.dims[1]; ++y) {
                for (int x = 0; x + 1 < volume.dims[0]; ++x) {
                    int in = 0;
                    bool whole = true;
                    for (const auto& c : corner) {
                        const size_t i = volume.index(x + c[0], y + c[1], z + c[2]);
                        const float value = volume.data[i];
                        whole = whole && !volume.isMissing(i) && std::isfinite(value);
                        in += value >= lo && value <= hi;
                    }
                    if (!whole || (mode == ThresholdMode::AllVertices ? in != 8 : in == 0)) {
                        continue;
                    }
                    out.cells.push_back({CellType::Hexahedron, static_cast<uint32_t>(out.connectivity.size())});
                    for (const auto& c : corner) {
                        const size_t i = volume.index(x + c[0], y + c[1], z + c[2]);
                        if (remap[i] == UINT32_MAX) {
                            remap[i] = static_cast<uint32_t>(out.positions.size());
                            out.positions.push_back({volume.domain.min[0] + step[0] * static_cast<float>(x + c[0]),
                                volume.domain.min[1] + step[1] * static_cast<float>(y + c[1]),
                                volume.domain.min[2] + step[2] * static_cast<float>(z + c[2])});
                            out.values.push_back(volume.data[i]);
                        }
                        out.connectivity.push_back(remap[i]);
                    }
                }
            }
        }
        finish(out);
        return out;
    }

    // ── Clip ────────────────────────────────────────────────────────────

    /// The part of `field` where `level` (one for each vertex) is not negative. Cells wholly in
    /// it are kept as they are; a crossed cell is cut where the level, taken as linear along its
    /// edges, is zero, and what is left of it comes out as tetrahedra. The field's values are
    /// interpolated to the new vertices. A vertex the cut passes within a millionth of the
    /// level's range is taken to be on it.
    template <class Grid>
    [[nodiscard]] Grid clipCells(const Grid& field, const std::span<const float> levels)
    {
        using namespace detail_filters;
        Grid out;
        if (!field.valid() || levels.size() < field.positions.size()) {
            return out;
        }
        const std::vector<float> level = snappedLevel(levels.first(field.positions.size()));
        VertexCopier<Grid> copy(field, out);
        std::unordered_map<uint64_t, uint32_t> cutVertex;
        // The vertex where the edge from `in` (level >= 0) to `outside` (< 0) crosses zero.
        auto cut = [&](const uint32_t in, const uint32_t outside) {
            if (level[in] == 0.0f) {
                return copy(in);   // the cut goes through the vertex itself
            }
            const uint64_t key = in < outside ? (uint64_t{in} << 32 | outside) : (uint64_t{outside} << 32 | in);
            if (const auto it = cutVertex.find(key); it != cutVertex.end()) {
                return it->second;
            }
            const float t = level[in] / (level[in] - level[outside]);
            const auto id = static_cast<uint32_t>(out.positions.size());
            out.positions.push_back(lerpVec(field.positions[in], field.positions[outside], t));
            out.values.push_back(lerp(field.values[in], field.values[outside], t));
            cutVertex.emplace(key, id);
            return id;
        };
        auto tetrahedron = [&](const uint32_t a, const uint32_t b, const uint32_t c, const uint32_t d) {
            if (a == b || a == c || a == d || b == c || b == d || c == d) {
                return;   // flat: the cut went through a vertex
            }
            out.cells.push_back({CellType::Tetrahedron, static_cast<uint32_t>(out.connectivity.size())});
            out.connectivity.insert(out.connectivity.end(), {a, b, c, d});
        };
        // A prism (triangles p0 p1 p2 and p3 p4 p5, p0-p3, p1-p4, p2-p5 its upright edges) as
        // three tetrahedra, each quad's diagonal from its lowest-numbered vertex.
        auto prism = [&](std::array<uint32_t, 6> p) {
            const auto lowest = static_cast<int>(std::min_element(p.begin(), p.end()) - p.begin());
            if (lowest >= 3) {
                std::swap_ranges(p.begin(), p.begin() + 3, p.begin() + 3);
            }
            const int turn = lowest % 3;
            std::rotate(p.begin(), p.begin() + turn, p.begin() + 3);
            std::rotate(p.begin() + 3, p.begin() + 3 + turn, p.end());
            tetrahedron(p[0], p[4], p[5], p[3]);
            if (std::min(p[1], p[5]) < std::min(p[2], p[4])) {
                tetrahedron(p[0], p[1], p[2], p[5]);
                tetrahedron(p[0], p[1], p[5], p[4]);
            } else {
                tetrahedron(p[0], p[1], p[2], p[4]);
                tetrahedron(p[0], p[4], p[2], p[5]);
            }
        };
        auto clipTetrahedron = [&](const std::array<uint32_t, 4>& tet) {
            std::array<uint32_t, 4> in{}, outside{};
            int inCount = 0, outCount = 0;
            for (const uint32_t v : tet) {
                if (level[v] >= 0.0f) {
                    in[size_t(inCount++)] = v;
                } else {
                    outside[size_t(outCount++)] = v;
                }
            }
            switch (inCount) {
                case 4:
                    tetrahedron(copy(tet[0]), copy(tet[1]), copy(tet[2]), copy(tet[3]));
                    break;
                case 3:
                    prism({copy(in[0]), copy(in[1]), copy(in[2]), cut(in[0], outside[0]), cut(in[1], outside[0]),
                        cut(in[2], outside[0])});
                    break;
                case 2:
                    prism({copy(in[0]), cut(in[0], outside[0]), cut(in[0], outside[1]), copy(in[1]), cut(in[1], outside[0]),
                        cut(in[1], outside[1])});
                    break;
                case 1:
                    tetrahedron(copy(in[0]), cut(in[0], outside[0]), cut(in[0], outside[1]), cut(in[0], outside[2]));
                    break;
                default:
                    break;
            }
        };
        for (const auto& cell : field.cells) {
            const int n = vertexCountOf(cell.type);
            const uint32_t* c = &field.connectivity[cell.offset];
            int in = 0;
            for (int i = 0; i < n; ++i) {
                in += level[c[i]] >= 0.0f;
            }
            if (in == 0) {
                continue;
            }
            if (in == n) {
                out.cells.push_back({cell.type, static_cast<uint32_t>(out.connectivity.size())});
                for (int i = 0; i < n; ++i) {
                    out.connectivity.push_back(copy(c[i]));
                }
            } else if (cell.type == CellType::Tetrahedron) {
                clipTetrahedron({c[0], c[1], c[2], c[3]});
            } else if (cell.type == CellType::Hexahedron) {
                for (const auto& t : kHexTets) {
                    clipTetrahedron({c[t[0]], c[t[1]], c[t[2]], c[t[3]]});
                }
            }
        }
        finish(out);
        return out;
    }

    /// The part of a grid on the side of `plane` its normal points to.
    template <class Grid>
    [[nodiscard]] Grid clipByPlane(const Grid& field, const Plane3D& plane)
    {
        using namespace detail_filters;
        const Vec3f n = vecmath::normalize(plane.normal);
        std::vector<float> level(field.positions.size());
        for (size_t i = 0; i < level.size(); ++i) {
            level[i] = dot(sub(field.positions[i], plane.point), n);
        }
        return clipCells(field, std::span<const float>(level));
    }

    /// The part of a scalar field where it is at least `value`, or at most it with keepAbove
    /// false: unlike a threshold, cut along the isosurface.
    [[nodiscard]] inline UnstructuredScalarField3D clipByScalar(const UnstructuredScalarField3D& field, const float value,
        const bool keepAbove = true)
    {
        std::vector<float> level(field.values.size());
        for (size_t i = 0; i < level.size(); ++i) {
            level[i] = keepAbove ? field.values[i] - value : value - field.values[i];
        }
        return clipCells(field, std::span<const float>(level));
    }

    // ── Boundary surface ────────────────────────────────────────────────

    /// The faces of a grid that belong to one cell only, as triangles facing out of it: flat
    /// (each face with vertices of its own, its normal theirs), with the field's value at every
    /// vertex (a vector field's magnitude). A hexahedron's face against the two triangles of
    /// tetrahedra that fill it counts as shared.
    template <class Value>
    [[nodiscard]] UnstructuredSlice boundarySurface(const detail_unstructured::UnstructuredGrid3D<Value>& field)
    {
        using namespace detail_filters;
        UnstructuredSlice out;
        if (!field.valid()) {
            return out;
        }
        struct Face
        {
            std::array<uint32_t, 4> key;     // the vertices sorted; UINT32_MAX fourth for a triangle
            std::array<uint32_t, 4> ring;    // in order round the face
            uint32_t cell;
            bool shared = false;
        };
        constexpr std::array<std::array<int, 3>, 4> tetFaces{{{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {0, 3, 2}}};
        constexpr std::array<std::array<int, 4>, 6> hexFaces{{{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6},
            {3, 0, 4, 7}}};
        std::vector<Face> faces;
        for (uint32_t ci = 0; ci < field.cells.size(); ++ci) {
            const auto& cell = field.cells[ci];
            const uint32_t* c = &field.connectivity[cell.offset];
            auto addFace = [&](const std::array<uint32_t, 4>& ring) {
                Face f{ring, ring, ci};
                std::sort(f.key.begin(), f.key.end());
                faces.push_back(f);
            };
            if (cell.type == CellType::Tetrahedron) {
                for (const auto& f : tetFaces) {
                    addFace({c[f[0]], c[f[1]], c[f[2]], UINT32_MAX});
                }
            } else if (cell.type == CellType::Hexahedron) {
                for (const auto& f : hexFaces) {
                    addFace({c[f[0]], c[f[1]], c[f[2]], c[f[3]]});
                }
            }
        }
        std::sort(faces.begin(), faces.end(), [](const Face& a, const Face& b) { return a.key < b.key; });
        for (size_t i = 0; i + 1 < faces.size(); ++i) {
            if (faces[i].key == faces[i + 1].key) {
                faces[i].shared = faces[i + 1].shared = true;
            }
        }
        // A quad left over against two triangles left over, either way across it.
        auto triangleAt = [&](uint32_t a, uint32_t b, uint32_t c) -> Face* {
            std::array<uint32_t, 4> key{a, b, c, UINT32_MAX};
            std::sort(key.begin(), key.begin() + 3);
            const auto it = std::lower_bound(faces.begin(), faces.end(), key,
                [](const Face& f, const std::array<uint32_t, 4>& k) { return f.key < k; });
            return it != faces.end() && it->key == key && !it->shared ? &*it : nullptr;
        };
        for (Face& f : faces) {
            if (f.shared || f.ring[3] == UINT32_MAX) {
                continue;
            }
            for (int turn = 0; turn < 2; ++turn) {
                const uint32_t a = f.ring[size_t(turn)], b = f.ring[size_t(turn + 1)], c = f.ring[size_t(turn + 2)],
                    d = f.ring[size_t((turn + 3) % 4)];
                Face* first = triangleAt(a, b, c);
                Face* second = triangleAt(a, c, d);
                if (first && second) {
                    f.shared = first->shared = second->shared = true;
                    break;
                }
            }
        }
        for (const Face& f : faces) {
            if (f.shared) {
                continue;
            }
            const int n = f.ring[3] == UINT32_MAX ? 3 : 4;
            // Out of the cell: away from its centre.
            const auto& cell = field.cells[f.cell];
            Vec3f cellCentre{0, 0, 0}, faceCentre{0, 0, 0};
            for (int i = 0; i < vertexCountOf(cell.type); ++i) {
                cellCentre = add(cellCentre, field.positions[field.connectivity[cell.offset + static_cast<uint32_t>(i)]]);
            }
            cellCentre = scale(cellCentre, 1.0f / static_cast<float>(vertexCountOf(cell.type)));
            for (int i = 0; i < n; ++i) {
                faceCentre = add(faceCentre, field.positions[f.ring[size_t(i)]]);
            }
            faceCentre = scale(faceCentre, 1.0f / static_cast<float>(n));
            // The normal of a quad from its diagonals, which a warped one has too.
            const Vec3f &p0 = field.positions[f.ring[0]], &p1 = field.positions[f.ring[1]], &p2 = field.positions[f.ring[2]];
            Vec3f normal = n == 3 ? cross(sub(p1, p0), sub(p2, p0)) : cross(sub(p2, p0), sub(field.positions[f.ring[3]], p1));
            const bool reversed = dot(normal, sub(faceCentre, cellCentre)) < 0.0f;
            normal = vecmath::normalize(reversed ? scale(normal, -1.0f) : normal);
            const auto base = static_cast<uint32_t>(out.positions.size());
            for (int i = 0; i < n; ++i) {
                const uint32_t v = f.ring[size_t(i)];
                out.positions.push_back(field.positions[v]);
                out.normals.push_back(normal);
                out.values.push_back(scalarOf(field.values[v]));
            }
            auto triangle = [&](const uint32_t a, const uint32_t b, const uint32_t c) {
                if (reversed) {
                    out.indices.insert(out.indices.end(), {base + a, base + c, base + b});
                } else {
                    out.indices.insert(out.indices.end(), {base + a, base + b, base + c});
                }
            };
            triangle(0, 1, 2);
            if (n == 4) {
                triangle(0, 2, 3);
            }
        }
        return out;
    }

    /// A slice's or a boundary surface's triangles as a mesh the isosurface bridge draws (its
    /// values left behind).
    [[nodiscard]] inline IsosurfaceMesh toIsosurfaceMesh(const UnstructuredSlice& surface)
    {
        IsosurfaceMesh mesh;
        mesh.vertices.resize(surface.positions.size());
        for (size_t i = 0; i < surface.positions.size(); ++i) {
            mesh.vertices[i].position = surface.positions[i];
            mesh.vertices[i].normal = i < surface.normals.size() ? surface.normals[i] : Vec3f{0, 0, 0};
        }
        mesh.indices = surface.indices;
        return mesh;
    }
}
