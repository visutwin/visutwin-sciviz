// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Isosurfaces and plane slices of unstructured scalar fields (UnstructuredScalarField3D), by
// marching tetrahedra. A hexahedron is split into the six tetrahedra around its 0-6 diagonal (the
// Kuhn split), which neighbouring hexahedra of a structured-like mesh split the same way along
// their shared faces, so the surface closes across them. Vertices on a grid edge are shared, so
// the result is one connected mesh.
//
// The isosurface faces as the uniform-grid extractors' do (MarchingCubesParams::flipNormals):
// triangles and normals toward lower values by default. A slice faces along the plane's normal,
// and carries the field's value at every vertex, for colouring.
//
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "marchingCubes.h"   // IsosurfaceMesh, MarchingCubesParams
#include "../types/gridHelpers3d.h"
#include "../types/unstructuredGrid3d.h"

namespace vis
{
    /// A plane slice of an unstructured field: triangles, and the field's value at each vertex.
    struct UnstructuredSlice
    {
        std::vector<Vec3f> positions;
        std::vector<Vec3f> normals;      ///< All the plane's normal.
        std::vector<float> values;
        std::vector<uint32_t> indices;

        [[nodiscard]] bool empty() const { return indices.empty(); }
        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
    };

    class UnstructuredContour3D
    {
    public:
        /// The isosurface at params.isovalue (computeNormals: area-weighted vertex normals).
        [[nodiscard]] static IsosurfaceMesh isosurface(const UnstructuredScalarField3D& field,
            const MarchingCubesParams& params = MarchingCubesParams{})
        {
            IsosurfaceMesh mesh;
            if (!field.valid()) {
                return mesh;
            }
            std::unordered_map<uint64_t, uint32_t> edgeVertex;
            auto level = [&](const uint32_t v) { return field.values[v]; };
            march(field, level, params.isovalue, [&](const std::array<uint32_t, 4>& tet, const std::array<int, 4>& order,
                                                     const int inside, const std::array<std::array<int, 2>, 4>& edges, const int edgeCount) {
                emitPolygon(field, level, params.isovalue, tet, order, inside, edges, edgeCount, params.flipNormals,
                    edgeVertex, [&](const Vec3f& p, float) {
                        IsosurfaceVertex v;
                        v.position = p;
                        mesh.vertices.push_back(v);
                        return static_cast<uint32_t>(mesh.vertices.size() - 1);
                    },
                    mesh.indices);
            });
            if (params.computeNormals) {
                smoothNormals(mesh);
            }
            return mesh;
        }

        /// The slice by the plane through `point` with `normal`.
        [[nodiscard]] static UnstructuredSlice slice(const UnstructuredScalarField3D& field, const Vec3f& point,
            const Vec3f& normal)
        {
            using namespace vecmath;
            UnstructuredSlice out;
            if (!field.valid() || length(normal) < 1e-20f) {
                return out;
            }
            const Vec3f n = vecmath::normalize(normal);
            // The signed distance from the plane is the level the slice is the zero set of.
            auto level = [&](const uint32_t v) { return dot(sub(field.positions[v], point), n); };
            std::unordered_map<uint64_t, uint32_t> edgeVertex;
            march(field, level, 0.0f, [&](const std::array<uint32_t, 4>& tet, const std::array<int, 4>& order,
                                          const int inside, const std::array<std::array<int, 2>, 4>& edges, const int edgeCount) {
                // Faces toward lower distance by default: flipped, so they face along the normal.
                emitPolygon(field, level, 0.0f, tet, order, inside, edges, edgeCount, true, edgeVertex,
                    [&](const Vec3f& p, const float value) {
                        out.positions.push_back(p);
                        out.normals.push_back(n);
                        out.values.push_back(value);
                        return static_cast<uint32_t>(out.positions.size() - 1);
                    },
                    out.indices);
            });
            return out;
        }

    private:
        /// The six tetrahedra of a hexahedron (VTK corner order) around its 0-6 diagonal.
        static constexpr std::array<std::array<int, 4>, 6> kHexTets{{
            {0, 1, 2, 6}, {0, 1, 5, 6}, {0, 3, 2, 6}, {0, 3, 7, 6}, {0, 4, 5, 6}, {0, 4, 7, 6}}};

        /// For every tetrahedron the level set crosses: its vertices, them reordered with the
        /// `inside` ones (level >= iso) first, and the crossed edges as pairs into that order.
        template <class Level, class Emit>
        static void march(const UnstructuredScalarField3D& field, Level&& level, const float iso, Emit&& emit)
        {
            auto tetrahedron = [&](const std::array<uint32_t, 4>& tet) {
                std::array<int, 4> order{};
                int inside = 0;
                for (int i = 0; i < 4; ++i) {
                    if (level(tet[i]) >= iso) {
                        order[inside++] = i;
                    }
                }
                if (inside == 0 || inside == 4) {
                    return;
                }
                int outsideAt = inside;
                for (int i = 0; i < 4; ++i) {
                    if (level(tet[i]) < iso) {
                        order[outsideAt++] = i;
                    }
                }
                // Every inside-outside pair is a crossed edge: 3 (a triangle) or 4 (a quad).
                std::array<std::array<int, 2>, 4> edges{};
                int edgeCount = 0;
                for (int a = 0; a < inside; ++a) {
                    for (int b = inside; b < 4; ++b) {
                        edges[edgeCount++] = {order[a], order[b]};
                    }
                }
                emit(tet, order, inside, edges, edgeCount);
            };
            for (const auto& cell : field.cells) {
                const uint32_t* c = &field.connectivity[cell.offset];
                if (cell.type == CellType::Tetrahedron) {
                    tetrahedron({c[0], c[1], c[2], c[3]});
                } else if (cell.type == CellType::Hexahedron) {
                    for (const auto& t : kHexTets) {
                        tetrahedron({c[t[0]], c[t[1]], c[t[2]], c[t[3]]});
                    }
                }
            }
        }

        /// The polygon on the crossed edges as one or two triangles, wound to face toward lower
        /// levels (from the inside vertices to the outside ones), or toward higher when flipped.
        template <class Level, class NewVertex>
        static void emitPolygon(const UnstructuredScalarField3D& field, Level&& level, const float iso,
            const std::array<uint32_t, 4>& tet, const std::array<int, 4>& order, const int inside,
            const std::array<std::array<int, 2>, 4>& edges, const int edgeCount, const bool flip,
            std::unordered_map<uint64_t, uint32_t>& edgeVertex, NewVertex&& newVertex, std::vector<uint32_t>& indices)
        {
            using namespace vecmath;
            std::array<uint32_t, 4> ids{};
            std::array<Vec3f, 4> points{};
            for (int e = 0; e < edgeCount; ++e) {
                const uint32_t a = tet[edges[e][0]], b = tet[edges[e][1]];
                const uint64_t key = a < b ? (uint64_t{a} << 32 | b) : (uint64_t{b} << 32 | a);
                const float la = level(a), lb = level(b);
                const float t = std::abs(lb - la) > 1e-30f ? std::clamp((iso - la) / (lb - la), 0.0f, 1.0f) : 0.5f;
                points[e] = lerpVec(field.positions[a], field.positions[b], t);
                if (const auto it = edgeVertex.find(key); it != edgeVertex.end()) {
                    ids[e] = it->second;
                } else {
                    const float value = field.values[a] + (field.values[b] - field.values[a]) * t;
                    ids[e] = newVertex(points[e], value);
                    edgeVertex.emplace(key, ids[e]);
                }
            }
            // Which way is "toward lower": from the inside corners' centre to the outside ones'.
            Vec3f inC{0, 0, 0}, outC{0, 0, 0};
            for (int i = 0; i < 4; ++i) {
                const Vec3f& p = field.positions[tet[order[i]]];
                Vec3f& c = i < inside ? inC : outC;
                c = add(c, p);
            }
            const Vec3f toward = sub(scale(outC, 1.0f / static_cast<float>(4 - inside)), scale(inC, 1.0f / static_cast<float>(inside)));
            const Vec3f facing = flip ? scale(toward, -1.0f) : toward;

            auto triangle = [&](const int i, const int j, const int k) {
                const Vec3f n = cross(sub(points[j], points[i]), sub(points[k], points[i]));
                if (dot(n, facing) >= 0.0f) {
                    indices.insert(indices.end(), {ids[i], ids[j], ids[k]});
                } else {
                    indices.insert(indices.end(), {ids[i], ids[k], ids[j]});
                }
            };
            if (edgeCount == 3) {
                triangle(0, 1, 2);
            } else {
                // Two inside (a, b), two outside (c, d): the edges in order a-c, a-d, b-c, b-d. Going
                // a-c, a-d, b-d, b-c walks the quad's boundary.
                triangle(0, 1, 3);
                triangle(0, 3, 2);
            }
        }

        /// Area-weighted vertex normals from the (already facing) triangles.
        static void smoothNormals(IsosurfaceMesh& mesh)
        {
            using namespace vecmath;
            for (auto& v : mesh.vertices) {
                v.normal = {0, 0, 0};
            }
            for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
                auto& a = mesh.vertices[mesh.indices[t]];
                auto& b = mesh.vertices[mesh.indices[t + 1]];
                auto& c = mesh.vertices[mesh.indices[t + 2]];
                const Vec3f n = cross(sub(b.position, a.position), sub(c.position, a.position));
                a.normal = add(a.normal, n);
                b.normal = add(b.normal, n);
                c.normal = add(c.normal, n);
            }
            for (auto& v : mesh.vertices) {
                v.normal = vecmath::normalize(v.normal);
            }
        }
    };
}
