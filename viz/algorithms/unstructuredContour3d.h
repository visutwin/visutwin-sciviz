// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Isosurfaces and plane slices of unstructured scalar fields by marching tetrahedra. Non-tet cells
// are split with the quad-face diagonal from the lowest-numbered vertex, so neighbours split shared
// faces alike and the surface closes; edge vertices are shared. Isosurfaces face lower values by
// default (as MarchingCubesParams::flipNormals); slices face along the plane normal.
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
    /// Triangles plus the field value at each vertex, for colouring.
    struct UnstructuredSlice
    {
        std::vector<Vec3f> positions;
        std::vector<Vec3f> normals;      ///< All equal to the plane's normal.
        std::vector<float> values;
        std::vector<uint32_t> indices;

        [[nodiscard]] bool empty() const { return indices.empty(); }
        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
    };

    class UnstructuredContour3D
    {
    public:
        /// computeNormals gives area-weighted vertex normals.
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

        [[nodiscard]] static UnstructuredSlice slice(const UnstructuredScalarField3D& field, const Vec3f& point,
            const Vec3f& normal)
        {
            using namespace vecmath;
            UnstructuredSlice out;
            if (!field.valid() || length(normal) < 1e-20f) {
                return out;
            }
            const Vec3f n = vecmath::normalize(normal);
            // The slice is the zero set of signed distance to the plane.
            auto level = [&](const uint32_t v) { return dot(sub(field.positions[v], point), n); };
            std::unordered_map<uint64_t, uint32_t> edgeVertex;
            march(field, level, 0.0f, [&](const std::array<uint32_t, 4>& tet, const std::array<int, 4>& order,
                                          const int inside, const std::array<std::array<int, 2>, 4>& edges, const int edgeCount) {
                // Default faces toward lower distance; flip so slices face along the normal.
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
        /// For each crossed tetrahedron: vertices reordered inside-first (level >= iso), and the
        /// crossed edges as index pairs into that order.
        template <class Level, class Emit>
        static void march(const UnstructuredScalarField3D& field, Level&& level, const float iso, Emit&& emit)
        {
            auto tetrahedron = [&](const std::array<uint32_t, 4>& tet) {
                std::array<int, 4> order{};
                int inside = 0;
                for (int i = 0; i < 4; ++i) {
                    // NaN is neither inside nor outside, which would leave `order` half filled.
                    if (!std::isfinite(level(tet[i]))) {
                        return;
                    }
                }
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
                // Each inside-outside pair is a crossed edge: 3 (triangle) or 4 (quad).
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
                cellTetrahedra(cell.type, &field.connectivity[cell.offset], tetrahedron);
            }
        }

        /// Triangulates the crossed-edge polygon, facing lower levels (higher when flipped).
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
                // Edges are a-c, a-d, b-c, b-d; walking a-c, a-d, b-d, b-c traces the quad boundary.
                triangle(0, 1, 3);
                triangle(0, 3, 2);
            }
        }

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
