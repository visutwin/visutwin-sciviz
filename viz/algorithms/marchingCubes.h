//
// CPU-side Marching Cubes isosurface extraction.
//
// Classic algorithm with 256-entry edge/triangle lookup tables.
// Produces an IsosurfaceMesh from a Volume3D at a given isovalue.
// Vertex positions are mapped to world coordinates via the volume's Domain3D.
// Optional central-difference gradient normals.
//
// No vertex deduplication — duplicate vertices on shared cell edges
// are acceptable for rendering and keep the algorithm simple.
//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../volume.h"
#include "../types/vectorTypes.h"
#include "marchingCubesTables.h"
#include "parallel.h"

namespace vis
{
    // ── Output types ────────────────────────────────────────────────────

    struct IsosurfaceVertex
    {
        Vec3f position{0.0f, 0.0f, 0.0f};
        Vec3f normal{0.0f, 0.0f, 0.0f};
    };

    struct IsosurfaceMesh
    {
        std::vector<IsosurfaceVertex> vertices;
        std::vector<uint32_t> indices;

        [[nodiscard]] bool empty() const { return vertices.empty(); }
        [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
    };

    // ── Parameters ──────────────────────────────────────────────────────

    struct MarchingCubesParams
    {
        float isovalue = 0.5f;
        bool computeNormals = true;    // central-difference gradient normals
        /// Which way the surface faces: its normals and its triangles' counter-clockwise front,
        /// always together. By default toward lower values, out of where the field is high (a
        /// density's surface faces out of the dense region); flipped, toward higher values (a
        /// distance's surface faces out of the near region). The lookup table winds triangles
        /// toward higher values, so the extractors reverse them unless flipped.
        bool flipNormals = false;
    };

    // ── Marching Cubes implementation ───────────────────────────────────

    class MarchingCubes
    {
    public:
        /// Extract an isosurface mesh from a scalar volume.
        /// Returns an empty mesh if the volume is invalid or no surface is found.
        static inline IsosurfaceMesh extract(
            const Volume3D& volume,
            const MarchingCubesParams& params = MarchingCubesParams{})
        {
            IsosurfaceMesh result;

            if (!volume.valid() ||
                volume.dims[0] < 2 || volume.dims[1] < 2 || volume.dims[2] < 2) {
                return result;
            }

            const int nx = volume.dims[0];
            const int ny = volume.dims[1];
            const int nz = volume.dims[2];
            const float iso = params.isovalue;

            // Precompute grid-to-world scale
            const float sx = volume.domain.extentX() / static_cast<float>(nx - 1);
            const float sy = volume.domain.extentY() / static_cast<float>(ny - 1);
            const float sz = volume.domain.extentZ() / static_cast<float>(nz - 1);

            // Slabs of cell layers in parallel, each into its own mesh; joined in z order below,
            // so the result is the serial one.
            const auto layers = static_cast<size_t>(nz - 1);
            const unsigned chunks = parallelThreads(layers, 2);
            std::vector<IsosurfaceMesh> parts(chunks);
            parallelChunks(layers, chunks, [&](const unsigned chunk, const size_t zBegin, const size_t zEnd) {
            IsosurfaceMesh& result = parts[chunk];
            for (int z = static_cast<int>(zBegin); z < static_cast<int>(zEnd); ++z) {
                for (int y = 0; y < ny - 1; ++y) {
                    for (int x = 0; x < nx - 1; ++x) {
                        // Read 8 corner values
                        //
                        //   Cube corner numbering (Lorensen & Cline convention):
                        //
                        //       4 ────── 5
                        //      /|       /|
                        //     7 ────── 6 |
                        //     | 0 ─────| 1
                        //     |/       |/
                        //     3 ────── 2
                        //
                        //   Corner 0 = (x,   y,   z  )
                        //   Corner 1 = (x+1, y,   z  )
                        //   Corner 2 = (x+1, y+1, z  )
                        //   Corner 3 = (x,   y+1, z  )
                        //   Corner 4 = (x,   y,   z+1)
                        //   Corner 5 = (x+1, y,   z+1)
                        //   Corner 6 = (x+1, y+1, z+1)
                        //   Corner 7 = (x,   y+1, z+1)

                        const float v0 = volume.at(x,     y,     z    );
                        const float v1 = volume.at(x + 1, y,     z    );
                        const float v2 = volume.at(x + 1, y + 1, z    );
                        const float v3 = volume.at(x,     y + 1, z    );
                        const float v4 = volume.at(x,     y,     z + 1);
                        const float v5 = volume.at(x + 1, y,     z + 1);
                        const float v6 = volume.at(x + 1, y + 1, z + 1);
                        const float v7 = volume.at(x,     y + 1, z + 1);

                        // Build cube index
                        // A cell touching a missing sample has no surface in it.
                        if (volume.hasMissing() &&
                            (volume.missing[volume.index(x, y, z)] || volume.missing[volume.index(x + 1, y, z)] ||
                             volume.missing[volume.index(x + 1, y + 1, z)] || volume.missing[volume.index(x, y + 1, z)] ||
                             volume.missing[volume.index(x, y, z + 1)] || volume.missing[volume.index(x + 1, y, z + 1)] ||
                             volume.missing[volume.index(x + 1, y + 1, z + 1)] || volume.missing[volume.index(x, y + 1, z + 1)])) {
                            continue;
                        }

                        uint8_t cubeIndex = 0;
                        if (v0 >= iso) cubeIndex |= 1;
                        if (v1 >= iso) cubeIndex |= 2;
                        if (v2 >= iso) cubeIndex |= 4;
                        if (v3 >= iso) cubeIndex |= 8;
                        if (v4 >= iso) cubeIndex |= 16;
                        if (v5 >= iso) cubeIndex |= 32;
                        if (v6 >= iso) cubeIndex |= 64;
                        if (v7 >= iso) cubeIndex |= 128;

                        // Skip if entirely inside or outside
                        if (mcTables::kEdgeTable[cubeIndex] == 0) {
                            continue;
                        }

                        // Corner world positions
                        const Vec3f p0 = gridToWorld(x,     y,     z,     volume.domain, sx, sy, sz);
                        const Vec3f p1 = gridToWorld(x + 1, y,     z,     volume.domain, sx, sy, sz);
                        const Vec3f p2 = gridToWorld(x + 1, y + 1, z,     volume.domain, sx, sy, sz);
                        const Vec3f p3 = gridToWorld(x,     y + 1, z,     volume.domain, sx, sy, sz);
                        const Vec3f p4 = gridToWorld(x,     y,     z + 1, volume.domain, sx, sy, sz);
                        const Vec3f p5 = gridToWorld(x + 1, y,     z + 1, volume.domain, sx, sy, sz);
                        const Vec3f p6 = gridToWorld(x + 1, y + 1, z + 1, volume.domain, sx, sy, sz);
                        const Vec3f p7 = gridToWorld(x,     y + 1, z + 1, volume.domain, sx, sy, sz);

                        // Compute interpolated edge vertices (up to 12 edges)
                        Vec3f edgeVerts[12];
                        const uint16_t edges = mcTables::kEdgeTable[cubeIndex];

                        if (edges & 1)    edgeVerts[0]  = interpolateEdge(p0, p1, v0, v1, iso);
                        if (edges & 2)    edgeVerts[1]  = interpolateEdge(p1, p2, v1, v2, iso);
                        if (edges & 4)    edgeVerts[2]  = interpolateEdge(p2, p3, v2, v3, iso);
                        if (edges & 8)    edgeVerts[3]  = interpolateEdge(p3, p0, v3, v0, iso);
                        if (edges & 16)   edgeVerts[4]  = interpolateEdge(p4, p5, v4, v5, iso);
                        if (edges & 32)   edgeVerts[5]  = interpolateEdge(p5, p6, v5, v6, iso);
                        if (edges & 64)   edgeVerts[6]  = interpolateEdge(p6, p7, v6, v7, iso);
                        if (edges & 128)  edgeVerts[7]  = interpolateEdge(p7, p4, v7, v4, iso);
                        if (edges & 256)  edgeVerts[8]  = interpolateEdge(p0, p4, v0, v4, iso);
                        if (edges & 512)  edgeVerts[9]  = interpolateEdge(p1, p5, v1, v5, iso);
                        if (edges & 1024) edgeVerts[10] = interpolateEdge(p2, p6, v2, v6, iso);
                        if (edges & 2048) edgeVerts[11] = interpolateEdge(p3, p7, v3, v7, iso);

                        // Emit triangles from the triangle table
                        for (int i = 0; mcTables::kTriTable[cubeIndex][i] != -1; i += 3) {
                            const int e0 = mcTables::kTriTable[cubeIndex][i];
                            const int e1 = mcTables::kTriTable[cubeIndex][i + 1];
                            const int e2 = mcTables::kTriTable[cubeIndex][i + 2];

                            const auto baseIdx = static_cast<uint32_t>(result.vertices.size());

                            IsosurfaceVertex vert0;
                            vert0.position = edgeVerts[e0];
                            IsosurfaceVertex vert1;
                            vert1.position = edgeVerts[e1];
                            IsosurfaceVertex vert2;
                            vert2.position = edgeVerts[e2];

                            if (params.computeNormals) {
                                vert0.normal = computeGradientNormal(volume, vert0.position, params.flipNormals);
                                vert1.normal = computeGradientNormal(volume, vert1.position, params.flipNormals);
                                vert2.normal = computeGradientNormal(volume, vert2.position, params.flipNormals);
                            }

                            result.vertices.push_back(vert0);
                            result.vertices.push_back(vert1);
                            result.vertices.push_back(vert2);

                            // The table winds toward higher values: reversed to face lower ones,
                            // as the normals do, unless flipped (MarchingCubesParams::flipNormals).
                            result.indices.push_back(baseIdx);
                            result.indices.push_back(params.flipNormals ? baseIdx + 1 : baseIdx + 2);
                            result.indices.push_back(params.flipNormals ? baseIdx + 2 : baseIdx + 1);
                        }
                    }
                }
            }
            });

            for (auto& part : parts) {
                const auto offset = static_cast<uint32_t>(result.vertices.size());
                result.vertices.insert(result.vertices.end(), part.vertices.begin(), part.vertices.end());
                result.indices.reserve(result.indices.size() + part.indices.size());
                for (const uint32_t index : part.indices) {
                    result.indices.push_back(index + offset);
                }
            }

            return result;
        }

    private:
        // ── Grid to world coordinate mapping ────────────────────────────

        static Vec3f gridToWorld(
            const int gx, const int gy, const int gz,
            const Domain3D& domain,
            const float sx, const float sy, const float sz)
        {
            return {
                domain.min[0] + static_cast<float>(gx) * sx,
                domain.min[1] + static_cast<float>(gy) * sy,
                domain.min[2] + static_cast<float>(gz) * sz
            };
        }

        // ── Linear interpolation along an edge ─────────────────────────

        static Vec3f interpolateEdge(
            const Vec3f& p0, const Vec3f& p1,
            const float val0, const float val1,
            const float iso)
        {
            const float denom = val1 - val0;
            float t;
            if (std::abs(denom) < 1.0e-10f) {
                t = 0.5f;
            } else {
                t = std::clamp((iso - val0) / denom, 0.0f, 1.0f);
            }
            return {
                p0[0] + t * (p1[0] - p0[0]),
                p0[1] + t * (p1[1] - p0[1]),
                p0[2] + t * (p1[2] - p0[2])
            };
        }

        // ── Central-difference gradient normal at a world position ──────

        static Vec3f computeGradientNormal(
            const Volume3D& volume,
            const Vec3f& worldPos,
            const bool flipNormals)
        {
            // Sample gradient via central differences using trilinear interpolation
            const float h = std::max({
                volume.domain.extentX() / static_cast<float>(volume.dims[0]),
                volume.domain.extentY() / static_cast<float>(volume.dims[1]),
                volume.domain.extentZ() / static_cast<float>(volume.dims[2])
            }) * 0.5f;

            const float dx = volume.sampleTrilinear({worldPos[0] + h, worldPos[1], worldPos[2]})
                           - volume.sampleTrilinear({worldPos[0] - h, worldPos[1], worldPos[2]});
            const float dy = volume.sampleTrilinear({worldPos[0], worldPos[1] + h, worldPos[2]})
                           - volume.sampleTrilinear({worldPos[0], worldPos[1] - h, worldPos[2]});
            const float dz = volume.sampleTrilinear({worldPos[0], worldPos[1], worldPos[2] + h})
                           - volume.sampleTrilinear({worldPos[0], worldPos[1], worldPos[2] - h});

            float nx = dx;
            float ny = dy;
            float nz = dz;

            // Gradient points from low to high — normals should point outward (from high to low)
            // so we negate. flipNormals reverses this convention.
            if (!flipNormals) {
                nx = -nx;
                ny = -ny;
                nz = -nz;
            }

            const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (len > 1.0e-8f) {
                const float inv = 1.0f / len;
                return {nx * inv, ny * inv, nz * inv};
            }
            return {0.0f, 1.0f, 0.0f}; // fallback normal
        }
    };

}  // namespace vis
