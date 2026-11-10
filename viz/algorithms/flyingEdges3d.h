// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Flying-Edges-style isosurface extraction for scalar volumes.
//
// Sibling to marchingCubes.h (not a replacement). The classic MC
// implementation emits 3 duplicate vertices per triangle and computes
// a gradient normal at each of them. For a 256³ volume that's ~460k
// vertices and ~2.8M trilinear samples — a serious cost when all you
// actually wanted was ~76k deduplicated surface points.
//
// Flying Edges (Schroeder, Maynard, Geveci 2015; also VTK's
// vtkFlyingEdges3D) reorganises the work so each intersected edge
// produces exactly one isosurface vertex. With Lorensen's standard
// cube topology, every interior edge has a unique "owner" point —
// namely its lower coordinate endpoint — so simply walking points
// and emitting vertices on owned edges gives hash-free deduplication.
//
// Pipeline (one classification pass + one fused emit pass):
//
//   Pass 1 — Point classification
//     Record "≥ iso" for every grid point. 1 byte/point, sequential
//     access. At 256³ this is 16 MB — touched linearly twice: once
//     to fill, once (via rolling slab windows) to emit.
//
//   Pass 2 — Fused vertex + triangle emit, slab-by-slab
//     We skip a separate count pass entirely. Vertices grow a
//     `reserve`'d std::vector with push-at-end assignment; each
//     vertex's global index is simply the current `vertices.size()`
//     at the moment of emission, and that index is deposited into a
//     rolling slab buffer so the triangle emitter can look it up.
//     Triangles likewise grow a reserved `indices` vector.
//
//     Only 2 z-slabs of vertex indices are kept in RAM at a time:
//     `xvA`, `xvB`, `yvA`, `yvB`, `zvCur` — ~5 × nx·ny × uint32_t.
//     At 256² that's ~1.3 MB and fits comfortably in L2, giving
//     phase 2 the memory locality of classic MC while retaining
//     Flying Edges' vertex dedup and normal-count savings.
//
// The IsosurfaceMesh output format is identical to marchingCubes.h
// (same vertex layout, same index layout, same world coordinates),
// so existing consumers — the canvas mesh bridge, tube generators,
// glyph builders — need no downstream changes.
//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "../types/vectorTypes.h"
#include "../volume.h"
#include "marchingCubes.h"        // IsosurfaceMesh, IsosurfaceVertex, MarchingCubesParams
#include "marchingCubesTables.h"  // kEdgeTable, kTriTable, kNumTris, kEdgeOwner

namespace vis
{
    /// Flying-Edges isosurface extractor. Drop-in alternative to
    /// MarchingCubes::extract() that scales to large volumes.
    class FlyingEdges
    {
    public:
        /// Extract an isosurface mesh from a scalar volume.
        /// Returns an empty mesh if the volume is invalid or contains
        /// no crossings of the isovalue.
        [[nodiscard]] static IsosurfaceMesh extract(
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

            const size_t sliceSize  = static_cast<size_t>(nx) * static_cast<size_t>(ny);
            const size_t pointCount = sliceSize * static_cast<size_t>(nz);

            // World scaling matches marchingCubes.h exactly.
            const float sx = volume.domain.extentX() / static_cast<float>(nx - 1);
            const float sy = volume.domain.extentY() / static_cast<float>(ny - 1);
            const float sz = volume.domain.extentZ() / static_cast<float>(nz - 1);

            // ── Pass 1 — Point classification ───────────────────────────
            //
            // One byte per point. Using uint8_t keeps indexing trivial
            // and the loop vectorisable; std::vector<bool> would cost
            // us bitmask shifts on every access.

            std::vector<uint8_t> pointAbove(pointCount, 0);
            for (int z = 0; z < nz; ++z) {
                const size_t zBase = static_cast<size_t>(z) * sliceSize;
                for (int y = 0; y < ny; ++y) {
                    const size_t rowBase = zBase + static_cast<size_t>(y) * static_cast<size_t>(nx);
                    for (int x = 0; x < nx; ++x) {
                        pointAbove[rowBase + static_cast<size_t>(x)] =
                            (volume.at(x, y, z) >= iso) ? uint8_t{1} : uint8_t{0};
                    }
                }
            }

            // ── Pass 2 — Fused vertex + triangle emit, slab-by-slab ──────
            //
            // Five slab-sized uint32_t buffers (~1.3 MB for a 256²
            // slab) hold vertex indices for two successive z-slices
            // plus the z-edges between them — everything a voxel slab
            // needs to look up its 12 edges. The buffers swap on each
            // z step, so the working set never grows with nz.
            //
            // We skip a separate count pass by growing reserve'd
            // output vectors directly: each vertex's global index is
            // `result.vertices.size()` at the moment of push_back,
            // and that index lands in the slab buffer for later
            // triangle lookup. The reserve estimate is an upper bound
            // that's an order of magnitude above typical usage so
            // reallocs are rare; if we do realloc, correctness is
            // unaffected.

            constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();
            std::vector<uint32_t> xvA(sliceSize, kInvalid);
            std::vector<uint32_t> xvB(sliceSize, kInvalid);
            std::vector<uint32_t> yvA(sliceSize, kInvalid);
            std::vector<uint32_t> yvB(sliceSize, kInvalid);
            std::vector<uint32_t> zvSlab(sliceSize, kInvalid);

            // Heuristic reserve: real isosurfaces typically produce
            // ~5 % vertices per voxel. Reserve 10 % as an upper bound
            // that covers common cases without wasting memory. Any
            // shortfall just triggers a single doubling realloc.
            const size_t reserveVerts = std::max<size_t>(1024, pointCount / 10);
            const size_t reserveTris  = std::max<size_t>(1024, pointCount / 10);
            result.vertices.reserve(reserveVerts);
            result.indices.reserve(reserveTris * 3);

            const int voxelSlices = nz - 1;

            // Emit x/y vertices for slice 0.
            generateXyVertices(volume, 0, nx, ny, sx, sy, sz, iso,
                               &pointAbove[0], xvA, yvA,
                               result, params);

            for (int z = 0; z < voxelSlices; ++z) {
                // Parity-swapped slabs: even z has prev=A, next=B; odd z has prev=B, next=A.
                std::vector<uint32_t>& xvPrev = (z & 1) ? xvB : xvA;
                std::vector<uint32_t>& yvPrev = (z & 1) ? yvB : yvA;
                std::vector<uint32_t>& xvNext = (z & 1) ? xvA : xvB;
                std::vector<uint32_t>& yvNext = (z & 1) ? yvA : yvB;

                const uint8_t* curSlice  = &pointAbove[static_cast<size_t>(z)     * sliceSize];
                const uint8_t* nextSlice = &pointAbove[static_cast<size_t>(z + 1) * sliceSize];

                // Slab buffers do not need resetting between iterations:
                // triangle emission only reads edges listed in kTriTable
                // for the current voxel's cube index, and kEdgeTable
                // guarantees exactly those edges were written by
                // generateXyVertices / generateZVertices in this iteration.
                // Stale slots from two steps ago are never referenced.

                // Generate xy vertices for the next slice.
                generateXyVertices(volume, z + 1, nx, ny, sx, sy, sz, iso,
                                   nextSlice, xvNext, yvNext,
                                   result, params);

                // Generate z vertices spanning the current slab.
                generateZVertices(volume, z, nx, ny, sx, sy, sz, iso,
                                  curSlice, nextSlice, zvSlab,
                                  result, params);

                // Emit triangles for voxel slab z.
                // The missing-sample mask's two slices, when the volume has one.
                const uint8_t* missingCur = volume.hasMissing() ? &volume.missing[static_cast<size_t>(z) * sliceSize] : nullptr;
                const uint8_t* missingNext = volume.hasMissing() ? &volume.missing[static_cast<size_t>(z + 1) * sliceSize] : nullptr;
                emitSlabTriangles(curSlice, nextSlice, nx, ny,
                                  xvPrev, xvNext, yvPrev, yvNext, zvSlab,
                                  result, params, missingCur, missingNext);
            }

            return result;
        }

    private:
        // ── Vertex emission helper (push into result.vertices) ─────────

        static uint32_t emitVertex(
            const Volume3D& volume,
            const Vec3f& pos,
            IsosurfaceMesh& result,
            const MarchingCubesParams& params)
        {
            const uint32_t idx = static_cast<uint32_t>(result.vertices.size());
            IsosurfaceVertex v;
            v.position = pos;
            if (params.computeNormals) {
                v.normal = computeGradientNormal(volume, pos, params.flipNormals);
            }
            result.vertices.push_back(v);
            return idx;
        }

        // ── Vertex generation for a single z-slice (x and y edges) ───────

        static void generateXyVertices(
            const Volume3D& volume,
            const int z,
            const int nx, const int ny,
            const float sx, const float sy, const float sz,
            const float iso,
            const uint8_t* slice,
            std::vector<uint32_t>& xv,
            std::vector<uint32_t>& yv,
            IsosurfaceMesh& result,
            const MarchingCubesParams& params)
        {
            // +x owned edges.
            for (int y = 0; y < ny; ++y) {
                const size_t row = static_cast<size_t>(y) * static_cast<size_t>(nx);
                for (int x = 0; x + 1 < nx; ++x) {
                    if (slice[row + x] == slice[row + x + 1]) {
                        continue;
                    }
                    const float v0 = volume.at(x,     y, z);
                    const float v1 = volume.at(x + 1, y, z);
                    const Vec3f p0 = gridToWorld(x,     y, z, volume.domain, sx, sy, sz);
                    const Vec3f p1 = gridToWorld(x + 1, y, z, volume.domain, sx, sy, sz);
                    const Vec3f pos = interpolateEdge(p0, p1, v0, v1, iso);
                    xv[row + x] = emitVertex(volume, pos, result, params);
                }
            }

            // +y owned edges.
            for (int y = 0; y + 1 < ny; ++y) {
                const size_t r0 = static_cast<size_t>(y)     * static_cast<size_t>(nx);
                const size_t r1 = static_cast<size_t>(y + 1) * static_cast<size_t>(nx);
                for (int x = 0; x < nx; ++x) {
                    if (slice[r0 + x] == slice[r1 + x]) {
                        continue;
                    }
                    const float v0 = volume.at(x, y,     z);
                    const float v1 = volume.at(x, y + 1, z);
                    const Vec3f p0 = gridToWorld(x, y,     z, volume.domain, sx, sy, sz);
                    const Vec3f p1 = gridToWorld(x, y + 1, z, volume.domain, sx, sy, sz);
                    const Vec3f pos = interpolateEdge(p0, p1, v0, v1, iso);
                    yv[r0 + x] = emitVertex(volume, pos, result, params);
                }
            }
        }

        // ── Vertex generation for z-edges spanning one voxel slab ────────

        static void generateZVertices(
            const Volume3D& volume,
            const int z,
            const int nx, const int ny,
            const float sx, const float sy, const float sz,
            const float iso,
            const uint8_t* curSlice,
            const uint8_t* nextSlice,
            std::vector<uint32_t>& zv,
            IsosurfaceMesh& result,
            const MarchingCubesParams& params)
        {
            for (int y = 0; y < ny; ++y) {
                const size_t row = static_cast<size_t>(y) * static_cast<size_t>(nx);
                for (int x = 0; x < nx; ++x) {
                    const size_t p = row + static_cast<size_t>(x);
                    if (curSlice[p] == nextSlice[p]) {
                        continue;
                    }
                    const float v0 = volume.at(x, y, z);
                    const float v1 = volume.at(x, y, z + 1);
                    const Vec3f p0 = gridToWorld(x, y, z,     volume.domain, sx, sy, sz);
                    const Vec3f p1 = gridToWorld(x, y, z + 1, volume.domain, sx, sy, sz);
                    const Vec3f pos = interpolateEdge(p0, p1, v0, v1, iso);
                    zv[p] = emitVertex(volume, pos, result, params);
                }
            }
        }

        // ── Triangle emission for one voxel slab ────────────────────────

        static void emitSlabTriangles(
            const uint8_t* curSlice,
            const uint8_t* nextSlice,
            const int nx, const int ny,
            const std::vector<uint32_t>& xvCur,
            const std::vector<uint32_t>& xvNext,
            const std::vector<uint32_t>& yvCur,
            const std::vector<uint32_t>& yvNext,
            const std::vector<uint32_t>& zvSlab,
            IsosurfaceMesh& result,
            const MarchingCubesParams& params,
            const uint8_t* missingCur = nullptr,
            const uint8_t* missingNext = nullptr)
        {
            // Voxel-edge lookup tables for this slab.
            // For each of the 12 cube-edge slots, map the voxel origin
            // (x, y) to a (buffer, sliceOffset) pair and the edge's
            // axis-aligned index slot inside that buffer. The z-axis
            // is handled outside this mini table because z-edges all
            // live in zvSlab.
            //
            // Rather than branching inside the inner loop we pre-
            // compute the 12 owner-slot lookups as lambdas.

            auto idxAt = [nx](int x, int y) -> size_t {
                return static_cast<size_t>(y) * static_cast<size_t>(nx) + static_cast<size_t>(x);
            };

            for (int y = 0; y + 1 < ny; ++y) {
                const size_t r0 = static_cast<size_t>(y)     * static_cast<size_t>(nx);
                const size_t r1 = static_cast<size_t>(y + 1) * static_cast<size_t>(nx);

                for (int x = 0; x + 1 < nx; ++x) {
                    // A cell touching a missing sample has no surface in it.
                    if (missingCur &&
                        (missingCur[r0 + x] || missingCur[r0 + x + 1] || missingCur[r1 + x + 1] || missingCur[r1 + x] ||
                         missingNext[r0 + x] || missingNext[r0 + x + 1] || missingNext[r1 + x + 1] || missingNext[r1 + x])) {
                        continue;
                    }
                    uint8_t idx = 0;
                    if (curSlice [r0 + x    ]) idx |= 1;
                    if (curSlice [r0 + x + 1]) idx |= 2;
                    if (curSlice [r1 + x + 1]) idx |= 4;
                    if (curSlice [r1 + x    ]) idx |= 8;
                    if (nextSlice[r0 + x    ]) idx |= 16;
                    if (nextSlice[r0 + x + 1]) idx |= 32;
                    if (nextSlice[r1 + x + 1]) idx |= 64;
                    if (nextSlice[r1 + x    ]) idx |= 128;

                    const int8_t numTris = mcTables::kNumTris[idx];
                    if (numTris == 0) {
                        continue;
                    }

                    // Resolve the 12 voxel edges to already-computed
                    // global vertex indices via the owner map. Only
                    // edges actually referenced by the triangle list
                    // are paid for — edges with no crossing leave a
                    // slot unread.
                    const uint32_t e[12] = {
                        xvCur [idxAt(x,     y    )],  // edge 0:  x-edge at (x,   y,   z  )
                        yvCur [idxAt(x + 1, y    )],  // edge 1:  y-edge at (x+1, y,   z  )
                        xvCur [idxAt(x,     y + 1)],  // edge 2:  x-edge at (x,   y+1, z  )
                        yvCur [idxAt(x,     y    )],  // edge 3:  y-edge at (x,   y,   z  )
                        xvNext[idxAt(x,     y    )],  // edge 4:  x-edge at (x,   y,   z+1)
                        yvNext[idxAt(x + 1, y    )],  // edge 5:  y-edge at (x+1, y,   z+1)
                        xvNext[idxAt(x,     y + 1)],  // edge 6:  x-edge at (x,   y+1, z+1)
                        yvNext[idxAt(x,     y    )],  // edge 7:  y-edge at (x,   y,   z+1)
                        zvSlab[idxAt(x,     y    )],  // edge 8:  z-edge at (x,   y,   z  )
                        zvSlab[idxAt(x + 1, y    )],  // edge 9:  z-edge at (x+1, y,   z  )
                        zvSlab[idxAt(x + 1, y + 1)],  // edge 10: z-edge at (x+1, y+1, z  )
                        zvSlab[idxAt(x,     y + 1)],  // edge 11: z-edge at (x,   y+1, z  )
                    };

                    // The table winds toward higher values: reversed to face lower ones, as the
                    // normals do, unless flipped (MarchingCubesParams::flipNormals).
                    const auto& tri = mcTables::kTriTable[idx];
                    const int second = params.flipNormals ? 1 : 2;
                    const int third = params.flipNormals ? 2 : 1;
                    for (int t = 0; t < numTris; ++t) {
                        result.indices.push_back(e[tri[t * 3 + 0]]);
                        result.indices.push_back(e[tri[t * 3 + second]]);
                        result.indices.push_back(e[tri[t * 3 + third]]);
                    }
                }
            }
        }

        // ── Coordinate + interpolation helpers ───────────────────────────
        //
        // Duplicated from marchingCubes.h so FlyingEdges is a
        // self-contained sibling. Kept mathematically identical so
        // both extractors produce bit-for-bit the same vertex
        // positions on the same input.

        [[nodiscard]] static Vec3f gridToWorld(
            const int gx, const int gy, const int gz,
            const Domain3D& domain,
            const float sx, const float sy, const float sz)
        {
            return {
                domain.min[0] + static_cast<float>(gx) * sx,
                domain.min[1] + static_cast<float>(gy) * sy,
                domain.min[2] + static_cast<float>(gz) * sz,
            };
        }

        [[nodiscard]] static Vec3f interpolateEdge(
            const Vec3f& p0, const Vec3f& p1,
            const float val0, const float val1,
            const float iso)
        {
            const float denom = val1 - val0;
            const float t = (std::abs(denom) < 1.0e-10f)
                ? 0.5f
                : std::clamp((iso - val0) / denom, 0.0f, 1.0f);
            return {
                p0[0] + t * (p1[0] - p0[0]),
                p0[1] + t * (p1[1] - p0[1]),
                p0[2] + t * (p1[2] - p0[2]),
            };
        }

        [[nodiscard]] static Vec3f computeGradientNormal(
            const Volume3D& volume,
            const Vec3f& worldPos,
            const bool flipNormals)
        {
            const float h = std::max({
                volume.domain.extentX() / static_cast<float>(volume.dims[0]),
                volume.domain.extentY() / static_cast<float>(volume.dims[1]),
                volume.domain.extentZ() / static_cast<float>(volume.dims[2]),
            }) * 0.5f;

            const float dx = volume.sampleTrilinear({worldPos[0] + h, worldPos[1], worldPos[2]})
                           - volume.sampleTrilinear({worldPos[0] - h, worldPos[1], worldPos[2]});
            const float dy = volume.sampleTrilinear({worldPos[0], worldPos[1] + h, worldPos[2]})
                           - volume.sampleTrilinear({worldPos[0], worldPos[1] - h, worldPos[2]});
            const float dz = volume.sampleTrilinear({worldPos[0], worldPos[1], worldPos[2] + h})
                           - volume.sampleTrilinear({worldPos[0], worldPos[1], worldPos[2] - h});

            float nx = dx, ny = dy, nz = dz;

            // Gradient points low→high; default normals point high→low (outward).
            if (!flipNormals) {
                nx = -nx; ny = -ny; nz = -nz;
            }

            const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (len > 1.0e-8f) {
                const float inv = 1.0f / len;
                return {nx * inv, ny * inv, nz * inv};
            }
            return {0.0f, 1.0f, 0.0f};
        }
    };

} // namespace vis
