// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
#include "flyingEdges3d.h"

#include "parallel.h"

namespace vis
{
    IsosurfaceMesh FlyingEdges::extract(
        const Volume3D& volume,
        const MarchingCubesParams& params)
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

        // Pass 1: inside/outside flag per point (uint8_t, not vector<bool>, to stay vectorisable).
        std::vector<uint8_t> pointAbove(pointCount, 0);
        parallelFor(static_cast<size_t>(nz), [&](const size_t z) {
            const size_t zBase = z * sliceSize;
            for (int y = 0; y < ny; ++y) {
                const size_t rowBase = zBase + static_cast<size_t>(y) * static_cast<size_t>(nx);
                for (int x = 0; x < nx; ++x) {
                    pointAbove[rowBase + static_cast<size_t>(x)] =
                        (volume.at(x, y, static_cast<int>(z)) >= iso) ? uint8_t{1} : uint8_t{0};
                }
            }
        }, 4);

        // Pass 2: the slabs in contiguous runs, one per thread, joined in order: the vertices and
        // triangles come out as the serial loop gives them. A run's first slice belongs to the
        // run before it; its vertices are referred to by their rank there (kGhost) and resolved
        // when the runs are joined.
        const int voxelSlices = nz - 1;
        const unsigned runs = parallelThreads(static_cast<size_t>(voxelSlices), 8);
        std::vector<Run> parts(runs);
        parallelChunks(static_cast<size_t>(voxelSlices), runs, [&](const unsigned c, const size_t begin, const size_t end) {
            parts[c] = extractRun(volume, params, pointAbove, static_cast<int>(begin), static_cast<int>(end));
        });

        size_t vertexTotal = 0, indexTotal = 0;
        std::vector<size_t> base(runs, 0);
        for (unsigned c = 0; c < runs; ++c) {
            base[c] = vertexTotal;
            vertexTotal += parts[c].mesh.vertices.size();
            indexTotal += parts[c].mesh.indices.size();
        }
        if (vertexTotal >= kGhost) {
            return result;   // more vertices than 32-bit indices tell apart from ghosts
        }
        if (runs == 1) {
            result = std::move(parts[0].mesh);
        } else {
            result.vertices.resize(vertexTotal);
            result.indices.resize(indexTotal);
            std::vector<size_t> indexBase(runs, 0);
            for (unsigned c = 1; c < runs; ++c) {
                indexBase[c] = indexBase[c - 1] + parts[c - 1].mesh.indices.size();
            }
            parallelChunks(runs, runs, [&](unsigned, const size_t begin, const size_t end) {
                for (size_t c = begin; c < end; ++c) {
                    const Run& part = parts[c];
                    std::copy(part.mesh.vertices.begin(), part.mesh.vertices.end(),
                        result.vertices.begin() + static_cast<std::ptrdiff_t>(base[c]));
                    // A ghost is the rank of a vertex in the last slice of the run before.
                    const size_t ghostBase = c > 0 ? base[c - 1] + parts[c - 1].lastSliceStart : 0;
                    uint32_t* out = result.indices.data() + indexBase[c];
                    for (const uint32_t i : part.mesh.indices) {
                        *out++ = static_cast<uint32_t>((i & kGhost) ? ghostBase + (i & ~kGhost) : base[c] + i);
                    }
                }
            });
        }

        constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();

        // Edges are emitted before their cells are known to be skipped: drop the orphans.
        if (volume.hasMissing()) {
            std::vector<uint32_t> remap(result.vertices.size(), kInvalid);
            for (const uint32_t i : result.indices) {
                remap[i] = 0;
            }
            uint32_t kept = 0;
            for (size_t i = 0; i < remap.size(); ++i) {
                if (remap[i] == kInvalid) continue;
                result.vertices[kept] = result.vertices[i];
                remap[i] = kept++;
            }
            result.vertices.resize(kept);
            for (uint32_t& i : result.indices) {
                i = remap[i];
            }
        }

        return result;
    }

    FlyingEdges::Run FlyingEdges::extractRun(
        const Volume3D& volume,
        const MarchingCubesParams& params,
        const std::vector<uint8_t>& pointAbove,
        const int zBegin, const int zEnd)
    {
        Run run;
        IsosurfaceMesh& result = run.mesh;
        const int nx = volume.dims[0];
        const int ny = volume.dims[1];
        const float iso = params.isovalue;
        const size_t sliceSize = static_cast<size_t>(nx) * static_cast<size_t>(ny);
        const float sx = volume.domain.extentX() / static_cast<float>(nx - 1);
        const float sy = volume.domain.extentY() / static_cast<float>(ny - 1);
        const float sz = volume.domain.extentZ() / static_cast<float>(volume.dims[2] - 1);

        // Five slab-sized index buffers (two slices of x/y edges plus the z-edges between) swap
        // each z step, so memory is independent of the slab count. A vertex's index in the run
        // is run.mesh.vertices.size() at push_back.
        constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();
        std::vector<uint32_t> xvA(sliceSize, kInvalid);
        std::vector<uint32_t> xvB(sliceSize, kInvalid);
        std::vector<uint32_t> yvA(sliceSize, kInvalid);
        std::vector<uint32_t> yvB(sliceSize, kInvalid);
        std::vector<uint32_t> zvSlab(sliceSize, kInvalid);

        // Reserve is a heuristic; a shortfall costs one realloc, never correctness.
        const size_t reserve = std::max<size_t>(1024, sliceSize * static_cast<size_t>(zEnd - zBegin) / 10);
        result.vertices.reserve(reserve);
        result.indices.reserve(reserve * 3);

        // The first slice: emitted by the volume's first run, ranked (not emitted) by the others.
        std::vector<uint32_t>& xvFirst = (zBegin & 1) ? xvB : xvA;
        std::vector<uint32_t>& yvFirst = (zBegin & 1) ? yvB : yvA;
        const uint8_t* firstSlice = &pointAbove[static_cast<size_t>(zBegin) * sliceSize];
        if (zBegin == 0) {
            generateXyVertices(volume, 0, nx, ny, sx, sy, sz, iso, firstSlice, xvFirst, yvFirst, result, params);
        } else {
            rankXyVertices(nx, ny, firstSlice, xvFirst, yvFirst);
        }

        for (int z = zBegin; z < zEnd; ++z) {
            // Parity-swapped slabs: even z has prev=A, next=B; odd z has prev=B, next=A.
            std::vector<uint32_t>& xvPrev = (z & 1) ? xvB : xvA;
            std::vector<uint32_t>& yvPrev = (z & 1) ? yvB : yvA;
            std::vector<uint32_t>& xvNext = (z & 1) ? xvA : xvB;
            std::vector<uint32_t>& yvNext = (z & 1) ? yvA : yvB;

            const uint8_t* curSlice  = &pointAbove[static_cast<size_t>(z)     * sliceSize];
            const uint8_t* nextSlice = &pointAbove[static_cast<size_t>(z + 1) * sliceSize];

            // No reset needed: kEdgeTable guarantees every edge the triangles read for this
            // voxel was written this iteration; stale slots are never referenced.

            run.lastSliceStart = result.vertices.size();
            generateXyVertices(volume, z + 1, nx, ny, sx, sy, sz, iso,
                               nextSlice, xvNext, yvNext,
                               result, params);

            generateZVertices(volume, z, nx, ny, sx, sy, sz, iso,
                              curSlice, nextSlice, zvSlab,
                              result, params);

            const uint8_t* missingCur = volume.hasMissing() ? &volume.missing[static_cast<size_t>(z) * sliceSize] : nullptr;
            const uint8_t* missingNext = volume.hasMissing() ? &volume.missing[static_cast<size_t>(z + 1) * sliceSize] : nullptr;
            emitSlabTriangles(curSlice, nextSlice, nx, ny,
                              xvPrev, xvNext, yvPrev, yvNext, zvSlab,
                              result, params, missingCur, missingNext);
        }
        return run;
    }

    void FlyingEdges::rankXyVertices(
        const int nx, const int ny,
        const uint8_t* slice,
        std::vector<uint32_t>& xv,
        std::vector<uint32_t>& yv)
    {
        // The order generateXyVertices emits in: +x edges, then +y edges.
        uint32_t rank = 0;
        for (int y = 0; y < ny; ++y) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(nx);
            for (int x = 0; x + 1 < nx; ++x) {
                if (slice[row + x] != slice[row + x + 1]) {
                    xv[row + x] = kGhost | rank++;
                }
            }
        }
        for (int y = 0; y + 1 < ny; ++y) {
            const size_t r0 = static_cast<size_t>(y)     * static_cast<size_t>(nx);
            const size_t r1 = static_cast<size_t>(y + 1) * static_cast<size_t>(nx);
            for (int x = 0; x < nx; ++x) {
                if (slice[r0 + x] != slice[r1 + x]) {
                    yv[r0 + x] = kGhost | rank++;
                }
            }
        }
    }

    uint32_t FlyingEdges::emitVertex(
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

    void FlyingEdges::generateXyVertices(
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

    void FlyingEdges::generateZVertices(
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

    void FlyingEdges::emitSlabTriangles(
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
        const uint8_t* missingCur,
        const uint8_t* missingNext)
    {
            // Map each voxel's 12 cube edges to slab buffers (z-edges all live in zvSlab).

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

    Vec3f FlyingEdges::gridToWorld(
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

    Vec3f FlyingEdges::interpolateEdge(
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

    Vec3f FlyingEdges::computeGradientNormal(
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
} // namespace vis
