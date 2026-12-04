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
// so existing consumers — the engine mesh bridge, tube generators,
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
            const MarchingCubesParams& params = MarchingCubesParams{});

    private:
        // ── Vertex emission helper (push into result.vertices) ─────────

        static uint32_t emitVertex(
            const Volume3D& volume,
            const Vec3f& pos,
            IsosurfaceMesh& result,
            const MarchingCubesParams& params);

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
            const MarchingCubesParams& params);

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
            const MarchingCubesParams& params);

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
            const uint8_t* missingNext = nullptr);

        // ── Coordinate + interpolation helpers ───────────────────────────
        //
        // Duplicated from marchingCubes.h so FlyingEdges is a
        // self-contained sibling. Kept mathematically identical so
        // both extractors produce bit-for-bit the same vertex
        // positions on the same input.

        [[nodiscard]] static Vec3f gridToWorld(
            const int gx, const int gy, const int gz,
            const Domain3D& domain,
            const float sx, const float sy, const float sz);

        [[nodiscard]] static Vec3f interpolateEdge(
            const Vec3f& p0, const Vec3f& p1,
            const float val0, const float val1,
            const float iso);

        [[nodiscard]] static Vec3f computeGradientNormal(
            const Volume3D& volume,
            const Vec3f& worldPos,
            const bool flipNormals);
    };
} // namespace vis
