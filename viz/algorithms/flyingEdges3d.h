// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// Flying Edges isosurface extraction (Schroeder, Maynard, Geveci 2015): each intersected edge is
// owned by its lower endpoint, giving one shared vertex per edge without hashing. Only two z-slabs
// of vertex indices are kept at a time. The slabs are extracted in runs, one per thread, and joined
// in order: the mesh is the serial one. Output matches marchingCubes.h's IsosurfaceMesh format.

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
#include "marchingCubes.h"
#include "marchingCubesTables.h"

namespace vis
{
    /// Flying Edges extractor; a drop-in alternative to MarchingCubes::extract() for large volumes.
    class FlyingEdges
    {
    public:
        /// Empty mesh if the volume is invalid or never crosses the isovalue.
        [[nodiscard]] static IsosurfaceMesh extract(
            const Volume3D& volume,
            const MarchingCubesParams& params = MarchingCubesParams{});

    private:
        /// Marks an index as the rank of a vertex in the slice a run starts on, which the run
        /// before it emits.
        static constexpr uint32_t kGhost = 0x80000000u;

        /// The slabs [zBegin, zEnd) extracted on their own.
        struct Run
        {
            IsosurfaceMesh mesh;
            size_t lastSliceStart = 0;      ///< Where the last slice's x/y vertices begin in `mesh`.
        };

        [[nodiscard]] static Run extractRun(
            const Volume3D& volume,
            const MarchingCubesParams& params,
            const std::vector<uint8_t>& pointAbove,
            int zBegin, int zEnd);

        /// generateXyVertices' indices without the vertices: each crossing's rank, as a ghost.
        static void rankXyVertices(
            int nx, int ny,
            const uint8_t* slice,
            std::vector<uint32_t>& xv,
            std::vector<uint32_t>& yv);

        static uint32_t emitVertex(
            const Volume3D& volume,
            const Vec3f& pos,
            IsosurfaceMesh& result,
            const MarchingCubesParams& params);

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

        // Kept identical to marchingCubes.h so both extractors give bit-identical vertex positions.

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
