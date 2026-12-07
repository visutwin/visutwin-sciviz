// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// Triangle-surface filters on IsosurfaceMesh: welding, connected regions, plane and scalar
// clipping (with optional cap), Taubin smoothing, quadric decimation and vertex normals. Unwelded
// meshes (marching cubes' soups) are handled by treating coincident vertices as one.
//
// Behaviour follows the VTK filters; no VTK code is included. Smoothing: Taubin (SIGGRAPH 1995);
// decimation: Garland & Heckbert (SIGGRAPH 1997); cap triangulation: ear clipping after Mapbox's
// earcut (ISC licence), Eberly and Held.
//
#pragma once

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "cuttingPlane3d.h"
#include "marchingCubes.h"

namespace vis
{
    namespace detail_mesh
    {
        /// Per-vertex class: vertices at one position share one, numbered in order of appearance.
        struct Classes
        {
            std::vector<uint32_t> of;
            uint32_t count = 0;
        };

        /// Positions match exactly for shared-vertex meshes, within a few ulps for triangle soups.
        Classes positionClasses(const IsosurfaceMesh& mesh);

        inline uint64_t edgeKey(const uint32_t a, const uint32_t b)
        {
            return a < b ? (uint64_t{a} << 32 | b) : (uint64_t{b} << 32 | a);
        }
    }

    /// Area-weighted per-position normals, following the triangles' winding.
    void computeVertexNormals(IsosurfaceMesh& mesh);

    /// One vertex per position (normals averaged), dropping degenerate triangles. Soups are
    /// matched with a small tolerance.
    [[nodiscard]] IsosurfaceMesh weldVertices(const IsosurfaceMesh& mesh);

    /// Triangles sharing a vertex position are in one region.
    struct MeshRegions
    {
        std::vector<uint32_t> ofTriangle;   ///< The region of each triangle.
        std::vector<uint32_t> triangles;    ///< How many triangles each region has.
        std::vector<float> area;            ///< Each region's area; largest first.

        [[nodiscard]] size_t count() const { return area.size(); }
    };

    [[nodiscard]] MeshRegions meshRegions(const IsosurfaceMesh& mesh);

    /// The `count` largest regions by area.
    [[nodiscard]] IsosurfaceMesh keepLargestRegions(const IsosurfaceMesh& mesh, const size_t count = 1);

    /// The region with the vertex nearest `point`.
    [[nodiscard]] IsosurfaceMesh keepRegionNearest(const IsosurfaceMesh& mesh, const Vec3f& point);

    [[nodiscard]] IsosurfaceMesh dropSmallRegions(const IsosurfaceMesh& mesh, const size_t minTriangles);

    /// The part where per-vertex `values` >= threshold (<= with keepAbove false), cut along the threshold.
    [[nodiscard]] IsosurfaceMesh clipMeshByScalar(const IsosurfaceMesh& mesh, const std::span<const float> values,
        const float threshold, const bool keepAbove = true);

    /// The part on the normal side of `plane`. With `cap`, closed cut loops are filled with triangles
    /// facing against the normal; open edges on the plane stay open. Capping is quadratic in loop length.
    [[nodiscard]] IsosurfaceMesh clipMesh(const IsosurfaceMesh& input, const Plane3D& plane, const bool cap = false);

    struct MeshSmoothParams
    {
        /// Passes, each a shrink and an inflate step.
        int iterations = 20;
        /// Taubin's k_PB (0 to 2): detail coarser than this survives. Lower smooths more per pass.
        float passBand = 0.1f;
        /// The shrinking step's size, 0 to 1.
        float lambda = 0.5f;
        /// Open-edge vertices slide along the edge; off, they are fixed.
        bool smoothBoundary = true;
    };

    /// Taubin lambda|mu smoothing in place: removes marching-cubes steps without shrinking. Normals are recomputed.
    void smoothMesh(IsosurfaceMesh& mesh, const MeshSmoothParams& params = MeshSmoothParams{});

    struct MeshDecimateParams
    {
        /// Fraction of triangles to remove (0.9 leaves a tenth).
        float reduction = 0.5f;
        /// Stop when the cheapest collapse would move the surface further than this; infinite for no limit.
        float maxError = std::numeric_limits<float>::infinity();
        /// Weight holding open edges in place.
        float boundaryWeight = 10.0f;
    };

    /// Quadric-error edge collapses, cheapest first. Collapses that fold or pinch are skipped, so the
    /// result may keep more triangles than asked. The result is welded with recomputed normals.
    [[nodiscard]] IsosurfaceMesh decimateMesh(const IsosurfaceMesh& input, const MeshDecimateParams& params = MeshDecimateParams{});
}
