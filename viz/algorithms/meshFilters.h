// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// Filters over a triangle surface (IsosurfaceMesh, what the isosurface extractors give):
//
//   weldVertices          one vertex for each position (marching cubes repeats them)
//   meshRegions           the connected pieces, largest first; keepLargestRegions,
//                         keepRegionNearest and dropSmallRegions pick among them
//   clipMesh              the part on a plane's normal side, optionally capped where it was cut
//   clipMeshByScalar      the part where a value at the vertices is above (or below) a threshold
//   smoothMesh            Taubin's lambda|mu smoothing, which does not shrink the surface
//   decimateMesh          fewer triangles, by quadric-error edge collapses
//   computeVertexNormals  area-weighted normals from the triangles
//
// None of them needs the mesh welded: vertices at the same position are taken as one (their
// "class") wherever what a filter does depends on which triangles meet. Clipping and decimation
// weld a mesh that shares no vertices (marching cubes') first.
//
// They follow the corresponding VTK filters in what they do (vtkConnectivityFilter,
// vtkClipPolyData, vtkWindowedSincPolyDataFilter, vtkQuadricDecimation); no VTK code is included.
// The smoothing is Taubin, "A signal processing approach to fair surface design" (SIGGRAPH 1995);
// the decimation Garland & Heckbert, "Surface simplification using quadric error metrics"
// (SIGGRAPH 1997); the cap's triangulation is ear clipping with the hole bridging of Mapbox's
// earcut (ISC licence), after Eberly and Held.
//
#pragma once

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "cuttingPlane3d.h"   // Plane3D
#include "marchingCubes.h"    // IsosurfaceMesh

namespace vis
{
    namespace detail_mesh
    {
        /// The class of every vertex: vertices at one position share one, numbered from 0 in
        /// the order they first appear.
        struct Classes
        {
            std::vector<uint32_t> of;
            uint32_t count = 0;
        };

        /// "At one position" is exactly there for a mesh that shares vertices, and within a few
        /// units in the last place for a triangle soup (marching cubes'), whose copies of a
        /// vertex differ in their last bits.
        Classes positionClasses(const IsosurfaceMesh& mesh);

        /// An edge by its two classes, whichever way round.
        inline uint64_t edgeKey(const uint32_t a, const uint32_t b)
        {
            return a < b ? (uint64_t{a} << 32 | b) : (uint64_t{b} << 32 | a);
        }
    }

    // ── Normals and welding ─────────────────────────────────────────────

    /// Gives every vertex the area-weighted normal of the triangles around its position (the
    /// way their fronts face).
    void computeVertexNormals(IsosurfaceMesh& mesh);

    /// The mesh with one vertex for each position (its normal the mean of those merged), and
    /// without the triangles that have two corners at one position. Positions are matched
    /// exactly, but with a small tolerance in a mesh that shares no vertices at all (marching
    /// cubes'), whose copies of a vertex differ in their last bits.
    [[nodiscard]] IsosurfaceMesh weldVertices(const IsosurfaceMesh& mesh);

    // ── Connected regions ───────────────────────────────────────────────

    /// The connected pieces of a mesh: triangles that share a vertex position are in one.
    struct MeshRegions
    {
        std::vector<uint32_t> ofTriangle;   ///< The region of each triangle.
        std::vector<uint32_t> triangles;    ///< How many triangles each region has.
        std::vector<float> area;            ///< Each region's area; largest first.

        [[nodiscard]] size_t count() const { return area.size(); }
    };

    [[nodiscard]] MeshRegions meshRegions(const IsosurfaceMesh& mesh);

    /// The `count` largest connected pieces (by area).
    [[nodiscard]] IsosurfaceMesh keepLargestRegions(const IsosurfaceMesh& mesh, const size_t count = 1);

    /// The connected piece with the vertex nearest to `point` (a seed).
    [[nodiscard]] IsosurfaceMesh keepRegionNearest(const IsosurfaceMesh& mesh, const Vec3f& point);

    /// The mesh without its connected pieces of fewer than `minTriangles` triangles (the specks
    /// of a noisy field).
    [[nodiscard]] IsosurfaceMesh dropSmallRegions(const IsosurfaceMesh& mesh, const size_t minTriangles);

    /// The part of a mesh where `values` (one for each vertex) is at least `threshold`, or at
    /// most it with keepAbove false; the triangles the threshold crosses are cut along it.
    [[nodiscard]] IsosurfaceMesh clipMeshByScalar(const IsosurfaceMesh& mesh, const std::span<const float> values,
        const float threshold, const bool keepAbove = true);

    /// The part of a mesh on the side of `plane` its normal points to. With `cap`, the cut is
    /// closed: the region of the plane inside the surface is filled with triangles that face
    /// against the normal (out of the kept part). A cap needs the cut to make closed loops, as
    /// that of a closed surface wound one way does (the extractors' are); where the surface has
    /// an edge of its own on the plane the cut is left open. The cap's triangulation is
    /// quadratic in the length of a loop: fast for the cuts of surfaces up to millions of
    /// triangles, slow for one loop of very many points.
    [[nodiscard]] IsosurfaceMesh clipMesh(const IsosurfaceMesh& input, const Plane3D& plane, const bool cap = false);

    // ── Smoothing ───────────────────────────────────────────────────────

    struct MeshSmoothParams
    {
        /// Passes, each a shrinking step and an inflating one. More smooth more.
        int iterations = 20;
        /// What is kept: detail coarser than this (a spatial frequency, 0 to 2) stays, finer is
        /// smoothed away. Lower smooths more for each pass. Taubin's k_PB.
        float passBand = 0.1f;
        /// The shrinking step's size, 0 to 1.
        float lambda = 0.5f;
        /// Vertices on an open edge slide along it; off, they stay where they are.
        bool smoothBoundary = true;
    };

    /// Smooths a mesh in place (Taubin's lambda|mu): each pass moves every vertex toward the
    /// mean of its neighbours, then away from it a little further, which takes out the fine
    /// roughness (a marching-cubes surface's steps) without the shrinking plain averaging gives.
    /// The triangles stay as they are; the normals are recomputed.
    void smoothMesh(IsosurfaceMesh& mesh, const MeshSmoothParams& params = MeshSmoothParams{});

    // ── Decimation ──────────────────────────────────────────────────────

    struct MeshDecimateParams
    {
        /// The share of the triangles to take away, 0 to 1 (0.9 leaves a tenth).
        float reduction = 0.5f;
        /// Stops earlier, when the cheapest collapse left would move the surface further than
        /// this (a distance, in the mesh's units); infinite for no such limit.
        float maxError = std::numeric_limits<float>::infinity();
        /// How strongly open edges are held in place, against the surface's own shape.
        float boundaryWeight = 10.0f;
    };

    /// The mesh with fewer triangles: edges are collapsed, cheapest first by the quadric error
    /// (how far the new vertex is from the planes of the triangles it stands for), each to the
    /// point that keeps that error least. A collapse that would fold a triangle over or pinch
    /// the surface is left out, so the result may keep more than asked. The result is welded and
    /// its normals are recomputed.
    [[nodiscard]] IsosurfaceMesh decimateMesh(const IsosurfaceMesh& input, const MeshDecimateParams& params = MeshDecimateParams{});
}
