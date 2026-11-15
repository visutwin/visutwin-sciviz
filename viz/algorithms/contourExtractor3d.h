//
// Contour extraction for scalar fields.
//
// Two modes:
//   1. 2D isocontours on a cutting plane (Marching Squares)
//      → Produces ContourLineSet (collection of polylines in 3D space)
//
//   2. 3D isosurfaces at multiple isovalues (wraps MarchingCubes)
//      → Produces vector<IsosurfaceMesh> with one mesh per isovalue
//
// Marching Squares Algorithm:
//   For each cell in the 2D slice grid:
//     1. Evaluate 4 corner values
//     2. Classify inside/outside (16 configurations)
//     3. Interpolate edge crossings
//     4. Emit 0–2 line segments per cell
//
// References:
//   - Lorensen & Cline, "Marching Cubes" (SIGGRAPH 1987) — 3D analog
//   - Maple, "Geometric design and space planning using the marching
//     squares and marching cube algorithms" (1990)
//   - VTK vtkContourFilter, vtkMarchingSquares
//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "cuttingPlane3d.h"
#include "marchingCubes.h"
#include "../types/vectorTypes.h"
#include "../volume.h"

namespace vis
{
    // ── Contour line types ──────────────────────────────────────────────

    /// A single 3D contour line (polyline) at a given isovalue.
    struct ContourLine3D
    {
        float isovalue = 0.0f;
        std::vector<Vec3f> points;
        bool closed = false;        ///< True if first == last (ring contour).

        [[nodiscard]] bool empty() const { return points.size() < 2; }
        [[nodiscard]] size_t size() const { return points.size(); }
    };

    /// Collection of contour lines (potentially at multiple isovalues).
    struct ContourLineSet
    {
        std::vector<ContourLine3D> lines;
        uint64_t version = 0;

        void clear() { lines.clear(); }
        void add(ContourLine3D line) { lines.push_back(std::move(line)); }
        [[nodiscard]] bool empty() const { return lines.empty(); }
        [[nodiscard]] size_t size() const { return lines.size(); }

        /// Total vertex count across all lines.
        [[nodiscard]] size_t totalPointCount() const
        {
            size_t n = 0;
            for (const auto& l : lines) n += l.points.size();
            return n;
        }
    };

    // ── Multi-isovalue 3D result ────────────────────────────────────────

    struct IsolevelMesh
    {
        float isovalue = 0.0f;
        IsosurfaceMesh mesh;
    };

    // ── Parameters ──────────────────────────────────────────────────────

    struct ContourParams
    {
        /// Isovalues to extract.
        std::vector<float> isovalues;

        /// Convenience: generate N equally-spaced isovalues in [lo, hi].
        static ContourParams uniform(float lo, float hi, int count)
        {
            ContourParams p;
            if (count < 1) return p;
            if (count == 1) {
                p.isovalues.push_back((lo + hi) * 0.5f);
                return p;
            }
            p.isovalues.reserve(static_cast<size_t>(count));
            for (int i = 0; i < count; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(count - 1);
                p.isovalues.push_back(lo + t * (hi - lo));
            }
            return p;
        }
    };

    // ── ContourExtractor3D ──────────────────────────────────────────────

    class ContourExtractor3D
    {
    public:
        // ── 2D contours on a cutting plane ───────────────────────────

        /// Extract isocontour lines from a 2D slice.
        /// The SliceImage2D contains scalar values on a regular grid;
        /// Marching Squares traces isocontour line segments and chains
        /// them into connected polylines.
        [[nodiscard]] static ContourLineSet extractContours(
            const SliceImage2D& slice,
            const ContourParams& params);

        /// Convenience: extract slice + contours in one call.
        [[nodiscard]] static ContourLineSet extractContours(
            const Volume3D& volume,
            const Plane3D& plane,
            const ContourParams& contourParams,
            const CuttingPlaneParams& sliceParams = {});

        // ── 3D multi-isovalue extraction ─────────────────────────────

        /// Extract multiple isosurfaces from a Volume3D.
        /// Wraps MarchingCubes for each isovalue.
        [[nodiscard]] static std::vector<IsolevelMesh> extractIsosurfaces(
            const Volume3D& volume,
            const ContourParams& params);

        // ── Marching Squares line segment ────────────────────────────

        struct Segment
        {
            Vec3f a{};    ///< Start point in world space.
            Vec3f b{};    ///< End point in world space.
        };

        // ── Marching Squares core ────────────────────────────────────
        //
        // 16 configurations from 4 corner classifications.
        // Corner numbering:
        //   2---3
        //   |   |
        //   0---1
        //
        // Edge numbering:
        //   bottom: 0 (0→1)
        //   right:  1 (1→3)
        //   top:    2 (2→3)
        //   left:   3 (0→2)

        [[nodiscard]] static std::vector<Segment> marchingSquares(
            const SliceImage2D& slice, float iso);

    private:
        // ── Edge interpolation ───────────────────────────────────────

        [[nodiscard]] static Vec3f lerpEdge(
            const Vec3f& p0, const Vec3f& p1,
            float v0, float v1, float iso);

        // ── Chain segments into polylines ────────────────────────────
        //
        // Given a soup of disconnected line segments, chains them into
        // connected polylines by matching endpoints within tolerance.
        // This produces clean contour lines rather than individual segments.

        [[nodiscard]] static std::vector<std::vector<Vec3f>> chainSegments(
            const std::vector<Segment>& segments);
    };
} // namespace vis
