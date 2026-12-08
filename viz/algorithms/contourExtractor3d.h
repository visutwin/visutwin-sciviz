// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Contour extraction for scalar fields: marching-squares isolines on a cutting plane, and
// isosurfaces at several isovalues (wrapping MarchingCubes). After Maple (1990) and VTK
// vtkMarchingSquares.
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
    struct ContourLine3D
    {
        float isovalue = 0.0f;
        std::vector<Vec3f> points;
        bool closed = false;        ///< True if first == last (ring contour).

        [[nodiscard]] bool empty() const { return points.size() < 2; }
        [[nodiscard]] size_t size() const { return points.size(); }
    };

    struct ContourLineSet
    {
        std::vector<ContourLine3D> lines;
        uint64_t version = 0;

        void clear() { lines.clear(); }
        void add(ContourLine3D line) { lines.push_back(std::move(line)); }
        [[nodiscard]] bool empty() const { return lines.empty(); }
        [[nodiscard]] size_t size() const { return lines.size(); }

        [[nodiscard]] size_t totalPointCount() const
        {
            size_t n = 0;
            for (const auto& l : lines) n += l.points.size();
            return n;
        }
    };

    struct IsolevelMesh
    {
        float isovalue = 0.0f;
        IsosurfaceMesh mesh;
    };

    struct ContourParams
    {
        std::vector<float> isovalues;

        /// N equally spaced isovalues in [lo, hi].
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

    class ContourExtractor3D
    {
    public:
        /// Marching squares over the slice, with segments chained into polylines.
        [[nodiscard]] static ContourLineSet extractContours(
            const SliceImage2D& slice,
            const ContourParams& params);

        /// Extracts the slice and its contours in one call.
        [[nodiscard]] static ContourLineSet extractContours(
            const Volume3D& volume,
            const Plane3D& plane,
            const ContourParams& contourParams,
            const CuttingPlaneParams& sliceParams = {});

        [[nodiscard]] static std::vector<IsolevelMesh> extractIsosurfaces(
            const Volume3D& volume,
            const ContourParams& params);

        struct Segment
        {
            Vec3f a{};    ///< Start point in world space.
            Vec3f b{};    ///< End point in world space.
        };

        // Corners: 0 (0,0), 1 (1,0), 2 (0,1), 3 (1,1).
        // Edges: 0 = 0->1, 1 = 1->3, 2 = 2->3, 3 = 0->2.
        [[nodiscard]] static std::vector<Segment> marchingSquares(
            const SliceImage2D& slice, float iso);

    private:
        [[nodiscard]] static Vec3f lerpEdge(
            const Vec3f& p0, const Vec3f& p1,
            float v0, float v1, float iso);

        // Chains a segment soup into polylines by matching endpoints within tolerance.
        [[nodiscard]] static std::vector<std::vector<Vec3f>> chainSegments(
            const std::vector<Segment>& segments);
    };
} // namespace vis
