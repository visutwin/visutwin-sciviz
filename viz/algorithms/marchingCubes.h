// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// CPU marching cubes: Volume3D -> IsosurfaceMesh in world coordinates, with optional
// central-difference normals. Vertices on shared edges are not deduplicated.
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

    struct MarchingCubesParams
    {
        float isovalue = 0.5f;
        bool computeNormals = true;
        /// Normals and CCW fronts face lower values by default (out of a dense region), higher when
        /// flipped. The lookup table winds toward higher values, so extractors reverse unless flipped.
        bool flipNormals = false;
    };

    class MarchingCubes
    {
    public:
        /// Empty when the volume is invalid or no surface is found.
        static IsosurfaceMesh extract(
            const Volume3D& volume,
            const MarchingCubesParams& params = MarchingCubesParams{});

    private:
        static Vec3f gridToWorld(
            const int gx, const int gy, const int gz,
            const Domain3D& domain,
            const float sx, const float sy, const float sz);

        static Vec3f interpolateEdge(
            const Vec3f& p0, const Vec3f& p1,
            const float val0, const float val1,
            const float iso);

        static Vec3f computeGradientNormal(
            const Volume3D& volume,
            const Vec3f& worldPos,
            const bool flipNormals);
    };
}  // namespace vis
