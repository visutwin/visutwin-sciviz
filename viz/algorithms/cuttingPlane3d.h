// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Cutting plane through a scalar volume: a sampled 2D slice image and a transfer-function
// coloured mesh (TubeMeshBridge vertex layout, PC_FEATURE_VERTEX_COLORS path).
// After VTK's vtkCutter and Inviwo's VolumeSlice.
//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../data/transferFunction.h"
#include "../types/vectorTypes.h"
#include "../volume.h"

namespace vis
{
    struct Plane3D
    {
        Vec3f point{0.0f, 0.0f, 0.0f};
        Vec3f normal{0.0f, 1.0f, 0.0f};   ///< Unit length.

        static Plane3D axisX(float x)
        {
            return {{x, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}};
        }
        static Plane3D axisY(float y)
        {
            return {{0.0f, y, 0.0f}, {0.0f, 1.0f, 0.0f}};
        }
        static Plane3D axisZ(float z)
        {
            return {{0.0f, 0.0f, z}, {0.0f, 0.0f, 1.0f}};
        }

        /// From three points, counter-clockwise.
        static Plane3D fromPoints(const Vec3f& a, const Vec3f& b, const Vec3f& c)
        {
            const Vec3f ab = {b[0]-a[0], b[1]-a[1], b[2]-a[2]};
            const Vec3f ac = {c[0]-a[0], c[1]-a[1], c[2]-a[2]};
            Vec3f n = {
                ab[1]*ac[2] - ab[2]*ac[1],
                ab[2]*ac[0] - ab[0]*ac[2],
                ab[0]*ac[1] - ab[1]*ac[0]
            };
            const float len = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
            if (len > 1.0e-10f) {
                n[0] /= len;  n[1] /= len;  n[2] /= len;
            }
            return {a, n};
        }

        [[nodiscard]] float signedDistance(const Vec3f& p) const
        {
            return (p[0]-point[0])*normal[0]
                 + (p[1]-point[1])*normal[1]
                 + (p[2]-point[2])*normal[2];
        }

        [[nodiscard]] Vec3f project(const Vec3f& p) const
        {
            const float d = signedDistance(p);
            return {p[0]-d*normal[0], p[1]-d*normal[1], p[2]-d*normal[2]};
        }
    };

    /// Scalar values sampled on a plane, with their world positions for probing.
    struct SliceImage2D
    {
        int width  = 0;
        int height = 0;
        std::vector<float> data;        ///< Row-major.
        std::vector<Vec3f> positions;   ///< World-space sample positions.
        Vec3f origin{};                 ///< World-space corner (0,0).
        Vec3f uAxis{};                  ///< Unit world-space +u.
        Vec3f vAxis{};                  ///< Unit world-space +v.
        float uExtent = 0.0f;          ///< World units.
        float vExtent = 0.0f;
        float minValue = 0.0f;
        float maxValue = 0.0f;

        void resize(int w, int h)
        {
            width  = w;
            height = h;
            data.assign(static_cast<size_t>(w) * h, 0.0f);
            positions.assign(static_cast<size_t>(w) * h, Vec3f{0,0,0});
        }

        [[nodiscard]] bool valid() const
        {
            return width > 0 && height > 0 &&
                   data.size() == static_cast<size_t>(width) * height;
        }

        [[nodiscard]] float at(int x, int y) const
        {
            return data[static_cast<size_t>(y) * width + x];
        }

        [[nodiscard]] float& at(int x, int y)
        {
            return data[static_cast<size_t>(y) * width + x];
        }

        [[nodiscard]] const Vec3f& posAt(int x, int y) const
        {
            return positions[static_cast<size_t>(y) * width + x];
        }
    };

    struct SliceMeshVertex
    {
        Vec3f position{0,0,0};
        Vec3f normal{0,0,0};
        Vec2f uv{0,0};           ///< [0,1] on the slice.
        Vec4f color{1,1,1,1};
    };

    struct SliceMesh
    {
        std::vector<SliceMeshVertex> vertices;
        std::vector<uint32_t> indices;

        [[nodiscard]] bool empty() const { return vertices.empty(); }
        [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
    };

    struct CuttingPlaneParams
    {
        /// Samples along u; v follows the aspect ratio.
        int resolution = 128;

        /// Transfer function range; both 0 means auto-detect from the slice.
        float rangeMin = 0.0f;
        float rangeMax = 0.0f;
    };

    class CuttingPlane3D
    {
    public:
        [[nodiscard]] static SliceImage2D extractSlice(
            const Volume3D& volume,
            const Plane3D& plane,
            const CuttingPlaneParams& params = {});

        [[nodiscard]] static SliceMesh generateMesh(
            const SliceImage2D& slice,
            const TransferFunction1D& transferFunction,
            float rangeMin = 0.0f,
            float rangeMax = 0.0f);

        [[nodiscard]] static SliceMesh extractAndMesh(
            const Volume3D& volume,
            const Plane3D& plane,
            const TransferFunction1D& transferFunction,
            const CuttingPlaneParams& params = {});

    private:
        static void buildPlaneFrame(const Vec3f& normal, Vec3f& uAxis, Vec3f& vAxis);

        static void computePlaneExtent(
            const Domain3D& dom,
            const Plane3D& plane,
            const Vec3f& uAxis, const Vec3f& vAxis,
            float& uMin, float& uMax, float& vMin, float& vMax);

        [[nodiscard]] static Vec3f cross(const Vec3f& a, const Vec3f& b);
    };
} // namespace vis
