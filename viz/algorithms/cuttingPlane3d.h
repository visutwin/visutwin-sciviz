//
// Cutting plane extraction for 3D scalar fields.
//
// Slices through a Volume3D (or any ScalarFieldSamplable3D) along an
// arbitrary plane and produces:
//   1. A 2D scalar image (SliceImage2D) of sampled values
//   2. A colored mesh for direct rendering (via transfer function)
//
// The plane is defined by a point and a normal vector.  For common
// axis-aligned slices, convenience constructors are provided.
//
// Algorithm:
//   1. Intersect the cutting plane with the volume domain AABB
//   2. Compute a local 2D coordinate frame (u, v) on the plane
//   3. Sample the scalar field at a regular grid on the plane
//   4. Generate a tessellated quad mesh with per-vertex colors
//
// The mesh output uses the same vertex layout as TubeMeshBridge
// (18 floats with attribute(5) for RGBA vertex colors), compatible
// with the PC_FEATURE_VERTEX_COLORS shader path.
//
// References:
//   - VTK vtkCutter, vtkSliceFilter
//   - Inviwo VolumeSlice processor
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
    // ── Plane definition ────────────────────────────────────────────────

    struct Plane3D
    {
        Vec3f point{0.0f, 0.0f, 0.0f};    ///< A point on the plane.
        Vec3f normal{0.0f, 1.0f, 0.0f};   ///< Unit normal vector.

        /// Axis-aligned plane constructors.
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

        /// Construct from three points (counter-clockwise winding).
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

        /// Signed distance from a point to the plane.
        [[nodiscard]] float signedDistance(const Vec3f& p) const
        {
            return (p[0]-point[0])*normal[0]
                 + (p[1]-point[1])*normal[1]
                 + (p[2]-point[2])*normal[2];
        }

        /// Project a point onto the plane.
        [[nodiscard]] Vec3f project(const Vec3f& p) const
        {
            const float d = signedDistance(p);
            return {p[0]-d*normal[0], p[1]-d*normal[1], p[2]-d*normal[2]};
        }
    };

    // ── 2D scalar slice image ───────────────────────────────────────────

    /// A 2D grid of scalar values sampled from a cutting plane.
    /// Also stores the world-space position of each sample for probing.
    struct SliceImage2D
    {
        int width  = 0;
        int height = 0;
        std::vector<float> data;        ///< Scalar values, row-major.
        std::vector<Vec3f> positions;   ///< World-space sample positions.
        Vec3f origin{};                 ///< World-space origin (corner 0,0).
        Vec3f uAxis{};                  ///< World-space direction of +u (unit).
        Vec3f vAxis{};                  ///< World-space direction of +v (unit).
        float uExtent = 0.0f;          ///< Width in world units.
        float vExtent = 0.0f;          ///< Height in world units.
        float minValue = 0.0f;         ///< Min scalar value in the slice.
        float maxValue = 0.0f;         ///< Max scalar value in the slice.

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

    // ── Cutting plane mesh ──────────────────────────────────────────────

    /// A vertex in the cutting plane mesh with position, normal, and color.
    struct SliceMeshVertex
    {
        Vec3f position{0,0,0};
        Vec3f normal{0,0,0};     ///< Plane normal (same for all vertices).
        Vec2f uv{0,0};           ///< Parametric [0,1] coordinates on the slice.
        Vec4f color{1,1,1,1};    ///< RGBA from transfer function.
    };

    struct SliceMesh
    {
        std::vector<SliceMeshVertex> vertices;
        std::vector<uint32_t> indices;

        [[nodiscard]] bool empty() const { return vertices.empty(); }
        [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
    };

    // ── Parameters ──────────────────────────────────────────────────────

    struct CuttingPlaneParams
    {
        /// Sampling resolution along the u-axis of the slice.
        /// v-resolution is computed to maintain aspect ratio.
        int resolution = 128;

        /// Value range for transfer function mapping.
        /// If both are 0, auto-detect from the sampled slice.
        float rangeMin = 0.0f;
        float rangeMax = 0.0f;
    };

    // ── CuttingPlane3D ──────────────────────────────────────────────────

    class CuttingPlane3D
    {
    public:
        // ── Slice extraction ─────────────────────────────────────────

        /// Extract a 2D scalar slice from a Volume3D along a plane.
        [[nodiscard]] static SliceImage2D extractSlice(
            const Volume3D& volume,
            const Plane3D& plane,
            const CuttingPlaneParams& params = {});

        // ── Mesh generation ──────────────────────────────────────────

        /// Generate a colored mesh from a slice using a transfer function.
        [[nodiscard]] static SliceMesh generateMesh(
            const SliceImage2D& slice,
            const TransferFunction1D& transferFunction,
            float rangeMin = 0.0f,
            float rangeMax = 0.0f);

        // ── Combined extract + mesh ──────────────────────────────────

        /// Extract a slice and generate a colored mesh in one call.
        [[nodiscard]] static SliceMesh extractAndMesh(
            const Volume3D& volume,
            const Plane3D& plane,
            const TransferFunction1D& transferFunction,
            const CuttingPlaneParams& params = {});

    private:
        // ── Build orthonormal frame on plane ─────────────────────────

        static void buildPlaneFrame(const Vec3f& normal, Vec3f& uAxis, Vec3f& vAxis);

        // ── Compute extent of domain on the plane ────────────────────

        static void computePlaneExtent(
            const Domain3D& dom,
            const Plane3D& plane,
            const Vec3f& uAxis, const Vec3f& vAxis,
            float& uMin, float& uMax, float& vMin, float& vMax);

        // ── Cross product ────────────────────────────────────────────

        [[nodiscard]] static Vec3f cross(const Vec3f& a, const Vec3f& b);
    };
} // namespace vis
