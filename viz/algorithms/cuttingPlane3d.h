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
            const CuttingPlaneParams& params = {})
        {
            if (!volume.valid()) return {};

            // Build orthonormal frame on the plane
            Vec3f uAxis, vAxis;
            buildPlaneFrame(plane.normal, uAxis, vAxis);

            // Find the extent of the domain projection onto the plane
            const auto& dom = volume.domain;
            float uMin, uMax, vMin, vMax;
            computePlaneExtent(dom, plane, uAxis, vAxis, uMin, uMax, vMin, vMax);

            const float uExt = uMax - uMin;
            const float vExt = vMax - vMin;
            if (uExt < 1.0e-10f || vExt < 1.0e-10f) return {};

            // Compute resolution maintaining aspect ratio
            const int nu = std::max(2, params.resolution);
            const int nv = std::max(2, static_cast<int>(
                std::ceil(static_cast<float>(nu) * vExt / uExt)));

            SliceImage2D slice;
            slice.resize(nu, nv);
            slice.origin = {
                plane.point[0] + uMin * uAxis[0] + vMin * vAxis[0],
                plane.point[1] + uMin * uAxis[1] + vMin * vAxis[1],
                plane.point[2] + uMin * uAxis[2] + vMin * vAxis[2]
            };
            slice.uAxis = uAxis;
            slice.vAxis = vAxis;
            slice.uExtent = uExt;
            slice.vExtent = vExt;

            float minVal = std::numeric_limits<float>::max();
            float maxVal = std::numeric_limits<float>::lowest();

            for (int iy = 0; iy < nv; ++iy) {
                const float v = static_cast<float>(iy) / static_cast<float>(nv - 1);
                const float vWorld = vMin + v * vExt;

                for (int ix = 0; ix < nu; ++ix) {
                    const float u = static_cast<float>(ix) / static_cast<float>(nu - 1);
                    const float uWorld = uMin + u * uExt;

                    const Vec3f worldPos = {
                        plane.point[0] + uWorld * uAxis[0] + vWorld * vAxis[0],
                        plane.point[1] + uWorld * uAxis[1] + vWorld * vAxis[1],
                        plane.point[2] + uWorld * uAxis[2] + vWorld * vAxis[2]
                    };

                    const float val = volume.sampleTrilinear(worldPos);
                    slice.at(ix, iy) = val;
                    slice.positions[static_cast<size_t>(iy) * nu + ix] = worldPos;

                    minVal = std::min(minVal, val);
                    maxVal = std::max(maxVal, val);
                }
            }

            slice.minValue = minVal;
            slice.maxValue = maxVal;
            return slice;
        }

        // ── Mesh generation ──────────────────────────────────────────

        /// Generate a colored mesh from a slice using a transfer function.
        [[nodiscard]] static SliceMesh generateMesh(
            const SliceImage2D& slice,
            const TransferFunction1D& transferFunction,
            float rangeMin = 0.0f,
            float rangeMax = 0.0f)
        {
            if (!slice.valid()) return {};

            SliceMesh mesh;

            // Auto-detect range
            if (std::abs(rangeMax - rangeMin) < 1.0e-10f) {
                rangeMin = slice.minValue;
                rangeMax = slice.maxValue;
            }
            const float range = (rangeMax - rangeMin);
            const float invRange = (range > 1.0e-10f) ? 1.0f / range : 0.0f;

            const int nu = slice.width;
            const int nv = slice.height;

            // Generate vertices
            mesh.vertices.reserve(static_cast<size_t>(nu) * nv);

            // Compute plane normal from u × v
            Vec3f normal = cross(slice.uAxis, slice.vAxis);
            const float nLen = std::sqrt(normal[0]*normal[0] +
                                         normal[1]*normal[1] +
                                         normal[2]*normal[2]);
            if (nLen > 1.0e-10f) {
                normal[0] /= nLen;  normal[1] /= nLen;  normal[2] /= nLen;
            }

            for (int iy = 0; iy < nv; ++iy) {
                const float v = static_cast<float>(iy) / static_cast<float>(nv - 1);
                for (int ix = 0; ix < nu; ++ix) {
                    const float u = static_cast<float>(ix) / static_cast<float>(nu - 1);

                    const float scalar = slice.at(ix, iy);
                    const float t = (scalar - rangeMin) * invRange;
                    const Vec4f color = transferFunction.sample(std::clamp(t, 0.0f, 1.0f));

                    mesh.vertices.push_back(SliceMeshVertex{
                        .position = slice.posAt(ix, iy),
                        .normal   = normal,
                        .uv       = {u, v},
                        .color    = color
                    });
                }
            }

            // Generate triangle indices (two triangles per quad cell)
            mesh.indices.reserve(static_cast<size_t>(nu - 1) * (nv - 1) * 6);

            for (int iy = 0; iy < nv - 1; ++iy) {
                for (int ix = 0; ix < nu - 1; ++ix) {
                    const auto i00 = static_cast<uint32_t>(iy * nu + ix);
                    const auto i10 = static_cast<uint32_t>(iy * nu + ix + 1);
                    const auto i01 = static_cast<uint32_t>((iy + 1) * nu + ix);
                    const auto i11 = static_cast<uint32_t>((iy + 1) * nu + ix + 1);

                    // First triangle
                    mesh.indices.push_back(i00);
                    mesh.indices.push_back(i10);
                    mesh.indices.push_back(i11);
                    // Second triangle
                    mesh.indices.push_back(i00);
                    mesh.indices.push_back(i11);
                    mesh.indices.push_back(i01);
                }
            }

            return mesh;
        }

        // ── Combined extract + mesh ──────────────────────────────────

        /// Extract a slice and generate a colored mesh in one call.
        [[nodiscard]] static SliceMesh extractAndMesh(
            const Volume3D& volume,
            const Plane3D& plane,
            const TransferFunction1D& transferFunction,
            const CuttingPlaneParams& params = {})
        {
            const SliceImage2D slice = extractSlice(volume, plane, params);
            return generateMesh(slice, transferFunction, params.rangeMin, params.rangeMax);
        }

    private:
        // ── Build orthonormal frame on plane ─────────────────────────

        static void buildPlaneFrame(const Vec3f& normal, Vec3f& uAxis, Vec3f& vAxis)
        {
            // Pick an up vector that is not parallel to the normal
            Vec3f up = {0.0f, 1.0f, 0.0f};
            const float dot = normal[0]*up[0] + normal[1]*up[1] + normal[2]*up[2];
            if (std::abs(dot) > 0.99f) {
                up = {0.0f, 0.0f, 1.0f};
            }

            // u = normalize(up × normal)
            uAxis = cross(up, normal);
            float len = std::sqrt(uAxis[0]*uAxis[0] + uAxis[1]*uAxis[1] + uAxis[2]*uAxis[2]);
            if (len > 1.0e-10f) {
                uAxis[0] /= len;  uAxis[1] /= len;  uAxis[2] /= len;
            }

            // v = normal × u
            vAxis = cross(normal, uAxis);
            len = std::sqrt(vAxis[0]*vAxis[0] + vAxis[1]*vAxis[1] + vAxis[2]*vAxis[2]);
            if (len > 1.0e-10f) {
                vAxis[0] /= len;  vAxis[1] /= len;  vAxis[2] /= len;
            }
        }

        // ── Compute extent of domain on the plane ────────────────────

        static void computePlaneExtent(
            const Domain3D& dom,
            const Plane3D& plane,
            const Vec3f& uAxis, const Vec3f& vAxis,
            float& uMin, float& uMax, float& vMin, float& vMax)
        {
            // Project all 8 corners of the domain AABB onto the plane frame
            uMin = std::numeric_limits<float>::max();
            uMax = std::numeric_limits<float>::lowest();
            vMin = std::numeric_limits<float>::max();
            vMax = std::numeric_limits<float>::lowest();

            for (int iz = 0; iz < 2; ++iz) {
                for (int iy = 0; iy < 2; ++iy) {
                    for (int ix = 0; ix < 2; ++ix) {
                        const Vec3f corner = {
                            ix ? dom.max[0] : dom.min[0],
                            iy ? dom.max[1] : dom.min[1],
                            iz ? dom.max[2] : dom.min[2]
                        };

                        // Project onto plane: relative to plane.point, then dot with axes
                        const float dx = corner[0] - plane.point[0];
                        const float dy = corner[1] - plane.point[1];
                        const float dz = corner[2] - plane.point[2];

                        const float u = dx*uAxis[0] + dy*uAxis[1] + dz*uAxis[2];
                        const float v = dx*vAxis[0] + dy*vAxis[1] + dz*vAxis[2];

                        uMin = std::min(uMin, u);
                        uMax = std::max(uMax, u);
                        vMin = std::min(vMin, v);
                        vMax = std::max(vMax, v);
                    }
                }
            }
        }

        // ── Cross product ────────────────────────────────────────────

        [[nodiscard]] static Vec3f cross(const Vec3f& a, const Vec3f& b)
        {
            return {
                a[1]*b[2] - a[2]*b[1],
                a[2]*b[0] - a[0]*b[2],
                a[0]*b[1] - a[1]*b[0]
            };
        }
    };

} // namespace vis
