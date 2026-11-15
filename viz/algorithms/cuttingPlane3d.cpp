// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
#include "cuttingPlane3d.h"

namespace vis
{
    SliceImage2D CuttingPlane3D::extractSlice(
        const Volume3D& volume,
        const Plane3D& plane,
        const CuttingPlaneParams& params)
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

    SliceMesh CuttingPlane3D::generateMesh(
        const SliceImage2D& slice,
        const TransferFunction1D& transferFunction,
        float rangeMin,
        float rangeMax)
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

    SliceMesh CuttingPlane3D::extractAndMesh(
        const Volume3D& volume,
        const Plane3D& plane,
        const TransferFunction1D& transferFunction,
        const CuttingPlaneParams& params)
    {
        const SliceImage2D slice = extractSlice(volume, plane, params);
        return generateMesh(slice, transferFunction, params.rangeMin, params.rangeMax);
    }

    void CuttingPlane3D::buildPlaneFrame(const Vec3f& normal, Vec3f& uAxis, Vec3f& vAxis)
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

    void CuttingPlane3D::computePlaneExtent(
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

    Vec3f CuttingPlane3D::cross(const Vec3f& a, const Vec3f& b)
    {
        return {
            a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0]
        };
    }
} // namespace vis
