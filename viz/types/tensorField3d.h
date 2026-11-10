//
// 3D symmetric tensor field on a structured grid.
//
// A second-order symmetric tensor in 3D has 6 independent components:
//
//   | Sxx  Sxy  Sxz |
//   | Sxy  Syy  Syz |
//   | Sxz  Syz  Szz |
//
// Stored per-voxel as Vec6f = {Sxx, Syy, Szz, Sxy, Sxz, Syz} (Voigt notation).
//
// Eigendecomposition of the symmetric 3×3 matrix yields three real
// eigenvalues (λ1 ≥ λ2 ≥ λ3) and orthogonal eigenvectors.  This is
// the basis for tensor glyph visualization (superquadrics, ellipsoids).
//
// Applications: stress/strain fields, diffusion tensors (DTI),
// Reynolds stress, rate-of-strain, structure tensors.
//
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <vector>

#include "gridHelpers3d.h"
#include "vectorTypes.h"

namespace vis
{

/// Six independent components of a symmetric 3×3 tensor (Voigt notation).
/// Order: {Sxx, Syy, Szz, Sxy, Sxz, Syz}
using Vec6f = std::array<float, 6>;

/// Eigendecomposition result: 3 eigenvalues + 3 eigenvectors.
struct TensorEigen
{
    std::array<float, 3> eigenvalues{0.0f, 0.0f, 0.0f};  ///< Sorted: λ1 ≥ λ2 ≥ λ3.
    std::array<Vec3f, 3> eigenvectors{                      ///< Corresponding unit vectors.
        Vec3f{1.0f, 0.0f, 0.0f},
        Vec3f{0.0f, 1.0f, 0.0f},
        Vec3f{0.0f, 0.0f, 1.0f}
    };
};

/// Symmetric 3×3 tensor operations.
namespace tensor
{
    /// Unpack Voigt (6-component) to full 3×3 symmetric matrix [row-major].
    inline std::array<float, 9> toMatrix(const Vec6f& t)
    {
        //  Sxx  Sxy  Sxz
        //  Sxy  Syy  Syz
        //  Sxz  Syz  Szz
        return {t[0], t[3], t[4],
                t[3], t[1], t[5],
                t[4], t[5], t[2]};
    }

    /// Trace = Sxx + Syy + Szz.
    inline float trace(const Vec6f& t) { return t[0] + t[1] + t[2]; }

    /// Von Mises equivalent stress.
    inline float vonMises(const Vec6f& t)
    {
        const float sxx = t[0], syy = t[1], szz = t[2];
        const float sxy = t[3], sxz = t[4], syz = t[5];
        return std::sqrt(0.5f * ((sxx-syy)*(sxx-syy) + (syy-szz)*(syy-szz) +
                                 (szz-sxx)*(szz-sxx)) + 3.0f*(sxy*sxy + sxz*sxz + syz*syz));
    }

    /// Frobenius norm = sqrt(sum of squares of all components).
    inline float frobeniusNorm(const Vec6f& t)
    {
        return std::sqrt(t[0]*t[0] + t[1]*t[1] + t[2]*t[2] +
                         2.0f*(t[3]*t[3] + t[4]*t[4] + t[5]*t[5]));
    }

    /// Eigendecomposition of a symmetric 3×3 matrix.
    /// Uses the closed-form trigonometric (Cardano) method for real eigenvalues.
    /// Returns eigenvalues sorted in descending order with orthonormal eigenvectors.
    inline TensorEigen eigendecompose(const Vec6f& t)
    {
        // The shared robust solver: exact for repeated eigenvalues (isotropic and uniaxial
        // tensors), where the closed form this used to have fell back to a mean and a fixed axis.
        const auto e = vecmath::symmetricEigen(t[0], t[1], t[2], t[3], t[4], t[5]);
        TensorEigen result;
        result.eigenvalues = e.values;
        result.eigenvectors = e.vectors;
        return result;
    }

} // namespace tensor

/// Structured 3D symmetric tensor field.
struct TensorField3D
{
    Vec3i dims{0, 0, 0};
    Domain3D domain{};
    std::vector<Vec6f> values{};  ///< Voigt-notation tensors, row-major (x fastest).
    uint64_t version = 0;

    [[nodiscard]] bool valid() const
    {
        return dims[0] > 0 && dims[1] > 0 && dims[2] > 0 &&
               values.size() == static_cast<size_t>(dims[0]) * dims[1] * dims[2];
    }

    [[nodiscard]] size_t index(int x, int y, int z) const
    {
        return static_cast<size_t>(z) * dims[1] * dims[0] +
               static_cast<size_t>(y) * dims[0] + x;
    }

    /// Sample tensor at a world-space position (nearest neighbor).
    [[nodiscard]] Vec6f sampleNearest(const Vec3f& worldPos) const
    {
        if (!valid()) return {};

        const float u = (worldPos[0] - domain.min[0]) / domain.extentX();
        const float v = (worldPos[1] - domain.min[1]) / domain.extentY();
        const float w = (worldPos[2] - domain.min[2]) / domain.extentZ();

        const int ix = std::clamp(static_cast<int>(std::round(u * (dims[0] - 1))), 0, dims[0] - 1);
        const int iy = std::clamp(static_cast<int>(std::round(v * (dims[1] - 1))), 0, dims[1] - 1);
        const int iz = std::clamp(static_cast<int>(std::round(w * (dims[2] - 1))), 0, dims[2] - 1);

        return values[index(ix, iy, iz)];
    }

    /// Sample tensor at a world-space position (trilinear interpolation per component).
    [[nodiscard]] Vec6f sampleTrilinear(const Vec3f& worldPos) const
    {
        if (!valid()) return {};

        const float u = (worldPos[0] - domain.min[0]) / domain.extentX() * (dims[0] - 1);
        const float v = (worldPos[1] - domain.min[1]) / domain.extentY() * (dims[1] - 1);
        const float w = (worldPos[2] - domain.min[2]) / domain.extentZ() * (dims[2] - 1);

        const int x0 = std::clamp(static_cast<int>(std::floor(u)), 0, dims[0] - 2);
        const int y0 = std::clamp(static_cast<int>(std::floor(v)), 0, dims[1] - 2);
        const int z0 = std::clamp(static_cast<int>(std::floor(w)), 0, dims[2] - 2);

        const float fx = u - static_cast<float>(x0);
        const float fy = v - static_cast<float>(y0);
        const float fz = w - static_cast<float>(z0);

        const auto lerp6 = [](const Vec6f& a, const Vec6f& b, float t) -> Vec6f {
            return {a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t,
                    a[3]+(b[3]-a[3])*t, a[4]+(b[4]-a[4])*t, a[5]+(b[5]-a[5])*t};
        };

        const auto& c000 = values[index(x0,   y0,   z0  )];
        const auto& c100 = values[index(x0+1, y0,   z0  )];
        const auto& c010 = values[index(x0,   y0+1, z0  )];
        const auto& c110 = values[index(x0+1, y0+1, z0  )];
        const auto& c001 = values[index(x0,   y0,   z0+1)];
        const auto& c101 = values[index(x0+1, y0,   z0+1)];
        const auto& c011 = values[index(x0,   y0+1, z0+1)];
        const auto& c111 = values[index(x0+1, y0+1, z0+1)];

        const auto cx00 = lerp6(c000, c100, fx);
        const auto cx10 = lerp6(c010, c110, fx);
        const auto cx01 = lerp6(c001, c101, fx);
        const auto cx11 = lerp6(c011, c111, fx);

        const auto cxy0 = lerp6(cx00, cx10, fy);
        const auto cxy1 = lerp6(cx01, cx11, fy);

        return lerp6(cxy0, cxy1, fz);
    }

    /// Extract a scalar field of Von Mises equivalent stress at each voxel.
    [[nodiscard]] std::vector<float> extractVonMises() const
    {
        std::vector<float> result(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            result[i] = tensor::vonMises(values[i]);
        }
        return result;
    }

    /// Extract eigenvalues at each voxel (3 floats per voxel, sorted descending).
    [[nodiscard]] std::vector<std::array<float, 3>> extractEigenvalues() const
    {
        std::vector<std::array<float, 3>> result(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            result[i] = tensor::eigendecompose(values[i]).eigenvalues;
        }
        return result;
    }
};

/// Generate a synthetic stress field for testing.
/// Creates an axial tension + torsion field around the Y axis.
inline TensorField3D generateTestTensorField(
    const Vec3i& dims = {8, 8, 8},
    const Domain3D& domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}})
{
    TensorField3D field;
    field.dims = dims;
    field.domain = domain;
    field.values.resize(static_cast<size_t>(dims[0]) * dims[1] * dims[2]);

    for (int iz = 0; iz < dims[2]; ++iz) {
        for (int iy = 0; iy < dims[1]; ++iy) {
            for (int ix = 0; ix < dims[0]; ++ix) {
                const float x = domain.min[0] + (static_cast<float>(ix) + 0.5f) /
                    dims[0] * domain.extentX();
                const float y = domain.min[1] + (static_cast<float>(iy) + 0.5f) /
                    dims[1] * domain.extentY();
                const float z = domain.min[2] + (static_cast<float>(iz) + 0.5f) /
                    dims[2] * domain.extentZ();

                const float r = std::sqrt(x*x + z*z);
                const float axialStress = 1.0f - r;  // tension along Y
                const float shear = 0.3f * r;         // torsional shear

                // {Sxx, Syy, Szz, Sxy, Sxz, Syz}
                Vec6f t{0.0f, std::max(axialStress, 0.0f), 0.0f,
                        shear * (-z), 0.0f, shear * x};

                field.values[field.index(ix, iy, iz)] = t;
            }
        }
    }
    field.version = 1;
    return field;
}

} // namespace vis
