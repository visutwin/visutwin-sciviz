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
        TensorEigen result;

        const float a00 = t[0], a11 = t[1], a22 = t[2];
        const float a01 = t[3], a02 = t[4], a12 = t[5];

        // Characteristic equation: λ³ - p·λ² + q·λ - r = 0
        const float p = a00 + a11 + a22; // trace

        const float q = a00*a11 + a00*a22 + a11*a22
                      - a01*a01 - a02*a02 - a12*a12;

        const float r = a00*a11*a22 + 2.0f*a01*a02*a12
                      - a00*a12*a12 - a11*a02*a02 - a22*a01*a01; // determinant

        // Shift: substitute λ = μ + p/3  →  μ³ + b·μ + c = 0
        const float p3 = p / 3.0f;
        const float b = q - p * p3;         // = q - p²/3
        const float c = r - p3 * q + 2.0f * p3 * p3 * p3; // determinant after shift

        constexpr float eps = 1.0e-12f;

        if (std::abs(b) < eps && std::abs(c) < eps) {
            // Triple eigenvalue
            result.eigenvalues = {p3, p3, p3};
        } else {
            // Cardano trigonometric method for 3 real roots
            const float b3 = b / 3.0f;
            const float disc = -4.0f * b3 * b3 * b3 - c * c;

            if (disc < 0.0f) {
                // Numerical near-degenerate: use fallback
                result.eigenvalues = {p3, p3, p3};
            } else {
                const float sqrtNegB3 = std::sqrt(std::max(-b3, 0.0f));
                const float theta = std::atan2(std::sqrt(std::max(disc, 0.0f)), -c) / 3.0f;
                constexpr float twoPiOver3 = 2.0f * 3.14159265358979f / 3.0f;

                float e0 = 2.0f * sqrtNegB3 * std::cos(theta) + p3;
                float e1 = 2.0f * sqrtNegB3 * std::cos(theta + twoPiOver3) + p3;
                float e2 = 2.0f * sqrtNegB3 * std::cos(theta - twoPiOver3) + p3;

                // Sort descending
                if (e0 < e1) std::swap(e0, e1);
                if (e0 < e2) std::swap(e0, e2);
                if (e1 < e2) std::swap(e1, e2);

                result.eigenvalues = {e0, e1, e2};
            }
        }

        // ── Eigenvectors via (A - λI) null space ────────────────────
        const auto computeEigenvector = [&](float lambda) -> Vec3f {
            // Build (A - λI)
            const float m00 = a00 - lambda, m11 = a11 - lambda, m22 = a22 - lambda;

            // Cross-product of two rows → null space approximation
            Vec3f r0{m00, a01, a02};
            Vec3f r1{a01, m11, a12};
            Vec3f r2{a02, a12, m22};

            // Try cross product of row 0 × row 1
            Vec3f v{
                r0[1]*r1[2] - r0[2]*r1[1],
                r0[2]*r1[0] - r0[0]*r1[2],
                r0[0]*r1[1] - r0[1]*r1[0]
            };
            float len = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);

            if (len < eps) {
                // Try row 0 × row 2
                v = {r0[1]*r2[2] - r0[2]*r2[1],
                     r0[2]*r2[0] - r0[0]*r2[2],
                     r0[0]*r2[1] - r0[1]*r2[0]};
                len = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
            }
            if (len < eps) {
                // Try row 1 × row 2
                v = {r1[1]*r2[2] - r1[2]*r2[1],
                     r1[2]*r2[0] - r1[0]*r2[2],
                     r1[0]*r2[1] - r1[1]*r2[0]};
                len = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
            }
            if (len > eps) {
                return {v[0]/len, v[1]/len, v[2]/len};
            }
            // Fallback for degenerate cases
            return {1.0f, 0.0f, 0.0f};
        };

        result.eigenvectors[0] = computeEigenvector(result.eigenvalues[0]);
        result.eigenvectors[1] = computeEigenvector(result.eigenvalues[1]);

        // Third eigenvector from cross product (guaranteed orthogonal for symmetric matrix)
        const auto& v0 = result.eigenvectors[0];
        const auto& v1 = result.eigenvectors[1];
        result.eigenvectors[2] = {
            v0[1]*v1[2] - v0[2]*v1[1],
            v0[2]*v1[0] - v0[0]*v1[2],
            v0[0]*v1[1] - v0[1]*v1[0]
        };
        float len2 = std::sqrt(result.eigenvectors[2][0]*result.eigenvectors[2][0] +
                               result.eigenvectors[2][1]*result.eigenvectors[2][1] +
                               result.eigenvectors[2][2]*result.eigenvectors[2][2]);
        if (len2 > eps) {
            result.eigenvectors[2][0] /= len2;
            result.eigenvectors[2][1] /= len2;
            result.eigenvectors[2][2] /= len2;
        }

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
