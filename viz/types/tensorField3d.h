// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// 3D symmetric tensor field on a structured grid, stored per voxel in Voigt order
// {Sxx, Syy, Szz, Sxy, Sxz, Syz}, with eigendecomposition for tensor glyphs.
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

/// Symmetric 3x3 tensor in Voigt order {Sxx, Syy, Szz, Sxy, Sxz, Syz}.
using Vec6f = std::array<float, 6>;

struct TensorEigen
{
    std::array<float, 3> eigenvalues{0.0f, 0.0f, 0.0f};  ///< Sorted: λ1 ≥ λ2 ≥ λ3.
    std::array<Vec3f, 3> eigenvectors{                      ///< Corresponding unit vectors.
        Vec3f{1.0f, 0.0f, 0.0f},
        Vec3f{0.0f, 1.0f, 0.0f},
        Vec3f{0.0f, 0.0f, 1.0f}
    };
};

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

    inline float trace(const Vec6f& t) { return t[0] + t[1] + t[2]; }

    /// Von Mises equivalent stress.
    inline float vonMises(const Vec6f& t)
    {
        const float sxx = t[0], syy = t[1], szz = t[2];
        const float sxy = t[3], sxz = t[4], syz = t[5];
        return std::sqrt(0.5f * ((sxx-syy)*(sxx-syy) + (syy-szz)*(syy-szz) +
                                 (szz-sxx)*(szz-sxx)) + 3.0f*(sxy*sxy + sxz*sxz + syz*syz));
    }

    inline float frobeniusNorm(const Vec6f& t)
    {
        return std::sqrt(t[0]*t[0] + t[1]*t[1] + t[2]*t[2] +
                         2.0f*(t[3]*t[3] + t[4]*t[4] + t[5]*t[5]));
    }

    /// Eigenvalues sorted descending, with orthonormal eigenvectors.
    inline TensorEigen eigendecompose(const Vec6f& t)
    {
        // Shared robust solver: exact for repeated eigenvalues (isotropic, uniaxial tensors).
        const auto e = vecmath::symmetricEigen(t[0], t[1], t[2], t[3], t[4], t[5]);
        TensorEigen result;
        result.eigenvalues = e.values;
        result.eigenvectors = e.vectors;
        return result;
    }

} // namespace tensor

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

        // Clamped in float: the cast is UB for NaN or out-of-range values.
        const auto nearest = [](const float unit, const int n) {
            const float g = std::round(unit * static_cast<float>(n - 1));
            return g > 0.0f ? static_cast<int>(std::min(g, static_cast<float>(n - 1))) : 0;
        };
        const int ix = nearest(u, dims[0]), iy = nearest(v, dims[1]), iz = nearest(w, dims[2]);

        return values[index(ix, iy, iz)];
    }

    /// Sample tensor at a world-space position (trilinear interpolation per component).
    [[nodiscard]] Vec6f sampleTrilinear(const Vec3f& worldPos) const
    {
        if (!valid()) return {};

        // Grid coordinate; a 1-sample axis has only 0.
        const auto grid = [](const float world, const float lo, const float extent, const int n) {
            return n > 1 ? (world - lo) / extent * static_cast<float>(n - 1) : 0.0f;
        };
        const float u = grid(worldPos[0], domain.min[0], domain.extentX(), dims[0]);
        const float v = grid(worldPos[1], domain.min[1], domain.extentY(), dims[1]);
        const float w = grid(worldPos[2], domain.min[2], domain.extentZ(), dims[2]);

        // A NaN position or a zero extent has no cell.
        if (!std::isfinite(u) || !std::isfinite(v) || !std::isfinite(w)) return {};

        // The lower corner, clamped in float (the cast is UB out of int range); 0 on a 1-sample axis.
        const auto cell = [](const float g, const int n) {
            return static_cast<int>(std::clamp(std::floor(g), 0.0f, static_cast<float>(std::max(n - 2, 0))));
        };
        const int x0 = cell(u, dims[0]), y0 = cell(v, dims[1]), z0 = cell(w, dims[2]);
        const int x1 = std::min(x0 + 1, dims[0] - 1);
        const int y1 = std::min(y0 + 1, dims[1] - 1);
        const int z1 = std::min(z0 + 1, dims[2] - 1);

        const float fx = u - static_cast<float>(x0);
        const float fy = v - static_cast<float>(y0);
        const float fz = w - static_cast<float>(z0);

        const auto lerp6 = [](const Vec6f& a, const Vec6f& b, float t) -> Vec6f {
            return {a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t,
                    a[3]+(b[3]-a[3])*t, a[4]+(b[4]-a[4])*t, a[5]+(b[5]-a[5])*t};
        };

        const auto& c000 = values[index(x0, y0, z0)];
        const auto& c100 = values[index(x1, y0, z0)];
        const auto& c010 = values[index(x0, y1, z0)];
        const auto& c110 = values[index(x1, y1, z0)];
        const auto& c001 = values[index(x0, y0, z1)];
        const auto& c101 = values[index(x1, y0, z1)];
        const auto& c011 = values[index(x0, y1, z1)];
        const auto& c111 = values[index(x1, y1, z1)];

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

/// Synthetic stress field for tests: axial tension + torsion around Y.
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
