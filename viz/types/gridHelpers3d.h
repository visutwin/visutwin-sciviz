//
// Shared vector math utilities for grid types and sampling algorithms.
//
// Consolidates common operations (dot, cross, lerp, etc.) that were previously
// duplicated as private helpers in VectorField3D, TubeMeshGenerator, and
// IntegralLineTracer3D.  All functions operate on vis::Vec3f (std::array<float,3>).
//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <type_traits>

#include "vectorTypes.h"

namespace vis::vecmath
{
    // ── Vector arithmetic ────────────────────────────────────────────────

    [[nodiscard]] inline Vec3f sub(const Vec3f& a, const Vec3f& b)
    {
        return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    }

    [[nodiscard]] inline Vec3f add(const Vec3f& a, const Vec3f& b)
    {
        return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
    }

    [[nodiscard]] inline Vec3f scale(const Vec3f& v, const float s)
    {
        return {v[0] * s, v[1] * s, v[2] * s};
    }

    [[nodiscard]] inline float dot(const Vec3f& a, const Vec3f& b)
    {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    [[nodiscard]] inline Vec3f cross(const Vec3f& a, const Vec3f& b)
    {
        return {
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        };
    }

    [[nodiscard]] inline float length(const Vec3f& v)
    {
        return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }

    [[nodiscard]] inline Vec3f normalize(const Vec3f& v)
    {
        const float l = length(v);
        if (l < 1.0e-10f) {
            return {0.0f, 0.0f, 0.0f};
        }
        return scale(v, 1.0f / l);
    }

    // ── Interpolation ────────────────────────────────────────────────────

    [[nodiscard]] inline float lerp(const float a, const float b, const float t)
    {
        return a + (b - a) * t;
    }

    [[nodiscard]] inline Vec3f lerpVec(const Vec3f& a, const Vec3f& b, const float t)
    {
        return {lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)};
    }

    /// lerp for a Vec3f, so code over a field's value type calls one name.
    [[nodiscard]] inline Vec3f lerp(const Vec3f& a, const Vec3f& b, const float t) { return lerpVec(a, b, t); }

    // ── A field value, float or Vec3f, for code written once over both ──

    template <class Value>
    [[nodiscard]] Value zeroValue()
    {
        if constexpr (std::is_same_v<Value, float>) {
            return 0.0f;
        } else {
            return Value{0.0f, 0.0f, 0.0f};
        }
    }

    /// acc += w * v
    inline void addWeighted(float& acc, const float w, const float v) { acc += w * v; }
    inline void addWeighted(Vec3f& acc, const float w, const Vec3f& v)
    {
        acc[0] += w * v[0];
        acc[1] += w * v[1];
        acc[2] += w * v[2];
    }

    // ── 3x3 matrix (row-major) ──────────────────────────────────────────
    // Used for Jacobian computation in curvilinear and hexahedral grids.
    //   m[0] m[1] m[2]
    //   m[3] m[4] m[5]
    //   m[6] m[7] m[8]

    struct Mat3f
    {
        float m[9]{};
    };

    [[nodiscard]] inline float determinant3x3(const Mat3f& M)
    {
        return M.m[0] * (M.m[4] * M.m[8] - M.m[5] * M.m[7])
             - M.m[1] * (M.m[3] * M.m[8] - M.m[5] * M.m[6])
             + M.m[2] * (M.m[3] * M.m[7] - M.m[4] * M.m[6]);
    }

    /// Solve a 3x3 linear system J * x = rhs via Cramer's rule.
    /// Returns zero vector if the system is singular: its determinant tiny next to the product
    /// of its columns' lengths, which scales with the matrix, so a Jacobian of a small cell (a
    /// determinant of 1e-12 for 1e-4-sized edges) is not mistaken for a singular one.
    [[nodiscard]] inline Vec3f solve3x3(const Mat3f& J, const Vec3f& rhs)
    {
        const float det = determinant3x3(J);
        auto column = [&J](const int c) {
            return std::sqrt(J.m[c] * J.m[c] + J.m[3 + c] * J.m[3 + c] + J.m[6 + c] * J.m[6 + c]);
        };
        const float scale = column(0) * column(1) * column(2);
        if (!(std::abs(det) > 1.0e-7f * scale) || scale == 0.0f) {
            return {0.0f, 0.0f, 0.0f};
        }

        const float invDet = 1.0f / det;

        // Cramer's rule: replace column i with rhs, compute determinant
        const float x = invDet * (
            rhs[0] * (J.m[4] * J.m[8] - J.m[5] * J.m[7]) -
            J.m[1] * (rhs[1] * J.m[8] - J.m[5] * rhs[2]) +
            J.m[2] * (rhs[1] * J.m[7] - J.m[4] * rhs[2]));

        const float y = invDet * (
            J.m[0] * (rhs[1] * J.m[8] - J.m[5] * rhs[2]) -
            rhs[0] * (J.m[3] * J.m[8] - J.m[5] * J.m[6]) +
            J.m[2] * (J.m[3] * rhs[2] - rhs[1] * J.m[6]));

        const float z = invDet * (
            J.m[0] * (J.m[4] * rhs[2] - rhs[1] * J.m[7]) -
            J.m[1] * (J.m[3] * rhs[2] - rhs[1] * J.m[6]) +
            rhs[0] * (J.m[3] * J.m[7] - J.m[4] * J.m[6]));

        return {x, y, z};
    }

    // ── Symmetric 3x3 eigendecomposition ────────────────────────────────

    /// Eigenvalues (descending) and orthonormal eigenvectors of a symmetric 3x3 matrix.
    struct SymmetricEigen
    {
        std::array<float, 3> values{0.0f, 0.0f, 0.0f};
        std::array<Vec3f, 3> vectors{Vec3f{1, 0, 0}, Vec3f{0, 1, 0}, Vec3f{0, 0, 1}};
    };

    /// The eigendecomposition of [[a00 a01 a02] [a01 a11 a12] [a02 a12 a22]]. Eigenvalues by the
    /// trigonometric method in double precision, exact for repeated ones (an isotropic or a
    /// uniaxial tensor, the common cases). The eigenvector of the most separated eigenvalue comes
    /// from the largest cross product of two rows of A - lambda I; the other two from the 2x2
    /// problem in the plane orthogonal to it, which stays well defined when they are equal.
    [[nodiscard]] inline SymmetricEigen symmetricEigen(const float a00, const float a11, const float a22,
        const float a01, const float a02, const float a12)
    {
        SymmetricEigen out;
        const double p1 = double(a01) * a01 + double(a02) * a02 + double(a12) * a12;
        const double q = (double(a00) + a11 + a22) / 3.0;
        const double p2 = (a00 - q) * (a00 - q) + (a11 - q) * (a11 - q) + (a22 - q) * (a22 - q) + 2.0 * p1;
        const double scaleNorm = std::abs(a00) + std::abs(a11) + std::abs(a22) + std::sqrt(p1);
        if (p2 <= 1e-24 * scaleNorm * scaleNorm + 1e-300) {
            out.values = {float(q), float(q), float(q)};   // a multiple of the identity: any basis
            return out;
        }
        const double p = std::sqrt(p2 / 6.0);
        // B = (A - qI) / p; r = det(B) / 2 in [-1, 1].
        const double b00 = (a00 - q) / p, b11 = (a11 - q) / p, b22 = (a22 - q) / p;
        const double b01 = a01 / p, b02 = a02 / p, b12 = a12 / p;
        const double det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
        const double r = std::clamp(det / 2.0, -1.0, 1.0);
        const double phi = std::acos(r) / 3.0;
        constexpr double third = 2.0943951023931957;   // 2 pi / 3
        const double l0 = q + 2.0 * p * std::cos(phi);              // largest
        const double l2 = q + 2.0 * p * std::cos(phi + third);      // smallest
        const double l1 = 3.0 * q - l0 - l2;
        out.values = {float(l0), float(l1), float(l2)};

        // The eigenvector of `lambda`: the largest cross product of two rows of A - lambda I. In
        // double, of the matrix scaled by p (its spread), so the products stay near 1 whatever
        // its size: in float, unscaled, a tensor of entries near 1e-6 (a strain rate in SI units)
        // gave products near 1e-12, under normalize()'s threshold, and zero eigenvectors.
        auto eigenvector = [&](const double lambda) {
            using D3 = std::array<double, 3>;
            const D3 r0{(a00 - lambda) / p, a01 / p, a02 / p}, r1{a01 / p, (a11 - lambda) / p, a12 / p},
                r2{a02 / p, a12 / p, (a22 - lambda) / p};
            auto crossD = [](const D3& a, const D3& b) {
                return D3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
            };
            auto norm2 = [](const D3& a) { return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]; };
            D3 best = crossD(r0, r1);
            for (const D3& c : {crossD(r0, r2), crossD(r1, r2)}) {
                if (norm2(c) > norm2(best)) best = c;
            }
            const double length = std::sqrt(norm2(best));
            if (!(length > 0.0)) return Vec3f{1, 0, 0};   // not reached: A is no multiple of I here
            return Vec3f{float(best[0] / length), float(best[1] / length), float(best[2] / length)};
        };
        // Isolate the eigenvalue farthest from the other two, then solve the 2x2 rest.
        const bool topIsolated = (l0 - l1) >= (l1 - l2);
        const Vec3f v = eigenvector(topIsolated ? l0 : l2);
        const Vec3f helper = std::abs(v[0]) < 0.9f ? Vec3f{1, 0, 0} : Vec3f{0, 1, 0};
        const Vec3f u = normalize(cross(v, helper));
        const Vec3f w = cross(v, u);
        auto apply = [&](const Vec3f& x) {
            return Vec3f{a00 * x[0] + a01 * x[1] + a02 * x[2], a01 * x[0] + a11 * x[1] + a12 * x[2],
                a02 * x[0] + a12 * x[1] + a22 * x[2]};
        };
        const double m00 = dot(u, apply(u)), m11 = dot(w, apply(w)), m01 = dot(u, apply(w));
        // The 2x2 [[m00 m01] [m01 m11]]: its larger eigenvector at angle theta in (u, w).
        const double theta = 0.5 * std::atan2(2.0 * m01, m00 - m11);
        const Vec3f e1 = add(scale(u, float(std::cos(theta))), scale(w, float(std::sin(theta))));
        const Vec3f e2 = cross(v, e1);
        if (topIsolated) {
            out.vectors = {v, e1, e2};
        } else {
            out.vectors = {e1, e2, v};
        }
        return out;
    }

}  // namespace vis::vecmath
