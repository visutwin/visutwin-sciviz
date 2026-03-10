//
// Shared vector math utilities for grid types and sampling algorithms.
//
// Consolidates common operations (dot, cross, lerp, etc.) that were previously
// duplicated as private helpers in VectorField3D, TubeMeshGenerator, and
// IntegralLineTracer3D.  All functions operate on vis::Vec3f (std::array<float,3>).
//

#pragma once

#include <cmath>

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
    /// Returns zero vector if the system is singular.
    [[nodiscard]] inline Vec3f solve3x3(const Mat3f& J, const Vec3f& rhs)
    {
        const float det = determinant3x3(J);
        if (std::abs(det) < 1.0e-12f) {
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

}  // namespace vis::vecmath
