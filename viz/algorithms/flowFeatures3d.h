// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Flow features of a vector field on a uniform grid (VectorField3D):
//
//   - vortex criteria, as scalar volumes an isosurface shows:
//       Q       = 1/2 (|Omega|^2 - |S|^2), positive where rotation dominates strain (Hunt et al.);
//       lambda2 = the middle eigenvalue of S^2 + Omega^2, negative in a vortex core (Jeong &
//                 Hussain). S and Omega are the symmetric and antisymmetric parts of the
//                 velocity gradient J, by central differences (one-sided at the boundary).
//   - critical points, where the velocity vanishes: found in each cell by Newton iteration on
//     its trilinear interpolant, and classified by the eigenvalues of the Jacobian there
//     (source, sink, saddle, and their spiralling forms).
//
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "parallel.h"
#include "../types/gridHelpers3d.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace vis
{
    /// The velocity gradient J[i][j] = d u_i / d x_j, row-major.
    using VelocityGradient = std::array<float, 9>;

    enum class CriticalPointType : uint8_t
    {
        Source,          ///< Repelling in every direction.
        Sink,            ///< Attracting in every direction.
        Saddle,          ///< Attracting in some directions, repelling in others.
        SpiralSource,    ///< A source with a rotating (complex) pair.
        SpiralSink,      ///< A sink with a rotating pair.
        SpiralSaddle,    ///< A saddle with a rotating pair.
        Degenerate       ///< An eigenvalue with a vanishing real part.
    };

    struct CriticalPoint
    {
        Vec3f position{0, 0, 0};
        CriticalPointType type = CriticalPointType::Degenerate;
        /// The real parts of the Jacobian's eigenvalues, ascending.
        std::array<float, 3> realParts{0, 0, 0};
        VelocityGradient jacobian{};
    };

    class FlowFeatures3D
    {
    public:
        /// J at a grid node: central differences inside, one-sided at the boundary.
        [[nodiscard]] static VelocityGradient gradientAt(const VectorField3D& f, const int x, const int y, const int z)
        {
            VelocityGradient J{};
            const int n[3] = {f.dims[0], f.dims[1], f.dims[2]};
            const float h[3] = {f.domain.extentX() / float(std::max(n[0] - 1, 1)), f.domain.extentY() / float(std::max(n[1] - 1, 1)),
                f.domain.extentZ() / float(std::max(n[2] - 1, 1))};
            const int at[3] = {x, y, z};
            for (int axis = 0; axis < 3; ++axis) {
                if (n[axis] < 2) {
                    continue;
                }
                int lo[3] = {x, y, z}, hi[3] = {x, y, z};
                lo[axis] = std::max(at[axis] - 1, 0);
                hi[axis] = std::min(at[axis] + 1, n[axis] - 1);
                const Vec3f& a = f.at(lo[0], lo[1], lo[2]);
                const Vec3f& b = f.at(hi[0], hi[1], hi[2]);
                const float span = float(hi[axis] - lo[axis]) * h[axis];
                for (int i = 0; i < 3; ++i) {
                    J[i * 3 + axis] = (b[i] - a[i]) / span;
                }
            }
            return J;
        }

        /// Q = 1/2 (|Omega|^2 - |S|^2).
        [[nodiscard]] static float qOf(const VelocityGradient& J)
        {
            float s2 = 0.0f, w2 = 0.0f;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const float s = 0.5f * (J[i * 3 + j] + J[j * 3 + i]);
                    const float w = 0.5f * (J[i * 3 + j] - J[j * 3 + i]);
                    s2 += s * s;
                    w2 += w * w;
                }
            }
            return 0.5f * (w2 - s2);
        }

        /// lambda2: the middle eigenvalue of S^2 + Omega^2.
        [[nodiscard]] static float lambda2Of(const VelocityGradient& J)
        {
            float S[9], W[9], M[9];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    S[i * 3 + j] = 0.5f * (J[i * 3 + j] + J[j * 3 + i]);
                    W[i * 3 + j] = 0.5f * (J[i * 3 + j] - J[j * 3 + i]);
                }
            }
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    float m = 0.0f;
                    for (int k = 0; k < 3; ++k) {
                        m += S[i * 3 + k] * S[k * 3 + j] + W[i * 3 + k] * W[k * 3 + j];
                    }
                    M[i * 3 + j] = m;
                }
            }
            return vecmath::symmetricEigen(M[0], M[4], M[8], M[1], M[2], M[5]).values[1];
        }

        /// The Q criterion on the field's grid.
        [[nodiscard]] static Volume3D qCriterion(const VectorField3D& field) { return criterion(field, qOf); }

        /// The lambda2 criterion on the field's grid.
        [[nodiscard]] static Volume3D lambda2(const VectorField3D& field) { return criterion(field, lambda2Of); }

        /// Every point where the field vanishes, one per cell that holds one (a point on a shared
        /// face is reported once).
        [[nodiscard]] static std::vector<CriticalPoint> criticalPoints(const VectorField3D& field)
        {
            std::vector<CriticalPoint> points;
            if (!field.valid() || field.dims[0] < 2 || field.dims[1] < 2 || field.dims[2] < 2) {
                return points;
            }
            const int nx = field.dims[0] - 1, ny = field.dims[1] - 1, nz = field.dims[2] - 1;
            const Vec3f h{field.domain.extentX() / float(nx), field.domain.extentY() / float(ny), field.domain.extentZ() / float(nz)};
            const unsigned chunks = parallelThreads(size_t(nz));
            std::vector<std::vector<CriticalPoint>> parts(chunks);
            parallelChunks(size_t(nz), chunks, [&](const unsigned chunk, const size_t zBegin, const size_t zEnd) {
                for (int z = int(zBegin); z < int(zEnd); ++z) {
                    for (int y = 0; y < ny; ++y) {
                        for (int x = 0; x < nx; ++x) {
                            CriticalPoint cp;
                            if (findInCell(field, x, y, z, h, cp)) {
                                parts[chunk].push_back(cp);
                            }
                        }
                    }
                }
            });
            // The same zero found from two cells that share a face: keep the first.
            const float merge = 1e-3f * std::min({h[0], h[1], h[2]});
            for (auto& part : parts) {
                for (const auto& cp : part) {
                    const bool seen = std::any_of(points.begin(), points.end(), [&](const CriticalPoint& q) {
                        return vecmath::length(vecmath::sub(q.position, cp.position)) < merge;
                    });
                    if (!seen) {
                        points.push_back(cp);
                    }
                }
            }
            return points;
        }

        /// The type of a critical point with Jacobian J.
        [[nodiscard]] static CriticalPointType classify(const VelocityGradient& J, std::array<float, 3>* realParts = nullptr)
        {
            // Characteristic polynomial lambda^3 - t lambda^2 + c lambda - d.
            const double t = double(J[0]) + J[4] + J[8];
            const double c = double(J[0]) * J[4] - double(J[1]) * J[3] + double(J[0]) * J[8] - double(J[2]) * J[6] +
                             double(J[4]) * J[8] - double(J[5]) * J[7];
            const double d = J[0] * (double(J[4]) * J[8] - double(J[5]) * J[7]) - J[1] * (double(J[3]) * J[8] - double(J[5]) * J[6]) +
                             J[2] * (double(J[3]) * J[7] - double(J[4]) * J[6]);
            // Depressed: lambda = mu + t/3, mu^3 + P mu + Q = 0.
            const double P = c - t * t / 3.0;
            const double Q = -2.0 * t * t * t / 27.0 + t * c / 3.0 - d;
            const double disc = Q * Q / 4.0 + P * P * P / 27.0;
            std::array<double, 3> re{};
            bool complexPair = false;
            if (disc > 1e-14 * (std::abs(Q * Q) + std::abs(P * P * P) + 1e-30)) {
                // One real root, a complex pair with real part -root/2 (in mu).
                const double s = std::sqrt(disc);
                const double mu = std::cbrt(-Q / 2.0 + s) + std::cbrt(-Q / 2.0 - s);
                re = {mu + t / 3.0, -mu / 2.0 + t / 3.0, -mu / 2.0 + t / 3.0};
                complexPair = true;
            } else {
                const double r = std::sqrt(std::max(-P / 3.0, 0.0));
                // cos(3 phi) = (3Q / 2P) sqrt(-3 / P), with sqrt(-3 / P) = 1 / r.
                const double arg = r > 0 ? std::clamp(3.0 * Q / (2.0 * P * r), -1.0, 1.0) : 0.0;
                const double phi = std::acos(arg) / 3.0;
                for (int k = 0; k < 3; ++k) {
                    re[k] = 2.0 * r * std::cos(phi - 2.0943951023931957 * k) + t / 3.0;
                }
            }
            std::sort(re.begin(), re.end());
            if (realParts) {
                *realParts = {float(re[0]), float(re[1]), float(re[2])};
            }
            const double scale = std::max({std::abs(re[0]), std::abs(re[2]), 1e-30});
            const auto sign = [&](const double v) { return std::abs(v) <= 1e-6 * scale ? 0 : (v > 0 ? 1 : -1); };
            const int s0 = sign(re[0]), s1 = sign(re[1]), s2 = sign(re[2]);
            if (s0 == 0 || s1 == 0 || s2 == 0) {
                return CriticalPointType::Degenerate;
            }
            const bool allPositive = s0 > 0, allNegative = s2 < 0;
            if (allPositive) return complexPair ? CriticalPointType::SpiralSource : CriticalPointType::Source;
            if (allNegative) return complexPair ? CriticalPointType::SpiralSink : CriticalPointType::Sink;
            return complexPair ? CriticalPointType::SpiralSaddle : CriticalPointType::Saddle;
        }

    private:
        template <class Of>
        static Volume3D criterion(const VectorField3D& field, Of&& of)
        {
            Volume3D out;
            if (!field.valid()) {
                return out;
            }
            out.domain = field.domain;
            out.resize(field.dims);
            for (int a = 0; a < 3; ++a) {
                out.spacing[a] = (field.domain.max[a] - field.domain.min[a]) / float(std::max(field.dims[a] - 1, 1));
            }
            const int nx = field.dims[0], ny = field.dims[1];
            parallelFor(size_t(field.dims[2]), [&](const size_t z) {
                for (int y = 0; y < ny; ++y) {
                    for (int x = 0; x < nx; ++x) {
                        out.at(x, y, int(z)) = of(gradientAt(field, x, y, int(z)));
                    }
                }
            });
            out.touch();
            return out;
        }

        /// Newton on the cell's trilinear interpolant, from its centre; true for a zero inside.
        static bool findInCell(const VectorField3D& f, const int x, const int y, const int z, const Vec3f& h, CriticalPoint& out)
        {
            Vec3f c[8];
            for (int k = 0; k < 8; ++k) {
                c[k] = f.at(x + (k & 1), y + ((k >> 1) & 1), z + (k >> 2));
            }
            // No zero where a component keeps one sign over all eight corners.
            for (int i = 0; i < 3; ++i) {
                bool positive = true, negative = true;
                for (const auto& v : c) {
                    positive = positive && v[i] > 0.0f;
                    negative = negative && v[i] < 0.0f;
                }
                if (positive || negative) {
                    return false;
                }
            }
            auto value = [&](const float u, const float v, const float w, VelocityGradient* J) {
                Vec3f r{0, 0, 0};
                if (J) J->fill(0.0f);
                for (int k = 0; k < 8; ++k) {
                    const float bx = k & 1 ? u : 1 - u, by = (k >> 1) & 1 ? v : 1 - v, bz = k >> 2 ? w : 1 - w;
                    const float dx = (k & 1 ? 1.0f : -1.0f) * by * bz, dy = ((k >> 1) & 1 ? 1.0f : -1.0f) * bx * bz,
                                dz = (k >> 2 ? 1.0f : -1.0f) * bx * by;
                    for (int i = 0; i < 3; ++i) {
                        r[i] += bx * by * bz * c[k][i];
                        if (J) {
                            (*J)[i * 3 + 0] += dx * c[k][i];
                            (*J)[i * 3 + 1] += dy * c[k][i];
                            (*J)[i * 3 + 2] += dz * c[k][i];
                        }
                    }
                }
                return r;
            };
            float u = 0.5f, v = 0.5f, w = 0.5f;
            for (int iter = 0; iter < 20; ++iter) {
                VelocityGradient Jp;   // d value / d (u, v, w)
                const Vec3f r = value(u, v, w, &Jp);
                vecmath::Mat3f M;
                for (int i = 0; i < 9; ++i) M.m[i] = Jp[i];
                const Vec3f delta = vecmath::solve3x3(M, r);
                if (delta[0] == 0.0f && delta[1] == 0.0f && delta[2] == 0.0f) {
                    break;
                }
                u -= delta[0];
                v -= delta[1];
                w -= delta[2];
                if (std::abs(u - 0.5f) > 2.0f || std::abs(v - 0.5f) > 2.0f || std::abs(w - 0.5f) > 2.0f) {
                    return false;   // left for good
                }
                if (std::max({std::abs(delta[0]), std::abs(delta[1]), std::abs(delta[2])}) < 1e-6f) {
                    break;
                }
            }
            constexpr float slack = 1e-4f;
            if (u < -slack || u > 1 + slack || v < -slack || v > 1 + slack || w < -slack || w > 1 + slack) {
                return false;
            }
            VelocityGradient Jp;
            const Vec3f r = value(u, v, w, &Jp);
            float scale = 0.0f;
            for (const auto& corner : c) scale = std::max(scale, vecmath::length(corner));
            if (vecmath::length(r) > 1e-4f * std::max(scale, 1e-30f)) {
                return false;
            }
            out.position = {f.domain.min[0] + (float(x) + u) * h[0], f.domain.min[1] + (float(y) + v) * h[1],
                f.domain.min[2] + (float(z) + w) * h[2]};
            // To world derivatives: d/dx = d/du / h.
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    out.jacobian[i * 3 + j] = Jp[i * 3 + j] / h[j];
                }
            }
            out.type = classify(out.jacobian, &out.realParts);
            return true;
        }
    };
}
