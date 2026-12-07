// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// vecmath::symmetricEigen against Eigen's SelfAdjointEigenSolver (double) as an oracle. Eigen is
// test-only. Eigenvalues are compared relative to the largest |eigenvalue|; eigenvectors as
// subspaces, since only the span is defined within a cluster of near-equal eigenvalues.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>

#include <Eigen/Dense>

#include "support/check.h"
#include "viz/types/gridHelpers3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    struct Sym
    {
        double a00, a11, a22, a01, a02, a12;
    };

    Eigen::Matrix3d matrix(const Sym& s)
    {
        Eigen::Matrix3d m;
        m << s.a00, s.a01, s.a02, s.a01, s.a11, s.a12, s.a02, s.a12, s.a22;
        return m;
    }

    /// Q diag(l) Q^T for a rotation Q from three angles: a matrix with chosen eigenvalues.
    Sym withEigenvalues(const std::array<double, 3>& l, const double ax, const double ay, const double az)
    {
        const Eigen::Matrix3d Q = (Eigen::AngleAxisd(ax, Eigen::Vector3d::UnitX()) *
                                   Eigen::AngleAxisd(ay, Eigen::Vector3d::UnitY()) *
                                   Eigen::AngleAxisd(az, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        const Eigen::Matrix3d A = Q * Eigen::Vector3d(l[0], l[1], l[2]).asDiagonal() * Q.transpose();
        return {A(0, 0), A(1, 1), A(2, 2), A(0, 1), A(0, 2), A(1, 2)};
    }

    /// The worst error of one decomposition, relative to the matrix's scale.
    struct Errors
    {
        double value = 0, subspace = 0, residual = 0, orthonormality = 0;
    };

    Errors compare(const Sym& s)
    {
        const float f[6] = {float(s.a00), float(s.a11), float(s.a22), float(s.a01), float(s.a02), float(s.a12)};
        const auto ours = vecmath::symmetricEigen(f[0], f[1], f[2], f[3], f[4], f[5]);
        const Eigen::Matrix3d A = matrix({f[0], f[1], f[2], f[3], f[4], f[5]});
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(A);
        // Eigen: ascending; ours: descending.
        std::array<double, 3> theirs{solver.eigenvalues()[2], solver.eigenvalues()[1], solver.eigenvalues()[0]};
        std::array<Eigen::Vector3d, 3> theirVectors{solver.eigenvectors().col(2), solver.eigenvectors().col(1),
            solver.eigenvectors().col(0)};
        const double scale = std::max({std::abs(theirs[0]), std::abs(theirs[2]), 1e-30});

        Errors e;
        for (int k = 0; k < 3; ++k) {
            e.value = std::max(e.value, std::abs(ours.values[k] - theirs[k]) / scale);
        }
        // Project each of our vectors onto the span of Eigen's vectors in its eigenvalue group.
        const double cluster = 1e-3 * scale;
        for (int k = 0; k < 3; ++k) {
            const Eigen::Vector3d v(ours.vectors[k][0], ours.vectors[k][1], ours.vectors[k][2]);
            Eigen::Vector3d inSpan = Eigen::Vector3d::Zero();
            for (int j = 0; j < 3; ++j) {
                if (std::abs(theirs[j] - theirs[k]) <= cluster) inSpan += theirVectors[j] * theirVectors[j].dot(v);
            }
            e.subspace = std::max(e.subspace, (v - inSpan).norm());
            e.residual = std::max(e.residual, (A * v - ours.values[k] * v).norm() / scale);
            for (int j = 0; j < 3; ++j) {
                const Eigen::Vector3d w(ours.vectors[j][0], ours.vectors[j][1], ours.vectors[j][2]);
                e.orthonormality = std::max(e.orthonormality, std::abs(v.dot(w) - (j == k ? 1.0 : 0.0)));
            }
        }
        return e;
    }

    struct Worst
    {
        Errors e;
        Sym at{};
        double badness = 0;   // the worst error over its tolerance, of the case kept in `at`
        void take(const Errors& x, const Sym& s)
        {
            const double b = std::max({x.value / 2e-6, x.residual / 2e-5, x.orthonormality / 2e-5, x.subspace / 2e-3});
            if (b > badness) {
                badness = b;
                at = s;
            }
            e.value = std::max(e.value, x.value);
            e.subspace = std::max(e.subspace, x.subspace);
            e.residual = std::max(e.residual, x.residual);
            e.orthonormality = std::max(e.orthonormality, x.orthonormality);
        }
    };

    bool within(const Worst& w, const std::string& what)
    {
        // Float precision: a few ulps of scale for values and residuals; 1e-3 for separated eigenvectors.
        const bool ok = w.e.value < 2e-6 && w.e.residual < 2e-5 && w.e.orthonormality < 2e-5 && w.e.subspace < 2e-3;
        if (!ok) {
            std::cout << "    worst: value " << w.e.value << ", subspace " << w.e.subspace << ", residual " << w.e.residual
                      << ", orthonormality " << w.e.orthonormality << " at (" << w.at.a00 << ", " << w.at.a11 << ", "
                      << w.at.a22 << ", " << w.at.a01 << ", " << w.at.a02 << ", " << w.at.a12 << ")\n";
        }
        return check(ok, what);
    }
}

int main()
{
    std::cout << std::unitbuf;
    std::mt19937_64 rng(20261113);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::uniform_real_distribution<double> angle(0.0, 6.283185307179586);

    std::cout << "symmetricEigen against Eigen's SelfAdjointEigenSolver\n";
    {
        Worst w;
        for (int i = 0; i < 20000; ++i) {
            const Sym s{u(rng), u(rng), u(rng), u(rng), u(rng), u(rng)};
            w.take(compare(s), s);
        }
        within(w, "20000 random symmetric matrices, entries in [-1, 1]");
    }
    {
        Worst w;
        for (int i = 0; i < 5000; ++i) {
            const double l = u(rng);
            {
                const Sym s = withEigenvalues({l, l, u(rng)}, angle(rng), angle(rng), angle(rng));
                w.take(compare(s), s);
            }
            w.take(compare(withEigenvalues({u(rng), l, l}, angle(rng), angle(rng), angle(rng))), {});
        }
        within(w, "10000 with a repeated pair, in random orientations (the uniaxial case)");
    }
    {
        Worst w;
        for (int i = 0; i < 5000; ++i) {
            const double l = u(rng);
            w.take(compare(withEigenvalues({l, l + 1e-5 * u(rng), u(rng)}, angle(rng), angle(rng), angle(rng))), {});
        }
        within(w, "5000 with a nearly repeated pair (1e-5 apart): the plane they span is right");
    }
    {
        Worst w;
        for (int i = 0; i < 2000; ++i) {
            const double l = u(rng);
            w.take(compare(withEigenvalues({l, l, l}, angle(rng), angle(rng), angle(rng))), {});
        }
        within(w, "2000 isotropic (three equal): any orthonormal basis");
    }
    {
        Worst w;
        for (const double scale : {1e-6, 1e-3, 1e3, 1e6}) {
            for (int i = 0; i < 2000; ++i) {
                const Sym s{scale * u(rng), scale * u(rng), scale * u(rng), scale * u(rng), scale * u(rng), scale * u(rng)};
                w.take(compare(s), s);
            }
        }
        within(w, "8000 scaled from 1e-6 to 1e6: errors relative to the scale");
    }
    {
        Worst w;
        for (int i = 0; i < 2000; ++i) {
            w.take(compare(withEigenvalues({u(rng), u(rng), 0.0}, angle(rng), angle(rng), angle(rng))), {});
            w.take(compare(withEigenvalues({-std::abs(u(rng)) - 0.1, -std::abs(u(rng)) - 0.1, -std::abs(u(rng)) - 0.1},
                               angle(rng), angle(rng), angle(rng))),
                {});
        }
        for (const auto& d : {std::array<double, 3>{3, 1, 2}, {1, 3, 2}, {2, 2, 5}, {0, 0, 0}, {-1, 0, 1}}) {
            const Sym s{d[0], d[1], d[2], 0, 0, 0};
            w.take(compare(s), s);
        }
        within(w, "singular, negative definite, and diagonal in every order (and the zero matrix)");
    }
    return finish("eigen-cross-check");
}
