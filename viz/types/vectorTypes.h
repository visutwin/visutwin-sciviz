// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace vis
{
    using Vec2f = std::array<float, 2>;
    using Vec3f = std::array<float, 3>;
    using Vec4f = std::array<float, 4>;
    using Vec2i = std::array<int, 2>;
    using Vec3i = std::array<int, 3>;
    using Vec3d = std::array<double, 3>;

    struct Domain2D
    {
        Vec2f min{0.0f, 0.0f};
        Vec2f max{1.0f, 1.0f};

        [[nodiscard]] float width() const { return max[0] - min[0]; }
        [[nodiscard]] float height() const { return max[1] - min[1]; }
    };

    struct Domain3D
    {
        Vec3f min{0.0f, 0.0f, 0.0f};
        Vec3f max{1.0f, 1.0f, 1.0f};
        /// Where the box's zero is in the data's own coordinates (a map projection, say), in
        /// doubles: a point is `origin + local`. Everything computed and drawn is local, so
        /// coordinates in the millions keep the precision of a float near zero.
        Vec3d origin{0.0, 0.0, 0.0};

        [[nodiscard]] float extentX() const { return max[0] - min[0]; }
        [[nodiscard]] float extentY() const { return max[1] - min[1]; }
        [[nodiscard]] float extentZ() const { return max[2] - min[2]; }

        /// Between the box's coordinates and the data's own.
        [[nodiscard]] Vec3d toGlobal(const Vec3f& local) const
        {
            return {origin[0] + double(local[0]), origin[1] + double(local[1]), origin[2] + double(local[2])};
        }
        [[nodiscard]] Vec3f toLocal(const Vec3d& global) const
        {
            return {float(global[0] - origin[0]), float(global[1] - origin[1]), float(global[2] - origin[2])};
        }
        [[nodiscard]] Vec3d globalMin() const { return toGlobal(min); }
        [[nodiscard]] Vec3d globalMax() const { return toGlobal(max); }

        /// The same box about another origin.
        [[nodiscard]] Domain3D rebased(const Vec3d& newOrigin) const
        {
            Domain3D out;
            out.origin = newOrigin;
            const Vec3d lo = globalMin(), hi = globalMax();
            for (size_t a = 0; a < 3; ++a) {
                out.min[a] = float(lo[a] - newOrigin[a]);
                out.max[a] = float(hi[a] - newOrigin[a]);
            }
            return out;
        }

        [[nodiscard]] Vec3f center() const
        {
            return {(min[0] + max[0]) * 0.5f,
                    (min[1] + max[1]) * 0.5f,
                    (min[2] + max[2]) * 0.5f};
        }

        [[nodiscard]] bool contains(const Vec3f& p) const
        {
            return p[0] >= min[0] && p[0] <= max[0] &&
                   p[1] >= min[1] && p[1] <= max[1] &&
                   p[2] >= min[2] && p[2] <= max[2];
        }
    };

    /// The box of a grid of `dims` samples `step` apart from `first`, given in doubles. Where
    /// floats would lose more than a thousandth of a step, the box starts at zero and `first`
    /// becomes its origin; otherwise it is the plain float box, origin zero.
    [[nodiscard]] inline Domain3D gridDomain(const Vec3d& first, const Vec3d& step, const Vec3i& dims)
    {
        Vec3d size;
        bool far = false;
        for (size_t a = 0; a < 3; ++a) {
            size[a] = step[a] * double(dims[a] > 1 ? dims[a] - 1 : 1);
            const double reach = std::max(std::abs(first[a]), std::abs(first[a] + size[a]));
            // A float's spacing at `reach` is about reach * 1.2e-7.
            far |= std::abs(step[a]) > 0.0 && reach * 1.2e-7 > std::abs(step[a]) * 1.0e-3;
        }
        Domain3D box;
        for (size_t a = 0; a < 3; ++a) {
            box.min[a] = far ? 0.0f : float(first[a]);
            box.max[a] = far ? float(size[a]) : float(first[a]) + float(step[a]) * float(dims[a] > 1 ? dims[a] - 1 : 1);
        }
        if (far) {
            box.origin = first;
        }
        return box;
    }

    /// The origin for points spanning lo..hi with about `counts` of them along each axis: zero
    /// where floats hold them to a thousandth of their mean spacing, else `lo`.
    [[nodiscard]] inline Vec3d pointsOrigin(const Vec3d& lo, const Vec3d& hi, const Vec3i& counts)
    {
        Vec3d step;
        for (size_t a = 0; a < 3; ++a) {
            step[a] = (hi[a] - lo[a]) / double(counts[a] > 1 ? counts[a] - 1 : 1);
        }
        return gridDomain(lo, step, counts).origin;
    }

    /// Points given in doubles (x y z, ...) as floats about the origin returned.
    inline Vec3d localPoints(const std::span<const double> xyz, std::vector<Vec3f>& out)
    {
        const size_t n = xyz.size() / 3;
        out.resize(n);
        if (n == 0) {
            return {};
        }
        Vec3d lo{xyz[0], xyz[1], xyz[2]}, hi = lo;
        for (size_t i = 1; i < n; ++i) {
            for (size_t a = 0; a < 3; ++a) {
                lo[a] = std::min(lo[a], xyz[3 * i + a]);
                hi[a] = std::max(hi[a], xyz[3 * i + a]);
            }
        }
        const int side = std::max(2, int(std::cbrt(double(n))));
        const Vec3d origin = pointsOrigin(lo, hi, {side, side, side});
        for (size_t i = 0; i < n; ++i) {
            for (size_t a = 0; a < 3; ++a) {
                out[i][a] = float(xyz[3 * i + a] - origin[a]);
            }
        }
        return origin;
    }

    /// A grid's three ascending axes of coordinates as floats about the origin returned.
    inline Vec3d localAxes(const std::vector<double> axes[3], std::vector<float>* out[3])
    {
        Vec3d lo{}, hi{};
        Vec3i counts{1, 1, 1};
        for (size_t a = 0; a < 3; ++a) {
            if (!axes[a].empty()) {
                lo[a] = axes[a].front();
                hi[a] = axes[a].back();
                counts[a] = int(axes[a].size());
            }
        }
        const Vec3d origin = pointsOrigin(lo, hi, counts);
        for (size_t a = 0; a < 3; ++a) {
            out[a]->resize(axes[a].size());
            for (size_t i = 0; i < axes[a].size(); ++i) {
                (*out[a])[i] = float(axes[a][i] - origin[a]);
            }
        }
        return origin;
    }
}
