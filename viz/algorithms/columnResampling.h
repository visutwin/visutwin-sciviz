// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 29.12.2026
//
// What resampleGrid3d.cpp and columnVolume.cpp share: grids of upright columns, each with one x
// and y and with z going one way, resampled onto an even lattice.
//
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "resampleGrid3d.h"
#include "../types/gridHelpers3d.h"

namespace vis::detail_columns
{
    inline size_t count(const Vec3i& d) { return size_t(d[0]) * size_t(d[1]) * size_t(d[2]); }

    inline bool finite(const Vec3f& p) { return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]); }

    /// Caps the longest axes until `d` fits `maxPoints`: one axis made fine by a boundary layer
    /// gives way before the others. At least 2 per axis.
    inline Vec3i fit(Vec3i d, const size_t maxPoints)
    {
        for (auto& n : d) n = std::max(n, 2);
        const size_t limit = std::max<size_t>(maxPoints, 8);
        if (count(d) <= limit) return d;
        auto capped = [&](const int c) { return Vec3i{std::min(d[0], c), std::min(d[1], c), std::min(d[2], c)}; };
        int lo = 2, hi = *std::max_element(d.begin(), d.end());   // capped(lo) fits, capped(hi) does not
        while (hi - lo > 1) {
            const int mid = lo + (hi - lo) / 2;
            (count(capped(mid)) <= limit ? lo : hi) = mid;
        }
        return capped(lo);
    }

    /// Of a grid of `dims`, some of whose layers are as thick as `thickness`.
    inline Vec3i columnDims(const Vec3i& dims, const Domain3D& box, std::vector<float> thickness, const size_t maxPoints)
    {
        Vec3i d{2, 2, dims[2]};
        if (!thickness.empty()) {
            // Of ten layers, one may be thinner: the thin ones by the ground matter most.
            const auto thin = thickness.begin() + std::ptrdiff_t(thickness.size() / 10);
            std::nth_element(thickness.begin(), thin, thickness.end());
            d[2] = std::max(d[2], int(std::min(std::round(double(box.extentZ()) / double(*thin)) + 1.0, 256.0)));
        }
        const double ex = box.extentX(), ey = box.extentY();
        if (ex > 0.0 && ey > 0.0) {
            const double h = std::sqrt(ex * ey / (double(dims[0]) * double(dims[1])));
            d[0] = int(std::min(std::round(ex / h) + 1.0, double(1 << 20)));
            d[1] = int(std::min(std::round(ey / h) + 1.0, double(1 << 20)));
        }
        return fit(d, maxPoints);
    }

    /// The uniform grid's step along each axis, and the point at (i, j, k).
    struct Lattice
    {
        Domain3D box;
        Vec3i dims{2, 2, 2};
        Vec3f step{};

        Lattice() = default;
        Lattice(const Domain3D& b, const Vec3i& d) : box(b), dims(d)
        {
            for (int a = 0; a < 3; ++a) step[a] = (box.max[a] - box.min[a]) / float(dims[a] - 1);
        }

        /// The last sample lands on max exactly, not a rounding short of it.
        [[nodiscard]] float at(const size_t a, const size_t n) const
        {
            return int(n) == dims[a] - 1 ? box.max[a] : box.min[a] + float(n) * step[a];
        }

        [[nodiscard]] Vec3f point(const size_t index) const
        {
            const size_t nx = size_t(dims[0]), nxy = nx * size_t(dims[1]);
            return {at(0, index % nx), at(1, index % nxy / nx), at(2, index / nxy)};
        }
    };

    /// Where a column of the lattice stands in a layer of the grid.
    struct Foot
    {
        uint32_t corner = UINT32_MAX;       ///< The cell's low corner; none outside the grid.
        float u = 0.0f, v = 0.0f;
    };

    /// `place(corner)`: where a column stands, not finite for none. Goes through the cells, not the
    /// points: no search that could lose its way along a coast. Empty when the cells overlap so much
    /// that this would take very long.
    template <class Place>
    std::vector<Foot> feetOf(const size_t nx, const size_t ny, const Place& place, const Lattice& l)
    {
        const size_t tx = size_t(l.dims[0]), ty = size_t(l.dims[1]);
        std::vector<Foot> feet(tx * ty);
        size_t left = 256 * (feet.size() + nx * ny);
        for (size_t j = 0; j + 1 < ny; ++j) {
            for (size_t i = 0; i + 1 < nx; ++i) {
                const size_t corner = j * nx + i;
                const Vec3f p[4] = {place(corner), place(corner + 1), place(corner + nx), place(corner + nx + 1)};
                if (!finite(p[0]) || !finite(p[1]) || !finite(p[2]) || !finite(p[3])) continue;
                size_t from[2], to[2];
                for (size_t a = 0; a < 2; ++a) {
                    const auto [lo, hi] = std::minmax({p[0][a], p[1][a], p[2][a], p[3][a]});
                    const double step = l.step[a], last = double(l.dims[a] - 1);
                    from[a] = size_t(std::clamp(std::ceil((double(lo) - l.box.min[a]) / step - 1.0e-3), 0.0, last));
                    to[a] = size_t(std::clamp(std::floor((double(hi) - l.box.min[a]) / step + 1.0e-3), 0.0, last));
                }
                if (from[0] > to[0] || from[1] > to[1]) continue;
                const size_t visits = (to[0] - from[0] + 1) * (to[1] - from[1] + 1);
                if (visits > left) return {};
                left -= visits;

                // x = a + b u + c v + d u v, solved by Newton's method.
                double a[2], b[2], c[2], d[2];
                for (size_t n = 0; n < 2; ++n) {
                    a[n] = p[0][n];
                    b[n] = double(p[1][n]) - a[n];
                    c[n] = double(p[2][n]) - a[n];
                    d[n] = double(p[3][n]) - a[n] - b[n] - c[n];
                }
                for (size_t y = from[1]; y <= to[1]; ++y) {
                    for (size_t x = from[0]; x <= to[0]; ++x) {
                        Foot& foot = feet[y * tx + x];
                        if (foot.corner != UINT32_MAX) continue;
                        const double atX = l.at(0, x), atY = l.at(1, y);
                        double u = 0.5, v = 0.5;
                        bool found = false;
                        for (int n = 0; n < 12 && !found; ++n) {
                            const double rx = a[0] + b[0] * u + c[0] * v + d[0] * u * v - atX;
                            const double ry = a[1] + b[1] * u + c[1] * v + d[1] * u * v - atY;
                            const double xu = b[0] + d[0] * v, xv = c[0] + d[0] * u, yu = b[1] + d[1] * v, yv = c[1] + d[1] * u;
                            const double det = xu * yv - xv * yu;
                            if (det == 0.0) break;
                            const double du = (rx * yv - ry * xv) / det, dv = (ry * xu - rx * yu) / det;
                            u -= du;
                            v -= dv;
                            found = std::abs(du) + std::abs(dv) < 1.0e-6;
                        }
                        constexpr double slack = 1.0e-3;
                        if (found && u > -slack && u < 1.0 + slack && v > -slack && v < 1.0 + slack) {
                            foot = {uint32_t(corner), float(std::clamp(u, 0.0, 1.0)), float(std::clamp(v, 0.0, 1.0))};
                        }
                    }
                }
            }
        }
        return feet;
    }

    /// Two or more layers of a grid's columns, `row` and `layer` samples apart.
    template <class Height, class Value>
    struct Stack
    {
        Height z;                       ///< Of the sample at an index.
        const Value* values;
        size_t row, layer, layers;
        bool up;                        ///< z grows from layer to layer.
        bool bottom = true, top = true; ///< The columns end with these layers.

        [[nodiscard]] size_t upwards(const size_t k) const { return (up ? k : layers - 1 - k) * layer; }
    };

    /// The corners of a foot, at `corner` in the stack.
    struct Corners
    {
        float weight[4];
        size_t at[4], closest;

        Corners(const Foot& f, const size_t corner, const size_t row)
            : weight{(1 - f.u) * (1 - f.v), f.u * (1 - f.v), (1 - f.u) * f.v, f.u * f.v}, at{corner, corner + 1, corner + row, corner + row + 1},
              closest(at[(f.u >= 0.5f ? 1 : 0) + (f.v >= 0.5f ? 2 : 0)]) {}

        template <class Height, class Value>
        [[nodiscard]] float height(const Stack<Height, Value>& s, const size_t k) const
        {
            float z = 0.0f;
            for (int c = 0; c < 4; ++c) z += weight[c] * s.z(s.upwards(k) + at[c]);
            return z;
        }
    };

    /// Those of a lattice column's samples [first, first + n) that these layers give, into `out`;
    /// a sample on the layer between two stacks is the lower one's. The rest is left as it is.
    template <class Height, class Value>
    void fillColumn(const Stack<Height, Value>& s, const Corners& c, const Lattice& l, const size_t first, const size_t n, Value* out,
        const size_t stride, const Resampling how)
    {
        const auto value = [&](const size_t k) {
            const Value* const v = s.values + s.upwards(k);
            if (how == Resampling::Nearest) return v[c.closest];
            Value sum = vecmath::zeroValue<Value>();
            // A missing corner of no weight does not count.
            for (int i = 0; i < 4; ++i) if (c.weight[i] > 0.0f) vecmath::addWeighted(sum, c.weight[i], v[c.at[i]]);
            return sum;
        };
        const float reach = 0.5f * l.step[2];
        size_t k = 0, valued = SIZE_MAX;
        float below = c.height(s, 0), above = c.height(s, 1);
        const float bottom = below, top = c.height(s, s.layers - 1);
        Value low{}, high{};
        for (size_t i = 0; i < n; ++i, out += stride) {
            const float z = l.at(2, first + i);
            if (s.bottom ? z < bottom - reach : z <= bottom) continue;
            if (z > (s.top ? top + reach : top)) break;
            while (k + 2 < s.layers && z > above) {
                ++k;
                below = above;
                above = c.height(s, k + 1);
            }
            if (valued != k) {
                low = value(k);
                high = value(k + 1);
                valued = k;
            }
            const float t = above > below ? std::clamp((z - below) / (above - below), 0.0f, 1.0f) : 0.0f;
            *out = how == Resampling::Nearest ? (t < 0.5f ? low : high) : t <= 0.0f ? low : t >= 1.0f ? high : vecmath::lerp(low, high, t);
        }
    }
}
