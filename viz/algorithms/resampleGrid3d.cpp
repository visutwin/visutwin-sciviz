// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers

#include "resampleGrid3d.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "parallel.h"

namespace vis
{
    namespace
    {
        size_t count(const Vec3i& d) { return size_t(d[0]) * size_t(d[1]) * size_t(d[2]); }

        /// Caps the longest axes until `d` fits `maxPoints`: one axis made fine by a boundary layer
        /// gives way before the others. At least 2 per axis.
        Vec3i fit(Vec3i d, const size_t maxPoints)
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

        template <class Grid>
        Vec3i rectilinearDims(const Grid& g, const size_t maxPoints)
        {
            if (!g.valid()) return {0, 0, 0};
            const std::vector<float>* axes[3] = {&g.xCoords, &g.yCoords, &g.zCoords};
            Vec3i d{};
            for (int a = 0; a < 3; ++a) {
                const auto& c = *axes[a];
                float finest = std::numeric_limits<float>::infinity();
                for (size_t i = 1; i < c.size(); ++i) {
                    if (c[i] - c[i - 1] > 0.0f) finest = std::min(finest, c[i] - c[i - 1]);
                }
                const double extent = double(c.back()) - double(c.front());
                const double n = std::isfinite(finest) ? extent / double(finest) + 1.0 : 2.0;
                // Bounded before the cast; fit() brings it within maxPoints.
                d[a] = std::max(int(c.size()), int(std::min(std::round(n), double(1 << 20))));
            }
            return fit(d, maxPoints);
        }

        bool finite(const Vec3f& p) { return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]); }

        /// Whether the points of each column share x and y, and z goes one way in all of them:
        /// 1 up, -1 down with k; 0 when not so.
        template <class Grid>
        int columnDirection(const Grid& g)
        {
            const size_t layer = size_t(g.dims[0]) * size_t(g.dims[1]);
            bool up = true, down = true;
            for (size_t i = layer; i < g.positions.size(); ++i) {
                const Vec3f &a = g.positions[i - layer], &b = g.positions[i];
                if (!finite(a) || !finite(b)) {
                    if (finite(a) != finite(b)) return 0;
                    continue;
                }
                if (a[0] != b[0] || a[1] != b[1]) return 0;
                up = up && b[2] >= a[2];
                down = down && b[2] <= a[2];
                if (!up && !down) return 0;
            }
            return up ? 1 : -1;
        }

        template <class Grid>
        Vec3i columnDims(const Grid& g, const size_t maxPoints)
        {
            const size_t layer = size_t(g.dims[0]) * size_t(g.dims[1]);
            std::vector<float> thickness;
            const size_t stride = g.positions.size() / (size_t(1) << 20) + 1;
            for (size_t i = layer; i < g.positions.size(); i += stride) {
                const float t = std::abs(g.positions[i][2] - g.positions[i - layer][2]);
                if (t > 0.0f && std::isfinite(t)) thickness.push_back(t);
            }
            Vec3i d{2, 2, g.dims[2]};
            if (!thickness.empty()) {
                // Of ten layers, one may be thinner: the thin ones by the ground matter most.
                const auto thin = thickness.begin() + std::ptrdiff_t(thickness.size() / 10);
                std::nth_element(thickness.begin(), thin, thickness.end());
                d[2] = std::max(d[2], int(std::min(std::round(double(g.domain.extentZ()) / double(*thin)) + 1.0, 256.0)));
            }
            const double ex = g.domain.extentX(), ey = g.domain.extentY();
            if (ex > 0.0 && ey > 0.0) {
                const double h = std::sqrt(ex * ey / double(layer));
                d[0] = int(std::min(std::round(ex / h) + 1.0, double(1 << 20)));
                d[1] = int(std::min(std::round(ey / h) + 1.0, double(1 << 20)));
            }
            return fit(d, maxPoints);
        }

        template <class Grid>
        Vec3i curvilinearDims(const Grid& g, const size_t maxPoints)
        {
            if (!g.valid()) return {0, 0, 0};
            if (columnDirection(g) != 0) return columnDims(g, maxPoints);
            const Vec3f e{g.domain.extentX(), g.domain.extentY(), g.domain.extentZ()};
            // Spacing h with as many cubes of h in the box as the grid has points; flat axes ignored.
            double volume = 1.0;
            int axes = 0;
            for (const float x : e) {
                if (x > 0.0f) {
                    volume *= double(x);
                    ++axes;
                }
            }
            if (axes == 0) return fit({2, 2, 2}, maxPoints);
            const double h = std::pow(volume / double(std::min(count(g.dims), maxPoints)), 1.0 / axes);
            Vec3i d{};
            for (int a = 0; a < 3; ++a) d[a] = e[a] > 0.0f ? int(std::min(std::round(double(e[a]) / h) + 1.0, double(1 << 20))) : 2;
            return fit(d, maxPoints);
        }

        /// The uniform grid's step along each axis, and the point at (i, j, k).
        struct Lattice
        {
            Domain3D box;
            Vec3i dims;
            Vec3f step;

            Lattice(const Domain3D& b, const Vec3i& d) : box(b), dims(d)
            {
                for (int a = 0; a < 3; ++a) step[a] = (box.max[a] - box.min[a]) / float(dims[a] - 1);
            }

            [[nodiscard]] Vec3f point(const size_t index) const
            {
                const size_t nx = size_t(dims[0]), nxy = nx * size_t(dims[1]);
                const size_t k = index / nxy, j = (index % nxy) / nx, i = index % nx;
                // The last sample lands on max exactly, not a rounding short of it.
                auto at = [&](const int a, const size_t n) {
                    return int(n) == dims[a] - 1 ? box.max[a] : box.min[a] + float(n) * step[a];
                };
                return {at(0, i), at(1, j), at(2, k)};
            }
        };

        /// Where a column of the lattice stands in a layer of the grid.
        struct Foot
        {
            uint32_t corner = UINT32_MAX;       ///< The cell's low corner; none outside the grid.
            float u = 0.0f, v = 0.0f;
        };

        /// Goes through the cells, not the points: no search that could lose its way along a coast.
        /// Empty when the cells overlap so much that this would take very long.
        template <class Grid>
        std::vector<Foot> feetOf(const Grid& g, const Lattice& l)
        {
            const size_t nx = size_t(g.dims[0]), tx = size_t(l.dims[0]), ty = size_t(l.dims[1]);
            std::vector<Foot> feet(tx * ty);
            size_t left = 256 * (feet.size() + nx * size_t(g.dims[1]));
            for (size_t j = 0; j + 1 < size_t(g.dims[1]); ++j) {
                for (size_t i = 0; i + 1 < nx; ++i) {
                    const size_t corner = j * nx + i;
                    const Vec3f* p[4] = {&g.positions[corner], &g.positions[corner + 1], &g.positions[corner + nx], &g.positions[corner + nx + 1]};
                    if (!finite(*p[0]) || !finite(*p[1]) || !finite(*p[2]) || !finite(*p[3])) continue;
                    size_t from[2], to[2];
                    for (size_t a = 0; a < 2; ++a) {
                        const auto [lo, hi] = std::minmax({(*p[0])[a], (*p[1])[a], (*p[2])[a], (*p[3])[a]});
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
                        a[n] = (*p[0])[n];
                        b[n] = double((*p[1])[n]) - a[n];
                        c[n] = double((*p[2])[n]) - a[n];
                        d[n] = double((*p[3])[n]) - a[n] - b[n] - c[n];
                    }
                    for (size_t y = from[1]; y <= to[1]; ++y) {
                        for (size_t x = from[0]; x <= to[0]; ++x) {
                            Foot& foot = feet[y * tx + x];
                            if (foot.corner != UINT32_MAX) continue;
                            const Vec3f at = l.point(y * tx + x);
                            double u = 0.5, v = 0.5;
                            bool found = false;
                            for (int n = 0; n < 12 && !found; ++n) {
                                const double rx = a[0] + b[0] * u + c[0] * v + d[0] * u * v - at[0];
                                const double ry = a[1] + b[1] * u + c[1] * v + d[1] * u * v - at[1];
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

        /// A grid of columns over the lattice, `outside` where it is not; false when it is no such
        /// grid, or feetOf() gives up.
        template <class Grid, class Value>
        bool resampleColumns(const Grid& g, const Lattice& l, const Value& outside, std::vector<Value>& out,
            const Resampling how = Resampling::Linear)
        {
            const int direction = columnDirection(g);
            if (direction == 0 || g.positions.size() > UINT32_MAX || !(l.step[0] > 0.0f) || !(l.step[1] > 0.0f)) return false;
            const auto feet = feetOf(g, l);
            if (feet.empty()) return false;
            const size_t nx = size_t(g.dims[0]), layer = nx * size_t(g.dims[1]), nz = size_t(g.dims[2]);
            const size_t columns = feet.size();
            out.assign(count(l.dims), outside);
            parallelFor(columns, [&](const size_t n) {
                const Foot& foot = feet[n];
                if (foot.corner == UINT32_MAX) return;
                const float u = foot.u, v = foot.v;
                const float weight[4] = {(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
                const size_t at[4] = {foot.corner, foot.corner + 1, foot.corner + nx, foot.corner + nx + 1};
                const auto layerOf = [&](const size_t k) { return (direction > 0 ? k : nz - 1 - k) * layer; };   // upwards
                const auto height = [&](const size_t k) {
                    float z = 0.0f;
                    for (int c = 0; c < 4; ++c) z += weight[c] * g.positions[layerOf(k) + at[c]][2];
                    return z;
                };
                const size_t closest = at[(u >= 0.5f ? 1 : 0) + (v >= 0.5f ? 2 : 0)];
                const auto value = [&](const size_t k) {
                    if (how == Resampling::Nearest) return g.values[layerOf(k) + closest];
                    Value sum = vecmath::zeroValue<Value>();
                    // A missing corner of no weight does not count.
                    for (int c = 0; c < 4; ++c) if (weight[c] > 0.0f) vecmath::addWeighted(sum, weight[c], g.values[layerOf(k) + at[c]]);
                    return sum;
                };
                const float reach = 0.5f * l.step[2];
                size_t k = 0, valued = SIZE_MAX;
                float below = height(0), above = height(1);
                const float bottom = below, top = height(nz - 1);
                Value low{}, high{};
                for (size_t s = 0; s < size_t(l.dims[2]); ++s) {
                    const float z = l.point(s * columns + n)[2];
                    if (z < bottom - reach) continue;
                    if (z > top + reach) break;
                    while (k + 2 < nz && z > above) {
                        ++k;
                        below = above;
                        above = height(k + 1);
                    }
                    if (valued != k) {
                        low = value(k);
                        high = value(k + 1);
                        valued = k;
                    }
                    const float t = above > below ? std::clamp((z - below) / (above - below), 0.0f, 1.0f) : 0.0f;
                    out[s * columns + n] = how == Resampling::Nearest ? (t < 0.5f ? low : high)
                                           : t <= 0.0f ? low : t >= 1.0f ? high : vecmath::lerp(low, high, t);
                }
            }, 64);
            return true;
        }

        bool usable(const Vec3i& d) { return d[0] >= 2 && d[1] >= 2 && d[2] >= 2 && count(d) <= size_t(1) << 31; }

        std::shared_ptr<Volume3D> volumeOver(const Lattice& l, std::vector<float> data)
        {
            auto v = std::make_shared<Volume3D>();
            v->dims = l.dims;
            v->domain = l.box;
            v->spacing = l.step;
            v->data = std::move(data);
            v->markMissing([](const float x) { return !std::isfinite(x); });
            v->touch();
            return v;
        }

        std::shared_ptr<VectorField3D> fieldOver(const Lattice& l, std::vector<Vec3f> values)
        {
            auto f = std::make_shared<VectorField3D>();
            f->domain = l.box;
            f->resize(l.dims);
            f->values = std::move(values);
            return f;
        }
    }

    Vec3i resampleDims(const RectilinearScalarField3D& grid, const size_t maxPoints) { return rectilinearDims(grid, maxPoints); }
    Vec3i resampleDims(const RectilinearVectorField3D& grid, const size_t maxPoints) { return rectilinearDims(grid, maxPoints); }
    Vec3i resampleDims(const CurvilinearScalarField3D& grid, const size_t maxPoints) { return curvilinearDims(grid, maxPoints); }
    Vec3i resampleDims(const CurvilinearVectorField3D& grid, const size_t maxPoints) { return curvilinearDims(grid, maxPoints); }

    std::shared_ptr<Volume3D> resampleToVolume(const RectilinearScalarField3D& grid, Vec3i dims, const Resampling how)
    {
        if (dims == Vec3i{0, 0, 0}) dims = resampleDims(grid);
        if (!grid.valid() || !usable(dims)) return nullptr;
        const Lattice l(grid.domain, dims);
        std::vector<float> data(count(dims));
        parallelFor(data.size(), [&](const size_t i) {
            data[i] = how == Resampling::Nearest ? grid.sampleNearest(l.point(i)) : grid.sampleTrilinear(l.point(i));
        }, 4096);
        return volumeOver(l, std::move(data));
    }

    std::shared_ptr<Volume3D> resampleToVolume(const CurvilinearScalarField3D& grid, Vec3i dims, const Resampling how)
    {
        if (dims == Vec3i{0, 0, 0}) dims = resampleDims(grid);
        if (!grid.valid() || !usable(dims)) return nullptr;
        const Lattice l(grid.domain, dims);
        std::vector<float> data;
        if (resampleColumns(grid, l, std::numeric_limits<float>::quiet_NaN(), data, how)) return volumeOver(l, std::move(data));
        data.assign(count(dims), 0.0f);
        parallelFor(data.size(), [&](const size_t i) {
            // cellLengthAt is 0 outside the cells, where sampleTrilinear's 0 would pass for data.
            const Vec3f p = l.point(i);
            data[i] = !(grid.cellLengthAt(p) > 0.0f) ? std::numeric_limits<float>::quiet_NaN()
                      : how == Resampling::Nearest ? grid.sampleNearest(p) : grid.sampleTrilinear(p);
        }, 1024);
        return volumeOver(l, std::move(data));
    }

    std::shared_ptr<VectorField3D> resampleToVectorField(const RectilinearVectorField3D& grid, Vec3i dims)
    {
        if (dims == Vec3i{0, 0, 0}) dims = resampleDims(grid);
        if (!grid.valid() || !usable(dims)) return nullptr;
        const Lattice l(grid.domain, dims);
        std::vector<Vec3f> values(count(dims));
        parallelFor(values.size(), [&](const size_t i) { values[i] = grid.sampleTrilinear(l.point(i)); }, 4096);
        return fieldOver(l, std::move(values));
    }

    std::shared_ptr<VectorField3D> resampleToVectorField(const CurvilinearVectorField3D& grid, Vec3i dims)
    {
        if (dims == Vec3i{0, 0, 0}) dims = resampleDims(grid);
        if (!grid.valid() || !usable(dims)) return nullptr;
        const Lattice l(grid.domain, dims);
        std::vector<Vec3f> values;
        if (resampleColumns(grid, l, Vec3f{0.0f, 0.0f, 0.0f}, values)) return fieldOver(l, std::move(values));
        values.assign(count(dims), Vec3f{0.0f, 0.0f, 0.0f});
        parallelFor(values.size(), [&](const size_t i) { values[i] = grid.sampleTrilinear(l.point(i)); }, 1024);
        return fieldOver(l, std::move(values));
    }
}
