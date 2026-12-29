// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers

#include "resampleGrid3d.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "columnResampling.h"
#include "parallel.h"

namespace vis
{
    namespace
    {
        using namespace detail_columns;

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
            return detail_columns::columnDims(g.dims, g.domain, std::move(thickness), maxPoints);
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

        /// A grid of columns over the lattice, `outside` where it is not; false when it is no such
        /// grid, or feetOf() gives up.
        template <class Grid, class Value>
        bool resampleColumns(const Grid& g, const Lattice& l, const Value& outside, std::vector<Value>& out,
            const Resampling how = Resampling::Linear)
        {
            const int direction = columnDirection(g);
            if (direction == 0 || g.positions.size() > UINT32_MAX || !(l.step[0] > 0.0f) || !(l.step[1] > 0.0f)) return false;
            const size_t nx = size_t(g.dims[0]), ny = size_t(g.dims[1]);
            const auto feet = feetOf(nx, ny, [&](const size_t corner) { return g.positions[corner]; }, l);
            if (feet.empty()) return false;
            const auto height = [&](const size_t i) { return g.positions[i][2]; };
            const Stack stack{height, g.values.data(), nx, nx * ny, size_t(g.dims[2]), direction > 0};
            const size_t columns = feet.size();
            out.assign(count(l.dims), outside);
            parallelFor(columns, [&](const size_t n) {
                if (feet[n].corner == UINT32_MAX) return;
                fillColumn(stack, Corners(feet[n], feet[n].corner, nx), l, 0, size_t(l.dims[2]), &out[n], columns, how);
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
