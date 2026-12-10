// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers

#include "resampleGrid3d.h"

#include <algorithm>
#include <cmath>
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

        template <class Grid>
        Vec3i curvilinearDims(const Grid& g, const size_t maxPoints)
        {
            if (!g.valid()) return {0, 0, 0};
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

    std::shared_ptr<Volume3D> resampleToVolume(const RectilinearScalarField3D& grid, Vec3i dims)
    {
        if (dims == Vec3i{0, 0, 0}) dims = resampleDims(grid);
        if (!grid.valid() || !usable(dims)) return nullptr;
        const Lattice l(grid.domain, dims);
        std::vector<float> data(count(dims));
        parallelFor(data.size(), [&](const size_t i) { data[i] = grid.sampleTrilinear(l.point(i)); }, 4096);
        return volumeOver(l, std::move(data));
    }

    std::shared_ptr<Volume3D> resampleToVolume(const CurvilinearScalarField3D& grid, Vec3i dims)
    {
        if (dims == Vec3i{0, 0, 0}) dims = resampleDims(grid);
        if (!grid.valid() || !usable(dims)) return nullptr;
        const Lattice l(grid.domain, dims);
        std::vector<float> data(count(dims));
        parallelFor(data.size(), [&](const size_t i) {
            // cellLengthAt is 0 outside the cells, where sampleTrilinear's 0 would pass for data.
            const Vec3f p = l.point(i);
            data[i] = grid.cellLengthAt(p) > 0.0f ? grid.sampleTrilinear(p) : std::numeric_limits<float>::quiet_NaN();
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
        std::vector<Vec3f> values(count(dims));
        parallelFor(values.size(), [&](const size_t i) { values[i] = grid.sampleTrilinear(l.point(i)); }, 1024);
        return fieldOver(l, std::move(values));
    }
}
