// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// Raymarch occupancy (volumeOccupancy.h): the range grid matches its samples, and no visible place lies in a cell marked empty.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "support/check.h"
#include "viz/rendering/volumeOccupancy.h"

using namespace vis;
using namespace vis::test;

namespace
{
    Volume3D ball(const Vec3i dims)
    {
        Volume3D v;
        v.domain = {{0, 0, 0}, {1, 1, 1}};
        v.resize(dims);
        for (int z = 0; z < dims[2]; ++z)
            for (int y = 0; y < dims[1]; ++y)
                for (int x = 0; x < dims[0]; ++x) {
                    const float px = float(x) / float(dims[0] - 1) - 0.6f, py = float(y) / float(dims[1] - 1) - 0.45f,
                                pz = float(z) / float(dims[2] - 1) - 0.4f;
                    v.at(x, y, z) = std::max(0.0f, 1.0f - std::sqrt(px * px + py * py + pz * pz) / 0.3f);
                }
        return v;
    }

    size_t cellOf(const Vec3i& cells, const Vec3f& f)
    {
        size_t c[3];
        for (size_t a = 0; a < 3; ++a) c[a] = size_t(std::clamp(int(std::floor(f[a] * float(cells[a]))), 0, cells[a] - 1));
        return (c[2] * size_t(cells[1]) + c[1]) * size_t(cells[0]) + c[0];
    }
}

int main()
{
    std::cout << "cells\n";
    {
        check(occupancyCells({65, 9, 2}) == Vec3i{8, 1, 1} && occupancyCells({66, 1, 1}) == Vec3i{9, 1, 1},
            "about eight samples across a cell, rounded up, one cell at least");
        check(occupancyCells({2000, 100, 100}) == Vec3i{64, 13, 13}, "64 cells along an axis at most");
    }

    std::cout << "\nranges\n";
    {
        Volume3D v;
        v.resize({17, 9, 9});
        for (size_t i = 0; i < v.data.size(); ++i) v.data[i] = float(i % 17);   // the value is x
        const auto g = volumeRangeGrid(v, {2, 1, 1});
        check(g.size() == 2 && g.lo[0] == 0.0f && g.hi[0] == 9.0f && g.lo[1] == 7.0f && g.hi[1] == 16.0f,
            "a cell's range is its samples' and one more either side");

        Volume3D m = v;
        for (size_t i = 0; i < m.data.size(); ++i) if (i % 17 >= 7) m.data[i] = -999.0f;
        m.markMissing(-999.0f);
        const auto gm = volumeRangeGrid(m, {2, 1, 1});
        check(gm.lo[0] == 0.0f && gm.hi[0] == 6.0f && !(gm.lo[1] <= gm.hi[1]),
            "missing samples take no part, and a cell of nothing else has no range");
        const auto none = volumeRangeGrid(Volume3D{}, {2, 2, 2});
        check(none.size() == 8 && std::none_of(none.lo.begin(), none.lo.end(), [&](const float lo) { return lo <= none.hi[0]; }),
            "a volume that is not valid gives cells with no range");
    }

    {
        Volume3D v = ball({150, 131, 97});
        v.markMissing([](const float x) { return x > 0.8f; });
        const Vec3i cells = occupancyCells(v.dims);
        const auto many = volumeRangeGrid(v, cells);
        setMaxThreads(1);
        const auto one = volumeRangeGrid(v, cells);
        setMaxThreads(0);
        check(many.lo == one.lo && many.hi == one.hi, "many threads give what one does");
    }

    std::cout << "\nwhat shows\n";
    {
        VolumeVisibility look;
        look.windowMin = 10.0f;
        look.windowMax = 20.0f;
        look.threshold = 0.5f;
        check(!look.visible(0.0f, 14.9f) && look.visible(0.0f, 15.1f) && look.visible(18.0f, 30.0f),
            "the ramp: a range shows when its top is above the threshold across the window");
        check(!look.visible(1.0f, 0.0f), "no range, nothing to show");
        look.density = 0.0f;
        check(!look.visible(18.0f, 30.0f), "at density 0 nothing does");
        look.isosurface = true;
        look.isovalue = 3.0f;
        check(look.visible(2.0f, 4.0f) && look.visible(3.0f, 3.0f) && !look.visible(3.1f, 9.0f),
            "an isosurface shows where its isovalue is in the range, whatever the density");

        VolumeVisibility table;
        table.alphaFromTransfer = true;
        check(table.visible(0.0f, 0.1f), "opacity from a transfer function nobody gave: taken to show");
        std::vector<float> rgba(256 * 4, 0.0f);
        for (size_t k = 128; k < 160; ++k) rgba[k * 4 + 3] = 0.5f;   // alpha from about 0.5 to 0.62
        table.setTransferTable(rgba);
        check(!table.visible(0.0f, 0.45f) && table.visible(0.0f, 0.51f) && table.visible(0.55f, 0.56f) && !table.visible(0.66f, 1.0f),
            "with its table: a range shows where the table has alpha across it");
        check(table.visible(0.0f, 0.497f) && table.visible(0.628f, 1.0f), "and a table entry short of it, a lookup blending the two");
    }

    std::cout << "\nnothing that shows is passed over\n";
    {
        const Volume3D v = ball({41, 33, 25});
        const Vec3i cells = occupancyCells(v.dims);
        const auto ranges = volumeRangeGrid(v, cells);
        VolumeVisibility look;
        look.threshold = 0.2f;
        std::vector<uint8_t> occupied(ranges.size(), 0);
        markVisible(occupied, ranges, look);
        const auto empty = size_t(std::count(occupied.begin(), occupied.end(), uint8_t{0}));
        check(empty > occupied.size() / 2 && empty < occupied.size(), "a ball in a box: most cells are empty, not all");

        std::mt19937 rng(11);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        int shownInEmpty = 0, outsideRange = 0;
        for (int i = 0; i < 200000; ++i) {
            const Vec3f f{unit(rng), unit(rng), unit(rng)};
            const float value = v.sampleTrilinear(f);
            const size_t c = cellOf(cells, f);
            if (value < ranges.lo[c] - 1.0e-6f || value > ranges.hi[c] + 1.0e-6f) ++outsideRange;
            if (!occupied[c] && value > look.threshold) ++shownInEmpty;
        }
        check(outsideRange == 0, "every interpolated sample lies in its cell's range");
        check(shownInEmpty == 0, "and none above the threshold lies in an empty cell");

        // A second volume over the same box, with samples of its own count, adds its marks.
        Volume3D other;
        other.resize({5, 5, 5});
        other.at(0, 0, 0) = 1.0f;
        const auto otherRanges = volumeRangeGrid(other, cells);
        std::vector<uint8_t> both = occupied;
        markVisible(both, otherRanges, look);
        check(!occupied[0] && both[0] && std::count(both.begin(), both.end(), uint8_t{1}) > std::count(occupied.begin(), occupied.end(), uint8_t{1}),
            "a coarser volume over the same box marks its corner too");
    }

    return finish("volume-occupancy");
}
