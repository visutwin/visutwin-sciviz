// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// Which parts of a volume a raymarch can pass over: the volume's box is cut into a coarse grid
// of cells, each cell keeps the smallest and largest value a sample in it can read
// (VolumeRangeGrid, made once a volume), and a cell is marked occupied when something between
// the two would show under the look in use (VolumeVisibility: the opacity ramp or the transfer
// function's alpha over the value window, an isosurface's isovalue). A ray then jumps over the
// cells that are not (VolumeSkipComponent in volumeShaderComponents.h).
//
// It is conservative, so the picture is the one marching every sample gives: a cell's range
// takes in a ring of samples around it (texture filtering rounds a sample's place a little), and
// what cannot be told is taken to show.
//
// The cells are fractions of the box, not of one volume's samples: the volumes mixed into one
// march (volumeRender's channels) lie over the first one's box with sample counts of their own,
// and each gives a range grid over the same cells.
//
// Follows the idea of the block min/max structures VTK's volume mappers skip space with; no VTK
// code is included.
//
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "../volume.h"

namespace vis
{
    /// The range of the values a sample in each cell can read; lo > hi for a cell that holds no
    /// data (all of it missing).
    struct VolumeRangeGrid
    {
        Vec3i cells{1, 1, 1};
        std::vector<float> lo, hi;   ///< x fastest, then y, then z

        [[nodiscard]] size_t size() const { return lo.size(); }
    };

    /// The cells for a volume of `dims` samples: about `samplesPerCell` samples across a cell,
    /// `maxCells` at most along an axis.
    [[nodiscard]] inline Vec3i occupancyCells(const Vec3i& dims, const int samplesPerCell = 8, const int maxCells = 64)
    {
        Vec3i cells{1, 1, 1};
        for (size_t a = 0; a < 3; ++a) {
            const int spans = std::max(dims[a] - 1, 1);
            cells[a] = std::clamp((spans + samplesPerCell - 1) / std::max(samplesPerCell, 1), 1, std::max(maxCells, 1));
        }
        return cells;
    }

    namespace detail_occupancy
    {
        /// The samples along an axis (of `count`) that a place in cell `c` of `cells` can read:
        /// the ones spanning the cell, and one more either side.
        inline std::pair<int, int> samplesOfCell(const int c, const int cells, const int count)
        {
            const double spans = double(std::max(count - 1, 0));
            const int first = int(std::floor(double(c) / double(cells) * spans)) - 1;
            const int last = int(std::ceil(double(c + 1) / double(cells) * spans)) + 1;
            return {std::clamp(first, 0, count - 1), std::clamp(last, 0, count - 1)};
        }

        /// Gathers the ranges of an array of `size` along `axis` into `cells` cells there; the
        /// source is read through `lowAt` / `highAt`.
        template <class Low, class High>
        void gather(const Vec3i& size, const int axis, const int cells, const Low& lowAt, const High& highAt,
            std::vector<float>& outLo, std::vector<float>& outHi)
        {
            Vec3i outSize = size;
            outSize[size_t(axis)] = cells;
            const size_t stride = axis == 0 ? 1 : (axis == 1 ? size_t(size[0]) : size_t(size[0]) * size_t(size[1]));
            outLo.assign(size_t(outSize[0]) * size_t(outSize[1]) * size_t(outSize[2]), std::numeric_limits<float>::infinity());
            outHi.assign(outLo.size(), -std::numeric_limits<float>::infinity());
            Vec3i at{0, 0, 0};
            size_t out = 0;
            for (at[2] = 0; at[2] < outSize[2]; ++at[2]) {
                for (at[1] = 0; at[1] < outSize[1]; ++at[1]) {
                    for (at[0] = 0; at[0] < outSize[0]; ++at[0], ++out) {
                        const auto [first, last] = samplesOfCell(at[size_t(axis)], cells, size[size_t(axis)]);
                        Vec3i from = at;
                        from[size_t(axis)] = first;
                        size_t in = (size_t(from[2]) * size_t(size[1]) + size_t(from[1])) * size_t(size[0]) + size_t(from[0]);
                        float lo = outLo[out], hi = outHi[out];
                        for (int k = first; k <= last; ++k, in += stride) {
                            lo = std::min(lo, lowAt(in));
                            hi = std::max(hi, highAt(in));
                        }
                        outLo[out] = lo;
                        outHi[out] = hi;
                    }
                }
            }
        }
    }

    /// The range grid of a volume over `cells`. Missing and non-finite samples take no part: a
    /// ray draws nothing where it touches one.
    [[nodiscard]] inline VolumeRangeGrid volumeRangeGrid(const Volume3D& volume, const Vec3i& cells)
    {
        using namespace detail_occupancy;
        VolumeRangeGrid grid;
        grid.cells = {std::max(cells[0], 1), std::max(cells[1], 1), std::max(cells[2], 1)};
        if (!volume.valid()) {
            grid.lo.assign(size_t(grid.cells[0]) * size_t(grid.cells[1]) * size_t(grid.cells[2]), 1.0f);
            grid.hi.assign(grid.lo.size(), 0.0f);
            return grid;
        }
        const float inf = std::numeric_limits<float>::infinity();
        auto present = [&volume](const size_t i) { return !volume.isMissing(i) && std::isfinite(volume.data[i]); };
        // One axis at a time: x into cells, then y, then z.
        std::vector<float> loX, hiX, loY, hiY;
        gather(volume.dims, 0, grid.cells[0],
            [&](const size_t i) { return present(i) ? volume.data[i] : inf; },
            [&](const size_t i) { return present(i) ? volume.data[i] : -inf; }, loX, hiX);
        const Vec3i sizeX{grid.cells[0], volume.dims[1], volume.dims[2]};
        gather(sizeX, 1, grid.cells[1], [&](const size_t i) { return loX[i]; }, [&](const size_t i) { return hiX[i]; }, loY, hiY);
        const Vec3i sizeY{grid.cells[0], grid.cells[1], volume.dims[2]};
        gather(sizeY, 2, grid.cells[2], [&](const size_t i) { return loY[i]; }, [&](const size_t i) { return hiY[i]; }, grid.lo, grid.hi);
        return grid;
    }

    /// What makes a value show: as the raymarch shader classifies a sample.
    struct VolumeVisibility
    {
        float windowMin = 0.0f, windowMax = 1.0f;
        float density = 1.0f;
        float threshold = 0.0f;             ///< Below this across the window, transparent (the ramp).
        bool alphaFromTransfer = false;     ///< Opacity is the transfer function's alpha, not the ramp.
        bool isosurface = false;            ///< A surface is drawn where the value crosses isovalue.
        float isovalue = 0.0f;

        /// The transfer function's table (rgba for each entry, as it is uploaded), for
        /// alphaFromTransfer. With none, every value is taken to have some alpha.
        void setTransferTable(const std::span<const float> rgba)
        {
            _opaqueBefore.assign(rgba.size() / 4 + 1, 0);
            for (size_t k = 0; k + 1 < _opaqueBefore.size(); ++k) {
                _opaqueBefore[k + 1] = _opaqueBefore[k] + (rgba[k * 4 + 3] > 0.0f ? 1u : 0u);
            }
        }

        /// Whether a sample whose value lies from `lo` to `hi` can put anything on a ray.
        [[nodiscard]] bool visible(const float lo, const float hi) const
        {
            if (!(lo <= hi)) {
                return false;   // no data
            }
            if (isosurface && lo <= isovalue && isovalue <= hi) {
                return true;
            }
            if (!(density > 0.0f)) {
                return false;
            }
            const float scale = 1.0f / std::max(windowMax - windowMin, 1.0e-20f);
            const float s0 = std::clamp((lo - windowMin) * scale, 0.0f, 1.0f);
            const float s1 = std::clamp((hi - windowMin) * scale, 0.0f, 1.0f);
            if (!alphaFromTransfer) {
                return s1 > threshold - 1.0e-5f;
            }
            if (_opaqueBefore.size() < 2) {
                return true;
            }
            // The table's entries a linear lookup from s0 to s1 reads, and one more either side.
            const int n = int(_opaqueBefore.size()) - 1;
            const int first = std::clamp(int(std::floor(s0 * float(n) - 0.5f)) - 1, 0, n - 1);
            const int last = std::clamp(int(std::floor(s1 * float(n) - 0.5f)) + 2, 0, n - 1);
            return _opaqueBefore[size_t(last) + 1] > _opaqueBefore[size_t(first)];
        }

    private:
        std::vector<uint32_t> _opaqueBefore;   // [k]: how many of the entries before k have alpha
    };

    /// Marks (1) the cells of `occupied` where `look` shows something of `ranges`; the others are
    /// left as they are, so several volumes' marks add up. `occupied` has a byte for each cell.
    inline void markVisible(std::vector<uint8_t>& occupied, const VolumeRangeGrid& ranges, const VolumeVisibility& look)
    {
        for (size_t i = 0; i < occupied.size() && i < ranges.size(); ++i) {
            if (!occupied[i] && look.visible(ranges.lo[i], ranges.hi[i])) occupied[i] = 1;
        }
    }
}
