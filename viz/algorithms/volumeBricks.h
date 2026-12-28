// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// A volume cut into bricks, so that only those that show are kept on the GPU. A brick is
// kBrickCells cells a side and holds the samples at both ends, so filtering inside one never
// needs its neighbour. A volume whose visible bricks still do not fit is drawn from a coarser one
// (coarseVolume), the whole of it at one resolution.
//
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "parallel.h"
#include "../bridge/volumeEncoding.h"
#include "../rendering/volumeOccupancy.h"
#include "../volume.h"

namespace vis
{
    inline constexpr int kBrickCells = 32;
    inline constexpr int kBrickSamples = kBrickCells + 1;

    /// Bricks along each axis.
    [[nodiscard]] inline Vec3i brickCounts(const Vec3i& dims)
    {
        Vec3i counts{1, 1, 1};
        for (size_t a = 0; a < 3; ++a) counts[a] = std::max((dims[a] - 1 + kBrickCells - 1) / kBrickCells, 1);
        return counts;
    }

    namespace detail_bricks
    {
        /// The samples along an axis that one coarser sample is the mean of, or a brick's range covers.
        struct Reads { int first, last; };

        /// `to` samples spread evenly over `from`, both ends kept.
        inline std::array<std::vector<Reads>, 3> coarseReads(const Vec3i& from, const Vec3i& to)
        {
            std::array<std::vector<Reads>, 3> reads;
            for (size_t a = 0; a < 3; ++a) {
                const double spacing = to[a] > 1 ? double(from[a] - 1) / double(to[a] - 1) : 1.0;
                for (int i = 0; i < to[a]; ++i) {
                    const double at = i * spacing;
                    const int first = std::clamp(int(std::ceil(at - spacing * 0.5 - 1.0e-9)), 0, from[a] - 1);
                    reads[a].push_back({first, std::clamp(int(std::floor(at + spacing * 0.5 + 1.0e-9)), first, from[a] - 1)});
                }
            }
            return reads;
        }

        /// Of brick b along an axis of n samples: two beyond it, so what a gradient at a sample that
        /// shows reads is in a brick that is kept.
        inline Reads brickReads(const int b, const int n)
        {
            return {std::max(b * kBrickCells - 2, 0), std::min((b + 1) * kBrickCells + 2, n - 1)};
        }

        /// Each sample the mean of those it reads, missing where most of them are.
        inline Volume3D meansOf(const Volume3D& volume, const std::array<std::vector<Reads>, 3>& reads, const Vec3i& dims)
        {
            Volume3D out;
            out.resize(dims);
            const size_t slice = size_t(dims[0]) * size_t(dims[1]);
            std::vector<uint8_t> gaps(slice * size_t(dims[2]), 0);
            parallelFor(size_t(dims[2]), [&](const size_t z) {
                size_t o = z * slice;
                for (int y = 0; y < dims[1]; ++y) {
                    for (int x = 0; x < dims[0]; ++x, ++o) {
                        double sum = 0.0;
                        size_t present = 0, all = 0;
                        for (int k = reads[2][z].first; k <= reads[2][z].last; ++k) {
                            for (int j = reads[1][size_t(y)].first; j <= reads[1][size_t(y)].last; ++j) {
                                size_t i = volume.index(reads[0][size_t(x)].first, j, k);
                                for (int n = reads[0][size_t(x)].first; n <= reads[0][size_t(x)].last; ++n, ++i, ++all) {
                                    if (volume.isMissing(i) || !std::isfinite(volume.data[i])) continue;
                                    sum += volume.data[i];
                                    ++present;
                                }
                            }
                        }
                        gaps[o] = present * 2 < all ? 1 : 0;
                        out.data[o] = present ? float(sum / double(present)) : 0.0f;
                    }
                }
            });
            if (std::any_of(gaps.begin(), gaps.end(), [](const uint8_t g) { return g != 0; })) {
                out.missing = std::move(gaps);
            }
            out.touch();
            return out;
        }
    }

    /// The volume with about every `step`-th sample along each axis, over the same box: each is
    /// the mean of the samples nearest it, missing where most of those are.
    [[nodiscard]] inline Volume3D coarseVolume(const Volume3D& volume, const int step)
    {
        Vec3i dims = volume.dims;
        for (int& n : dims) n = n > 1 ? (n - 2 + step) / step + 1 : 1;
        Volume3D out;
        if (volume.valid()) out = detail_bricks::meansOf(volume, detail_bricks::coarseReads(volume.dims, dims), dims);
        else out.resize(dims);
        out.domain = volume.domain;
        out.quantity = volume.quantity;
        out.unit = volume.unit;
        return out;
    }

    /// The range of the values in and next to each brick (detail_bricks::brickReads).
    [[nodiscard]] inline VolumeRangeGrid brickRanges(const Volume3D& volume)
    {
        VolumeRangeGrid grid;
        grid.cells = brickCounts(volume.dims);
        const size_t nx = size_t(grid.cells[0]), ny = size_t(grid.cells[1]), nz = size_t(grid.cells[2]);
        grid.lo.assign(nx * ny * nz, std::numeric_limits<float>::infinity());
        grid.hi.assign(nx * ny * nz, -std::numeric_limits<float>::infinity());
        const auto span = [&volume](const size_t b, const size_t a) {
            return detail_bricks::brickReads(int(b), volume.dims[a]);
        };
        parallelFor(nx * ny * nz, [&](const size_t b) {
            const auto [x0, x1] = span(b % nx, 0);
            const auto [y0, y1] = span(b / nx % ny, 1);
            const auto [z0, z1] = span(b / (nx * ny), 2);
            float lo = grid.lo[b], hi = grid.hi[b];
            for (int z = z0; z <= z1; ++z) {
                for (int y = y0; y <= y1; ++y) {
                    size_t i = volume.index(x0, y, z);
                    for (int x = x0; x <= x1; ++x, ++i) {
                        const float v = volume.data[i];
                        if (volume.isMissing(i) || !std::isfinite(v)) continue;
                        lo = std::min(lo, v);
                        hi = std::max(hi, v);
                    }
                }
            }
            grid.lo[b] = lo;
            grid.hi[b] = hi;
        }, 8);
        return grid;
    }

    /// Bricks that show under a look, in order.
    [[nodiscard]] inline std::vector<uint32_t> visibleBricks(const VolumeRangeGrid& ranges, const VolumeVisibility& look)
    {
        std::vector<uint32_t> out;
        for (size_t b = 0; b < ranges.size(); ++b) {
            if (look.visible(ranges.lo[b], ranges.hi[b])) out.push_back(uint32_t(b));
        }
        return out;
    }

    /// The bricks along each axis of the smallest texture found for `count` of them; zero when
    /// none within `maxSide` samples a side holds them.
    [[nodiscard]] inline Vec3i atlasLayout(const size_t count, const int maxSide)
    {
        const size_t most = size_t(maxSide / kBrickSamples);
        const size_t n = std::max<size_t>(count, 1);
        if (most == 0 || n > most * most * most) {
            return {0, 0, 0};
        }
        const size_t x = std::min(most, size_t(std::ceil(std::cbrt(double(n)) - 1.0e-9)));
        const size_t y = std::min(most, std::max<size_t>(x, (n + x * most - 1) / (x * most)));
        const size_t z = (n + x * y - 1) / (x * y);
        if (z <= most) {
            return {int(x), int(y), int(z)};
        }
        return {int(most), int(most), int((n + most * most - 1) / (most * most))};
    }

    [[nodiscard]] inline size_t atlasSamples(const Vec3i& layout)
    {
        return size_t(layout[0]) * size_t(layout[1]) * size_t(layout[2]) * size_t(kBrickSamples) * kBrickSamples * kBrickSamples;
    }

    struct PackedBricks
    {
        Vec3i layout{0, 0, 0};          ///< Bricks along the atlas's axes; kBrickSamples texels each.
        std::vector<uint8_t> texels;
        /// Four floats for each of the volume's bricks: the texel its first sample is at and 1, or,
        /// for one that is not kept, a value inside its range and 0.
        std::vector<float> index;
    };

    /// Copies the listed bricks of the volume into an atlas laid out as `layout`.
    [[nodiscard]] inline PackedBricks packBricks(const Volume3D& volume, const VolumeRangeGrid& ranges, const std::span<const uint32_t> bricks,
        const Vec3i& layout, const VolumePrecision precision, const VolumeDecode& decode)
    {
        PackedBricks out;
        out.layout = layout;
        out.index.resize(ranges.size() * 4, 0.0f);
        for (size_t b = 0; b < ranges.size(); ++b) {
            out.index[b * 4] = ranges.lo[b] <= ranges.hi[b] ? ranges.lo[b] * 0.5f + ranges.hi[b] * 0.5f : kVolumeMissingValue;
        }
        const size_t bytes = bytesPerSample(precision);
        const size_t rowTexels = size_t(layout[0]) * kBrickSamples, sliceTexels = rowTexels * size_t(layout[1]) * kBrickSamples;
        out.texels.assign(atlasSamples(layout) * bytes, 0);
        const size_t nx = size_t(ranges.cells[0]), ny = size_t(ranges.cells[1]);
        parallelFor(bricks.size(), [&](const size_t k) {
            const size_t b = bricks[k];
            const int from[3] = {int(b % nx) * kBrickCells, int(b / nx % ny) * kBrickCells, int(b / (nx * ny)) * kBrickCells};
            const size_t slot[3] = {k % size_t(layout[0]) * kBrickSamples, k / size_t(layout[0]) % size_t(layout[1]) * kBrickSamples,
                k / (size_t(layout[0]) * size_t(layout[1])) * kBrickSamples};
            for (size_t a = 0; a < 3; ++a) out.index[b * 4 + a] = float(slot[a]);
            out.index[b * 4 + 3] = 1.0f;
            // Past the volume's end the last sample repeats.
            const std::vector<uint8_t> encoded = encodeSamples(size_t(kBrickSamples) * kBrickSamples * kBrickSamples, precision, decode,
                [&](const size_t i) {
                    const int x = std::min(from[0] + int(i % kBrickSamples), volume.dims[0] - 1);
                    const int y = std::min(from[1] + int(i / kBrickSamples % kBrickSamples), volume.dims[1] - 1);
                    const int z = std::min(from[2] + int(i / (kBrickSamples * kBrickSamples)), volume.dims[2] - 1);
                    const size_t at = volume.index(x, y, z);
                    return volume.isMissing(at) ? kVolumeMissingValue : volume.data[at];
                });
            for (size_t z = 0; z < size_t(kBrickSamples); ++z) {
                for (size_t y = 0; y < size_t(kBrickSamples); ++y) {
                    const size_t to = (slot[2] + z) * sliceTexels + (slot[1] + y) * rowTexels + slot[0];
                    std::memcpy(out.texels.data() + to * bytes, encoded.data() + (z * kBrickSamples + y) * kBrickSamples * bytes, kBrickSamples * bytes);
                }
            }
        });
        return out;
    }

    /// What is made of a volume for a look and a budget: its level and the bricks kept.
    struct BrickPlan
    {
        int level = 0;                          ///< The volume has every 2^level-th sample.
        std::shared_ptr<const Volume3D> volume; ///< At that level.
        VolumeRangeGrid ranges;
        std::vector<uint32_t> bricks;
        Vec3i layout{1, 1, 1};
    };

    /// The levels made so far of one volume, for the next plan.
    struct BrickLevels
    {
        struct Level
        {
            std::shared_ptr<const Volume3D> volume;
            VolumeRangeGrid ranges;
        };
        std::vector<Level> levels;

        /// The finest level whose visible bricks take at most `budgetBytes` (one brick always fits).
        [[nodiscard]] BrickPlan plan(const std::shared_ptr<const Volume3D>& volume, const VolumeVisibility& look, const size_t sampleBytes,
            const size_t budgetBytes, const int maxSide)
        {
            for (size_t level = 0;; ++level) {
                if (level == levels.size()) {
                    Level next;
                    next.volume = level == 0 ? volume : std::make_shared<Volume3D>(coarseVolume(*levels.back().volume, 2));
                    next.ranges = brickRanges(*next.volume);
                    levels.push_back(std::move(next));
                }
                const Level& now = levels[level];
                std::vector<uint32_t> bricks = visibleBricks(now.ranges, look);
                const Vec3i layout = atlasLayout(bricks.size(), maxSide);
                if ((layout[0] > 0 && atlasSamples(layout) * sampleBytes <= budgetBytes) || now.ranges.size() == 1) {
                    return {int(level), now.volume, now.ranges, std::move(bricks), layout[0] > 0 ? layout : Vec3i{1, 1, 1}};
                }
            }
        }
    };
}
