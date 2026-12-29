// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// The levels of a volume read in parts (volumeDetail.h). Sample i of level k stands at sample
// i * 2^k of the full volume, so a coarse brick covers whole finer ones. The last one may stand
// past the end, where the volume's last sample repeats.
//
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "parallel.h"
#include "volumeBricks.h"
#include "../volumeDetail.h"

namespace vis
{
    [[nodiscard]] inline Vec3i levelDims(Vec3i dims, const int level)
    {
        const int64_t step = int64_t{1} << level;
        for (int& n : dims) n = n > 1 ? int((n - 2 + step) / step) + 1 : 1;
        return dims;
    }

    namespace detail_bricks
    {
        /// How far around its place a sample of a level is the mean.
        inline int64_t reach(const int level, const bool nearest) { return level > 0 && !nearest ? int64_t{1} << (level - 1) : 0; }

        inline std::array<std::vector<Reads>, 3> levelReads(const Vec3i& dims, const int level, const bool nearest)
        {
            std::array<std::vector<Reads>, 3> out;
            const Vec3i to = levelDims(dims, level);
            const int64_t half = reach(level, nearest);
            for (size_t a = 0; a < 3; ++a) {
                const int64_t last = dims[a] - 1;
                for (int64_t i = 0; i < to[a]; ++i) {
                    const int64_t at = i << level;
                    out[a].push_back({int(std::clamp(at - half, int64_t{0}, last)), int(std::min(at + half, last))});
                }
            }
            return out;
        }

        inline std::array<std::vector<Reads>, 3> rangeReads(const Vec3i& dims)
        {
            std::array<std::vector<Reads>, 3> out;
            const Vec3i counts = brickCounts(dims);
            for (size_t a = 0; a < 3; ++a) for (int b = 0; b < counts[a]; ++b) out[a].push_back(brickReads(b, dims[a]));
            return out;
        }

        /// The outputs that read each input: [first, last], with first > last for none.
        inline std::vector<Reads> readers(const std::vector<Reads>& reads, const int inputs)
        {
            std::vector<Reads> out(size_t(inputs), Reads{std::numeric_limits<int>::max(), -1});
            for (int i = 0; i < int(reads.size()); ++i) {
                for (int n = reads[size_t(i)].first; n <= reads[size_t(i)].last; ++n) {
                    out[size_t(n)].first = std::min(out[size_t(n)].first, i);
                    out[size_t(n)].last = std::max(out[size_t(n)].last, i);
                }
            }
            return out;
        }

        /// Gathers a volume that arrives in slabs along z: reduce() each slice, then merge() the slab.
        /// Cell gives what an output keeps, how a sample joins it, and how two join.
        template <class Cell>
        class SlabGather
        {
        public:
            SlabGather(const Vec3i& dims, std::array<std::vector<Reads>, 3> reads)
                : _reads(std::move(reads)), _nx(size_t(dims[0])), _ny(size_t(dims[1])), _intoY(readers(_reads[1], dims[1])),
                  _outX(_reads[0].size()), _plane(_reads[0].size() * _reads[1].size()) {}

            void begin(const int first, const int count)
            {
                _first = first;
                _count = count;
                _slices.assign(size_t(count) * _plane, Cell{});
            }

            /// Slice `k` of the slab; slices may come from several threads.
            void reduce(const int k, const float* slice)
            {
                Cell* const out = _slices.data() + size_t(k) * _plane;
                std::vector<Cell> row(_outX);
                for (size_t y = 0; y < _ny; ++y, slice += _nx) {
                    if (_intoY[y].first > _intoY[y].last) continue;
                    for (size_t x = 0; x < _outX; ++x) {
                        Cell cell;
                        for (int i = _reads[0][x].first; i <= _reads[0][x].last; ++i) cell.add(slice[i]);
                        row[x] = cell;
                    }
                    for (int j = _intoY[y].first; j <= _intoY[y].last; ++j) {
                        Cell* const to = out + size_t(j) * _outX;
                        for (size_t x = 0; x < _outX; ++x) to[x].join(row[x]);
                    }
                }
            }

            /// `done(z, cells)` for each output plane that has all its slices.
            template <class Done>
            void merge(const Done& done)
            {
                const int end = _first + _count;
                std::vector<int> touched;
                for (int z = 0; z < int(_reads[2].size()); ++z) {
                    if (_reads[2][size_t(z)].first < end && _reads[2][size_t(z)].last >= _first) {
                        touched.push_back(z);
                        _open.try_emplace(z, _plane, Cell{});
                    }
                }
                parallelFor(touched.size(), [&](const size_t n) {
                    const Reads r = _reads[2][size_t(touched[n])];
                    std::vector<Cell>& cells = _open.find(touched[n])->second;
                    for (int s = std::max(r.first, _first); s <= std::min(r.last, end - 1); ++s) {
                        const Cell* const from = _slices.data() + size_t(s - _first) * _plane;
                        for (size_t i = 0; i < _plane; ++i) cells[i].join(from[i]);
                    }
                    if (r.last < end) done(touched[n], cells);
                });
                std::erase_if(_open, [&](const auto& plane) { return _reads[2][size_t(plane.first)].last < end; });
            }

            [[nodiscard]] const std::array<std::vector<Reads>, 3>& reads() const { return _reads; }

        private:
            std::array<std::vector<Reads>, 3> _reads;
            size_t _nx, _ny;
            std::vector<Reads> _intoY;
            size_t _outX, _plane;
            int _first = 0, _count = 0;
            std::vector<Cell> _slices;
            std::map<int, std::vector<Cell>> _open;
        };

        /// As SlabGather, of boxes in any order: every output is kept until the end.
        template <class Cell>
        class BoxGather
        {
        public:
            BoxGather(const Vec3i& dims, std::array<std::vector<Reads>, 3> reads)
                : _reads(std::move(reads)), _into{readers(_reads[0], dims[0]), readers(_reads[1], dims[1]), readers(_reads[2], dims[2])},
                  _nx(_reads[0].size()), _plane(_nx * _reads[1].size()), _cells(_plane * _reads[2].size()) {}

            /// How far apart two samples of one output stand along x or y.
            [[nodiscard]] int span() const
            {
                int most = 0;
                for (size_t a = 0; a < 2; ++a) for (const Reads& r : _reads[a]) most = std::max(most, r.last - r.first);
                return most;
            }

            /// Boxes over span() apart may come from several threads.
            void add(const Vec3i& first, const Vec3i& count, const float* samples)
            {
                int from = std::numeric_limits<int>::max(), to = -1;
                for (int i = first[0]; i < first[0] + count[0]; ++i) {
                    from = std::min(from, _into[0][size_t(i)].first);
                    to = std::max(to, _into[0][size_t(i)].last);
                }
                if (from > to) return;
                std::vector<Cell> row(size_t(to - from) + 1);
                for (int k = first[2]; k < first[2] + count[2]; ++k) {
                    const Reads z = _into[2][size_t(k)];
                    for (int j = first[1]; j < first[1] + count[1]; ++j, samples += count[0]) {
                        const Reads y = _into[1][size_t(j)];
                        if (z.first > z.last || y.first > y.last) continue;
                        for (int x = from; x <= to; ++x) {
                            const Reads r = _reads[0][size_t(x)];
                            Cell cell;
                            for (int i = std::max(r.first, first[0]); i <= std::min(r.last, first[0] + count[0] - 1); ++i) cell.add(samples[i - first[0]]);
                            row[size_t(x - from)] = cell;
                        }
                        for (int oz = z.first; oz <= z.last; ++oz) for (int oy = y.first; oy <= y.last; ++oy) {
                            Cell* const out = &_cells[size_t(oz) * _plane + size_t(oy) * _nx + size_t(from)];
                            for (size_t x = 0; x < row.size(); ++x) out[x].join(row[x]);
                        }
                    }
                }
            }

            [[nodiscard]] std::span<const Cell> plane(const size_t z) const { return std::span(_cells).subspan(z * _plane, _plane); }
            [[nodiscard]] size_t planes() const { return _reads[2].size(); }
            [[nodiscard]] const std::array<std::vector<Reads>, 3>& reads() const { return _reads; }

        private:
            std::array<std::vector<Reads>, 3> _reads, _into;
            size_t _nx, _plane;
            std::vector<Cell> _cells;
        };

        struct MeanCell
        {
            float sum = 0.0f;
            uint32_t present = 0;

            void add(const float v)
            {
                const bool there = std::isfinite(v);
                sum += there ? v : 0.0f;
                present += there ? 1u : 0u;
            }
            void join(const MeanCell& other)
            {
                sum += other.sum;
                present += other.present;
            }
        };

        struct RangeCell
        {
            float lo = std::numeric_limits<float>::infinity(), hi = -std::numeric_limits<float>::infinity();

            void add(const float v)
            {
                const bool there = std::isfinite(v);
                lo = there && v < lo ? v : lo;
                hi = there && v > hi ? v : hi;
            }
            void join(const RangeCell& other)
            {
                lo = std::min(lo, other.lo);
                hi = std::max(hi, other.hi);
            }
        };

        inline int count(const Reads& r) { return r.last - r.first + 1; }

        /// The means of a plane, into slice z of a volume and its gaps.
        inline void storeMeans(const std::array<std::vector<Reads>, 3>& reads, const int z, const std::span<const MeanCell> cells, Volume3D& out,
            std::vector<uint8_t>& gaps)
        {
            size_t o = size_t(z) * cells.size(), i = 0;
            for (const Reads& y : reads[1]) {
                for (const Reads& x : reads[0]) {
                    const size_t all = size_t(count(x)) * size_t(count(y)) * size_t(count(reads[2][size_t(z)]));
                    const MeanCell& cell = cells[i++];
                    out.data[o] = cell.present ? cell.sum / float(cell.present) : 0.0f;
                    gaps[o++] = size_t(cell.present) * 2 < all ? 1 : 0;
                }
            }
        }

        /// The mean of a box of samples, NaN where most are missing.
        inline float boxMean(const float* const first, const size_t row, const size_t slice, const int nx, const int ny, const int nz)
        {
            double sum = 0.0;
            size_t present = 0;
            for (int k = 0; k < nz; ++k) for (int l = 0; l < ny; ++l) {
                const float* v = first + size_t(k) * slice + size_t(l) * row;
                for (int m = 0; m < nx; ++m, ++v) {
                    if (!std::isfinite(*v)) continue;
                    sum += *v;
                    ++present;
                }
            }
            const size_t all = size_t(nx) * size_t(ny) * size_t(nz);
            return present * 2 < all || present == 0 ? std::numeric_limits<float>::quiet_NaN() : float(sum / double(present));
        }

        inline void settleGaps(Volume3D& v, std::vector<uint8_t>&& gaps)
        {
            if (std::any_of(gaps.begin(), gaps.end(), [](const uint8_t g) { return g != 0; })) v.missing = std::move(gaps);
            v.touch();
        }
    }

    /// The next level of one already in memory.
    [[nodiscard]] inline Volume3D nextLevel(const Volume3D& volume, const bool nearest = false)
    {
        Volume3D out = detail_bricks::meansOf(volume, detail_bricks::levelReads(volume.dims, 1, nearest), levelDims(volume.dims, 1));
        out.domain = volume.domain;
        return out;
    }

    /// Reads the whole of `detail` once, in slabs or as it sweeps, and returns its overview: every 2nd, 4th,
    /// ... sample, the first that is at most `maxSamples`, over the same box. Fills in the rest of
    /// `detail` on the way, which takes a little more than the same memory again (four times it while
    /// a detail sweeps). Null when it cannot be read, or an axis has fewer than two samples.
    [[nodiscard]] inline std::shared_ptr<Volume3D> makeOverview(const std::shared_ptr<VolumeDetail>& detail, const size_t maxSamples)
    {
        using namespace detail_bricks;
        constexpr size_t kSlabSamples = size_t{1} << 26, kRootBricks = 64;
        VolumeDetail& d = *detail;
        if (d.dims[0] < 2 || d.dims[1] < 2 || d.dims[2] < 2) return nullptr;
        const auto samples = [](const Vec3i& n) { return size_t(n[0]) * size_t(n[1]) * size_t(n[2]); };
        int level = 1;
        while (level < 30 && samples(levelDims(d.dims, level)) > std::max<size_t>(maxSamples, 8)) ++level;

        auto overview = std::make_shared<Volume3D>();
        overview->resize(levelDims(d.dims, level));
        overview->domain = d.domain;
        d.coarseLevel = level;
        d.coarse.assign(1, {});
        Volume3D& coarse = d.coarse.front();
        coarse.resize(levelDims(d.dims, level));
        coarse.domain = d.domain;
        for (size_t a = 0; a < 3; ++a) {
            overview->spacing[a] = (d.domain.max[a] - d.domain.min[a]) / float(overview->dims[a] - 1);
        }
        std::vector<uint8_t> gaps(overview->data.size(), 0), coarseGaps(coarse.data.size(), 0);
        d.ranges.cells = brickCounts(d.dims);
        d.ranges.lo.assign(samples(d.ranges.cells), 0.0f);
        d.ranges.hi.assign(d.ranges.lo.size(), 0.0f);

        auto even = coarseReads(d.dims, overview->dims);
        if (d.nearest) for (auto& axis : even) for (Reads& r : axis) r.first = r.last = (r.first + r.last) / 2;
        const auto storeRanges = [&d](const int out, const std::span<const RangeCell> cells) {
            for (size_t i = 0; i < cells.size(); ++i) {
                d.ranges.lo[size_t(out) * cells.size() + i] = cells[i].lo;
                d.ranges.hi[size_t(out) * cells.size() + i] = cells[i].hi;
            }
        };
        d.gaps = false;
        if (d.sweeps) {
            BoxGather<MeanCell> over(d.dims, std::move(even)), exact(d.dims, levelReads(d.dims, level, d.nearest));
            BoxGather<RangeCell> ranges(d.dims, rangeReads(d.dims));
            std::mutex mutex;
            size_t present = 0;
            const bool done = d.sweep(std::max({over.span(), exact.span(), ranges.span()}), [&](const Vec3i& first, const Vec3i& n, const float* box) {
                over.add(first, n, box);
                exact.add(first, n, box);
                ranges.add(first, n, box);
                const auto here = std::count_if(box, box + samples(n), [](const float v) { return std::isfinite(v); });
                const std::lock_guard lock(mutex);
                present += size_t(here);
            });
            if (!done) return nullptr;
            d.gaps = present < size_t(d.dims[0]) * size_t(d.dims[1]) * size_t(d.dims[2]);
            parallelFor(over.planes(), [&](const size_t z) { storeMeans(over.reads(), int(z), over.plane(z), *overview, gaps); });
            parallelFor(exact.planes(), [&](const size_t z) { storeMeans(exact.reads(), int(z), exact.plane(z), coarse, coarseGaps); });
            for (size_t z = 0; z < ranges.planes(); ++z) storeRanges(int(z), ranges.plane(z));
        } else {
            SlabGather<MeanCell> over(d.dims, std::move(even)), exact(d.dims, levelReads(d.dims, level, d.nearest));
            SlabGather<RangeCell> ranges(d.dims, rangeReads(d.dims));
            const size_t slice = size_t(d.dims[0]) * size_t(d.dims[1]);
            const int chunk = std::max(d.slabDepth, 1);
            int depth = int(std::clamp<size_t>(kSlabSamples / slice, 1, size_t(d.dims[2])));
            if (depth > chunk) depth -= depth % chunk;
            std::vector<float> slab(size_t(depth) * slice);
            std::vector<uint8_t> holes(size_t(depth), 0);
            for (int z = 0; z < d.dims[2]; z += depth) {
                const int now = std::min(depth, d.dims[2] - z);
                if (!d.read({0, 0, z}, {d.dims[0], d.dims[1], now}, std::span(slab).first(size_t(now) * slice))) return nullptr;
                over.begin(z, now);
                exact.begin(z, now);
                ranges.begin(z, now);
                parallelFor(size_t(now), [&](const size_t k) {
                    const float* const from = slab.data() + k * slice;
                    over.reduce(int(k), from);
                    exact.reduce(int(k), from);
                    ranges.reduce(int(k), from);
                    if (!holes[k]) holes[k] = std::all_of(from, from + slice, [](const float v) { return std::isfinite(v); }) ? 0 : 1;
                });
                d.gaps = d.gaps || std::find(holes.begin(), holes.end(), 1) != holes.end();
                over.merge([&](const int out, const std::vector<MeanCell>& cells) { storeMeans(over.reads(), out, cells, *overview, gaps); });
                exact.merge([&](const int out, const std::vector<MeanCell>& cells) { storeMeans(exact.reads(), out, cells, coarse, coarseGaps); });
                ranges.merge(storeRanges);
            }
        }
        settleGaps(*overview, std::move(gaps));
        settleGaps(coarse, std::move(coarseGaps));
        while (samples(brickCounts(d.coarse.back().dims)) > kRootBricks) {
            Volume3D next = nextLevel(d.coarse.back(), d.nearest);
            d.coarse.push_back(std::move(next));
        }
        d.min = std::numeric_limits<float>::infinity();
        d.max = -d.min;
        for (size_t b = 0; b < d.ranges.size(); ++b) {
            d.min = std::min(d.min, d.ranges.lo[b]);
            d.max = std::max(d.max, d.ranges.hi[b]);
        }
        if (d.min > d.max) d.min = d.max = 0.0f;
        overview->detail = detail;
        return overview;
    }

    /// The samples of `count` neighbouring bricks at `level` from `first` on, x fastest, each kBrickSamples
    /// a side, missing ones kVolumeMissingValue; empty when they cannot be read. Read as one box: a file
    /// gives that sooner than one brick after another.
    [[nodiscard]] inline std::vector<std::vector<float>> readBricks(const VolumeDetail& detail, const int level, const Vec3i& first,
        const Vec3i& count = {1, 1, 1})
    {
        using namespace detail_bricks;
        constexpr size_t kSide = size_t(kBrickSamples);
        const Vec3i dims = levelDims(detail.dims, level);
        std::array<std::vector<Reads>, 3> reads;    // of each sample along each axis; bricks share their last
        Vec3i from{}, size{};
        const bool inMemory = level >= detail.coarseLevel;
        const int64_t half = inMemory ? 0 : reach(level, detail.nearest);
        for (size_t a = 0; a < 3; ++a) {
            const int64_t last = detail.dims[a] - 1;
            for (int i = 0; i <= count[a] * kBrickCells; ++i) {
                const int at = std::min(first[a] * kBrickCells + i, dims[a] - 1);
                if (inMemory) reads[a].push_back({at, at});
                else reads[a].push_back({int(std::clamp((int64_t(at) << level) - half, int64_t{0}, last)), int(std::min((int64_t(at) << level) + half, last))});
            }
            from[a] = reads[a].front().first;
            size[a] = reads[a].back().last - from[a] + 1;
        }
        const size_t row = size_t(size[0]), slice = row * size_t(size[1]);
        std::vector<float> box;
        if (!inMemory) {
            box.resize(slice * size_t(size[2]));
            if (!detail.read(from, size, box)) return {};
        }

        const size_t bricks = size_t(count[0]) * size_t(count[1]) * size_t(count[2]);
        std::vector<std::vector<float>> out(bricks, std::vector<float>(kSide * kSide * kSide));
        parallelFor(bricks * kSide, [&](const size_t n) {
            const size_t b = n / kSide, z = n % kSide;
            const size_t bx = b % size_t(count[0]), by = b / size_t(count[0]) % size_t(count[1]), bz = b / (size_t(count[0]) * size_t(count[1]));
            const Reads* const xs = reads[0].data() + bx * size_t(kBrickCells);
            const Reads* const ys = reads[1].data() + by * size_t(kBrickCells);
            const Reads zs = reads[2][bz * size_t(kBrickCells) + z];
            float* to = out[b].data() + z * kSide * kSide;
            for (size_t j = 0; j < kSide; ++j) {
                if (inMemory) {
                    const Volume3D& coarse = detail.coarse[size_t(level - detail.coarseLevel)];
                    for (size_t i = 0; i < kSide; ++i) {
                        const size_t at = coarse.index(xs[i].first, ys[j].first, zs.first);
                        *to++ = coarse.isMissing(at) ? kVolumeMissingValue : coarse.data[at];
                    }
                    continue;
                }
                const float* const line = box.data() + size_t(zs.first - from[2]) * slice + size_t(ys[j].first - from[1]) * row;
                if (level == 0) {
                    for (size_t i = 0; i < kSide; ++i) {
                        const float v = line[xs[i].first - from[0]];
                        *to++ = std::isfinite(v) ? v : kVolumeMissingValue;
                    }
                    continue;
                }
                for (size_t i = 0; i < kSide; ++i) {
                    const float v = boxMean(line + size_t(xs[i].first - from[0]), row, slice, detail_bricks::count(xs[i]), detail_bricks::count(ys[j]),
                        detail_bricks::count(zs));
                    *to++ = std::isfinite(v) ? v : kVolumeMissingValue;
                }
            }
        }, level > 0 && !inMemory ? 2 : 4 * kSide);
        return out;
    }

    /// Any box of a level's samples, x fastest, missing ones NaN; false when it cannot be read. `scratch`
    /// is kept between calls to save allocating it.
    [[nodiscard]] inline bool readLevel(const VolumeDetail& detail, const int level, const Vec3i& first, const Vec3i& count, std::vector<float>& out,
        std::vector<float>& scratch)
    {
        using namespace detail_bricks;
        const size_t nx = size_t(count[0]), ny = size_t(count[1]), nz = size_t(count[2]);
        out.resize(nx * ny * nz);
        if (level == 0) return detail.read(first, count, out);
        if (level >= detail.coarseLevel) {
            const Volume3D& coarse = detail.coarse[size_t(level - detail.coarseLevel)];
            float* to = out.data();
            for (int z = 0; z < count[2]; ++z) for (int y = 0; y < count[1]; ++y) {
                const size_t at = coarse.index(first[0], first[1] + y, first[2] + z);
                for (size_t x = 0; x < nx; ++x) *to++ = coarse.isMissing(at + x) ? std::numeric_limits<float>::quiet_NaN() : coarse.data[at + x];
            }
            return true;
        }
        std::array<std::vector<Reads>, 3> reads;
        Vec3i from{}, size{};
        const int64_t half = reach(level, detail.nearest);
        for (size_t a = 0; a < 3; ++a) {
            const int64_t last = detail.dims[a] - 1;
            for (int i = first[a]; i < first[a] + count[a]; ++i) {
                reads[a].push_back({int(std::clamp((int64_t(i) << level) - half, int64_t{0}, last)), int(std::min((int64_t(i) << level) + half, last))});
            }
            from[a] = reads[a].front().first;
            size[a] = reads[a].back().last - from[a] + 1;
        }
        const size_t row = size_t(size[0]), slice = row * size_t(size[1]);
        scratch.resize(slice * size_t(size[2]));
        if (!detail.read(from, size, scratch)) return false;
        float* to = out.data();
        for (const Reads& z : reads[2]) for (const Reads& y : reads[1]) {
            const float* const line = scratch.data() + size_t(z.first - from[2]) * slice + size_t(y.first - from[1]) * row;
            for (const Reads& x : reads[0]) {
                *to++ = boxMean(line + size_t(x.first - from[0]), row, slice, detail_bricks::count(x), detail_bricks::count(y), detail_bricks::count(z));
            }
        }
        return true;
    }

    /// One of them; empty when it cannot be read.
    [[nodiscard]] inline std::vector<float> readBrick(const VolumeDetail& detail, const int level, const Vec3i& brick)
    {
        auto one = readBricks(detail, level, brick);
        return one.empty() ? std::vector<float>{} : std::move(one.front());
    }

    /// The ranges of a detailed volume over other cells, as volumeRangeGrid() has them (or wider).
    [[nodiscard]] inline VolumeRangeGrid detailRangeGrid(const VolumeDetail& detail, const Vec3i& cells)
    {
        VolumeRangeGrid out;
        out.cells = cells;
        std::array<std::vector<detail_bricks::Reads>, 3> reads;
        for (size_t a = 0; a < 3; ++a) {
            for (int c = 0; c < cells[a]; ++c) {
                const auto [first, last] = detail_occupancy::samplesOfCell(c, cells[a], detail.dims[a]);
                const int most = detail.ranges.cells[a] - 1;
                reads[a].push_back({std::min(first / kBrickCells, most), std::min(last / kBrickCells, most)});
            }
        }
        for (const auto& z : reads[2]) for (const auto& y : reads[1]) for (const auto& x : reads[0]) {
            detail_bricks::RangeCell cell;
            for (int k = z.first; k <= z.last; ++k) for (int j = y.first; j <= y.last; ++j) for (int i = x.first; i <= x.last; ++i) {
                const size_t b = (size_t(k) * size_t(detail.ranges.cells[1]) + size_t(j)) * size_t(detail.ranges.cells[0]) + size_t(i);
                cell.join({detail.ranges.lo[b], detail.ranges.hi[b]});
            }
            out.lo.push_back(cell.lo);
            out.hi.push_back(cell.hi);
        }
        return out;
    }
}
