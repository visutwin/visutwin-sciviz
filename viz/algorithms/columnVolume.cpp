// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 29.12.2026
//
#include "columnVolume.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <optional>
#include <utility>

#include "columnResampling.h"
#include "parallel.h"

namespace vis
{
    namespace
    {
        using namespace detail_columns;

        constexpr size_t kBoxSamples = size_t{1} << 24;         // for one read, if it can be cut
        constexpr int kBlock = 16;                              // columns a side whose heights are bounded together
        constexpr float kNone = std::numeric_limits<float>::quiet_NaN();
        constexpr double kInf = std::numeric_limits<double>::infinity();

        struct Bounds
        {
            double lo = kInf, hi = -kInf;

            void add(const double v)
            {
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            void join(const Bounds& b)
            {
                lo = std::min(lo, b.lo);
                hi = std::max(hi, b.hi);
            }
        };

        bool finite(const double x, const double y) { return std::isfinite(x) && std::isfinite(y); }
    }

    struct ColumnLayout
    {
        Vec3i grid;                     ///< Samples along i, j and k.
        std::vector<double> x, y;       ///< NaN for a column without heights.
        Vec3d origin{};
        Bounds z;
        bool up = true;
        Lattice lattice;
        std::vector<Foot> feet;         ///< Of each column of the lattice.
    };

    namespace
    {
        class ColumnVolume final : public VolumeDetail
        {
        public:
            ColumnVolume(std::shared_ptr<ColumnSource> source, const Resampling how) : _source(std::move(source)), _grid(_source->dims), _how(how)
            {
                nearest = how == Resampling::Nearest;
                sweeps = true;
                _blocks = {(_grid[0] + kBlock - 1) / kBlock, (_grid[1] + kBlock - 1) / kBlock};
            }

            /// Why not, or empty.
            std::string prepare(const Vec3i& wanted, const std::shared_ptr<const ColumnLayout>& given, const bool wider)
            {
                _x = std::move(_source->x);
                _y = std::move(_source->y);
                const size_t layer = size_t(_grid[0]) * size_t(_grid[1]);
                if (_grid[0] < 2 || _grid[1] < 2 || _grid[2] < 2 || layer >= UINT32_MAX || _x.size() != layer || _y.size() != layer) {
                    return "not a grid of columns";
                }
                _bounds.assign(size_t(_blocks[0]) * size_t(_blocks[1]) * size_t(_grid[2]), {});
                const bool same = given && given->grid == _grid && stand(*given) && (wanted == Vec3i{0, 0, 0} || wanted == given->lattice.dims);
                if (same && !wider) {
                    _layout = given;
                    dims = _layout->lattice.dims;
                    domain = _layout->lattice.box;
                    return {};
                }

                auto made = std::make_shared<ColumnLayout>();
                ColumnLayout& l = *made;
                l.grid = _grid;
                std::vector<float> thickness;
                Bounds box[3];
                if (std::string why = scan(l, thickness, box); !why.empty()) return why;
                if (!(box[0].lo < box[0].hi) || !(box[1].lo < box[1].hi)) return "the coordinates place nothing";
                if (same) {
                    // As far again as they went, not to be left at the next step.
                    if (box[2].lo < given->z.lo) box[2].lo -= given->z.lo - box[2].lo;
                    if (box[2].hi > given->z.hi) box[2].hi += box[2].hi - given->z.hi;
                    box[2].join(given->z);
                }
                l.z = box[2];
                domain.origin = l.origin = pointsOrigin({box[0].lo, box[1].lo, box[2].lo}, {box[0].hi, box[1].hi, box[2].hi}, _grid);
                for (size_t a = 0; a < 3; ++a) {
                    domain.min[a] = float(box[a].lo - l.origin[a]);
                    domain.max[a] = float(box[a].hi - l.origin[a]);
                }
                dims = wanted == Vec3i{0, 0, 0} ? columnDims(_grid, domain, std::move(thickness), size_t{1} << 38) : wanted;
                if (dims[0] < 2 || dims[1] < 2 || dims[2] < 2) return "a volume needs two samples along each axis";
                l.lattice = Lattice(domain, dims);
                if (!(l.lattice.step[0] > 0.0f) || !(l.lattice.step[1] > 0.0f)) return "the coordinates place nothing";
                l.x = std::move(_x);
                l.y = std::move(_y);
                l.feet = feetOf(size_t(_grid[0]), size_t(_grid[1]), [&](const size_t c) {
                    return Vec3f{float(l.x[c] - l.origin[0]), float(l.y[c] - l.origin[1]), 0.0f};
                }, l.lattice);
                if (l.feet.empty()) return "the grid lies over itself";
                _layout = std::move(made);
                _x = _y = {};
                _scanned = true;
                return {};
            }

            [[nodiscard]] const std::shared_ptr<const ColumnLayout>& layout() const { return _layout; }

            [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, const std::span<float> out) const override
            {
                std::fill(out.begin(), out.end(), kNone);
                return fill(first, count, out.data(), size_t(count[0]), size_t(count[0]) * size_t(count[1]));
            }

            /// Reads some layers while it goes through those before them.
            [[nodiscard]] bool sweep(const int apart, const Take& take) const override
            {
                const size_t row = size_t(_grid[0]), layer = row * size_t(_grid[1]);
                const int nz = _grid[2], most = layersAtOnce();
                // The last layer of the ones before comes first.
                struct Layers { std::vector<float> z, values; };
                std::vector<double> heights(size_t(most + 1) * layer);
                std::array<Layers, 2> held;
                for (Layers& l : held) {
                    l.z.resize(heights.size());
                    l.values.resize(heights.size());
                }
                const bool check = !_scanned;
                Scan scan;
                const auto fetch = [&](Layers& to, const int first) {
                    const int now = std::min(most, nz - first);
                    const Vec3i begin{0, 0, first}, n{_grid[0], _grid[1], now};
                    const size_t samples = size_t(now) * layer;
                    if (first > 0) std::copy_n(heights.begin() + std::ptrdiff_t(size_t(most) * layer), layer, heights.begin());
                    if (!_source->heights(begin, n, std::span(heights).subspan(layer, samples))) return false;
                    if (check && !look(scan, first, now, heights.data(), _x, _y, &_layout->x)) return false;
                    parallelFor(samples, [&](const size_t i) { to.z[layer + i] = float(heights[layer + i] - _layout->origin[2]); }, size_t{1} << 18);
                    return _source->values(begin, n, std::span(to.values).subspan(layer, samples));
                };
                // Boxes of one of four colours are a tile apart.
                const int side = std::max(64, apart), across = (dims[0] - 1) / side + 1, along = (dims[1] - 1) / side + 1;
                std::future<bool> coming = std::async(std::launch::async, fetch, std::ref(held[0]), 0);
                for (int first = 0, n = 0; first < nz; first += most, ++n) {
                    if (!coming.get()) return false;
                    Layers& now = held[size_t(n % 2)];
                    Layers& other = held[size_t((n + 1) % 2)];
                    const int count = std::min(most, nz - first), kept = first > 0 ? 1 : 0;
                    if (kept) {
                        const auto last = std::ptrdiff_t(size_t(most) * layer);
                        std::copy_n(other.z.begin() + last, layer, now.z.begin());
                        std::copy_n(other.values.begin() + last, layer, now.values.begin());
                    }
                    if (first + count < nz) coming = std::async(std::launch::async, fetch, std::ref(other), first + count);
                    const int have = kept + count;
                    if (have < 2) continue;
                    const float* const z = now.z.data() + (kept ? 0 : layer);
                    const auto height = [z](const size_t i) { return z[i]; };
                    const float* const values = now.values.data() + (kept ? 0 : layer);
                    Stack stack{height, values, row, layer, size_t(have), _layout->up};
                    const bool start = first == kept, end = first + count == nz;
                    stack.bottom = _layout->up ? start : end;
                    stack.top = _layout->up ? end : start;
                    for (int colour = 0; colour < 4; ++colour) {
                        const int tx = (across - (colour & 1) + 1) / 2, ty = (along - (colour >> 1) + 1) / 2;
                        parallelFor(size_t(tx) * size_t(ty), [&](const size_t t) {
                            const int x0 = (int(t % size_t(tx)) * 2 + (colour & 1)) * side, y0 = (int(t / size_t(tx)) * 2 + (colour >> 1)) * side;
                            sweepTile(stack, {x0, y0}, {std::min(side, dims[0] - x0), std::min(side, dims[1] - y0)}, take);
                        });
                    }
                }
                if (check) {
                    _x = _y = {};
                    _scanned = true;
                }
                return true;
            }

        private:
            struct Scan { bool up = true, down = true, whole = true; };

            /// Whether the columns stand where a layout has them.
            [[nodiscard]] bool stand(const ColumnLayout& l) const
            {
                std::atomic<bool> same{true};
                parallelFor(_x.size(), [&](const size_t c) {
                    const bool here = finite(_x[c], _y[c]), there = finite(l.x[c], l.y[c]);
                    // Where only the layout has none, the heights will tell.
                    if (there && (!here || _x[c] != l.x[c] || _y[c] != l.y[c])) same = false;
                }, size_t{1} << 18);
                return same;
            }

            [[nodiscard]] int layersAtOnce() const
            {
                const size_t layer = size_t(_grid[0]) * size_t(_grid[1]);
                const int chunk = std::max(_source->layerDepth, 1);
                const int most = int(std::clamp<size_t>(_source->atOnce / layer, 1, size_t(_grid[2])));
                if (most < chunk && size_t(chunk) * layer <= 2 * _source->atOnce) return std::min(chunk, _grid[2]);
                return most > chunk ? most - most % chunk : most;
            }

            /// Takes note of the bounds of some layers, `z` starting with the one before them. False
            /// when they do not go one way or, with a layout's `placed`, are not as it has them.
            [[nodiscard]] bool look(Scan& scan, const int first, const int count, const double* z, const std::vector<double>& x, const std::vector<double>& y,
                const std::vector<double>* placed) const
            {
                const size_t row = size_t(_grid[0]), layer = row * size_t(_grid[1]);
                std::atomic<bool> up{scan.up}, down{scan.down}, whole{scan.whole}, inside{true};
                const double reach = placed ? 0.5 * double(_layout->lattice.step[2]) : 0.0;
                parallelFor(size_t(_blocks[1]) * size_t(count), [&](const size_t n) {
                    const int k = int(n / size_t(_blocks[1])), block = int(n % size_t(_blocks[1]));
                    const bool compare = first + k > 0;
                    bool rises = true, falls = true, same = true;
                    Bounds* const out = &_bounds[(size_t(first + k) * size_t(_blocks[1]) + size_t(block)) * size_t(_blocks[0])];
                    const size_t begin = size_t(block) * kBlock * row, end = std::min(begin + kBlock * row, layer);
                    const double *const here = z + size_t(k + 1) * layer, *const before = here - layer;
                    for (size_t c = begin; c < end; ++c) {
                        if (!finite(x[c], y[c])) continue;
                        const bool there = std::isfinite(here[c]);
                        if (placed && there != std::isfinite((*placed)[c])) same = false;
                        if (compare) {
                            same = same && std::isfinite(before[c]) == there;
                            if (there) {
                                rises = rises && float(here[c]) >= float(before[c]);
                                falls = falls && float(here[c]) <= float(before[c]);
                            }
                        }
                        if (there) out[c % row / kBlock].add(here[c]);
                    }
                    if (!rises) up = false;
                    if (!falls) down = false;
                    if (!same) whole = false;
                    for (int b = 0; placed && b < _blocks[0]; ++b) {
                        if (out[b].lo < _layout->z.lo - reach || out[b].hi > _layout->z.hi + reach) inside = false;
                    }
                });
                scan = {up, down, whole};
                return whole && inside && (placed ? (_layout->up ? scan.up : scan.down) : scan.up || scan.down);
            }

            /// The bounds of the grid and of its blocks, which way its heights go, and how thick
            /// some of its layers are. A column without heights loses its place.
            std::string scan(ColumnLayout& l, std::vector<float>& thickness, Bounds (&box)[3])
            {
                const size_t layer = size_t(_grid[0]) * size_t(_grid[1]), total = layer * size_t(_grid[2]);
                const size_t stride = total / (size_t{1} << 20) + 1;
                const int most = layersAtOnce();
                std::vector<double> z(size_t(most + 1) * layer, 0.0);
                Scan so;
                for (int first = 0; first < _grid[2]; first += most) {
                    const int now = std::min(most, _grid[2] - first);
                    if (!_source->heights({0, 0, first}, {_grid[0], _grid[1], now}, std::span(z).subspan(layer, size_t(now) * layer))) {
                        return "the heights cannot be read";
                    }
                    if (!look(so, first, now, z.data(), _x, _y, nullptr)) {
                        return so.whole ? "the heights neither rise nor fall throughout" : "some columns have heights for a part of their samples only";
                    }
                    // Every `stride`-th sample from the second layer on.
                    const size_t begin = size_t(first) * layer, end = begin + size_t(now) * layer;
                    size_t i = begin < layer ? layer : layer + (begin - layer + stride - 1) / stride * stride;
                    for (; i < end; i += stride) {
                        const size_t at = i - begin + layer;
                        if (!finite(_x[i % layer], _y[i % layer])) continue;
                        const float t = float(std::abs(z[at] - z[at - layer]));
                        if (t > 0.0f && std::isfinite(t)) thickness.push_back(t);
                    }
                    std::copy_n(z.begin() + std::ptrdiff_t(size_t(now) * layer), layer, z.begin());
                }
                l.up = so.up;
                for (size_t c = 0; c < layer; ++c) {
                    if (!std::isfinite(z[c])) _x[c] = kNone;
                    if (!finite(_x[c], _y[c])) continue;
                    box[0].add(_x[c]);
                    box[1].add(_y[c]);
                }
                for (const Bounds& b : _bounds) box[2].join(b);
                return {};
            }

            [[nodiscard]] bool load(const Vec3i& first, const Vec3i& n, float* z, float* values) const
            {
                const size_t total = count(n);
                std::vector<double> heights(total);
                if (!_source->heights(first, n, heights) || !_source->values(first, n, {values, total})) return false;
                parallelFor(total, [&](const size_t i) { z[i] = float(heights[i] - _layout->origin[2]); }, size_t{1} << 18);
                return true;
            }

            template <class S>
            void sweepTile(const S& stack, const std::array<int, 2>& at, const std::array<int, 2>& n, const Take& take) const
            {
                const auto footOf = [&](const size_t i) -> const Foot& {
                    return _layout->feet[(size_t(at[1]) + i / size_t(n[0])) * size_t(dims[0]) + size_t(at[0]) + i % size_t(n[0])];
                };
                const size_t columns = size_t(n[0]) * size_t(n[1]);
                Bounds z;
                for (size_t i = 0; i < columns; ++i) {
                    const Foot& foot = footOf(i);
                    if (foot.corner == UINT32_MAX) continue;
                    const Corners c(foot, foot.corner, stack.row);
                    z.add(double(c.height(stack, 0)));
                    z.add(double(c.height(stack, stack.layers - 1)));
                }
                if (z.lo > z.hi) return;
                const auto [first, last] = samplesIn(z);
                if (first > last) return;
                const Vec3i size{n[0], n[1], last - first + 1};
                std::vector<float> box(columns * size_t(size[2]), kNone);
                for (size_t i = 0; i < columns; ++i) {
                    const Foot& foot = footOf(i);
                    if (foot.corner == UINT32_MAX) continue;
                    fillColumn(stack, Corners(foot, foot.corner, stack.row), _layout->lattice, size_t(first), size_t(size[2]), &box[i], columns, _how);
                }
                take({at[0], at[1], first}, size, box.data());
            }

            /// The lattice's samples along z in these bounds, and a step around them.
            [[nodiscard]] std::pair<int, int> samplesIn(const Bounds& z) const
            {
                const double step = _layout->lattice.step[2], last = double(dims[2] - 1);
                if (!(step > 0.0)) return {0, dims[2] - 1};
                return {int(std::clamp(std::floor((z.lo - domain.min[2]) / step) - 1.0, 0.0, last)),
                        int(std::clamp(std::ceil((z.hi - domain.min[2]) / step) + 1.0, 0.0, last))};
            }

            /// Leaves samples outside the grid as they are.
            [[nodiscard]] bool fill(const Vec3i& first, const Vec3i& n, float* out, const size_t row, const size_t slice) const
            {
                // The grid's columns under the box.
                int from[2] = {_grid[0], _grid[1]}, to[2] = {-1, -1};
                for (int j = 0; j < n[1]; ++j) for (int i = 0; i < n[0]; ++i) {
                    const Foot& foot = footAt(first[0] + i, first[1] + j);
                    if (foot.corner == UINT32_MAX) continue;
                    const int c[2] = {int(foot.corner % uint32_t(_grid[0])), int(foot.corner / uint32_t(_grid[0]))};
                    for (size_t a = 0; a < 2; ++a) {
                        from[a] = std::min(from[a], c[a]);
                        to[a] = std::max(to[a], c[a] + 1);
                    }
                }
                if (to[0] < 0) return true;
                const auto layers = layersOf(from, to, first[2], n[2]);
                if (!layers) return true;
                const Vec3i begin{from[0], from[1], layers->first}, size{to[0] - from[0] + 1, to[1] - from[1] + 1, layers->second};
                if (count(size) > kBoxSamples && (n[0] > 1 || n[1] > 1)) {
                    const size_t a = n[0] >= n[1] ? 0 : 1;
                    Vec3i low = n, second = first, high = n;
                    low[a] = n[a] / 2;
                    second[a] += low[a];
                    high[a] -= low[a];
                    return fill(first, low, out, row, slice) && fill(second, high, out + size_t(low[a]) * (a == 0 ? 1 : row), row, slice);
                }
                std::vector<float> z(count(size)), values(z.size());
                if (!load(begin, size, z.data(), values.data())) return false;
                const auto height = [&](const size_t i) { return z[i]; };
                Stack stack{height, std::as_const(values).data(), size_t(size[0]), size_t(size[0]) * size_t(size[1]), size_t(size[2]), _layout->up};
                const bool start = begin[2] == 0, end = begin[2] + size[2] == _grid[2];
                stack.bottom = _layout->up ? start : end;
                stack.top = _layout->up ? end : start;
                parallelFor(size_t(n[0]) * size_t(n[1]), [&](const size_t c) {
                    const size_t i = c % size_t(n[0]), j = c / size_t(n[0]);
                    const Foot& foot = footAt(first[0] + int(i), first[1] + int(j));
                    if (foot.corner == UINT32_MAX) return;
                    const size_t x = foot.corner % uint32_t(_grid[0]) - uint32_t(from[0]), y = foot.corner / uint32_t(_grid[0]) - uint32_t(from[1]);
                    fillColumn(stack, Corners(foot, y * stack.row + x, stack.row), _layout->lattice, size_t(first[2]), size_t(n[2]), out + j * row + i, slice, _how);
                }, 4096);
                return true;
            }

            [[nodiscard]] const Foot& footAt(const int x, const int y) const { return _layout->feet[size_t(y) * size_t(dims[0]) + size_t(x)]; }

            /// The first layer, and how many, that the lattice's samples along z need over the columns
            /// from..to; nothing when they all stand above or below them.
            [[nodiscard]] std::optional<std::pair<int, int>> layersOf(const int (&from)[2], const int (&to)[2], const int first, const int n) const
            {
                if (!_scanned) return std::pair{0, _grid[2]};
                const double step = _layout->lattice.step[2];   // more than the reach, for rounding
                const double low = _layout->origin[2] + _layout->lattice.at(2, size_t(first)) - step, high = _layout->origin[2] + _layout->lattice.at(2, size_t(first + n - 1)) + step;
                const auto boundsOf = [&](const int k) {
                    Bounds b;
                    for (int j = from[1] / kBlock; j <= to[1] / kBlock; ++j) for (int i = from[0] / kBlock; i <= to[0] / kBlock; ++i) {
                        b.join(_bounds[(size_t(k) * size_t(_blocks[1]) + size_t(j)) * size_t(_blocks[0]) + size_t(i)]);
                    }
                    return b;
                };
                int begin = _grid[2], end = -1;
                Bounds before = boundsOf(0);
                for (int k = 0; k + 1 < _grid[2]; ++k) {
                    const Bounds after = boundsOf(k + 1);
                    Bounds cell = before;
                    cell.join(after);
                    if (cell.hi >= low && cell.lo <= high) {
                        begin = std::min(begin, k);
                        end = k + 1;
                    }
                    before = after;
                }
                if (end < 0) return std::nullopt;
                return std::pair{begin, end - begin + 1};
            }

            std::shared_ptr<ColumnSource> _source;
            Vec3i _grid;
            Resampling _how;
            std::shared_ptr<const ColumnLayout> _layout;
            std::array<int, 2> _blocks{};
            // With a layout given, sweep() fills these in, before any read() makes use of them.
            mutable std::vector<double> _x, _y;
            mutable std::vector<Bounds> _bounds;    ///< Of the heights in each block of each layer.
            mutable std::atomic<bool> _scanned{false};
        };
    }

    std::shared_ptr<VolumeDetail> columnVolume(const std::shared_ptr<ColumnSource>& source, const Vec3i dims, const Resampling how, std::string& error,
        std::shared_ptr<const ColumnLayout>* layout, const bool wider)
    {
        auto volume = std::make_shared<ColumnVolume>(source, how);
        error = volume->prepare(dims, layout ? *layout : nullptr, wider);
        if (!error.empty()) return nullptr;
        if (layout) *layout = volume->layout();
        return volume;
    }
}
