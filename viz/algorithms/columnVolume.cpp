// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 29.12.2026
//
#include "columnVolume.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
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
            std::string prepare(const Vec3i& wanted)
            {
                std::vector<double> x = std::move(_source->x), y = std::move(_source->y);
                const size_t layer = size_t(_grid[0]) * size_t(_grid[1]);
                if (_grid[0] < 2 || _grid[1] < 2 || _grid[2] < 2 || layer >= UINT32_MAX || x.size() != layer || y.size() != layer) {
                    return "not a grid of columns";
                }
                std::vector<float> thickness;
                Bounds box[3];
                if (std::string why = scan(x, y, thickness, box); !why.empty()) return why;
                if (!(box[0].lo < box[0].hi) || !(box[1].lo < box[1].hi)) return "the coordinates place nothing";

                domain.origin = _origin = pointsOrigin({box[0].lo, box[1].lo, box[2].lo}, {box[0].hi, box[1].hi, box[2].hi}, _grid);
                for (size_t a = 0; a < 3; ++a) {
                    domain.min[a] = float(box[a].lo - _origin[a]);
                    domain.max[a] = float(box[a].hi - _origin[a]);
                }
                dims = wanted == Vec3i{0, 0, 0} ? columnDims(_grid, domain, std::move(thickness), size_t{1} << 38) : wanted;
                if (dims[0] < 2 || dims[1] < 2 || dims[2] < 2) return "a volume needs two samples along each axis";
                _lattice = Lattice(domain, dims);
                if (!(_lattice.step[0] > 0.0f) || !(_lattice.step[1] > 0.0f)) return "the coordinates place nothing";
                _feet = feetOf(size_t(_grid[0]), size_t(_grid[1]), [&](const size_t c) {
                    return Vec3f{float(x[c] - _origin[0]), float(y[c] - _origin[1]), 0.0f};
                }, _lattice);
                return _feet.empty() ? "the grid lies over itself" : "";
            }

            [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, const std::span<float> out) const override
            {
                std::fill(out.begin(), out.end(), kNone);
                return fill(first, count, out.data(), size_t(count[0]), size_t(count[0]) * size_t(count[1]));
            }

            [[nodiscard]] bool sweep(const int apart, const Take& take) const override
            {
                const size_t row = size_t(_grid[0]), layer = row * size_t(_grid[1]);
                const int nz = _grid[2], chunk = std::max(_source->layerDepth, 1);
                int most = int(std::clamp<size_t>(_source->atOnce / layer, 1, size_t(nz)));
                if (most > chunk) most -= most % chunk;
                std::vector<float> z(size_t(most + 1) * layer), values(z.size());
                // Boxes of one of four colours are a tile apart.
                const int side = std::max(64, apart), across = (dims[0] - 1) / side + 1, along = (dims[1] - 1) / side + 1;
                for (int next = 0, kept = 0; next < nz;) {
                    const int now = std::min(most, nz - next);
                    const size_t at = size_t(kept) * layer;
                    if (!load({0, 0, next}, {_grid[0], _grid[1], now}, z.data() + at, values.data() + at)) return false;
                    const int have = kept + now;
                    if (have > 1) {
                        const auto height = [&](const size_t i) { return z[i]; };
                        Stack stack{height, std::as_const(values).data(), row, layer, size_t(have), _up};
                        stack.bottom = _up ? next == kept : next + now == nz;
                        stack.top = _up ? next + now == nz : next == kept;
                        for (int colour = 0; colour < 4; ++colour) {
                            const int tx = (across - (colour & 1) + 1) / 2, ty = (along - (colour >> 1) + 1) / 2;
                            parallelFor(size_t(tx) * size_t(ty), [&](const size_t n) {
                                const int x0 = (int(n % size_t(tx)) * 2 + (colour & 1)) * side, y0 = (int(n / size_t(tx)) * 2 + (colour >> 1)) * side;
                                sweepTile(stack, {x0, y0}, {std::min(side, dims[0] - x0), std::min(side, dims[1] - y0)}, take);
                            });
                        }
                    }
                    std::copy_n(z.begin() + std::ptrdiff_t(size_t(have - 1) * layer), layer, z.begin());
                    std::copy_n(values.begin() + std::ptrdiff_t(size_t(have - 1) * layer), layer, values.begin());
                    kept = 1;
                    next += now;
                }
                return true;
            }

        private:
            /// The bounds of the grid and of its blocks, which way its heights go, and how thick
            /// some of its layers are. A column without heights loses its place.
            std::string scan(std::vector<double>& x, const std::vector<double>& y, std::vector<float>& thickness, Bounds (&box)[3])
            {
                const size_t row = size_t(_grid[0]), layer = row * size_t(_grid[1]), total = layer * size_t(_grid[2]);
                const size_t stride = total / (size_t{1} << 20) + 1;
                const int chunk = std::max(_source->layerDepth, 1);
                int most = int(std::clamp<size_t>(_source->atOnce / layer, 1, size_t(_grid[2])));
                if (most > chunk) most -= most % chunk;
                std::vector<double> z(size_t(most + 1) * layer, 0.0);   // the layer before comes first
                _bounds.assign(size_t(_blocks[0]) * size_t(_blocks[1]) * size_t(_grid[2]), {});
                std::atomic<bool> up{true}, down{true}, whole{true};
                std::vector<Bounds> flat(size_t(_blocks[1]) * 2);
                for (int first = 0; first < _grid[2]; first += most) {
                    const int now = std::min(most, _grid[2] - first);
                    if (!_source->heights({0, 0, first}, {_grid[0], _grid[1], now}, std::span(z).subspan(layer, size_t(now) * layer))) {
                        return "the heights cannot be read";
                    }
                    parallelFor(size_t(_blocks[1]) * size_t(now), [&](const size_t n) {
                        const int k = int(n / size_t(_blocks[1])), block = int(n % size_t(_blocks[1]));
                        const bool compare = first + k > 0;
                        bool rises = true, falls = true, same = true;
                        Bounds* const out = &_bounds[(size_t(first + k) * size_t(_blocks[1]) + size_t(block)) * size_t(_blocks[0])];
                        const size_t begin = size_t(block) * kBlock * row, end = std::min(begin + kBlock * row, layer);
                        const double *const here = z.data() + size_t(k + 1) * layer, *const before = here - layer;
                        for (size_t c = begin; c < end; ++c) {
                            if (!std::isfinite(x[c]) || !std::isfinite(y[c])) continue;
                            const bool there = std::isfinite(here[c]);
                            if (compare) {
                                const double below = before[c];
                                same = same && std::isfinite(below) == there;
                                if (there) {
                                    rises = rises && float(here[c]) >= float(below);
                                    falls = falls && float(here[c]) <= float(below);
                                }
                            } else if (there) {
                                flat[size_t(block) * 2].add(x[c]);
                                flat[size_t(block) * 2 + 1].add(y[c]);
                            }
                            if (there) out[c % row / kBlock].add(here[c]);
                        }
                        if (!rises) up = false;
                        if (!falls) down = false;
                        if (!same) whole = false;
                    });
                    if (!whole) return "some columns have heights for a part of their samples only";
                    if (!up && !down) return "the heights neither rise nor fall throughout";
                    // Every `stride`-th sample from the second layer on.
                    const size_t begin = size_t(first) * layer, end = begin + size_t(now) * layer;
                    size_t i = begin < layer ? layer : layer + (begin - layer + stride - 1) / stride * stride;
                    for (; i < end; i += stride) {
                        const size_t at = i - begin + layer;
                        if (!std::isfinite(x[i % layer]) || !std::isfinite(y[i % layer])) continue;
                        const float t = float(std::abs(z[at] - z[at - layer]));
                        if (t > 0.0f && std::isfinite(t)) thickness.push_back(t);
                    }
                    std::copy_n(z.begin() + std::ptrdiff_t(size_t(now) * layer), layer, z.begin());
                }
                _up = up;
                for (size_t c = 0; c < layer; ++c) if (!std::isfinite(z[c])) x[c] = kNone;
                for (size_t b = 0; b < flat.size(); ++b) box[b % 2].join(flat[b]);
                for (const Bounds& b : _bounds) box[2].join(b);
                return {};
            }

            [[nodiscard]] bool load(const Vec3i& first, const Vec3i& n, float* z, float* values) const
            {
                const size_t total = count(n);
                std::vector<double> heights(total);
                if (!_source->heights(first, n, heights) || !_source->values(first, n, {values, total})) return false;
                parallelFor(total, [&](const size_t i) { z[i] = float(heights[i] - _origin[2]); }, size_t{1} << 18);
                return true;
            }

            template <class S>
            void sweepTile(const S& stack, const std::array<int, 2>& at, const std::array<int, 2>& n, const Take& take) const
            {
                const auto footOf = [&](const size_t i) -> const Foot& {
                    return _feet[(size_t(at[1]) + i / size_t(n[0])) * size_t(dims[0]) + size_t(at[0]) + i % size_t(n[0])];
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
                    fillColumn(stack, Corners(foot, foot.corner, stack.row), _lattice, size_t(first), size_t(size[2]), &box[i], columns, _how);
                }
                take({at[0], at[1], first}, size, box.data());
            }

            /// The lattice's samples along z in these bounds, and a step around them.
            [[nodiscard]] std::pair<int, int> samplesIn(const Bounds& z) const
            {
                const double step = _lattice.step[2], last = double(dims[2] - 1);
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
                Stack stack{height, std::as_const(values).data(), size_t(size[0]), size_t(size[0]) * size_t(size[1]), size_t(size[2]), _up};
                const bool start = begin[2] == 0, end = begin[2] + size[2] == _grid[2];
                stack.bottom = _up ? start : end;
                stack.top = _up ? end : start;
                parallelFor(size_t(n[0]) * size_t(n[1]), [&](const size_t c) {
                    const size_t i = c % size_t(n[0]), j = c / size_t(n[0]);
                    const Foot& foot = footAt(first[0] + int(i), first[1] + int(j));
                    if (foot.corner == UINT32_MAX) return;
                    const size_t x = foot.corner % uint32_t(_grid[0]) - uint32_t(from[0]), y = foot.corner / uint32_t(_grid[0]) - uint32_t(from[1]);
                    fillColumn(stack, Corners(foot, y * stack.row + x, stack.row), _lattice, size_t(first[2]), size_t(n[2]), out + j * row + i, slice, _how);
                }, 4096);
                return true;
            }

            [[nodiscard]] const Foot& footAt(const int x, const int y) const { return _feet[size_t(y) * size_t(dims[0]) + size_t(x)]; }

            /// The first layer, and how many, that the lattice's samples along z need over the columns
            /// from..to; nothing when they all stand above or below them.
            [[nodiscard]] std::optional<std::pair<int, int>> layersOf(const int (&from)[2], const int (&to)[2], const int first, const int n) const
            {
                const double step = _lattice.step[2];   // more than the reach, for rounding
                const double low = _origin[2] + _lattice.at(2, size_t(first)) - step, high = _origin[2] + _lattice.at(2, size_t(first + n - 1)) + step;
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
            Vec3d _origin{};
            bool _up = true;
            Lattice _lattice;
            std::vector<Foot> _feet;            ///< Of each column of the lattice.
            std::array<int, 2> _blocks{};
            std::vector<Bounds> _bounds;        ///< Of the heights in each block of each layer.
        };
    }

    std::shared_ptr<VolumeDetail> columnVolume(const std::shared_ptr<ColumnSource>& source, const Vec3i dims, const Resampling how, std::string& error)
    {
        auto volume = std::make_shared<ColumnVolume>(source, how);
        error = volume->prepare(dims);
        return error.empty() ? volume : nullptr;
    }
}
