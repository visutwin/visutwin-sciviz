// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 29.12.2026
//
// The isosurface of a volume too large for memory (volumeDetail.h). Only the bricks it passes through
// are read. All of it is of one level, the finest that stays within a number of triangles, so it has
// no cracks between bricks. At full resolution it is the surface FlyingEdges would give of the whole.
//
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "marchingCubes.h"
#include "marchingCubesTables.h"
#include "parallel.h"
#include "volumeOverview.h"
#include "../volumeDetail.h"

namespace vis
{
    struct DetailSurfaceParams
    {
        float isovalue = 0.5f;
        bool flipNormals = false;
        Domain3D box{};                         ///< Where the volume lies.
        Domain3D keep{};                        ///< Only triangles wholly in here.
        size_t maxTriangles = 8'000'000;
        const VolumeDetail* next = nullptr;     ///< Of the same dims, to mix in by `alpha`.
        float alpha = 0.0f;
    };

    struct DetailSurface
    {
        enum class Status
        {
            Done,
            TooLarge,       ///< Only a level the overview has already would do.
            Unreadable,
            Stopped
        };
        Status status = Status::Done;
        int level = 0;                          ///< Made of every 2^level-th sample.
        IsosurfaceMesh mesh;
    };

    namespace detail_surface
    {
        inline constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

        class Extraction
        {
        public:
            Extraction(const VolumeDetail& detail, const DetailSurfaceParams& params, const std::atomic<bool>* stop)
                : _detail(detail), _params(params), _stop(stop)
            {
                std::array<float, 3> cell{};
                float widest = 0.0f;
                for (size_t a = 0; a < 3; ++a) {
                    const float extent = params.box.max[a] - params.box.min[a];
                    _spacing[a] = extent / float(detail.dims[a] - 1);
                    widest = std::max(widest, extent / float(detail.dims[a]));
                    const float in = _spacing[a] > 0.0f ? 1.0f / _spacing[a] : 0.0f;
                    _keepFrom[a] = (params.keep.min[a] - params.box.min[a]) * in - 1.0f;
                    _keepTo[a] = (params.keep.max[a] - params.box.min[a]) * in + 1.0f;
                    cell[a] = in;
                }
                // Differences half the widest cell either way, as FlyingEdges takes them, but no further than a cell.
                for (size_t a = 0; a < 3; ++a) _reach[a] = std::min(widest * 0.5f * cell[a], 1.0f);
            }

            /// How many triangles a level has; more than `most` when it stops early.
            struct Counted { DetailSurface::Status status; size_t triangles; };

            [[nodiscard]] Counted run(const int level, const size_t most, IsosurfaceMesh* out)
            {
                _level = level;
                _dims = levelDims(_detail.dims, level);
                const std::vector<Block> blocks = blocksOf(level);
                std::vector<std::vector<Part>> parts(blocks.size());
                std::atomic<size_t> next{0}, triangles{0};
                std::atomic<bool> unreadable{false};
                const bool reads = level < _detail.coarseLevel;
                // More of them would only wait for each other at the file.
                const unsigned threads = std::min(parallelThreads(blocks.size()), reads ? 4u : ~0u);
                parallelChunks(threads, threads, [&](unsigned, size_t, size_t) {
                    Samples samples;
                    std::vector<uint32_t> edges;
                    for (size_t i; (i = next++) < blocks.size() && !stopped() && !unreadable && triangles <= most;) {
                        if (!read(blocks[i], samples)) {
                            unreadable = true;
                            return;
                        }
                        for (const Vec3i& brick : blocks[i].bricks) {
                            Part part;
                            triangles += extract(brick, samples, edges, out ? &part : nullptr);
                            if (out && !part.mesh.indices.empty()) parts[i].push_back(std::move(part));
                        }
                    }
                });
                using enum DetailSurface::Status;
                if (stopped()) return {Stopped, triangles};
                if (unreadable) return {Unreadable, triangles};
                if (triangles > most) return {TooLarge, triangles};
                if (out) *out = join(std::move(parts));
                return {Done, triangles};
            }

        private:
            /// Neighbouring bricks, read as one box.
            struct Block
            {
                Vec3i first{}, count{};
                std::vector<Vec3i> bricks;
            };

            struct Samples
            {
                Vec3i first{}, count{};
                std::vector<float> values, other, scratch;     // missing ones NaN

                [[nodiscard]] size_t index(const int x, const int y, const int z) const
                {
                    return (size_t(z - first[2]) * size_t(count[1]) + size_t(y - first[1])) * size_t(count[0]) + size_t(x - first[0]);
                }
            };

            struct Part
            {
                IsosurfaceMesh mesh;
                std::vector<std::pair<uint64_t, uint32_t>> shared;      ///< Vertices on the brick's faces, by their edge.
            };

            [[nodiscard]] bool stopped() const { return _stop && *_stop; }

            [[nodiscard]] bool crossed(const Vec3i& brick) const
            {
                std::array<detail_bricks::Reads, 3> under{};     // the full bricks whose ranges cover this one
                const int64_t half = detail_bricks::reach(_level, _detail.nearest);
                for (size_t a = 0; a < 3; ++a) {
                    const int64_t from = (int64_t(brick[a]) * kBrickCells) << _level, to = (int64_t(brick[a] + 1) * kBrickCells) << _level;
                    if (float(to) < _keepFrom[a] || float(from) > _keepTo[a]) return false;
                    const int last = _detail.ranges.cells[a] - 1;
                    // A range takes in the two samples beyond its brick.
                    under[a].first = int(std::clamp<int64_t>((from - half + 2) / kBrickCells, 0, last));
                    under[a].last = int(std::clamp<int64_t>((to + half - 2 + kBrickCells - 1) / kBrickCells - 1, under[a].first, last));
                }
                float lo = std::numeric_limits<float>::infinity(), hi = -lo;
                for (const VolumeDetail* d : {&_detail, _params.next}) {
                    if (!d) continue;
                    for (int z = under[2].first; z <= under[2].last; ++z) for (int y = under[1].first; y <= under[1].last; ++y) {
                        for (int x = under[0].first; x <= under[0].last; ++x) {
                            const size_t i = (size_t(z) * size_t(d->ranges.cells[1]) + size_t(y)) * size_t(d->ranges.cells[0]) + size_t(x);
                            lo = std::min(lo, d->ranges.lo[i]);
                            hi = std::max(hi, d->ranges.hi[i]);
                        }
                    }
                }
                return lo < _params.isovalue && hi >= _params.isovalue;
            }

            [[nodiscard]] std::vector<Block> blocksOf(const int level) const
            {
                const int side = std::max(4 >> level, 1);
                const Vec3i bricks = brickCounts(_dims);
                std::vector<Block> out;
                for (int z = 0; z < bricks[2]; z += side) for (int y = 0; y < bricks[1]; y += side) for (int x = 0; x < bricks[0]; x += side) {
                    Block block;
                    Vec3i lo = bricks, hi{-1, -1, -1};
                    for (int k = z; k < std::min(z + side, bricks[2]); ++k) for (int j = y; j < std::min(y + side, bricks[1]); ++j) {
                        for (int i = x; i < std::min(x + side, bricks[0]); ++i) {
                            const Vec3i brick{i, j, k};
                            if (!crossed(brick)) continue;
                            block.bricks.push_back(brick);
                            for (size_t a = 0; a < 3; ++a) {
                                lo[a] = std::min(lo[a], brick[a]);
                                hi[a] = std::max(hi[a], brick[a]);
                            }
                        }
                    }
                    if (block.bricks.empty()) continue;
                    for (size_t a = 0; a < 3; ++a) {    // and a sample around, for the normals
                        block.first[a] = std::max(lo[a] * kBrickCells - 1, 0);
                        block.count[a] = std::min((hi[a] + 1) * kBrickCells + 1, _dims[a] - 1) - block.first[a] + 1;
                    }
                    out.push_back(std::move(block));
                }
                return out;
            }

            [[nodiscard]] bool read(const Block& block, Samples& samples) const
            {
                samples.first = block.first;
                samples.count = block.count;
                if (!readLevel(_detail, _level, block.first, block.count, samples.values, samples.scratch)) return false;
                if (!_params.next) return true;
                if (!readLevel(*_params.next, _level, block.first, block.count, samples.other, samples.scratch)) return false;
                for (size_t i = 0; i < samples.values.size(); ++i) {
                    samples.values[i] = samples.values[i] + (samples.other[i] - samples.values[i]) * _params.alpha;
                }
                return true;
            }

            /// Where a sample stands among the full volume's.
            [[nodiscard]] int full(const int at, const size_t axis) const
            {
                return int(std::min(int64_t(at) << _level, int64_t(_detail.dims[axis] - 1)));
            }

            /// As Volume3D::sampleTrilinear().
            [[nodiscard]] float sample(const Samples& s, const std::array<float, 3>& at) const
            {
                std::array<int, 3> low{};
                std::array<float, 3> past{};
                for (size_t a = 0; a < 3; ++a) {
                    const float p = std::clamp(at[a], 0.0f, float(_dims[a] - 1));
                    low[a] = std::min(int(p), _dims[a] - 2);
                    past[a] = p - float(low[a]);
                }
                const float* const v = s.values.data() + s.index(low[0], low[1], low[2]);
                const size_t row = size_t(s.count[0]), slice = row * size_t(s.count[1]);
                float sum = 0.0f, weights = 0.0f;
                for (int c = 0; c < 8; ++c) {
                    const float value = v[(c & 1 ? 1 : 0) + (c & 2 ? row : 0) + (c & 4 ? slice : 0)];
                    if (!std::isfinite(value)) continue;
                    const float w = (c & 1 ? past[0] : 1 - past[0]) * (c & 2 ? past[1] : 1 - past[1]) * (c & 4 ? past[2] : 1 - past[2]);
                    sum += w * value;
                    weights += w;
                }
                return weights > 1.0e-12f ? sum / weights : 0.0f;
            }

            [[nodiscard]] Vec3f normalAt(const Samples& s, const std::array<float, 3>& at) const
            {
                Vec3f n{};
                for (size_t a = 0; a < 3; ++a) {
                    std::array<float, 3> before = at, after = at;
                    before[a] -= _reach[a];
                    after[a] += _reach[a];
                    const float across = _reach[a] * _spacing[a];
                    if (across > 0.0f) n[a] = (sample(s, before) - sample(s, after)) / across;
                    if (_params.flipNormals) n[a] = -n[a];
                }
                const float length = std::hypot(n[0], n[1], n[2]);
                if (!(length > 0.0f) || !std::isfinite(length)) return {0.0f, 1.0f, 0.0f};
                return {n[0] / length, n[1] / length, n[2] / length};
            }

            /// The brick's triangles into `part`, or only their number.
            size_t extract(const Vec3i& brick, const Samples& s, std::vector<uint32_t>& edges, Part* part) const
            {
                Vec3i from{}, to{}, begin{}, end{};
                for (size_t a = 0; a < 3; ++a) {
                    from[a] = brick[a] * kBrickCells;
                    to[a] = std::min(from[a] + kBrickCells, _dims[a] - 1);
                    const float cell = float(int64_t{1} << _level);
                    begin[a] = int(std::max(float(from[a]), std::floor(_keepFrom[a] / cell)));
                    end[a] = int(std::min(float(to[a]), std::ceil(_keepTo[a] / cell)));
                }
                if (part) edges.assign(size_t(kBrickSamples) * kBrickSamples * kBrickSamples * 3, kNone);
                const float iso = _params.isovalue;
                const size_t row = size_t(s.count[0]), slice = row * size_t(s.count[1]);
                const std::array<size_t, 8> corners{0, 1, row + 1, row, slice, slice + 1, slice + row + 1, slice + row};
                size_t triangles = 0;
                for (int z = begin[2]; z < end[2]; ++z) for (int y = begin[1]; y < end[1]; ++y) {
                    const float* v = s.values.data() + s.index(from[0], y, z) + std::max(begin[0] - from[0], 0);
                    for (int x = begin[0]; x < end[0]; ++x, ++v) {
                        unsigned which = 0;
                        for (size_t c = 0; c < 8; ++c) which |= v[corners[c]] >= iso ? 1u << c : 0u;
                        const int count = mcTables::kNumTris[which];
                        if (count == 0 || std::any_of(corners.begin(), corners.end(), [&](const size_t c) { return !std::isfinite(v[c]); })) continue;
                        if (!part) {
                            triangles += size_t(count);
                            continue;
                        }
                        const auto& table = mcTables::kTriTable[which];
                        for (int t = 0; t < count; ++t) {
                            // The table winds toward higher values (MarchingCubesParams::flipNormals).
                            const std::array<uint32_t, 3> tri{vertex(table[t * 3], {x, y, z}, from, to, s, edges, *part),
                                vertex(table[t * 3 + (_params.flipNormals ? 1 : 2)], {x, y, z}, from, to, s, edges, *part),
                                vertex(table[t * 3 + (_params.flipNormals ? 2 : 1)], {x, y, z}, from, to, s, edges, *part)};
                            if (!std::all_of(tri.begin(), tri.end(), [&](const uint32_t i) { return kept(part->mesh.vertices[i].position); })) continue;
                            part->mesh.indices.insert(part->mesh.indices.end(), tri.begin(), tri.end());
                            ++triangles;
                        }
                    }
                }
                return triangles;
            }

            [[nodiscard]] bool kept(const Vec3f& p) const
            {
                const Domain3D& k = _params.keep;
                return p[0] >= k.min[0] && p[0] <= k.max[0] && p[1] >= k.min[1] && p[1] <= k.max[1] && p[2] >= k.min[2] && p[2] <= k.max[2];
            }

            /// The vertex on an edge of a cell, made the first time it is asked for.
            uint32_t vertex(const int edge, const Vec3i& cell, const Vec3i& from, const Vec3i& to, const Samples& s, std::vector<uint32_t>& edges,
                Part& part) const
            {
                const auto& owner = mcTables::kEdgeOwner[edge];
                const Vec3i a{cell[0] + owner.dx, cell[1] + owner.dy, cell[2] + owner.dz};
                const size_t axis = size_t(owner.axis);
                uint32_t& known = edges[((size_t(a[2] - from[2]) * kBrickSamples + size_t(a[1] - from[1])) * kBrickSamples + size_t(a[0] - from[0])) * 3 + axis];
                if (known != kNone) return known;
                known = uint32_t(part.mesh.vertices.size());
                Vec3i b = a;
                ++b[axis];
                // The same sums as FlyingEdges, for the same positions.
                const float v0 = s.values[s.index(a[0], a[1], a[2])], v1 = s.values[s.index(b[0], b[1], b[2])];
                const float t = std::abs(v1 - v0) < 1.0e-10f ? 0.5f : std::clamp((_params.isovalue - v0) / (v1 - v0), 0.0f, 1.0f);
                IsosurfaceVertex out;
                std::array<float, 3> at{};
                bool onFace = false;
                for (size_t k = 0; k < 3; ++k) {
                    const float p0 = _params.box.min[k] + float(full(a[k], k)) * _spacing[k], p1 = _params.box.min[k] + float(full(b[k], k)) * _spacing[k];
                    out.position[k] = p0 + t * (p1 - p0);
                    at[k] = float(a[k]) + (k == axis ? t : 0.0f);
                    onFace = onFace || (k != axis && (a[k] == from[k] || a[k] == to[k]));
                }
                out.normal = normalAt(s, at);
                if (onFace) {
                    const uint64_t place = (uint64_t(a[2]) * uint64_t(_dims[1]) + uint64_t(a[1])) * uint64_t(_dims[0]) + uint64_t(a[0]);
                    part.shared.emplace_back(place * 3 + axis, known);
                }
                part.mesh.vertices.push_back(out);
                return known;
            }

            /// One mesh of them all: a vertex on the face between two bricks is in it once.
            [[nodiscard]] static IsosurfaceMesh join(std::vector<std::vector<Part>>&& blocks)
            {
                IsosurfaceMesh out;
                size_t vertices = 0, indices = 0, shared = 0;
                for (const auto& block : blocks) for (const Part& p : block) {
                    vertices += p.mesh.vertices.size();
                    indices += p.mesh.indices.size();
                    shared += p.shared.size();
                }
                out.vertices.reserve(vertices);
                out.indices.reserve(indices);
                std::unordered_map<uint64_t, uint32_t> known;
                known.reserve(shared);
                std::vector<uint32_t> to;
                for (auto& block : blocks) {
                    for (const Part& p : block) {
                        // Of the vertices, those a kept triangle has.
                        to.assign(p.mesh.vertices.size(), kNone);
                        for (const uint32_t i : p.mesh.indices) to[i] = kNone - 1;
                        for (const auto& [edge, i] : p.shared) {
                            if (to[i] == kNone) continue;
                            const auto [at, fresh] = known.try_emplace(edge, uint32_t(out.vertices.size()));
                            if (fresh) out.vertices.push_back(p.mesh.vertices[i]);
                            to[i] = at->second;
                        }
                        for (size_t i = 0; i < to.size(); ++i) {
                            if (to[i] != kNone - 1) continue;
                            to[i] = uint32_t(out.vertices.size());
                            out.vertices.push_back(p.mesh.vertices[i]);
                        }
                        for (const uint32_t i : p.mesh.indices) out.indices.push_back(to[i]);
                    }
                    block = {};
                }
                return out;
            }

            const VolumeDetail& _detail;
            const DetailSurfaceParams& _params;
            const std::atomic<bool>* _stop;
            std::array<float, 3> _spacing{}, _keepFrom{}, _keepTo{}, _reach{};      // the last three in full samples
            int _level = 0;
            Vec3i _dims{};
        };
    }

    /// The isosurface of `detail`, which makeOverview() has filled in. Takes four threads while it reads.
    [[nodiscard]] inline DetailSurface extractDetail(const VolumeDetail& detail, const DetailSurfaceParams& params, const std::atomic<bool>* stop = nullptr)
    {
        using enum DetailSurface::Status;
        DetailSurface out;
        detail_surface::Extraction extraction(detail, params, stop);
        // A smooth surface has four times the triangles a level further down: start where they would fit.
        const auto rough = extraction.run(detail.coarseLevel, std::numeric_limits<size_t>::max(), nullptr);
        size_t expected = rough.triangles;
        out.level = detail.coarseLevel;
        while (out.level > 0 && expected <= params.maxTriangles / 4) {
            --out.level;
            expected *= 4;
        }
        out.status = rough.status;
        while (out.status == Done || out.status == TooLarge) {
            if (out.level >= detail.coarseLevel) {
                out.status = TooLarge;
                break;
            }
            out.status = extraction.run(out.level, params.maxTriangles, &out.mesh).status;
            if (out.status != TooLarge) break;
            ++out.level;
        }
        return out;
    }
}
