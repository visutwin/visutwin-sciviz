// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// Which bricks of a volume's levels (volumeOverview.h) a view needs: from the coarsest level on,
// the brick whose samples look largest on the screen gives way to the up to eight finer ones it
// covers, until they are about a pixel or there is no room for more.
//
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

#include "volumeBricks.h"
#include "../rendering/volumeOccupancy.h"

namespace vis
{
    struct BrickId
    {
        int level = 0;
        uint32_t index = 0;     ///< Among the level's bricks, x fastest.

        bool operator==(const BrickId&) const = default;
    };

    /// Where the volume is on the screen.
    struct BrickView
    {
        bool known = false;             ///< Without a view all bricks count alike.
        std::array<float, 16> toClip{}; ///< Column-major, from places in samples of the full volume.
        float pixels = 0.0f;            ///< A full-resolution sample's size at clip w = 1.
        float nearW = 1.0e-3f;

        bool operator==(const BrickView&) const = default;
    };

    /// The value ranges of the bricks of every level, level 0 first.
    class BrickTree
    {
    public:
        BrickTree() = default;
        BrickTree(VolumeRangeGrid finest, const int levels)
        {
            _levels.push_back(std::move(finest));
            for (int k = 1; k < levels; ++k) {
                const VolumeRangeGrid& below = _levels.back();
                VolumeRangeGrid grid;
                for (size_t a = 0; a < 3; ++a) grid.cells[a] = (below.cells[a] + 1) / 2;
                const size_t n = size_t(grid.cells[0]) * size_t(grid.cells[1]) * size_t(grid.cells[2]);
                grid.lo.assign(n, std::numeric_limits<float>::infinity());
                grid.hi.assign(n, -std::numeric_limits<float>::infinity());
                for (uint32_t b = 0; b < below.size(); ++b) {
                    const uint32_t up = parent(below.cells, grid.cells, b);
                    grid.lo[up] = std::min(grid.lo[up], below.lo[b]);
                    grid.hi[up] = std::max(grid.hi[up], below.hi[b]);
                }
                _levels.push_back(std::move(grid));
            }
        }

        [[nodiscard]] int levels() const { return int(_levels.size()); }
        [[nodiscard]] const VolumeRangeGrid& level(const int k) const { return _levels[size_t(k)]; }

        /// The finest bricks that hold what shows.
        [[nodiscard]] std::vector<uint8_t> shown(const VolumeVisibility& look) const
        {
            const VolumeRangeGrid& g = level(0);
            std::vector<uint8_t> out(g.size());
            parallelFor(g.size(), [&](const size_t b) { out[b] = look.visible(g.lo[b], g.hi[b]) ? 1 : 0; }, 4096);
            return out;
        }

        [[nodiscard]] Vec3i place(const BrickId& b) const
        {
            const Vec3i& c = level(b.level).cells;
            return {int(b.index % uint32_t(c[0])), int(b.index / uint32_t(c[0]) % uint32_t(c[1])), int(b.index / (uint32_t(c[0]) * uint32_t(c[1])))};
        }
        [[nodiscard]] BrickId parentOf(const BrickId& b) const
        {
            return {b.level + 1, parent(level(b.level).cells, level(b.level + 1).cells, b.index)};
        }

        /// The bricks to have besides the coarsest level's, at most `room`, the most wanted first.
        /// One finer than the rest of its neighbourhood asks for no other: what is not here is
        /// drawn from a coarser one.
        [[nodiscard]] std::vector<BrickId> select(const VolumeVisibility& look, const BrickView& view, const size_t room) const
        {
            struct Node
            {
                float size;     // of a sample, in pixels
                BrickId id;
                bool operator<(const Node& other) const { return size < other.size; }
            };
            std::priority_queue<Node> open;
            const int top = levels() - 1;
            const auto shows = [&](const BrickId& b) { return look.visible(level(b.level).lo[b.index], level(b.level).hi[b.index]); };
            for (uint32_t b = 0; b < level(top).size(); ++b) {
                const BrickId id{top, b};
                if (shows(id)) open.push({pixelsOf(id, view), id});
            }
            std::vector<Node> out;
            size_t held = 0;    // bricks below the top level in `open` and `out`
            while (!open.empty()) {
                const Node node = open.top();
                open.pop();
                const bool counted = node.id.level < top;
                std::array<Node, 8> children;
                size_t n = 0;
                if (node.id.level > 0 && node.size > 1.0f) {
                    const Vec3i at = place(node.id);
                    const Vec3i& cells = level(node.id.level - 1).cells;
                    for (int c = 0; c < 8; ++c) {
                        const int x = at[0] * 2 + (c & 1), y = at[1] * 2 + (c >> 1 & 1), z = at[2] * 2 + (c >> 2);
                        if (x >= cells[0] || y >= cells[1] || z >= cells[2]) continue;
                        const BrickId id{node.id.level - 1, (uint32_t(z) * uint32_t(cells[1]) + uint32_t(y)) * uint32_t(cells[0]) + uint32_t(x)};
                        if (!shows(id)) continue;
                        const float size = pixelsOf(id, view);
                        if (size > 0.0f) children[n++] = {size, id};
                    }
                    if (held - (counted ? 1 : 0) + n <= room) {
                        held += n;
                        held -= counted ? 1 : 0;
                        for (size_t c = 0; c < n; ++c) open.push(children[c]);
                        continue;
                    }
                }
                if (counted) out.push_back(node);
            }
            // By the size its samples have whatever the level: near ones first.
            std::stable_sort(out.begin(), out.end(), [](const Node& a, const Node& b) {
                return a.size / float(1 << a.id.level) > b.size / float(1 << b.id.level);
            });
            std::vector<BrickId> ids;
            for (const Node& node : out) ids.push_back(node.id);
            return ids;
        }

    private:
        static uint32_t parent(const Vec3i& cells, const Vec3i& up, const uint32_t b)
        {
            const uint32_t x = b % uint32_t(cells[0]), y = b / uint32_t(cells[0]) % uint32_t(cells[1]), z = b / (uint32_t(cells[0]) * uint32_t(cells[1]));
            return (z / 2 * uint32_t(up[1]) + y / 2) * uint32_t(up[0]) + x / 2;
        }

        /// How large a sample of the brick looks at the nearest corner; 0 when it is out of sight.
        [[nodiscard]] float pixelsOf(const BrickId& b, const BrickView& view) const
        {
            const float step = float(1 << b.level);
            if (!view.known) return step;
            const Vec3i at = place(b);
            const float side = step * float(kBrickCells);
            unsigned outside = 0x3f;
            float w = std::numeric_limits<float>::infinity();
            for (int c = 0; c < 8; ++c) {
                const float p[3] = {float(at[0] + (c & 1)) * side, float(at[1] + (c >> 1 & 1)) * side, float(at[2] + (c >> 2)) * side};
                float q[4];
                for (size_t r = 0; r < 4; ++r) q[r] = view.toClip[r] * p[0] + view.toClip[4 + r] * p[1] + view.toClip[8 + r] * p[2] + view.toClip[12 + r];
                unsigned out = 0;
                for (unsigned a = 0; a < 2; ++a) out |= (q[a] < -q[3] ? 1u : 0u) << (2 * a) | (q[a] > q[3] ? 1u : 0u) << (2 * a + 1);
                out |= q[3] <= 0.0f ? 1u << 4 : 0u;     // behind the eye
                outside &= out;
                w = std::min(w, q[3]);
            }
            return outside != 0 ? 0.0f : step * view.pixels / std::max(w, view.nearW);
        }

        std::vector<VolumeRangeGrid> _levels;
    };
}
