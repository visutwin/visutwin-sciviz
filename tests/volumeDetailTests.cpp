// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// Volumes read in parts (volumeOverview.h, brickSelection.h), against the same volume in memory.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <utility>

#include "support/check.h"
#include "viz/algorithms/brickSelection.h"
#include "viz/algorithms/volumeOverview.h"

using namespace vis;
using namespace vis::test;

namespace
{
    struct InMemory final : VolumeDetail
    {
        explicit InMemory(Volume3D v) : volume(std::move(v))
        {
            dims = volume.dims;
            domain = volume.domain;
        }

        [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, const std::span<float> out) const override
        {
            ++reads;
            size_t o = 0;
            for (int z = 0; z < count[2]; ++z) for (int y = 0; y < count[1]; ++y) for (int x = 0; x < count[0]; ++x) {
                const size_t i = volume.index(first[0] + x, first[1] + y, first[2] + z);
                out[o++] = volume.isMissing(i) ? NAN : volume.data[i];
            }
            return !broken;
        }

        Volume3D volume;
        mutable std::atomic<int> reads{0};
        bool broken = false;
    };

    Volume3D noise(const Vec3i dims, const bool gaps)
    {
        Volume3D v;
        v.domain = {{0, 0, 0}, {float(dims[0] - 1), float(dims[1] - 1), float(dims[2] - 1)}};
        v.resize(dims);
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        for (size_t i = 0; i < v.data.size(); ++i) v.data[i] = unit(rng) + 0.01f * float(i % size_t(dims[0]));
        if (gaps) {
            v.missing.assign(v.data.size(), 0);
            for (size_t i = 0; i < v.data.size(); ++i) v.missing[i] = i % size_t(dims[0]) > size_t(dims[0]) * 2 / 3 || unit(rng) < 0.3f ? 1 : 0;
        }
        return v;
    }

    bool sameValues(const Volume3D& a, const Volume3D& b, const float tolerance)
    {
        if (a.dims != b.dims) return false;
        for (size_t i = 0; i < a.data.size(); ++i) {
            if (a.isMissing(i) != b.isMissing(i) || (!a.isMissing(i) && std::abs(a.data[i] - b.data[i]) > tolerance)) return false;
        }
        return true;
    }
}

int main()
{
    for (const bool gaps : {false, true}) {
        std::cout << (gaps ? "\nan overview, with gaps\n" : "an overview\n");
        const Volume3D whole = noise({150, 71, 98}, gaps);
        for (const int slab : {1, 7, 40}) {
            auto detail = std::make_shared<InMemory>(whole);
            detail->slabDepth = slab;
            const auto overview = makeOverview(detail, whole.data.size() / 8 + 20000);
            if (!check(overview && overview->detail == detail, "made in slabs")) continue;
            check(sameValues(*overview, coarseVolume(whole, 2), 1.0e-5f) && overview->domain.max == whole.domain.max, "  the volume at half resolution");
            const VolumeRangeGrid want = brickRanges(whole);
            const auto [lo, hi] = whole.valueRange();
            check(detail->ranges.lo == want.lo && detail->ranges.hi == want.hi && detail->min == lo && detail->max == hi && detail->gaps == gaps,
                "  the ranges of its bricks, and its own");
        }
        auto detail = std::make_shared<InMemory>(whole);
        (void)makeOverview(detail, 1000);
        check(detail->coarseLevel >= 4 && levelDims(whole.dims, 1) == Vec3i{76, 36, 50} && levelDims(whole.dims, 3) == Vec3i{20, 10, 14}, "levels");

        const Volume3D one = nextLevel(whole), two = nextLevel(one);
        bool same = true;
        auto kept = std::make_shared<InMemory>(whole);
        (void)makeOverview(kept, whole.data.size() / 8 + 20000);
        check(kept->coarseLevel == 1 && sameValues(kept->coarse[0], one, 1.0e-5f), "the levels from the overview's on are kept");
        const int before = kept->reads;
        for (const int level : {0, 1, 2}) {
            const Volume3D& at = level == 0 ? whole : level == 1 ? one : two;
            if (level == 2) detail = kept;      // from memory
            if (level == 2 && kept->levels() < 3) break;
            const Vec3i bricks = brickCounts(at.dims);
            for (int z = 0; z < bricks[2]; ++z) for (int y = 0; y < bricks[1]; ++y) for (int x = 0; x < bricks[0]; ++x) {
                const auto brick = readBrick(*detail, level, {x, y, z});
                for (size_t i = 0; same && i < brick.size(); ++i) {
                    const size_t n = at.index(std::min(x * kBrickCells + int(i % kBrickSamples), at.dims[0] - 1),
                        std::min(y * kBrickCells + int(i / kBrickSamples % kBrickSamples), at.dims[1] - 1),
                        std::min(z * kBrickCells + int(i / (kBrickSamples * kBrickSamples)), at.dims[2] - 1));
                    same = at.isMissing(n) ? brick[i] == kVolumeMissingValue : std::abs(brick[i] - at.data[n]) < 1.0e-5f;
                }
            }
        }
        check(same && two.dims == levelDims(whole.dims, 2), "bricks of the full volume and of the next level");
        check(!readBrick(*kept, 1, {0, 0, 0}).empty() && kept->reads == before, "those of a level kept are not read again");
        kept->nearest = true;
        const auto kinds = makeOverview(kept, 40000);
        const auto among = [&](const float v) { return v == 0.0f || std::find(whole.data.begin(), whole.data.end(), v) != whole.data.end(); };
        check(kinds && among(kinds->data[1234]) && among(kinds->data[777]) && among(kept->coarse[0].data[555]), "kinds are not averaged");

        const Vec3i cells = occupancyCells(coarseVolume(whole, 2).dims);
        const VolumeRangeGrid wide = detailRangeGrid(*detail, cells), exact = volumeRangeGrid(whole, cells);
        bool holds = wide.size() == exact.size();
        for (size_t i = 0; holds && i < wide.size(); ++i) holds = wide.lo[i] <= exact.lo[i] && wide.hi[i] >= exact.hi[i];
        check(holds, "ranges over other cells leave nothing out");
    }

    std::cout << "\nwhat cannot be read\n";
    {
        auto detail = std::make_shared<InMemory>(noise({40, 40, 40}, false));
        detail->broken = true;
        check(!makeOverview(detail, 100) && readBrick(*detail, 0, {0, 0, 0}).empty(), "no overview, no brick");
        check(!makeOverview(std::make_shared<InMemory>(noise({40, 40, 1}, false)), 100), "a flat map is refused");
    }

    std::cout << "\nbricks for a view\n";
    {
        // 16 x 4 x 4 bricks, all of one range.
        VolumeRangeGrid ranges;
        ranges.cells = {16, 4, 4};
        ranges.lo.assign(256, 0.0f);
        ranges.hi.assign(256, 1.0f);
        const BrickTree tree(ranges, 3);
        check(tree.level(2).cells == Vec3i{4, 1, 1} && tree.parentOf({0, 17}) == BrickId{1, 0} && tree.place({0, 85}) == Vec3i{5, 1, 1}, "a tree of them");
        VolumeVisibility look;
        const auto all = tree.select(look, {}, 1000);
        check(all.size() == 256 && std::all_of(all.begin(), all.end(), [](const BrickId& b) { return b.level == 0; }), "with room for all, every finest one");
        const auto levelsOf = [](const std::vector<BrickId>& ids) {
            std::set<int> levels;
            for (const BrickId& b : ids) levels.insert(b.level);
            return levels;
        };
        const auto few = tree.select(look, {}, 40);
        check(few.size() <= 40 && few.size() >= 32 && *levelsOf(few).rbegin() == 1, "with less, coarser ones in between");
        check(tree.select(look, {}, 0).empty(), "with none, only the coarsest");

        // An eye at the low end of x looking along it: w = x + 64, 90 degrees wide.
        BrickView view;
        view.known = true;
        view.toClip = {0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, -64, -64, 0, 64};
        view.pixels = 200.0f;
        const auto seen = tree.select(look, view, 1000);
        // A level 1 sample is a pixel at w = 400: past the 6th brick of that level.
        bool nearer = !seen.empty() && seen[0].level == 0 && levelsOf(seen).size() == 2;
        for (const BrickId& b : seen) {
            const int x = tree.place(b)[0] << b.level;
            nearer = nearer && (b.level == 0 ? x < 12 : x >= 12);
        }
        check(nearer, "fine ones near the eye, coarser ones far away");
        view.toClip[12] = -5000.0f;
        check(tree.select(look, view, 1000).empty(), "none out of sight");

        for (size_t b = 0; b < 256; ++b) ranges.hi[b] = b == 70 ? 1.0f : 0.1f;
        look.threshold = 0.5f;
        const auto one = BrickTree(ranges, 3).select(look, {}, 1000);
        check(one.size() == 1 && one[0] == BrickId{0, 70}, "only those that show");
    }
    return finish("volume-detail");
}
