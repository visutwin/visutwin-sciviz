// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// Volumes in bricks (volumeBricks.h): sampling the atlas through the index, as the shader does, gives the volume's own samples.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include "support/check.h"
#include "viz/algorithms/volumeBricks.h"

using namespace vis;
using namespace vis::test;

namespace
{
    std::shared_ptr<Volume3D> ball(const Vec3i dims, const float radius = 0.3f)
    {
        auto v = std::make_shared<Volume3D>();
        v->domain = {{0, 0, 0}, {1, 1, 1}};
        v->resize(dims);
        for (int z = 0; z < dims[2]; ++z)
            for (int y = 0; y < dims[1]; ++y)
                for (int x = 0; x < dims[0]; ++x) {
                    const float px = float(x) / float(dims[0] - 1) - 0.3f, py = float(y) / float(dims[1] - 1) - 0.35f,
                                pz = float(z) / float(dims[2] - 1) - 0.3f;
                    v->at(x, y, z) = std::max(0.0f, 1.0f - std::sqrt(px * px + py * py + pz * pz) / radius);
                }
        v->touch();
        return v;
    }

    /// kBrickAtlas of volumeShaderComposer.h, on full-precision texels.
    float sampled(const PackedBricks& packed, const Vec3i& dims, const Vec3i& counts, const Vec3f& f, bool& kept)
    {
        float p[3];
        int brick[3];
        for (size_t a = 0; a < 3; ++a) {
            p[a] = std::clamp(f[a] * float(dims[a] - 1), 0.0f, float(dims[a] - 1));
            brick[a] = std::min(int(p[a] / float(kBrickCells)), counts[a] - 1);
        }
        const float* entry = packed.index.data() + 4 * ((size_t(brick[2]) * size_t(counts[1]) + size_t(brick[1])) * size_t(counts[0]) + size_t(brick[0]));
        kept = entry[3] > 0.5f;
        if (!kept) return entry[0];
        const size_t nx = size_t(packed.layout[0] * kBrickSamples), ny = size_t(packed.layout[1] * kBrickSamples), nz = size_t(packed.layout[2] * kBrickSamples);
        float at[3], t[3];
        size_t low[3];
        for (size_t a = 0; a < 3; ++a) {
            at[a] = entry[a] + p[a] - float(brick[a] * kBrickCells);
            low[a] = size_t(at[a]);
            t[a] = at[a] - float(low[a]);
        }
        float sum = 0.0f;
        for (int c = 0; c < 8; ++c) {
            const size_t x = std::min(low[0] + (c & 1), nx - 1), y = std::min(low[1] + ((c >> 1) & 1), ny - 1), z = std::min(low[2] + (c >> 2), nz - 1);
            float v;
            std::memcpy(&v, packed.texels.data() + ((z * ny + y) * nx + x) * 4, 4);
            sum += v * (c & 1 ? t[0] : 1.0f - t[0]) * (c & 2 ? t[1] : 1.0f - t[1]) * (c & 4 ? t[2] : 1.0f - t[2]);
        }
        return sum;
    }
}

int main()
{
    std::cout << "bricks and atlases\n";
    {
        check(brickCounts({33, 34, 65}) == Vec3i{1, 2, 2} && brickCounts({2, 1, 1000}) == Vec3i{1, 1, 32}, "32 cells a brick, rounded up");
        bool hold = true;
        for (size_t n = 1; n < 3000; n += 7) {
            const Vec3i l = atlasLayout(n, 2048);
            const size_t slots = size_t(l[0]) * size_t(l[1]) * size_t(l[2]);
            hold = hold && slots >= n && slots < n + size_t(l[0]) * size_t(l[1]);
        }
        check(hold, "a layout has room for them all, and less than a layer to spare");
        check(atlasLayout(8, 66) == Vec3i{2, 2, 2} && atlasLayout(9, 66) == Vec3i{0, 0, 0} && atlasLayout(1, 32) == Vec3i{0, 0, 0},
            "none past the longest side a texture has");
    }

    std::cout << "\nsamples through the index\n";
    {
        const auto v = ball({70, 97, 40});
        BrickLevels levels;
        VolumeVisibility look;
        look.threshold = 0.05f;
        const BrickPlan plan = levels.plan(v, look, 4, size_t{1} << 30, 2048);
        check(plan.level == 0 && plan.volume == v && !plan.bricks.empty() && plan.bricks.size() < plan.ranges.size(),
            "with room for all, the volume itself, less the bricks that show nothing");
        const PackedBricks packed = packBricks(*plan.volume, plan.ranges, plan.bricks, plan.layout, VolumePrecision::Full, {});
        std::mt19937 rng(5);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        float worst = 0.0f;
        int hidden = 0;
        for (int i = 0; i < 200000; ++i) {
            const Vec3f f{unit(rng), unit(rng), unit(rng)};
            bool kept = false;
            const float got = sampled(packed, v->dims, plan.ranges.cells, f, kept);
            const float want = v->sampleTrilinear(f);
            if (kept) worst = std::max(worst, std::abs(got - want));
            else if (want > look.threshold || got > look.threshold) ++hidden;
        }
        check(worst < 1.0e-4f, "a kept brick gives the volume's own interpolated values, up to its faces");
        check(hidden == 0, "one that is not kept shows nothing, and neither does the value in its place");
    }

    std::cout << "\nbudgets\n";
    {
        const auto v = ball({129, 129, 129});
        const size_t brick = size_t(kBrickSamples) * kBrickSamples * kBrickSamples * 4;
        VolumeVisibility look;
        look.threshold = 0.05f;
        BrickLevels levels;
        const BrickPlan all = levels.plan(v, look, 4, size_t{1} << 30, 2048);
        const BrickPlan some = levels.plan(v, look, 4, brick * 8, 2048);
        check(some.level > all.level && atlasSamples(some.layout) * 4 <= brick * 8, "a budget too small for the bricks: a coarser level that fits");
        const BrickPlan least = levels.plan(v, look, 4, 1, 2048);
        check(least.ranges.size() == 1 && least.layout == Vec3i{1, 1, 1}, "one brick is always given");
        check(levels.plan(v, look, 4, brick * 8, 2048).volume == some.volume, "levels are made once");
        look.threshold = 2.0f;
        const BrickPlan nothing = levels.plan(v, look, 4, brick, 2048);
        check(nothing.level == 0 && nothing.bricks.empty(), "a look showing nothing needs no bricks");
        check(packBricks(*nothing.volume, nothing.ranges, nothing.bricks, nothing.layout, VolumePrecision::Full, {}).index[3] == 0.0f,
            "and packs none");
    }

    std::cout << "\ncoarser volumes\n";
    {
        Volume3D v;
        v.resize({65, 33, 2});
        v.domain = {{-1, 0, 2}, {1, 5, 3}};
        for (size_t i = 0; i < v.data.size(); ++i) v.data[i] = float(i % 65);   // the value is x
        const Volume3D half = coarseVolume(v, 2);
        check(half.dims == Vec3i{33, 17, 2} && half.domain.min == v.domain.min && half.domain.max == v.domain.max, "half the cells over the same box");
        check(near(half.at(16, 8, 0), 32.0f, 1.0e-4f) && near(half.at(5, 3, 1), 10.0f, 1.0e-4f), "a linear field stays as it is inside");
        v.missing.assign(v.data.size(), 0);
        for (size_t i = 0; i < v.data.size(); ++i) v.missing[i] = i % 65 < 30 ? 1 : 0;
        const Volume3D gaps = coarseVolume(v, 2);
        check(gaps.hasMissing() && gaps.isMissing(gaps.index(3, 3, 0)) && !gaps.isMissing(gaps.index(25, 3, 0)) &&
                  near(gaps.at(25, 3, 0), 50.0f, 1.0e-4f), "gaps stay gaps and do not leak into the data");
        const Volume3D odd = coarseVolume(*ball({50, 41, 30}), 3);
        check(odd.dims == Vec3i{18, 15, 11}, "any step, both ends kept");
    }

    std::cout << "\nmissing samples\n";
    {
        auto v = ball({40, 40, 40});
        v->missing.assign(v->data.size(), 1);
        v->touch();
        const auto ranges = brickRanges(*v);
        check(visibleBricks(ranges, {}).empty() && packBricks(*v, ranges, {}, {1, 1, 1}, VolumePrecision::Full, {}).index[0] == kVolumeMissingValue,
            "a brick with no data shows nothing and reads as a gap");
    }
    return finish("volume-bricks");
}
