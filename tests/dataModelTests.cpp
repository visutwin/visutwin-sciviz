// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Missing values in Volume3D and the time-varying scalar samplers: a missing sample must be left
// out of interpolation, the value range and isosurfaces, even when its sentinel lies in range.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "support/check.h"
#include "viz/algorithms/flyingEdges3d.h"
#include "viz/algorithms/marchingCubes.h"
#include "viz/temporal/timestepCache.h"
#include "viz/types/timeVaryingSampler3d.h"
#include "viz/volume.h"

using namespace vis;
using namespace vis::test;

namespace
{
    /// |p| over [-1, 1]^3 at 33^3, with the half x > 0.5 set to `sentinel`.
    Volume3D distanceWithSentinel(const float sentinel)
    {
        Volume3D v;
        v.domain = {{-1, -1, -1}, {1, 1, 1}};
        v.resize({33, 33, 33});
        for (int z = 0; z < 33; ++z) {
            for (int y = 0; y < 33; ++y) {
                for (int x = 0; x < 33; ++x) {
                    const float px = -1.0f + x / 16.0f, py = -1.0f + y / 16.0f, pz = -1.0f + z / 16.0f;
                    v.at(x, y, z) = px > 0.5f ? sentinel : std::sqrt(px * px + py * py + pz * pz);
                }
            }
        }
        return v;
    }

    /// The largest x of a vertex some triangle uses (flying edges may emit unused edge vertices in
    /// skipped cells).
    float maxX(const IsosurfaceMesh& m)
    {
        float hi = -1e9f;
        for (const uint32_t i : m.indices) {
            hi = std::max(hi, m.vertices[i].position[0]);
        }
        return hi;
    }

    std::shared_ptr<Volume3D> constant(const float value)
    {
        auto v = std::make_shared<Volume3D>();
        v->resize({4, 4, 4});
        std::fill(v->data.begin(), v->data.end(), value);
        v->touch();
        return v;
    }
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "the mask\n";
    {
        Volume3D v = distanceWithSentinel(-999.0f);
        const auto before = v.version;
        const size_t marked = v.markMissing(-999.0f);
        check(marked == 33u * 33u * 8u, "markMissing finds every sentinel sample (the 8 planes past x = 0.5)");
        check(v.hasMissing() && v.version != before, "and marks the contents changed");
        const auto [lo, hi] = v.valueRange();
        check(lo == 0.0f && near(hi, std::sqrt(3.0f), 1e-5f), "valueRange leaves the sentinels out (0 to the far corner's sqrt 3)");
        check(v.markMissing(-12345.0f) == 0 && !v.hasMissing(), "a sentinel found nowhere leaves no mask");
        v.markMissing(-999.0f);
        v.resize({2, 2, 2});
        check(!v.hasMissing(), "resize clears it");
    }

    std::cout << "\nvalue range\n";
    {
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        // Short lengths and ones around the blocks it is read in, the extremes at every place.
        bool same = true;
        std::vector<int> lengths{255, 256, 257, 511, 512, 513};
        for (int n = 1; n <= 50; ++n) lengths.push_back(n);
        for (const int n : lengths) {
            for (int at = 0; at < n; ++at) {
                Volume3D v;
                v.resize({n, 1, 1});
                for (int i = 0; i < n; ++i) v.data[size_t(i)] = i % 5 == 3 ? nan : (i % 7 == 2 ? (i % 2 ? inf : -inf) : 1.0f + 0.01f * float(i));
                v.data[size_t(at)] = -7.0f;
                v.data[size_t(n - 1 - at)] = 9.0f;
                for (const bool masked : {false, true}) {
                    if (masked) {
                        v.missing.assign(v.data.size(), 0);
                        v.missing[size_t(at)] = 1;
                    }
                    float lo = inf, hi = -inf;
                    for (size_t i = 0; i < v.data.size(); ++i) {
                        if (!v.isMissing(i) && std::isfinite(v.data[i])) lo = std::min(lo, v.data[i]), hi = std::max(hi, v.data[i]);
                    }
                    if (!(lo <= hi)) lo = hi = 0.0f;
                    same = same && v.valueRange() == std::pair{lo, hi};
                }
            }
        }
        check(same, "valueRange is the plain loop's, without NaN, infinities and missing samples");
    }

    std::cout << "\nsampling next to a gap\n";
    {
        Volume3D v = distanceWithSentinel(-999.0f);
        const float blended = v.sampleTrilinear({0.53f, 0.0f, 0.0f});   // between x = 0.5 and the sentinels
        v.markMissing(-999.0f);
        const float masked = v.sampleTrilinear({0.53f, 0.0f, 0.0f});
        check(blended < -100.0f, "unmasked, a sample beside the sentinels is dragged toward them");
        check(near(masked, 0.5f, 1e-4f), "masked, it takes the present neighbours' value");
    }

    std::cout << "\nisosurfaces around a gap\n";
    for (const bool flyingEdges : {false, true}) {
        const std::string name = flyingEdges ? "flying edges" : "marching cubes";
        MarchingCubesParams params;
        params.isovalue = 0.75f;
        auto extract = [&](const Volume3D& v) { return flyingEdges ? FlyingEdges::extract(v, params) : MarchingCubes::extract(v, params); };

        Volume3D v = distanceWithSentinel(0.0f);   // a sentinel inside the data range
        const auto unmasked = extract(v);
        v.markMissing([](const float) { return false; });   // no-op, to start clean
        for (int z = 0; z < 33; ++z)
            for (int y = 0; y < 33; ++y)
                for (int x = 0; x < 33; ++x)
                    if (-1.0f + x / 16.0f > 0.5f) {
                        if (v.missing.empty()) v.missing.assign(v.data.size(), 0);
                        v.missing[v.index(x, y, z)] = 1;
                    }
        v.touch();
        const auto masked = extract(v);
        check(maxX(unmasked) > 0.5f + 1e-3f, name + ": a 0 sentinel makes a false surface into the gap");
        check(!masked.empty() && maxX(masked) <= 0.5f + 1e-4f,
            name + ": masked, the sphere stops where the data does (nothing past x = 0.5)");
    }

    std::cout << "\ntime-varying scalars\n";
    {
        const auto sampler = makeTimeVaryingScalarSampler(constant(1.0f), 0.0f, constant(3.0f), 2.0f);
        check(near(sampler({0.5f, 0.5f, 0.5f}, 1.0f), 2.0f, 1e-6f), "two snapshots: halfway in time, halfway in value");
        check(near(sampler({0.5f, 0.5f, 0.5f}, -5.0f), 1.0f, 1e-6f) && near(sampler({0.5f, 0.5f, 0.5f}, 9.0f), 3.0f, 1e-6f),
            "held at the ends beyond them");
        check(near(makeTimeVaryingScalarSampler(constant(7.0f))({0.1f, 0.2f, 0.3f}, 42.0f), 7.0f, 1e-6f),
            "a steady volume is the same at every time");
    }
    {
        TimestepCacheConfig config;
        config.totalTimesteps = 4;
        config.capacity = 4;
        TimestepCache<Volume3D> cache([](const int i) { return constant(10.0f * static_cast<float>(i)); }, config);
        cache.updatePrefetch(1, 1, 0);
        const bool ready = cache.waitForReady(1, std::chrono::seconds(5)) && cache.waitForReady(2, std::chrono::seconds(5));
        const auto sampler = makeTimeVaryingScalarSamplerFromCache(&cache, 4, 0.5f);
        check(ready && near(sampler({0.5f, 0.5f, 0.5f}, 0.75f), 15.0f, 1e-4f),
            "from a timestep cache: time 0.75 at 0.5 a step is halfway between steps 1 and 2");
        cache.shutdown();
    }

    return finish("data-model");
}
