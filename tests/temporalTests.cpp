// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// viz/temporal: the timestep cache under a failing loader and concurrent readers, interpolation
// and statistics over timesteps whose grids differ, the time gradient's value, and the timeline's
// stop conditions.

#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "support/check.h"
#include "viz/temporal/temporalInterpolator.h"
#include "viz/temporal/temporalStatistics.h"
#include "viz/temporal/timelineState.h"
#include "viz/temporal/timestepCache.h"

using namespace vis;
using namespace vis::test;
using namespace std::chrono_literals;

namespace
{
    std::shared_ptr<Volume3D> uniformVolume(const Vec3i dims, const float value)
    {
        auto v = std::make_shared<Volume3D>();
        v->resize(dims);
        for (auto& x : v->data) x = value;
        v->touch();
        return v;
    }

    /// A cache with every timestep loaded (capacity = total).
    template <typename T>
    bool loadAll(TimestepCache<T>& cache)
    {
        bool ok = true;
        for (int i = 0; i < cache.config().totalTimesteps; ++i) ok = cache.waitForReady(i, 2s) && ok;
        return ok;
    }

    void testInterpolatorEdges()
    {
        std::cout << "\ninterpolation: a time that is no number, and what the data measures\n";
        TimestepCache<Volume3D> cache(
            [](const int index) {
                auto v = uniformVolume({2, 2, 2}, static_cast<float>(index * index));
                v->quantity = "pressure";
                v->unit = "Pa";
                v->axisNames = {"x", "y", "z"};
                if (index == 3) {
                    v->missing.assign(v->data.size(), 0);
                    v->missing[5] = 1;
                }
                return v;
            },
            {.capacity = 5, .totalTimesteps = 5, .enablePrefetch = false});
        check(loadAll(cache), "five timesteps");
        TemporalInterpolator<Volume3D> interp(&cache, 5);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (const auto mode : {TemporalInterpolation::Nearest, TemporalInterpolation::Linear, TemporalInterpolation::CatmullRom}) {
            interp.setMode(mode);
            check(interp.interpolate(nan) == cache.getTimestep(0), "NaN is the first timestep");
        }
        check(interp.bracketingIndices(nan) == std::pair{0, 1}, "and brackets as time 0");
        const auto cubic = interp.interpolate(1.5);   // of 0, 1, 2 and 3
        if (check(cubic && cubic != cache.getTimestep(1), "Catmull-Rom between four timesteps is a new volume")) {
            check(cubic->quantity == "pressure" && cubic->unit == "Pa" && cubic->axisNames[0] == "x",
                "with the quantity, unit and axes of the frames");
            check(near(cubic->data[0], 2.25f, 1.0e-5f), "a parabola is met exactly");
            check(cubic->hasMissing() && cubic->isMissing(5) && !cubic->isMissing(0),
                "and a sample missing in any of the four is missing");
        }
    }

    void testCacheFailingLoader()
    {
        std::cout << "timestep cache: a loader that fails, readers on other threads\n";
        // Odd timesteps fail to load. Few slots, so loads also evict.
        TimestepCache<Volume3D> cache(
            [](const int index) -> std::shared_ptr<Volume3D> {
                return index % 2 ? nullptr : uniformVolume({4, 4, 4}, static_cast<float>(index));
            },
            {.capacity = 3, .totalTimesteps = 64, .enablePrefetch = false});

        std::atomic<bool> stop{false};
        std::atomic<int> wrong{0};
        auto reading = [&] {
            while (!stop.load()) {
                for (int i = 0; i < 64; ++i) {
                    const auto v = cache.getTimestep(i);
                    if (v && (i % 2 || v->data.size() != 64 || v->data[0] != static_cast<float>(i))) wrong.fetch_add(1);
                    (void)cache.isReady(i);
                    (void)cache.isLoading(i);
                }
                (void)cache.cachedCount();
            }
        };
        // On a watchdog: the lock-order inversion this guards against would hang, not fail.
        auto work = std::async(std::launch::async, [&] {
            std::thread a(reading), b(reading);
            bool loaded = true;
            for (int round = 0; round < 20; ++round) {
                for (int i = 0; i < 64; ++i) cache.requestTimestep(i);
                // The last one loaded stays; retried, as a load can be evicted between two polls.
                bool ready = false;
                for (int attempt = 0; attempt < 100 && !ready; ++attempt) ready = cache.waitForReady(62, 20ms);
                loaded = loaded && ready;
            }
            stop.store(true);
            a.join();
            b.join();
            return loaded;
        });
        const bool finished = work.wait_for(20s) == std::future_status::ready;
        check(finished, "loads, failed loads, evictions and two readers run to the end (no deadlock)");
        if (!finished) std::_Exit(finish("temporal"));   // its threads are stuck
        check(work.get(), "the timesteps that can load do");
        check(wrong.load() == 0, "a reader never sees a failed timestep, nor another timestep's data");
        check(!cache.waitForReady(1, 50ms) && !cache.isReady(1) && cache.getTimestep(1) == nullptr,
            "a timestep whose load fails is never ready");
        bool settled = false;
        for (int i = 0; i < 400 && !settled; ++i) {
            settled = !cache.isLoading(1);
            if (!settled) std::this_thread::sleep_for(5ms);
        }
        check(settled && cache.cachedCount() <= 3, "nor left as loading; the cache holds at most its capacity");
    }

    void testMismatchedGrids()
    {
        std::cout << "\ntimesteps whose grids differ\n";
        // Timesteps 1 and 4 are larger than the rest: blending by the first one's count read past the others.
        TimestepCache<Volume3D> cache(
            [](const int index) {
                return uniformVolume(index == 1 || index == 4 ? Vec3i{8, 8, 8} : Vec3i{2, 2, 2}, static_cast<float>(index));
            },
            {.capacity = 6, .totalTimesteps = 6, .enablePrefetch = false});
        check(loadAll(cache), "six timesteps, two of another size");

        TemporalInterpolator<Volume3D> interp(&cache, 6);
        interp.setMode(TemporalInterpolation::Linear);
        check(interp.interpolate(0.25) == cache.getTimestep(0) && interp.interpolate(0.75) == cache.getTimestep(1),
            "linear between grids that differ gives the nearer timestep, unblended");
        const auto blended = interp.interpolate(2.5);
        check(blended && blended->data.size() == 8 && near(blended->data[0], 2.5f, 1.0e-6f),
            "and still blends where they agree");
        interp.setMode(TemporalInterpolation::CatmullRom);
        const auto cubic = interp.interpolate(2.5);   // needs 1, 2, 3 and 4
        check(cubic && cubic->data.size() == 8 && near(cubic->data[0], 2.5f, 1.0e-6f),
            "Catmull-Rom with an odd grid among its four falls back to linear");

        TimestepCache<VectorField3D> fields(
            [](const int index) {
                auto f = std::make_shared<VectorField3D>();
                f->resize(index == 1 ? Vec3i{6, 6, 6} : Vec3i{2, 2, 2});
                for (auto& v : f->values) v = {static_cast<float>(index), 0.0f, 0.0f};
                return f;
            },
            {.capacity = 3, .totalTimesteps = 3, .enablePrefetch = false});
        check(loadAll(fields), "three vector fields, one of another size");
        TemporalInterpolator<VectorField3D> fieldInterp(&fields, 3);
        check(fieldInterp.interpolate(0.4) == fields.getTimestep(0) && fieldInterp.interpolate(1.6) == fields.getTimestep(2),
            "vector fields likewise");

        const TemporalStatisticsComputer stats(&cache);
        auto r = stats.compute(TemporalStatType::Mean, 2, 6);   // window 0..5
        check(r.actualSamples == 4 && r.volume && r.volume->data.size() == 8 && near(r.volume->data[7], 2.5f, 1.0e-6f),
            "statistics leave out the timesteps that do not match the window's first (mean of 0, 2, 3, 5)");
        r = stats.compute(TemporalStatType::Max, 2, 6);
        check(r.volume && near(r.volume->data[0], 5.0f, 0.0f), "max likewise");
        r = stats.compute(TemporalStatType::Gradient, 2, 6);   // between 1 (8^3) and 3 (2^3)
        check(!r.volume, "no gradient between two grids that differ");
        r = stats.compute(TemporalStatType::Anomaly, 1, 6);   // the centre is the odd one
        check(!r.volume, "no anomaly for a centre that does not match its window");
    }

    void testStatisticsWindow()
    {
        std::cout << "\nstatistics: the window, and the gradient's value\n";
        // Uniform in space, linear in time: f = 3 t, so dV/dt = 3 everywhere (and is left unnormalized).
        TimestepCache<Volume3D> cache(
            [](const int index) { return uniformVolume({2, 2, 2}, 3.0f * static_cast<float>(index)); },
            {.capacity = 5, .totalTimesteps = 5, .enablePrefetch = false});
        check(loadAll(cache), "five timesteps of f = 3 t");
        const TemporalStatisticsComputer stats(&cache);

        auto r = stats.compute(TemporalStatType::Gradient, 2, 3);
        check(r.volume && near(r.volume->data[0], 3.0f, 1.0e-6f) && near(r.volume->data[7], 3.0f, 1.0e-6f),
            "the central difference of f = 3 t is 3 per timestep (it was halved twice)");
        r = stats.compute(TemporalStatType::Gradient, 0, 3);
        check(r.volume && near(r.volume->data[0], 3.0f, 1.0e-6f), "and at the first timestep, one-sided, also 3");
        r = stats.compute(TemporalStatType::Gradient, 4, 3);
        check(r.volume && near(r.volume->data[0], 3.0f, 1.0e-6f), "and at the last");

        r = stats.compute(TemporalStatType::Mean, 2, -5);
        check(r.actualSamples == 1 && r.volume && near(r.volume->data[0], 6.0f, 0.0f),
            "a negative window is the centre alone (it underflowed a reserve)");
        r = stats.compute(TemporalStatType::Mean, -10, 2);
        check(r.actualSamples == 0 && !r.volume, "a centre before the first timestep: no samples, no volume");
        r = stats.compute(TemporalStatType::Mean, 100, 2);
        check(r.actualSamples == 0 && !r.volume, "nor for one past the last");
        r = stats.compute(TemporalStatType::Mean, 2, 100);
        check(r.actualSamples == 5 && r.volume && near(r.volume->data[0], 6.0f, 1.0e-6f), "a window wider than the data is clamped");
    }

    void testTimeline()
    {
        std::cout << "\ntimeline: where playback without looping stops\n";
        TimelineState t;
        t.totalTimesteps = 5;
        t.looping = false;
        t.playbackSpeed = 1.0f;
        t.update(0.0);
        check(t.playing && t.currentTime == 0.0, "a first frame of zero length at t = 0 does not stop playback");
        t.update(0.5);
        check(t.playing && t.currentTime == 0.5, "it advances");
        t.update(10.0);
        check(!t.playing && t.currentTime == t.maxTime(), "and stops at the end");

        t.direction = -1;
        t.playing = true;
        t.update(0.0);
        check(t.playing && t.currentTime == t.maxTime(), "in reverse, starting at the end does not stop it either");
        t.update(1.5);
        check(t.playing && t.currentTime == 2.5, "it runs backwards");
        t.update(10.0);
        check(!t.playing && t.currentTime == 0.0, "and stops at the start");

        t.direction = 1;
        t.togglePlayback();
        t.update(0.25);
        check(t.playing && t.currentTime == 0.25, "playing forward again from the start");
    }
}

int main()
{
    std::cout << std::unitbuf;
    testCacheFailingLoader();
    testMismatchedGrids();
    testInterpolatorEdges();
    testStatisticsWindow();
    testTimeline();
    return vis::test::finish("temporal");
}
