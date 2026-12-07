// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A field over time (viz/temporal/timeSeries.h): appending, the window kept, the frame in force
// at a time; sampling through it; and filling it from the in-situ stores.

#include <atomic>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <thread>

#include "support/check.h"
#include "viz/insitu/coProcessingStore.h"
#include "viz/insitu/inSituAdaptor.h"
#include "viz/temporal/frameBlend.h"
#include "viz/temporal/inSituSeries.h"
#include "viz/temporal/timeSeries.h"
#include "viz/types/timeVaryingSampler3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    std::shared_ptr<Volume3D> uniform(const float value)
    {
        auto v = std::make_shared<Volume3D>();
        v->domain = {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
        v->resize({2, 2, 2});
        for (float& x : v->data) x = value;
        v->touch();
        return v;
    }

    std::shared_ptr<VectorField3D> flow(const float x)
    {
        auto f = std::make_shared<VectorField3D>();
        f->domain = {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
        f->resize({2, 2, 2});
        for (Vec3f& v : f->values) v = {x, 0.0f, 0.0f};
        f->touch();
        return f;
    }

    /// What the recorder needs of a store, with steps that can be skipped over.
    struct FakeCache
    {
        std::vector<std::shared_ptr<Volume3D>> steps;
        [[nodiscard]] std::shared_ptr<Volume3D> getTimestep(const int i) const { return steps[static_cast<size_t>(i)]; }
    };
}

int main()
{
    using Series = TimeSeries<Volume3D>;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    std::cout << "frames\n";
    {
        Series series;
        const uint64_t v0 = series.version();
        check(series.empty() && !series.latest().data && !series.at(1.0).data && series.timeMin() == 0.0 && series.timeMax() == 0.0,
            "an empty series has no frame at any time");
        const auto a = uniform(1.0f), b = uniform(2.0f), c = uniform(4.0f);
        check(series.push(0.0, a) && series.push(1.0, b) && series.push(3.0, c) && series.size() == 3 && series.version() > v0,
            "frames are appended in time order");
        const uint64_t v1 = series.version();
        check(!series.push(2.0, a) && !series.push(4.0, nullptr) && !series.push(nan, a) && series.size() == 3 && series.version() == v1,
            "an earlier time, no data or a time that is not a number: refused, nothing changed");
        check(series.push(3.0, a) && series.size() == 3 && series.latest().data == a && series.push(3.0, c),
            "the same time again replaces the last frame");
        size_t index = 99;
        check(series.at(-5.0, &index).data == a && index == 0 && series.at(0.99).data == a && series.at(1.0, &index).data == b && index == 1 &&
                  series.at(2.9).data == b && series.at(3.0).data == c && series.at(100.0, &index).data == c && index == 2 &&
                  series.at(nan).data == a,
            "the frame in force: the last not after the time, the first before them all");
        const auto frames = series.frames();
        auto at = Series::bracket(frames, 2.0);
        check(at.lower == 1 && at.upper == 2 && near(at.alpha, 0.5f, 1e-6f), "a time between two frames: both, and how far along");
        at = Series::bracket(frames, 7.0);
        check(at.lower == 2 && at.upper == 2 && Series::bracket(frames, -1.0).upper == 0, "beyond an end: that end alone");
        check(near(series.timeMin(), 0.0, 1e-12) && near(series.timeMax(), 3.0, 1e-12), "it reports its span");

        check(!series.assign({{0.0, a}, {0.0, b}}) && !series.assign({{0.0, a}, {1.0, nullptr}}) && series.size() == 3,
            "assigning times that do not increase, or a frame with no data: refused");
        check(series.assign({{5.0, c}, {6.0, a}}) && series.size() == 2 && series.at(5.5).data == c, "assigning replaces them all");
        series.clear();
        check(series.empty() && series.push(0.5, a), "cleared, it starts anew at any time");
    }

    std::cout << "\na window of the latest\n";
    {
        Series window(3);
        for (int i = 0; i < 10; ++i) {
            window.push(static_cast<double>(i), uniform(static_cast<float>(i)));
        }
        check(window.size() == 3 && near(window.timeMin(), 7.0, 1e-12) && near(window.timeMax(), 9.0, 1e-12) &&
                  window.at(0.0).data->data[0] == 7.0f,
            "a capacity of three keeps the last three");
        std::vector<Series::Frame> many;
        for (int i = 0; i < 5; ++i) many.push_back({static_cast<double>(i), uniform(0.0f)});
        check(window.assign(many) && window.size() == 3 && near(window.timeMin(), 2.0, 1e-12), "assigning more keeps the latest too");
    }

    std::cout << "\nsampling through a series\n";
    {
        Series series;
        series.push(0.0, uniform(1.0f));
        series.push(1.0, uniform(3.0f));
        series.push(5.0, uniform(11.0f));
        const TimeVaryingScalarSampler3D value = makeTimeVaryingScalarSampler(series.frames());
        const Vec3f p{0.5f, 0.5f, 0.5f};
        check(near(value(p, 0.5f), 2.0f, 1e-5f) && near(value(p, 3.0f), 7.0f, 1e-5f), "linear between frames, at their own times");
        check(near(value(p, -1.0f), 1.0f, 1e-6f) && near(value(p, 9.0f), 11.0f, 1e-6f) &&
                  near(value(p, std::numeric_limits<float>::quiet_NaN()), 1.0f, 1e-6f),
            "held before the first and after the last");
        series.push(6.0, uniform(100.0f));
        check(near(value(p, 9.0f), 11.0f, 1e-6f), "a sampler keeps the frames it was made over");
        check(makeTimeVaryingScalarSampler(std::vector<Series::Frame>{})(p, 0.0f) == 0.0f, "no frames: zero");

        TimeSeries<VectorField3D> fields;
        fields.push(0.0, flow(1.0f));
        fields.push(2.0, flow(5.0f));
        const TimeVaryingSampler3D velocity = makeTimeVaryingSampler(fields.frames());
        check(near(velocity(p, 0.5f)[0], 2.0f, 1e-5f) && near(velocity(p, 2.5f)[0], 5.0f, 1e-6f) && velocity(p, 1.0f)[1] == 0.0f,
            "vector fields the same way");
    }

    std::cout << "\nfilled from the in-situ stores\n";
    {
        auto store = std::make_shared<InSituDataStore>();
        auto pressure = std::make_shared<Series>();
        auto velocity = std::make_shared<TimeSeries<VectorField3D>>();
        InSituSeriesRecorder<InSituDataStore> recorder(store);
        recorder.follow("pressure", pressure);
        recorder.follow("velocity", velocity);
        recorder.follow("absent", std::make_shared<Series>());
        auto results = std::make_shared<TimeSeries<DataSet>>();
        auto nothing = std::make_shared<TimeSeries<DataSet>>();
        recorder.followSet(results, {"pressure", "absent"}, {"velocity"});
        recorder.followSet(nothing, {"absent"});
        check(recorder.poll() == 0 && pressure->empty(), "nothing published yet: nothing taken");
        const auto publish = [&](const double time, const int step, const float value) {
            store->beginTimestep(time, step);
            store->publishVolume("pressure", uniform(value));
            store->publishField("velocity", flow(value));
            store->endTimestep();
        };
        publish(0.5, 0, 1.0f);
        check(recorder.poll() == 3 && pressure->size() == 1 && velocity->size() == 1 && near(pressure->timeMax(), 0.5, 1e-12),
            "a timestep: each followed channel gains a frame at its time");
        check(results->size() == 1 && results->latest().data->size() == 2 && results->latest().data->scalar("pressure") == pressure->latest().data &&
                  results->latest().data->vector("velocity") == velocity->latest().data && nothing->empty(),
            "and a followed set a data set of the channels there are; one with none of them gains nothing");
        check(recorder.poll() == 0 && pressure->size() == 1, "polled again before the next: nothing new");
        publish(1.0, 1, 2.0f);
        publish(1.5, 2, 3.0f);
        check(recorder.poll() == 3 && pressure->size() == 2 && pressure->latest().data->data[0] == 3.0f,
            "two timesteps between polls: the later one is taken");
        publish(0.25, 0, 9.0f);
        check(recorder.poll() == 3 && pressure->size() == 1 && results->size() == 1 && near(pressure->timeMin(), 0.25, 1e-12),
            "a simulation started again from an earlier time: the series starts anew");
        check(InSituSeriesRecorder<InSituDataStore>(nullptr).poll() == 0, "no store: nothing");

        auto live = std::make_shared<CoProcessingStore>();
        auto density = std::make_shared<Series>(4);
        InSituSeriesRecorder<CoProcessingStore> liveRecorder(live);
        liveRecorder.follow("density", density);
        // The simulation on its own thread, the recorder polling here.
        std::atomic<bool> done{false};
        std::thread simulation([&] {
            for (int step = 0; step < 50; ++step) {
                live->beginTimestep(0.1 * step, step);
                live->publishVolume("density", uniform(static_cast<float>(step)));
                live->endTimestep();
                std::this_thread::yield();
            }
            done = true;
        });
        size_t taken = 0;
        while (!done) {
            taken += liveRecorder.poll();
        }
        simulation.join();
        taken += liveRecorder.poll();
        const auto frames = density->frames();
        bool increasing = !frames.empty();
        for (size_t i = 1; i < frames.size(); ++i) increasing &= frames[i].time > frames[i - 1].time;
        check(taken >= 1 && density->size() <= 4 && increasing && near(density->timeMax(), 4.9, 1e-9) &&
                  density->latest().data->data[0] == 49.0f,
            "a co-processing store published from another thread: its frames in order, ending at the last");
    }

    std::cout << "\na frame between two\n";
    {
        auto a = uniform(1.0f), b = uniform(3.0f);
        a->quantity = "pressure";
        b->missing.assign(8, 0);
        b->missing[5] = 1;
        const auto mid = blendFrames(*a, *b, 0.25f);
        check(mid && mid->data[0] == 1.5f && mid->data[7] == 1.5f && mid->quantity == "pressure" && mid->version != a->version,
            "two volumes mixed: a quarter of the way, with the first's names and a version of its own");
        check(mid && mid->isMissing(5) && !mid->isMissing(4), "a sample missing in either is missing");
        auto other = std::make_shared<Volume3D>();
        other->resize({3, 2, 2});
        check(!blendFrames(*a, *other, 0.5f), "volumes not sampled alike are not mixed");
        const auto f = blendFrames(*flow(2.0f), *flow(4.0f), 0.5f);
        check(f && f->values[0][0] == 3.0f && f->values[7][1] == 0.0f, "two vector fields, each component");

        DataSet from, to;
        from.set("p", DataSet::Scalar(a));
        from.set("v", DataSet::Vector(flow(2.0f)));
        from.set("only", DataSet::Scalar(a));
        to.set("p", DataSet::Scalar(b));
        to.set("v", DataSet::Vector(flow(4.0f)));
        const auto set = blendFrames(from, to, 0.5f);
        check(set->size() == 3 && set->scalar("p")->data[0] == 2.0f && set->vector("v")->values[0][0] == 3.0f && set->scalar("only") == a,
            "two data sets: arrays in both are mixed by name, one in the first alone is kept");
    }

    std::cout << "\nwhat a cache has loaded\n";
    {
        FakeCache cache;
        cache.steps = {uniform(0.0f), nullptr, uniform(2.0f), uniform(3.0f)};
        const auto frames = loadedFrames<Volume3D>(cache, 4, 0.5);
        Series series;
        check(frames.size() == 3 && near(frames[1].time, 1.0, 1e-12) && series.assign(frames) && series.at(0.6).data == cache.steps[0],
            "its loaded steps at their times, the others left out");
    }

    return finish("time-series");
}
