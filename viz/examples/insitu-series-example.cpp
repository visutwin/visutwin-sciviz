// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A simulation on its own thread publishes a density volume and a velocity field through a
// CoProcessingStore; the window records each step as a data set in a time series and shows the
// latest as a slice, a shell and glyphs, each picking its array by name. The record (the last 120 steps) can be stopped, stepped and played back
// while the simulation runs on.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus    R  reset camera    ESC  quit
//   L  follow the simulation      Space  play / pause the record      [ ]  a step back / on
//   S  the slice shows density / speed (or start on speed: visutwin-insitu-series speed)
//

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <string_view>
#include <thread>

#include "core/log.h"
#include "exampleApp.h"
#include "insituBlob.h"
#include "../components/colorLegend.h"
#include "../components/dataSetSource.h"
#include "../components/glyphs.h"
#include "../components/isosurface.h"
#include "../components/slice.h"
#include "../components/timeSeriesSource.h"
#include "../components/volumeAxes.h"
#include "../insitu/coProcessingStore.h"
#include "../temporal/inSituSeries.h"

using namespace visutwin::canvas;

namespace
{
    constexpr double kTimestep = 0.05;

    /// A second viz script on an entity that has one.
    template <class S>
    S* addScript(Engine& engine, Entity* entity)
    {
        if (!engine.scripts()->has(S::scriptName())) {
            engine.scripts()->template registerType<S>();
        }
        return entity->script()->template create<S>();
    }
}

int main(const int argc, char** argv)
{
    log::init();
    spdlog::info("*** VisuTwin In-Situ Series Example Started ***");

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — A Running Simulation As A Time Series", .screen = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.35f, 0.35f, 0.4f, 1.0f), .exposure = 1.0f, .skyboxMip = 3, .skyboxIntensity = 0.25f});

    const auto store = std::make_shared<vis::CoProcessingStore>();
    const auto results = std::make_shared<vis::TimeSeries<vis::DataSet>>(120);
    vis::InSituSeriesRecorder<vis::CoProcessingStore> recorder(store);
    recorder.followSet(results, {"density"}, {"velocity"});

    // Each entity's series comes first and its data set next, so the rest draw this update's frame.
    Entity* sliceEntity = nullptr;
    Entity* shellEntity = nullptr;
    Entity* glyphEntity = nullptr;
    vis::TimeSeriesSource* sources[3] = {
        vis::example::addScriptEntity<vis::TimeSeriesSource>(app->engine(), "Slice", &sliceEntity),
        vis::example::addScriptEntity<vis::TimeSeriesSource>(app->engine(), "Shell", &shellEntity),
        vis::example::addScriptEntity<vis::TimeSeriesSource>(app->engine(), "Glyphs", &glyphEntity)};
    if (!sources[0] || !sources[1] || !sources[2]) {
        spdlog::error("The timeSeries script is missing");
        return 1;
    }
    vis::DataSetSource* sets[3] = {addScript<vis::DataSetSource>(app->engine(), sliceEntity),
        addScript<vis::DataSetSource>(app->engine(), shellEntity), addScript<vis::DataSetSource>(app->engine(), glyphEntity)};
    auto* slice = addScript<vis::Slice>(app->engine(), sliceEntity);
    auto* shell = addScript<vis::Isosurface>(app->engine(), shellEntity);
    auto* glyphs = addScript<vis::Glyphs>(app->engine(), glyphEntity);
    if (!sets[0] || !sets[1] || !sets[2] || !slice || !shell || !glyphs) {
        spdlog::error("A viz script is missing");
        return 1;
    }
    for (auto* source : sources) {
        source->setDataSets(results);
        source->setInterpolate(true);   // the record plays smoothly between steps
    }
    // Optionally start with the slice on speed: visutwin-insitu-series speed
    const bool startOnSpeed = argc > 1 && std::string_view(argv[1]) == "speed";
    sets[0]->setScalar(startOnSpeed ? "velocity" : "density");
    sets[1]->setScalar("density");

    // A fixed window: the colours mean the same from step to step.
    slice->setNormal(Vector3(0.0f, 1.0f, 0.0f));
    slice->setWindowMin(0.0f);
    slice->setWindowMax(startOnSpeed ? 1.8f : 1.2f);
    slice->setContours(6);
    shell->setIsovalue(0.5f);
    shell->setOpacity(0.45f);
    shell->setColor(Color(0.85f, 0.9f, 1.0f, 1.0f));
    glyphs->setStride(2);
    glyphs->setScale(0.07f);

    auto* legend = vis::example::addScriptEntity<vis::ColorLegend>(app->engine(), "Legend");
    if (legend) {
        legend->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        legend->setFontSize(15);
        legend->setBarLength(260.0f);
        legend->setMargin(60.0f);
        legend->setSource(sliceEntity->id());
    }
    auto* axes = vis::example::addScriptEntity<vis::VolumeAxes>(app->engine(), "Axes");
    if (axes) {
        axes->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        axes->setFontSize(14);
        axes->setColor(Color(0.85f, 0.88f, 0.95f, 1.0f));
        axes->setSource(sliceEntity->id());
    }

    const BoundingBox box(Vector3(0.0f, 0.0f, 0.0f), Vector3(1.0f, 1.0f, 1.0f));
    auto& camera = app->addOrbitCamera(box, Vector3(2.4f, 2.2f, 3.0f), 2.4f, 2.2f);
    camera.focusDistance = 4.0f;

    // The simulation: a step every 50 ms, published whole.
    std::atomic<bool> running{true};
    std::thread simulation([&] {
        for (int step = 0; running.load(std::memory_order_acquire); ++step) {
            const double time = step * kTimestep;
            auto volume = vis::example::blob::density(time, 0.8 * time);
            auto field = vis::example::blob::velocity(0.8 * time);
            store->beginTimestep(time, step);
            store->publishVolume("density", std::move(volume));
            store->publishField("velocity", std::move(field));
            store->endTimestep();
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("L follow the simulation, Space play / pause the record, [ ] a step back / on, S the slice shows density / speed");

    const auto each = [&](const auto& set) {
        for (auto* source : sources) set(*source);
    };

    app->run(
        [&](const SDL_Event& event) {
            if (event.type != SDL_EVENT_KEY_DOWN) {
                return false;
            }
            switch (event.key.key) {
            case SDLK_L:
                each([](vis::TimeSeriesSource& s) { s.setPlaying(false); s.setFollowLatest(true); });
                spdlog::info("Following the simulation");
                return true;
            case SDLK_SPACE: {
                const bool play = !sources[0]->playing();
                const float from = sources[0]->followLatest() ? sources[0]->timeMin() : sources[0]->time();
                each([&](vis::TimeSeriesSource& s) { s.setTime(from); s.setLoop(true); s.setPlaying(play); });
                spdlog::info("{} the record, {:.2f} to {:.2f}", play ? "Playing" : "Paused", sources[0]->timeMin(), sources[0]->timeMax());
                return true;
            }
            case SDLK_S: {
                // A vector array picked as the scalar gives its magnitude.
                const bool speed = sets[0]->scalar() == "density";
                sets[0]->setScalar(speed ? "velocity" : "density");
                slice->setWindowMax(speed ? 1.8f : 1.2f);
                spdlog::info("The slice shows {}", speed ? "speed" : "density");
                return true;
            }
            case SDLK_LEFTBRACKET:
            case SDLK_RIGHTBRACKET: {
                const float step = static_cast<float>(event.key.key == SDLK_RIGHTBRACKET ? kTimestep : -kTimestep);
                const float to = std::clamp(sources[0]->frameTime() + step, sources[0]->timeMin(), sources[0]->timeMax());
                each([&](vis::TimeSeriesSource& s) { s.setPlaying(false); s.setTime(to); });
                spdlog::info("At {:.2f} of {:.2f} to {:.2f}", to, sources[0]->timeMin(), sources[0]->timeMax());
                return true;
            }
            default:
                return false;
            }
        },
        [&](float) { recorder.poll(); });

    running.store(false, std::memory_order_release);
    store->shutdown();
    simulation.join();

    spdlog::info("{} steps simulated; the last {} kept, {:.2f} to {:.2f}", store->timestepCount(), results->size(), results->timeMin(),
        results->timeMax());
    spdlog::info("*** VisuTwin In-Situ Series Example Finished ***");
    return 0;
}
