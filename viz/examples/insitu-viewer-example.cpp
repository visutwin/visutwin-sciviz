// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The visualization half of the two-process in-situ example: a TransportReceiver takes the
// snapshots visutwin-insitu-simulation sends into an InSituDataStore, each step is recorded as a
// data set, and the latest is shown as a slice, a shell and glyphs. The keys steer the simulation
// over JSON-RPC: the adaptor's built-in methods and the simulation's own.
//
//   visutwin-insitu-viewer [--tcp [host:]port | --shm /name] [--token secret]
//
// TCP (default 127.0.0.1:9876): start this first; it listens, and takes the simulation back if
// it restarts. Shared memory: start the simulation first; this attaches to its region.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom      F  focus    ESC  quit
//   P  pause / resume the simulation          R  reset it to time 0
//   Up / Down  orbit faster / slower           + / -  a sharper / softer blob
//   1 / 2 / 5  send every 1st / 2nd / 5th step I  print the simulation's status
//   S  the slice shows density / speed
//

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>

#include "core/log.h"
#include "exampleApp.h"
#include "../components/colorLegend.h"
#include "../components/dataSetSource.h"
#include "../components/glyphs.h"
#include "../components/isosurface.h"
#include "../components/slice.h"
#include "../components/timeSeriesSource.h"
#include "../insitu/networkTransport.h"
#include "../insitu/sharedMemoryTransport.h"
#include "../insitu/transportAdaptor.h"
#include "../temporal/inSituSeries.h"

using namespace visutwin::canvas;

namespace
{
    template <class S>
    S* addScript(Engine& engine, Entity* entity)
    {
        if (!engine.scripts()->has(S::scriptName())) {
            engine.scripts()->template registerType<S>();
        }
        return entity->script()->template create<S>();
    }

    /// The result of a JSON-RPC response, logged; its error, logged as one.
    void report(const char* what, const vis::rpc::json& response)
    {
        if (response.contains("error")) {
            spdlog::warn("{}: {}", what, response["error"].value("message", std::string("failed")));
        } else {
            spdlog::info("{}: {}", what, response.value("result", vis::rpc::json(nullptr)).dump());
        }
    }
}

int main(const int argc, char** argv)
{
    log::init();
    spdlog::info("*** VisuTwin In-Situ Viewer Example Started ***");

    bool shm = false;
    std::string host = "127.0.0.1", shmName = "/visutwin-insitu", token;
    uint16_t port = 9876;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool hasValue = i + 1 < argc;
        if (arg == "--tcp" && hasValue) {
            const std::string v = argv[++i];
            const auto colon = v.rfind(':');
            if (colon != std::string::npos) host = v.substr(0, colon);
            port = static_cast<uint16_t>(std::atoi(v.c_str() + (colon == std::string::npos ? 0 : colon + 1)));
        } else if (arg == "--shm" && hasValue) {
            shm = true;
            shmName = argv[++i];
        } else if (arg == "--token" && hasValue) {
            token = argv[++i];
        } else {
            spdlog::error("usage: visutwin-insitu-viewer [--tcp [host:]port | --shm /name] [--token secret]");
            return 2;
        }
    }

    std::shared_ptr<vis::Transport> transport;
    if (shm) {
        transport = std::make_shared<vis::SharedMemoryTransport>(vis::SharedMemoryConfig{.name = shmName});
    } else {
        transport = std::make_shared<vis::NetworkServerTransport>(
            vis::NetworkConfig{.host = host, .port = port, .token = token, .role = "visualization"});
    }
    const auto store = std::make_shared<vis::InSituDataStore>();
    vis::TransportReceiver receiver(transport, store);
    receiver.setOnNotification([](const std::string& method, const vis::rpc::json& params) {
        if (method == "lap") spdlog::info("The blob came round: lap {} at time {:.2f}", params.value("lap", 0), params.value("time", 0.0));
    });

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — A Simulation In Another Process", .screen = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.35f, 0.35f, 0.4f, 1.0f), .exposure = 1.0f, .skyboxMip = 3, .skyboxIntensity = 0.25f});

    // A server waits in start() for its client, and a shared region may not be there yet: connect
    // on a thread of its own, so the window is up meanwhile.
    std::atomic<bool> quitting{false}, connected{false};
    std::thread connecting([&] {
        struct Done { std::atomic<bool>& flag; ~Done() { flag.store(true); } } done{connected};
        if (shm) spdlog::info("Attaching to {}: start visutwin-insitu-simulation --shm {} if it is not running", shmName, shmName);
        else spdlog::info("Listening on {}:{}: start visutwin-insitu-simulation --tcp {}", host, port, port);
        bool said = false;
        while (!quitting.load()) {
            if (receiver.start()) {
                spdlog::info("The simulation is connected");
                return;
            }
            if (!said) {
                spdlog::info("Not yet: {}", transport->lastError());
                said = true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
    });

    const auto results = std::make_shared<vis::TimeSeries<vis::DataSet>>(120);
    vis::InSituSeriesRecorder<vis::InSituDataStore> recorder(store);
    recorder.followSet(results, {"density"}, {"velocity"});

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
        source->setFollowLatest(true);
    }
    sets[0]->setScalar("density");
    sets[1]->setScalar("density");
    slice->setNormal(Vector3(0.0f, 1.0f, 0.0f));
    slice->setWindowMin(0.0f);
    slice->setWindowMax(1.2f);
    slice->setContours(6);
    shell->setIsovalue(0.5f);
    shell->setOpacity(0.45f);
    shell->setColor(Color(0.85f, 0.9f, 1.0f, 1.0f));
    glyphs->setStride(2);
    glyphs->setScale(0.07f);

    if (auto* legend = vis::example::addScriptEntity<vis::ColorLegend>(app->engine(), "Legend")) {
        legend->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        legend->setFontSize(15);
        legend->setBarLength(260.0f);
        legend->setMargin(60.0f);
        legend->setSource(sliceEntity->id());
    }

    const BoundingBox box(Vector3(0.0f, 0.0f, 0.0f), Vector3(1.0f, 1.0f, 1.0f));
    auto& camera = app->addOrbitCamera(box, Vector3(2.4f, 2.2f, 3.0f), 2.4f, 2.2f);
    camera.focusDistance = 4.0f;

    spdlog::info("Controls: P pause / resume, R reset, Up / Down orbit speed, + / - sharpness, 1 / 2 / 5 send every Nth step, "
                 "I status, S density / speed, ESC quit");

    // The simulation answers between its steps (50 ms apart), so a call waits about that long.
    constexpr auto kWait = std::chrono::milliseconds(500);
    float orbitSpeed = 0.8f, sharpness = 1.0f;
    bool paused = false;

    app->run(
        [&](const SDL_Event& event) {
            if (event.type != SDL_EVENT_KEY_DOWN) {
                return false;
            }
            if (!receiver.isRunning() && event.key.key != SDLK_S) {
                spdlog::info("No simulation connected yet");
                return false;
            }
            switch (event.key.key) {
            case SDLK_P:
                paused = !paused;
                report(paused ? "pause" : "resume", receiver.call(paused ? "pause" : "resume", nullptr, kWait));
                return true;
            case SDLK_R:
                report("reset", receiver.call("reset", nullptr, kWait));
                return true;
            case SDLK_UP:
            case SDLK_DOWN:
                orbitSpeed = std::clamp(orbitSpeed * (event.key.key == SDLK_UP ? 1.25f : 0.8f), 0.05f, 10.0f);
                report("setOrbitSpeed", receiver.call("setOrbitSpeed", {{"value", orbitSpeed}}, kWait));
                return true;
            case SDLK_EQUALS:
            case SDLK_MINUS:
                sharpness = std::clamp(sharpness * (event.key.key == SDLK_EQUALS ? 1.25f : 0.8f), 0.1f, 10.0f);
                report("setSharpness", receiver.call("setSharpness", {{"value", sharpness}}, kWait));
                return true;
            case SDLK_1:
            case SDLK_2:
            case SDLK_5: {
                const int every = event.key.key == SDLK_1 ? 1 : event.key.key == SDLK_2 ? 2 : 5;
                report("setFrequency", receiver.call("setFrequency", {{"everyNSteps", every}}, kWait));
                return true;
            }
            case SDLK_I: {
                report("status", receiver.call("status", nullptr, kWait));
                const auto stats = receiver.stats();
                spdlog::info("received {} snapshots, {:.1f} MB, {} reconnects", stats.receivedSnapshots,
                    double(stats.bytesReceived) / 1.0e6, stats.reconnects);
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
            default:
                return false;
            }
        },
        [&](float) { recorder.poll(); });

    // Wake the connecting thread wherever it waits, then stop the receiver. Again until it is out:
    // a listen() it was just starting clears an earlier interrupt.
    quitting.store(true);
    while (!connected.load()) {
        transport->interrupt();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    connecting.join();
    receiver.stop();

    spdlog::info("{} snapshots received", receiver.stats().receivedSnapshots);
    spdlog::info("*** VisuTwin In-Situ Viewer Example Finished ***");
    return 0;
}
