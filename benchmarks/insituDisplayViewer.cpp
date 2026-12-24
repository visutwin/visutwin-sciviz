// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The receiving side of visutwin-insitu-benchmark's display scenario: draws the newest snapshot as
// a slice, and notes which snapshot each frame shows and when the frame reached the screen. The
// benchmark starts it (--viewer); see README.md here.

#include <filesystem>
#include <format>
#include <future>

#include "../viz/examples/exampleApp.h"
#include "insituBenchmarkShared.h"
#include "presentTimes.h"
#include "viz/bridge/sharedVolumeTexture.h"
#include "viz/components/slice.h"
#include "viz/data/transferFunctionPresets.h"

using namespace bench;
using namespace visutwin::canvas;

namespace
{
    constexpr auto kStill = 1500ms;    // how long the frame rate without updates is taken
    constexpr auto kSettle = 200ms;    // for the last update before it to be drawn

    struct Frame
    {
        int64_t begin = 0;       ///< The snapshot to show was chosen.
        int64_t submitted = 0;   ///< Everything was handed to the GPU.
        int step = -1;
        uint32_t revision = 0;
        int64_t drawable = -1;   ///< Its place in PresentTimes; -1: it got none.
        int64_t presented = 0;   ///< 0: it never reached the screen.
        int marker = -1;         ///< What its pixels show, when checked: 0, 1, or 2 for neither.
    };

    /// The marker's colour in the middle of a captured frame.
    int readMarker(const std::string& path)
    {
        SDL_Surface* image = SDL_LoadPNG(path.c_str());
        uint8_t red = 0, green = 0, blue = 0, alpha = 0;
        const bool read = image && SDL_ReadSurfacePixel(image, image->w / 2, image->h / 2, &red, &green, &blue, &alpha);
        SDL_DestroySurface(image);
        if (!read) throw std::runtime_error("no capture at " + path);
        return green >= 192 ? 1 : green <= 64 ? 0 : 2;
    }

    json watch(const Run& run, TransportReceiver& receiver, TimedReader& reader, InSituDataStore& store)
    {
        const auto app = example::ExampleApp::create({.title = "In-situ benchmark: leave this window uncovered"});
        if (!app) throw std::runtime_error("no window");
        SDL_SetWindowAlwaysOnTop(app->window(), true);   // a covered window is not presented
        SDL_RaiseWindow(app->window());
        app->setLook({.ambient = Color(0, 0, 0, 1), .exposure = 1.0f, .envAtlas = ""});
        PresentTimes presents(SDL_GetRenderMetalLayer(SDL_GetRenderer(app->window())));

        auto* slice = example::addScriptEntity<Slice>(app->engine(), "Slice");
        if (!slice) throw std::runtime_error("no slice component");
        const auto names = presets::names();
        slice->setTransferFunction(static_cast<int>(std::ranges::find(names, "grayscale") - names.begin()));
        slice->setNormal(Vector3(0.0f, 0.0f, 1.0f));
        slice->setWindowMin(0.0f);
        slice->setWindowMax(2.0f);
        app->addOrbitCamera(BoundingBox(Vector3(0.5f, 0.5f, 0.5f), Vector3(0.5f, 0.5f, 0.5f)), Vector3(0.5f, 0.5f, 2.5f), 2.0f, 1.0f);

        std::vector<Frame> frames;
        std::atomic<uint32_t> drawn{0};   // the last revision handed to the GPU
        uint64_t taken = 0;
        InSituDataStore::Snapshot coming;   // on its way to the GPU
        std::future<std::shared_ptr<VolumeTexture3D>> upload;
        app->frameTime();
        const auto drawFrame = [&] {
            app->engine().waitForNextFrame();
            if (!app->pollEvents()) throw std::runtime_error("the window was closed");
            Frame frame = frames.empty() ? Frame{} : frames.back();
            frame.marker = -1;
            frame.begin = now();
            if (const uint64_t count = store.timestepCount(); count != taken && !upload.valid()) {
                taken = count;
                coming = store.getLiveSnapshot();
                upload = uploadVolumeTexture(coming.volumes.at("field"), app->device().get());
            }
            std::shared_ptr<VolumeTexture3D> uploaded;   // until the slice has it
            if (upload.valid() && upload.wait_for(0s) == std::future_status::ready) {
                uploaded = upload.get();
                slice->setVolume(coming.volumes.at("field"));
                frame.step = coming.step;
                frame.revision = coming.steeringRevision;
            }
            const bool capture = !run.captures.empty() && !frames.empty() && frame.revision != frames.back().revision;
            const std::string path = capture ? std::format("{}/run{}-revision{}.png", run.captures, run.id, frame.revision) : "";
            if (capture) app->device()->requestScreenshot(path);
            const size_t before = frames.empty() ? 0 : static_cast<size_t>(frames.back().drawable + 1);
            app->engine().update(app->frameTime());
            app->engine().render();
            frame.submitted = now();
            const size_t acquired = presents.acquired();
            frame.drawable = acquired > before ? static_cast<int64_t>(acquired) - 1 : -1;
            if (capture) frame.marker = readMarker(path);
            frames.push_back(frame);
            drawn.store(frame.revision);
        };
        // Shaders and pipelines are made before the simulation starts.
        for (int i = 0; i < 30; ++i) drawFrame();
        announceReady(receiver);

        // The requests wait for their answers, so they have a thread of their own.
        int64_t stillFrom = 0, stillTo = 0, liveFrom = 0, liveTo = 0;
        auto steering = std::async(std::launch::async, [&] {
            if (!reader.wait([&](const auto& a) { return !a.empty() && a.back().step >= run.warmup; })) {
                throw std::runtime_error("no snapshots to draw");
            }
            receiver.call("pause", nullptr, kPatience);
            std::this_thread::sleep_for(kSettle);
            stillFrom = now();
            std::this_thread::sleep_for(kStill);
            stillTo = now();
            receiver.call("resume", nullptr, kPatience);
            const auto seen = reader.arrivals().size();
            reader.wait([&](const auto& a) { return a.size() >= seen + 2; });
            liveFrom = now();
            // One change at a time, and the next at a random phase of the display's refresh too.
            std::mt19937 random(static_cast<uint32_t>(run.id) + 1);
            json rows = steer(run, receiver, reader, [&](const uint32_t revision) {
                while (drawn.load() < revision && !reader.lost()) std::this_thread::sleep_for(1ms);
                std::this_thread::sleep_for(std::chrono::microseconds(std::uniform_int_distribution(30'000, 60'000)(random)));
            });
            liveTo = now();
            return rows;
        });
        try {
            while (steering.wait_for(0s) != std::future_status::ready) drawFrame();
        } catch (...) {
            receiver.transport()->interrupt();   // or the thread would wait for an answer to its end
            throw;
        }
        json rows = steering.get();

        // Until the last change is on the screen, and what became of every frame before it is known.
        const auto revisionOf = [](const json& row) { return row[1].get<uint32_t>(); };
        const auto settle = [&] {
            const auto times = presents.times();
            for (auto& f : frames) f.presented = f.drawable >= 0 ? std::max<int64_t>(0, times[static_cast<size_t>(f.drawable)]) : 0;
            return std::ranges::any_of(frames, [&](const Frame& f) { return f.presented > 0 && f.revision >= revisionOf(rows.back()); });
        };
        const int64_t deadline = now() + std::chrono::nanoseconds(5s).count();
        while (!settle()) {
            if (now() > deadline) throw std::runtime_error("the last change was not presented: is the window covered or the display off?");
            drawFrame();
        }

        int marker = 0;
        size_t next = 0;
        for (const Frame& f : frames) {
            while (next < rows.size() && revisionOf(rows[next]) <= f.revision) marker = markerOf(static_cast<int>(next++));
            if (f.marker >= 0 && next > 0 && f.marker != marker) {
                throw std::runtime_error(std::format("the frame of revision {} shows marker {}, not {}", f.revision, f.marker, marker));
            }
        }
        for (auto& row : rows) {
            const auto shown = std::ranges::find_if(frames, [&](const Frame& f) { return f.presented > 0 && f.revision >= revisionOf(row); });
            if (shown == frames.end()) throw std::runtime_error("a change was never presented");
            row.insert(row.end(), {shown->begin, shown->submitted, shown->presented});
        }

        json out = json::array();
        for (size_t i = 0; i < frames.size(); ++i) {
            const Frame& f = frames[i];
            const char* phase = f.begin >= stillFrom && f.begin < stillTo ? "still" : f.begin >= liveFrom && f.begin < liveTo ? "live" : "other";
            out.push_back({i, phase, f.begin, f.step, f.revision, f.submitted, f.presented});
        }
        int width = 0, height = 0;
        SDL_GetWindowSizeInPixels(app->window(), &width, &height);
        const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(app->window()));
        return {{"steering", std::move(rows)}, {"frames", std::move(out)},
            {"display", std::format("{}x{} pixels, display at {:.0f} Hz, vsync {}", width, height, mode ? mode->refresh_rate : 0.0f,
                app->device()->vsync() ? "on" : "off")}};
    }
}

int main(const int argc, char** argv)
{
    if (argc != 5 || std::string(argv[1]) != "--role") {
        std::fprintf(stderr, "visutwin-insitu-benchmark starts this: --viewer %s\n", argv[0]);
        return 2;
    }
    return playRole("viewer", argv[3], argv[4], [](const Run& run) {
        return receiveRun(run, [&](TransportReceiver& receiver, TimedReader& reader, InSituDataStore& store) {
            return watch(run, receiver, reader, store);
        });
    });
}
