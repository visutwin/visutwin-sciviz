// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// Line Integral Convolution Through A Volume
//
// The direction of a flow everywhere at once, as Inviwo's lic3d workspace shows it: noise smeared
// along the field's lines (algorithms/lic3d.h) gives a volume of streaks, and a volume rendering
// of the field's speed takes it as its detail, so the streaks carry the speed's colours and the
// slow parts of the box stay clear.
//
//   VectorField3D -> speed volume  -> volumeRender (the volume)  -> colorLegend
//                 -> LIC volume    -> volumeRender (its detail)
//
// Two fields: a tornado (a funnel whose centre wanders with height) and the ABC flow (a steady
// solution of the Euler equations whose lines are chaotic).
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus    R  reset camera    ESC  quit
//   N  the next field                        K  shorter / longer streaks (12, 24, 48 steps)
//   S  other streaks (another seed)          D  the streaks on / off (the speed alone)
//   C  cycle the transfer function           -  =  thinner / denser
//   X  cut the volume open (half of it)
//

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "core/log.h"
#include "exampleApp.h"
#include "../algorithms/lic3d.h"
#include "../components/colorLegend.h"
#include "../components/volumeAxes.h"
#include "../components/volumeRender.h"
#include "../data/transferFunctionPresets.h"
#include "../generators/vectorFieldGenerators3d.h"

using namespace visutwin::canvas;

namespace
{
    constexpr int kFieldSamples = 64;       // the field's grid, a side
    constexpr int kLicSamples = 112;        // the streaks' grid: finer, for finer streaks
    constexpr const char* kFieldNames[2] = {"tornado", "ABC flow"};

    /// A field sampled on a grid: 0 the tornado over (-1, 1)^3, 1 the ABC flow over a period,
    /// (-pi, pi)^3.
    std::shared_ptr<vis::VectorField3D> makeField(const int which)
    {
        const int n = kFieldSamples;
        auto field = std::make_shared<vis::VectorField3D>();
        const float pi = 3.14159265f;
        field->domain = which == 0 ? vis::Domain3D{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}}
                                   : vis::Domain3D{{-pi, -pi, -pi}, {pi, pi, pi}};
        field->resize({n, n, n});
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const int index[3] = {i, j, k};
                    vis::Vec3f p;
                    for (int a = 0; a < 3; ++a) {
                        p[a] = field->domain.min[a] + (field->domain.max[a] - field->domain.min[a]) * float(index[a]) / float(n - 1);
                    }
                    field->at(i, j, k) = which == 0 ? vis::fieldGenerators3d::tornadoField(p, 0.0f, nullptr)
                                                    : vis::fieldGenerators3d::abcFlowField(p, 0.0f, nullptr);
                }
            }
        }
        field->quantity = "velocity";
        field->touch();
        return field;
    }
}

int main()
{
    log::init();
    spdlog::info("*** VisuTwin 3D LIC Example Started ***");

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — 3D Line Integral Convolution", .screen = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.3f, 0.3f, 0.35f, 1.0f), .exposure = 1.0f, .skyboxMip = 3, .skyboxIntensity = 0.08f});

    Entity* flowEntity = nullptr;
    auto* render = vis::example::addScriptEntity<vis::VolumeRender>(app->engine(), "Flow", &flowEntity);
    if (!render) {
        spdlog::error("No volumeRender script");
        return 1;
    }
    render->setSteps(320);
    render->setThreshold(0.12f);     // the slowest of the box is clear
    render->setDetailStrength(1.0f);
    render->setDetailOpacity(1.0f);      // between the streaks the box is clear
    // The tornado's z is up; the engine's up is y.
    flowEntity->setLocalEulerAngles(-90.0f, 0.0f, 0.0f);

    // ── The field, its speed and its streaks ────────────────────────────

    int which = 0;
    int steps = 24;
    uint32_t seed = 1;
    bool streaks = true;
    float thickness = 60.0f;        // opacity through the box at the window's top
    std::shared_ptr<vis::VectorField3D> field;
    std::shared_ptr<vis::Volume3D> lic;
    float across = 2.0f;

    const auto computeStreaks = [&] {
        const auto start = std::chrono::steady_clock::now();
        lic = vis::lic3d::compute(*field, {.dims = {kLicSamples, kLicSamples, kLicSamples}, .steps = steps, .seed = seed,
            .contrast = 0.7f});     // harsher than the default: streaks with clear air between them
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        spdlog::info("{}: streaks of {} steps each way on {}^3 samples, seed {}, in {:.2f} s", kFieldNames[which], steps,
            kLicSamples, seed, seconds);
        render->setDetailVolume(streaks ? lic : nullptr);
    };
    const auto setField = [&] {
        field = makeField(which);
        const auto speed = vis::lic3d::speedVolume(*field);
        across = field->domain.max[0] - field->domain.min[0];
        render->setVolume(speed);
        render->setDensity(thickness / across);
        computeStreaks();
    };
    setField();

    // ── The legend and the axes ─────────────────────────────────────────

    auto* legend = vis::example::addScriptEntity<vis::ColorLegend>(app->engine(), "Legend");
    if (legend) {
        legend->setSource(flowEntity->id());
        legend->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        legend->setFontSize(15);
        legend->setBarLength(260.0f);
        legend->setMargin(60.0f);
    }
    auto* axes = vis::example::addScriptEntity<vis::VolumeAxes>(app->engine(), "Axes");
    if (axes) {
        axes->setSource(flowEntity->id());
        axes->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        axes->setFontSize(14);
        axes->setColor(Color(0.85f, 0.88f, 0.95f, 1.0f));
    }

    // ── Camera ──────────────────────────────────────────────────────────

    // Framed for the tornado's box; the ABC flow's is three times as wide (F frames it).
    const BoundingBox box(Vector3(0.0f, 0.0f, 0.0f), Vector3(1.0f, 1.0f, 1.0f));
    auto& camera = app->addOrbitCamera(box, Vector3(2.2f, 1.6f, 3.2f), 2.4f, 2.2f);
    camera.focusDistance = 4.0f;

    // ── Main loop ───────────────────────────────────────────────────────

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("LIC: N field, K streak length, S seed, D streaks on/off, C transfer function, - = density, X cut open");

    const std::vector<std::string> presets = vis::presets::names();
    bool cut = false;

    app->run(
        [&](const SDL_Event& event) {
            if (event.type != SDL_EVENT_KEY_DOWN) {
                return false;
            }
            switch (event.key.key) {
            case SDLK_N:
                which = (which + 1) % 2;
                setField();
                spdlog::info("Field: {} (F frames it)", kFieldNames[which]);
                return true;
            case SDLK_K:
                steps = steps == 12 ? 24 : steps == 24 ? 48 : 12;
                computeStreaks();
                return true;
            case SDLK_S:
                ++seed;
                computeStreaks();
                return true;
            case SDLK_D:
                streaks = !streaks;
                render->setDetailVolume(streaks ? lic : nullptr);
                spdlog::info("Streaks: {}", streaks ? "on" : "off (the speed alone)");
                return true;
            case SDLK_C: {
                const int next = (render->transferFunction() + 1) % static_cast<int>(presets.size());
                render->setTransferFunction(next);
                spdlog::info("Transfer function: {}", presets[static_cast<size_t>(next)]);
                return true;
            }
            case SDLK_MINUS:
            case SDLK_EQUALS:
                thickness = std::clamp(thickness * (event.key.key == SDLK_EQUALS ? 1.25f : 0.8f), 1.0f, 2000.0f);
                render->setDensity(thickness / across);
                spdlog::info("Density: {:.1f} through the box", thickness);
                return true;
            case SDLK_X:
                cut = !cut;
                render->setClipMax(Vector3(1.0f, cut ? 0.5f : 1.0f, 1.0f));
                spdlog::info("Cut open: {}", cut ? "yes" : "no");
                return true;
            default:
                return false;
            }
        },
        [&](float) {});

    spdlog::info("*** VisuTwin 3D LIC Example Finished ***");
    return 0;
}
