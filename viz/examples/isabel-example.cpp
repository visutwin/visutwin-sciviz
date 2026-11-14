// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// Hurricane Isabel, Three Fields In One March
//
// Cloud water, precipitation and upward wind of hurricane Isabel (the IEEE Visualization 2004
// contest data, as Inviwo ships it: Isabel-Cloud.pvm, Isabel-Precip.pvm, Isabel-Upwind.pvm),
// drawn the way Inviwo's multichannel_storm_isabel workspace does: one raycaster marching all
// three at once, each through a transfer function of its own, so the rain is seen inside the
// cloud and the updrafts inside both, hiding each other as they should.
//
//   three volumes -> volumeRender (the volume and two channels) -> colorLegend, volumeAxes
//
// The files are looked for in a `volumes` folder of VISUTWIN_DATA_PATH (loaders/dataPaths.h):
//
//   export VISUTWIN_DATA_PATH=~/sources/visualization/inviwo/data
//
// With none found a made-up storm stands in: a spiral cloud band, rain under it, an updraft ring
// around the eye.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus    R  reset camera    ESC  quit
//   1 2 3  cloud, precipitation, upward wind on / off
//   G  the legend explains the next field       L  lighting on / off (each field by its own gradient)
//   I  the upward wind as a surface (its own isosurface) / as haze
//   -  =  thinner / denser                       B  axes on / off
//

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "core/log.h"
#include "exampleApp.h"
#include "../components/colorLegend.h"
#include "../components/volumeAxes.h"
#include "../components/volumeRender.h"
#include "../loaders/dataPaths.h"
#include "../loaders/pvmLoader.h"

using namespace visutwin::canvas;

namespace
{
    constexpr int kFields = 3;
    constexpr const char* kFiles[kFields] = {"Isabel-Cloud.pvm", "Isabel-Precip.pvm", "Isabel-Upwind.pvm"};
    constexpr const char* kNames[kFields] = {"cloud water", "precipitation", "upward wind"};

    /// A made-up storm on a flat box: field 0 a spiral cloud band, 1 rain below it, 2 an updraft
    /// ring around the eye. Values 0 to 1.
    std::shared_ptr<vis::Volume3D> makeStorm(const int field)
    {
        const vis::Vec3i dims{96, 96, 32};
        auto volume = std::make_shared<vis::Volume3D>();
        volume->domain = {{-250.0f, -250.0f, -50.0f}, {250.0f, 250.0f, 50.0f}};
        volume->resize(dims);
        for (int k = 0; k < dims[2]; ++k) {
            for (int j = 0; j < dims[1]; ++j) {
                for (int i = 0; i < dims[0]; ++i) {
                    const float x = 2.0f * float(i) / float(dims[0] - 1) - 1.0f;
                    const float y = 2.0f * float(j) / float(dims[1] - 1) - 1.0f;
                    const float z = float(k) / float(dims[2] - 1);      // 0 at the sea, 1 at the top
                    const float r = std::sqrt(x * x + y * y);
                    const float angle = std::atan2(y, x);
                    // Two arms winding out of the eye.
                    const float arms = 0.5f + 0.5f * std::cos(2.0f * angle - 9.0f * r);
                    const float reach = std::exp(-2.5f * r * r) * (1.0f - std::exp(-60.0f * r * r));
                    float value = 0.0f;
                    if (field == 0) {
                        value = arms * reach * std::exp(-8.0f * (z - 0.6f) * (z - 0.6f));
                    } else if (field == 1) {
                        value = arms * arms * reach * std::clamp(1.0f - z / 0.5f, 0.0f, 1.0f);
                    } else {
                        const float ring = std::exp(-120.0f * (r - 0.18f) * (r - 0.18f));
                        value = ring * std::sin(3.14159265f * z);
                    }
                    volume->at(i, j, k) = value;
                }
            }
        }
        volume->touch();
        return volume;
    }

    /// The three fields: the files when all are found and read, else the made-up storm.
    std::array<std::shared_ptr<vis::Volume3D>, kFields> loadFields()
    {
        std::array<std::shared_ptr<vis::Volume3D>, kFields> fields;
        bool read = true;
        for (int f = 0; f < kFields && read; ++f) {
            const std::string path = vis::findDataFile("volumes", kFiles[f]);
            if (path.empty()) {
                spdlog::warn("{} not found: set VISUTWIN_DATA_PATH to Inviwo's data folder", kFiles[f]);
                read = false;
                break;
            }
            auto result = vis::loadPvm(path);
            if (!result.success || !result.volume) {
                spdlog::warn("{}", result.error.empty() ? path + " is not a PVM volume" : result.error);
                read = false;
                break;
            }
            fields[static_cast<size_t>(f)] = result.volume;
            fields[static_cast<size_t>(f)]->touch();
        }
        if (!read) {
            spdlog::info("Showing a made-up storm instead");
            for (int f = 0; f < kFields; ++f) {
                fields[static_cast<size_t>(f)] = makeStorm(f);
            }
        }
        for (int f = 0; f < kFields; ++f) {
            auto& volume = *fields[static_cast<size_t>(f)];
            if (volume.quantity.empty()) volume.quantity = kNames[f];
            const auto [low, high] = volume.valueRange();
            spdlog::info("{}: {} x {} x {} samples, {} to {}", kNames[f], volume.dims[0], volume.dims[1], volume.dims[2], low, high);
        }
        return fields;
    }

    /// A field's transfer function over its window: clear where there is little of it, then its
    /// own colour, denser toward the top.
    std::vector<vis::TFStop> stopsOf(const int field)
    {
        switch (field) {
        case 0:     // cloud: a thin white haze
            return {{0.00f, {0.80f, 0.85f, 0.95f, 0.00f}}, {0.12f, {0.85f, 0.88f, 0.95f, 0.00f}},
                    {0.50f, {0.95f, 0.96f, 1.00f, 0.25f}}, {1.00f, {1.00f, 1.00f, 1.00f, 0.60f}}};
        case 1:     // precipitation: blue to cyan
            return {{0.00f, {0.05f, 0.20f, 0.70f, 0.00f}}, {0.10f, {0.05f, 0.25f, 0.80f, 0.00f}},
                    {0.45f, {0.10f, 0.50f, 1.00f, 0.55f}}, {1.00f, {0.50f, 0.95f, 1.00f, 1.00f}}};
        default:    // upward wind: orange to yellow
            return {{0.00f, {0.80f, 0.20f, 0.05f, 0.00f}}, {0.30f, {0.85f, 0.25f, 0.05f, 0.00f}},
                    {0.60f, {1.00f, 0.50f, 0.10f, 0.70f}}, {1.00f, {1.00f, 0.95f, 0.40f, 1.00f}}};
        }
    }
}

int main()
{
    log::init();
    spdlog::info("*** VisuTwin Hurricane Isabel Example Started ***");

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — Hurricane Isabel", .screen = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.3f, 0.3f, 0.35f, 1.0f), .exposure = 1.0f, .skyboxMip = 3, .skyboxIntensity = 0.08f});

    // ── The fields, in one volumeRender ─────────────────────────────────

    const auto fields = loadFields();
    const vis::Volume3D& first = *fields[0];
    const vis::Vec3f& lo = first.domain.min;
    const vis::Vec3f& hi = first.domain.max;
    const Vector3 size(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const float across = std::max({size.getX(), size.getY(), size.getZ()});

    Entity* stormEntity = nullptr;
    auto* render = vis::example::addScriptEntity<vis::VolumeRender>(app->engine(), "Isabel", &stormEntity);
    if (!render) {
        spdlog::error("No volumeRender script");
        return 1;
    }
    // The first field is the volume itself; the others are channels over its box.
    // Opacity across the box's longest side at a transfer function's alpha 1. High: the box is
    // far wider than the storm is tall, and most of it holds nothing.
    float thickness = 120.0f;
    bool shown[kFields] = {true, true, true};
    bool windSurface = false;       // the upward wind drawn as an isosurface of its own
    render->setVolume(fields[0]);
    render->setTransferStops(stopsOf(0));
    render->setOpacityFrom(vis::VolumeRender::OpacityFrom::TransferFunction);
    render->setSteps(384);
    for (int f = 1; f < kFields; ++f) {
        render->setChannelVolume(f, fields[static_cast<size_t>(f)]);
        render->setChannelTransferStops(f, stopsOf(f));
    }
    const auto applyLooks = [&] {
        // The opacity is per unit of distance, so it is set for the box's size. A field not
        // shown: the volume itself has no density, a channel is not enabled.
        render->setDensity(shown[0] ? thickness / across : 0.0f);
        for (int f = 1; f < kFields; ++f) {
            auto look = render->channelLook(f);
            look.enabled = shown[f];
            look.opacityFrom = vis::VolumeRender::OpacityFrom::TransferFunction;
            look.density = thickness / across;
            if (f == 2) {
                // The wind as a surface where it is half its strongest, in place of its haze.
                const auto [low, high] = fields[2]->valueRange();
                look.isosurface = windSurface;
                look.isovalue = low + 0.5f * (high - low);
                look.isoColor = {1.0f, 0.62f, 0.15f, 1.0f};
                look.density = windSurface ? 0.0f : look.density;
            }
            render->setChannelLook(f, look);
        }
    };
    applyLooks();
    // The data's third axis is height; the engine's up is y.
    stormEntity->setLocalEulerAngles(-90.0f, 0.0f, 0.0f);

    // ── The legend and the axes ─────────────────────────────────────────

    int explained = 0;      // the field the legend explains
    auto* legend = vis::example::addScriptEntity<vis::ColorLegend>(app->engine(), "Legend");
    if (legend) {
        legend->setSource(stormEntity->id());
        legend->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        legend->setFontSize(15);
        legend->setBarLength(260.0f);
        legend->setMargin(60.0f);
    }
    auto* axes = vis::example::addScriptEntity<vis::VolumeAxes>(app->engine(), "Axes");
    if (axes) {
        axes->setSource(stormEntity->id());
        axes->setTitle(2, "height");
        axes->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        axes->setFontSize(14);
        axes->setColor(Color(0.85f, 0.88f, 0.95f, 1.0f));
    }

    // ── Camera ──────────────────────────────────────────────────────────

    // The box as the entity turns it: (x, y, z) to (x, z, -y).
    const Vector3 centre((lo[0] + hi[0]) * 0.5f, (lo[2] + hi[2]) * 0.5f, -(lo[1] + hi[1]) * 0.5f);
    const BoundingBox box(centre, Vector3(size.getX() * 0.5f, size.getZ() * 0.5f, size.getY() * 0.5f));
    auto& camera = app->addOrbitCamera(box, centre + Vector3(across * 0.5f, across * 0.9f, across * 1.1f), across * 1.2f, 2.2f);
    camera.focusDistance = across * 1.6f;

    // ── Main loop ───────────────────────────────────────────────────────

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("Storm: 1 2 3 cloud / precipitation / upward wind, G legend's field, L lighting, I wind as a surface, - = density, B axes");

    std::string caption;
    int channels = -1;

    app->run(
        [&](const SDL_Event& event) {
            if (event.type != SDL_EVENT_KEY_DOWN) {
                return false;
            }
            switch (event.key.key) {
            case SDLK_1:
            case SDLK_2:
            case SDLK_3: {
                const int f = event.key.key == SDLK_1 ? 0 : event.key.key == SDLK_2 ? 1 : 2;
                shown[f] = !shown[f];
                applyLooks();
                spdlog::info("{}: {}", kNames[f], shown[f] ? "shown" : "hidden");
                return true;
            }
            case SDLK_G:
                explained = (explained + 1) % kFields;
                if (legend) legend->setChannel(explained);
                return true;
            case SDLK_L:
                render->setLighting(!render->lighting());
                spdlog::info("Lighting (each field by its own gradient): {}", render->lighting() ? "on" : "off");
                return true;
            case SDLK_I:
                windSurface = !windSurface;
                applyLooks();
                spdlog::info("Upward wind: {}", windSurface ? "a surface at half its strongest" : "haze");
                return true;
            case SDLK_MINUS:
            case SDLK_EQUALS:
                thickness = std::clamp(thickness * (event.key.key == SDLK_EQUALS ? 1.25f : 0.8f), 1.0f, 2000.0f);
                applyLooks();
                spdlog::info("Density: {:.1f} through the box", thickness);
                return true;
            case SDLK_B:
                if (axes) {
                    axes->setEnabled(!axes->enabled());
                    spdlog::info("Axes: {}", axes->enabled() ? "on" : "off");
                }
                return true;
            default:
                return false;
            }
        },
        [&](float) {
            if (render->channelCount() != channels) {
                channels = render->channelCount();
                spdlog::info("{} channel{} mixed into the march", channels, channels == 1 ? "" : "s");
            }
            if (legend && legend->caption() != caption) {
                caption = legend->caption();
                spdlog::info("Legend: {} [{}]", caption, legend->tickLabels());
            }
        });

    spdlog::info("*** VisuTwin Hurricane Isabel Example Finished ***");
    return 0;
}
