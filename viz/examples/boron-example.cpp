// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// Boron Charge Density
//
// The charge density of a boron crystal's unit cell (Inviwo's boron.dat, 150^3 samples in
// e/Angstrom^3), drawn the way Inviwo's boron and volume-axis workspaces do: a lit direct volume
// rendering through a transfer function given by hand, an isosurface drawn inside the same march,
// a colour legend whose title and unit come from the file, and ticked axes along the box in the
// file's own lengths. The volume is cropped along each axis, as in Inviwo's crop_volume workspace:
// the rays march only through the part kept, whose box is drawn.
//
//   boron.dat -> Volume3D (values, quantity, unit, axes) -> volumeRender -> colorLegend, volumeAxes
//
// The file is the first argument, else boron.dat in a `volumes` folder of VISUTWIN_DATA_PATH
// (loaders/dataPaths.h):
//
//   export VISUTWIN_DATA_PATH=~/sources/visualization/inviwo/data
//
// With no file a procedural electron-shell volume stands in.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus    R  reset camera    ESC  quit
//   M  composite / maximum intensity        L  lighting on / off
//   I  isosurface on / off                  -  =  lower / raise the isovalue
//   C  cycle the transfer function (by hand, then the presets)
//   1 2 3  choose the axis to crop along (x, y, z); its two faces are drawn brighter
//   Left / Right  move that axis's low face     Down / Up  move its high face
//   0  the whole volume again
//   B  axes on / off                        P  axes on the outline / at the low corner
//

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "core/log.h"
#include "scene/scene.h"
#include "exampleApp.h"
#include "../components/colorLegend.h"
#include "../components/volumeAxes.h"
#include "../components/volumeRender.h"
#include "../data/transferFunctionPresets.h"
#include "../generators/volumeGenerators3d.h"
#include "../io/volumeFiles.h"
#include "../loaders/dataPaths.h"

using namespace visutwin::canvas;

namespace
{
    /// The volume to show, and where it came from.
    std::shared_ptr<vis::Volume3D> loadVolume(const int argc, char** argv)
    {
        const std::string path = argc > 1 ? argv[1] : vis::findDataFile("volumes", "boron.dat");
        if (!path.empty()) {
            if (auto read = vis::io::readInviwoDat(path)) {
                spdlog::info("Read {}", path);
                return read.value;
            } else {
                spdlog::warn("{}", read.error);
            }
        } else {
            spdlog::warn("boron.dat not found: set VISUTWIN_DATA_PATH to Inviwo's data folder, or give the file as the argument");
        }
        spdlog::info("Showing a procedural electron-shell volume instead");
        auto volume = vis::volumeGenerators3d::makeNucleon({96, 96, 96}, {{-1, -1, -1}, {1, 1, 1}});
        volume->quantity = "electron density";
        volume->touch();
        return volume;
    }

    /// The transfer function given by hand, over the value window: nothing where there is no
    /// charge, a blue haze around the atoms, orange toward them, white at their cores.
    std::vector<vis::TFStop> chargeStops()
    {
        return {
            {0.00f, {0.05f, 0.10f, 0.40f, 0.00f}},
            {0.06f, {0.10f, 0.25f, 0.70f, 0.00f}},
            {0.20f, {0.15f, 0.45f, 0.95f, 0.10f}},
            {0.45f, {0.95f, 0.55f, 0.15f, 0.45f}},
            {0.75f, {1.00f, 0.85f, 0.45f, 0.85f}},
            {1.00f, {1.00f, 1.00f, 1.00f, 1.00f}},
        };
    }
}

int main(int argc, char** argv)
{
    log::init();
    spdlog::info("*** VisuTwin Boron Charge Density Example Started ***");

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — Boron Charge Density", .screen = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.3f, 0.3f, 0.35f, 1.0f), .exposure = 1.0f, .skyboxMip = 3, .skyboxIntensity = 0.08f});

    // ── The volume ──────────────────────────────────────────────────────

    const std::shared_ptr<vis::Volume3D> volume = loadVolume(argc, argv);
    const auto [low, high] = vis::volumeGenerators3d::valueRange(*volume);
    spdlog::info("{} x {} x {} samples of {} [{}], {} to {}", volume->dims[0], volume->dims[1], volume->dims[2],
        volume->quantity.empty() ? "an unnamed quantity" : volume->quantity, volume->unit.empty() ? "no unit" : volume->unit, low, high);

    Entity* volumeEntity = nullptr;
    auto* render = vis::example::addScriptEntity<vis::VolumeRender>(app->engine(), "Charge density", &volumeEntity);
    if (!render) {
        spdlog::error("No volumeRender script");
        return 1;
    }
    render->setVolume(volume);
    render->setTransferStops(chargeStops());
    render->setOpacityFrom(vis::VolumeRender::OpacityFrom::TransferFunction);
    render->setLighting(true);
    render->setSteps(320);

    // The box is a few Angstrom across; the density is per unit of distance, so it is set for
    // the box's size.
    const vis::Vec3f& lo = volume->domain.min;
    const vis::Vec3f& hi = volume->domain.max;
    const Vector3 size(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const float across = std::max({size.getX(), size.getY(), size.getZ()});
    render->setDensity(6.0f / across);

    float isoFraction = 0.55f;   // the atoms and the bonds between them
    auto setIsovalue = [&] { render->setIsovalue(low + isoFraction * (high - low)); };
    setIsovalue();
    render->setIsoColor(Color(0.92f, 0.94f, 1.0f, 0.9f));
    render->setIsosurface(true);

    // ── The legend ──────────────────────────────────────────────────────

    auto* legend = vis::example::addScriptEntity<vis::ColorLegend>(app->engine(), "Legend");
    if (legend) {
        legend->setSource(volumeEntity->id());
        legend->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        legend->setFontSize(15);
        legend->setBarLength(260.0f);
        legend->setMargin(60.0f);
    }

    // ── The axes ────────────────────────────────────────────────────────

    // Along the box's edges, in the file's own coordinates and unit (Angstrom).
    auto* axes = vis::example::addScriptEntity<vis::VolumeAxes>(app->engine(), "Axes");
    if (axes) {
        axes->setSource(volumeEntity->id());
        axes->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        axes->setFontSize(14);
        axes->setColor(Color(0.85f, 0.88f, 0.95f, 1.0f));
    }

    // ── Camera ──────────────────────────────────────────────────────────

    const Vector3 centre((lo[0] + hi[0]) * 0.5f, (lo[1] + hi[1]) * 0.5f, (lo[2] + hi[2]) * 0.5f);
    const BoundingBox box(centre, size * 0.5f);
    auto& camera = app->addOrbitCamera(box, centre + Vector3(across * 1.1f, across * 0.8f, across * 1.6f), across * 1.2f, 2.2f);
    camera.focusDistance = across * 2.0f;

    // ── Main loop ───────────────────────────────────────────────────────

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("Volume: M mode, L lighting, I isosurface, - = isovalue, C transfer function, 1 2 3 + arrows crop (0 all), B axes, P their placement");

    const std::vector<std::string> presets = vis::presets::names();
    int transfer = -1;      // -1: the stops given by hand; else a preset
    // The part kept, as fractions of the box on each axis, and the axis the arrows move.
    float cropLow[3] = {0.0f, 0.0f, 0.0f}, cropHigh[3] = {1.0f, 1.0f, 1.0f};
    int cropAxis = 0;
    constexpr float kCropStep = 0.02f, kCropLeast = 0.04f;   // a move, and the thinnest slab left
    static constexpr const char* kAxisNames[3] = {"x", "y", "z"};
    const auto applyCrop = [&] {
        render->setClipMin(Vector3(cropLow[0], cropLow[1], cropLow[2]));
        render->setClipMax(Vector3(cropHigh[0], cropHigh[1], cropHigh[2]));
    };
    // The kept part along the chosen axis, in the volume's own lengths.
    const auto sayCrop = [&] {
        const int a = cropAxis;
        const std::string& unit = volume->axisUnits[static_cast<size_t>(a)];
        spdlog::info("Cropped along {}: {:.2f} to {:.2f}{}{} ({:.0f}% to {:.0f}%)", kAxisNames[a],
            lo[a] + cropLow[a] * (hi[a] - lo[a]), lo[a] + cropHigh[a] * (hi[a] - lo[a]), unit.empty() ? "" : " ", unit,
            cropLow[a] * 100.0f, cropHigh[a] * 100.0f);
    };
    std::string caption, axisCaption;

    app->run(
        [&](const SDL_Event& event) {
            if (event.type != SDL_EVENT_KEY_DOWN) {
                return false;
            }
            switch (event.key.key) {
            case SDLK_M: {
                const bool maximum = render->mode() == vis::VolumeRender::Mode::Composite;
                render->setMode(maximum ? vis::VolumeRender::Mode::Maximum : vis::VolumeRender::Mode::Composite);
                spdlog::info("Mode: {}", maximum ? "maximum intensity (no lighting, no isosurface)" : "composite");
                return true;
            }
            case SDLK_L:
                render->setLighting(!render->lighting());
                spdlog::info("Lighting: {}", render->lighting() ? "on" : "off");
                return true;
            case SDLK_I:
                render->setIsosurface(!render->isosurface());
                spdlog::info("Isosurface: {}", render->isosurface() ? "on" : "off");
                return true;
            case SDLK_MINUS:
            case SDLK_EQUALS:
                isoFraction = std::clamp(isoFraction + (event.key.key == SDLK_EQUALS ? 0.02f : -0.02f), 0.02f, 0.98f);
                setIsovalue();
                spdlog::info("Isovalue: {} {} ({:.0f}% of the range)", render->isovalue(), volume->unit, isoFraction * 100.0f);
                return true;
            case SDLK_C:
                transfer = transfer + 1 < static_cast<int>(presets.size()) ? transfer + 1 : -1;
                if (transfer < 0) {
                    render->setTransferStops(chargeStops());
                    render->setOpacityFrom(vis::VolumeRender::OpacityFrom::TransferFunction);
                    spdlog::info("Transfer function: by hand, its own opacity");
                } else {
                    render->setTransferFunction(transfer);
                    render->setOpacityFrom(vis::VolumeRender::OpacityFrom::Ramp);
                    spdlog::info("Transfer function: {}, opacity ramp", presets[static_cast<size_t>(transfer)]);
                }
                return true;
            case SDLK_1:
            case SDLK_2:
            case SDLK_3:
                cropAxis = event.key.key == SDLK_1 ? 0 : event.key.key == SDLK_2 ? 1 : 2;
                spdlog::info("Cropping along {}", kAxisNames[cropAxis]);
                return true;
            case SDLK_LEFT:
            case SDLK_RIGHT:
                cropLow[cropAxis] = std::clamp(cropLow[cropAxis] + (event.key.key == SDLK_RIGHT ? kCropStep : -kCropStep), 0.0f,
                    cropHigh[cropAxis] - kCropLeast);
                applyCrop();
                sayCrop();
                return true;
            case SDLK_DOWN:
            case SDLK_UP:
                cropHigh[cropAxis] = std::clamp(cropHigh[cropAxis] + (event.key.key == SDLK_UP ? kCropStep : -kCropStep),
                    cropLow[cropAxis] + kCropLeast, 1.0f);
                applyCrop();
                sayCrop();
                return true;
            case SDLK_0:
                for (int a = 0; a < 3; ++a) {
                    cropLow[a] = 0.0f;
                    cropHigh[a] = 1.0f;
                }
                applyCrop();
                spdlog::info("The whole volume");
                return true;
            case SDLK_B:
                if (axes) {
                    axes->setEnabled(!axes->enabled());
                    spdlog::info("Axes: {}", axes->enabled() ? "on" : "off");
                }
                return true;
            case SDLK_P:
                if (axes) {
                    const bool corner = axes->placement() == vis::VolumeAxes::Placement::Outside;
                    axes->setPlacement(corner ? vis::VolumeAxes::Placement::Corner : vis::VolumeAxes::Placement::Outside);
                    spdlog::info("Axes: {}", corner ? "at the box's low corner" : "on the outline, following the view");
                }
                return true;
            default:
                return false;
            }
        },
        [&](float) {
            // The kept part's box, once anything is cut away: the chosen axis's two faces
            // brighter, since they are what the arrows move. The volume's entity is not moved, so
            // the volume's coordinates are the world's.
            const bool cropped = std::any_of(cropLow, cropLow + 3, [](const float f) { return f > 0.0f; }) ||
                                 std::any_of(cropHigh, cropHigh + 3, [](const float f) { return f < 1.0f; });
            if (const auto& scene = app->engine().scene(); cropped && scene) {
                const Color bright(1.0f, 0.78f, 0.25f, 1.0f), dull(0.55f, 0.40f, 0.15f, 1.0f);
                const auto at = [&](const int axis, const bool high) {
                    return lo[axis] + (high ? cropHigh[axis] : cropLow[axis]) * (hi[axis] - lo[axis]);
                };
                for (int a = 0; a < 3; ++a) {
                    const int b = (a + 1) % 3, c = (a + 2) % 3;
                    for (int corner = 0; corner < 4; ++corner) {
                        float from[3], to[3];
                        from[a] = at(a, false);
                        to[a] = at(a, true);
                        from[b] = to[b] = at(b, (corner & 1) != 0);
                        from[c] = to[c] = at(c, (corner & 2) != 0);
                        // An edge along `a` lies in the faces of the other two axes.
                        scene->drawLine(Vector3(from[0], from[1], from[2]), Vector3(to[0], to[1], to[2]),
                            a == cropAxis ? dull : bright);
                    }
                }
            }
            if (axes && axes->caption(0) != axisCaption) {
                axisCaption = axes->caption(0);
                spdlog::info("Axes: {} [{}], {} [{}], {} [{}]", axes->caption(0), axes->tickLabels(0), axes->caption(1),
                    axes->tickLabels(1), axes->caption(2), axes->tickLabels(2));
            }
            if (legend && legend->caption() != caption) {
                caption = legend->caption();
                spdlog::info("Legend: {} [{}]{}", caption, legend->tickLabels(), legend->hasText() ? "" : " (no font: bar only)");
            }
        });

    spdlog::info("*** VisuTwin Boron Charge Density Example Finished ***");
    return 0;
}
