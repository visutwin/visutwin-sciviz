// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Tornado streamtubes: an analytic vortex field, Halton seeds, RK4 streamlines and velocity-coloured
// tubes (or wide lines).
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus on scene    R  reset camera     N  toggle normal debug
//   L  switch tubes / wide lines             K  cycle the wide-line colour source
//   T  toggle TAA        Y  toggle TAA quality
//   [  ]  adjust TAA jitter
//   ESC  quit
//

#include <algorithm>

#include "core/log.h"
#include "exampleApp.h"
#include "../bridge/tornadoScene.h"
#include "../bridge/wideLineBridge.h"

using namespace visutwin::canvas;

int main()
{
    log::init();
    log::set_level_debug();
    spdlog::info("*** VisuTwin Tornado Visualization Demo Started ***");

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — Tornado Streamtubes"});
    if (!app) {
        return 1;
    }
    auto* engine = &app->engine();
    app->setLook({.ambient = Color(0.3f, 0.3f, 0.35f, 1.0f), .exposure = 1.2f, .skyboxMip = 2, .skyboxIntensity = 0.3f});
    app->scene().setDebugNormalMapsEnabled(false);
    app->addKeyAndFillLights();

    vis::TornadoSceneParams tornadoParams;
    tornadoParams.domainMinX = -1.0f;
    tornadoParams.domainMinY = -1.0f;
    tornadoParams.domainMinZ = -1.0f;
    tornadoParams.domainMaxX =  1.0f;
    tornadoParams.domainMaxY =  1.0f;
    tornadoParams.domainMaxZ =  1.0f;

    // The field is analytic, so trace beyond the seed box to avoid cutting lines at its wall.
    tornadoParams.traceDomainExpand = 3.0f;

    tornadoParams.seedCountX = 7;
    tornadoParams.seedCountY = 7;
    tornadoParams.seedCountZ = 7;

    tornadoParams.traceParams.steps = 1200;
    tornadoParams.traceParams.stepSize = 0.004f;

    tornadoParams.tubeParams.radius = 0.01f;
    tornadoParams.tubeParams.segments = 8;
    tornadoParams.tubeParams.colorFn = &vis::heatTransferFunction;

    tornadoParams.materialParams.metalness = 0.05f;
    tornadoParams.materialParams.gloss = 0.7f;
    tornadoParams.materialParams.twoSidedLighting = false;

    tornadoParams.scale = 12.0f;
    tornadoParams.posY = 0.0f;

    // Both representations from one trace; tubes first, L swaps.
    tornadoParams.buildTubes = true;
    tornadoParams.buildWideLines = true;
    tornadoParams.initialRepresentation = vis::TornadoRepresentation::Tubes;
    tornadoParams.wideLineStyle.minWidth = 1.2f;
    tornadoParams.wideLineStyle.maxWidth = 4.5f;
    tornadoParams.wideLineStyle.pointStride = 3;

    const auto tornado = vis::buildTornadoScene(engine, app->device(), tornadoParams);
    if (!tornado) {
        spdlog::error("Failed to create tornado visualization");
        return 1;
    }
    const auto [windowWidth, windowHeight] = app->windowSize();
    tornado->setScreenSize(windowWidth, windowHeight);
    auto* tornadoEntity = tornado->tubeEntity();
    spdlog::info("Tornado visualization added to scene");

    int colorSource = 0;

    auto& camera = app->addOrbitCamera(vis::example::entityBounds(tornadoEntity), Vector3(0.0f, 10.0f, 25.0f));
    camera.focusDistance = std::max(camera.radius * 2.0f, 8.0f);

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("Render: N normal-debug, T toggle TAA, Y TAA quality, [ ] TAA jitter");
    spdlog::info("Lines: L tubes/wide lines, K cycle the wide-line colour source");

    app->run(
        [&](const SDL_Event& event) {
            if (event.type != SDL_EVENT_KEY_DOWN) {
                return false;
            }
            if (event.key.key == SDLK_L) {
                tornado->toggleRepresentation();
                spdlog::info("Representation: {}",
                    tornado->representation() == vis::TornadoRepresentation::WideLines ? "wide lines" : "tubes");
                return true;
            }
            if (event.key.key == SDLK_K) {
                colorSource = (colorSource + 1) % 3;
                vis::WideLineStyle style = tornadoParams.wideLineStyle;
                switch (colorSource) {
                case 1:
                    // Angular rate spans decades in a vortex, so a log ramp is needed to show more than the core.
                    style.scalar = vis::lineScalars::angularRate();
                    style.colorMap = vis::lineColorMaps::tealOrange();
                    style.range.logScalar = true;
                    spdlog::info("Wide-line colour: angular rotation rate, log scale (teal to orange)");
                    break;
                case 2:
                    style.scalar = vis::lineScalars::arcFraction();
                    style.colorMap = vis::lineColorMaps::coolWarm();
                    spdlog::info("Wide-line colour: position along the line (cool to warm)");
                    break;
                default:
                    style.scalar = vis::lineScalars::speed();
                    style.colorMap = vis::lineColorMaps::speedRamp();
                    spdlog::info("Wide-line colour: speed");
                    break;
                }
                tornado->restyleWideLines(style);
                return true;
            }
            return false;
        },
        [&](float) {
            const auto [w, h] = app->windowSize();
            tornado->setScreenSize(w, h);
            tornado->update();
        });

    spdlog::info("*** VisuTwin Tornado Visualization Demo Finished ***");
    return 0;
}
