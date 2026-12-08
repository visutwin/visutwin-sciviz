// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// FlyWire connectome streamtubes over a precomputed signal-flow field.
//
// Preprocess first:
//   python3 tools/flywire/synthesize_synapses.py --count 200000 --out data/flywire/synapses_synthetic.csv
//   python3 tools/flywire/synapses_to_field.py --in data/flywire/synapses_synthetic.csv \
//       --out data/flywire/cx_field_128.vf3 --dim 128 --sigma 1.5
//
// Controls: LMB/RMB orbit, Shift/MMB pan, wheel zoom, F focus, R reset, N normal debug,
// T/Y TAA on/quality, [ ] TAA jitter, ESC quit.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "core/log.h"
#include "exampleApp.h"
#include "../bridge/flywireScene.h"
#include "../generators/tubeMeshGenerator.h"

// This checkout's root (CMake), for the data under data/.
#ifndef VISUTWIN_VIZ_SOURCE_DIR
#define VISUTWIN_VIZ_SOURCE_DIR "."
#endif

using namespace visutwin::canvas;

namespace
{
    /// Heat ramp on sqrt(t): the magnitude distribution is strongly unimodal, so a linear ramp
    /// would leave most tubes barely blue.
    vis::Vec4f flywireHeatGamma(const float t)
    {
        const float gamma = std::sqrt(std::clamp(t, 0.0f, 1.0f));
        return vis::heatTransferFunction(gamma);
    }

    vis::Vec4f hsvToRgb(float h, float s, float v)
    {
        h = h - std::floor(h);
        const float c = v * s;
        const float x = c * (1.0f - std::fabs(std::fmod(h * 6.0f, 2.0f) - 1.0f));
        const float m = v - c;
        float r = 0, g = 0, b = 0;
        if      (h < 1.0f / 6.0f) { r = c; g = x; b = 0; }
        else if (h < 2.0f / 6.0f) { r = x; g = c; b = 0; }
        else if (h < 3.0f / 6.0f) { r = 0; g = c; b = x; }
        else if (h < 4.0f / 6.0f) { r = 0; g = x; b = c; }
        else if (h < 5.0f / 6.0f) { r = x; g = 0; b = c; }
        else                      { r = c; g = 0; b = x; }
        return {r + m, g + m, b + m, 1.0f};
    }

    /// Per-line hue from a golden-ratio walk, so consecutive lines get well-separated colours.
    vis::Vec4f flywirePastelPerLine(size_t lineIndex)
    {
        constexpr float phi_conj = 0.6180339887498949f;
        const float hue = std::fmod(static_cast<float>(lineIndex) * phi_conj, 1.0f);
        // More pigment than classic pastel, which washes out against the light background.
        return hsvToRgb(hue, 0.65f, 0.72f);
    }

    /// Searches common locations for the preprocessed field.
    std::string findFlyWireField()
    {
        // Preference: whole brain > CX zoom > synthetic; a CLI path overrides.
        const std::vector<std::string> candidates = {
            "data/flywire/whole_brain_256.vf3",
            "../data/flywire/whole_brain_256.vf3",
            "../../data/flywire/whole_brain_256.vf3",
            VISUTWIN_VIZ_SOURCE_DIR "/data/flywire/whole_brain_256.vf3",
            "data/flywire/cx_256.vf3",
            "../data/flywire/cx_256.vf3",
            "../../data/flywire/cx_256.vf3",
            VISUTWIN_VIZ_SOURCE_DIR "/data/flywire/cx_256.vf3",
            "data/flywire/cx_field_128.vf3",
            "../data/flywire/cx_field_128.vf3",
            "../../data/flywire/cx_field_128.vf3",
            VISUTWIN_VIZ_SOURCE_DIR "/data/flywire/cx_field_128.vf3",
        };
        for (const auto& p : candidates) {
            std::ifstream f(p);
            if (f.good()) {
                spdlog::info("[FlyWire] Found field at: {}", p);
                return p;
            }
        }
        return {};
    }
} // namespace

int main(int argc, char** argv)
{
    log::init();
    log::set_level_debug();

    spdlog::info("*** VisuTwin FlyWire Connectome Demo Started ***");

    std::string fieldPath = (argc > 1) ? std::string(argv[1]) : findFlyWireField();
    if (fieldPath.empty()) {
        spdlog::error("FlyWire field file not found. Generate one with:");
        spdlog::error("  python3 tools/flywire/synthesize_synapses.py "
                      "--count 200000 --out data/flywire/synapses_synthetic.csv");
        spdlog::error("  python3 tools/flywire/synapses_to_field.py "
                      "--in data/flywire/synapses_synthetic.csv "
                      "--out data/flywire/cx_field_128.vf3 --dim 128 --sigma 1.5");
        return -1;
    }

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — FlyWire Connectome"});
    if (!app) {
        return 1;
    }
    auto* engine = &app->engine();
    // Off-white background; moderate ambient keeps the pastel tubes saturated.
    app->setLook({.ambient = Color(0.45f, 0.46f, 0.50f, 1.0f), .exposure = 1.5f, .skyboxMip = 6, .skyboxIntensity = 0.7f});
    app->scene().setDebugNormalMapsEnabled(false);
    app->addKeyAndFillLights();

    vis::FlyWireSceneParams flywireParams;
    flywireParams.fieldPath = fieldPath;

    // Seed count is bounded by tube vertex memory (~800 MB at these settings).
    flywireParams.seedCountX = 14;
    flywireParams.seedCountY = 14;
    flywireParams.seedCountZ = 14;
    flywireParams.seedInset = 0.05f;

    flywireParams.traceParams.steps = 800;
    flywireParams.traceParams.stepSize = 0.0035f;
    flywireParams.traceParams.normalizeSamples = false;
    flywireParams.traceParams.minPoints = 15;

    // Thin tubes: 6 segments suffice at this scale.
    flywireParams.tubeParams.radius = 0.0022f;
    flywireParams.tubeParams.segments = 6;
    // Per-line hues give the multicoloured cloud look of FlyWire Codex views.
    flywireParams.tubeParams.lineColorFn = &flywirePastelPerLine;
    // Ignored while lineColorFn is set.
    flywireParams.tubeParams.colorFn = &flywireHeatGamma;

    flywireParams.materialParams.metalness = 0.0f;
    flywireParams.materialParams.gloss = 0.35f;
    flywireParams.materialParams.twoSidedLighting = false;

    // Translucent density envelope; needs a v2 .vf3 (older files log a warning and skip it).
    flywireParams.enableDensityEnvelope = true;
    flywireParams.densityIsoQuantile = 0.70f;
    flywireParams.envelopeMaterialParams.baseColor =
        visutwin::canvas::Color(0.80f, 0.82f, 0.88f, 1.0f);
    // Opacity below ~0.10 becomes nearly invisible with alpha blending.
    flywireParams.envelopeMaterialParams.opacity = 0.22f;
    flywireParams.envelopeMaterialParams.gloss = 0.25f;

    flywireParams.scale = 12.0f;

    auto* flywireEntity = vis::createFlyWireScene(app->device().get(), flywireParams);
    if (!flywireEntity) {
        spdlog::error("Failed to create FlyWire visualization");
        return 1;
    }
    flywireEntity->setEngine(engine);
    engine->root()->addChild(flywireEntity);
    spdlog::info("FlyWire visualization added to scene");

    auto& camera = app->addOrbitCamera(vis::example::entityBounds(flywireEntity), Vector3(0.0f, 10.0f, 25.0f));
    camera.focusDistance = std::max(camera.radius * 2.0f, 8.0f);

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("Render: N normal-debug, T toggle TAA, Y TAA quality, [ ] TAA jitter");

    app->run();

    spdlog::info("*** VisuTwin FlyWire Connectome Demo Finished ***");
    return 0;
}
