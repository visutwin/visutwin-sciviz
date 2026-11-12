//
// FlyWire Connectome Streamtube Visualization Demo
//
// Loads a precomputed signal-flow vector field built from FlyWire synapse data
// (or synthetic FlyWire-shaped data, for the spike) and renders streamtubes
// through it using the existing tornado-style pipeline.
//
// Preprocess the data first:
//   python3 tools/flywire/synthesize_synapses.py \
//       --count 200000 --out data/flywire/synapses_synthetic.csv
//   python3 tools/flywire/synapses_to_field.py \
//       --in data/flywire/synapses_synthetic.csv \
//       --out data/flywire/cx_field_128.vf3 --dim 128 --sigma 1.5
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus on scene    R  reset camera     N  toggle normal debug
//   T  toggle TAA        Y  toggle TAA quality
//   [  ]  adjust TAA jitter
//   ESC  quit
//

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
    /// Gamma-corrected heat transfer function. The flywire field has a
    /// strongly unimodal magnitude distribution — one hot corridor, cold
    /// everywhere else — so a linear ramp wastes most of the color range
    /// on barely-blue tubes. sqrt(t) remaps the distribution so more voxels
    /// land in the visible mid-ramp colors.
    vis::Vec4f flywireHeatGamma(const float t)
    {
        const float gamma = std::sqrt(std::clamp(t, 0.0f, 1.0f));
        return vis::heatTransferFunction(gamma);
    }

    /// HSV → RGB helper (h, s, v all in [0,1]).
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

    /// Pastel per-line color hash. Walks the HSV hue circle using the
    /// golden-ratio conjugate so consecutive lines land in maximally
    /// separated hues. Saturation + value chosen for good contrast against
    /// a light background — more pigment than typical pastel to avoid
    /// washing out against white/light-gray skybox illumination.
    vis::Vec4f flywirePastelPerLine(size_t lineIndex)
    {
        constexpr float phi_conj = 0.6180339887498949f;
        const float hue = std::fmod(static_cast<float>(lineIndex) * phi_conj, 1.0f);
        // Saturation 0.65, value 0.72 → medium-pigmented colors that read
        // clearly against a near-white background. Classic pastel is
        // (S≈0.3, V≈0.95) but that washes out under strong ambient.
        return hsvToRgb(hue, 0.65f, 0.72f);
    }

    /// Search common locations for the preprocessed FlyWire field.
    /// Mirrors findIsabelDataDir() in isabelDataLoader.h.
    std::string findFlyWireField()
    {
        // Preference order: whole-brain (v0 hero shot) > CX zoom > synthetic.
        // Pass a path on the CLI to override.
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

    // Resolve the field path: explicit CLI arg wins, then search common dirs.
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
    // Light — but not blown-out white — background. Canonical Codex views are off-white with a
    // touch of blue-gray. Moderate ambient + exposure keep the pastel tubes vivid without losing
    // color saturation to uniform fill.
    app->setLook({.ambient = Color(0.45f, 0.46f, 0.50f, 1.0f), .exposure = 1.5f, .skyboxMip = 6, .skyboxIntensity = 0.7f});
    app->scene().setDebugNormalMapsEnabled(false);
    app->addKeyAndFillLights();

    // ── FlyWire visualization ───────────────────────────────────────────

    vis::FlyWireSceneParams flywireParams;
    flywireParams.fieldPath = fieldPath;

    // Many more seeds for the Codex "cloud" look. Memory-bounded by the
    // tube vertex buffer. At 2500 seeds × ~38% yield × ~2000 verts × 6
    // segments ≈ 11M tube vertices ≈ 800 MB vertex buffer, which Apple
    // Silicon handles comfortably.
    flywireParams.seedCountX = 14;  // 14³ = 2744 seeds
    flywireParams.seedCountY = 14;
    flywireParams.seedCountZ = 14;
    flywireParams.seedInset = 0.05f;

    flywireParams.traceParams.steps = 800;   // slightly shorter to save memory
    flywireParams.traceParams.stepSize = 0.0035f;
    flywireParams.traceParams.normalizeSamples = false;
    flywireParams.traceParams.minPoints = 15;

    // Thin tubes + fewer segments for the cloud-of-filaments look.
    // At this scale individual tubes are thin enough that 6 segments
    // suffice — the eye doesn't resolve facet detail.
    flywireParams.tubeParams.radius = 0.0022f;
    flywireParams.tubeParams.segments = 6;
    // Pastel per-line coloring — each line gets a unique hue via
    // golden-ratio hash, producing the multicolored-cloud appearance
    // of canonical FlyWire Codex / Neuroglancer views.
    flywireParams.tubeParams.lineColorFn = &flywirePastelPerLine;
    // colorFn is ignored while lineColorFn is set, but keep it assigned
    // in case we ever swap back to speed-ramp mode.
    flywireParams.tubeParams.colorFn = &flywireHeatGamma;

    // Matte, slightly diffuse material so pastels read as "cell-body
    // clusters", not as glossy plastic rods.
    flywireParams.materialParams.metalness = 0.0f;
    flywireParams.materialParams.gloss = 0.35f;
    flywireParams.materialParams.twoSidedLighting = false;

    // ── Synapse-density envelope ──────────────────────────────────────
    // Extract an isosurface from the field file's density channel (summed
    // synapse weight per voxel) at a density quantile. This gives a
    // translucent anatomical shell that the streamlines thread through,
    // providing a visual anchor for the otherwise-floating tubes.
    // Needs a v2 .vf3; older vector-only files log a warning and render
    // without the shell.
    flywireParams.enableDensityEnvelope = true;
    flywireParams.densityIsoQuantile = 0.70f;  // ~top 30% of non-zero voxels
    flywireParams.envelopeMaterialParams.baseColor =
        visutwin::canvas::Color(0.80f, 0.82f, 0.88f, 1.0f);
    // With real alpha blending now wired (setAlphaMode(BLEND)), opacity
    // values below 0.10 become nearly invisible. 0.22 gives a soft tissue
    // shell that the tubes clearly cut through.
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

    // ── Camera ──────────────────────────────────────────────────────────

    auto& camera = app->addOrbitCamera(vis::example::entityBounds(flywireEntity), Vector3(0.0f, 10.0f, 25.0f));
    camera.focusDistance = std::max(camera.radius * 2.0f, 8.0f);

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("Render: N normal-debug, T toggle TAA, Y TAA quality, [ ] TAA jitter");

    app->run();

    spdlog::info("*** VisuTwin FlyWire Connectome Demo Finished ***");
    return 0;
}
