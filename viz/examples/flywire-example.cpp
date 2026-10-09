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

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define MTK_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION

#include <SDL3/SDL.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <core/shape/boundingBox.h>
#include <framework/assets/asset.h>

#include <QuartzCore/QuartzCore.hpp>

#include "extras/script/cameraControls.h"
#include "framework/engine.h"
#include "core/log.h"
#include "../bridge/flywireScene.h"
#include "framework/appOptions.h"
#include "platform/input/keyboard.h"
#include "platform/input/mouse.h"
#include "platform/input/touchDevice.h"
#include "framework/constants.h"
#include "framework/components/camera/cameraComponentSystem.h"
#include "framework/components/animation/animationComponentSystem.h"
#include "framework/components/light/lightComponentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/components/render/renderComponentSystem.h"
#include "framework/components/script/scriptComponentSystem.h"
#include "platform/graphics/graphicsDeviceCreate.h"

constexpr int WINDOW_WIDTH = 1100;
constexpr int WINDOW_HEIGHT = 800;

SDL_Window* window;
SDL_Renderer* renderer;

using namespace visutwin::canvas;

const std::string rootPath = "/Users/arnis/dev/visutwin/visutwin-canvas";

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
            "/Users/arnis/dev/visutwin/visutwin-viz/data/flywire/whole_brain_256.vf3",
            "data/flywire/cx_256.vf3",
            "../data/flywire/cx_256.vf3",
            "../../data/flywire/cx_256.vf3",
            "/Users/arnis/dev/visutwin/visutwin-viz/data/flywire/cx_256.vf3",
            "data/flywire/cx_field_128.vf3",
            "../data/flywire/cx_field_128.vf3",
            "../../data/flywire/cx_field_128.vf3",
            "/Users/arnis/dev/visutwin/visutwin-viz/data/flywire/cx_field_128.vf3",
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

    BoundingBox calcEntityAABB(Entity* entity)
    {
        BoundingBox bbox;
        bbox.setCenter(0, 0, 0);
        bbox.setHalfExtents(0, 0, 0);

        if (!entity) {
            return bbox;
        }

        bool hasAny = false;
        for (auto* rc : entity->findComponents<RenderComponent>()) {
            if (!rc || !rc->entity()) {
                continue;
            }
            auto* owner = rc->entity();
            if (owner != entity && !owner->isDescendantOf(entity)) {
                continue;
            }
            for (auto* mi : rc->meshInstances()) {
                if (!mi) continue;
                bbox.add(mi->aabb());
                hasAny = true;
            }
        }

        if (!hasAny) {
            bbox.setCenter(entity->position());
            bbox.setHalfExtents(0.5f, 0.5f, 0.5f);
        }
        return bbox;
    }
} // namespace

int main(int argc, char** argv)
{
    log::init();
    log::set_level_debug();

    window = nullptr;
    renderer = nullptr;

    const auto shutdown = []() {
        if (renderer) {
            SDL_DestroyRenderer(renderer);
            renderer = nullptr;
        }
        if (window) {
            SDL_DestroyWindow(window);
            window = nullptr;
        }
        SDL_Quit();
    };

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

    SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");
    SDL_Init(SDL_INIT_VIDEO);

    window = SDL_CreateWindow(
        "VisuTwin — FlyWire Connectome Streamtubes", WINDOW_WIDTH, WINDOW_HEIGHT,
        SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_RESIZABLE);
    if (!window) {
        std::cerr << "SDL Window Creation Failed" << std::endl;
        shutdown();
        return -1;
    }
    renderer = SDL_CreateRenderer(window, nullptr);
    if (!renderer) {
        std::cerr << "SDL Renderer Creation Failed" << std::endl;
        shutdown();
        return -1;
    }
    SDL_SetRenderVSync(renderer, SDL_RENDERER_VSYNC_ADAPTIVE);

    auto* swapchain = static_cast<CA::MetalLayer*>(SDL_GetRenderMetalLayer(renderer));
    if (!swapchain) {
        std::cerr << "Unable to get render Metal layer" << std::endl;
        shutdown();
        return -1;
    }

    auto device = createGraphicsDevice(
        GraphicsDeviceOptions{.swapChain = swapchain, .window = window});
    if (!device) {
        std::cerr << "Unable to create graphics device" << std::endl;
        shutdown();
        return -1;
    }

    AppOptions createOptions;
    auto graphicsDevice = std::shared_ptr<GraphicsDevice>(std::move(device));
    createOptions.graphicsDevice = graphicsDevice;
    // CameraControls reads the engine's input devices; the loop below feeds them.
    createOptions.keyboard = std::make_shared<Keyboard>();
    createOptions.mouse = std::make_shared<Mouse>();
    createOptions.touch = std::make_shared<TouchDevice>();
    createOptions.registerComponentSystem<RenderComponentSystem>();
    createOptions.registerComponentSystem<CameraComponentSystem>();
    createOptions.registerComponentSystem<AnimationComponentSystem>();
    createOptions.registerComponentSystem<LightComponentSystem>();
    createOptions.registerComponentSystem<ScriptComponentSystem>();

    auto engine = std::make_shared<Engine>(window);
    engine->init(createOptions);

    engine->setCanvasFillMode(FillMode::FILLMODE_FILL_WINDOW);
    engine->setCanvasResolution(ResolutionMode::RESOLUTION_AUTO);

    engine->start();

    auto scene = engine->scene();
    // Light — but not blown-out white — background. Canonical Codex views
    // are off-white with a touch of blue-gray. Moderate ambient + exposure
    // keep the pastel tubes vivid without losing color saturation to
    // uniform fill.
    scene->setAmbientLight(0.45f, 0.46f, 0.50f);
    scene->setDebugNormalMapsEnabled(false);
    scene->setExposure(1.5f);

    scene->setSkyboxMip(6);
    scene->setSkyboxIntensity(0.7f);
    // The env atlas is a local of main, created after the engine, so it is released
    // while the graphics device still exists. A global would be destroyed after main
    // returns, its texture's destructor reaching a device already freed.
    auto helipad = std::make_unique<Asset>(
        "helipad-env-atlas",
        AssetType::TEXTURE,
        rootPath + "/assets/cubemaps/helipad-env-atlas.png",
        AssetData{
            .type = TextureType::TEXTURETYPE_RGBP,
            .mipmaps = false
        }
    );
    const auto helipadResource = helipad->resource();
    if (!helipadResource) {
        spdlog::error("Failed to load helipad texture");
        shutdown();
        return -1;
    }
    scene->setEnvAtlas(std::get<Texture*>(*helipadResource));

    // ── Lights ──────────────────────────────────────────────────────────
    // (Directional lights restored — verified NOT the source of the dashed
    //  vertical artifact in the 2026-04-17 diagnostic.)

    auto* keyLight = new Entity();
    keyLight->setEngine(engine.get());
    keyLight->addComponent<LightComponent>();
    keyLight->setLocalEulerAngles(55, 40, 0);
    engine->root()->addChild(keyLight);

    auto* fillLight = new Entity();
    fillLight->setEngine(engine.get());
    auto* fillLightComp = static_cast<LightComponent*>(fillLight->addComponent<LightComponent>());
    fillLight->setLocalEulerAngles(30, -120, 0);
    if (fillLightComp) {
        fillLightComp->setIntensity(0.4f);
        fillLightComp->setColor(Color(0.7f, 0.8f, 1.0f, 1.0f));
    }
    engine->root()->addChild(fillLight);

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

    auto* flywireEntity = vis::createFlyWireScene(graphicsDevice.get(), flywireParams);
    if (!flywireEntity) {
        spdlog::error("Failed to create FlyWire visualization");
        shutdown();
        return -1;
    }
    flywireEntity->setEngine(engine.get());
    engine->root()->addChild(flywireEntity);
    spdlog::info("FlyWire visualization added to scene");

    // ── Camera ──────────────────────────────────────────────────────────

    const auto bbox = calcEntityAABB(flywireEntity);
    const float sceneRadius = std::max(bbox.halfExtents().length(), 1.0f);

    auto* camera = new Entity();
    camera->setEngine(engine.get());
    auto* cameraComp = static_cast<CameraComponent*>(camera->addComponent<CameraComponent>());
    camera->addComponent<ScriptComponent>();
    camera->setPosition(0.0f, 10.0f, 25.0f);
    engine->root()->addChild(camera);

    auto* cameraControls = camera->script()->create<CameraControls>();
    cameraControls->setFocusPoint(bbox.center());
    cameraControls->setEnableFly(false);
    cameraControls->setMoveSpeed(2.0f * sceneRadius);
    cameraControls->setMoveFastSpeed(4.0f * sceneRadius);
    cameraControls->setMoveSlowSpeed(sceneRadius);
    cameraControls->setOrbitDistance(std::max(sceneRadius * 3.5f, 15.0f));
    cameraControls->storeResetState();

    if (cameraComp) {
        auto taa = cameraComp->taa();
        taa.enabled = false;
        taa.highQuality = true;
        taa.jitter = 0.7f;
        cameraComp->setTaa(taa);

        // Skybox layer restored — the dashed-vertical-line artifact was
        // traced to a filter-mode transition in the envAtlas skybox shader
        // path (anisotropic defaultSampler vs bilinear envSeamSampler
        // switching at the seam-detection band boundaries |n.x|=W).
        // Fixed in engine/shaders/metal/chunks/forward-fragment-head.metal
        // by using envSeamSampler unconditionally in the envAtlas path.
    }

    // ── Main loop ───────────────────────────────────────────────────────

    bool running = true;
    const uint64_t perfFreq = SDL_GetPerformanceFrequency();
    uint64_t prevCounter = SDL_GetPerformanceCounter();

    auto logTaaState = [&](const char* reason) {
        if (!cameraComp) return;
        const auto& taa = cameraComp->taa();
        spdlog::info("TAA {}: enabled={}, highQuality={}, jitter={:.2f}",
            reason,
            taa.enabled ? "ON" : "OFF",
            taa.highQuality ? "ON" : "OFF",
            taa.jitter);
    };

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("Render: N normal-debug, T toggle TAA, Y TAA quality, [ ] TAA jitter");
    logTaaState("init");

    while (running) {
        // Wait for the frame slot and the display BEFORE polling input, so the frame
        // shows input as fresh as it can be.
        engine->waitForNextFrame();
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            // The engine's devices drive CameraControls (orbit, pan, wheel and touch zoom).
            engine->handleInputEvent(event);

            if (event.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE) {
                running = false;
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_N) {
                const bool enabled = !scene->debugNormalMapsEnabled();
                scene->setDebugNormalMapsEnabled(enabled);
                spdlog::info("Normal map debug: {}", enabled ? "ON" : "OFF");
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_T && cameraComp) {
                auto taa = cameraComp->taa();
                taa.enabled = !taa.enabled;
                cameraComp->setTaa(taa);
                logTaaState("toggle");
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_Y && cameraComp) {
                auto taa = cameraComp->taa();
                taa.highQuality = !taa.highQuality;
                cameraComp->setTaa(taa);
                logTaaState("quality");
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_LEFTBRACKET && cameraComp) {
                auto taa = cameraComp->taa();
                taa.jitter = std::max(0.0f, taa.jitter - 0.1f);
                cameraComp->setTaa(taa);
                logTaaState("jitter");
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_RIGHTBRACKET && cameraComp) {
                auto taa = cameraComp->taa();
                taa.jitter = std::min(2.0f, taa.jitter + 0.1f);
                cameraComp->setTaa(taa);
                logTaaState("jitter");
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_F && cameraControls) {
                cameraControls->focus(bbox.center(), std::max(sceneRadius * 2.0f, 8.0f));
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_R && cameraControls) {
                cameraControls->reset();
            }
        }

        const uint64_t nowCounter = SDL_GetPerformanceCounter();
        const double dtSeconds = static_cast<double>(nowCounter - prevCounter) / static_cast<double>(perfFreq);
        prevCounter = nowCounter;

        engine->update(static_cast<float>(dtSeconds));
        engine->render();
    }

    // Release the env atlas before the window and the device go, and leave the scene
    // no pointer to it.
    scene->setEnvAtlas(nullptr);
    helipad.reset();

    shutdown();

    spdlog::info("*** VisuTwin FlyWire Connectome Demo Finished ***");

    return 0;
}
