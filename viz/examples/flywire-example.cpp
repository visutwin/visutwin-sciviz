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

#include "cameraControls.h"
#include "framework/engine.h"
#include "log.h"
#include "../bridge/flywireScene.h"
#include "framework/appOptions.h"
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

const auto helipad = std::make_unique<Asset>(
    "helipad-env-atlas",
    AssetType::TEXTURE,
    rootPath + "/assets/cubemaps/helipad-env-atlas.png",
    AssetData{
        .type = TextureType::TEXTURETYPE_RGBP,
        .mipmaps = false
    }
);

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

    /// Search common locations for the preprocessed FlyWire field.
    /// Mirrors findIsabelDataDir() in isabelDataLoader.h.
    std::string findFlyWireField()
    {
        // Prefer real whole-brain data over synthetic CX when both are present.
        const std::vector<std::string> candidates = {
            "data/flywire/whole_brain_256.vf3",
            "../data/flywire/whole_brain_256.vf3",
            "../../data/flywire/whole_brain_256.vf3",
            "/Users/arnis/dev/visutwin/visutwin-viz/data/flywire/whole_brain_256.vf3",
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
        for (auto* rc : RenderComponent::instances()) {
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
    // Dark background + bright tubes: IBL contribution kept minimal so the
    // background reads near-black, but ambient + exposure pushed hard so the
    // streamlines remain well-lit from the directional lights + ambient fill.
    scene->setAmbientLight(0.35f, 0.35f, 0.40f);
    scene->setDebugNormalMapsEnabled(false);
    scene->setExposure(1.8f);

    scene->setSkyboxMip(6);
    scene->setSkyboxIntensity(0.04f);
    const auto helipadResource = helipad->resource();
    if (!helipadResource) {
        spdlog::error("Failed to load helipad texture");
        shutdown();
        return -1;
    }
    scene->setEnvAtlas(std::get<Texture*>(*helipadResource));

    // ── Lights ──────────────────────────────────────────────────────────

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

    // Dense sampling (10³=1000 seeds) now that the field has ~36 neurons
    // worth of corridors instead of 12. Thinner tubes below prevent
    // occlusion.
    flywireParams.seedCountX = 10;
    flywireParams.seedCountY = 10;
    flywireParams.seedCountZ = 10;
    flywireParams.seedInset = 0.06f;

    flywireParams.traceParams.steps = 1000;
    flywireParams.traceParams.stepSize = 0.0035f;
    // normalizeSamples=false: step length tracks local field magnitude, so
    // lines naturally shorten in low-density regions AND per-vertex speed
    // becomes meaningful → heat ramp can encode synaptic-flow strength
    // instead of mapping every tube to the same color.
    flywireParams.traceParams.normalizeSamples = false;
    // Reject the shortest orphan stubs — the "hedgehog" blue end-caps
    // along the brain silhouette are seeds that hit the tissue boundary
    // after a handful of steps. 15 vertices keeps only real traces.
    flywireParams.traceParams.minPoints = 15;

    // Thinner tubes reveal depth via occlusion: you can see through the
    // near side of the brain to the structure behind.
    flywireParams.tubeParams.radius = 0.003f;
    flywireParams.tubeParams.segments = 10;
    flywireParams.tubeParams.colorFn = &flywireHeatGamma;

    flywireParams.materialParams.metalness = 0.05f;
    flywireParams.materialParams.gloss = 0.7f;
    flywireParams.materialParams.twoSidedLighting = false;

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
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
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
            } else if (event.type == SDL_EVENT_MOUSE_WHEEL && cameraControls) {
                cameraControls->addZoomInput(event.wheel.y);
            } else if (event.type == SDL_EVENT_PINCH_UPDATE && cameraControls) {
                const float pinchDelta = (event.pinch.scale - 1.0f) * 10.0f;
                cameraControls->addZoomInput(pinchDelta);
            }
        }

        const uint64_t nowCounter = SDL_GetPerformanceCounter();
        const double dtSeconds = static_cast<double>(nowCounter - prevCounter) / static_cast<double>(perfFreq);
        prevCounter = nowCounter;

        engine->update(static_cast<float>(dtSeconds));
        engine->render();
    }

    shutdown();

    spdlog::info("*** VisuTwin FlyWire Connectome Demo Finished ***");

    return 0;
}
