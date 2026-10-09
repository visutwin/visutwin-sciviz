//
// Tornado Streamtube Visualization Demo
//
// Demonstrates the full 3D visualization pipeline:
//   Procedural tornado vector field -> Halton seed points -> RK4 streamlines ->
//   Tube mesh with velocity-mapped colors -> PBR Metal rendering with vertex colors
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus on scene    R  reset camera     N  toggle normal debug
//   L  switch tubes / wide lines             K  cycle the wide-line colour source
//   T  toggle TAA        Y  toggle TAA quality
//   [  ]  adjust TAA jitter
//   ESC  quit
//

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define MTK_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION

#include <SDL3/SDL.h>
#include <iostream>
#include <algorithm>
#include <core/shape/boundingBox.h>
#include <framework/assets/asset.h>

#include <QuartzCore/QuartzCore.hpp>

#include "extras/script/cameraControls.h"
#include "framework/engine.h"
#include "core/log.h"
#include "../bridge/tornadoScene.h"
#include "../bridge/wideLineBridge.h"
#include "../bridge/dataHandle.h"
#include "../bridge/volumeTexture3d.h"
#include "../bridge/vectorFieldTexture3d.h"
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
            if (!mi) {
                continue;
            }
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

int main()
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

    spdlog::info("*** VisuTwin Tornado Visualization Demo Started ***");

    SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");
    SDL_Init(SDL_INIT_VIDEO);

    window = SDL_CreateWindow(
        "VisuTwin — Tornado Streamtubes", WINDOW_WIDTH, WINDOW_HEIGHT,
        SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_RESIZABLE
    );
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
        GraphicsDeviceOptions{.swapChain = swapchain, .window = window}
    );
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
    scene->setAmbientLight(0.3f, 0.3f, 0.35f);
    scene->setDebugNormalMapsEnabled(false);
    scene->setExposure(1.2f);

    scene->setSkyboxMip(2);
    scene->setSkyboxIntensity(0.3f);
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

    // Key light — warm directional from upper-right
    auto* keyLight = new Entity();
    keyLight->setEngine(engine.get());
    auto* keyLightComp = static_cast<LightComponent*>(keyLight->addComponent<LightComponent>());
    keyLight->setLocalEulerAngles(55, 40, 0);
    engine->root()->addChild(keyLight);

    // Fill light — cool directional from opposite side
    auto* fillLight = new Entity();
    fillLight->setEngine(engine.get());
    auto* fillLightComp = static_cast<LightComponent*>(fillLight->addComponent<LightComponent>());
    fillLight->setLocalEulerAngles(30, -120, 0);
    if (fillLightComp) {
        fillLightComp->setIntensity(0.4f);
        fillLightComp->setColor(Color(0.7f, 0.8f, 1.0f, 1.0f));
    }
    engine->root()->addChild(fillLight);

    // ── Tornado visualization ───────────────────────────────────────────

    vis::TornadoSceneParams tornadoParams;
    // Seed domain spanning a nice cube
    tornadoParams.domainMinX = -1.0f;
    tornadoParams.domainMinY = -1.0f;
    tornadoParams.domainMinZ = -1.0f;
    tornadoParams.domainMaxX =  1.0f;
    tornadoParams.domainMaxY =  1.0f;
    tornadoParams.domainMaxZ =  1.0f;

    // Expand the trace domain so streamlines aren't clipped at the seed boundary.
    // The tornado is analytic and can be evaluated anywhere — a larger trace domain
    // lets lines spiral naturally instead of being cut short at the domain wall.
    tornadoParams.traceDomainExpand = 3.0f;

    // More seeds for a denser visualization
    tornadoParams.seedCountX = 7;
    tornadoParams.seedCountY = 7;
    tornadoParams.seedCountZ = 7;

    // Integration: longer traces for more fluid, continuous appearance
    tornadoParams.traceParams.steps = 1200;
    tornadoParams.traceParams.stepSize = 0.004f;

    // Tube mesh: slightly thicker tubes with more segments for smoother look
    // capEnds=false (default) avoids visible flat discs at tube endpoints
    tornadoParams.tubeParams.radius = 0.01f;
    tornadoParams.tubeParams.segments = 8;
    tornadoParams.tubeParams.colorFn = &vis::heatTransferFunction;

    // Material: slightly glossy, non-metallic PBR
    tornadoParams.materialParams.metalness = 0.05f;
    tornadoParams.materialParams.gloss = 0.7f;
    tornadoParams.materialParams.twoSidedLighting = false;

    // Scale to a comfortable viewing size
    tornadoParams.scale = 12.0f;
    tornadoParams.posY = 0.0f;

    // Build both representations from one trace. Tubes are shown first; L swaps.
    tornadoParams.buildTubes = true;
    tornadoParams.buildWideLines = true;
    tornadoParams.initialRepresentation = vis::TornadoRepresentation::Tubes;
    tornadoParams.wideLineStyle.minWidth = 1.2f;
    tornadoParams.wideLineStyle.maxWidth = 4.5f;
    tornadoParams.wideLineStyle.pointStride = 3;

    const auto tornado = vis::buildTornadoScene(engine.get(), graphicsDevice, tornadoParams);
    if (!tornado) {
        spdlog::error("Failed to create tornado visualization");
        shutdown();
        return -1;
    }
    tornado->setScreenSize(static_cast<float>(WINDOW_WIDTH), static_cast<float>(WINDOW_HEIGHT));
    auto* tornadoEntity = tornado->tubeEntity();
    spdlog::info("Tornado visualization added to scene");

    int colorSource = 0;

    // ── Camera ──────────────────────────────────────────────────────────

    const auto bbox = calcEntityAABB(tornadoEntity);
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
    spdlog::info("Lines: L tubes/wide lines, K cycle the wide-line colour source");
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
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_L) {
                tornado->toggleRepresentation();
                spdlog::info("Representation: {}",
                    tornado->representation() == vis::TornadoRepresentation::WideLines
                        ? "wide lines" : "tubes");
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_K) {
                colorSource = (colorSource + 1) % 3;
                vis::WideLineStyle style = tornadoParams.wideLineStyle;
                switch (colorSource) {
                case 1:
                    // Angular rate spans many decades in a vortex, so the ramp has
                    // to be logarithmic to show anything but the core.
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
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_F && cameraControls) {
                cameraControls->focus(bbox.center(), std::max(sceneRadius * 2.0f, 8.0f));
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_R && cameraControls) {
                cameraControls->reset();
            }
        }

        const uint64_t nowCounter = SDL_GetPerformanceCounter();
        const double dtSeconds = static_cast<double>(nowCounter - prevCounter) / static_cast<double>(perfFreq);
        prevCounter = nowCounter;

        tornado->update();
        engine->update(static_cast<float>(dtSeconds));
        engine->render();
    }

    // Release the env atlas before the window and the device go, and leave the scene
    // no pointer to it.
    scene->setEnvAtlas(nullptr);
    helipad.reset();

    shutdown();

    spdlog::info("*** VisuTwin Tornado Visualization Demo Finished ***");

    return 0;
}
