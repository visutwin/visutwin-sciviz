//
// City Flood Response Twin — Interactive DEM Flood Visualization
//
// Demonstrates the flood isosurface pipeline:
//   DEM loader -> terrain mesh -> flood volume -> GPU marching cubes ->
//   water isosurface + sensor glyphs + ImGui water level slider
//
// Visualizes the Ogre River DEM (Lielpechi, Latvia) with:
//   - Viridis-colored terrain mesh from ESRI ASCII Grid
//   - Semi-transparent blue water isosurface via GPU marching cubes
//   - Hydro and meteorological sensor glyphs at station locations
//   - Interactive water level threshold slider (ImGui)
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus on scene    R  reset camera     N  toggle normal debug
//   T  toggle TAA        ESC  quit
//

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define MTK_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION

#include <SDL3/SDL.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>

#include <QuartzCore/QuartzCore.hpp>

#include "extras/script/cameraControls.h"
#include "framework/engine.h"
#include "core/log.h"

// Engine includes
#include "framework/appOptions.h"
#include "platform/input/keyboard.h"
#include "platform/input/mouse.h"
#include "platform/input/touchDevice.h"
#include "framework/constants.h"
#include "framework/entity.h"
#include "framework/assets/asset.h"
#include "framework/components/camera/cameraComponentSystem.h"
#include "framework/components/animation/animationComponentSystem.h"
#include "framework/components/light/lightComponentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/components/render/renderComponentSystem.h"
#include "framework/components/script/scriptComponentSystem.h"
#include "platform/graphics/graphicsDeviceCreate.h"
#include "platform/graphics/metal/metalGraphicsDevice.h"
#include "core/shape/boundingBox.h"

// Flood pipeline
#include "../bridge/floodScene.h"

// ImGui overlay
#include "overlay/imguiOverlay.h"
#define IMGUI_IMPL_METAL_CPP
#include <imgui.h>

namespace
{
    using namespace visutwin::canvas;

    constexpr int WINDOW_WIDTH  = 1280;
    constexpr int WINDOW_HEIGHT = 900;

    static const std::string rootPath = "/Users/arnis/dev/visutwin/visutwin-engine";
    static const std::string demPath  = "/Users/arnis/dev/rtu/noah/noahfloods/ogres_upes_limenis_2m.asc";

    // ── Helper: compute entity AABB ─────────────────────────────────────

    BoundingBox calcEntityAABB(Entity* entity)
    {
        BoundingBox bbox;
        bbox.setCenter(0, 0, 0);
        bbox.setHalfExtents(0, 0, 0);

        if (!entity) return bbox;

        bool hasAny = false;
        for (auto* rc : entity->findComponents<RenderComponent>()) {
            if (!rc || !rc->entity()) continue;
            auto* owner = rc->entity();
            if (owner != entity && !owner->isDescendantOf(entity)) continue;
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

} // anonymous namespace

int main()
{
    using namespace visutwin::canvas;

    log::init();
    log::set_level_debug();

    spdlog::info("*** VisuTwin City Flood Response Twin Demo Started ***");

    // ── SDL setup ────────────────────────────────────────────────────────

    SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");
    SDL_Init(SDL_INIT_VIDEO);

    auto* window = SDL_CreateWindow(
        "VisuTwin — City Flood Response Twin (Ogre River, Latvia)",
        WINDOW_WIDTH, WINDOW_HEIGHT,
        SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_RESIZABLE
    );
    if (!window) {
        std::cerr << "SDL Window Creation Failed" << std::endl;
        SDL_Quit();
        return -1;
    }

    auto* sdlRenderer = SDL_CreateRenderer(window, nullptr);
    if (!sdlRenderer) {
        std::cerr << "SDL Renderer Creation Failed" << std::endl;
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }
    SDL_SetRenderVSync(sdlRenderer, SDL_RENDERER_VSYNC_ADAPTIVE);

    auto* swapchain = static_cast<CA::MetalLayer*>(SDL_GetRenderMetalLayer(sdlRenderer));
    if (!swapchain) {
        std::cerr << "Unable to get render Metal layer" << std::endl;
        SDL_DestroyRenderer(sdlRenderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    auto device = createGraphicsDevice(
        GraphicsDeviceOptions{.swapChain = swapchain, .window = window}
    );
    if (!device) {
        std::cerr << "Unable to create graphics device" << std::endl;
        SDL_DestroyRenderer(sdlRenderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    // ── Engine setup ─────────────────────────────────────────────────────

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
    scene->setAmbientLight(0.35f, 0.35f, 0.4f);
    scene->setDebugNormalMapsEnabled(false);
    scene->setExposure(1.1f);

    // Environment atlas
    static const auto helipad = std::make_unique<Asset>(
        "helipad-env-atlas",
        AssetType::TEXTURE,
        rootPath + "/static/assets/cubemaps/helipad-env-atlas.png",
        AssetData{
            .type = TextureType::TEXTURETYPE_RGBP,
            .mipmaps = false
        }
    );

    scene->setSkyboxMip(2);
    scene->setSkyboxIntensity(0.25f);
    const auto helipadResource = helipad->resource();
    if (helipadResource) {
        scene->setEnvAtlas(std::get<Texture*>(*helipadResource));
    }

    // ── Lights ───────────────────────────────────────────────────────────

    // Key light — warm directional from upper-right (sunlight)
    auto* keyLight = new Entity();
    keyLight->setEngine(engine.get());
    auto* keyLightComp = static_cast<LightComponent*>(keyLight->addComponent<LightComponent>());
    keyLight->setLocalEulerAngles(50, 35, 0);
    if (keyLightComp) {
        keyLightComp->setIntensity(1.0f);
        keyLightComp->setColor(Color(1.0f, 0.95f, 0.88f, 1.0f));  // warm sunlight
    }
    engine->root()->addChild(keyLight);

    // Fill light — cool directional from opposite side (sky light)
    auto* fillLight = new Entity();
    fillLight->setEngine(engine.get());
    auto* fillLightComp = static_cast<LightComponent*>(fillLight->addComponent<LightComponent>());
    fillLight->setLocalEulerAngles(25, -130, 0);
    if (fillLightComp) {
        fillLightComp->setIntensity(0.35f);
        fillLightComp->setColor(Color(0.7f, 0.8f, 1.0f, 1.0f));   // cool sky
    }
    engine->root()->addChild(fillLight);

    // ── Flood scene ──────────────────────────────────────────────────────

    spdlog::info("[Flood] Loading DEM and building scene...");

    vis::FloodSceneParams floodParams;
    floodParams.demPath = demPath;
    floodParams.waterLevel = 30.0f;
    floodParams.terrainDownsample = 4;
    floodParams.volumeDownsample = 4;
    floodParams.zSlices = 16;
    floodParams.verticalScale = 1.0f;
    floodParams.sceneScale = 0.01f;  // meters -> scene units (6800m -> 68 units)

    auto floodScene = vis::createFloodScene(graphicsDevice.get(), floodParams);
    if (!floodScene.rootEntity) {
        spdlog::error("[Flood] Failed to create flood scene");
        SDL_DestroyRenderer(sdlRenderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    floodScene.rootEntity->setEngine(engine.get());
    engine->root()->addChild(floodScene.rootEntity);

    spdlog::info("[Flood] Scene created: elevation range [{:.1f}, {:.1f}] m",
        floodScene.minElevation, floodScene.maxElevation);

    // ── Camera ───────────────────────────────────────────────────────────
    //
    // Scene is centered at origin by floodScene (CRS offset subtracted).
    // Compute scene radius from known terrain extents rather than AABB
    // (entity world transforms aren't flushed until the first render pass).

    const float extX = static_cast<float>(floodScene.heightfield->extentX())
                       * floodParams.sceneScale * 0.5f;
    const float extY = static_cast<float>(floodScene.heightfield->extentY())
                       * floodParams.sceneScale * 0.5f;
    const float extZ = (floodScene.maxElevation - floodScene.minElevation)
                       * floodParams.sceneScale * 0.5f;
    const float sceneRadius = std::sqrt(extX * extX + extY * extY + extZ * extZ);
    const float initOrbitDist = std::max(sceneRadius * 2.5f, 30.0f);

    auto* camera = new Entity();
    camera->setEngine(engine.get());
    auto* cameraComp = static_cast<CameraComponent*>(camera->addComponent<CameraComponent>());
    camera->addComponent<ScriptComponent>();
    engine->root()->addChild(camera);

    if (cameraComp && cameraComp->camera()) {
        cameraComp->camera()->setFarClip(std::max(initOrbitDist * 10.0f, 5000.0f));
    }

    // Scene is centered at origin — look from above and slightly to the side
    camera->setPosition(0.0f, sceneRadius * 0.6f, initOrbitDist);

    auto* cameraControls = camera->script()->create<CameraControls>();
    cameraControls->setFocusPoint(Vector3(0.0f, 0.0f, 0.0f));
    cameraControls->setEnableFly(false);

    const float speedScale = std::max(sceneRadius / 10.0f, 1.0f);
    cameraControls->setMoveSpeed(40.0f * speedScale);
    cameraControls->setMoveFastSpeed(80.0f * speedScale);
    cameraControls->setMoveSlowSpeed(10.0f * speedScale);
    cameraControls->setOrbitDistance(initOrbitDist);
    cameraControls->setAutoFarClip(true, 10.0f, 5000.0f);
    cameraControls->storeResetState();

    if (cameraComp) {
        auto taa = cameraComp->taa();
        taa.enabled = false;
        taa.highQuality = true;
        taa.jitter = 0.7f;
        cameraComp->setTaa(taa);
    }

    spdlog::info("[Camera] Scene extents: {:.1f} x {:.1f} x {:.2f}, radius: {:.1f}, orbit: {:.1f}",
        extX * 2.0f, extY * 2.0f, extZ * 2.0f, sceneRadius, initOrbitDist);

    // ── ImGui overlay ────────────────────────────────────────────────────

    auto* metalDevice = static_cast<MetalGraphicsDevice*>(graphicsDevice.get());
    ImGuiOverlay imguiOverlay;
    imguiOverlay.init(metalDevice, window);

    // Water level slider state
    float waterLevel = floodParams.waterLevel;
    float lastAppliedWaterLevel = waterLevel;
    float gpuMcTimeMs = 0.0f;

    // Register postrender callback for ImGui
    engine->on("postrender", [&]() {
        int ww = 0, wh = 0;
        SDL_GetWindowSize(window, &ww, &wh);
        imguiOverlay.setWindowSize(ww, wh);

        if (cameraComp && cameraComp->camera()) {
            const Matrix4 view = camera->worldTransform().inverse();
            const Matrix4& proj = cameraComp->camera()->projectionMatrix();
            imguiOverlay.setViewProjection(proj * view);
        }

        imguiOverlay.beginFrame();

        // ── Control panel (top-right) ────────────────────────────────
        {
            const float panelW = 320.0f;
            ImGui::SetNextWindowPos(
                ImVec2(static_cast<float>(ww) - panelW - 16.0f, 16.0f),
                ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(panelW, 0.0f));
            ImGui::Begin("Flood Control", nullptr,
                ImGuiWindowFlags_NoResize |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_AlwaysAutoResize);

            ImGui::TextColored(ImVec4(0.22f, 0.74f, 0.97f, 1.0f),
                "City Flood Response Twin");
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.58f, 0.64f, 0.72f, 0.6f), "v0.1");
            ImGui::Separator();

            // DEM info
            ImGui::TextColored(ImVec4(0.58f, 0.64f, 0.72f, 0.8f),
                "Ogre River DEM (Lielpechi, Latvia)");
            ImGui::TextColored(ImVec4(0.58f, 0.64f, 0.72f, 0.8f),
                "Elevation: %.1f - %.1f m",
                floodScene.minElevation, floodScene.maxElevation);

            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            // Water level slider
            ImGui::TextColored(ImVec4(0.3f, 0.6f, 1.0f, 1.0f), "Water Level");
            ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x);
            ImGui::SliderFloat("##waterLevel", &waterLevel,
                floodScene.minElevation, floodScene.maxElevation, "%.1f m");

            // Flood depth readout
            const float floodDepth = std::max(0.0f, waterLevel - floodScene.minElevation);
            if (waterLevel > floodScene.minElevation) {
                ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.2f, 1.0f),
                    "Max flood depth: %.1f m", floodDepth);
            } else {
                ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.4f, 1.0f),
                    "No flooding");
            }

            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            // Sensor info
            ImGui::TextColored(ImVec4(0.9f, 0.7f, 0.2f, 1.0f), "Sensors");
            ImGui::Text("Lielpechi Hydro (HYDRO-40089)");
            ImGui::Text("Lielpechi Met   (MET-30058)");

            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            // Performance
            ImGui::TextColored(ImVec4(0.58f, 0.64f, 0.72f, 0.8f),
                "GPU MC: %.1f ms", gpuMcTimeMs);

            const float imDt = ImGui::GetIO().DeltaTime;
            static float smoothDt = 0.016f;
            smoothDt = smoothDt * 0.95f + imDt * 0.05f;
            ImGui::TextColored(ImVec4(0.58f, 0.64f, 0.72f, 0.8f),
                "%.1f FPS (%.2f ms)", 1.0f / smoothDt, smoothDt * 1000.0f);

            ImGui::End();
        }

        // ── Keyboard shortcut hint (bottom-left) ─────────────────────
        {
            ImGui::SetNextWindowPos(
                ImVec2(16.0f, static_cast<float>(wh) - 30.0f),
                ImGuiCond_Always);
            ImGui::SetNextWindowBgAlpha(0.0f);
            ImGui::Begin("##Hints", nullptr,
                ImGuiWindowFlags_NoTitleBar |
                ImGuiWindowFlags_NoResize |
                ImGuiWindowFlags_AlwaysAutoResize |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoScrollbar |
                ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing |
                ImGuiWindowFlags_NoBringToFrontOnFocus |
                ImGuiWindowFlags_NoNav);
            ImGui::TextColored(ImVec4(0.58f, 0.64f, 0.72f, 0.35f),
                "F: Focus  R: Reset  T: TAA  N: Normals  ESC: Quit");
            ImGui::End();
        }

        // ── 3D sensor labels ─────────────────────────────────────────
        // Sensor positions must be in origin-centered world coords.
        // The root entity transforms CRS coords: worldPt = scale*(crsPos - center)
        if (floodScene.heightfield) {
            const auto& hf = *floodScene.heightfield;
            const float s = floodParams.sceneScale;
            const float cx = static_cast<float>(hf.xllcorner + hf.extentX() * 0.5);
            const float cy = static_cast<float>(hf.yllcorner + hf.extentY() * 0.5);
            const float cz = (floodScene.minElevation + floodScene.maxElevation) * 0.5f;

            imguiOverlay.panelLabel3D(
                Vector3((538500.0f - cx) * s, (296300.0f - cy) * s, (32.0f - cz) * s),
                "HYDRO-40089", "Lielpechi Hydro\nWater Level Sensor");
            imguiOverlay.panelLabel3D(
                Vector3((538480.0f - cx) * s, (296210.0f - cy) * s, (33.0f - cz) * s),
                "MET-30058", "Lielpechi Met\nRainfall Sensor");
        }

        imguiOverlay.endFrame();
        imguiOverlay.renderToGPU();
    });

    // ── Main loop ────────────────────────────────────────────────────────

    spdlog::info("");
    spdlog::info("=== City Flood Response Twin Ready ===");
    spdlog::info("Controls:");
    spdlog::info("  Water level slider in the top-right panel");
    spdlog::info("  LMB/RMB orbit, Shift/MMB pan, Wheel zoom");
    spdlog::info("  F focus, R reset, T TAA, N normals, ESC quit");
    spdlog::info("");

    bool running = true;
    const uint64_t perfFreq = SDL_GetPerformanceFrequency();
    uint64_t prevCounter = SDL_GetPerformanceCounter();

    while (running) {
        // Wait for the frame slot and the display BEFORE polling input, so the frame
        // shows input as fresh as it can be.
        engine->waitForNextFrame();
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            // Forward events to ImGui first
            imguiOverlay.processEvent(event);
            // The engine's devices drive CameraControls (orbit, pan, wheel and touch zoom);
            // a drag that starts on the panel must not also move the camera.
            engine->handleInputEvent(event);
            if (cameraControls) {
                cameraControls->setInputBlocked(imguiOverlay.wantCaptureMouse());
            }

            // Skip camera events if ImGui is consuming input
            if (imguiOverlay.wantCaptureKeyboard() &&
                (event.type == SDL_EVENT_KEY_DOWN || event.type == SDL_EVENT_KEY_UP)) {
                continue;
            }
            if (imguiOverlay.wantCaptureMouse() &&
                (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN ||
                 event.type == SDL_EVENT_MOUSE_BUTTON_UP ||
                 event.type == SDL_EVENT_MOUSE_MOTION ||
                 event.type == SDL_EVENT_MOUSE_WHEEL)) {
                continue;
            }

            if (event.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (event.type == SDL_EVENT_KEY_DOWN) {
                const auto key = event.key.key;

                if (key == SDLK_ESCAPE) {
                    running = false;
                } else if (key == SDLK_T && cameraComp) {
                    auto taa = cameraComp->taa();
                    taa.enabled = !taa.enabled;
                    cameraComp->setTaa(taa);
                    spdlog::info("TAA: {}", taa.enabled ? "ON" : "OFF");
                } else if (key == SDLK_N) {
                    const bool enabled = !scene->debugNormalMapsEnabled();
                    scene->setDebugNormalMapsEnabled(enabled);
                    spdlog::info("Normal debug: {}", enabled ? "ON" : "OFF");
                } else if (key == SDLK_F && cameraControls) {
                    // Scene is centered at origin
                    cameraControls->focus(Vector3(0, 0, 0), initOrbitDist);
                } else if (key == SDLK_R && cameraControls) {
                    cameraControls->reset();
                }
            }
        }

        // ── Update water level if slider changed ─────────────────────
        if (std::abs(waterLevel - lastAppliedWaterLevel) > 0.05f) {
            const auto t0 = std::chrono::high_resolution_clock::now();

            vis::updateFloodWaterLevel(
                floodScene, graphicsDevice.get(), waterLevel);

            const auto t1 = std::chrono::high_resolution_clock::now();
            gpuMcTimeMs = std::chrono::duration<float, std::milli>(t1 - t0).count();

            lastAppliedWaterLevel = waterLevel;
            spdlog::info("[Flood] Water level: {:.1f} m (GPU MC: {:.1f} ms)",
                waterLevel, gpuMcTimeMs);
        }

        const uint64_t nowCounter = SDL_GetPerformanceCounter();
        const double dtSeconds = static_cast<double>(nowCounter - prevCounter)
                                / static_cast<double>(perfFreq);
        prevCounter = nowCounter;

        engine->update(static_cast<float>(dtSeconds));
        engine->render();
    }

    // ── Cleanup ──────────────────────────────────────────────────────────
    // Order: ImGui -> Engine -> GPU resources -> Graphics device -> SDL

    imguiOverlay.shutdown();
    engine.reset();
    // floodScene bridge results are destroyed with FloodSceneResult
    graphicsDevice.reset();

    if (sdlRenderer) SDL_DestroyRenderer(sdlRenderer);
    if (window) SDL_DestroyWindow(window);
    SDL_Quit();

    spdlog::info("*** VisuTwin City Flood Response Twin Demo Finished ***");
    return 0;
}
