//
// City Flood Response Twin — Interactive DEM Flood Visualization
//
// Demonstrates the flood isosurface pipeline:
//   DEM loader -> terrain mesh -> flood volume -> GPU marching cubes ->
//   water isosurface + sensor glyphs + a water level slider
//
// Visualizes the Ogre River DEM (Lielpechi, Latvia) with:
//   - Viridis-colored terrain mesh from ESRI ASCII Grid
//   - Semi-transparent blue water isosurface via GPU marching cubes
//   - Hydro and meteorological sensor glyphs at station locations
//   - Interactive water level threshold slider (the engine's widget kit)
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus on scene    R  reset camera     N  toggle normal debug
//   T  toggle TAA        ESC  quit
//

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

// The GPU marching cubes behind the water surface uses metal-cpp (its selectors: metalCppImplementation.cpp).
#include <QuartzCore/QuartzCore.hpp>

#include "core/log.h"
#include "exampleApp.h"
#include "../bridge/floodScene.h"
#include "../loaders/dataPaths.h"

namespace
{
    using namespace visutwin::canvas;

    // The Ogre River DEM: the first argument, or found under dem/ in the data search paths
    // (loaders/dataPaths.h: VISUTWIN_DATA_PATH).
    constexpr const char* kDemFile = "ogres_upes_limenis_2m.asc";

    const Color kAccent(0.22f, 0.74f, 0.97f, 1.0f);
    const Color kMuted(0.58f, 0.64f, 0.72f, 1.0f);

    std::string format(const char* pattern, const auto... values)
    {
        char text[128];
        std::snprintf(text, sizeof(text), pattern, values...);
        return text;
    }

    /// A small panel with no title bar that follows a point in the scene.
    struct SceneLabel
    {
        Vector3 world;
        ui::Panel* panel = nullptr;
    };
} // anonymous namespace

int main(int argc, char** argv)
{
    using namespace visutwin::canvas;

    log::init();
    log::set_level_debug();

    spdlog::info("*** VisuTwin City Flood Response Twin Demo Started ***");

    const std::string demPath = argc > 1 ? std::string(argv[1]) : vis::findDataFile("dem", kDemFile);
    if (demPath.empty()) {
        spdlog::error("No DEM: pass its path, or put {} in dem/ under a VISUTWIN_DATA_PATH directory", kDemFile);
        return 1;
    }

    auto app = vis::example::ExampleApp::create(
        {.title = "VisuTwin — City Flood Response Twin (Ogre River, Latvia)", .width = 1280, .height = 900, .ui = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.35f, 0.35f, 0.4f, 1.0f), .exposure = 1.1f, .skyboxMip = 2, .skyboxIntensity = 0.25f});
    app->scene().setDebugNormalMapsEnabled(false);

    // ── Lights ───────────────────────────────────────────────────────────

    app->addLight(Vector3(50, 35, 0), 1.0f, Color(1.0f, 0.95f, 0.88f, 1.0f));    // key: warm sunlight
    app->addLight(Vector3(25, -130, 0), 0.35f, Color(0.7f, 0.8f, 1.0f, 1.0f));   // fill: cool sky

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

    auto floodScene = vis::createFloodScene(app->device().get(), floodParams);
    if (!floodScene.rootEntity) {
        spdlog::error("[Flood] Failed to create flood scene");
        return 1;
    }

    floodScene.rootEntity->setEngine(&app->engine());
    app->engine().root()->addChild(floodScene.rootEntity);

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
    BoundingBox extent;
    extent.setCenter(0.0f, 0.0f, 0.0f);
    extent.setHalfExtents(extX, extY, extZ);
    const float sceneRadius = std::sqrt(extX * extX + extY * extY + extZ * extZ);
    const float initOrbitDist = std::max(sceneRadius * 2.5f, 30.0f);

    // Scene is centered at origin — look from above and slightly to the side
    auto& camera = app->addOrbitCamera(extent, Vector3(0.0f, sceneRadius * 0.6f, initOrbitDist), 30.0f, 2.5f);
    camera.focusDistance = initOrbitDist;
    if (camera.camera && camera.camera->camera()) {
        camera.camera->camera()->setFarClip(std::max(initOrbitDist * 10.0f, 5000.0f));
    }
    const float speedScale = std::max(sceneRadius / 10.0f, 1.0f);
    camera.controls->setMoveSpeed(40.0f * speedScale);
    camera.controls->setMoveFastSpeed(80.0f * speedScale);
    camera.controls->setMoveSlowSpeed(10.0f * speedScale);
    camera.controls->setAutoFarClip(true, 10.0f, 5000.0f);
    camera.controls->storeResetState();

    spdlog::info("[Camera] Scene extents: {:.1f} x {:.1f} x {:.2f}, radius: {:.1f}, orbit: {:.1f}",
        extX * 2.0f, extY * 2.0f, extZ * 2.0f, sceneRadius, initOrbitDist);

    // ── Panels ───────────────────────────────────────────────────────────

    // Water level slider state
    float waterLevel = floodParams.waterLevel;
    float lastAppliedWaterLevel = waterLevel;
    float gpuMcTimeMs = 0.0f;
    float smoothDt = 0.016f;

    ui::WidgetKit& kit = *app->kit();
    Entity* screen = app->uiScreen();

    ui::Panel* control = kit.createPanel(screen, {.title = "Flood Control", .corner = ui::PanelCorner::TopRight,
                                                  .offset = Vector2(16.0f, 16.0f), .width = 320.0f});
    ui::Container* heading = control->row();
    heading->label("City Flood Response Twin", {.bold = true, .color = kAccent});
    heading->label("v0.1", {.color = kMuted});
    control->separator();
    control->label("Ogre River DEM (Lielpechi, Latvia)", {.color = kMuted});
    control->label(format("Elevation: %.1f - %.1f m", floodScene.minElevation, floodScene.maxElevation),
                   {.color = kMuted});
    control->separator();
    control->label("Water Level", {.color = Color(0.3f, 0.6f, 1.0f, 1.0f)});
    control->slider("", floodScene.minElevation, floodScene.maxElevation, waterLevel,
                    [&](const float value) { waterLevel = value; }, {.format = "%.1f m"});
    ui::Label* floodDepth = control->label("");
    control->separator();
    control->label("Sensors", {.color = Color(0.9f, 0.7f, 0.2f, 1.0f)});
    control->label("Lielpechi Hydro (HYDRO-40089)");
    control->label("Lielpechi Met (MET-30058)");
    control->separator();
    ui::Label* gpuTime = control->label("", {.color = kMuted});
    ui::Label* fps = control->label("", {.color = kMuted});

    ui::Panel* hints = kit.createPanel(screen, {.corner = ui::PanelCorner::BottomLeft, .offset = Vector2(8.0f, 8.0f),
                                                .width = 420.0f, .titleBar = false, .opacity = 0.0f});
    hints->label("F: Focus  R: Reset  T: TAA  N: Normals  ESC: Quit", {.color = Color(0.58f, 0.64f, 0.72f, 0.6f)});

    // ── 3D sensor labels ─────────────────────────────────────────────────
    // Sensor positions must be in origin-centered world coords.
    // The root entity transforms CRS coords: worldPt = scale*(crsPos - center)
    std::vector<SceneLabel> sensorLabels;
    if (floodScene.heightfield) {
        const auto& hf = *floodScene.heightfield;
        const float s = floodParams.sceneScale;
        const float cx = static_cast<float>(hf.xllcorner + hf.extentX() * 0.5);
        const float cy = static_cast<float>(hf.yllcorner + hf.extentY() * 0.5);
        const float cz = (floodScene.minElevation + floodScene.maxElevation) * 0.5f;
        const auto addLabel = [&](const Vector3& world, const char* title, const char* line1, const char* line2) {
            ui::Panel* panel = kit.createPanel(screen, {.width = 170.0f, .titleBar = false,
                                                        .opacity = 0.75f});
            panel->label(title, {.bold = true, .color = kAccent});
            panel->label(line1, {.color = kMuted});
            panel->label(line2, {.color = kMuted});
            sensorLabels.push_back({world, panel});
        };
        addLabel(Vector3((538500.0f - cx) * s, (296300.0f - cy) * s, (32.0f - cz) * s),
                 "HYDRO-40089", "Lielpechi Hydro", "Water Level Sensor");
        addLabel(Vector3((538480.0f - cx) * s, (296210.0f - cy) * s, (33.0f - cz) * s),
                 "MET-30058", "Lielpechi Met", "Rainfall Sensor");
    }

    const auto updatePanels = [&](const float dt) {
        if (waterLevel > floodScene.minElevation) {
            floodDepth->setText(format("Max flood depth: %.1f m", waterLevel - floodScene.minElevation));
            floodDepth->setColor(Color(1.0f, 0.4f, 0.2f, 1.0f));
        } else {
            floodDepth->setText("No flooding");
            floodDepth->setColor(Color(0.4f, 0.9f, 0.4f, 1.0f));
        }
        gpuTime->setText(format("GPU MC: %.1f ms", gpuMcTimeMs));
        if (dt > 0.0f) {
            smoothDt = smoothDt * 0.95f + dt * 0.05f;
        }
        fps->setText(format("%.1f FPS (%.2f ms)", 1.0f / smoothDt, smoothDt * 1000.0f));

        for (const auto& label : sensorLabels) {
            const auto at = app->projectToUi(label.world);
            label.panel->setVisible(at.has_value());
            if (at) {
                label.panel->setOffset(Vector2(at->x + 12.0f, at->y - 8.0f));
            }
        }
    };

    // ── Main loop ────────────────────────────────────────────────────────

    spdlog::info("");
    spdlog::info("=== City Flood Response Twin Ready ===");
    spdlog::info("Controls:");
    spdlog::info("  Water level slider in the top-right panel");
    spdlog::info("  LMB/RMB orbit, Shift/MMB pan, Wheel zoom");
    spdlog::info("  F focus, R reset, T TAA, N normals, ESC quit");
    spdlog::info("");

    app->run({}, [&](const float dt) {
        // ── Update water level if slider changed ─────────────────────
        if (std::abs(waterLevel - lastAppliedWaterLevel) > 0.05f) {
            const auto t0 = std::chrono::high_resolution_clock::now();

            vis::updateFloodWaterLevel(
                floodScene, app->device().get(), waterLevel);

            const auto t1 = std::chrono::high_resolution_clock::now();
            gpuMcTimeMs = std::chrono::duration<float, std::milli>(t1 - t0).count();

            lastAppliedWaterLevel = waterLevel;
            spdlog::info("[Flood] Water level: {:.1f} m (GPU MC: {:.1f} ms)",
                waterLevel, gpuMcTimeMs);
        }
        updatePanels(dt);
    });

    spdlog::info("*** VisuTwin City Flood Response Twin Demo Finished ***");
    return 0;
}
