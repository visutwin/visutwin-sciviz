//
// Flood scene composer — terrain + water isosurface + sensor glyphs.
//
// Creates a complete "City Flood Response Twin" visualization from a DEM file.
// Supports interactive water level updates via GPU marching cubes.
//
// Usage:
//   FloodSceneParams params;
//   params.demPath = "/path/to/dem.asc";
//   params.waterLevel = 30.0f;
//   auto scene = createFloodScene(graphicsDevice.get(), params);
//   engine->root()->addChild(scene.rootEntity);
//
//   // Interactive slider update:
//   updateFloodWaterLevel(scene, graphicsDevice.get(), newLevel);
//

#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

#include "terrainMeshBridge.h"
#include "isosurfaceMeshBridge.h"
#include "sensorGlyphBridge.h"

#include "../loaders/demLoader.h"
#include "../algorithms/terrainMeshGenerator.h"
#include "../algorithms/floodVolumeGenerator.h"
#include "../algorithms/marchingCubes.h"
#include "../algorithms/gpuMarchingCubes.h"
#include "../nodes/sensorDataNode.h"
#include "../data/transferFunction.h"

#include "framework/entity.h"
#include "framework/components/render/renderComponent.h"

namespace vis
{
    // ── Parameters ───────────────────────────────────────────────────

    struct FloodSceneParams
    {
        std::string demPath;
        float waterLevel = 30.0f;

        // Terrain rendering
        int terrainDownsample = 4;
        float verticalScale = 1.0f;

        // Flood volume
        int volumeDownsample = 4;
        int zSlices = 16;
        float zPadding = 2.0f;

        // Water material
        IsosurfaceMaterialParams waterMaterial{
            visutwin::canvas::Color(0.2f, 0.4f, 0.8f, 0.7f),  // semi-transparent blue
            0.0f,    // metalness
            0.8f,    // gloss (reflective water)
            true     // two-sided
        };

        // Scene transform
        float sceneScale = 0.01f;   // meters → scene units (6800m → 68 units)
    };

    // ── Result ───────────────────────────────────────────────────────

    struct FloodSceneResult
    {
        visutwin::canvas::Entity* rootEntity = nullptr;
        std::shared_ptr<Heightfield2D> heightfield;
        float currentWaterLevel = 0.0f;
        float minElevation = 0.0f;
        float maxElevation = 0.0f;

        // Sub-entities
        visutwin::canvas::Entity* terrainEntity = nullptr;
        visutwin::canvas::Entity* waterEntity = nullptr;
        std::vector<visutwin::canvas::Entity*> sensorEntities;

        // GPU resources (kept alive)
        TerrainBridgeResult terrainBridge;
        IsosurfaceBridgeResult waterBridge;
        SensorGlyphResult sensorGlyphs;

        // Owned GPU marching cubes instance
        std::unique_ptr<GpuMarchingCubes> gpuMC;

        // Parameters for updates
        FloodVolumeParams volumeParams;

        // Resource ownership (static storage for mesh/material lifetime)
        std::vector<IsosurfaceBridgeResult> ownedWaterResults;
    };

    // ── Create scene ─────────────────────────────────────────────────

    FloodSceneResult createFloodScene(
        visutwin::canvas::GraphicsDevice* device,
        const FloodSceneParams& params);

    // ── Update water level ───────────────────────────────────────────

    /// Regenerate the flood isosurface at a new water level.
    /// Called from the panel's slider in the main loop.
    void updateFloodWaterLevel(
        FloodSceneResult& scene,
        visutwin::canvas::GraphicsDevice* device,
        const float newWaterLevel,
        const IsosurfaceMaterialParams& waterMat = IsosurfaceMaterialParams{
            visutwin::canvas::Color(0.2f, 0.4f, 0.8f, 0.7f), 0.0f, 0.8f, true});
}
