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

    // ── Helper: create sensor data for Lielpechi ─────────────────────

    namespace detail_flood
    {
        /// Approximate LKS-92 coordinates for Lielpechi stations.
        /// These are within the Ogre River DEM extent (xll=536800, yll=295798).
        /// Hydro station: 56°48'18.326"N, 24°42'55.091"E
        /// Met station:   56°48'15.484"N, 24°42'50.402"E
        ///
        /// Using approximate LKS-92 TM projection for this area:
        ///   X ≈ 538500, Y ≈ 296300 (hydro)
        ///   X ≈ 538480, Y ≈ 296210 (met)
        inline SensorDataSet createLielpechiSensors()
        {
            SensorDataSet data;

            // Hydro station — water level sensor
            SensorDescriptor hydro;
            hydro.id = "HYDRO-40089";
            hydro.label = "Lielpechi Hydro";
            hydro.unit = "cm";
            hydro.type = SensorType::Scalar;
            hydro.position = {538500.0f, 296300.0f, 30.0f};  // approx LKS-92 + terrain elev
            // Add some example water level readings
            hydro.timeSeries.addSample(0.0, {150.0f, 0, 0, 0});    // 150cm = normal
            hydro.timeSeries.addSample(3600.0, {180.0f, 0, 0, 0}); // rising
            hydro.timeSeries.addSample(7200.0, {250.0f, 0, 0, 0}); // flood
            hydro.timeSeries.addSample(10800.0, {320.0f, 0, 0, 0}); // peak flood
            hydro.timeSeries.addSample(14400.0, {280.0f, 0, 0, 0}); // receding
            data.addSensor(std::move(hydro));

            // Met station — rainfall sensor
            SensorDescriptor met;
            met.id = "MET-30058";
            met.label = "Lielpechi Met";
            met.unit = "mm";
            met.type = SensorType::Scalar;
            met.position = {538480.0f, 296210.0f, 31.0f};
            met.timeSeries.addSample(0.0, {0.0f, 0, 0, 0});
            met.timeSeries.addSample(3600.0, {5.2f, 0, 0, 0});
            met.timeSeries.addSample(7200.0, {12.8f, 0, 0, 0});
            met.timeSeries.addSample(10800.0, {8.1f, 0, 0, 0});
            met.timeSeries.addSample(14400.0, {2.3f, 0, 0, 0});
            data.addSensor(std::move(met));

            return data;
        }
    }

    // ── Create scene ─────────────────────────────────────────────────

    inline FloodSceneResult createFloodScene(
        visutwin::canvas::GraphicsDevice* device,
        const FloodSceneParams& params)
    {
        using namespace visutwin::canvas;

        FloodSceneResult result;

        if (!device) {
            spdlog::error("[FloodScene] No graphics device");
            return result;
        }

        // ── 1. Load DEM ──────────────────────────────────────────────

        auto demResult = loadEsriAsciiGrid(params.demPath);
        if (!demResult.success) {
            spdlog::error("[FloodScene] Failed to load DEM: {}", demResult.error);
            return result;
        }
        result.heightfield = demResult.heightfield;

        const auto [minElev, maxElev] = result.heightfield->elevationRange();
        result.minElevation = minElev;
        result.maxElevation = maxElev;
        result.currentWaterLevel = params.waterLevel;

        spdlog::info("[FloodScene] DEM loaded: {}x{}, elev=[{:.1f}, {:.1f}]",
            result.heightfield->cols, result.heightfield->rows, minElev, maxElev);

        // ── 2. Generate terrain mesh ─────────────────────────────────

        TerrainMeshParams terrainParams;
        terrainParams.downsampleFactor = params.terrainDownsample;
        terrainParams.verticalScale = params.verticalScale;
        terrainParams.colorMinElev = minElev;
        terrainParams.colorMaxElev = maxElev;
        terrainParams.generateSkirt = true;
        terrainParams.skirtDrop = 5.0f;

        const auto terrainMesh = generateTerrainMesh(*result.heightfield, terrainParams);
        if (terrainMesh.empty()) {
            spdlog::error("[FloodScene] Failed to generate terrain mesh");
            return result;
        }

        result.terrainBridge = createTerrainEngineMesh(device, terrainMesh);
        if (!result.terrainBridge.mesh) {
            spdlog::error("[FloodScene] Failed to bridge terrain mesh");
            return result;
        }

        // ── 3. Generate flood volume + isosurface ────────────────────

        result.volumeParams.waterLevel = params.waterLevel;
        result.volumeParams.downsampleFactor = params.volumeDownsample;
        result.volumeParams.zSlices = params.zSlices;
        result.volumeParams.zPadding = params.zPadding;

        auto floodVolume = generateFloodVolume(*result.heightfield, result.volumeParams);

        // Initialize GPU marching cubes
        result.gpuMC = std::make_unique<GpuMarchingCubes>(device);

        if (floodVolume && result.gpuMC->isAvailable()) {
            MarchingCubesParams mcParams;
            mcParams.isovalue = 0.0f;
            mcParams.flipNormals = false;

            result.waterBridge = result.gpuMC->extract(*floodVolume, mcParams, params.waterMaterial);
            spdlog::info("[FloodScene] Water isosurface created via GPU MC");
        } else if (floodVolume) {
            // CPU fallback
            MarchingCubesParams mcParams;
            mcParams.isovalue = 0.0f;
            const auto isoMesh = MarchingCubes::extract(*floodVolume, mcParams);
            result.waterBridge = createIsosurfaceMesh(device, isoMesh, params.waterMaterial);
            spdlog::info("[FloodScene] Water isosurface created via CPU MC ({} tris)",
                isoMesh.triangleCount());
        }

        // ── 4. Create sensor glyphs ──────────────────────────────────

        auto sensorData = detail_flood::createLielpechiSensors();

        SensorGlyphParams sensorParams;
        sensorParams.glyphType = SensorGlyphType::Cylinder;
        sensorParams.glyphScale = static_cast<float>(result.heightfield->cellsize) * 4.0f;
        sensorParams.valueMin = 0.0f;
        sensorParams.valueMax = 400.0f;  // cm for water level range
        sensorParams.metalness = 0.1f;
        sensorParams.gloss = 0.6f;

        // Simple blue→red transfer function for sensors
        sensorParams.transferFn.addStop(0.0f, {0.0f, 0.4f, 1.0f, 1.0f});
        sensorParams.transferFn.addStop(0.5f, {1.0f, 1.0f, 0.0f, 1.0f});
        sensorParams.transferFn.addStop(1.0f, {1.0f, 0.0f, 0.0f, 1.0f});

        result.sensorGlyphs = createSensorGlyphs(sensorData, 0.0, sensorParams, device);

        // ── 5. Build entity hierarchy ────────────────────────────────

        result.rootEntity = new Entity();

        // Terrain entity
        result.terrainEntity = new Entity();
        {
            auto renderComp = std::make_unique<RenderComponent>(nullptr, result.terrainEntity);
            auto* rc = renderComp.get();

            auto mi = std::make_unique<MeshInstance>(
                result.terrainBridge.mesh.get(),
                result.terrainBridge.material.get(),
                result.terrainEntity);
            mi->setCastShadows(true);
            rc->addMeshInstance(std::move(mi));
            result.terrainEntity->addComponentInstance(
                std::move(renderComp), componentTypeID<RenderComponent>());
        }
        result.rootEntity->addChild(result.terrainEntity);

        // Water entity
        result.waterEntity = new Entity();
        if (result.waterBridge.mesh) {
            auto renderComp = std::make_unique<RenderComponent>(nullptr, result.waterEntity);
            auto* rc = renderComp.get();

            auto mi = std::make_unique<MeshInstance>(
                result.waterBridge.mesh.get(),
                result.waterBridge.material.get(),
                result.waterEntity);
            mi->setCastShadows(false);
            rc->addMeshInstance(std::move(mi));
            result.waterEntity->addComponentInstance(
                std::move(renderComp), componentTypeID<RenderComponent>());
        }
        result.rootEntity->addChild(result.waterEntity);

        // Sensor entities — one per sensor
        for (size_t i = 0; i < sensorData.sensors.size(); ++i) {
            if (i >= result.sensorGlyphs.meshes.size()) break;

            auto* sensorEntity = new Entity();
            {
                auto renderComp = std::make_unique<RenderComponent>(nullptr, sensorEntity);
                auto* rc = renderComp.get();

                auto* mi = createSensorGlyphInstance(result.sensorGlyphs, i, sensorEntity);
                if (mi) {
                    rc->addMeshInstance(std::unique_ptr<MeshInstance>(mi));
                }
                sensorEntity->addComponentInstance(
                    std::move(renderComp), componentTypeID<RenderComponent>());
            }

            // Position at sensor location
            const auto& pos = sensorData.sensors[i].position;
            sensorEntity->setLocalPosition(pos[0], pos[1], pos[2]);
            result.rootEntity->addChild(sensorEntity);
            result.sensorEntities.push_back(sensorEntity);
        }

        // Apply scene scale AND center at origin.
        // CRS coordinates are huge (e.g. X=536800, Y=295798) — we must offset
        // so the scene is centered at the world origin for camera/rendering.
        // Transform: worldPoint = position + scale * localPoint
        //   position = -center * scale  ⇒  center maps to (0,0,0).
        const double centerX = result.heightfield->xllcorner
                             + result.heightfield->extentX() * 0.5;
        const double centerY = result.heightfield->yllcorner
                             + result.heightfield->extentY() * 0.5;
        const double centerZ = static_cast<double>(minElev + maxElev) * 0.5;
        const float s = params.sceneScale;

        result.rootEntity->setLocalScale(s, s, s);
        result.rootEntity->setLocalPosition(
            static_cast<float>(-centerX * static_cast<double>(s)),
            static_cast<float>(-centerY * static_cast<double>(s)),
            static_cast<float>(-centerZ * static_cast<double>(s)));

        spdlog::info("[FloodScene] Scene created: terrain + water + {} sensors "
            "(centered at origin, scale={:.4f})",
            result.sensorEntities.size(), s);

        return result;
    }

    // ── Update water level ───────────────────────────────────────────

    /// Regenerate the flood isosurface at a new water level.
    /// Called from the ImGui slider in the main loop.
    inline void updateFloodWaterLevel(
        FloodSceneResult& scene,
        visutwin::canvas::GraphicsDevice* device,
        const float newWaterLevel,
        const IsosurfaceMaterialParams& waterMat = IsosurfaceMaterialParams{
            visutwin::canvas::Color(0.2f, 0.4f, 0.8f, 0.7f), 0.0f, 0.8f, true})
    {
        using namespace visutwin::canvas;

        if (!scene.heightfield || !device || !scene.rootEntity) return;

        scene.currentWaterLevel = newWaterLevel;

        // Regenerate flood volume with new water level
        FloodVolumeParams volParams = scene.volumeParams;
        volParams.waterLevel = newWaterLevel;

        auto floodVolume = generateFloodVolume(*scene.heightfield, volParams);
        if (!floodVolume) return;

        // Extract isosurface
        IsosurfaceBridgeResult newWaterBridge;

        if (scene.gpuMC && scene.gpuMC->isAvailable()) {
            MarchingCubesParams mcParams;
            mcParams.isovalue = 0.0f;
            newWaterBridge = scene.gpuMC->extract(*floodVolume, mcParams, waterMat);
        } else {
            MarchingCubesParams mcParams;
            mcParams.isovalue = 0.0f;
            const auto isoMesh = MarchingCubes::extract(*floodVolume, mcParams);
            newWaterBridge = createIsosurfaceMesh(device, isoMesh, waterMat);
        }

        // Replace water entity: remove old, create new. Swapping the whole entity
        // keeps the mesh, material and buffers replaced together, which is what a
        // new isosurface needs (same approach as rebuildMode5 in the visual demo).
        if (scene.waterEntity) {
            const auto owned = scene.rootEntity->removeChild(scene.waterEntity);
            scene.waterEntity = nullptr;
        }

        scene.waterEntity = new Entity();
        if (newWaterBridge.mesh) {
            auto renderComp = std::make_unique<RenderComponent>(nullptr, scene.waterEntity);
            auto* rc = renderComp.get();

            auto mi = std::make_unique<MeshInstance>(
                newWaterBridge.mesh.get(),
                newWaterBridge.material.get(),
                scene.waterEntity);
            mi->setCastShadows(false);
            rc->addMeshInstance(std::move(mi));
            scene.waterEntity->addComponentInstance(
                std::move(renderComp), componentTypeID<RenderComponent>());
        }
        scene.rootEntity->addChild(scene.waterEntity);

        // Keep old bridge result alive, store new one
        scene.ownedWaterResults.push_back(std::move(scene.waterBridge));
        scene.waterBridge = std::move(newWaterBridge);
    }

}  // namespace vis
