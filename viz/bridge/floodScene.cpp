// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "floodScene.h"


namespace vis
{
    namespace detail_flood
    {
        /// Lielpechi hydro and met stations at approximate LKS-92 coordinates in the Ogre River DEM,
        /// placed about `origin`.
        inline SensorDataSet createLielpechiSensors(const Vec3d& origin)
        {
            const auto about = [&origin](const double x, const double y, const double z) {
                return Vec3f{static_cast<float>(x - origin[0]), static_cast<float>(y - origin[1]), static_cast<float>(z - origin[2])};
            };
            SensorDataSet data;

            SensorDescriptor hydro;
            hydro.id = "HYDRO-40089";
            hydro.label = "Lielpechi Hydro";
            hydro.unit = "cm";
            hydro.type = SensorType::Scalar;
            hydro.position = about(538500.0, 296300.0, 30.0);  // approx LKS-92 + terrain elev
            hydro.timeSeries.addSample(0.0, {150.0f, 0, 0, 0});    // 150cm = normal
            hydro.timeSeries.addSample(3600.0, {180.0f, 0, 0, 0}); // rising
            hydro.timeSeries.addSample(7200.0, {250.0f, 0, 0, 0}); // flood
            hydro.timeSeries.addSample(10800.0, {320.0f, 0, 0, 0}); // peak flood
            hydro.timeSeries.addSample(14400.0, {280.0f, 0, 0, 0}); // receding
            data.addSensor(std::move(hydro));

            SensorDescriptor met;
            met.id = "MET-30058";
            met.label = "Lielpechi Met";
            met.unit = "mm";
            met.type = SensorType::Scalar;
            met.position = about(538480.0, 296210.0, 31.0);
            met.timeSeries.addSample(0.0, {0.0f, 0, 0, 0});
            met.timeSeries.addSample(3600.0, {5.2f, 0, 0, 0});
            met.timeSeries.addSample(7200.0, {12.8f, 0, 0, 0});
            met.timeSeries.addSample(10800.0, {8.1f, 0, 0, 0});
            met.timeSeries.addSample(14400.0, {2.3f, 0, 0, 0});
            data.addSensor(std::move(met));

            return data;
        }
    }

    FloodSceneResult createFloodScene(
        visutwin::canvas::GraphicsDevice* device,
        const FloodSceneParams& params)
    {
        using namespace visutwin::canvas;

        FloodSceneResult result;

        if (!device) {
            spdlog::error("[FloodScene] No graphics device");
            return result;
        }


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


        result.volumeParams.waterLevel = params.waterLevel;
        result.volumeParams.downsampleFactor = params.volumeDownsample;
        result.volumeParams.zSlices = params.zSlices;
        result.volumeParams.zPadding = params.zPadding;

        auto floodVolume = generateFloodVolume(*result.heightfield, result.volumeParams);

        result.gpuMC = std::make_unique<GpuMarchingCubes>(device);

        if (floodVolume && result.gpuMC->isAvailable()) {
            MarchingCubesParams mcParams;
            mcParams.isovalue = 0.0f;
            mcParams.flipNormals = false;

            result.waterBridge = result.gpuMC->extract(*floodVolume, mcParams, params.waterMaterial);
            spdlog::info("[FloodScene] Water isosurface created via GPU MC");
        } else if (floodVolume) {
            MarchingCubesParams mcParams;
            mcParams.isovalue = 0.0f;
            const auto isoMesh = MarchingCubes::extract(*floodVolume, mcParams);
            result.waterBridge = createIsosurfaceMesh(device, isoMesh, params.waterMaterial);
            spdlog::info("[FloodScene] Water isosurface created via CPU MC ({} tris)",
                isoMesh.triangleCount());
        }


        // Everything under the root is about the DEM's corner.
        result.origin = {result.heightfield->xllcorner, result.heightfield->yllcorner, 0.0};
        auto sensorData = detail_flood::createLielpechiSensors(result.origin);

        SensorGlyphParams sensorParams;
        sensorParams.glyphType = SensorGlyphType::Cylinder;
        sensorParams.glyphScale = static_cast<float>(result.heightfield->cellsize) * 4.0f;
        sensorParams.valueMin = 0.0f;
        sensorParams.valueMax = 400.0f;  // cm for water level range
        sensorParams.metalness = 0.1f;
        sensorParams.gloss = 0.6f;

        sensorParams.transferFn.addStop(0.0f, {0.0f, 0.4f, 1.0f, 1.0f});
        sensorParams.transferFn.addStop(0.5f, {1.0f, 1.0f, 0.0f, 1.0f});
        sensorParams.transferFn.addStop(1.0f, {1.0f, 0.0f, 0.0f, 1.0f});

        result.sensorGlyphs = createInstancedSensorGlyphs(sensorData, 0.0, sensorParams, device);


        result.rootEntity = new Entity();

        result.terrainEntity = new Entity();
        {
            auto renderComp = std::make_unique<RenderComponent>(nullptr, result.terrainEntity);
            auto* rc = renderComp.get();

            auto mi = std::make_unique<MeshInstance>(
                result.terrainBridge.mesh,
                result.terrainBridge.material,
                result.terrainEntity);
            mi->setCastShadows(true);
            rc->addMeshInstance(std::move(mi));
            result.terrainEntity->addComponentInstance(
                std::move(renderComp), componentTypeID<RenderComponent>());
        }
        result.rootEntity->addChild(result.terrainEntity);

        result.waterEntity = new Entity();
        if (result.waterBridge.mesh) {
            auto renderComp = std::make_unique<RenderComponent>(nullptr, result.waterEntity);
            auto* rc = renderComp.get();

            auto mi = std::make_unique<MeshInstance>(
                result.waterBridge.mesh,
                result.waterBridge.material,
                result.waterEntity);
            mi->setCastShadows(false);
            rc->addMeshInstance(std::move(mi));
            result.waterEntity->addComponentInstance(
                std::move(renderComp), componentTypeID<RenderComponent>());
        }
        result.rootEntity->addChild(result.waterEntity);

        // One draw for every sensor: each instance sits at its sensor, in the root's space.
        if (result.sensorGlyphs.instanceCount > 0) {
            auto* sensorEntity = new Entity();
            auto renderComp = std::make_unique<RenderComponent>(nullptr, sensorEntity);
            if (auto* mi = createInstancedSensorGlyphInstance(result.sensorGlyphs, sensorEntity)) {
                renderComp->addMeshInstance(std::unique_ptr<MeshInstance>(mi));
            }
            sensorEntity->addComponentInstance(std::move(renderComp), componentTypeID<RenderComponent>());
            result.rootEntity->addChild(sensorEntity);
            result.sensorEntities.push_back(sensorEntity);
        }

        // The meshes are about the DEM's corner: offset by -center * scale to centre the scene.
        const double centerX = result.heightfield->extentX() * 0.5;
        const double centerY = result.heightfield->extentY() * 0.5;
        const double centerZ = static_cast<double>(minElev + maxElev) * 0.5;
        const float s = params.sceneScale;

        result.rootEntity->setLocalScale(s, s, s);
        result.rootEntity->setLocalPosition(
            static_cast<float>(-centerX * static_cast<double>(s)),
            static_cast<float>(-centerY * static_cast<double>(s)),
            static_cast<float>(-centerZ * static_cast<double>(s)));

        spdlog::info("[FloodScene] Scene created: terrain + water + {} sensors "
            "(centered at origin, scale={:.4f})",
            result.sensorGlyphs.instanceCount, s);

        return result;
    }

    void updateFloodWaterLevel(
        FloodSceneResult& scene,
        visutwin::canvas::GraphicsDevice* device,
        const float newWaterLevel,
        const IsosurfaceMaterialParams& waterMat)
    {
        using namespace visutwin::canvas;

        if (!scene.heightfield || !device || !scene.rootEntity) return;

        scene.currentWaterLevel = newWaterLevel;

        FloodVolumeParams volParams = scene.volumeParams;
        volParams.waterLevel = newWaterLevel;

        auto floodVolume = generateFloodVolume(*scene.heightfield, volParams);
        if (!floodVolume) return;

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

        // Replace the whole water entity so mesh, material and buffers change together.
        if (scene.waterEntity) {
            const auto owned = scene.rootEntity->removeChild(scene.waterEntity);
            scene.waterEntity = nullptr;
        }

        scene.waterEntity = new Entity();
        if (newWaterBridge.mesh) {
            auto renderComp = std::make_unique<RenderComponent>(nullptr, scene.waterEntity);
            auto* rc = renderComp.get();

            auto mi = std::make_unique<MeshInstance>(
                newWaterBridge.mesh,
                newWaterBridge.material,
                scene.waterEntity);
            mi->setCastShadows(false);
            rc->addMeshInstance(std::move(mi));
            scene.waterEntity->addComponentInstance(
                std::move(renderComp), componentTypeID<RenderComponent>());
        }
        scene.rootEntity->addChild(scene.waterEntity);

        // The old entity is gone and its instance shared ownership, so the old bridge can go.
        scene.waterBridge = std::move(newWaterBridge);
    }
}
