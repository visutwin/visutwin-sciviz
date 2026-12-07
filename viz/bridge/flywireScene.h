// FlyWire connectome streamtubes: loads a signal-flow vector field (.vf3 from
// tools/flywire/synapses_to_field.py) and traces RK4 streamlines into a tube mesh.
// A visualization metaphor, not a biophysical simulation. The vector magnitude measures
// directional coherence, not density; the optional envelope uses the separate density channel.

#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

#include "isosurfaceMeshBridge.h"
#include "tubeMeshBridge.h"
#include "../algorithms/flyingEdges3d.h"
#include "../algorithms/halton.h"
#include "../algorithms/integralLineTracer3d.h"
#include "../algorithms/marchingCubes.h"
#include "../generators/tubeMeshGenerator.h"
#include "../loaders/flywireFieldLoader.h"
#include "../types/seedSet3d.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

#include "framework/entity.h"
#include "framework/components/render/renderComponent.h"

namespace vis
{
    struct FlyWireSceneParams
    {
        /// .vf3 field file from synapses_to_field.py.
        std::string fieldPath{};

        /// Inset fraction (0..0.5) keeping seeds away from the domain wall.
        float seedInset = 0.05f;

        int seedCountX = 8;
        int seedCountY = 8;
        int seedCountZ = 8;

        /// The field is zero outside the loaded domain, so the trace domain cannot be expanded.
        IntegralLineTrace3DParams traceParams{
            .steps = 800,
            .stepSize = 0.004f,
            .direction = TraceDirection3D::Bidirectional,
            .scheme = TraceIntegrationScheme3D::RK4,
            .normalizeSamples = true,   // smoothed field has uneven magnitude;
                                        // normalize so trace length is uniform
            .minVelocity = 1.0e-5f,
            .minPoints = 4,
        };

        TubeMeshParams tubeParams{
            .radius = 0.006f,
            .segments = 8,
            .capEnds = false,
            .colorFn = &heatTransferFunction,
            .speedMin = 0.0f,
            .speedMax = 1.0f,
        };

        TubeMaterialParams materialParams{
            .baseColor = visutwin::canvas::Color(1.0f, 1.0f, 1.0f, 1.0f),
            .metalness = 0.05f,
            .gloss = 0.7f,
            .twoSidedLighting = false,
        };

        /// Translucent isosurface of the .vf3 DENSITY channel for anatomical context. Needs a v2 .vf3;
        /// older files have no density channel and the envelope is skipped with a warning.
        bool enableDensityEnvelope = false;

        /// Isovalue quantile in [0, 1] over occupied voxels; lower gives a larger envelope.
        /// ~0.70 approximates the brain silhouette, 0.85+ only dense neuropil.
        float densityIsoQuantile = 0.70f;

        IsosurfaceMaterialParams envelopeMaterialParams{
            .baseColor = visutwin::canvas::Color(0.82f, 0.86f, 0.92f, 1.0f),
            .metalness = 0.0f,
            .gloss = 0.30f,
            .twoSidedLighting = true,
            .opacity = 0.18f,
        };

        float posX = 0.0f, posY = 0.0f, posZ = 0.0f;
        float scale = 12.0f;
    };

    namespace detail_flywire
    {
    } // namespace detail_flywire

    /// Creates the FlyWire streamtube entity; nullptr on any failure.
    inline visutwin::canvas::Entity* createFlyWireScene(
        visutwin::canvas::GraphicsDevice* device,
        const FlyWireSceneParams& params)
    {
        using namespace visutwin::canvas;

        if (!device) {
            spdlog::error("[FlyWireScene] No graphics device");
            return nullptr;
        }
        if (params.fieldPath.empty()) {
            spdlog::error("[FlyWireScene] fieldPath is empty");
            return nullptr;
        }

        spdlog::info("[FlyWireScene] Loading field: {}", params.fieldPath);
        auto loadResult = loadFlyWireField(params.fieldPath);
        if (!loadResult.success || !loadResult.field) {
            spdlog::error("[FlyWireScene] Field load failed: {}", loadResult.error);
            return nullptr;
        }
        const auto& field = *loadResult.field;
        const Domain3D& fieldDomain = field.domain;

        spdlog::info("[FlyWireScene] Field domain: ({},{},{}) → ({},{},{})",
            fieldDomain.min[0], fieldDomain.min[1], fieldDomain.min[2],
            fieldDomain.max[0], fieldDomain.max[1], fieldDomain.max[2]);

        // Seed domain inset from the field domain.
        const float inset = std::clamp(params.seedInset, 0.0f, 0.45f);
        const float ex = fieldDomain.extentX();
        const float ey = fieldDomain.extentY();
        const float ez = fieldDomain.extentZ();
        const Domain3D seedDomain{
            {fieldDomain.min[0] + inset * ex,
             fieldDomain.min[1] + inset * ey,
             fieldDomain.min[2] + inset * ez},
            {fieldDomain.max[0] - inset * ex,
             fieldDomain.max[1] - inset * ey,
             fieldDomain.max[2] - inset * ez},
        };

        const int totalSeeds = std::max(1,
            params.seedCountX * params.seedCountY * params.seedCountZ);
        SeedSet3D seeds;
        seeds.space = SeedSpace3D::World;
        seeds.positions.reserve(static_cast<size_t>(totalSeeds));

        for (int i = 1; i <= totalSeeds; ++i) {
            const float u = halton(i, 2);
            const float v = halton(i, 3);
            const float w = halton(i, 5);
            seeds.positions.push_back({
                seedDomain.min[0] + u * seedDomain.extentX(),
                seedDomain.min[1] + v * seedDomain.extentY(),
                seedDomain.min[2] + w * seedDomain.extentZ(),
            });
        }
        spdlog::info("[FlyWireScene] Seeds: {}", seeds.positions.size());

        IntegralLineTracer3D tracer;
        const LineSet3D lines = tracer.trace(field, seeds, params.traceParams);

        size_t totalVerts = 0;
        for (const auto& line : lines.lines) {
            totalVerts += line.size();
        }
        spdlog::info("[FlyWireScene] Streamlines: {}, vertices: {}, maxSpeed: {:.4f}",
            lines.lines.size(), totalVerts, lines.maxSpeed());

        if (lines.empty()) {
            spdlog::warn("[FlyWireScene] No streamlines generated — "
                "is the field zero everywhere, or are seeds outside the domain?");
            return nullptr;
        }

        TubeMeshParams tubeParams = params.tubeParams;
        tubeParams.speedMax = std::max(lines.maxSpeed(), 0.001f);

        TubeMeshGenerator tubeGen;
        const TubeMesh tubeMesh = tubeGen.generate(lines, tubeParams);

        spdlog::info("[FlyWireScene] Tube mesh: {} vertices, {} triangles",
            tubeMesh.vertexCount(), tubeMesh.triangleCount());

        if (tubeMesh.empty()) {
            spdlog::warn("[FlyWireScene] Empty tube mesh");
            return nullptr;
        }

        auto bridgeResult = createEngineMesh(device, tubeMesh, params.materialParams);
        if (!bridgeResult.mesh) {
            spdlog::error("[FlyWireScene] Bridge failed to create engine mesh");
            return nullptr;
        }

        auto* entity = new Entity();

        auto renderComponent = std::make_unique<RenderComponent>(nullptr, entity);
        auto* renderComponentRaw = renderComponent.get();

        auto meshInstance = std::make_unique<MeshInstance>(
            bridgeResult.mesh.get(),
            bridgeResult.material.get(),
            entity);
        meshInstance->setCastShadows(true);
        renderComponentRaw->addMeshInstance(std::move(meshInstance));
        entity->addComponentInstance(std::move(renderComponent),
            componentTypeID<RenderComponent>());

        entity->setLocalPosition(params.posX, params.posY, params.posZ);
        entity->setLocalScale(params.scale, params.scale, params.scale);

        spdlog::info("[FlyWireScene] Entity created (scale={})", params.scale);

        // Keep the Mesh/Material alive: the RenderComponent holds raw pointers.
        static std::vector<TubeMeshBridgeResult> s_ownedResources;
        s_ownedResources.push_back(std::move(bridgeResult));

        // Optional density envelope. Never use the vector magnitude here: it is coherence with the
        // synapse count divided out, and can be anti-correlated with density.
        if (params.enableDensityEnvelope && !loadResult.density)
        {
            spdlog::warn("[FlyWireScene] Density envelope requested but {} "
                         "carries no density channel (v1 file, or written with "
                         "--no-density). Skipping the overlay — regenerate the "
                         "field with tools/flywire/synapses_to_field.py. The "
                         "vector magnitude is NOT a substitute: it measures "
                         "directional coherence, not density.",
                params.fieldPath);
        }
        else if (params.enableDensityEnvelope) {
            spdlog::info("[FlyWireScene] Building synapse-density envelope …");

            const Volume3D& densityVol = *loadResult.density;

            // Quantile over occupied voxels only; most of the box has density 0 and would pin the isovalue at 0.
            float densityMax = 0.0f;
            for (const float v : densityVol.data) {
                if (v > densityMax) densityMax = v;
            }
            const float zeroThresh = 1.0e-6f * densityMax;
            std::vector<float> occupied;
            occupied.reserve(densityVol.data.size() / 4);
            for (const float v : densityVol.data) {
                if (v > zeroThresh) occupied.push_back(v);
            }
            const float q = std::clamp(params.densityIsoQuantile, 0.0f, 1.0f);
            float isoValue = 0.0f;
            if (!occupied.empty()) {
                const auto idx = static_cast<size_t>(
                    q * static_cast<float>(occupied.size() - 1));
                std::nth_element(occupied.begin(),
                    occupied.begin() + static_cast<std::ptrdiff_t>(idx),
                    occupied.end());
                isoValue = occupied[idx];
            }

            spdlog::info("[FlyWireScene] Envelope: densityMax={:.4f} "
                         "(raw {:.4g}), occupied voxels={}, isovalue={:.4f} "
                         "(quantile {:.2f} of occupied)",
                densityMax, loadResult.rawMaxDensity,
                occupied.size(), isoValue, q);

            MarchingCubesParams mcParams;
            mcParams.isovalue = isoValue;
            const IsosurfaceMesh envMesh =
                FlyingEdges::extract(densityVol, mcParams);
            spdlog::info("[FlyWireScene] Envelope mesh: {} vertices, "
                         "{} triangles",
                envMesh.vertexCount(),
                static_cast<int>(envMesh.indices.size() / 3));

            if (!envMesh.empty()) {
                auto envBridge = createIsosurfaceMesh(
                    device, envMesh, params.envelopeMaterialParams);
                if (envBridge.mesh) {
                    auto* envEntity = new Entity();
                    auto envRender = std::make_unique<RenderComponent>(
                        nullptr, envEntity);
                    auto* envRenderRaw = envRender.get();
                    auto envInstance = std::make_unique<MeshInstance>(
                        envBridge.mesh.get(),
                        envBridge.material.get(),
                        envEntity);
                    // Translucent surfaces would cast dark patches on the tubes.
                    envInstance->setCastShadows(false);
                    envRenderRaw->addMeshInstance(std::move(envInstance));
                    envEntity->addComponentInstance(
                        std::move(envRender),
                        componentTypeID<RenderComponent>());

                    entity->addChild(envEntity);

                    static std::vector<IsosurfaceBridgeResult> s_envOwned;
                    s_envOwned.push_back(std::move(envBridge));

                    spdlog::info("[FlyWireScene] Envelope attached "
                                 "(opacity={:.2f})",
                        params.envelopeMaterialParams.opacity);
                }
            } else {
                spdlog::warn("[FlyWireScene] Envelope isosurface is empty — "
                             "try a lower densityIsoQuantile");
            }
        }

        return entity;
    }
} // namespace vis
