//
// FlyWire connectome streamtube visualization scene.
//
// Loads a precomputed signal-flow vector field (.vf3 produced by
// tools/flywire/synapses_to_field.py) and runs the same pipeline as the
// tornado example:
//
//   loaded VectorField3D → Halton seeds → RK4 streamlines → tube mesh → entity
//
// The metaphor:
//   For each FlyWire synapse, we have a directed pre→post displacement and a
//   syn_count weight. Splatted onto a regular grid and Gaussian-smoothed, this
//   produces a continuous vector field where each voxel encodes the locally-
//   weighted mean direction of synaptic communication. Integrating along this
//   field with an ODE tracer reveals dominant flow paths through the brain.
//
//   This is a *visualization metaphor*, not a biophysical simulation — it
//   does not model action-potential dynamics. It treats the connectome's
//   spatial topology as something an ODE integrator can step through.
//
// Usage:
//   vis::FlyWireSceneParams p;
//   p.fieldPath = "data/flywire/cx_field_128.vf3";
//   auto* entity = vis::createFlyWireScene(graphicsDevice.get(), p);
//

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
    /// Parameters controlling the FlyWire visualization.
    struct FlyWireSceneParams
    {
        /// Path to the .vf3 field file (produced by synapses_to_field.py).
        std::string fieldPath{};

        /// Inset fraction (0..0.5) keeping seeds away from the loaded domain wall
        /// so streamlines have room to develop. 0.05 = 5% inset on each axis.
        float seedInset = 0.05f;

        /// Seed grid (Halton-sampled within the inset domain).
        int seedCountX = 8;
        int seedCountY = 8;
        int seedCountZ = 8;

        /// Integration. Note: unlike the tornado, the field is sampled and
        /// returns zero outside the loaded domain, so we cannot expand the
        /// trace domain. RK4 with small step sizes produces clean traces.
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

        /// Tube mesh.
        TubeMeshParams tubeParams{
            .radius = 0.006f,
            .segments = 8,
            .capEnds = false,
            .colorFn = &heatTransferFunction,
            .speedMin = 0.0f,
            .speedMax = 1.0f,
        };

        /// Material.
        TubeMaterialParams materialParams{
            .baseColor = visutwin::canvas::Color(1.0f, 1.0f, 1.0f, 1.0f),
            .metalness = 0.05f,
            .gloss = 0.7f,
            .twoSidedLighting = false,
        };

        /// Enable the translucent synapse-density envelope overlay.
        /// When on, a second isosurface mesh is rendered at a chosen
        /// quantile of the vector-field magnitude — which, for the
        /// centroid-derived flow field, tracks local synapse density.
        /// Visually this reads as a "ghostly brain tissue" shell that the
        /// streamlines thread through, providing anatomical context.
        bool enableDensityEnvelope = false;

        /// Isovalue quantile for the density envelope in [0, 1].
        /// Lower → larger envelope (includes low-signal tissue).
        /// Higher → tighter envelope (only high-density regions).
        /// 0.70 tends to give a silhouette close to the anatomical brain
        /// extent; 0.85+ shrinks to dense neuropils (mushroom body, CX).
        float densityIsoQuantile = 0.70f;

        /// Material for the density envelope.
        IsosurfaceMaterialParams envelopeMaterialParams{
            .baseColor = visutwin::canvas::Color(0.82f, 0.86f, 0.92f, 1.0f),
            .metalness = 0.0f,
            .gloss = 0.30f,
            .twoSidedLighting = true,
            .opacity = 0.18f,  // very translucent — context, not the subject
        };

        /// Entity transform.
        float posX = 0.0f, posY = 0.0f, posZ = 0.0f;
        float scale = 12.0f;
    };

    namespace detail_flywire
    {
        /// Halton low-discrepancy sequence (same as tornadoScene).
        inline float halton(int index, int base)
        {
            float result = 0.0f;
            float f = 1.0f;
            int i = index;
            while (i > 0) {
                f /= static_cast<float>(base);
                result += f * static_cast<float>(i % base);
                i /= base;
            }
            return result;
        }
    } // namespace detail_flywire

    /// Create a FlyWire connectome streamtube visualization entity.
    /// Returns nullptr on any failure (file missing, empty field, no streamlines).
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

        // ── 1. Load vector field ──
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

        // ── 2. Build seed domain (inset from field domain) ──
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

        // ── 3. Halton seeds within seed domain ──
        const int totalSeeds = std::max(1,
            params.seedCountX * params.seedCountY * params.seedCountZ);
        SeedSet3D seeds;
        seeds.space = SeedSpace3D::World;
        seeds.positions.reserve(static_cast<size_t>(totalSeeds));

        for (int i = 1; i <= totalSeeds; ++i) {
            const float u = detail_flywire::halton(i, 2);
            const float v = detail_flywire::halton(i, 3);
            const float w = detail_flywire::halton(i, 5);
            seeds.positions.push_back({
                seedDomain.min[0] + u * seedDomain.extentX(),
                seedDomain.min[1] + v * seedDomain.extentY(),
                seedDomain.min[2] + w * seedDomain.extentZ(),
            });
        }
        spdlog::info("[FlyWireScene] Seeds: {}", seeds.positions.size());

        // ── 4. Trace streamlines through the loaded field ──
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

        // ── 5. Generate tube mesh ──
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

        // ── 6. Bridge to engine ──
        auto bridgeResult = createEngineMesh(device, tubeMesh, params.materialParams);
        if (!bridgeResult.mesh) {
            spdlog::error("[FlyWireScene] Bridge failed to create engine mesh");
            return nullptr;
        }

        // ── 7. Create entity ──
        auto* entity = new Entity();

        auto renderComponent = std::make_unique<RenderComponent>(nullptr, entity);
        auto* renderComponentRaw = renderComponent.get();

        auto meshInstance = std::make_unique<MeshInstance>(
            bridgeResult.mesh.get(),
            bridgeResult.material.get(),
            entity);
        meshInstance->setCastShadow(true);
        renderComponentRaw->addMeshInstance(std::move(meshInstance));
        entity->addComponentInstance(std::move(renderComponent),
            componentTypeID<RenderComponent>());

        entity->setLocalPosition(params.posX, params.posY, params.posZ);
        entity->setLocalScale(params.scale, params.scale, params.scale);

        spdlog::info("[FlyWireScene] Entity created (scale={})", params.scale);

        // Keep the Mesh/Material alive — the RenderComponent holds raw pointers.
        // Same pattern as tornadoScene.h.
        static std::vector<TubeMeshBridgeResult> s_ownedResources;
        s_ownedResources.push_back(std::move(bridgeResult));

        // ── 8. (Optional) Synapse-density envelope overlay ────────────────
        //
        // Build a scalar volume from the VECTOR-FIELD MAGNITUDE at each
        // voxel. For the centroid-derived flow field, magnitude tracks how
        // much coherent directional consensus exists in that voxel — which
        // is a proxy for synapse density. Extracting an isosurface at a
        // sensible quantile gives a translucent shell roughly matching the
        // anatomical extent of dense neuropil, providing a visual anchor
        // ("ghostly brain tissue") for the streamlines.
        if (params.enableDensityEnvelope) {
            spdlog::info("[FlyWireScene] Building synapse-density envelope …");

            // Build the scalar magnitude volume from the loaded vector field.
            Volume3D magVol;
            magVol.dims = field.dims;
            magVol.domain = field.domain;
            magVol.spacing = {
                field.domain.extentX() / static_cast<float>(std::max(1, field.dims[0] - 1)),
                field.domain.extentY() / static_cast<float>(std::max(1, field.dims[1] - 1)),
                field.domain.extentZ() / static_cast<float>(std::max(1, field.dims[2] - 1)),
            };
            magVol.data.resize(field.values.size());
            float magMax = 0.0f;
            for (size_t i = 0; i < field.values.size(); ++i) {
                const Vec3f& v = field.values[i];
                const float m = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                magVol.data[i] = m;
                if (m > magMax) magMax = m;
            }

            // Pick isovalue at the requested quantile OVER NON-ZERO voxels.
            // Most of the bounding box is empty space outside the brain
            // tissue (magnitude ≈ 0), so a quantile over all voxels would
            // anchor in the zero plateau and produce isovalue=0. Ignoring
            // near-zero voxels (< 1% of magMax) gives a quantile computed
            // over actual tissue.
            const float zeroThresh = 0.01f * magMax;
            std::vector<float> nonzero;
            nonzero.reserve(magVol.data.size() / 2);
            for (const float v : magVol.data) {
                if (v > zeroThresh) nonzero.push_back(v);
            }
            const float q = std::clamp(params.densityIsoQuantile, 0.0f, 1.0f);
            float isoValue = 0.0f;
            if (!nonzero.empty()) {
                const auto idx = static_cast<size_t>(
                    q * static_cast<float>(nonzero.size() - 1));
                std::nth_element(nonzero.begin(),
                    nonzero.begin() + static_cast<std::ptrdiff_t>(idx),
                    nonzero.end());
                isoValue = nonzero[idx];
            }

            spdlog::info("[FlyWireScene] Envelope: magMax={:.4f}, "
                         "non-zero voxels={}, isovalue={:.4f} "
                         "(quantile {:.2f} of non-zero)",
                magMax, static_cast<int>(nonzero.size()), isoValue, q);

            MarchingCubesParams mcParams;
            mcParams.isovalue = isoValue;
            const IsosurfaceMesh envMesh =
                FlyingEdges::extract(magVol, mcParams);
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
                    // Translucent surfaces shouldn't cast shadows —
                    // would look like dark patches on the tubes.
                    envInstance->setCastShadow(false);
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
