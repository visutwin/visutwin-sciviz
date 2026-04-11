//
// Tornado streamtube visualization scene.
//
// Generates a complete tornado vector field visualization and creates
// engine entities ready to add to the scene graph. Uses the full pipeline:
//   Tornado field -> Halton seeds -> RK4 streamlines -> Tube mesh -> Engine Mesh/Entity
//
// Usage:
//   auto* tornadoEntity = vis::createTornadoScene(graphicsDevice.get());
//   engine->root()->addChild(tornadoEntity);
//

#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include <spdlog/spdlog.h>

#include "tubeMeshBridge.h"
#include "../algorithms/integralLineTracer3d.h"
#include "../generators/tubeMeshGenerator.h"
#include "../generators/vectorFieldGenerators3d.h"
#include "../types/seedSet3d.h"

#include "framework/entity.h"
#include "framework/components/render/renderComponent.h"

namespace vis
{
    /// Parameters controlling the tornado visualization.
    struct TornadoSceneParams
    {
        // Seed domain — seeds are placed within this box
        float domainMinX = -1.0f, domainMinY = -1.0f, domainMinZ = -1.0f;
        float domainMaxX =  1.0f, domainMaxY =  1.0f, domainMaxZ =  1.0f;

        // Trace domain expansion factor.
        // The tracing domain is expanded by this factor beyond the seed domain so that
        // streamlines aren't clipped at the seed boundary. For analytic fields (like the
        // tornado) that can be evaluated everywhere, a larger trace domain lets streamlines
        // develop naturally instead of terminating at the domain wall.
        // 1.0 = same as seed domain, 2.0 = twice the extent in each direction, etc.
        float traceDomainExpand = 3.0f;

        // Tornado parameters
        fieldGenerators3d::TornadoParams tornadoParams{};

        // Seed generation
        int seedCountX = 6;
        int seedCountY = 6;
        int seedCountZ = 6;

        // Integration
        IntegralLineTrace3DParams traceParams{
            .steps = 600,
            .stepSize = 0.005f,
            .direction = TraceDirection3D::Bidirectional,
            .scheme = TraceIntegrationScheme3D::RK4,
            .normalizeSamples = false,
            .minVelocity = 1.0e-5f
        };

        // Tube mesh
        TubeMeshParams tubeParams{
            .radius = 0.008f,
            .segments = 6,
            .capEnds = false,
            .colorFn = &heatTransferFunction,
            .speedMin = 0.0f,
            .speedMax = 1.0f
        };

        // Material
        TubeMaterialParams materialParams{
            .baseColor = visutwin::canvas::Color(1.0f, 1.0f, 1.0f, 1.0f),
            .metalness = 0.1f,
            .gloss = 0.65f,
            .twoSidedLighting = false
        };

        // Entity transform
        float posX = 0.0f, posY = 0.0f, posZ = 0.0f;
        float scale = 10.0f;
    };

    /// Create a tornado streamtube visualization entity.
    /// The entity has a RenderComponent with MeshInstances for the tube geometry.
    /// Caller is responsible for adding the entity to the scene graph and managing its lifetime.
    inline visutwin::canvas::Entity* createTornadoScene(
        visutwin::canvas::GraphicsDevice* device,
        const TornadoSceneParams& params = TornadoSceneParams{})
    {
        using namespace visutwin::canvas;

        if (!device) {
            spdlog::error("[TornadoScene] No graphics device");
            return nullptr;
        }

        spdlog::info("[TornadoScene] Generating tornado visualization...");

        // ── 1. Create tornado vector field ──
        // Seed domain: where seeds are placed
        const Domain3D seedDomain{
            {params.domainMinX, params.domainMinY, params.domainMinZ},
            {params.domainMaxX, params.domainMaxY, params.domainMaxZ}
        };

        // Trace domain: expanded so streamlines aren't clipped at the seed boundary.
        // For analytic fields the function can be evaluated anywhere, but the tracer
        // checks domain.contains() and terminates lines that exit the domain box.
        // Expanding the trace domain lets streamlines develop naturally.
        const float expand = std::max(params.traceDomainExpand, 1.0f);
        const float cx = (params.domainMinX + params.domainMaxX) * 0.5f;
        const float cy = (params.domainMinY + params.domainMaxY) * 0.5f;
        const float cz = (params.domainMinZ + params.domainMaxZ) * 0.5f;
        const float hx = (params.domainMaxX - params.domainMinX) * 0.5f * expand;
        const float hy = (params.domainMaxY - params.domainMinY) * 0.5f * expand;
        const float hz = (params.domainMaxZ - params.domainMinZ) * 0.5f * expand;
        const Domain3D traceDomain{
            {cx - hx, cy - hy, cz - hz},
            {cx + hx, cy + hy, cz + hz}
        };

        fieldGenerators3d::TornadoParams tornadoParams = params.tornadoParams;
        const AnalyticVectorField3D field = fieldGenerators3d::makeTornado(traceDomain, 0.0f, &tornadoParams);

        spdlog::info("[TornadoScene] Seed domain: ({},{},{}) -> ({},{},{})",
            seedDomain.min[0], seedDomain.min[1], seedDomain.min[2],
            seedDomain.max[0], seedDomain.max[1], seedDomain.max[2]);
        spdlog::info("[TornadoScene] Trace domain (expand={:.1f}x): ({},{},{}) -> ({},{},{})",
            expand,
            traceDomain.min[0], traceDomain.min[1], traceDomain.min[2],
            traceDomain.max[0], traceDomain.max[1], traceDomain.max[2]);

        // ── 2. Generate seed points (Halton) ──
        const int totalSeeds = params.seedCountX * params.seedCountY * params.seedCountZ;
        SeedSet3D seeds;
        seeds.space = SeedSpace3D::World;
        seeds.positions.reserve(static_cast<size_t>(totalSeeds));

        // Halton sequence with primes 2, 3, 5 — seeds placed within the seed domain
        auto halton = [](int index, int base) -> float {
            float result = 0.0f;
            float f = 1.0f;
            int i = index;
            while (i > 0) {
                f /= static_cast<float>(base);
                result += f * static_cast<float>(i % base);
                i /= base;
            }
            return result;
        };

        for (int i = 1; i <= totalSeeds; ++i) {
            const float x = seedDomain.min[0] + halton(i, 2) * seedDomain.extentX();
            const float y = seedDomain.min[1] + halton(i, 3) * seedDomain.extentY();
            const float z = seedDomain.min[2] + halton(i, 5) * seedDomain.extentZ();
            seeds.positions.push_back({x, y, z});
        }

        spdlog::info("[TornadoScene] Seeds: {}", seeds.positions.size());

        // ── 3. Trace streamlines ──
        IntegralLineTracer3D tracer;
        const LineSet3D lines = tracer.trace(field, seeds, params.traceParams);

        size_t totalVerts = 0;
        for (const auto& line : lines.lines) {
            totalVerts += line.size();
        }
        spdlog::info("[TornadoScene] Streamlines: {}, vertices: {}, maxSpeed: {}",
            lines.lines.size(), totalVerts, lines.maxSpeed());

        if (lines.empty()) {
            spdlog::warn("[TornadoScene] No streamlines generated");
            return nullptr;
        }

        // ── 4. Generate tube mesh ──
        TubeMeshParams tubeParams = params.tubeParams;
        tubeParams.speedMax = std::max(lines.maxSpeed(), 0.001f);

        TubeMeshGenerator tubeGen;
        const TubeMesh tubeMesh = tubeGen.generate(lines, tubeParams);

        spdlog::info("[TornadoScene] Tube mesh: {} vertices, {} triangles",
            tubeMesh.vertexCount(), tubeMesh.triangleCount());

        if (tubeMesh.empty()) {
            spdlog::warn("[TornadoScene] Empty tube mesh");
            return nullptr;
        }

        // ── 5. Bridge to engine ──
        auto bridgeResult = createEngineMesh(device, tubeMesh, params.materialParams);
        if (!bridgeResult.mesh) {
            spdlog::error("[TornadoScene] Bridge failed to create engine mesh");
            return nullptr;
        }

        // ── 6. Create entity ──
        auto* entity = new Entity();

        // Create render component and add mesh instance
        auto renderComponent = std::make_unique<RenderComponent>(nullptr, entity);
        auto* renderComponentRaw = renderComponent.get();

        auto meshInstance = std::make_unique<MeshInstance>(
            bridgeResult.mesh.get(),
            bridgeResult.material.get(),
            entity
        );
        meshInstance->setCastShadow(true);
        renderComponentRaw->addMeshInstance(std::move(meshInstance));
        entity->addComponentInstance(std::move(renderComponent), componentTypeID<RenderComponent>());

        // Position and scale
        entity->setLocalPosition(params.posX, params.posY, params.posZ);
        entity->setLocalScale(params.scale, params.scale, params.scale);

        spdlog::info("[TornadoScene] Entity created (scale={})", params.scale);

        // Store owned resources on a static vector to keep them alive
        // (the entity's RenderComponent only stores raw pointers to Mesh/Material)
        static std::vector<TubeMeshBridgeResult> s_ownedResources;
        s_ownedResources.push_back(std::move(bridgeResult));

        return entity;
    }
}
