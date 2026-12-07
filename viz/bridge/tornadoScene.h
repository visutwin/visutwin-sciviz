//
// Tornado streamline scene: tornado field -> Halton seeds -> RK4 streamlines -> StreamlineScene.
//
//   auto scene = vis::buildTornadoScene(engine.get(), graphicsDevice, params);
//   scene->setRepresentation(vis::LineRepresentation::WideLines);
//   ... every frame:  scene->update();
//

#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include <spdlog/spdlog.h>

#include "streamlineScene.h"
#include "tubeMeshBridge.h"
#include "../algorithms/integralLineTracer3d.h"
#include "../algorithms/halton.h"
#include "../generators/tubeMeshGenerator.h"
#include "../generators/vectorFieldGenerators3d.h"
#include "../types/seedSet3d.h"

#include "framework/engine.h"
#include "framework/entity.h"

namespace vis
{
    /// Kept for callers written before the drawing half was shared.
    using TornadoRepresentation = LineRepresentation;
    using TornadoScene = StreamlineScene;

    struct TornadoSceneParams : StreamlineSceneParams
    {
        float domainMinX = -1.0f, domainMinY = -1.0f, domainMinZ = -1.0f;
        float domainMaxX =  1.0f, domainMaxY =  1.0f, domainMaxZ =  1.0f;

        // Trace domain = seed domain scaled by this (>= 1), so lines aren't clipped at the seed box.
        float traceDomainExpand = 3.0f;

        fieldGenerators3d::TornadoParams tornadoParams{};

        int seedCountX = 6;
        int seedCountY = 6;
        int seedCountZ = 6;

        IntegralLineTrace3DParams traceParams{
            .steps = 600,
            .stepSize = 0.005f,
            .direction = TraceDirection3D::Bidirectional,
            .scheme = TraceIntegrationScheme3D::RK4,
            .normalizeSamples = false,
            .minVelocity = 1.0e-5f
        };
    };

    /// Trace the streamlines in field coordinates. Tracing is the expensive half, so
    /// reuse these lines rather than tracing again.
    inline LineSet3D traceTornadoLines(const TornadoSceneParams& params = TornadoSceneParams{})
    {
        using namespace visutwin::canvas;

        const Domain3D seedDomain{
            {params.domainMinX, params.domainMinY, params.domainMinZ},
            {params.domainMaxX, params.domainMaxY, params.domainMaxZ}
        };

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

        const int totalSeeds = params.seedCountX * params.seedCountY * params.seedCountZ;
        SeedSet3D seeds;
        seeds.space = SeedSpace3D::World;
        seeds.positions.reserve(static_cast<size_t>(totalSeeds));

        // Halton bases 2, 3, 5 over the seed domain.
        for (int i = 1; i <= totalSeeds; ++i) {
            const float x = seedDomain.min[0] + halton(i, 2) * seedDomain.extentX();
            const float y = seedDomain.min[1] + halton(i, 3) * seedDomain.extentY();
            const float z = seedDomain.min[2] + halton(i, 5) * seedDomain.extentZ();
            seeds.positions.push_back({x, y, z});
        }

        spdlog::info("[TornadoScene] Seeds: {}", seeds.positions.size());

        IntegralLineTracer3D tracer;
        const LineSet3D lines = tracer.trace(field, seeds, params.traceParams);

        size_t totalVerts = 0;
        for (const auto& line : lines.lines) {
            totalVerts += line.size();
        }
        spdlog::info("[TornadoScene] Streamlines: {}, vertices: {}, maxSpeed: {}",
            lines.lines.size(), totalVerts, lines.maxSpeed());

        return lines;
    }

    /// Tubes-only entity; the caller adds it to the scene graph. Its GPU resources live for
    /// the process; prefer buildTornadoScene to release them with the scene.
    /// `tracedLines`, when given, receives the streamlines in the same unscaled coordinates.
    inline visutwin::canvas::Entity* createTornadoScene(
        visutwin::canvas::GraphicsDevice* device,
        const TornadoSceneParams& params = TornadoSceneParams{},
        LineSet3D* tracedLines = nullptr)
    {
        if (!device) {
            spdlog::error("[TornadoScene] No graphics device");
            return nullptr;
        }

        spdlog::info("[TornadoScene] Generating tornado visualization...");

        const LineSet3D lines = traceTornadoLines(params);
        if (lines.empty()) {
            spdlog::warn("[TornadoScene] No streamlines generated");
            return nullptr;
        }
        if (tracedLines != nullptr) {
            *tracedLines = lines;
        }

        auto tubes = createStreamlineTubes(device, lines, params);
        if (!tubes.entity) {
            return nullptr;
        }

        // RenderComponent stores raw Mesh/Material pointers and the bare entity cannot own them.
        static std::vector<TubeMeshBridgeResult> s_ownedResources;
        s_ownedResources.push_back(std::move(tubes.resources));

        return tubes.entity;
    }

    /// Trace the tornado once and build whichever representations the params ask
    /// for. Returns null when the field yields no streamlines.
    inline std::unique_ptr<StreamlineScene> buildTornadoScene(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        const TornadoSceneParams& params = TornadoSceneParams{})
    {
        spdlog::info("[TornadoScene] Generating tornado visualization...");
        return buildStreamlineScene(engine, std::move(device), traceTornadoLines(params), TubeMesh{}, params);
    }
}
