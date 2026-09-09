//
// Tornado streamline visualization scene.
//
// The pipeline up to the streamlines is shared:
//   Tornado field -> Halton seeds -> RK4 streamlines
// and the lines are then drawn one of two ways.
//
//   TUBES     each line is swept into a mesh, lit by the standard material.
//             Solid, shadow-casting, and the right choice when a line has to
//             read as an object in the scene. Costs geometry per line.
//   WIDELINES each line is a screen-space expanded strip, the whole set in one
//             instanced draw. Cheap, and a pixel width keeps thin lines visible
//             at any distance, but they are unlit flat ribbons.
//
// Both can be built from one trace and swapped at runtime.
//
// Usage — both representations, tubes shown first:
//   auto scene = vis::buildTornadoScene(engine.get(), graphicsDevice, params);
//   scene->setRepresentation(vis::TornadoRepresentation::WideLines);
//   ... every frame:  scene->update();
//
// Usage — tubes only, caller owns the entity (the original entry point):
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
#include "wideLineBridge.h"
#include "../algorithms/integralLineTracer3d.h"
#include "../generators/tubeMeshGenerator.h"
#include "../generators/vectorFieldGenerators3d.h"
#include "../types/seedSet3d.h"

#include "framework/engine.h"
#include "framework/entity.h"
#include "framework/components/render/renderComponent.h"

namespace vis
{
    /// How the traced streamlines are drawn.
    enum class TornadoRepresentation { Tubes, WideLines };

    struct TornadoSceneParams;
    class TornadoScene;

    inline std::unique_ptr<TornadoScene> buildTornadoScene(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        const TornadoSceneParams& params);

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

        // ── Representation ──
        // Which of the two to build. Building both costs one extra upload and
        // lets setRepresentation swap them without retracing the field.
        bool buildTubes = true;
        bool buildWideLines = false;

        /// Shown first when both are built.
        TornadoRepresentation initialRepresentation = TornadoRepresentation::Tubes;

        /// Wide-line appearance. Its placement fields are overwritten from the
        /// entity transform above, so the two representations land in the same
        /// place; everything else is yours.
        WideLineStyle wideLineStyle{
            .minWidth = 1.2f,
            .maxWidth = 4.5f,
            .pointStride = 3,
            .colorMap = lineColorMaps::speedRamp(),
            .scalar = lineScalars::speed()
        };
    };

    /// Trace the tornado field and return the streamlines, in field coordinates
    /// (before the entity transform). Tracing is the expensive half of building a
    /// scene, so anything that wants a second representation, glyphs or a readout
    /// takes the lines from here rather than tracing again.
    inline LineSet3D traceTornadoLines(const TornadoSceneParams& params = TornadoSceneParams{})
    {
        using namespace visutwin::canvas;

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

        return lines;
    }

    /// A tube entity plus the GPU resources behind it. The RenderComponent holds
    /// only raw pointers into `resources`, so the two have to live together.
    struct TornadoTubes
    {
        visutwin::canvas::Entity* entity = nullptr;
        TubeMeshBridgeResult resources{};
    };

    /// Sweep the streamlines into a tube mesh and wrap it in an unparented entity.
    inline TornadoTubes createTornadoTubes(visutwin::canvas::GraphicsDevice* device,
                                           const LineSet3D& lines,
                                           const TornadoSceneParams& params)
    {
        using namespace visutwin::canvas;

        if (!device || lines.empty()) {
            return {};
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
            return {};
        }

        // ── 5. Bridge to engine ──
        auto bridgeResult = createEngineMesh(device, tubeMesh, params.materialParams);
        if (!bridgeResult.mesh) {
            spdlog::error("[TornadoScene] Bridge failed to create engine mesh");
            return {};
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

        return {entity, std::move(bridgeResult)};
    }

    /// Create a tornado streamtube visualization entity.
    /// The entity has a RenderComponent with MeshInstances for the tube geometry.
    /// Caller is responsible for adding the entity to the scene graph and managing its lifetime.
    ///
    /// `tracedLines`, when given, receives the streamlines the tubes were built
    /// from, in the same unscaled coordinates.
    ///
    /// This is the tubes-only entry point and it keeps its GPU resources alive for
    /// the life of the process. Prefer buildTornadoScene when you want both
    /// representations, or want the resources released with the scene.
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

        auto tubes = createTornadoTubes(device, lines, params);
        if (!tubes.entity) {
            return nullptr;
        }

        // The entity's RenderComponent only stores raw pointers to Mesh/Material,
        // and this entry point hands back a bare entity with nowhere to keep them.
        static std::vector<TubeMeshBridgeResult> s_ownedResources;
        s_ownedResources.push_back(std::move(tubes.resources));

        return tubes.entity;
    }

    /**
     * Both representations of one traced tornado, with the lines that produced
     * them.
     *
     * Whichever representations were asked for are attached to the engine root on
     * construction and detached on destruction, so this object is the lifetime of
     * the visualization: keep it alive for as long as it should be on screen.
     */
    class TornadoScene
    {
    public:
        TornadoScene() = default;
        TornadoScene(const TornadoScene&) = delete;
        TornadoScene& operator=(const TornadoScene&) = delete;

        ~TornadoScene()
        {
            if (_tubeEntity != nullptr && _tubeEntity->parent() != nullptr) {
                const auto owned = _tubeEntity->parent()->removeChild(_tubeEntity);
            }
        }

        [[nodiscard]] bool valid() const { return _tubeEntity != nullptr || _wideLines != nullptr; }
        [[nodiscard]] bool hasTubes() const { return _tubeEntity != nullptr; }
        [[nodiscard]] bool hasWideLines() const { return _wideLines != nullptr; }

        /// The streamlines both representations were built from, in field
        /// coordinates.
        [[nodiscard]] const LineSet3D& lines() const { return _lines; }

        [[nodiscard]] visutwin::canvas::Entity* tubeEntity() const { return _tubeEntity; }
        [[nodiscard]] WideLineSet* wideLines() const { return _wideLines.get(); }

        [[nodiscard]] TornadoRepresentation representation() const { return _representation; }

        /// Show one representation and hide the other. Asking for one that was not
        /// built leaves the scene as it is and says so.
        void setRepresentation(const TornadoRepresentation representation)
        {
            const bool wantTubes = representation == TornadoRepresentation::Tubes;
            if ((wantTubes && !hasTubes()) || (!wantTubes && !hasWideLines())) {
                spdlog::warn("[TornadoScene] {} were not built; representation unchanged",
                    wantTubes ? "Tubes" : "Wide lines");
                return;
            }

            _representation = representation;
            if (_tubeEntity != nullptr) {
                _tubeEntity->setEnabled(wantTubes);
            }
            if (_wideLines != nullptr) {
                _wideLines->setVisible(!wantTubes);
            }
        }

        /// Swap to the other representation, if it was built.
        void toggleRepresentation()
        {
            setRepresentation(_representation == TornadoRepresentation::Tubes
                ? TornadoRepresentation::WideLines
                : TornadoRepresentation::Tubes);
        }

        /// Rebuild the wide lines with a new style — a different colour source, a
        /// different width ramp. The tubes and the traced lines are untouched.
        void restyleWideLines(WideLineStyle style)
        {
            if (!_wideLines) {
                return;
            }
            style.scale = _style.scale;
            style.translation = _style.translation;
            _style = style;
            _wideLines->build(_lines, _style);
        }

        /// Pixel widths need the render target size; call on resize.
        void setScreenSize(const float width, const float height) const
        {
            if (_wideLines) {
                _wideLines->setScreenSize(width, height);
            }
        }

        /// Uploads anything the wide lines changed. Cheap when nothing did.
        void update() const
        {
            if (_wideLines) {
                _wideLines->update();
            }
        }

    private:
        friend std::unique_ptr<TornadoScene> buildTornadoScene(
            visutwin::canvas::Engine*, std::shared_ptr<visutwin::canvas::GraphicsDevice>,
            const TornadoSceneParams&);

        LineSet3D _lines;
        visutwin::canvas::Entity* _tubeEntity = nullptr;
        TubeMeshBridgeResult _tubeResources;
        std::unique_ptr<WideLineSet> _wideLines;
        WideLineStyle _style;
        TornadoRepresentation _representation = TornadoRepresentation::Tubes;
    };

    /// Trace the tornado once and build whichever representations the params ask
    /// for, attaching each to the engine root. Returns null when the field yields
    /// no streamlines or nothing was requested.
    inline std::unique_ptr<TornadoScene> buildTornadoScene(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        const TornadoSceneParams& params = TornadoSceneParams{})
    {
        if (engine == nullptr || device == nullptr) {
            spdlog::error("[TornadoScene] No engine or graphics device");
            return nullptr;
        }
        if (!params.buildTubes && !params.buildWideLines) {
            spdlog::error("[TornadoScene] No representation requested");
            return nullptr;
        }

        spdlog::info("[TornadoScene] Generating tornado visualization...");

        auto scene = std::unique_ptr<TornadoScene>(new TornadoScene());
        scene->_lines = traceTornadoLines(params);
        if (scene->_lines.empty()) {
            spdlog::warn("[TornadoScene] No streamlines generated");
            return nullptr;
        }

        if (params.buildTubes) {
            auto tubes = createTornadoTubes(device.get(), scene->_lines, params);
            if (tubes.entity != nullptr) {
                scene->_tubeEntity = tubes.entity;
                scene->_tubeResources = std::move(tubes.resources);
                scene->_tubeEntity->setEngine(engine);
                engine->root()->addChild(scene->_tubeEntity);
            }
        }

        if (params.buildWideLines) {
            // The wide-line shader works from world-space points and ignores the
            // renderer entity's transform, so the tube entity's placement has to be
            // baked into the points instead.
            scene->_style = params.wideLineStyle;
            scene->_style.scale = params.scale;
            scene->_style.translation = {params.posX, params.posY, params.posZ};

            scene->_wideLines = std::make_unique<WideLineSet>(engine, std::move(device));
            const size_t built = scene->_wideLines->build(scene->_lines, scene->_style);
            spdlog::info("[TornadoScene] Wide lines: {} of {} streamlines kept",
                built, scene->_lines.lines.size());
        }

        if (!scene->valid()) {
            return nullptr;
        }

        scene->setRepresentation(scene->hasTubes() && scene->hasWideLines()
            ? params.initialRepresentation
            : (scene->hasTubes() ? TornadoRepresentation::Tubes : TornadoRepresentation::WideLines));

        return scene;
    }
}
