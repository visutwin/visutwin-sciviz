//
// A traced line set, drawn either way, with the switch between them.
//
// Everything downstream of tracing is the same whatever field produced the
// lines, so it lives here and the field-specific scenes (tornado, Navier-Stokes
// core) supply only the lines.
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
// Usage:
//   auto scene = vis::buildStreamlineScene(engine.get(), device, lines, params);
//   scene->setRepresentation(vis::LineRepresentation::WideLines);
//   ... every frame:  scene->update();
//

#pragma once

#include <algorithm>
#include <memory>
#include <utility>

#include <spdlog/spdlog.h>

#include "tubeMeshBridge.h"
#include "wideLineBridge.h"
#include "../generators/tubeMeshGenerator.h"
#include "../types/lineSet3d.h"

#include "framework/engine.h"
#include "framework/entity.h"
#include "framework/components/render/renderComponent.h"

namespace vis
{
    /// How a traced line set is drawn.
    enum class LineRepresentation { Tubes, WideLines };

    /// Everything about turning traced lines into something on screen.
    struct StreamlineSceneParams
    {
        // Tube mesh
        TubeMeshParams tubeParams{
            .radius = 0.008f,
            .segments = 6,
            .capEnds = false,
            .colorFn = &heatTransferFunction,
            .speedMin = 0.0f,
            .speedMax = 1.0f
        };

        // Material for the tubes
        TubeMaterialParams materialParams{
            .baseColor = visutwin::canvas::Color(1.0f, 1.0f, 1.0f, 1.0f),
            .metalness = 0.1f,
            .gloss = 0.65f,
            .twoSidedLighting = false
        };

        /// Which representations to build. Building both costs one extra upload
        /// and lets setRepresentation swap them without retracing the field.
        bool buildTubes = true;
        bool buildWideLines = false;

        /// Shown first when both are built.
        LineRepresentation initialRepresentation = LineRepresentation::Tubes;

        /// Wide-line appearance. Its placement fields are overwritten from the
        /// entity transform below, so the two representations land in the same
        /// place; everything else is yours.
        WideLineStyle wideLineStyle{
            .minWidth = 1.2f,
            .maxWidth = 4.5f,
            .pointStride = 3,
            .colorMap = lineColorMaps::speedRamp(),
            .scalar = lineScalars::speed()
        };

        // Entity transform
        float posX = 0.0f, posY = 0.0f, posZ = 0.0f;
        float scale = 10.0f;
    };

    /// A tube entity plus the GPU resources behind it. The RenderComponent holds
    /// only raw pointers into `resources`, so the two have to live together.
    struct StreamlineTubes
    {
        visutwin::canvas::Entity* entity = nullptr;
        TubeMeshBridgeResult resources{};
    };

    /// Sweep the lines into a tube mesh. Pure CPU, so this is the half that can
    /// run somewhere other than the thread owning the graphics device.
    inline TubeMesh generateStreamlineTubeMesh(const LineSet3D& lines,
                                               const StreamlineSceneParams& params)
    {
        if (lines.empty()) {
            return {};
        }

        TubeMeshParams tubeParams = params.tubeParams;
        tubeParams.speedMax = std::max(lines.maxSpeed(), 0.001f);

        TubeMeshGenerator tubeGen;
        TubeMesh mesh = tubeGen.generate(lines, tubeParams);

        spdlog::debug("[StreamlineScene] Tube mesh: {} vertices, {} triangles",
            mesh.vertexCount(), mesh.triangleCount());
        return mesh;
    }

    /// Upload an already swept tube mesh and wrap it in an unparented entity.
    /// This is the half that has to run on the graphics thread.
    inline StreamlineTubes uploadStreamlineTubes(visutwin::canvas::GraphicsDevice* device,
                                                 const TubeMesh& tubeMesh,
                                                 const StreamlineSceneParams& params)
    {
        using namespace visutwin::canvas;

        if (!device) {
            return {};
        }
        if (tubeMesh.empty()) {
            spdlog::warn("[StreamlineScene] Empty tube mesh");
            return {};
        }

        auto bridgeResult = createEngineMesh(device, tubeMesh, params.materialParams);
        if (!bridgeResult.mesh) {
            spdlog::error("[StreamlineScene] Bridge failed to create engine mesh");
            return {};
        }

        auto* entity = new Entity();

        auto renderComponent = std::make_unique<RenderComponent>(nullptr, entity);
        auto* renderComponentRaw = renderComponent.get();

        auto meshInstance = std::make_unique<MeshInstance>(
            bridgeResult.mesh.get(),
            bridgeResult.material.get(),
            entity
        );
        meshInstance->setCastShadows(true);
        renderComponentRaw->addMeshInstance(std::move(meshInstance));
        entity->addComponentInstance(std::move(renderComponent), componentTypeID<RenderComponent>());

        entity->setLocalPosition(params.posX, params.posY, params.posZ);
        entity->setLocalScale(params.scale, params.scale, params.scale);

        return {entity, std::move(bridgeResult)};
    }

    /// Sweep and upload in one go, on the graphics thread.
    inline StreamlineTubes createStreamlineTubes(visutwin::canvas::GraphicsDevice* device,
                                                 const LineSet3D& lines,
                                                 const StreamlineSceneParams& params)
    {
        if (!device || lines.empty()) {
            return {};
        }
        return uploadStreamlineTubes(device, generateStreamlineTubeMesh(lines, params), params);
    }

    class StreamlineScene;

    inline std::unique_ptr<StreamlineScene> buildStreamlineScene(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        LineSet3D lines,
        TubeMesh tubeMesh,
        const StreamlineSceneParams& params);

    /**
     * Both representations of one traced line set, with the lines that produced
     * them.
     *
     * Whichever representations were asked for are attached to the engine root on
     * construction and detached on destruction, so this object is the lifetime of
     * the visualization: keep it alive for as long as it should be on screen.
     */
    class StreamlineScene
    {
    public:
        StreamlineScene() = default;
        StreamlineScene(const StreamlineScene&) = delete;
        StreamlineScene& operator=(const StreamlineScene&) = delete;

        ~StreamlineScene()
        {
            if (_tubeEntity != nullptr && _tubeEntity->parent() != nullptr) {
                const auto owned = _tubeEntity->parent()->removeChild(_tubeEntity);
            }
        }

        [[nodiscard]] bool valid() const { return _tubeEntity != nullptr || _wideLines != nullptr; }
        [[nodiscard]] bool hasTubes() const { return _tubeEntity != nullptr; }
        [[nodiscard]] bool hasWideLines() const { return _wideLines != nullptr; }

        /// The lines both representations were built from, in field coordinates.
        [[nodiscard]] const LineSet3D& lines() const { return _lines; }

        [[nodiscard]] visutwin::canvas::Entity* tubeEntity() const { return _tubeEntity; }

        /// The tube material, for a caller that has to reach past the standard
        /// parameters — a shader chunk override, or a uniform driven per frame.
        /// Null when tubes were not built.
        [[nodiscard]] visutwin::canvas::StandardMaterial* tubeMaterial() const
        {
            return _tubeResources.material.get();
        }
        [[nodiscard]] WideLineSet* wideLines() const { return _wideLines.get(); }

        [[nodiscard]] LineRepresentation representation() const { return _representation; }

        /// Show one representation and hide the other. Asking for one that was not
        /// built leaves the scene as it is and says so.
        void setRepresentation(const LineRepresentation representation)
        {
            const bool wantTubes = representation == LineRepresentation::Tubes;
            if ((wantTubes && !hasTubes()) || (!wantTubes && !hasWideLines())) {
                spdlog::warn("[StreamlineScene] {} were not built; representation unchanged",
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
            setRepresentation(_representation == LineRepresentation::Tubes
                ? LineRepresentation::WideLines
                : LineRepresentation::Tubes);
        }

        /// Rebuild the wide lines from a different set of points, keeping the
        /// style. For a caller whose geometry moves without being retraced: the
        /// tubes can be deformed in their vertex stage, the wide lines cannot,
        /// because they are expanded from the points rather than swept from them.
        void rebuildWideLines(const LineSet3D& lines) const
        {
            if (_wideLines) {
                _wideLines->build(lines, _style);
            }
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
            _style = std::move(style);
            _wideLines->build(_lines, _style);
        }

        [[nodiscard]] const WideLineStyle& wideLineStyle() const { return _style; }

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
        friend std::unique_ptr<StreamlineScene> buildStreamlineScene(
            visutwin::canvas::Engine*, std::shared_ptr<visutwin::canvas::GraphicsDevice>,
            LineSet3D, TubeMesh, const StreamlineSceneParams&);

        LineSet3D _lines;
        visutwin::canvas::Entity* _tubeEntity = nullptr;
        TubeMeshBridgeResult _tubeResources;
        std::unique_ptr<WideLineSet> _wideLines;
        WideLineStyle _style;
        LineRepresentation _representation = LineRepresentation::Tubes;
    };

    /// Build whichever representations the params ask for from an already traced
    /// line set, attaching each to the engine root. Returns null when the set is
    /// empty or nothing was requested.
    ///
    /// `tubeMesh` may be a mesh already swept elsewhere — on a worker thread, say.
    /// Pass an empty one to sweep it here.
    inline std::unique_ptr<StreamlineScene> buildStreamlineScene(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        LineSet3D lines,
        TubeMesh tubeMesh,
        const StreamlineSceneParams& params)
    {
        if (engine == nullptr || device == nullptr) {
            spdlog::error("[StreamlineScene] No engine or graphics device");
            return nullptr;
        }
        if (!params.buildTubes && !params.buildWideLines) {
            spdlog::error("[StreamlineScene] No representation requested");
            return nullptr;
        }
        if (lines.empty()) {
            spdlog::warn("[StreamlineScene] No lines to draw");
            return nullptr;
        }

        auto scene = std::unique_ptr<StreamlineScene>(new StreamlineScene());
        scene->_lines = std::move(lines);

        if (params.buildTubes) {
            if (tubeMesh.empty()) {
                tubeMesh = generateStreamlineTubeMesh(scene->_lines, params);
            }
            auto tubes = uploadStreamlineTubes(device.get(), tubeMesh, params);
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
            spdlog::debug("[StreamlineScene] Wide lines: {} of {} lines kept",
                built, scene->_lines.lines.size());
        }

        if (!scene->valid()) {
            return nullptr;
        }

        scene->setRepresentation(scene->hasTubes() && scene->hasWideLines()
            ? params.initialRepresentation
            : (scene->hasTubes() ? LineRepresentation::Tubes : LineRepresentation::WideLines));

        return scene;
    }
}
