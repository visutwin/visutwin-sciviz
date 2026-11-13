// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
#include "vizTypes.h"

#include <mutex>

#include "framework/components/componentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/components/script/scriptComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "framework/properties/propertyTable.h"
#include "framework/script/scriptRegistry.h"

#include "isosurface.h"
#include "streamlines.h"
#include "volumeRender.h"
#include "../data/transferFunctionPresets.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        /// The viz script of type S on the entity, or null.
        template <class S>
        S* scriptOf(Entity& entity)
        {
            auto* scripts = entity.script();
            return scripts ? dynamic_cast<S*>(scripts->get(S::scriptName())) : nullptr;
        }

        Isosurface* isosurfaceOf(Entity& entity) { return scriptOf<Isosurface>(entity); }

        /// Gives the entity the script S, as a component by name.
        template <class S>
        bool addScript(Entity& entity)
        {
            if (scriptOf<S>(entity)) {
                return true;
            }
            // The script's factory goes into this engine's own registry, not canvas's
            // process-wide ScriptFactories: that one is a static in an inline function, so an
            // extension library that hides its inline symbols (as a C library over the shared
            // engine does) would fill a copy the engine never reads.
            Engine* engine = entity.findEngine();
            if (!engine || !engine->scripts()) {
                return false;
            }
            if (!engine->scripts()->has(S::scriptName())) {
                engine->scripts()->registerType<S>();
            }
            if (!entity.script() && !entity.addComponent<ScriptComponent>()) {
                return false;
            }
            return entity.script()->create<S>() != nullptr;
        }

        /// Removes the script S: its script component, and the render component when it added
        /// it (otherwise just what it drew there).
        template <class S>
        bool removeScript(Entity& entity)
        {
            const S* script = scriptOf<S>(entity);
            if (!script) {
                return false;
            }
            const bool ownsRender = script->ownsRenderComponent();
            if (!entity.removeComponent<ScriptComponent>()) {
                return false;
            }
            if (ownsRender) {
                entity.removeComponent<RenderComponent>();
            } else if (auto* render = entity.findComponent<RenderComponent>()) {
                render->clearMeshInstances();
            }
            return true;
        }

        void registerIsosurface(PropertyRegistry& registry)
        {
            auto type = registry.registerType<Isosurface>("isosurface",
                "The surface where a scalar volume crosses the isovalue, drawn by the entity's render "
                "component (added when the entity has none). A script on the entity's script "
                "component; removing it removes that component, and the render component if it "
                "added it. The volume is set from C++ (Isosurface::setVolume) or uploaded through "
                "the C API.",
                [](Entity& entity) { return isosurfaceOf(entity); });
            type.component(addScript<Isosurface>, removeScript<Isosurface>);

            type.property("enabled", [](const Isosurface& s) { return s.enabled(); },
                    [](Isosurface& s, const bool value) { s.setEnabled(value); })
                .property("isovalue", &Isosurface::isovalue, &Isosurface::setIsovalue)
                    .describe("The value the surface is drawn at, in the volume's units "
                              "(valueMin to valueMax).")
                .property("algorithm", &Isosurface::algorithm, &Isosurface::setAlgorithm)
                    .options({{static_cast<int>(Isosurface::Algorithm::MarchingCubes), "marchingCubes"},
                        {static_cast<int>(Isosurface::Algorithm::FlyingEdges), "flyingEdges"}})
                    .describe("How the surface is extracted; flying edges is faster on large volumes.")
                .property("flipNormals", &Isosurface::flipNormals, &Isosurface::setFlipNormals)
                    .describe("The surface faces toward higher values instead of lower ones (by "
                              "default it faces out of where the field is high, as for a density).")
                .property("clipMin", &Isosurface::clipMin, &Isosurface::setClipMin)
                    .describe("The kept part's low corner, as fractions (0 to 1) of the volume's box.")
                .property("clipMax", &Isosurface::clipMax, &Isosurface::setClipMax)
                    .describe("Its high corner: triangles outside the two are dropped.")
                .property("color", &Isosurface::color, &Isosurface::setColor)
                    .describe("The surface colour (sRGB).")
                .property("opacity", &Isosurface::opacity, &Isosurface::setOpacity)
                    .range(0.0f, 1.0f, 0.01f)
                    .describe("Below 1 the surface blends over what is behind it.")
                .property("gloss", &Isosurface::gloss, &Isosurface::setGloss)
                    .range(0.0f, 1.0f, 0.01f)
                .property("metalness", &Isosurface::metalness, &Isosurface::setMetalness)
                    .range(0.0f, 1.0f, 0.01f)
                .property("twoSided", &Isosurface::twoSided, &Isosurface::setTwoSided)
                    .describe("Draw and light both faces; off, back faces are culled.")
                .property("valueMin", &Isosurface::valueMin)
                    .describe("The volume's smallest value.")
                .property("valueMax", &Isosurface::valueMax)
                    .describe("The volume's largest value.")
                .property("vertexCount", &Isosurface::vertexCount)
                    .describe("Vertices in the extracted surface.")
                .property("triangleCount", &Isosurface::triangleCount)
                    .describe("Triangles in the extracted surface.");
        }
    }

    namespace
    {
        /// A transfer-function preset by its index in presets::names().
        enum class PresetIndex : int {};

        void registerVolumeRender(PropertyRegistry& registry)
        {
            auto type = registry.registerType<VolumeRender>("volumeRender",
                "Direct volume rendering of a scalar volume: every view ray marched through the volume's "
                "box in the entity's space, its samples coloured by a transfer function and composited, "
                "stopping at the scene's depth. Drawn by the entity's render component (added when it has "
                "none); a script on its script component, removed as the isosurface is.",
                [](Entity& entity) { return scriptOf<VolumeRender>(entity); });
            type.component(addScript<VolumeRender>, removeScript<VolumeRender>);
            std::vector<EnumOption> transfer;
            const auto names = presets::names();
            for (size_t i = 0; i < names.size(); ++i) {
                transfer.push_back({static_cast<int>(i), names[i]});
            }
            type.property("enabled", [](const VolumeRender& s) { return s.enabled(); },
                    [](VolumeRender& s, const bool value) { s.setEnabled(value); })
                // Through an enum type: the table makes an Enum property (named options) of a getter
                // returning one, an Int property of an int getter.
                .property("transferFunction", [](const VolumeRender& r) { return PresetIndex(r.transferFunction()); },
                    [](VolumeRender& r, const PresetIndex value) { r.setTransferFunction(static_cast<int>(value)); })
                    .options(transfer)
                    .describe("The colours values map to, over the value window.")
                .property("density", &VolumeRender::density, &VolumeRender::setDensity)
                    .range(0.0f, 50.0f, 0.1f)
                    .describe("Opacity per unit of distance at the top of the window.")
                .property("threshold", &VolumeRender::threshold, &VolumeRender::setThreshold)
                    .range(0.0f, 0.99f, 0.01f)
                    .describe("Values below this fraction of the window are transparent.")
                .property("brightness", &VolumeRender::brightness, &VolumeRender::setBrightness)
                    .range(0.0f, 8.0f, 0.05f)
                .property("steps", &VolumeRender::steps, &VolumeRender::setSteps)
                    .range(8.0f, 2048.0f, 8.0f)
                    .describe("Samples along each ray through the box.")
                .property("autoWindow", &VolumeRender::autoWindow, &VolumeRender::setAutoWindow)
                    .describe("The value window is the volume's range; off, windowMin and windowMax hold.")
                .property("windowMin", &VolumeRender::windowMin, &VolumeRender::setWindowMin)
                    .describe("The value mapped to the transfer function's start (sets autoWindow off).")
                .property("windowMax", &VolumeRender::windowMax, &VolumeRender::setWindowMax)
                    .describe("The value mapped to its end (sets autoWindow off).")
                .property("clipMin", &VolumeRender::clipMin, &VolumeRender::setClipMin)
                    .describe("The drawn part's low corner, as fractions (0 to 1) of the volume's box.")
                .property("clipMax", &VolumeRender::clipMax, &VolumeRender::setClipMax)
                    .describe("Its high corner: rays march only between the two.")
                .property("camera", &VolumeRender::camera, &VolumeRender::setCamera)
                    .describe("The camera it renders for; none for the scene's first camera.")
                .property("valueMin", &VolumeRender::valueMin)
                    .describe("The volume's smallest value.")
                .property("valueMax", &VolumeRender::valueMax)
                    .describe("The volume's largest value.");
        }
    }

    namespace
    {
        void registerStreamlines(PropertyRegistry& registry)
        {
            auto type = registry.registerType<Streamlines>("streamlines",
                "Streamlines of a vector field: from seeds spread through a box (or given), the lines a "
                "massless particle follows, drawn as tubes coloured by the field's speed. Drawn by the "
                "entity's render component (added when it has none); a script on its script component, "
                "removed as the isosurface is. The field is set from C++ (Streamlines::setField) or "
                "uploaded through the C API.",
                [](Entity& entity) { return scriptOf<Streamlines>(entity); });
            type.component(addScript<Streamlines>, removeScript<Streamlines>);
            std::vector<EnumOption> transfer;
            const auto names = presets::names();
            for (size_t i = 0; i < names.size(); ++i) {
                transfer.push_back({static_cast<int>(i), names[i]});
            }
            type.property("enabled", [](const Streamlines& s) { return s.enabled(); },
                    [](Streamlines& s, const bool value) { s.setEnabled(value); })
                .property("seedCount", &Streamlines::seedCount, &Streamlines::setSeedCount)
                    .range(1.0f, 4096.0f, 1.0f)
                    .describe("Seeds spread evenly through the seed box (ignored while seeds are given).")
                .property("seedMin", &Streamlines::seedMin, &Streamlines::setSeedMin)
                    .describe("The seed box's low corner, as fractions (0 to 1) of the field's box.")
                .property("seedMax", &Streamlines::seedMax, &Streamlines::setSeedMax)
                    .describe("Its high corner; equal to seedMin on an axis, the seeds lie in a plane.")
                .property("direction", &Streamlines::direction, &Streamlines::setDirection)
                    .options({{static_cast<int>(Streamlines::Direction::Forward), "forward"},
                        {static_cast<int>(Streamlines::Direction::Backward), "backward"},
                        {static_cast<int>(Streamlines::Direction::Both), "both"}})
                    .describe("Traced along the flow, against it, or both ways from each seed.")
                .property("stepSize", &Streamlines::stepSize, &Streamlines::setStepSize)
                    .range(0.0005f, 0.05f, 0.0005f)
                    .describe("One step's length, as a fraction of the field's longest side.")
                .property("maxSteps", &Streamlines::maxSteps, &Streamlines::setMaxSteps)
                    .range(10.0f, 10000.0f, 10.0f)
                    .describe("Steps each way, at most; a line also ends where it leaves the box or "
                              "the field vanishes.")
                .property("radius", &Streamlines::radius, &Streamlines::setRadius)
                    .range(0.0f, 0.05f, 0.0005f)
                    .describe("The tubes' radius, as a fraction of the field's longest side.")
                .property("colorBy", &Streamlines::colorBy, &Streamlines::setColorBy)
                    .options({{static_cast<int>(Streamlines::ColorBy::Speed), "speed"},
                        {static_cast<int>(Streamlines::ColorBy::Solid), "solid"}})
                    .describe("Speed through the transfer function, or one colour.")
                .property("transferFunction", [](const Streamlines& s) { return PresetIndex(s.transferFunction()); },
                    [](Streamlines& s, const PresetIndex value) { s.setTransferFunction(static_cast<int>(value)); })
                    .options(transfer)
                    .describe("The colours speeds map to, over the speed window.")
                .property("color", &Streamlines::color, &Streamlines::setColor)
                    .describe("Every line's colour when colorBy is solid (sRGB).")
                .property("autoRange", &Streamlines::autoRange, &Streamlines::setAutoRange)
                    .describe("The speed window is the traced lines' range; off, speedMin and speedMax hold.")
                .property("speedMin", &Streamlines::speedMin, &Streamlines::setSpeedMin)
                    .describe("The speed mapped to the transfer function's start (sets autoRange off).")
                .property("speedMax", &Streamlines::speedMax, &Streamlines::setSpeedMax)
                    .describe("The speed mapped to its end (sets autoRange off).")
                .property("gloss", &Streamlines::gloss, &Streamlines::setGloss)
                    .range(0.0f, 1.0f, 0.01f)
                .property("lineCount", &Streamlines::lineCount)
                    .describe("Lines traced (seeds outside the box, or where the field vanishes, give none).")
                .property("vertexCount", &Streamlines::vertexCount)
                    .describe("Points along all the lines.")
                .property("lineSpeedMin", &Streamlines::lineSpeedMin)
                    .describe("The lowest speed along the lines.")
                .property("lineSpeedMax", &Streamlines::lineSpeedMax)
                    .describe("The highest speed along the lines.");
        }
    }

    void registerVizTypes()
    {
        static std::once_flag once;
        std::call_once(once, [] {
            auto& registry = PropertyRegistry::instance();
            if (!registry.type("isosurface")) {
                registerIsosurface(registry);
            }
            if (!registry.type("volumeRender")) {
                registerVolumeRender(registry);
            }
            if (!registry.type("streamlines")) {
                registerStreamlines(registry);
            }
        });
    }
}
