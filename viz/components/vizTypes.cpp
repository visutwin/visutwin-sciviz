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

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        Isosurface* isosurfaceOf(Entity& entity)
        {
            auto* scripts = entity.script();
            return scripts ? dynamic_cast<Isosurface*>(scripts->get(Isosurface::scriptName())) : nullptr;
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
            type.component(
                [](Entity& entity) {
                    if (isosurfaceOf(entity)) {
                        return true;
                    }
                    // The script's factory goes into this engine's own registry, not canvas's
                    // process-wide ScriptFactories: that one is a static in an inline function,
                    // so an extension library that hides its inline symbols (as a C library
                    // over the shared engine does) would fill a copy the engine never reads.
                    Engine* engine = entity.findEngine();
                    if (!engine || !engine->scripts()) {
                        return false;
                    }
                    if (!engine->scripts()->has(Isosurface::scriptName())) {
                        engine->scripts()->registerType<Isosurface>();
                    }
                    if (!entity.script() && !entity.addComponent<ScriptComponent>()) {
                        return false;
                    }
                    return entity.script()->create<Isosurface>() != nullptr;
                },
                [](Entity& entity) {
                    const Isosurface* isosurface = isosurfaceOf(entity);
                    if (!isosurface) {
                        return false;
                    }
                    const bool ownsRender = isosurface->ownsRenderComponent();
                    if (!entity.removeComponent<ScriptComponent>()) {
                        return false;
                    }
                    // Its surface goes with it: the whole render component when it added it,
                    // otherwise just what it put there.
                    if (ownsRender) {
                        entity.removeComponent<RenderComponent>();
                    } else if (auto* render = entity.findComponent<RenderComponent>()) {
                        render->clearMeshInstances();
                    }
                    return true;
                });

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

    void registerVizTypes()
    {
        static std::once_flag once;
        std::call_once(once, [] {
            auto& registry = PropertyRegistry::instance();
            if (!registry.type("isosurface")) {
                registerIsosurface(registry);
            }
        });
    }
}
