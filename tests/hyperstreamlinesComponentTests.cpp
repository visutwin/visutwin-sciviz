// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// The hyperstreamlines component on a real engine with the engine's null graphics device, reached by
// name through the property table as the C API and Julia reach it. What it must and must not
// redo: a change to the field, the seeds or the tracing retraces; the radius and the colours
// rebuild the tubes from the lines already traced; gloss and a frame with nothing changed cost
// neither.
//
// The field is a uniform tensor with eigenvalues 3, 2 and 1 along x, y and z over [-1, 1]^3: the
// major hyperstreamline through a seed is the line along x through it, from face to face, and
// its tube an ellipse twice as wide in y as in z.

#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "framework/appOptions.h"
#include "framework/components/componentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/components/render/renderComponentSystem.h"
#include "framework/components/script/scriptComponent.h"
#include "framework/components/script/scriptComponentSystem.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "framework/properties/propertyTable.h"
#include "platform/graphics/null/nullGraphicsDevice.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"

#include "support/check.h"
#include "viz/components/colorLegend.h"
#include "viz/components/hyperstreamlines.h"
#include "viz/components/vizTypes.h"

using namespace visutwin::canvas;
using namespace vis;
using namespace vis::test;

namespace
{
    constexpr float frame = 1.0f / 60.0f;

    std::shared_ptr<Engine> makeEngine()
    {
        auto engine = std::make_shared<Engine>(nullptr);
        AppOptions options;
        options.graphicsDevice = std::make_shared<NullGraphicsDevice>(64, 64);
        options.registerComponentSystem<RenderComponentSystem>();
        options.registerComponentSystem<ScriptComponentSystem>();
        engine->init(options);
        return engine;
    }

    Entity* addEntity(Engine& engine, const std::string& name)
    {
        auto* e = new Entity();
        e->setEngine(&engine);
        e->setName(name);
        engine.root()->addChild(std::unique_ptr<GraphNode>(e));
        return e;
    }

    std::shared_ptr<TensorField3D> uniformField(const uint64_t version)
    {
        auto f = std::make_shared<TensorField3D>();
        f->dims = {9, 9, 9};
        f->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        f->values.assign(9 * 9 * 9, Vec6f{3.0f, 2.0f, 1.0f, 0.0f, 0.0f, 0.0f});
        f->version = version;
        return f;
    }

    bool write(Entity& e, const std::string& name, const PropertyValue& value)
    {
        return PropertyRegistry::instance().set(e, name, value) == PropertyStatus::Ok;
    }

    template <class T>
    T read(Entity& e, const std::string& name)
    {
        PropertyValue value;
        if (PropertyRegistry::instance().get(e, name, value) != PropertyStatus::Ok || !std::holds_alternative<T>(value)) {
            return T{};
        }
        return std::get<T>(value);
    }

    const Mesh* drawnMesh(Entity& e)
    {
        auto* render = e.findComponent<RenderComponent>();
        return render && render->meshInstances().size() == 1 ? render->meshInstances()[0]->mesh() : nullptr;
    }
}

int main()
{
    std::cout << std::unitbuf;
    auto& registry = PropertyRegistry::instance();

    std::cout << "the type\n";
    registerVizTypes();
    const TypeDesc* type = registry.type("hyperstreamlines");
    if (!check(type != nullptr && type->isComponent(), "registerVizTypes adds the \"hyperstreamlines\" component type")) {
        return finish("hyperstreamlines-component");
    }
    check(type->property("along") && type->property("seedCount") && type->property("radius") && type->property("transferFunction") &&
              type->property("lineCount") && type->property("lineCount")->readOnly() && type->property("valueMax")->readOnly(),
        "with its properties, what it traced read-only");

    auto engine = makeEngine();
    engine->start();

    std::cout << "\ntracing\n";
    Entity* e = addEntity(*engine, "Stress");
    check(type->addTo(*e), "the table's addTo gives the entity hyperstreamlines");
    auto* lines = dynamic_cast<HyperStreamlines*>(e->script() ? e->script()->get("hyperstreamlines") : nullptr);
    if (!check(lines != nullptr, "a script on its script component")) {
        engine->destroy();
        return finish("hyperstreamlines-component");
    }
    engine->update(frame);
    check(lines->lineCount() == 0 && lines->traceCount() == 0 && drawnMesh(*e) == nullptr && !lines->colorScale().valid,
        "with no field it traces and draws nothing");

    lines->setField(uniformField(1));
    lines->setSeeds({{0.0f, 0.25f, -0.5f}});
    check(write(*e, "hyperstreamlines.stepSize", 0.01f) && write(*e, "hyperstreamlines.radius", 0.05f), "its step and radius are set by name");
    engine->update(frame);
    check(lines->traceCount() == 1 && read<int>(*e, "hyperstreamlines.lineCount") == 1 && e->findComponent<RenderComponent>() &&
              lines->ownsRenderComponent(),
        "a field and a seed: one line, drawn through a render component it added");
    {
        const Mesh* mesh = drawnMesh(*e);
        const auto box = mesh ? mesh->aabb() : BoundingBox{};
        const auto c = box.center();
        const auto h = box.halfExtents();
        // The radius is a fraction of the longest side, 2: the largest cross eigenvalue (2, in
        // y) gets 0.1, the other (1, in z) half of that.
        check(mesh && near(c.getY(), 0.25f, 1e-3f) && near(c.getZ(), -0.5f, 1e-3f) && near(h.getX(), 1.0f, 0.03f) &&
                  near(h.getY(), 0.1f, 1e-3f) && near(h.getZ(), 0.05f, 1e-3f),
            "the tube runs along x through the seed, from face to face, an ellipse 2 : 1 across");
    }
    check(near(read<float>(*e, "hyperstreamlines.valueMin"), 3.0f, 1e-4f) && near(read<float>(*e, "hyperstreamlines.valueMax"), 3.0f, 1e-4f) &&
              read<int>(*e, "hyperstreamlines.triangleCount") > 100 && read<int>(*e, "hyperstreamlines.vertexCount") > 100,
        "it reports the eigenvalue followed and what it built");

    std::cout << "\nwhat is redone\n";
    const uint64_t traces = lines->traceCount(), builds = lines->buildCount();
    engine->update(frame);
    engine->update(frame);
    check(lines->traceCount() == traces && lines->buildCount() == builds, "frames with nothing changed redo nothing");
    check(write(*e, "hyperstreamlines.gloss", 0.8f), "gloss is set by name");
    engine->update(frame);
    check(lines->traceCount() == traces && lines->buildCount() == builds && near(lines->gloss(), 0.8f, 1e-6f), "and costs neither");
    check(write(*e, "hyperstreamlines.radius", 0.1f), "a new radius");
    engine->update(frame);
    {
        const Mesh* mesh = drawnMesh(*e);
        check(lines->traceCount() == traces && lines->buildCount() == builds + 1 && mesh && near(mesh->aabb().halfExtents().getY(), 0.2f, 1e-3f),
            "rebuilds the tubes from the lines already traced");
    }
    check(write(*e, "hyperstreamlines.exponent", 0.5f), "an exponent");
    engine->update(frame);
    {
        const Mesh* mesh = drawnMesh(*e);
        const auto h = mesh ? mesh->aabb().halfExtents() : Vector3(0.0f, 0.0f, 0.0f);
        // The eigenvalue 2 still gets the radius, 0.2; the eigenvalue 1 its share's square root.
        check(lines->traceCount() == traces && lines->buildCount() == builds + 2 && mesh && near(h.getY(), 0.2f, 1e-3f) &&
                  near(h.getZ(), 0.2f * std::sqrt(0.5f), 1e-3f),
            "rebuilds them too, their widths by the eigenvalues' square roots");
        // The colour scale is bunched the same way: at a quarter of the way across the values
        // it shows the colour the plain one has halfway.
        const ColorScale bunched = lines->colorScale();
        check(write(*e, "hyperstreamlines.exponent", 7.0f) && near(lines->exponent(), 1.0f, 1e-6f), "and is held to 1 at most");
        const ColorScale plain = lines->colorScale();
        bool same = bunched.valid && plain.valid;
        for (const float p : {0.0f, 0.04f, 0.25f, 0.64f, 1.0f}) {
            const Vec4f a = bunched.colors.sample(p), b = plain.colors.sample(std::sqrt(p));
            same = same && near(a[0], b[0], 0.01f) && near(a[1], b[1], 0.01f) && near(a[2], b[2], 0.01f);
        }
        check(same && bunched.min == plain.min && bunched.max == plain.max,
            "the colour scale a legend shows is bunched as the tubes' colours are, over the same values");
        engine->update(frame);
    }
    const TypeDesc* described = registry.type("hyperstreamlines");
    PropertyValue minor;
    check(described->property("along") && parsePropertyValue(*described->property("along"), "minor", minor) &&
              write(*e, "hyperstreamlines.along", minor),
        "the eigenvector followed is set by its name");
    engine->update(frame);
    {
        const Mesh* mesh = drawnMesh(*e);
        const auto h = mesh ? mesh->aabb().halfExtents() : Vector3(0.0f, 0.0f, 0.0f);
        // Along z now; across it the eigenvalues 3 (x) and 2 (y): 0.2 and two thirds of it.
        check(lines->traceCount() == traces + 1 && mesh && near(h.getZ(), 1.0f, 0.03f) && near(h.getX(), 0.2f, 1e-3f) &&
                  near(h.getY(), 0.2f * 2.0f / 3.0f, 1e-3f) && near(lines->valueMax(), 1.0f, 1e-4f),
            "which retraces: the minor line runs along z, as wide across as the other two eigenvalues");
    }
    lines->setField(uniformField(1));
    engine->update(frame);
    check(lines->traceCount() == traces + 2, "another field retraces");
    lines->setSeeds({});
    check(write(*e, "hyperstreamlines.seedCount", 6), "no seeds given, and a seed count");
    engine->update(frame);
    check(lines->traceCount() == traces + 3 && lines->lineCount() == 6, "the seed box is used: a line for each of its seeds");

    std::cout << "\nthe colours\n";
    {
        const ColorScale scale = lines->colorScale();
        check(scale.valid && near(scale.min, 1.0f, 1e-4f) && near(scale.max, 1.0f, 1e-4f) && scale.quantity == "minor eigenvalue",
            "its colour scale is the eigenvalue followed, named");
        // A colour legend given this entity as its source draws that scale; it keeps redrawing
        // through updates without trouble.
        const TypeDesc* legendType = registry.type("colorLegend");
        Entity* bar = addEntity(*engine, "Legend");
        check(legendType && legendType->addTo(*bar), "a colour legend");
        if (auto* legend = dynamic_cast<ColorLegend*>(bar->script() ? bar->script()->get("colorLegend") : nullptr)) {
            legend->setSource(e->id());
            engine->update(frame);
            engine->update(frame);
            check(legend->source() == e->id(), "takes the hyperstreamlines as its source");
        }
    }

    std::cout << "\nremoved\n";
    lines->setField(nullptr);
    engine->update(frame);
    check(lines->lineCount() == 0 && drawnMesh(*e) == nullptr, "with its field taken away it draws nothing");
    check(type->removeFrom(*e), "the table's removeFrom removes it");

    engine->destroy();
    return finish("hyperstreamlines-component");
}
