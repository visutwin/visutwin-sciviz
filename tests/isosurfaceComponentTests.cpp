// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The isosurface component on a real engine with the engine's null graphics device (no window,
// no GPU), reached only by name through the engine's property table, as the C API and the
// Julia package reach it.
//
// The volume is the distance from the origin over [-1, 1]^3, so the surface at isovalue r is
// the sphere of radius r and its bounding box has half-extents r: what was extracted can be
// checked without reading the mesh back. The component must re-extract when something that
// shapes the surface changes (the isovalue, the algorithm, a touched volume) and only then:
// a change of colour or a frame with nothing changed costs no extraction.

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <variant>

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
#include "scene/materials/standardMaterial.h"
#include "scene/meshInstance.h"
#include "platform/graphics/vertexBuffer.h"

#include "support/check.h"
#include "viz/components/isosurface.h"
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

    /// |p| on a 33^3 grid over [-1, 1]^3.
    std::shared_ptr<Volume3D> distanceVolume()
    {
        auto v = std::make_shared<Volume3D>();
        v->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        v->resize({33, 33, 33});
        for (int z = 0; z < 33; ++z) {
            for (int y = 0; y < 33; ++y) {
                for (int x = 0; x < 33; ++x) {
                    const float px = -1.0f + x / 16.0f, py = -1.0f + y / 16.0f, pz = -1.0f + z / 16.0f;
                    v->at(x, y, z) = std::sqrt(px * px + py * py + pz * pz);
                }
            }
        }
        v->touch();
        return v;
    }

    /// The mesh the entity's render component draws, or null.
    const Mesh* drawnMesh(Entity& e)
    {
        auto* render = e.findComponent<RenderComponent>();
        if (!render || render->meshInstances().size() != 1) {
            return nullptr;
        }
        return render->meshInstances()[0]->mesh();
    }

    /// The drawn surface is the sphere of radius r: its box is centred and r in each half-extent
    /// (the extracted vertices lie within a few hundredths of the sphere at this resolution).
    bool isSphere(Entity& e, const float r)
    {
        const Mesh* mesh = drawnMesh(e);
        if (!mesh) {
            return false;
        }
        const auto& box = mesh->aabb();
        const auto c = box.center();
        const auto h = box.halfExtents();
        return near(c.getX(), 0.0f, 0.02f) && near(c.getY(), 0.0f, 0.02f) && near(c.getZ(), 0.0f, 0.02f) &&
               near(h.getX(), r, 0.02f) && near(h.getY(), r, 0.02f) && near(h.getZ(), r, 0.02f);
    }

    /// The share of the drawn surface's vertices whose normal points away from the origin (the
    /// mesh's CPU copy: 14 floats a vertex, the position first, then the normal).
    float outwardShare(Entity& e)
    {
        const Mesh* mesh = drawnMesh(e);
        const auto vb = mesh ? mesh->getVertexBuffer() : nullptr;
        if (!vb || vb->storage().empty()) {
            return -1.0f;
        }
        const auto& bytes = vb->storage();
        const size_t count = bytes.size() / (14 * sizeof(float));
        size_t outward = 0;
        for (size_t i = 0; i < count; ++i) {
            float v[6];
            std::memcpy(v, bytes.data() + i * 14 * sizeof(float), sizeof(v));
            outward += v[0] * v[3] + v[1] * v[4] + v[2] * v[5] > 0.0f ? 1 : 0;
        }
        return count ? static_cast<float>(outward) / static_cast<float>(count) : -1.0f;
    }

    /// Whether every drawn triangle faces the way its normals point: its counter-clockwise front
    /// on the side of its first vertex's normal (the index buffer's CPU copy, 32-bit indices).
    /// Triangles of no area are left out.
    bool facesAgree(Entity& e)
    {
        const Mesh* mesh = drawnMesh(e);
        const auto vb = mesh ? mesh->getVertexBuffer() : nullptr;
        const auto ib = mesh ? mesh->getIndexBuffer() : nullptr;
        if (!vb || !ib || vb->storage().empty() || ib->storage().empty()) {
            return false;
        }
        auto vertex = [&](const uint32_t i, float out[6]) {
            std::memcpy(out, vb->storage().data() + static_cast<size_t>(i) * 14 * sizeof(float), 6 * sizeof(float));
        };
        const auto& bytes = ib->storage();
        const size_t triangles = bytes.size() / (3 * sizeof(uint32_t));
        for (size_t t = 0; t < triangles; ++t) {
            uint32_t idx[3];
            std::memcpy(idx, bytes.data() + t * 3 * sizeof(uint32_t), sizeof(idx));
            float a[6], b[6], c[6];
            vertex(idx[0], a);
            vertex(idx[1], b);
            vertex(idx[2], c);
            const float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
            const float e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
            const float f[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
            // Marching cubes leaves zero-area slivers where the surface passes through a sample;
            // they have no front to agree with.
            if (f[0] * f[0] + f[1] * f[1] + f[2] * f[2] < 1e-14f) {
                continue;
            }
            if (f[0] * a[3] + f[1] * a[4] + f[2] * a[5] <= 0.0f) {
                return false;
            }
        }
        return triangles > 0;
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

    bool write(Entity& e, const std::string& name, const PropertyValue& value)
    {
        return PropertyRegistry::instance().set(e, name, value) == PropertyStatus::Ok;
    }
}

int main()
{
    std::cout << std::unitbuf;
    auto& registry = PropertyRegistry::instance();

    std::cout << "the type\n";
    registerVizTypes();
    registerVizTypes();
    const TypeDesc* type = registry.type("isosurface");
    if (!check(type != nullptr, "registerVizTypes adds \"isosurface\" to the property table (twice is harmless)")) {
        return finish("isosurface-component");
    }
    check(type->isComponent(), "as a component type an entity is given by name");
    check(type->property("isovalue") && type->property("color") && type->property("algorithm") &&
              type->property("triangleCount") && type->property("triangleCount")->readOnly(),
        "with its properties, the counts read-only");

    auto engine = makeEngine();
    engine->start();

    std::cout << "\nadded by name, given a volume\n";
    Entity* e = addEntity(*engine, "Iso");
    check(type->addTo(*e), "the table's addTo gives the entity an isosurface");
    auto* iso = dynamic_cast<Isosurface*>(e->script() ? e->script()->get("isosurface") : nullptr);
    if (!check(iso != nullptr, "a script on its script component")) {
        engine->destroy();
        return finish("isosurface-component");
    }
    check(type->addTo(*e) && dynamic_cast<Isosurface*>(e->script()->get("isosurface")) == iso,
        "adding it again keeps the one it has");

    auto volume = distanceVolume();
    iso->setVolume(volume);
    check(write(*e, "isosurface.isovalue", 0.5f), "isosurface.isovalue is set by name");
    engine->update(frame);
    check(e->findComponent<RenderComponent>() != nullptr && iso->ownsRenderComponent(),
        "the first update gives the entity a render component");
    check(isSphere(*e, 0.5f), "which draws the sphere of radius 0.5");
    // The distance grows outward, so its low side is the inside.
    check(outwardShare(*e) == 0.0f, "it faces toward lower values by default: into this sphere");
    check(facesAgree(*e), "its triangles facing the way its normals point");
    check(write(*e, "isosurface.flipNormals", true), "flipNormals is set by name");
    engine->update(frame);
    check(outwardShare(*e) == 1.0f && facesAgree(*e), "and turns faces and normals together, out of it");
    write(*e, "isosurface.flipNormals", false);
    engine->update(frame);
    check(read<int>(*e, "isosurface.triangleCount") > 100 && read<int>(*e, "isosurface.vertexCount") > 50,
        "and the counts are read by name");
    check(near(read<float>(*e, "isosurface.valueMin"), 0.0f, 1e-6f) &&
              near(read<float>(*e, "isosurface.valueMax"), std::sqrt(3.0f), 1e-5f),
        "valueMin and valueMax are the volume's range (0 to sqrt 3)");

    std::cout << "\nwhat costs an extraction\n";
    const uint64_t first = iso->extractionCount();
    engine->update(frame);
    engine->update(frame);
    check(iso->extractionCount() == first, "frames with nothing changed extract nothing");

    check(write(*e, "isosurface.color", Color(0.2f, 0.4f, 0.9f, 1.0f)) &&
              write(*e, "isosurface.opacity", 0.5f) && write(*e, "isosurface.gloss", 0.3f),
        "colour, opacity and gloss are set by name");
    engine->update(frame);
    check(iso->extractionCount() == first, "and cost no extraction");
    const Color color = read<Color>(*e, "isosurface.color");
    check(near(color.r, 0.2f, 1e-6f) && near(color.g, 0.4f, 1e-6f) && near(color.b, 0.9f, 1e-6f) &&
              near(read<float>(*e, "isosurface.opacity"), 0.5f, 1e-6f),
        "they read back as set");
    {
        auto* render = e->findComponent<RenderComponent>();
        const Material* material = render && !render->meshInstances().empty()
            ? render->meshInstances()[0]->material() : nullptr;
        check(material && material->alphaMode() == AlphaMode::BLEND, "opacity below 1 blends");
        const auto* standard = dynamic_cast<const StandardMaterial*>(material);
        check(standard && standard->cullMode() == CullMode::CULLFACE_NONE && standard->twoSidedLighting(),
            "both faces are drawn and lit by default");
        write(*e, "isosurface.twoSided", false);
        check(standard && standard->cullMode() == CullMode::CULLFACE_BACK && !standard->twoSidedLighting(),
            "twoSided off culls the back faces");
        write(*e, "isosurface.twoSided", true);
    }

    check(write(*e, "isosurface.isovalue", 0.75f), "a new isovalue");
    check(iso->extractionCount() == first, "is not extracted until the update");
    engine->update(frame);
    check(iso->extractionCount() == first + 1 && isSphere(*e, 0.75f), "which extracts the sphere of radius 0.75");

    PropertyValue algorithm;
    check(registry.get(*e, "isosurface.algorithm", algorithm) == PropertyStatus::Ok &&
              std::get<int>(algorithm) == static_cast<int>(Isosurface::Algorithm::FlyingEdges),
        "flying edges by default");
    const PropertyDesc* algorithmDesc = type->property("algorithm");
    PropertyValue marchingCubes;
    check(algorithmDesc && parsePropertyValue(*algorithmDesc, "marchingCubes", marchingCubes) &&
              write(*e, "isosurface.algorithm", marchingCubes),
        "the algorithm is set by its option name");
    engine->update(frame);
    check(iso->extractionCount() == first + 2 && isSphere(*e, 0.75f), "marching cubes extracts the same sphere");
    check(outwardShare(*e) == 0.0f && facesAgree(*e), "facing the same way");

    for (int i = 0; i < 33 * 33 * 33; ++i) {
        volume->data[static_cast<size_t>(i)] *= 2.0f;   // the sphere at 0.75 now has radius 0.375
    }
    engine->update(frame);
    check(iso->extractionCount() == first + 2, "a volume changed in place but not touched is not re-extracted");
    volume->touch();
    engine->update(frame);
    check(iso->extractionCount() == first + 3 && isSphere(*e, 0.375f),
        "once touched it is, and the surface follows the data");
    check(near(read<float>(*e, "isosurface.valueMax"), 2.0f * std::sqrt(3.0f), 1e-5f), "as does the value range");

    check(write(*e, "isosurface.isovalue", 10.0f), "an isovalue outside the data");
    engine->update(frame);
    check(read<int>(*e, "isosurface.triangleCount") == 0 && drawnMesh(*e) == nullptr,
        "draws nothing, and the render component is emptied");
    write(*e, "isosurface.isovalue", 0.75f);
    engine->update(frame);
    check(isSphere(*e, 0.375f), "and comes back with an isovalue inside it");

    std::cout << "\nclipped\n";
    {
        const int whole = read<int>(*e, "isosurface.triangleCount");
        const uint64_t before = iso->extractionCount();
        check(write(*e, "isosurface.clipMin", Vector3(0.5f, 0.0f, 0.0f)), "isosurface.clipMin is set by name");
        engine->update(frame);
        const Mesh* mesh = drawnMesh(*e);
        const auto box = mesh ? mesh->aabb() : BoundingBox{};
        const float minX = box.center().getX() - box.halfExtents().getX();
        check(iso->extractionCount() == before + 1 && mesh && minX >= -1e-4f && near(box.halfExtents().getY(), 0.375f, 0.02f),
            "keeps the half of the sphere in the box's upper half in x (re-extracted)");
        const int half = read<int>(*e, "isosurface.triangleCount");
        check(half > whole / 3 && half < whole * 2 / 3, "about half its triangles");
        check(write(*e, "isosurface.clipMin", Vector3(0.0f, 0.0f, 0.0f)), "and set back");
        engine->update(frame);
        check(isSphere(*e, 0.375f) && read<int>(*e, "isosurface.triangleCount") == whole, "the whole sphere again");
    }

    std::cout << "\nfiltered\n";
    {
        const int whole = read<int>(*e, "isosurface.triangleCount");
        const uint64_t before = iso->extractionCount();
        check(write(*e, "isosurface.reduction", 0.5f), "isosurface.reduction is set by name");
        engine->update(frame);
        const int reduced = read<int>(*e, "isosurface.triangleCount");
        check(iso->extractionCount() == before + 1 && reduced <= whole * 6 / 10 && reduced >= whole * 4 / 10 &&
                  isSphere(*e, 0.375f),
            "and halves the triangles of the same sphere (re-extracted)");
        check(outwardShare(*e) == 0.0f && facesAgree(*e), "facing as before");
        check(write(*e, "isosurface.smoothing", 10) && write(*e, "isosurface.largestRegions", 1),
            "smoothing and largestRegions are set by name");
        engine->update(frame);
        check(iso->extractionCount() == before + 2 && isSphere(*e, 0.375f) && outwardShare(*e) == 0.0f && facesAgree(*e),
            "the one sphere, smoothed, is still that sphere, facing as before");
        write(*e, "isosurface.reduction", 0.0f);
        write(*e, "isosurface.smoothing", 0);
        write(*e, "isosurface.largestRegions", 0);
        engine->update(frame);
        check(read<int>(*e, "isosurface.triangleCount") == whole, "set back, the surface as extracted");
    }

    std::cout << "\ndescribed and removed\n";
    const std::string text = describeEntityProperties(*e);
    check(text.find("isosurface.isovalue = 0.75") != std::string::npos &&
              text.find("isosurface.algorithm = marchingCubes") != std::string::npos,
        "describeEntityProperties lists it like any component");

    check(type->removeFrom(*e), "the table's removeFrom removes it");
    check(!e->script() && !e->findComponent<RenderComponent>(),
        "with its script component and the render component it added");
    check(!type->removeFrom(*e), "removing it again reports there was none");

    std::cout << "\non an entity that already draws\n";
    {
        Entity* f = addEntity(*engine, "Drawn");
        f->addComponent<RenderComponent>();
        check(type->addTo(*f), "an entity with a render component of its own");
        auto* own = dynamic_cast<Isosurface*>(f->script()->get("isosurface"));
        own->setVolume(volume);
        own->setIsovalue(0.75f);
        engine->update(frame);
        check(!own->ownsRenderComponent() && isSphere(*f, 0.375f), "draws through that render component");
        check(type->removeFrom(*f) && f->findComponent<RenderComponent>() &&
                  f->findComponent<RenderComponent>()->meshInstances().empty(),
            "and on removal leaves it, emptied of the surface");
    }

    std::cout << "\nwithout a volume\n";
    {
        Entity* g = addEntity(*engine, "Empty");
        type->addTo(*g);
        engine->update(frame);
        check(!g->findComponent<RenderComponent>() && read<int>(*g, "isosurface.triangleCount") == 0,
            "an isosurface with no volume draws nothing and adds no render component");
    }

    engine->destroy();
    return finish("isosurface-component");
}
