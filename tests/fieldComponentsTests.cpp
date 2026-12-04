// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
// The slice, glyphs and unstructuredGrid components on a real engine with the engine's null graphics
// device, reached by name through the property table as the C API and Julia reach them. Each is
// given a field whose picture is known, so what it drew can be checked from the drawn mesh's box
// and from what it reports: a slice is cut to the volume's box, glyphs are as many as the stride
// leaves and as large as the scale says, an unstructured grid is narrowed by its threshold and
// its clip. And each redoes its work only when something that shapes the picture changed.

#include <cmath>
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
#include "scene/meshInstance.h"

#include "support/check.h"
#include "support/mixedGrid.h"
#include "viz/components/glyphs.h"
#include "viz/components/slice.h"
#include "viz/components/unstructuredGrid.h"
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

    /// The drawn mesh's box is centred at c with half-extents h.
    bool box(Entity& e, const Vector3& c, const Vector3& h, const float tolerance = 0.02f)
    {
        const Mesh* mesh = drawnMesh(e);
        if (!mesh) {
            return false;
        }
        const auto centre = mesh->aabb().center();
        const auto half = mesh->aabb().halfExtents();
        return near(centre.getX(), c.getX(), tolerance) && near(centre.getY(), c.getY(), tolerance) &&
               near(centre.getZ(), c.getZ(), tolerance) && near(half.getX(), h.getX(), tolerance) &&
               near(half.getY(), h.getY(), tolerance) && near(half.getZ(), h.getZ(), tolerance);
    }

    template <class S>
    S* added(Entity& e, const char* type)
    {
        const TypeDesc* desc = PropertyRegistry::instance().type(type);
        if (!desc || !desc->isComponent() || !desc->addTo(e)) {
            return nullptr;
        }
        return dynamic_cast<S*>(e.script() ? e.script()->get(type) : nullptr);
    }

    /// x over [-1, 1] x [-2, 2] x [-1, 1] on 17^3 samples.
    std::shared_ptr<Volume3D> ramp()
    {
        auto v = std::make_shared<Volume3D>();
        v->domain = {{-1.0f, -2.0f, -1.0f}, {1.0f, 2.0f, 1.0f}};
        v->resize({17, 17, 17});
        for (int z = 0; z < 17; ++z)
            for (int y = 0; y < 17; ++y)
                for (int x = 0; x < 17; ++x) v->at(x, y, z) = -1.0f + x / 8.0f;
        v->quantity = "height";
        v->unit = "m";
        v->touch();
        return v;
    }
}

int main()
{
    std::cout << std::unitbuf;
    registerVizTypes();
    auto engine = makeEngine();
    engine->start();

    std::cout << "slice\n";
    {
        Entity* e = addEntity(*engine, "Slice");
        auto* slice = added<Slice>(*e, "slice");
        if (!check(slice != nullptr, "the property table gives an entity a slice")) {
            engine->destroy();
            return finish("field-components");
        }
        engine->update(frame);
        check(slice->computeCount() == 0 && drawnMesh(*e) == nullptr && !slice->colorScale().valid, "with no volume it draws nothing");
        slice->setVolume(ramp());
        engine->update(frame);
        check(slice->computeCount() == 1 && slice->ownsRenderComponent() && box(*e, Vector3(0, 0, 0), Vector3(1, 2, 0)),
            "a volume: the plane across z through the middle, cut to the box");
        check(near(read<float>(*e, "slice.valueMin"), -1.0f, 1e-4f) && near(read<float>(*e, "slice.valueMax"), 1.0f, 1e-4f) &&
                  read<int>(*e, "slice.triangleCount") > 1000,
            "it reports the values on it");
        const ColorScale scale = slice->colorScale();
        check(scale.valid && near(scale.min, -1.0f, 1e-5f) && near(scale.max, 1.0f, 1e-5f) && scale.quantity == "height" &&
                  scale.unit == "m",
            "its colour scale is the volume's range, quantity and unit");

        check(write(*e, "slice.position", Vector3(0.75f, 0.5f, 0.5f)) && write(*e, "slice.normal", Vector3(2.0f, 0.0f, 0.0f)),
            "position and normal are set by name");
        engine->update(frame);
        check(slice->computeCount() == 2 && box(*e, Vector3(0.5f, 0, 0), Vector3(0, 2, 1)) &&
                  near(slice->valueMin(), 0.5f, 1e-4f) && near(slice->valueMax(), 0.5f, 1e-4f),
            "across x at three quarters of the box: the plane x = 0.5, where the value is 0.5");
        // Oblique: the plane x = z through the centre meets the box in a rectangle 2 sqrt 2 by 4,
        // though the sampled rectangle reaches further.
        write(*e, "slice.position", Vector3(0.5f, 0.5f, 0.5f));
        write(*e, "slice.normal", Vector3(1.0f, 0.0f, -1.0f));
        engine->update(frame);
        check(box(*e, Vector3(0, 0, 0), Vector3(1, 2, 1), 1e-3f), "an oblique plane is cut to the box exactly");

        write(*e, "slice.normal", Vector3(0.0f, 0.0f, 1.0f));
        engine->update(frame);
        const int plain = slice->triangleCount();
        const uint64_t computes = slice->computeCount();
        check(write(*e, "slice.contours", 3), "contours are set by name");
        engine->update(frame);
        // The window is -1 to 1: lines at x = -0.5, 0 and 0.5, each from y = -2 to 2.
        check(slice->computeCount() == computes + 1 && read<int>(*e, "slice.contourLineCount") == 3 &&
                  slice->triangleCount() == plain && drawnMesh(*e) != nullptr,
            "three contour lines of a ramp: three lines across the slice");
        check(write(*e, "slice.gloss", 0.7f) && write(*e, "slice.opacity", 0.5f), "gloss and opacity are set by name");
        engine->update(frame);
        engine->update(frame);
        check(slice->computeCount() == computes + 1, "and cost no new slice, nor do frames with nothing changed");
        check(write(*e, "slice.windowMax", 3.0f) && !slice->autoWindow() && near(slice->colorScale().max, 3.0f, 1e-6f),
            "a window given by hand turns autoWindow off, and the colour scale follows");
        write(*e, "slice.normal", Vector3(0.0f, 0.0f, 0.0f));
        check(near(slice->normal().getZ(), 1.0f, 1e-6f), "a normal of no length is left as it was");
        slice->setVolume(nullptr);
        engine->update(frame);
        check(drawnMesh(*e) == nullptr && slice->triangleCount() == 0, "the volume taken away, nothing is drawn");
    }

    std::cout << "\nglyphs\n";
    {
        Entity* e = addEntity(*engine, "Glyphs");
        auto* glyphs = added<Glyphs>(*e, "glyphs");
        if (!check(glyphs != nullptr, "the property table gives an entity glyphs")) {
            engine->destroy();
            return finish("field-components");
        }
        // (x + 2, 0, 0) on 9^3 samples over [-1, 1]^3: speeds 1 to 3, all along x.
        auto field = std::make_shared<VectorField3D>();
        field->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        field->resize({9, 9, 9});
        for (int z = 0; z < 9; ++z)
            for (int y = 0; y < 9; ++y)
                for (int x = 0; x < 9; ++x) field->at(x, y, z) = {x / 4.0f + 1.0f, 0.0f, 0.0f};
        field->touch();
        glyphs->setField(field);
        check(write(*e, "glyphs.stride", 4) && write(*e, "glyphs.scale", 0.1f), "stride and scale are set by name");
        engine->update(frame);
        check(glyphs->computeCount() == 1 && read<int>(*e, "glyphs.glyphCount") == 27 && drawnMesh(*e) != nullptr,
            "a vector field at every fourth sample of nine: 27 arrows");
        check(near(read<float>(*e, "glyphs.valueMin"), 1.0f, 1e-5f) && near(read<float>(*e, "glyphs.valueMax"), 3.0f, 1e-5f) &&
                  glyphs->colorScale().valid && glyphs->colorScale().quantity == "speed",
            "coloured by speed, across the field's own range");
        // Stride 8: samples 0 and 8 an axis, the fastest at x = 8. An arrow there is the scale
        // long (0.2 of a box 2 across) and points along +x.
        write(*e, "glyphs.stride", 8);
        engine->update(frame);
        {
            const Mesh* mesh = drawnMesh(*e);
            const auto b = mesh ? mesh->aabb() : BoundingBox{};
            const float right = b.center().getX() + b.halfExtents().getX(), left = b.center().getX() - b.halfExtents().getX();
            const float firstArrow = -1.0f + 0.5f / 9.0f * 2.0f, lastArrow = -1.0f + 8.5f / 9.0f * 2.0f;
            check(glyphs->glyphCount() == 8 && near(left, firstArrow, 1e-3f) && near(right, lastArrow + 0.2f, 1e-3f),
                "the fastest arrow is the scale long, along the field");
        }
        const uint64_t computes = glyphs->computeCount();
        engine->update(frame);
        write(*e, "glyphs.gloss", 0.9f);
        engine->update(frame);
        check(glyphs->computeCount() == computes, "frames with nothing changed, and gloss, build nothing");
        write(*e, "glyphs.scaleByMagnitude", false);
        engine->update(frame);
        check(glyphs->computeCount() == computes + 1, "sizing by magnitude switched off rebuilds");

        // A tensor field takes the vector field's place: eigenvalues 3, 2, 1 along x, y, z.
        auto tensors = std::make_shared<TensorField3D>();
        tensors->dims = {5, 5, 5};
        tensors->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        tensors->values.assign(125, Vec6f{3.0f, 2.0f, 1.0f, 0.0f, 0.0f, 0.0f});
        tensors->version = 1;
        glyphs->setTensorField(tensors);
        write(*e, "glyphs.scaleByMagnitude", true);
        write(*e, "glyphs.stride", 4);
        engine->update(frame);
        {
            // Two an axis, at samples 0 and 4; each ellipsoid 0.2 by 0.2 * 2/3 by 0.2 / 3.
            const float first = -1.0f + 0.5f / 5.0f * 2.0f, last = -1.0f + 4.5f / 5.0f * 2.0f;
            const float middle = 0.5f * (first + last), reach = 0.5f * (last - first);
            check(glyphs->glyphCount() == 8 && !glyphs->field() &&
                      box(*e, Vector3(middle, middle, middle), Vector3(reach + 0.2f, reach + 0.2f * 2.0f / 3.0f, reach + 0.2f / 3.0f), 5e-3f),
                "a tensor field: ellipsoids as wide each way as that eigenvalue is large");
            check(near(glyphs->valueMax(), 3.0f, 1e-4f) && glyphs->colorScale().quantity == "von Mises equivalent",
                "coloured by the von Mises equivalent, up to the largest eigenvalue");
        }
        glyphs->setTensorField(nullptr);
        engine->update(frame);
        check(drawnMesh(*e) == nullptr && glyphs->glyphCount() == 0, "no field, no glyphs");
    }

    std::cout << "\nunstructured grid\n";
    {
        Entity* e = addEntity(*engine, "Grid");
        auto* grid = added<UnstructuredGrid>(*e, "unstructuredGrid");
        if (!check(grid != nullptr, "the property table gives an entity an unstructuredGrid")) {
            engine->destroy();
            return finish("field-components");
        }
        // Hexahedra, wedges and pyramids over [-1, 1]^3, the field x.
        auto field = std::make_shared<UnstructuredScalarField3D>(
            mixedGrid<UnstructuredScalarField3D>([](const Vec3f& p) { return p[0]; }, 8));
        field->version = 1;
        grid->setField(field, "height", "m");
        engine->update(frame);
        check(grid->computeCount() == 1 && box(*e, Vector3(0, 0, 0), Vector3(1, 1, 1), 1e-4f) &&
                  read<int>(*e, "unstructuredGrid.cellCount") == static_cast<int>(field->cellCount()) &&
                  grid->shownCellCount() == grid->cellCount(),
            "a grid: its outer surface, the whole cube");
        check(near(grid->valueMin(), -1.0f, 1e-5f) && near(grid->valueMax(), 1.0f, 1e-5f) && grid->colorScale().valid &&
                  grid->colorScale().quantity == "height" && grid->colorScale().unit == "m",
            "it reports the field's range, and its colour scale carries the quantity and unit it was given");

        check(write(*e, "unstructuredGrid.threshold", true) && write(*e, "unstructuredGrid.thresholdMin", -0.5f) &&
                  write(*e, "unstructuredGrid.thresholdMax", 0.5f),
            "a threshold is set by name");
        engine->update(frame);
        check(grid->computeCount() == 2 && box(*e, Vector3(0, 0, 0), Vector3(0.5f, 1, 1), 1e-4f) &&
                  grid->shownCellCount() < grid->cellCount(),
            "it keeps the cells from -0.5 to 0.5: the slab");
        write(*e, "unstructuredGrid.threshold", false);
        check(write(*e, "unstructuredGrid.clip", true) && write(*e, "unstructuredGrid.clipPosition", Vector3(0.55f, 0.5f, 0.5f)) &&
                  write(*e, "unstructuredGrid.clipNormal", Vector3(1.0f, 0.0f, 0.0f)),
            "a clip is set by name");
        engine->update(frame);
        check(box(*e, Vector3(0.55f, 0, 0), Vector3(0.45f, 1, 1), 1e-4f), "it keeps the part beyond x = 0.1, cut cleanly between the cells");
        write(*e, "unstructuredGrid.threshold", true);
        engine->update(frame);
        check(box(*e, Vector3(0.3f, 0, 0), Vector3(0.2f, 1, 1), 1e-4f), "both: the slab's part beyond the plane");
        write(*e, "unstructuredGrid.threshold", false);
        write(*e, "unstructuredGrid.clip", false);

        const TypeDesc* type = PropertyRegistry::instance().type("unstructuredGrid");
        PropertyValue isosurface;
        check(type && parsePropertyValue(*type->property("show"), "isosurface", isosurface) &&
                  write(*e, "unstructuredGrid.show", isosurface) && write(*e, "unstructuredGrid.isovalue", 0.3f),
            "show is set by its option's name");
        engine->update(frame);
        check(box(*e, Vector3(0.3f, 0, 0), Vector3(0, 1, 1), 1e-4f) && grid->triangleCount() > 50,
            "the isosurface of x at 0.3: the plane x = 0.3 across the cube");
        const uint64_t computes = grid->computeCount();
        write(*e, "unstructuredGrid.opacity", 0.6f);
        engine->update(frame);
        engine->update(frame);
        check(grid->computeCount() == computes, "opacity, and frames with nothing changed, work nothing out");
        grid->setField(nullptr);
        engine->update(frame);
        check(drawnMesh(*e) == nullptr && grid->cellCount() == 0, "no field, nothing drawn");
        check(type->removeFrom(*e), "the table's removeFrom removes it");
    }

    engine->destroy();
    return finish("field-components");
}
