// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
// The slice, glyphs and unstructuredGrid components on the null graphics device, driven through
// the property table. Fields with a known picture are checked via the drawn mesh's box and
// reported counts, and each component must rebuild only when its inputs change.

#include <chrono>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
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
#include "scene/materials/standardMaterial.h"
#include "scene/mesh.h"
#include "scene/immediate/immediateBatch.h"
#include "scene/immediate/lineWriter.h"
#include "scene/meshInstance.h"
#include "scene/scene.h"

#include "support/check.h"
#include "support/mixedGrid.h"
#include "platform/graphics/vertexBuffer.h"
#include "viz/algorithms/glyphGenerator3d.h"
#include "viz/algorithms/volumeOverview.h"
#include "viz/bridge/dataHandle.h"
#include "viz/bridge/sensorGlyphBridge.h"
#include "viz/bridge/sharedVolumeTexture.h"
#include "viz/bridge/volumeTexture3d.h"
#include "viz/components/glyphs.h"
#include "viz/components/isosurface.h"
#include "viz/components/pathlines.h"
#include "viz/components/timeSeriesSource.h"
#include "viz/components/dataSetSource.h"
#include "viz/components/derivedField.h"
#include "viz/components/particles.h"
#include "viz/components/streaklines.h"
#include "viz/components/originPlacement.h"
#include "viz/components/probe.h"
#include "viz/components/slice.h"
#include "viz/components/unstructuredGrid.h"
#include "viz/components/vizTypes.h"
#include "viz/components/volumeAxes.h"
#include "viz/components/volumeRender.h"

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
        slice->setMode(Slice::Mode::Cpu);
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
        // Oblique plane x = z: the cut is 2 sqrt 2 by 4, though the sampled rectangle reaches further.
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

    std::cout << "\nslice on the GPU\n";
    {
        Entity* e = addEntity(*engine, "GpuSlice");
        auto* slice = added<Slice>(*e, "slice");
        check(slice && slice->mode() == Slice::Mode::Gpu, "a slice is drawn on the GPU unless told otherwise");
        slice->setVolume(ramp());
        engine->update(frame);
        const Mesh* quad = drawnMesh(*e);
        check(slice->activeMode() == Slice::Mode::Gpu && quad != nullptr && slice->computeCount() == 0 &&
                  read<int>(*e, "slice.triangleCount") == 2 && slice->ownsRenderComponent(),
            "a volume: one quad, and no slice built on the CPU");
        check(quad && slice->drawnMaterial() == e->findComponent<RenderComponent>()->meshInstances()[0]->material(),
            "drawn with the material it reports");
        write(*e, "slice.position", Vector3(0.75f, 0.5f, 0.5f));
        write(*e, "slice.normal", Vector3(2.0f, 0.0f, 0.0f));
        write(*e, "slice.contours", 3);
        slice->setTransferFunction(1);
        write(*e, "slice.opacity", 0.5f);
        engine->update(frame);
        engine->update(frame);
        check(slice->computeCount() == 0 && drawnMesh(*e) == quad && read<int>(*e, "slice.contourLineCount") == 0,
            "the plane, contours, colours and opacity changed: the same quad, still nothing built");
        check(near(read<float>(*e, "slice.valueMin"), 0.5f, 1e-4f) && near(read<float>(*e, "slice.valueMax"), 0.5f, 1e-4f),
            "the values on the plane x = 0.5 are sampled when asked for");
        write(*e, "slice.normal", Vector3(0.0f, 0.0f, 1.0f));
        check(near(slice->valueMin(), -1.0f, 1e-4f) && near(slice->valueMax(), 1.0f, 1e-4f), "and again after the plane moved");
        check(read<int>(*e, "slice.contourLineCount") == 3, "three levels cross the ramp; none crossed the plane of one value");

        slice->setMode(Slice::Mode::Cpu);
        engine->update(frame);
        check(slice->activeMode() == Slice::Mode::Cpu && slice->computeCount() == 1 && slice->triangleCount() > 1000 &&
                  drawnMesh(*e) != nullptr && drawnMesh(*e) != quad,
            "told to, it is rebuilt as a mesh on the CPU, in the quad's place");
        slice->setMode(Slice::Mode::Gpu);
        engine->update(frame);
        check(slice->activeMode() == Slice::Mode::Gpu && drawnMesh(*e) == quad && slice->triangleCount() == 2,
            "and back: the quad in the mesh's place");
        slice->setVolume(nullptr);
        engine->update(frame);
        check(drawnMesh(*e) == nullptr && slice->triangleCount() == 0 && slice->valueMax() == 0.0f,
            "the volume taken away, nothing is drawn");
        slice->setVolume(ramp());
        engine->update(frame);
        check(drawnMesh(*e) == quad, "given back, the quad again");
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
        glyphs->setMode(Glyphs::Mode::Mesh);
        check(write(*e, "glyphs.stride", 4) && write(*e, "glyphs.scale", 0.1f), "stride and scale are set by name");
        engine->update(frame);
        check(glyphs->computeCount() == 1 && read<int>(*e, "glyphs.glyphCount") == 27 && drawnMesh(*e) != nullptr,
            "a vector field at every fourth sample of nine: 27 arrows");
        check(near(read<float>(*e, "glyphs.valueMin"), 1.0f, 1e-5f) && near(read<float>(*e, "glyphs.valueMax"), 3.0f, 1e-5f) &&
                  glyphs->colorScale().valid && glyphs->colorScale().quantity == "speed",
            "coloured by speed, across the field's own range");
        // Stride 8: the fastest sample is at x = 8; its arrow is the scale long (0.2 of the box) along +x.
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
            // Two per axis; ellipsoids 0.2 by 0.2 * 2/3 by 0.2 / 3.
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

    std::cout << "\nglyphs as instances\n";
    {
        Entity* e = addEntity(*engine, "Arrows");
        auto* glyphs = added<Glyphs>(*e, "glyphs");
        check(glyphs && glyphs->mode() == Glyphs::Mode::Instanced, "arrows are instances unless told otherwise");
        auto field = std::make_shared<VectorField3D>();
        field->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        field->resize({9, 9, 9});
        for (int z = 0; z < 9; ++z)
            for (int y = 0; y < 9; ++y)
                for (int x = 0; x < 9; ++x) field->at(x, y, z) = {x / 4.0f + 1.0f, 0.0f, 0.0f};
        field->touch();
        glyphs->setField(field);
        glyphs->setStride(4);
        glyphs->setScale(0.1f);
        engine->update(frame);
        const auto drawn = [&]() -> MeshInstance* {
            auto* render = e->findComponent<RenderComponent>();
            return render && render->meshInstances().size() == 1 ? render->meshInstances()[0] : nullptr;
        };
        MeshInstance* instance = drawn();
        const Mesh* arrow = drawnMesh(*e);
        const int perArrow = glyphs->glyphCount() > 0 ? glyphs->triangleCount() / glyphs->glyphCount() : 0;
        check(glyphs->activeMode() == Glyphs::Mode::Instanced && instance && instance->instancingCount() == 27 && glyphs->glyphCount() == 27 &&
                  instance->material() == glyphs->drawnMaterial(),
            "27 arrows: one mesh instance, drawn 27 times");
        check(arrow && perArrow > 0 && arrow->getPrimitive(0).count == perArrow * 3 && arrow->aabb().halfExtents().getY() <= 0.5f + 1e-5f,
            "of one unit arrow");

        glyphs->setStride(8);
        engine->update(frame);
        instance = drawn();
        {
            const BoundingBox b = instance ? instance->aabb() : BoundingBox{};
            const float right = b.center().getX() + b.halfExtents().getX(), left = b.center().getX() - b.halfExtents().getX();
            const float firstArrow = -1.0f + 0.5f / 9.0f * 2.0f, lastArrow = -1.0f + 8.5f / 9.0f * 2.0f;
            check(instance && instance->instancingCount() == 8 && drawnMesh(*e) == arrow && glyphs->triangleCount() == 8 * perArrow,
                "another stride: other instances of the same arrow");
            check(near(left, firstArrow, 1e-3f) && near(right, lastArrow + 0.2f, 1e-3f), "bounded as the arrows lie, the fastest the scale long");
        }

        // The mesh a Mesh-mode build gives is the arrow placed by each instance.
        {
            ArrowGlyphParams params;
            params.scale = 0.2f;
            params.speedMin = 1.0f;
            params.speedMax = 3.0f;
            GlyphPlacement every;
            every.stride = {4, 4, 4};
            const TransferFunction1D colors = presets::viridis();
            const GlyphMesh merged = generateArrowGlyphs(*field, params, every, colors);
            const GlyphTemplate shape = arrowGlyphTemplate(params);
            const std::vector<GlyphInstance> instances = generateArrowInstances(*field, params, every, colors);
            bool same = instances.size() == merged.glyphCount && merged.vertices.size() == instances.size() * shape.positions.size();
            for (size_t i = 0; same && i < instances.size(); ++i) {
                const auto& m = instances[i].model;
                for (size_t v = 0; same && v < shape.positions.size(); ++v) {
                    const Vec3f& p = shape.positions[v];
                    const GlyphVertex& expected = merged.vertices[i * shape.positions.size() + v];
                    for (size_t r = 0; r < 3; ++r) {
                        same &= near(m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r], expected.position[r], 1e-5f);
                    }
                    same &= instances[i].color == expected.color;
                }
                same &= m[3] == 0.0f && m[15] == 1.0f;
            }
            check(same, "instances place the arrow where the merged mesh has it, in its colours");
        }

        const auto alpha = [&]() {
            const auto& bytes = instance->instancingData().vertexBuffer->storage();
            float a = -1.0f;
            if (bytes.size() >= 80) std::memcpy(&a, bytes.data() + 76, sizeof(a));
            return a;
        };
        check(near(alpha(), 1.0f, 1e-6f), "opaque instances");
        write(*e, "glyphs.opacity", 0.5f);
        engine->update(frame);
        instance = drawn();
        check(instance && near(alpha(), 0.5f, 1e-6f) && near(read<float>(*e, "glyphs.opacity"), 0.5f, 1e-6f) &&
                  static_cast<const StandardMaterial*>(glyphs->drawnMaterial())->alphaMode() == AlphaMode::BLEND,
            "opacity is carried by the instances' colours, and blends");
        const uint64_t computes = glyphs->computeCount();
        write(*e, "glyphs.gloss", 0.9f);
        engine->update(frame);
        check(glyphs->computeCount() == computes && near(static_cast<const StandardMaterial*>(glyphs->drawnMaterial())->gloss(), 0.9f, 1e-6f),
            "gloss builds nothing");

        glyphs->setMode(Glyphs::Mode::Mesh);
        engine->update(frame);
        instance = drawn();
        check(glyphs->activeMode() == Glyphs::Mode::Mesh && instance && instance->instancingCount() == 0 && drawnMesh(*e) != arrow &&
                  glyphs->glyphCount() == 8 && glyphs->triangleCount() == 8 * perArrow,
            "mesh mode: the same arrows as one mesh, the instances gone");
        glyphs->setMode(Glyphs::Mode::Instanced);
        engine->update(frame);
        check(drawn() && drawn()->instancingCount() == 8 && drawnMesh(*e) == arrow, "and back");

        auto tensors = std::make_shared<TensorField3D>();
        tensors->dims = {5, 5, 5};
        tensors->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        tensors->values.assign(125, Vec6f{3.0f, 2.0f, 1.0f, 0.0f, 0.0f, 0.0f});
        tensors->version = 1;
        glyphs->setTensorField(tensors);
        engine->update(frame);
        check(glyphs->activeMode() == Glyphs::Mode::Instanced && drawn() && drawn()->instancingCount() == glyphs->glyphCount() && drawnMesh(*e) != arrow &&
                  glyphs->glyphCount() > 0 && glyphs->triangleCount() == glyphs->glyphCount() * 320,
            "ellipsoids are instances of one sphere");
        glyphs->setMode(Glyphs::Mode::Mesh);
        engine->update(frame);
        check(glyphs->activeMode() == Glyphs::Mode::Mesh && drawn() && drawn()->instancingCount() == 0 && glyphs->triangleCount() == glyphs->glyphCount() * 320,
            "or one mesh, in mesh mode");
        glyphs->setMode(Glyphs::Mode::Instanced);
        {
            // Half-axes 3 : 2 : 1 turned off the axes: each instance's matrix has them as its
            // columns, and the mesh's normals are the ellipsoid's own, not the sphere's.
            auto turned = std::make_shared<TensorField3D>();
            turned->dims = {1, 1, 1};
            turned->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
            turned->values.assign(1, Vec6f{2.5f, 2.5f, 1.0f, 0.5f, 0.0f, 0.0f});    // 3 and 2 at 45 degrees in xy, 1 along z
            turned->version = 1;
            TensorGlyphParams params;
            params.scale = 0.3f;
            params.subdivisions = 2;
            params.eigenvalueMax = 3.0f;
            const auto instances = generateTensorInstances(*turned, params);
            const GlyphMesh merged = generateTensorGlyphs(*turned, params);
            bool columns = instances.size() == 1;
            float lengths[3] = {}, det = 0.0f;
            if (columns) {
                const auto& m = instances[0].model;
                for (int c = 0; c < 3; ++c) lengths[c] = std::sqrt(m[c * 4] * m[c * 4] + m[c * 4 + 1] * m[c * 4 + 1] + m[c * 4 + 2] * m[c * 4 + 2]);
                std::sort(lengths, lengths + 3);
                det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8]);
                columns = near(lengths[0], 0.1f, 1e-4f) && near(lengths[1], 0.2f, 1e-4f) && near(lengths[2], 0.3f, 1e-4f) && det > 0.0f &&
                          m[12] == 0.0f && m[13] == 0.0f && m[14] == 0.0f;
            }
            check(columns, "an ellipsoid's instance: its half-axes as the matrix's columns, right-handed, at the sample");
            float worst = 1.0f;
            if (columns) {
                const auto& m = instances[0].model;
                for (const GlyphVertex& v : merged.vertices) {
                    // The gradient of the ellipsoid's own equation at the vertex.
                    float g[3] = {};
                    for (int c = 0; c < 3; ++c) {
                        const float s2 = m[c * 4] * m[c * 4] + m[c * 4 + 1] * m[c * 4 + 1] + m[c * 4 + 2] * m[c * 4 + 2];
                        const float along = (m[c * 4] * v.position[0] + m[c * 4 + 1] * v.position[1] + m[c * 4 + 2] * v.position[2]) / (s2 * s2);
                        for (int r = 0; r < 3; ++r) g[r] += m[c * 4 + r] * along;
                    }
                    const float length = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
                    worst = std::min(worst, (g[0] * v.normal[0] + g[1] * v.normal[1] + g[2] * v.normal[2]) / length);
                }
            }
            check(merged.glyphCount == 1 && worst > 0.9999f, "the merged mesh's normals are the ellipsoid's own");
        }
        glyphs->setTensorField(nullptr);
        engine->update(frame);
        check(drawnMesh(*e) == nullptr && glyphs->glyphCount() == 0, "no field, nothing drawn");

        // A field at rest has no arrows.
        auto still = std::make_shared<VectorField3D>();
        still->domain = field->domain;
        still->resize({4, 4, 4});
        still->touch();
        glyphs->setField(still);
        engine->update(frame);
        check(drawnMesh(*e) == nullptr && glyphs->glyphCount() == 0 && glyphs->triangleCount() == 0, "a field at rest: no instances");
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

        const auto fine = std::make_shared<UnstructuredScalarField3D>(
            mixedGrid<UnstructuredScalarField3D>([](const Vec3f& p) { return p[0]; }, 32, MixedCells::Hexahedra));
        fine->version = 1;
        grid->setField(fine);
        engine->update(frame);
        check(read<bool>(*e, "unstructuredGrid.computing") && drawnMesh(*e) == nullptr && near(grid->valueMax(), 1.0f, 1e-5f),
            "a large grid's surface is made on a worker thread");
        for (int i = 0; i < 5000 && grid->computing(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            engine->update(frame);
        }
        check(grid->computeCount() == computes + 1 && box(*e, Vector3(0.3f, 0, 0), Vector3(0, 1, 1), 1e-4f), "and drawn when it is done");
        write(*e, "unstructuredGrid.isovalue", -0.4f);
        engine->update(frame);
        check(grid->computing() && box(*e, Vector3(0.3f, 0, 0), Vector3(0, 1, 1), 1e-4f), "a new isovalue: the last one stays meanwhile");
        grid->computeNow();
        check(!grid->computing() && box(*e, Vector3(-0.4f, 0, 0), Vector3(0, 1, 1), 1e-4f) &&
                  grid->cellCount() == 32 * 32 * 32,
            "computeNow() waits for the new one");
        check(type->removeFrom(*e), "the table's removeFrom removes it");
    }

    std::cout << "\nprobe\n";
    {
        Entity* e = addEntity(*engine, "Probe");
        auto* probe = added<Probe>(*e, "probe");
        if (!check(probe != nullptr, "the property table gives an entity a probe")) {
            engine->destroy();
            return finish("field-components");
        }
        engine->update(frame);
        check(probe->computeCount() == 0 && drawnMesh(*e) == nullptr && !read<bool>(*e, "probe.valid"), "with no data it reads nothing");
        // The ramp is x over [-1, 1] x [-2, 2] x [-1, 1].
        auto data = ramp();
        probe->setVolume(data);
        check(write(*e, "probe.position", Vector3(0.75f, 0.5f, 0.5f)), "the point is set by name");
        engine->update(frame);
        check(read<bool>(*e, "probe.valid") && near(read<float>(*e, "probe.value"), 0.5f, 1e-5f) &&
                  near(read<Vector3>(*e, "probe.worldPosition").getX(), 0.5f, 1e-6f) && probe->profile().samples.size() == 1,
            "a point three quarters across x reads 0.5 there");
        {
            auto* render = e->findComponent<RenderComponent>();
            const BoundingBox b = render && render->meshInstances().size() == 1 ? render->meshInstances()[0]->aabb() : BoundingBox{};
            // The ball's radius is 0.015 of the longest side, 4.
            check(drawnMesh(*e) && probe->ownsRenderComponent() && near(b.center().getX(), 0.5f, 1e-3f) && near(b.halfExtents().getX(), 0.06f, 2e-3f),
                "marked by a ball there");
        }
        const uint64_t computes = probe->computeCount();
        engine->update(frame);
        check(probe->computeCount() == computes, "a frame with nothing changed reads nothing again");
        data->at(0, 0, 0) = -1.0f;
        data->touch();
        engine->update(frame);
        check(probe->computeCount() == computes + 1, "the volume edited: read again");

        {
            PropertyValue line;
            const TypeDesc* type = PropertyRegistry::instance().type("probe");
            check(type && parsePropertyValue(*type->property("shape"), "line", line) && write(*e, "probe.shape", line),
                "a line is asked for by its option's name");
        }
        write(*e, "probe.position", Vector3(0.0f, 0.5f, 0.5f));
        write(*e, "probe.end", Vector3(1.0f, 0.5f, 0.5f));
        write(*e, "probe.samples", 5);
        engine->update(frame);
        check(probe->shape() == Probe::Shape::Line && probe->profile().samples.size() == 5 && read<int>(*e, "probe.validCount") == 5 &&
                  near(read<float>(*e, "probe.valueMin"), -1.0f, 1e-5f) && near(read<float>(*e, "probe.valueMax"), 1.0f, 1e-5f) &&
                  near(read<float>(*e, "probe.mean"), 0.0f, 1e-5f) && near(read<float>(*e, "probe.length"), 2.0f, 1e-5f),
            "a line across x: five samples from -1 to 1, mean 0, 2 long");
        {
            auto* render = e->findComponent<RenderComponent>();
            const BoundingBox b = render && render->meshInstances().size() == 1 ? render->meshInstances()[0]->aabb() : BoundingBox{};
            check(near(b.center().getX(), 0.0f, 1e-3f) && near(b.halfExtents().getX(), 1.06f, 2e-3f), "marked from end to end");
        }
        write(*e, "probe.showMarker", false);
        engine->update(frame);
        check(drawnMesh(*e) == nullptr && probe->profile().samples.size() == 5, "the marker hidden, it still reads");
        write(*e, "probe.showMarker", true);
        write(*e, "probe.color", Color(1.0f, 0.0f, 0.0f, 0.5f));
        engine->update(frame);
        check(drawnMesh(*e) && static_cast<const StandardMaterial*>(probe->drawnMaterial())->alphaMode() == AlphaMode::BLEND,
            "a colour with alpha blends");

        // (x + 2, 0, 0) in a vector field takes the volume's place.
        auto field = std::make_shared<VectorField3D>();
        field->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        field->resize({3, 3, 3});
        for (int z = 0; z < 3; ++z)
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 3; ++x) field->at(x, y, z) = {static_cast<float>(x) + 1.0f, 0.0f, 0.0f};
        field->touch();
        probe->setField(field);
        write(*e, "probe.position", Vector3(1.0f, 0.5f, 0.5f));
        engine->update(frame);
        check(!probe->volume() && near(read<float>(*e, "probe.value"), 3.0f, 1e-5f) && near(read<Vector3>(*e, "probe.vector").getX(), 3.0f, 1e-5f),
            "a vector field: the vector at the point, its length the value");
        const Vector3 before = probe->position();
        probe->setPosition(Vector3(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f));
        probe->setSize(std::numeric_limits<float>::infinity());
        probe->setPosition(Vector3(7.0f, -3.0f, 0.5f));
        check(probe->position().getX() == 1.0f && probe->position().getY() == 0.0f && before.getX() == 1.0f && std::isfinite(probe->size()),
            "a position that is not a number is ignored; one outside the box is brought to it");
        probe->setField(nullptr);
        engine->update(frame);
        check(drawnMesh(*e) == nullptr && !probe->valid() && probe->profile().samples.empty(), "no data, nothing read or drawn");
        const TypeDesc* type = PropertyRegistry::instance().type("probe");
        check(type && type->removeFrom(*e) && e->script() == nullptr && e->findComponent<RenderComponent>() == nullptr,
            "the table's removeFrom removes it and what it added");
    }

    std::cout << "\nentities placed by their data's origin\n";
    {
        Entity* first = addEntity(*engine, "First");
        Entity* second = addEntity(*engine, "Second");
        auto* slice = added<Slice>(*first, "slice");
        auto* other = added<Slice>(*second, "slice");
        auto* placement = added<OriginPlacement>(*second, "originPlacement");
        const auto at = [](const Vec3d& origin) {
            auto v = std::make_shared<Volume3D>();
            v->resize({2, 2, 2});
            v->domain.origin = origin;
            v->touch();
            return v;
        };
        if (check(slice && other && placement, "the property table gives an entity an originPlacement")) {
            slice->setVolume(at({536800.0, 6295798.0, 0.0}));
            other->setVolume(at({536900.25, 6295748.0, 3.0}));
            second->setLocalPosition(9.0f, 9.0f, 9.0f);
            engine->update(frame);
            check(!read<bool>(*second, "originPlacement.placed") && second->localPosition().getX() == 9.0f,
                "with no anchor and no reference the entity is left alone");

            first->setLocalPosition(1.0f, 0.0f, 0.0f);
            write(*second, "originPlacement.anchor", first->id());
            engine->update(frame);
            const Vector3 p = second->localPosition();
            check(read<bool>(*second, "originPlacement.placed") && p.getX() == 101.25f && p.getY() == -50.0f && p.getZ() == 3.0f &&
                      read<Vector3>(*second, "originPlacement.offset").getX() == 101.25f,
                "anchored, it sits at the difference of the origins from the anchor's position");

            write(*second, "originPlacement.anchor", EntityId{});
            placement->setReference(Vec3d{536900.0, 6295748.0, 0.0});
            engine->update(frame);
            check(second->localPosition().getX() == 0.25f && second->localPosition().getZ() == 3.0f,
                "with a reference, at its data's origin less the reference");

            other->setVolume(nullptr);
            engine->update(frame);
            check(!placement->placed() && second->localPosition().getX() == 0.25f, "without data it stays where it was");
        }
    }

    std::cout << "\na data set for the components of an entity\n";
    {
        Entity* e = addEntity(*engine, "Result");
        auto* source = added<DataSetSource>(*e, "dataSet");
        auto* slice = added<Slice>(*e, "slice");
        auto* glyphs = added<Glyphs>(*e, "glyphs");
        auto* probe = added<Probe>(*e, "probe");
        if (!check(source && slice && glyphs && probe, "the property table gives an entity a dataSet beside a slice, glyphs and a probe")) {
            engine->destroy();
            return finish("field-components");
        }
        const auto flow = [](const float speed) {
            auto f = std::make_shared<VectorField3D>();
            f->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
            f->resize({5, 5, 5});
            for (Vec3f& v : f->values) v = {speed, 0.0f, 0.0f};
            f->touch();
            return f;
        };
        const auto pressure = ramp();
        auto temperature = ramp();
        for (float& x : temperature->data) x += 10.0f;
        temperature->touch();
        const auto velocity = flow(3.0f);
        auto tensors = std::make_shared<TensorField3D>();
        tensors->dims = {3, 3, 3};
        tensors->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        tensors->values.assign(27, {1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f});
        tensors->version = 1;

        auto set = std::make_shared<DataSet>();
        set->set("pressure", pressure);
        set->set("temperature", temperature);
        set->set("velocity", velocity);
        source->setDataSet(set);
        probe->setPosition(Vector3(1.0f, 0.5f, 0.5f));   // where the ramp is 1
        engine->update(frame);
        engine->update(frame);
        check(slice->volume() == pressure && glyphs->field() == velocity && probe->volume() == pressure &&
                  read<std::string>(*e, "dataSet.activeScalar") == "pressure" && read<std::string>(*e, "dataSet.activeVector") == "velocity",
            "with no names given, each component has the first array of its kind");
        check(read<int>(*e, "dataSet.arrayCount") == 3 && read<std::string>(*e, "dataSet.scalarNames") == "pressure temperature" &&
                  read<std::string>(*e, "dataSet.vectorNames") == "velocity" && read<std::string>(*e, "dataSet.tensorNames").empty(),
            "the names of the arrays are read by kind");

        check(write(*e, "dataSet.scalar", std::string("temperature")), "the scalar is picked by name");
        engine->update(frame);
        engine->update(frame);
        check(slice->volume() == temperature && near(probe->value(), 11.0f, 1e-4f), "the slice and the probe move to it");

        write(*e, "dataSet.scalar", std::string("velocity"));
        engine->update(frame);
        engine->update(frame);
        const auto speed = slice->volume();
        check(speed && speed != temperature && near(probe->value(), 3.0f, 1e-4f) && read<std::string>(*e, "dataSet.activeScalar") == "velocity",
            "a vector array picked as the scalar gives its magnitude");
        engine->update(frame);
        check(slice->volume() == speed, "derived once, not at every update");

        write(*e, "dataSet.scalar", std::string("nothing"));
        engine->update(frame);
        check(slice->volume() == speed && read<std::string>(*e, "dataSet.activeScalar").empty(),
            "a name the set does not hold hands nothing out; what the slice has stays");

        // Tensors go to glyphs only when no vector is picked.
        set->set("stress", tensors);
        engine->update(frame);
        check(glyphs->field() == velocity && !glyphs->tensorField() && read<std::string>(*e, "dataSet.activeTensor") == "stress",
            "with a vector picked, glyphs keep it");
        set->remove("velocity");
        engine->update(frame);
        check(glyphs->tensorField() == tensors, "without one, glyphs take the tensors");

        // Scalars on an unstructured grid go to the entity's unstructuredGrid.
        {
            auto* cells = added<UnstructuredGrid>(*e, "unstructuredGrid");
            auto mesh = std::make_shared<UnstructuredScalarField3D>(
                mixedGrid<UnstructuredScalarField3D>([](const Vec3f& p) { return p[0]; }, 4));
            mesh->version = 1;
            set->set("height", DataSet::Grid(mesh));
            engine->update(frame);
            check(cells && cells->field() == mesh && read<std::string>(*e, "dataSet.activeGrid") == "height" &&
                      read<std::string>(*e, "dataSet.gridNames") == "height" && read<int>(*e, "unstructuredGrid.cellCount") > 0,
                "an unstructured grid in the set goes to the unstructuredGrid");
            write(*e, "dataSet.grid", std::string("nothing"));
            engine->update(frame);
            check(cells && cells->field() == mesh && read<std::string>(*e, "dataSet.activeGrid").empty(),
                "a grid name the set does not hold hands nothing out");
            write(*e, "dataSet.grid", std::string());
            set->remove("height");
            if (cells) cells->setField(nullptr);
        }

        // A series of data sets through the entity's timeSeries.
        auto* series = added<TimeSeriesSource>(*e, "timeSeries");
        auto later = std::make_shared<DataSet>();
        later->set("pressure", temperature);
        auto earlier = std::make_shared<DataSet>();
        earlier->set("pressure", pressure);
        auto sets = std::make_shared<TimeSeries<DataSet>>();
        sets->push(0.0, earlier);
        sets->push(1.0, later);
        write(*e, "dataSet.scalar", std::string("pressure"));
        if (check(series != nullptr, "a timeSeries beside it")) {
            series->setDataSets(sets);
            engine->update(frame);
            engine->update(frame);
            check(source->dataSet() == later && slice->volume() == temperature && read<int>(*e, "timeSeries.frameCount") == 2,
                "a series of data sets: the latest set is handed on, and its array picked");
            write(*e, "timeSeries.time", 0.2f);
            engine->update(frame);
            engine->update(frame);
            check(source->dataSet() == earlier && slice->volume() == pressure, "and the one in force at a time set");
            write(*e, "timeSeries.interpolate", true);
            write(*e, "timeSeries.time", 0.5f);
            engine->update(frame);
            engine->update(frame);
            check(source->dataSet() == earlier && source->blendDataSet() == later && slice->volume() == pressure &&
                      slice->blendVolume() == temperature && near(slice->blendAlpha(), 0.5f, 1e-6f),
                "interpolating, the slice gets the array of both sets to mix as it draws");
            write(*e, "timeSeries.interpolate", false);
            engine->update(frame);
            engine->update(frame);
            check(!source->blendDataSet() && !slice->blendVolume(), "and the one set again when switched off");
        }

        const TypeDesc* type = PropertyRegistry::instance().type("dataSet");
        check(type && type->removeFrom(*e) && !type->resolve(*e), "the table's removeFrom removes it");
    }

    std::cout << "\na time series for the components of an entity\n";
    {
        Entity* e = addEntity(*engine, "Series");
        auto* slice = added<Slice>(*e, "slice");
        auto* probe = added<Probe>(*e, "probe");
        auto* source = added<TimeSeriesSource>(*e, "timeSeries");
        if (!check(slice && probe && source, "the property table gives an entity a timeSeries beside a slice and a probe")) {
            engine->destroy();
            return finish("field-components");
        }
        engine->update(frame);
        check(read<int>(*e, "timeSeries.frameIndex") == -1 && !slice->volume(), "with no series nothing is handed out");

        // The ramp scaled by 1, 2 and 3 at times 0, 1 and 2.
        const auto scaled = [](const float factor) {
            auto v = ramp();
            for (float& x : v->data) x *= factor;
            v->touch();
            return v;
        };
        const auto a = scaled(1.0f), b = scaled(2.0f), c = scaled(3.0f);
        auto volumes = std::make_shared<TimeSeries<Volume3D>>();
        volumes->push(0.0, a);
        source->setVolumes(volumes);
        probe->setPosition(Vector3(1.0f, 0.5f, 0.5f));   // where the ramp is 1
        engine->update(frame);
        engine->update(frame);
        check(slice->volume() == a && probe->volume() == a && near(probe->value(), 1.0f, 1e-5f) && read<int>(*e, "timeSeries.frameCount") == 1,
            "a first frame: the slice and the probe both have it");
        volumes->push(1.0, b);
        volumes->push(2.0, c);
        engine->update(frame);
        engine->update(frame);
        check(read<bool>(*e, "timeSeries.followLatest") && slice->volume() == c && near(probe->value(), 3.0f, 1e-5f) &&
                  read<int>(*e, "timeSeries.frameIndex") == 2 && near(read<float>(*e, "timeSeries.timeMax"), 2.0f, 1e-6f),
            "following the latest, they move on as frames are appended");

        check(write(*e, "timeSeries.time", 1.4f), "the time is set by name");
        engine->update(frame);
        engine->update(frame);
        check(!source->followLatest() && slice->volume() == b && near(probe->value(), 2.0f, 1e-5f) &&
                  near(read<float>(*e, "timeSeries.frameTime"), 1.0f, 1e-6f),
            "a time set: the frame in force then, and no longer following");
        volumes->push(3.0, scaled(4.0f));
        engine->update(frame);
        check(slice->volume() == b, "a frame appended later does not move it");
        write(*e, "timeSeries.time", 99.0f);
        engine->update(frame);
        check(near(source->time(), 3.0f, 1e-6f) && read<int>(*e, "timeSeries.frameIndex") == 3, "a time past the end is brought to it");

        write(*e, "timeSeries.time", 0.0f);
        write(*e, "timeSeries.speed", 30.0f);     // a frame of the series for each two drawn
        write(*e, "timeSeries.playing", true);
        engine->update(frame);
        engine->update(frame);
        engine->update(frame);
        check(source->time() > 0.9f && source->time() < 2.1f && slice->volume() == b, "playing, the time advances and the frames follow");
        for (int i = 0; i < 8; ++i) engine->update(frame);
        check(source->playing() && source->time() < 3.0f, "at the end it starts again");
        write(*e, "timeSeries.loop", false);
        for (int i = 0; i < 12; ++i) engine->update(frame);
        check(!source->playing() && near(source->time(), 3.0f, 1e-6f), "without looping it stops there");

        // Between frames: the ramp times 1 at 0, times 2 at 1.
        write(*e, "timeSeries.time", 0.25f);
        engine->update(frame);
        engine->update(frame);
        check(slice->volume() == a && near(probe->value(), 1.0f, 1e-5f), "between two frames, the earlier one is shown");
        check(write(*e, "timeSeries.interpolate", true), "interpolating is switched on by name");
        engine->update(frame);
        engine->update(frame);
        const auto mixed = probe->volume();
        check(mixed && mixed != a && mixed != b && near(probe->value(), 1.25f, 1e-5f) && read<int>(*e, "timeSeries.frameIndex") == 0,
            "interpolating, the probe reads a frame mixed for that time: a quarter of the way");
        check(slice->volume() == a && slice->blendVolume() == b && near(slice->blendAlpha(), 0.25f, 1e-6f),
            "the slice keeps the two frames, to mix as it draws");
        check(near(slice->colorScale().min, -1.25f, 1e-5f) && near(slice->colorScale().max, 1.25f, 1e-5f) &&
                  slice->valueMax() > 1.0f && slice->valueMax() < 1.25f + 1e-4f,
            "its colour scale and the values it crosses are the mix's");
        engine->update(frame);
        check(probe->volume() == mixed, "kept while the time stays");
        write(*e, "timeSeries.time", 1.0f);
        engine->update(frame);
        check(slice->volume() == b && !slice->blendVolume() && probe->volume() == b, "on a frame's own time, that frame itself");
        {
            // A frame sampled otherwise cannot be mixed in.
            auto coarse = std::make_shared<Volume3D>(*a);
            coarse->dims = {2, 2, 2};
            coarse->data.assign(8, 5.0f);
            coarse->touch();
            slice->setBlend(coarse, 0.5f);
            check(near(slice->colorScale().max, 2.0f, 1e-5f), "a next frame sampled otherwise leaves the volume alone");
            slice->setBlend(nullptr, 0.0f);
        }

        // A volume renderer mixes the same way.
        Entity* cloud = addEntity(*engine, "SeriesCloud");
        auto* render = added<VolumeRender>(*cloud, "volumeRender");
        auto* cloudSource = added<TimeSeriesSource>(*cloud, "timeSeries");
        auto* cloudSlice = added<Slice>(*cloud, "slice");
        if (check(render && cloudSource, "a timeSeries beside a volumeRender")) {
            cloudSource->setVolumes(volumes);
            cloudSource->setInterpolate(true);
            cloudSource->setTime(0.25);
            engine->update(frame);
            engine->update(frame);
            check(render->volume() == a && render->blendVolume() == b && near(render->blendAlpha(), 0.25f, 1e-6f) &&
                      near(render->valueMin(), -1.25f, 1e-5f) && near(render->valueMax(), 1.25f, 1e-5f),
                "between two frames it keeps both, and its window is the mix's");
            cloudSource->setTime(1.5);
            engine->update(frame);
            engine->update(frame);
            check(render->volume() == b && render->blendVolume() == c && near(render->valueMax(), 2.5f, 1e-5f),
                "the next frame becomes its own as the time passes it");
            cloudSource->setTime(2.0);
            engine->update(frame);
            check(render->volume() == c && !render->blendVolume() && near(render->valueMax(), 3.0f, 1e-5f),
                "on a frame's own time, that frame alone");

            // Read in parts, the frame to come is there ahead of its time while playing.
            struct Even final : VolumeDetail
            {
                explicit Even(const float v) : value(v) { dims = {70, 40, 40}; domain = {{0, 0, 0}, {7, 4, 4}}; }
                [[nodiscard]] bool read(const Vec3i&, const Vec3i&, const std::span<float> out) const override
                {
                    std::fill(out.begin(), out.end(), value);
                    return true;
                }
                float value;
            };
            auto parts = std::make_shared<TimeSeries<Volume3D>>();
            std::vector<std::shared_ptr<Volume3D>> steps;
            for (int i = 0; i < 3; ++i) {
                steps.push_back(makeOverview(std::make_shared<Even>(float(i)), 20000));
                parts->push(double(i), steps.back());
            }
            cloudSource->setVolumes(parts);
            cloudSource->setInterpolate(false);
            cloudSource->setLoop(true);
            const auto coming = [&](const double time, const float speed, const bool playing) {
                cloudSource->setTime(static_cast<float>(time));
                cloudSource->setSpeed(speed);
                cloudSource->setPlaying(playing);
                engine->update(frame);
                engine->update(frame);
                return render->blendVolume();
            };
            check(steps[0] && coming(0.2, 0.01f, true) == steps[1] && render->volume() == steps[0] && render->blendAlpha() == 0.0f,
                "of frames read in parts the next is read ahead");
            check(cloudSlice->blendVolume() == steps[1] && cloudSlice->blendAlpha() == 0.0f, "for a slice too");
            check(coming(1.2, 0.01f, true) == steps[0] && coming(1.5, -0.01f, true) == steps[0] && coming(0.5, -0.01f, true) == steps[1],
                "round the end of a loop, whose last frame takes no time, and backwards");
            cloudSource->setLoop(false);
            check(coming(1.2, 0.01f, true) == steps[2] && !coming(1.2, 0.01f, false), "to the last without one, and not when paused");
            cloudSource->setPlaying(false);

            // A probe reads such volumes at full resolution, and between two of them.
            struct Stripes final : VolumeDetail
            {
                Stripes(const float v, const bool good) : value(v), readable(good) { dims = {70, 40, 40}; domain = {{0, 0, 0}, {69, 39, 39}}; }
                [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, const std::span<float> out) const override
                {
                    for (size_t i = 0; i < out.size(); ++i) out[i] = (first[0] + int(i % size_t(count[0]))) % 2 ? value : 0.0f;
                    return readable;
                }
                float value;
                std::atomic<bool> readable;
            };
            const auto striped = std::make_shared<Stripes>(2.0f, true);
            const std::shared_ptr<Volume3D> stripes = makeOverview(striped, 20000), higher = makeOverview(std::make_shared<Stripes>(6.0f, true), 20000);
            Entity* point = addEntity(*engine, "DetailProbe");
            auto* reader = added<Probe>(*point, "probe");
            const auto settle = [&] {
                for (int i = 0; i < 2000; ++i) {
                    engine->update(frame);
                    if (!reader->computing()) return true;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                return false;
            };
            if (check(stripes && higher && reader, "a probe of a volume read in parts")) {
                reader->setPosition({11.0f / 69.0f, 0.5f, 0.5f});
                reader->setVolume(stripes);
                engine->update(frame);
                check(reader->valid() && reader->value() < 1.9f && reader->computing() && read<bool>(*point, "probe.computing"), "the coarser volume's value at once");
                check(settle() && near(reader->value(), 2.0f, 1e-3f), "then the sample itself");
                const uint64_t computed = reader->computeCount();
                engine->update(frame);
                check(reader->computeCount() == computed, "read once");
                reader->setShape(Probe::Shape::Line);
                reader->setEnd({12.0f / 69.0f, 0.5f, 0.5f});
                reader->setSamples(3);
                check(settle() && near(reader->valueMax(), 2.0f, 1e-3f) && near(reader->valueMin(), 0.0f, 1e-3f) && near(reader->mean(), 1.0f, 1e-3f) &&
                          near(reader->length(), 1.0f, 1e-3f) && near(reader->value(), 2.0f, 1e-3f), "and along a line");
                reader->setBlend(higher, 0.25f);
                check(settle() && near(reader->value(), 3.0f, 1e-3f), "a quarter of the way to the next");
                reader->setBlend(higher, 0.0f);
                engine->update(frame);
                check(near(reader->value(), 2.0f, 1e-3f), "or not yet");
                reader->setVolume(higher);
                reader->setBlend(nullptr, 0.0f);
                engine->update(frame);
                check(!reader->computing() && near(reader->value(), 6.0f, 1e-3f), "the next, read ahead, is there from its first frame");

                auto two = std::make_shared<TimeSeries<Volume3D>>();
                two->push(0.0, stripes);
                two->push(1.0, higher);
                auto* clock = added<TimeSeriesSource>(*point, "timeSeries");
                clock->setVolumes(two);
                clock->setInterpolate(true);
                clock->setTime(0.5f);
                engine->update(frame);
                check(settle() && reader->volume() == stripes && reader->blendVolume() == higher && near(reader->value(), 4.0f, 1e-3f),
                    "a time series hands it both frames");
                clock->setVolumes(nullptr);
                reader->setBlend(nullptr, 0.0f);
                reader->setVolume(stripes);
                striped->readable = false;
                reader->setPosition({21.0f / 69.0f, 0.5f, 0.5f});
                check(settle() && reader->valid() && reader->value() < 1.9f, "where it cannot be read, the coarser value stays");
                reader->setPosition({31.0f / 69.0f, 0.5f, 0.5f});
                engine->update(frame);
                reader->setVolume(nullptr);
                engine->update(frame);
                check(!reader->valid() && !reader->computing(), "none without a volume");
            }
        }
        // An isosurface too: the coarser volume's at once, then the file's own.
        {
            struct Ball final : VolumeDetail
            {
                explicit Ball(const float x) : middle(x) { dims = {80, 60, 60}; domain = {{0, 0, 0}, {79, 59, 59}}; }
                [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, const std::span<float> out) const override
                {
                    size_t o = 0;
                    for (int z = 0; z < count[2]; ++z) for (int y = 0; y < count[1]; ++y) for (int x = 0; x < count[0]; ++x) {
                        out[o++] = std::hypot(float(first[0] + x) - middle, float(first[1] + y) - 30.0f, float(first[2] + z) - 30.0f);
                    }
                    return readable;
                }
                float middle;
                std::atomic<bool> readable{true};
            };
            const auto near30 = std::make_shared<Ball>(30.0f);
            const std::shared_ptr<Volume3D> left = makeOverview(near30, 8000), right = makeOverview(std::make_shared<Ball>(50.0f), 8000);
            Entity* skin = addEntity(*engine, "DetailSurface");
            auto* surface = added<Isosurface>(*skin, "isosurface");
            const auto settled = [&] {
                for (int i = 0; i < 5000; ++i) {
                    engine->update(frame);
                    if (!surface->computing()) return true;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                return false;
            };
            if (check(left && right && surface, "an isosurface of a volume read in parts")) {
                surface->setIsovalue(20.0f);
                surface->setVolume(left);
                engine->update(frame);
                const int rough = surface->triangleCount(), coarseStep = 1 << near30->coarseLevel;
                check(rough > 0 && surface->step() == coarseStep && surface->computing() && read<bool>(*skin, "isosurface.computing") &&
                          drawnMesh(*skin), "the coarser volume's surface at once");
                check(settled() && surface->step() == 1 && read<int>(*skin, "isosurface.step") == 1 && surface->triangleCount() > 3 * rough,
                    "then the one at full resolution");
                check(near(surface->valueMax(), near30->max, 1e-4f), "the range is the file's");
                const int fine = surface->triangleCount();
                const uint64_t made = surface->extractionCount();
                engine->update(frame);
                check(surface->extractionCount() == made, "read once");

                surface->setIsovalue(15.0f);
                engine->update(frame);
                check(surface->step() == coarseStep && surface->computing(), "another value: the coarser one's again");
                check(settled() && surface->step() == 1 && surface->triangleCount() < fine, "then its own");
                surface->setIsovalue(20.0f);
                check(settled() && surface->step() == 1 && surface->triangleCount() == fine, "and back");
                write(*skin, "isosurface.maxTriangles", fine - 1);
                check(settled() && surface->step() == 2 && surface->triangleCount() < fine, "every other sample when it may have fewer triangles");
                write(*skin, "isosurface.maxTriangles", 1000);
                check(settled() && surface->step() == coarseStep && surface->triangleCount() == rough, "or the coarser volume's");
                surface->setMaxTriangles(8'000'000);
                surface->setClipMax({0.5f, 1.0f, 1.0f});
                surface->setReduction(0.5f);
                check(settled() && surface->step() == 1 && surface->triangleCount() > 0 && surface->triangleCount() < fine / 2, "clipped and reduced");
                surface->setClipMax({1.0f, 1.0f, 1.0f});
                surface->setReduction(0.0f);

                surface->setBlend(right, 0.0f);
                check(settled() && surface->triangleCount() == fine, "the next one is read ahead");
                surface->setVolume(right);
                surface->setBlend(nullptr, 0.0f);
                engine->update(frame);
                check(surface->step() == 1 && !surface->computing() && near(drawnMesh(*skin)->aabb().center().getX(), 50.0f, 0.1f),
                    "and is there from its first frame");
                surface->setVolume(left);
                surface->computeNow();
                check(surface->step() == 1 && near(drawnMesh(*skin)->aabb().center().getX(), 30.0f, 0.1f), "computeNow() waits for it");

                auto two = std::make_shared<TimeSeries<Volume3D>>();
                two->push(0.0, left);
                two->push(1.0, right);
                auto* clock = added<TimeSeriesSource>(*skin, "timeSeries");
                clock->setVolumes(two);
                clock->setInterpolate(true);
                clock->setTime(0.5f);
                engine->update(frame);
                check(settled() && surface->step() == 1 && surface->volume() == left && surface->blendVolume() == right &&
                          near(drawnMesh(*skin)->aabb().center().getX(), 40.0f, 0.1f), "halfway between two time steps");
                clock->setVolumes(nullptr);
                surface->setBlend(nullptr, 0.0f);
                near30->readable = false;
                surface->setVolume(left);
                check(settled() && surface->step() == coarseStep && surface->triangleCount() == rough, "where it cannot be read, the coarser one stays");
                surface->setVolume(nullptr);
                engine->update(frame);
                check(!drawnMesh(*skin) && !surface->computing() && surface->triangleCount() == 0, "none without a volume");
            }
        }
        write(*e, "timeSeries.interpolate", false);

        // Vector fields: glyphs take the frame in force, pathlines the whole series.
        Entity* flowEntity = addEntity(*engine, "FlowSeries");
        auto* glyphs = added<Glyphs>(*flowEntity, "glyphs");
        auto* lines = added<Pathlines>(*flowEntity, "pathlines");
        auto* flowSource = added<TimeSeriesSource>(*flowEntity, "timeSeries");
        const auto flow = [](const float speed) {
            auto f = std::make_shared<VectorField3D>();
            f->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
            f->resize({5, 5, 5});
            for (Vec3f& v : f->values) v = {speed, 0.0f, 0.0f};
            f->touch();
            return f;
        };
        auto fields = std::make_shared<TimeSeries<VectorField3D>>();
        const auto slow = flow(1.0f), fast = flow(2.0f);
        fields->push(0.0, slow);
        fields->push(1.0, fast);
        if (check(glyphs && lines && flowSource, "and one beside glyphs and pathlines")) {
            flowSource->setFields(fields);
            engine->update(frame);
            engine->update(frame);
            check(glyphs->field() == fast && near(glyphs->valueMax(), 2.0f, 1e-5f), "glyphs draw the latest field");
            check(lines->fields().size() == 2 && lines->fields()[0] == slow && near(lines->timeMax(), 1.0f, 1e-6f),
                "pathlines trace through the whole series");
            fields->push(2.0, flow(3.0f));
            engine->update(frame);
            check(lines->fields().size() == 3 && near(lines->timeMax(), 2.0f, 1e-6f), "and through a frame appended to it");
            check(lines->series() == fields, "they hold the series itself");
            check(lines->setFields({slow, fast}, {0.0f, 5.0f}) && !lines->series() && lines->fields().size() == 2 &&
                      near(lines->timeMax(), 5.0f, 1e-6f),
                "snapshots given directly take the series' place");
            engine->update(frame);
            check(lines->series() == fields && lines->fields().size() == 3, "until the timeSeries hands it over again");
            lines->setSeries(nullptr);
            check(lines->fields().empty() && near(lines->timeMax(), 0.0f, 1e-6f), "no series: nothing to trace");
        }
        const TypeDesc* type = PropertyRegistry::instance().type("timeSeries");
        check(type && type->removeFrom(*e) && type->resolve(*e) == nullptr && slice->volume() != nullptr,
            "removed, the others keep what they had");
    }

    std::cout << "\nsensors as instances\n";
    {
        // Three sensors along x reading 0, 5 and 10 at t = 0, and 10, 5 and 0 at t = 1.
        SensorDataSet sensors;
        for (int i = 0; i < 3; ++i) {
            SensorDescriptor sensor;
            sensor.id = "s" + std::to_string(i);
            sensor.position = {static_cast<float>(i) * 10.0f, 2.0f, -3.0f};
            sensor.timeSeries.addSample(0.0, {5.0f * static_cast<float>(i), 0, 0, 0});
            sensor.timeSeries.addSample(1.0, {10.0f - 5.0f * static_cast<float>(i), 0, 0, 0});
            sensors.addSensor(std::move(sensor));
        }
        SensorGlyphParams params;
        params.glyphType = SensorGlyphType::Sphere;
        params.glyphScale = 2.0f;
        params.valueMax = 10.0f;
        params.transferFn.addStop(0.0f, {0.0f, 0.0f, 1.0f, 1.0f});
        params.transferFn.addStop(1.0f, {1.0f, 0.0f, 0.0f, 1.0f});
        GraphicsDevice* device = engine->graphicsDevice().get();
        InstancedSensorGlyphResult glyphs = createInstancedSensorGlyphs(sensors, 0.0, params, device);
        Entity* e = addEntity(*engine, "Sensors");
        std::unique_ptr<MeshInstance> instance(createInstancedSensorGlyphInstance(glyphs, e));
        const auto record = [&](const size_t i, const size_t offset) {
            const auto& bytes = glyphs.instanceBuffer->storage();
            float v = std::numeric_limits<float>::quiet_NaN();
            if (bytes.size() >= (i + 1) * 80) std::memcpy(&v, bytes.data() + i * 80 + offset, sizeof(v));
            return v;
        };
        check(instance && instance->instancingCount() == 3 && glyphs.instanceCount == 3 && glyphs.mesh && instance->mesh() == glyphs.mesh.get(),
            "three sensors: one mesh instance, drawn three times");
        check(near(record(2, 48), 20.0f, 1e-6f) && near(record(2, 52), 2.0f, 1e-6f) && near(record(2, 56), -3.0f, 1e-6f),
            "each instance at its sensor");
        check(near(record(0, 64), 0.0f, 1e-5f) && near(record(0, 72), 1.0f, 1e-5f) && near(record(2, 64), 1.0f, 1e-5f) &&
                  near(record(2, 72), 0.0f, 1e-5f),
            "coloured by its reading");
        if (instance) {
            const BoundingBox b = instance->aabb();
            check(near(b.center().getX(), 10.0f, 1e-3f) && near(b.halfExtents().getX(), 11.0f, 1e-3f) && near(b.center().getY(), 2.0f, 1e-3f),
                "bounded around all of them");
        }
        updateInstancedSensorGlyphs(glyphs, sensors, 1.0, params);
        check(near(record(0, 64), 1.0f, 1e-5f) && near(record(2, 72), 1.0f, 1e-5f) && near(record(2, 48), 20.0f, 1e-6f),
            "a later time recolours them where they stand");
        SensorDataSet none;
        const InstancedSensorGlyphResult empty = createInstancedSensorGlyphs(none, 0.0, params, device);
        check(empty.instanceCount == 0 && createInstancedSensorGlyphInstance(empty, e) == nullptr &&
                  createInstancedSensorGlyphs(sensors, 0.0, params, nullptr).instanceCount == 0,
            "no sensors or no device: nothing to draw");
    }

    std::cout << "\nnon-finite settings\n";
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        Entity* e = addEntity(*engine, "Finite");
        auto* iso = added<Isosurface>(*e, "isosurface");
        iso->setVolume(ramp());
        iso->setIsovalue(0.25f);
        engine->update(frame);
        const uint64_t extractions = iso->extractionCount();
        iso->setIsovalue(nan);
        iso->setReduction(nan);
        iso->setClipMin(Vector3(nan, 0.0f, 0.0f));
        iso->setClipMax(Vector3(1.0f, inf, 1.0f));
        write(*e, "isosurface.isovalue", nan);
        engine->update(frame);
        engine->update(frame);
        check(iso->isovalue() == 0.25f && iso->reduction() == 0.0f && iso->clipMax().getY() == 1.0f,
            "an isosurface ignores non-finite values");
        check(iso->extractionCount() == extractions && drawnMesh(*e) != nullptr, "and does not extract again every frame");

        Entity* s = addEntity(*engine, "FiniteSlice");
        auto* slice = added<Slice>(*s, "slice");
        slice->setVolume(ramp());
        engine->update(frame);
        const uint64_t computes = slice->computeCount();
        slice->setWindowMin(nan);
        slice->setWindowMax(-inf);
        slice->setPosition(Vector3(nan, nan, nan));
        slice->setContourWidth(nan);
        engine->update(frame);
        engine->update(frame);
        check(slice->autoWindow() && slice->computeCount() == computes, "a slice ignores them too, its window still automatic");

        Entity* v = addEntity(*engine, "FiniteVolume");
        auto* cloud = added<VolumeRender>(*v, "volumeRender");
        cloud->setIsovalue(1.5f);
        cloud->setIsovalue(nan);
        cloud->setDensity(nan);
        cloud->setWindowMin(nan);
        VolumeRender::ChannelLook look = cloud->channelLook(1);
        look.isovalue = nan;
        look.density = inf;
        check(cloud->isovalue() == 1.5f && std::isfinite(cloud->density()) && cloud->autoWindow() && cloud->setChannelLook(1, look) &&
                  cloud->channelLook(1).isovalue == 0.0f && cloud->channelLook(1).density == 4.0f,
            "and a volume render, in its own settings and a channel's look");
    }

    std::cout << "\na volume render without a volume\n";
    {
        Entity* e = addEntity(*engine, "Cloud");
        auto* cloud = added<VolumeRender>(*e, "volumeRender");
        cloud->setIsosurface(true);
        cloud->setVolume(ramp());
        engine->update(frame);
        auto* render = e->findComponent<RenderComponent>();
        check(render && render->meshInstances().size() == 1 && render->meshInstances()[0]->visible(), "with a volume it draws");
        cloud->setVolume(nullptr);
        engine->update(frame);
        check(render->meshInstances().size() == 1 && !render->meshInstances()[0]->visible(),
            "the volume taken away, nothing is drawn: not the old isosurface either");
        cloud->setVolume(ramp());
        engine->update(frame);
        check(!render->meshInstances().empty() && render->meshInstances()[0]->visible(), "given one again, it draws again");
    }

    std::cout << "\nGPU representations of data that cannot have one\n";
    {
        GraphicsDevice* device = engine->graphicsDevice().get();
        const DataHandle<Volume3D> none;
        const DataHandle<Volume3D> empty(std::make_shared<Volume3D>());
        const DataHandle<Volume3D> full(ramp());
        check(none.gpu<VolumeTexture3D>(device) == nullptr && empty.gpu<VolumeTexture3D>(device) == nullptr &&
                  !none.valid() && full.gpu<VolumeTexture3D>(nullptr) == nullptr,
            "no data, an invalid volume or no device: a null representation, not a crash");
        const VolumeTexture3D* texture = full.gpu<VolumeTexture3D>(device);
        check(texture && texture->texture && full.gpu<VolumeTexture3D>(device) == texture && full.hasUpToDate<VolumeTexture3D>(),
            "a valid volume has one, made once");
    }

    std::cout << "\none upload of a volume for every component drawing it\n";
    {
        GraphicsDevice* device = engine->graphicsDevice().get();
        const size_t before = sharedVolumeTextureCount();
        std::shared_ptr<Volume3D> data = ramp();
        std::shared_ptr<const Volume3D> volume = data;
        {
            const auto first = sharedVolumeTexture(volume, device);
            const auto again = sharedVolumeTexture(volume, device);
            const auto other = sharedVolumeTexture(ramp(), device);
            check(first && first->texture && again == first && other && other != first && sharedVolumeTextureCount() == before + 2,
                "asked for twice, a volume is uploaded once; another volume has its own");
            data->touch();
            const auto newer = sharedVolumeTexture(volume, device);
            check(newer && newer != first && sharedVolumeTexture(volume, device) == newer, "a new version is uploaded anew, once");
            check(sharedVolumeTexture(nullptr, device) == nullptr && sharedVolumeTexture(volume, nullptr) == nullptr &&
                      sharedVolumeTexture(std::make_shared<Volume3D>(), device) == nullptr,
                "no volume, no device or an invalid volume: none");
        }
        check(sharedVolumeTextureCount() == before, "let go of by all, they are freed");
        {
            const auto small = uploadVolumeTexture(volume, device);
            check(small.wait_for(std::chrono::seconds(0)) == std::future_status::ready, "a small volume is uploaded at once");
            check(uploadVolumeTexture(nullptr, device).get() == nullptr, "no volume: none");

            auto large = std::make_shared<Volume3D>();
            large->resize({512, 512, 128});
            large->touch();
            auto pending = uploadVolumeTexture(large, device);
            const auto uploaded = pending.get();
            check(uploaded && uploaded->texture && sharedVolumeTexture(large, device) == uploaded,
                "a large volume, uploaded in the background, is the texture the components find");
            check(uploadVolumeTexture(large, device).get() == uploaded, "and is not uploaded again");
        }
        check(sharedVolumeTextureCount() == before, "those are freed too");

        Entity* a = addEntity(*engine, "SharedSlice");
        Entity* b = addEntity(*engine, "SharedCloud");
        Entity* c = addEntity(*engine, "SharedSlice2");
        auto* slice = added<Slice>(*a, "slice");
        auto* cloud = added<VolumeRender>(*b, "volumeRender");
        auto* second = added<Slice>(*c, "slice");
        slice->setVolume(volume);
        cloud->setVolume(volume);
        second->setVolume(volume);
        engine->update(frame);
        check(slice->activeMode() == Slice::Mode::Gpu && sharedVolumeTextureCount() == before + 1,
            "two slices and a volume render of one volume: one texture");
        data->at(0, 0, 0) = -0.5f;
        data->touch();
        engine->update(frame);
        check(sharedVolumeTextureCount() == before + 1, "the volume edited: one new texture for all three, the old one freed");
        slice->setVolume(ramp());
        engine->update(frame);
        check(sharedVolumeTextureCount() == before + 2, "one of them given another volume: its own texture");
        slice->setVolume(nullptr);
        second->setVolume(nullptr);
        cloud->setVolume(nullptr);
        engine->update(frame);
        check(sharedVolumeTextureCount() == before, "all without a volume: nothing kept");
    }

    std::cout << "\ncomponents sharing an entity\n";
    {
        const TypeDesc* sliceType = PropertyRegistry::instance().type("slice");
        const TypeDesc* isoType = PropertyRegistry::instance().type("isosurface");
        Entity* e = addEntity(*engine, "Shared");
        auto* slice = added<Slice>(*e, "slice");
        auto* iso = added<Isosurface>(*e, "isosurface");
        slice->setVolume(ramp());
        iso->setVolume(ramp());
        iso->setIsovalue(0.25f);
        engine->update(frame);
        auto* render = e->findComponent<RenderComponent>();
        check(render && render->meshInstances().size() == 2, "a slice and an isosurface each draw their own mesh");
        // An instance neither of them made.
        render->addMeshInstance(std::make_unique<MeshInstance>(render->meshInstances()[0]->meshShared(),
            std::make_shared<StandardMaterial>(), e));
        iso->setIsovalue(0.5f);
        slice->setPosition(Vector3(0.25f, 0.25f, 0.25f));
        engine->update(frame);
        check(render->meshInstances().size() == 3, "drawing again, each replaces only its own");

        const auto visible = [render] {
            int count = 0;
            for (const MeshInstance* instance : render->meshInstances()) count += instance->visible() ? 1 : 0;
            return count;
        };
        check(isoType->removeFrom(*e) && e->script() && e->script()->get("slice") == slice && visible() == 2,
            "removing the isosurface leaves the slice's script and the other meshes");
        engine->update(frame);
        check(visible() == 2 && sliceType->resolve(*e) == slice, "and they stay through the next frame");
        check(isoType->resolve(*e) == nullptr && !isoType->removeFrom(*e),
            "removed beside a sibling, the isosurface is gone to the table");
        check(isoType->addTo(*e) && visible() == 3 && isoType->resolve(*e) == iso, "added again, the isosurface is back");

        Entity* f = addEntity(*engine, "Alone");
        auto* own = static_cast<RenderComponent*>(f->addComponent<RenderComponent>());
        auto* only = added<Isosurface>(*f, "isosurface");
        only->setVolume(ramp());
        only->setIsovalue(0.25f);
        engine->update(frame);
        own->addMeshInstance(std::make_unique<MeshInstance>(own->meshInstances()[0]->meshShared(),
            std::make_shared<StandardMaterial>(), f));
        check(isoType->removeFrom(*f) && !f->script() && f->findComponent<RenderComponent>() == own &&
                  own->meshInstances().size() == 1,
            "the only script goes with its script component, taking just its own mesh");
    }

    std::cout << "\na scalar derived from a vector field\n";
    {
        // u = 2 (-y, x, 0): rigid rotation, so Q = 4 and lambda2 = -4 everywhere (central
        // differences are exact on a linear field). u = (x, -y, 0): a saddle stretching x at rate
        // 1, so the FTLE at its fixed point is 1 for any T.
        const auto linear = [](const float a, const float b, const float c, const float d) {
            auto f = std::make_shared<VectorField3D>();
            f->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
            f->resize({9, 9, 9});
            for (int z = 0; z < 9; ++z)
                for (int y = 0; y < 9; ++y)
                    for (int x = 0; x < 9; ++x) {
                        const float px = -1.0f + x / 4.0f, py = -1.0f + y / 4.0f;
                        f->at(x, y, z) = {a * px + b * py, c * px + d * py, 0.0f};
                    }
            f->touch();
            return f;
        };
        Entity* e = addEntity(*engine, "Derived");
        auto* derived = added<DerivedField>(*e, "derivedField");
        auto* slice = added<Slice>(*e, "slice");
        auto* surface = added<Isosurface>(*e, "isosurface");
        if (!check(derived && slice && surface, "the property table gives an entity a derivedField beside a slice and an isosurface")) {
            engine->destroy();
            return finish("field-components");
        }
        derived->setField(linear(0.0f, -2.0f, 2.0f, 0.0f));
        derived->computeNow();
        const auto q = derived->volume();
        check(q && slice->volume() == q && surface->volume() == q && q->dims == Vec3i{9, 9, 9} && q->quantity == "Q criterion",
            "Q goes to the slice and the isosurface");
        check(near(read<float>(*e, "derivedField.valueMin"), 4.0f, 1e-3f) && near(read<float>(*e, "derivedField.valueMax"), 4.0f, 1e-3f),
            "rigid rotation at 2: Q = 4 everywhere");
        check(near(surface->isovalue(), 0.4f, 1e-4f), "the isosurface is set a tenth of the way to the strongest vortex");

        check(write(*e, "derivedField.quantity", static_cast<int>(DerivedField::Quantity::Lambda2)), "lambda2 is picked through the property table");
        derived->computeNow();
        check(derived->volume() != q && near(derived->valueMin(), -4.0f, 1e-3f) && near(surface->isovalue(), -0.4f, 1e-4f),
            "lambda2 = -4, the isosurface at -0.4");

        // Through the frame loop: computed on a worker, handed out when done.
        write(*e, "derivedField.quantity", static_cast<int>(DerivedField::Quantity::FtleForward));
        write(*e, "derivedField.ftleTime", 0.5f);
        derived->setField(linear(1.0f, 0.0f, 0.0f, -1.0f));
        const auto before = derived->volume();
        bool started = false;
        for (int i = 0; i < 2000 && (derived->volume() == before); ++i) {
            engine->update(frame);
            started = started || read<bool>(*e, "derivedField.computing");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        const auto ftle = derived->volume();
        check(started && ftle != before && slice->volume() == ftle && ftle->quantity == "FTLE (forward)",
            "FTLE is computed on a worker and handed out by an update");
        check(ftle && ftle->dims == Vec3i{9, 9, 9} && near(ftle->at(4, 4, 4), 1.0f, 0.02f),
            "at the saddle's fixed point, the stretching rate: " + std::to_string(ftle ? ftle->at(4, 4, 4) : 0.0f));
        engine->update(frame);
        check(!derived->computing() && derived->volume() == ftle, "and not again while nothing changes");

        // Beside a data set: its vector feeds this, and this takes its scalar's place.
        Entity* d = addEntity(*engine, "Derived from a set");
        auto* source = added<DataSetSource>(*d, "dataSet");
        auto* fromSet = added<DerivedField>(*d, "derivedField");
        auto* setSlice = added<Slice>(*d, "slice");
        auto set = std::make_shared<DataSet>();
        set->set("pressure", ramp());
        set->set("velocity", std::const_pointer_cast<const VectorField3D>(linear(0.0f, -2.0f, 2.0f, 0.0f)));
        source->setDataSet(set);
        engine->update(frame);
        fromSet->computeNow();
        engine->update(frame);
        check(fromSet->field() == set->vector("velocity") && setSlice->volume() == fromSet->volume() &&
                  read<std::string>(*d, "dataSet.activeScalar").empty(),
            "beside a dataSet: fed its vector, shown in its scalar's place");
    }

    std::cout << "\nsurface LIC on a slice\n";
    {
        Entity* e = addEntity(*engine, "LicSlice");
        auto* slice = added<Slice>(*e, "slice");
        auto wind = std::make_shared<VectorField3D>();
        wind->domain = {{-1.0f, -2.0f, -1.0f}, {1.0f, 2.0f, 1.0f}};
        wind->resize({5, 5, 5});
        for (Vec3f& v : wind->values) v = {1.0f, 0.0f, 0.0f};
        wind->touch();
        slice->setVolume(ramp());
        slice->setLicField(wind);
        engine->update(frame);
        check(slice->activeMode() == Slice::Mode::Gpu && slice->licCount() == 0, "with a field but no strength, no LIC is made");
        check(write(*e, "slice.licStrength", 0.8f) && write(*e, "slice.licResolution", 128), "a strength and a resolution");
        engine->update(frame);
        check(slice->licCount() == 1 && slice->licWidth() == 64 && slice->licHeight() == 128,
            "one image over the cut, square pixels: " + std::to_string(slice->licWidth()) + " x " + std::to_string(slice->licHeight()));
        engine->update(frame);
        check(slice->licCount() == 1, "not made again while nothing changes");
        write(*e, "slice.position", Vector3(0.5f, 0.5f, 0.25f));
        engine->update(frame);
        check(slice->licCount() == 2, "moving the plane makes a new one");
        wind->touch();
        engine->update(frame);
        check(slice->licCount() == 3, "and so does a changed field");
        slice->setLicField(nullptr);
        engine->update(frame);
        check(slice->licCount() == 3 && slice->activeMode() == Slice::Mode::Gpu, "without a field the slice is drawn plain");
    }

    std::cout << "\nsurface LIC on an isosurface\n";
    {
        Entity* e = addEntity(*engine, "LicIsosurface");
        auto* surface = added<Isosurface>(*e, "isosurface");
        auto wind = std::make_shared<VectorField3D>();
        wind->domain = {{-1.0f, -2.0f, -1.0f}, {1.0f, 2.0f, 1.0f}};
        wind->resize({5, 5, 5});
        for (Vec3f& v : wind->values) v = {1.0f, 1.0f, 0.0f};
        wind->touch();
        surface->setVolume(ramp());
        surface->setIsovalue(0.0f);
        surface->setLicField(wind);
        engine->update(frame);
        const auto chunked = [&] { return surface->drawnMaterial()->shaderChunkOverrides().contains("forward-fragment-user"); };
        check(surface->triangleCount() > 0 && !surface->licDrawn() && !surface->licComputing() && !chunked(),
            "with a field but no strength, the surface is plain");
        check(write(*e, "isosurface.licStrength", 0.7f) && write(*e, "isosurface.licResolution", 32), "a strength and a resolution");
        surface->computeLicNow();
        check(surface->licCount() == 1 && surface->licDrawn() && chunked(), "a LIC volume, drawn through the material's chunk");
        const uint64_t extracted = surface->extractionCount();
        surface->setIsovalue(0.5f);
        engine->update(frame);
        check(surface->extractionCount() == extracted + 1 && surface->licCount() == 1 && surface->licDrawn(),
            "a new isovalue keeps the LIC volume");
        write(*e, "isosurface.licStrength", 0.3f);
        engine->update(frame);
        check(surface->licCount() == 1 && surface->licDrawn(), "nor does a new strength make one");

        wind->touch();
        bool started = false;
        for (int i = 0; i < 2000 && surface->licCount() == 1; ++i) {
            engine->update(frame);
            started = started || read<bool>(*e, "isosurface.licComputing");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        check(started && surface->licCount() == 2 && surface->licDrawn(), "a changed field is made again on a worker, drawn when done");

        write(*e, "isosurface.licStrength", 0.0f);
        engine->update(frame);
        check(!surface->licDrawn() && !chunked(), "strength 0 takes the chunk away");
        write(*e, "isosurface.licStrength", 0.5f);
        surface->computeLicNow();
        check(surface->licCount() == 3 && surface->licDrawn() && chunked(), "and back");
        surface->setLicField(nullptr);
        engine->update(frame);
        check(!surface->licDrawn() && !chunked(), "without a field, plain again");
    }

    std::cout << "\nparticles and streaklines\n";
    {
        // Steady, along x at 1 over [-1, 1]^3.
        const auto wind = std::make_shared<VectorField3D>();
        wind->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        wind->resize({9, 9, 9});
        for (Vec3f& v : wind->values) v = {1.0f, 0.0f, 0.0f};
        wind->touch();

        Entity* e = addEntity(*engine, "Particles");
        auto* particles = added<Particles>(*e, "particles");
        if (!check(particles, "the property table gives an entity particles")) {
            engine->destroy();
            return finish("field-components");
        }
        particles->setPlaying(false);
        particles->setField(wind);
        particles->setSeeds({{-0.9f, 0.0f, 0.0f}});
        write(*e, "particles.emitRate", 10.0f);
        write(*e, "particles.lifetimeMin", 100.0f);
        write(*e, "particles.lifetimeMax", 100.0f);
        engine->update(frame);
        check(particles->particleCount() == 0, "paused, nothing is emitted");
        particles->step(0.5f);
        check(read<int>(*e, "particles.particleCount") == 5 && particles->ownsRenderComponent() &&
                  e->findComponent<RenderComponent>()->meshInstances().size() == 1,
            "half a time unit at 10 a unit: 5 particles, drawn as one set of instances");
        particles->step(1.0f);
        check(particles->particleCount() == 15 && particles->emittedCount() == 15, "15 after another unit, none lost yet");
        particles->step(1.0f);
        check(particles->emittedCount() == 25 && particles->particleCount() == 25, "the first ones respawn at their seed, so none die");
        write(*e, "particles.boundary", static_cast<int>(Particles::Boundary::Kill));
        write(*e, "particles.emitRate", 0.0f);
        particles->step(1.0f);
        check(particles->particleCount() > 0 && particles->particleCount() < 25,
            "with kill and no emission, those leaving the box die: " + std::to_string(particles->particleCount()));
        particles->setPlaying(true);
        const float before = particles->time();
        engine->update(frame);
        check(near(particles->time() - before, frame, 1e-6f), "playing, a frame moves them a frame of field time");
        particles->reset();
        check(particles->particleCount() == 0 && particles->time() == 0.0f, "reset clears them");
        particles->setField(nullptr);
        engine->update(frame);
        check(particles->particleCount() == 0 && e->findComponent<RenderComponent>()->meshInstances().empty(),
            "without a field, nothing is drawn");

        Entity* s = addEntity(*engine, "Streaklines");
        auto* streaks = added<Streaklines>(*s, "streaklines");
        if (!check(streaks, "the property table gives an entity streaklines")) {
            engine->destroy();
            return finish("field-components");
        }
        check(streaks->setFields({wind, wind}, {0.0f, 1.0f}), "a steady series of two snapshots");
        streaks->setSeeds({{-0.9f, 0.0f, 0.0f}});
        write(*s, "streaklines.releaseCount", 11);
        write(*s, "streaklines.time", 1.0f);
        engine->update(frame);
        const auto& line = streaks->lines();
        check(streaks->lineCount() == 1 && line.lines.size() == 1 && line.lines[0].vertices.size() == 11,
            "one line of 11 particles");
        if (streaks->lineCount() == 1 && line.lines[0].vertices.size() == 11) {
            const auto& v = line.lines[0].vertices;
            check(near(v.front().position[0], -0.9f, 1e-5f) && near(v.back().position[0], 0.1f, 1e-4f) &&
                      near(v[5].position[0], -0.4f, 1e-4f) && near(v.back().time, 1.0f, 1e-5f),
                "from the seed to where the first release has got to, aged 0 to 1");
        }
        write(*s, "streaklines.time", 0.25f);
        engine->update(frame);
        check(streaks->lineCount() == 1 && near(streaks->lines().lines[0].vertices.back().position[0], -0.65f, 1e-4f),
            "scrubbed back: a shorter streak");
        write(*s, "streaklines.time", 1.0f);
        write(*s, "streaklines.duration", 2.0f);
        engine->update(frame);
        check(near(streaks->lines().lines[0].vertices.back().position[0], 0.1f, 1e-4f), "a duration past the series' start is cut to it");
        streaks->setSeeds({{0.8f, 0.0f, 0.0f}});
        engine->update(frame);
        check(streaks->lineCount() == 1 && streaks->endCount(LineEnd::LeftDomain) == 1 &&
                  streaks->lines().lines[0].vertices.back().position[0] <= 1.0f,
            "particles carried out of the box end the line");
        write(*s, "streaklines.playing", true);
        write(*s, "streaklines.time", 0.0f);
        engine->update(0.5f);
        check(near(streaks->time(), 0.01f, 1e-5f), "playing: the series in 10 s by default, a long frame counted as 0.1 s");
    }

    std::cout << "axes of an unevenly scaled box\n";
    {
        // 20 degrees by 10 by 4000 m, drawn 10 x 5 x 2: ticks are 2% of the 10.
        Entity* data = addEntity(*engine, "Ocean");
        Entity* axesEntity = addEntity(*engine, "Axes");
        auto* shell = added<Isosurface>(*data, "isosurface");
        auto* axes = added<VolumeAxes>(*axesEntity, "volumeAxes");
        auto ocean = std::make_shared<Volume3D>();
        ocean->dims = {2, 2, 2};
        ocean->data.assign(8, 0.0f);
        ocean->domain = {{0, 0, 0}, {20, 10, 4000}};
        ocean->touch();
        if (check(shell && axes, "the property table gives entities isosurface and volumeAxes")) {
            shell->setVolume(ocean);
            shell->setIsovalue(1.0f);
            data->setLocalScale(Vector3(0.5f, 0.5f, 0.0005f));
            axes->setSource(data->id());
            axes->setTickLength(0.02f);
            engine->update(frame);
            auto* immediate = engine->scene()->immediate();
            immediate->clear();
            engine->update(frame);
            auto& lines = immediate->batch(LAYERID_IMMEDIATE, true);
            int ticks = 0, edges = 0, others = 0;
            const float* v = lines.vertices();
            constexpr size_t stride = LineWriter::kFloatsPerVertex;
            for (size_t i = 0; i + 1 < lines.vertexCount(); i += 2) {
                const float* a = v + i * stride;
                const float* b = a + stride;
                const float length = std::hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
                if (near(length, 0.2f, 1e-3f)) ++ticks;
                else if (near(length, 10.0f, 1e-3f) || near(length, 5.0f, 1e-3f) || near(length, 2.0f, 1e-3f)) ++edges;
                else ++others;
            }
            check(edges == 12 && ticks > 6 && others == 0, "every tick is as long as drawn, along each axis");
        }
    }

    engine->destroy();
    return finish("field-components");
}
