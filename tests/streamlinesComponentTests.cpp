// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 12.11.2026
//
// The streamlines component on a real engine with the engine's null graphics device, reached by name
// through the property table as the C API and Julia reach it. What it must and must not redo:
// a change to the field, the seeds or the tracing retraces; the radius and colouring rebuild the
// tubes from the lines already traced; gloss and a frame with nothing changed cost neither.
//
// The field is the rotation (-y, x, 0) over [-1, 1]^3: every streamline is a circle about the z
// axis, at speed equal to its radius, and the tubes' vertex colours show the speed's mapping.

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
#include "viz/components/streamlines.h"
#include "viz/components/vizTypes.h"
#include "viz/volume.h"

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

    std::shared_ptr<VectorField3D> rotationField(const float scale = 1.0f)
    {
        auto f = std::make_shared<VectorField3D>();
        f->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        f->resize({21, 21, 21});
        for (int z = 0; z < 21; ++z) {
            for (int y = 0; y < 21; ++y) {
                for (int x = 0; x < 21; ++x) {
                    const float px = -1.0f + x / 10.0f, py = -1.0f + y / 10.0f;
                    f->at(x, y, z) = {-scale * py, scale * px, 0.0f};
                }
            }
        }
        f->touch();
        return f;
    }

    bool write(Entity& e, const std::string& name, const PropertyValue& value)
    {
        return PropertyRegistry::instance().set(e, name, value) == PropertyStatus::Ok;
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
    const TypeDesc* type = registry.type("streamlines");
    if (!check(type != nullptr && type->isComponent(), "registerVizTypes adds the \"streamlines\" component type")) {
        return finish("streamlines-component");
    }
    check(type->property("seedCount") && type->property("radius") && type->property("transferFunction") &&
              type->property("lineCount") && type->property("lineCount")->readOnly(),
        "with its properties, the counts read-only");

    auto engine = makeEngine();
    engine->start();

    std::cout << "\ntracing\n";
    Entity* e = addEntity(*engine, "Lines");
    check(type->addTo(*e), "the table's addTo gives the entity streamlines");
    auto* lines = dynamic_cast<Streamlines*>(e->script() ? e->script()->get("streamlines") : nullptr);
    if (!check(lines != nullptr, "a script on its script component")) {
        engine->destroy();
        return finish("streamlines-component");
    }
    engine->update(frame);
    check(lines->lineCount() == 0 && lines->traceCount() == 0, "with no field it traces nothing");

    auto field = rotationField();
    lines->setField(field);
    lines->setSeeds({{0.25f, 0.0f, 0.0f}, {0.75f, 0.0f, 0.3f}});
    engine->update(frame);
    check(lines->lineCount() == 2 && lines->traceCount() == 1, "two seeds, two lines, one trace");
    bool circles = true;
    for (const auto& line : lines->lines().lines) {
        const float r = line.seedIndex == 0 ? 0.25f : 0.75f;
        for (const auto& v : line.vertices) {
            const float radius = std::sqrt(v.position[0] * v.position[0] + v.position[1] * v.position[1]);
            circles = circles && near(radius, r, 0.01f) && near(v.speed, r, 0.01f);
        }
    }
    check(circles, "each a circle about the z axis, at the seed's radius, its speed the radius");
    {
        // The small circle closes where it started, once round: its circumference over the step
        // (0.004 of the box's longest side, 2), about 196 points, not 500 steps each way. The
        // large one needs 589 steps to go round, more than maxSteps (500) each way, so it never
        // reaches its seed: 500 steps both ways.
        const Polyline3D* small = nullptr;
        const Polyline3D* large = nullptr;
        for (const auto& line : lines->lines().lines) {
            (line.seedIndex == 0 ? small : large) = &line;
        }
        const bool closed = small && small->vertices.front().position == small->vertices.back().position &&
                            std::abs(static_cast<float>(small->vertices.size()) - 2.0f * 3.14159265f * 0.25f / 0.008f) < 3.0f;
        check(closed, "a circle closes where it started, going round once");
        check(large && large->vertices.size() == 1001, "one longer than maxSteps runs to maxSteps both ways");
    }
    check(near(lines->lineSpeedMin(), 0.25f, 0.01f) && near(lines->lineSpeedMax(), 0.75f, 0.01f),
        "the speed range spans both");
    check(lines->endCount(LineEnd::Closed) == 1 && lines->endCount(LineEnd::StepLimit) == 2 &&
              lines->endCount(LineEnd::NotTraced) == 1 && lines->endCount(LineEnd::LeftDomain) == 0,
        "why they end is counted: one closed (its other way not gone), the long one out of steps both ways");
    check(lines->linesEnding(LineEnd::Closed) == std::vector<uint32_t>{0} &&
              lines->linesEnding(LineEnd::StepLimit) == std::vector<uint32_t>{1} && lines->linesEnding(LineEnd::Stalled).empty(),
        "and which lines they are is told by seed index");
    {
        int closedProperty = -1;
        PropertyValue value;
        if (registry.get(*e, "streamlines.endsClosed", value) == PropertyStatus::Ok) {
            if (const int* held = std::get_if<int>(&value)) closedProperty = *held;
        }
        check(closedProperty == 1, "the counts are properties (streamlines.endsClosed)");
    }
    check(drawnMesh(*e) != nullptr && lines->ownsRenderComponent(), "drawn as tubes through a render component it added");

    std::cout << "\nwhat costs what\n";
    engine->update(frame);
    check(lines->traceCount() == 1 && lines->buildCount() == 1, "a frame with nothing changed costs nothing");
    check(write(*e, "streamlines.gloss", 0.9f), "gloss is set by name");
    engine->update(frame);
    check(lines->traceCount() == 1 && lines->buildCount() == 1, "and changes the material alone");
    check(write(*e, "streamlines.radius", 0.01f) && write(*e, "streamlines.colorBy", static_cast<int>(Streamlines::ColorBy::Solid)),
        "radius and colorBy are set by name (an enum by its value)");
    engine->update(frame);
    check(lines->traceCount() == 1 && lines->buildCount() == 2, "and rebuild the tubes without retracing");
    check(write(*e, "streamlines.stepSize", 0.002f), "stepSize is set by name");
    engine->update(frame);
    check(lines->traceCount() == 2, "and retraces");
    field->touch();
    engine->update(frame);
    check(lines->traceCount() == 3, "as does a field touched in place");

    std::cout << "\nthe speed window\n";
    check(lines->autoRange() && near(lines->speedMax(), 0.75f, 0.01f), "by default it follows the lines");
    check(write(*e, "streamlines.speedMax", 2.0f) && !lines->autoRange() && near(lines->speedMin(), 0.25f, 0.01f),
        "setting one end turns that off, keeping the other where it was");

    std::cout << "\nseeding\n";
    lines->setSeeds({});
    check(write(*e, "streamlines.seedCount", 30), "seedCount is set by name");
    engine->update(frame);
    check(lines->lineCount() >= 28 && lines->lineCount() <= 30, "with no seeds given it seeds the box");
    check(write(*e, "streamlines.direction", static_cast<int>(Streamlines::Direction::Forward)) &&
              write(*e, "streamlines.maxSteps", 20),
        "direction and maxSteps are set by name");
    engine->update(frame);
    bool short_ = true;
    for (const auto& line : lines->lines().lines) {
        short_ = short_ && line.vertices.size() <= 21;
    }
    check(short_, "forward only, at most maxSteps + 1 points a line");

    std::cout << "\ncoloured by a volume\n";
    {
        // The distance from the z axis over the field's box: along a circle about that axis it is
        // the circle's radius.
        auto radius = std::make_shared<Volume3D>();
        radius->domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        radius->resize({41, 41, 5});
        for (int z = 0; z < 5; ++z) {
            for (int y = 0; y < 41; ++y) {
                for (int x = 0; x < 41; ++x) {
                    const float px = -1.0f + x / 20.0f, py = -1.0f + y / 20.0f;
                    radius->at(x, y, z) = std::sqrt(px * px + py * py);
                }
            }
        }
        radius->quantity = "temperature";
        radius->unit = "K";
        radius->touch();

        lines->setSeeds({{0.25f, 0.0f, 0.0f}, {0.75f, 0.0f, 0.3f}});
        check(write(*e, "streamlines.colorBy", static_cast<int>(Streamlines::ColorBy::Volume)), "colorBy volume is set by name");
        engine->update(frame);
        check(lines->lineCount() == 2 && drawnMesh(*e) != nullptr && lines->lines().channels.empty(),
            "with no colour volume the lines are drawn (in the solid colour) and carry no channel");

        const auto traces = lines->traceCount();
        const auto builds = lines->buildCount();
        lines->setColorVolume(radius);
        engine->update(frame);
        const LineChannel* channel = lines->lines().channel("temperature");
        check(lines->traceCount() == traces && lines->buildCount() == builds + 1,
            "a colour volume rebuilds the tubes without retracing");
        check(channel && channel->unit == "K" && channel->values.size() == lines->lines().totalVertexCount(),
            "its values along the lines are a channel of them, named and in the unit the volume says");
        check(near(lines->lineValueMin(), 0.25f, 0.01f) && near(lines->lineValueMax(), 0.75f, 0.01f),
            "they span the two circles' radii (lineValueMin, lineValueMax)");
        bool perLine = channel != nullptr;
        for (size_t i = 0; channel && i < lines->lines().lines.size(); ++i) {
            const auto& line = lines->lines().lines[i];
            const float r = line.seedIndex == 0 ? 0.25f : 0.75f;
            const size_t first = lines->lines().firstVertexOf(i);
            for (size_t k = 0; k < line.vertices.size(); ++k) perLine = perLine && near(channel->values[first + k], r, 0.01f);
        }
        check(perLine, "each line's values are its own radius");

        std::cout << "\nthe value window\n";
        const ColorScale follows = lines->colorScale();
        check(follows.valid && follows.quantity == "temperature" && follows.unit == "K" && near(follows.min, 0.25f, 0.01f) &&
                  near(follows.max, 0.75f, 0.01f) && lines->valueAutoRange(),
            "by default the colours span what the lines meet, and colorScale says so, with the quantity and unit");
        engine->update(frame);
        check(lines->buildCount() == builds + 1, "following the lines costs no second build");
        check(write(*e, "streamlines.valueMax", 2.0f) && !lines->valueAutoRange() && near(lines->valueMin(), 0.25f, 0.01f),
            "setting one end turns that off, keeping the other where it was");
        check(write(*e, "streamlines.valueMin", 0.0f), "(and the other end)");
        engine->update(frame);
        const ColorScale held = lines->colorScale();
        check(lines->traceCount() == traces && lines->buildCount() == builds + 2 && held.min == 0.0f && held.max == 2.0f &&
                  near(lines->lineValueMin(), 0.25f, 0.01f),
            "the window holds at what was set, rebuilding without retracing; what the lines meet is still reported");
        lines->setSeeds({{0.5f, 0.0f, 0.0f}});
        engine->update(frame);
        check(near(lines->lineValueMax(), 0.5f, 0.01f) && lines->colorScale().max == 2.0f,
            "other lines meet other values, and the window stays: a colour keeps its value");
        check(write(*e, "streamlines.valueAutoRange", true) && near(lines->valueMax(), 0.5f, 0.01f), "set back to follow, it follows");
        lines->setSeeds({{0.25f, 0.0f, 0.0f}, {0.75f, 0.0f, 0.3f}});
        engine->update(frame);
        const auto tracesNow = lines->traceCount();
        const auto buildsNow = lines->buildCount();

        radius->touch();
        engine->update(frame);
        check(lines->traceCount() == tracesNow && lines->buildCount() == buildsNow + 1, "the volume touched in place rebuilds again");
        lines->setColorVolume(nullptr);
        engine->update(frame);
        check(drawnMesh(*e) != nullptr && lines->buildCount() == buildsNow + 2 && !lines->colorScale().valid,
            "and taken away, the lines are drawn solid again, with no colour scale to show");
    }

    std::cout << "\nremoved\n";
    check(type->removeFrom(*e) && !e->script() && !e->findComponent<RenderComponent>(),
        "removing it removes its script component and the render component it added");

    engine->destroy();
    return finish("streamlines-component");
}
