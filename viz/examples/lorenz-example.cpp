// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// Lorenz Attractor Streamlines
//
// The Lorenz system (dx/dt = s(y - x), dy/dt = x(r - z) - y, dz/dt = xy - bz; s = 10, r = 28,
// b = 8/3) sampled on a grid and drawn as stream tubes, as Inviwo's stream_tubes workspace does:
// seeded through the box, every line is drawn onto the butterfly. The lines are coloured by
// speed with a legend, share a selection (click a line to select it),
// and say why they ended.
//
//   Lorenz system -> VectorField3D -> streamlines (Selection) -> colorLegend, volumeAxes
//
// Forward in time the system contracts, so lines run until their steps are spent; backward it
// expands, so lines leave the box. The count of ends by reason, logged after every trace, shows
// it.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus    R  reset camera    ESC  quit
//   click a line   select it, or take it out of the selection
//   A  clear the selection                  O  hide / show the lines that left the box
//   K  colour by speed / time along the line
//   D  trace forward / both ways / backward
//   B  axes on / off
//

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/log.h"
#include "exampleApp.h"
#include "../components/colorLegend.h"
#include "../components/streamlines.h"
#include "../components/volumeAxes.h"
#include "../data/selection.h"
#include "../generators/vectorFieldGenerators3d.h"
#include "../types/lineEnd.h"

using namespace visutwin::canvas;

namespace
{
    /// The Lorenz system on a grid over the box that holds its attractor.
    std::shared_ptr<vis::VectorField3D> makeLorenzGrid(const int n)
    {
        const vis::fieldGenerators3d::LorenzParams params{.scale = 1.0f};
        auto field = std::make_shared<vis::VectorField3D>();
        field->domain = {{-25.0f, -30.0f, 0.0f}, {25.0f, 30.0f, 55.0f}};
        field->resize({n, n, n});
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const int index[3] = {i, j, k};
                    vis::Vec3f p;
                    for (int a = 0; a < 3; ++a) {
                        p[a] = field->domain.min[a] +
                               (field->domain.max[a] - field->domain.min[a]) * float(index[a]) / float(n - 1);
                    }
                    field->at(i, j, k) = vis::fieldGenerators3d::lorenzField(p, 0.0f, &params);
                }
            }
        }
        field->quantity = "velocity";
        // The system's own names for its three variables; they have no unit.
        field->axisNames = {"x", "y", "z"};
        field->touch();
        return field;
    }

    /// The drawn line passing nearest the ray, by its seed's index: nearest across the ray, and
    /// among those within `reach` of it the one nearest the eye. False when none is within reach.
    bool lineUnderRay(const vis::Streamlines& lines, const vis::Selection& selection, const Vector3& origin,
        const Vector3& direction, const float reach, uint32_t& seedIndex)
    {
        float best = std::numeric_limits<float>::max();
        bool found = false;
        for (const vis::Polyline3D& line : lines.lines().lines) {
            const auto seed = static_cast<uint32_t>(line.seedIndex);
            if (selection.isFiltered(seed)) {
                continue;
            }
            for (const vis::LineVertex3D& vertex : line.vertices) {
                const Vector3 to = Vector3(vertex.position[0], vertex.position[1], vertex.position[2]) - origin;
                const float along = to.dot(direction);
                if (along <= 0.0f) {
                    continue;
                }
                const float across = (to - direction * along).length();
                if (across <= reach && along < best) {
                    best = along;
                    seedIndex = seed;
                    found = true;
                }
            }
        }
        return found;
    }
}

int main()
{
    log::init();
    spdlog::info("*** VisuTwin Lorenz Streamlines Example Started ***");

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — Lorenz Attractor", .screen = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.3f, 0.3f, 0.35f, 1.0f), .exposure = 1.1f, .skyboxMip = 3, .skyboxIntensity = 0.12f});
    app->addKeyAndFillLights();

    // ── The field and its lines ─────────────────────────────────────────

    const std::shared_ptr<vis::VectorField3D> field = makeLorenzGrid(64);
    const auto selection = std::make_shared<vis::Selection>();

    Entity* linesEntity = nullptr;
    auto* lines = vis::example::addScriptEntity<vis::Streamlines>(app->engine(), "Lorenz", &linesEntity);
    if (!lines) {
        spdlog::error("No streamlines script");
        return 1;
    }
    lines->setField(field);
    lines->setSeedCount(48);
    lines->setSeedMin(Vector3(0.15f, 0.15f, 0.15f));
    lines->setSeedMax(Vector3(0.85f, 0.85f, 0.85f));
    lines->setDirection(vis::TracedLines::Direction::Forward);
    lines->setStepSize(0.004f);
    lines->setMaxSteps(1800);
    lines->setRadius(0.0035f);
    lines->setTransferFunction(1);      // plasma
    // A fixed window: the fastest stretches are the first of lines seeded far from the attractor,
    // several times anything on it, and would leave the butterfly itself in one colour.
    lines->setSpeedMin(0.0f);
    lines->setSpeedMax(150.0f);
    // The system's z is up; the engine's up is y.
    linesEntity->setLocalEulerAngles(-90.0f, 0.0f, 0.0f);
    lines->setSelection(selection);

    // ── The legend ──────────────────────────────────────────────────────

    auto* legend = vis::example::addScriptEntity<vis::ColorLegend>(app->engine(), "Legend");
    if (legend) {
        legend->setSource(linesEntity->id());
        legend->setTitle("speed");
        legend->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        legend->setFontSize(15);
        legend->setBarLength(260.0f);
        legend->setMargin(60.0f);
    }

    // ── The axes ────────────────────────────────────────────────────────

    // Along the field's box, in the system's own x, y and z (the field names them).
    auto* axes = vis::example::addScriptEntity<vis::VolumeAxes>(app->engine(), "Axes");
    if (axes) {
        axes->setSource(linesEntity->id());
        axes->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        axes->setFontSize(14);
        axes->setColor(Color(0.85f, 0.88f, 0.95f, 1.0f));
    }

    // ── Camera ──────────────────────────────────────────────────────────

    // The field's box as the entity turns it: (x, y, z) to (x, z, -y).
    const BoundingBox box(Vector3(0.0f, 27.5f, 0.0f), Vector3(25.0f, 27.5f, 30.0f));
    auto& camera = app->addOrbitCamera(box, Vector3(15.0f, 40.0f, 100.0f), 60.0f, 2.0f);
    camera.focusDistance = 95.0f;

    // ── Main loop ───────────────────────────────────────────────────────

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("Lines: click to select, A clear, O hide those that left the box, K colour, D direction, B axes");

    constexpr uint64_t kLeftBoxFilter = 1;      // this example's own filter in the selection
    bool hideLeft = false;
    uint64_t reported = 0;                      // the trace the end counts were last logged for
    float downX = 0.0f, downY = 0.0f;

    // The line under a point of the window, in window points.
    auto lineAt = [&](const float x, const float y, uint32_t& seedIndex) {
        if (!camera.camera || !camera.entity) {
            return false;
        }
        // The ray in the field's own coordinates, where the lines are: the entity's turn undone.
        const auto toField = [](const Vector3& v) { return Vector3(v.getX(), -v.getZ(), v.getY()); };
        const Vector3 eye = camera.entity->position();
        const Vector3 origin = toField(eye);
        const Vector3 direction = toField((camera.camera->screenToWorld(x, y, 1.0f) - eye).normalized());
        // Three tube radii across: easy to point at, still one line among its neighbours.
        return lineUnderRay(*lines, *selection, origin, direction, 3.0f * lines->radius() * 60.0f, seedIndex);
    };

    app->run(
        [&](const SDL_Event& event) {
            if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN && event.button.button == SDL_BUTTON_LEFT) {
                downX = event.button.x;
                downY = event.button.y;
                return false;
            }
            if (event.type == SDL_EVENT_MOUSE_BUTTON_UP && event.button.button == SDL_BUTTON_LEFT) {
                // A press and release in one place is a click; anything longer was an orbit.
                if (std::abs(event.button.x - downX) + std::abs(event.button.y - downY) < 4.0f) {
                    uint32_t seed = 0;
                    if (lineAt(event.button.x, event.button.y, seed)) {
                        selection->toggleSelected(seed);
                        spdlog::info("Line {} {}; {} selected", seed, selection->isSelected(seed) ? "selected" : "taken out",
                            selection->selected().count());
                    }
                }
                return false;
            }
            if (event.type != SDL_EVENT_KEY_DOWN) {
                return false;
            }
            switch (event.key.key) {
            case SDLK_A:
                selection->select({});
                spdlog::info("Selection cleared");
                return true;
            case SDLK_O:
                hideLeft = !hideLeft;
                selection->setFilter(kLeftBoxFilter, hideLeft ? lines->linesEnding(vis::LineEnd::LeftDomain) : std::vector<uint32_t>{});
                spdlog::info("Lines that left the box: {}", hideLeft ? "hidden" : "shown");
                return true;
            case SDLK_B:
                if (axes) {
                    axes->setEnabled(!axes->enabled());
                    spdlog::info("Axes: {}", axes->enabled() ? "on" : "off");
                }
                return true;
            case SDLK_K: {
                const bool byTime = lines->colorBy() == vis::TracedLines::ColorBy::Speed;
                lines->setColorBy(byTime ? vis::TracedLines::ColorBy::Time : vis::TracedLines::ColorBy::Speed);
                if (legend) {
                    legend->setTitle(byTime ? "distance along the line" : "speed");
                }
                spdlog::info("Coloured by {}", byTime ? "time along the line (its arc length)" : "speed");
                return true;
            }
            case SDLK_D: {
                using Direction = vis::TracedLines::Direction;
                const Direction next = lines->direction() == Direction::Forward ? Direction::Both
                                     : lines->direction() == Direction::Both ? Direction::Backward : Direction::Forward;
                lines->setDirection(next);
                spdlog::info("Traced {}", next == Direction::Forward ? "forward" : next == Direction::Both ? "both ways" : "backward");
                return true;
            }
            default:
                return false;
            }
        },
        [&](float) {
            if (lines->traceCount() == reported) {
                return;
            }
            reported = lines->traceCount();
            std::string ends;
            for (const vis::LineEnd reason : {vis::LineEnd::StepLimit, vis::LineEnd::LeftDomain, vis::LineEnd::SlowSample,
                     vis::LineEnd::Stalled, vis::LineEnd::Closed}) {
                if (const int count = lines->endCount(reason); count > 0) {
                    ends += (ends.empty() ? "" : ", ") + std::to_string(count) + " " + vis::lineEndName(reason);
                }
            }
            spdlog::info("{} lines, {} vertices, speed {:.1f} to {:.1f}; ends: {}", lines->lineCount(), lines->vertexCount(),
                lines->lineSpeedMin(), lines->lineSpeedMax(), ends.empty() ? "none" : ends);
            // The lines changed, so what left the box did too.
            if (hideLeft) {
                selection->setFilter(kLeftBoxFilter, lines->linesEnding(vis::LineEnd::LeftDomain));
            }
        });

    spdlog::info("*** VisuTwin Lorenz Streamlines Example Finished ***");
    return 0;
}
