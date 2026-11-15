// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// Hyperstreamlines Of A Stress Field
//
// A tensor field shown by lines: each follows one of the stress tensor's eigenvector fields (a
// principal stress direction), as a tube whose cross-section is an ellipse along the other two,
// as wide each way as that principal stress is large, and coloured by the principal stress it
// follows. One tube shows the whole tensor along it.
//
//   TensorField3D -> hyperstreamlines -> colorLegend
//                                     -> volumeAxes
//
// Two fields: the stress under a point load pressing on the surface of an elastic half-space
// (Boussinesq's solution, the classic hyperstreamline picture: the most compressive direction
// fans out from the load), and a bar in tension and torsion (the principal direction winds round
// the axis as the twist grows outward).
//
// The point load's stress grows without bound toward the load, as one over the distance squared,
// and drawn as it is the one spot under the load sets the scale: every tube elsewhere is a
// thread, in the colour of nothing. So the field shown is the stress times the squared distance
// from the load, which leaves its directions and the proportions of its principal stresses at
// every point as they are, and takes out only the falloff.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus    R  reset camera    ESC  quit
//   N  the next field                        A  follow the major / medium / minor eigenvector
//   S  more / fewer seeds (12, 24, 48, 96)   -  =  thinner / thicker tubes
//   C  cycle the transfer function            W  widths and colours in proportion / by square roots / by fourth roots
//

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "core/log.h"
#include "exampleApp.h"
#include "../components/colorLegend.h"
#include "../components/hyperstreamlines.h"
#include "../components/volumeAxes.h"
#include "../data/transferFunctionPresets.h"
#include "../types/tensorField3d.h"

using namespace visutwin::canvas;

namespace
{
    constexpr const char* kFieldNames[2] = {"point load on a half-space", "bar in tension and torsion"};
    constexpr const char* kAlongNames[3] = {"major", "medium", "minor"};

    /// The stress at (x, y, z) under a unit load pressing at the origin on the surface z = 0 of
    /// an elastic half-space z > 0 with Poisson's ratio nu (Boussinesq), compression positive,
    /// times the squared distance from the load.
    vis::Vec6f pointLoadStress(const float x, const float y, const float z, const float nu)
    {
        const float r2 = std::max(x * x + y * y, 1.0e-12f);
        const float R = std::sqrt(r2 + z * z);
        const float R3 = R * R * R, R5 = R3 * R * R;
        const float k = 1.0f / (2.0f * 3.14159265f), a = 1.0f - 2.0f * nu;
        const float sxx = k * (3.0f * x * x * z / R5 - a * ((x * x - y * y) / (r2 * R * (R + z)) + y * y * z / (R3 * r2)));
        const float syy = k * (3.0f * y * y * z / R5 - a * ((y * y - x * x) / (r2 * R * (R + z)) + x * x * z / (R3 * r2)));
        const float szz = k * 3.0f * z * z * z / R5;
        const float sxy = k * (3.0f * x * y * z / R5 - a * (2.0f * R + z) * x * y / ((R + z) * (R + z) * R3));
        const float sxz = k * 3.0f * x * z * z / R5;
        const float syz = k * 3.0f * y * z * z / R5;
        // Times the squared distance from the load: the 1 / R^2 falloff taken out.
        const float R2 = R * R;
        return {sxx * R2, syy * R2, szz * R2, sxy * R2, sxz * R2, syz * R2};
    }

    /// 0: the point load, over x and y from -1 to 1 and depths 0.05 to 1.55 (an even number of
    /// samples across, so none lies on the load's axis, where the formula is 0 / 0).
    /// 1: a round bar along z, pulled and twisted: tension along it, shear growing with radius.
    std::shared_ptr<vis::TensorField3D> makeField(const int which)
    {
        const int n = 48;
        auto field = std::make_shared<vis::TensorField3D>();
        field->dims = {n, n, n};
        field->domain = which == 0 ? vis::Domain3D{{-1.0f, -1.0f, 0.05f}, {1.0f, 1.0f, 1.55f}}
                                   : vis::Domain3D{{-1.0f, -1.0f, -1.5f}, {1.0f, 1.0f, 1.5f}};
        field->values.resize(static_cast<size_t>(n) * n * n);
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const int index[3] = {i, j, k};
                    float p[3];
                    for (int a = 0; a < 3; ++a) {
                        p[a] = field->domain.min[a] + (field->domain.max[a] - field->domain.min[a]) * float(index[a]) / float(n - 1);
                    }
                    vis::Vec6f t;
                    if (which == 0) {
                        t = pointLoadStress(p[0], p[1], p[2], 0.3f);
                    } else {
                        // Tension 1 along z, and the torsion's shear: tau = twist * radius, about z.
                        const float twist = 1.2f;
                        t = {0.05f, 0.05f, 1.0f, 0.0f, -twist * p[1], twist * p[0]};
                    }
                    field->values[field->index(i, j, k)] = t;
                }
            }
        }
        field->version = static_cast<uint64_t>(which) + 1;
        return field;
    }
}

int main()
{
    log::init();
    spdlog::info("*** VisuTwin Hyperstreamlines Example Started ***");

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — Hyperstreamlines", .screen = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.35f, 0.35f, 0.4f, 1.0f), .exposure = 1.0f, .skyboxMip = 3, .skyboxIntensity = 0.25f});

    Entity* stressEntity = nullptr;
    auto* lines = vis::example::addScriptEntity<vis::HyperStreamlines>(app->engine(), "Stress", &stressEntity);
    if (!lines) {
        spdlog::error("No hyperstreamlines script");
        return 1;
    }
    // The fields' z (the depth under the load, the bar's axis) is the engine's -y: the load
    // presses down from the top.
    stressEntity->setLocalEulerAngles(90.0f, 0.0f, 0.0f);

    int which = 0;
    int along = 0;
    int seeds = 24;
    float radius = 0.03f;

    // Where the seeds go: for the point load, close under it for the major lines, which fan out
    // from there; the other two families circle the load and arch round it, and are seeded
    // through more of the box.
    const auto placeSeeds = [&] {
        if (which == 0 && along == 0) {
            lines->setSeedMin(Vector3(0.38f, 0.38f, 0.03f));
            lines->setSeedMax(Vector3(0.62f, 0.62f, 0.1f));
        } else if (which == 0) {
            lines->setSeedMin(Vector3(0.2f, 0.2f, 0.05f));
            lines->setSeedMax(Vector3(0.8f, 0.8f, 0.6f));
        } else {
            // Across the bar's middle.
            lines->setSeedMin(Vector3(0.1f, 0.1f, 0.5f));
            lines->setSeedMax(Vector3(0.9f, 0.9f, 0.5f));
        }
    };
    const auto setField = [&] {
        lines->setField(makeField(which));
        placeSeeds();
    };
    lines->setSeedCount(seeds);
    lines->setRadius(radius);
    lines->setSteps(400);
    lines->setStepSize(0.004f);
    setField();

    // ── The legend and the axes ─────────────────────────────────────────

    auto* legend = vis::example::addScriptEntity<vis::ColorLegend>(app->engine(), "Legend");
    if (legend) {
        legend->setSource(stressEntity->id());
        legend->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        legend->setFontSize(15);
        legend->setBarLength(260.0f);
        legend->setMargin(60.0f);
    }
    auto* axes = vis::example::addScriptEntity<vis::VolumeAxes>(app->engine(), "Axes");
    if (axes) {
        axes->setSource(stressEntity->id());
        axes->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        axes->setFontSize(14);
        axes->setColor(Color(0.85f, 0.88f, 0.95f, 1.0f));
    }

    // ── Camera ──────────────────────────────────────────────────────────

    const BoundingBox box(Vector3(0.0f, -0.8f, 0.0f), Vector3(1.0f, 0.8f, 1.0f));
    auto& camera = app->addOrbitCamera(box, Vector3(2.4f, 1.0f, 3.0f), 2.4f, 2.2f);
    camera.focusDistance = 4.0f;

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("Hyperstreamlines: N field, A eigenvector, S seeds, - = tube width, W width and colour scaling, C transfer function");

    const std::vector<std::string> presets = vis::presets::names();
    int reported = 0;

    app->run(
        [&](const SDL_Event& event) {
            if (event.type != SDL_EVENT_KEY_DOWN) {
                return false;
            }
            switch (event.key.key) {
            case SDLK_N:
                which = (which + 1) % 2;
                setField();
                spdlog::info("Field: {} (F frames it)", kFieldNames[which]);
                return true;
            case SDLK_A:
                along = (along + 1) % 3;
                lines->setAlong(static_cast<vis::TensorEigenvector>(along));
                placeSeeds();
                spdlog::info("Following the {} eigenvector", kAlongNames[along]);
                return true;
            case SDLK_S:
                seeds = seeds == 12 ? 24 : seeds == 24 ? 48 : seeds == 48 ? 96 : 12;
                lines->setSeedCount(seeds);
                return true;
            case SDLK_MINUS:
            case SDLK_EQUALS:
                radius = std::clamp(radius * (event.key.key == SDLK_EQUALS ? 1.25f : 0.8f), 0.002f, 0.2f);
                lines->setRadius(radius);
                spdlog::info("Tube half-width: {:.3f} of the box", radius);
                return true;
            case SDLK_W: {
                const float next = lines->exponent() > 0.75f ? 0.5f : lines->exponent() > 0.375f ? 0.25f : 1.0f;
                lines->setExponent(next);
                spdlog::info("Widths and colours go by the eigenvalues to the power {:.2f}", next);
                return true;
            }
            case SDLK_C: {
                const int next = (lines->transferFunction() + 1) % static_cast<int>(presets.size());
                lines->setTransferFunction(next);
                spdlog::info("Transfer function: {}", presets[static_cast<size_t>(next)]);
                return true;
            }
            default:
                return false;
            }
        },
        [&](float) {
            // What was traced, once each time it changes.
            if (const int traced = static_cast<int>(lines->traceCount()); traced != reported) {
                reported = traced;
                spdlog::info("{}: {} lines along the {} eigenvector, {} triangles, eigenvalue {:.3f} to {:.3f}", kFieldNames[which],
                    lines->lineCount(), kAlongNames[along], lines->triangleCount(), lines->valueMin(), lines->valueMax());
            }
        });

    spdlog::info("*** VisuTwin Hyperstreamlines Example Finished ***");
    return 0;
}
