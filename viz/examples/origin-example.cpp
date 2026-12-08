// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Two neighbouring tiles of one field in a map projection, metres in the millions with cells of
// 2 m. Each volume keeps its place in doubles (Domain3D::origin) and its box near zero; the
// second entity is placed from the first by an originPlacement, so the tiles meet without a seam,
// and the axes are labelled in the projection's coordinates.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus    R  reset camera    ESC  quit
//

#include <cmath>
#include <memory>

#include "core/log.h"
#include "exampleApp.h"
#include "../components/originPlacement.h"
#include "../components/slice.h"
#include "../components/volumeAxes.h"

using namespace visutwin::canvas;

namespace
{
    constexpr double kCell = 2.0;
    constexpr int kSide = 64, kLayers = 8;
    const vis::Vec3d kWest{536800.0, 6295800.0, 0.0};
    // One column shared with the west tile.
    const vis::Vec3d kEast{kWest[0] + kCell * (kSide - 1), kWest[1], 0.0};

    /// The field where the projection has (x, y): the same function for both tiles.
    float valueAt(const double x, const double y, const double z)
    {
        const double u = (x - 536900.0) / 30.0, v = (y - 6295860.0) / 30.0;
        return static_cast<float>(std::sin(u) * std::cos(0.8 * v) + 0.6 * std::exp(-(u * u + v * v) * 0.25) + 0.02 * z);
    }

    std::shared_ptr<vis::Volume3D> tile(const vis::Vec3d& corner)
    {
        auto volume = std::make_shared<vis::Volume3D>();
        volume->resize({kSide, kSide, kLayers});
        volume->domain = vis::gridDomain(corner, {kCell, kCell, kCell}, volume->dims);
        volume->axisNames = {"E", "N", "h"};
        volume->axisUnits = {"m", "m", "m"};
        size_t i = 0;
        for (int k = 0; k < kLayers; ++k) {
            for (int j = 0; j < kSide; ++j) {
                for (int c = 0; c < kSide; ++c) {
                    volume->data[i++] = valueAt(corner[0] + kCell * c, corner[1] + kCell * j, corner[2] + kCell * k);
                }
            }
        }
        volume->touch();
        return volume;
    }

    template <class S>
    S* addScript(Engine& engine, Entity* entity)
    {
        if (!engine.scripts()->has(S::scriptName())) {
            engine.scripts()->registerType<S>();
        }
        return entity->script()->create<S>();
    }
}

int main()
{
    log::init();
    spdlog::info("*** VisuTwin Origin Example Started ***");

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — Tiles In A Map Projection", .screen = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.35f, 0.35f, 0.4f, 1.0f), .exposure = 1.0f, .skyboxMip = 3, .skyboxIntensity = 0.25f});

    Entity* tiles[2] = {};
    vis::Slice* slices[2] = {vis::example::addScriptEntity<vis::Slice>(app->engine(), "West", &tiles[0]),
        vis::example::addScriptEntity<vis::Slice>(app->engine(), "East", &tiles[1])};
    if (!slices[0] || !slices[1]) {
        spdlog::error("The slice script is missing");
        return 1;
    }
    const vis::Vec3d corners[2] = {kWest, kEast};
    for (int t = 0; t < 2; ++t) {
        const auto volume = tile(corners[t]);
        spdlog::info("{}: box {} to {} m about ({:.1f}, {:.1f})", t ? "East" : "West", volume->domain.min[0], volume->domain.max[0],
            volume->domain.origin[0], volume->domain.origin[1]);
        slices[t]->setVolume(volume);
        slices[t]->setNormal(Vector3(0.0f, 0.0f, 1.0f));
        slices[t]->setWindowMin(-1.0f);
        slices[t]->setWindowMax(1.6f);
        slices[t]->setContours(8);

        auto* axes = vis::example::addScriptEntity<vis::VolumeAxes>(app->engine(), t ? "East axes" : "West axes");
        if (axes) {
            axes->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
            axes->setFontSize(13);
            axes->setTickCount(4);
            axes->setColor(Color(0.85f, 0.88f, 0.95f, 1.0f));
            axes->setSource(tiles[t]->id());
            // At the low corner, so N stays on the west tile's outer edge whatever the view; the
            // east tile's would stand on the shared edge. The slab is too thin for h's labels.
            axes->setPlacement(vis::VolumeAxes::Placement::Corner);
            axes->setShowAxis(1, t == 0);
            axes->setShowAxis(2, false);
        }
    }
    // The east tile goes where its origin is from the west tile's.
    if (auto* placement = addScript<vis::OriginPlacement>(app->engine(), tiles[1])) {
        placement->setAnchor(tiles[0]->id());
    }

    const float side = static_cast<float>(kCell * (kSide - 1));
    const BoundingBox box(Vector3(side, side * 0.5f, 7.0f), Vector3(side, side * 0.5f, 7.0f));
    auto& camera = app->addOrbitCamera(box, Vector3(side, -side * 0.6f, side * 2.4f), 100.0f, 2.6f);
    camera.focusDistance = side * 3.0f;

    app->run();

    spdlog::info("*** VisuTwin Origin Example Finished ***");
    return 0;
}
