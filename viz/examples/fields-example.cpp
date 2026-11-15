// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
// Slices, Glyphs And An Unstructured Grid
//
// Three ways of looking into a field, each a component of its own, one scene for each:
//
//   slice              a plane through a scalar volume, coloured by its value, with contour lines;
//                      a faint isosurface of the same volume shows where the plane is in it
//   glyphs             an arrow at every few samples of a vector field (a tornado), or an
//                      ellipsoid for a tensor field (a bar in tension and torsion)
//   unstructuredGrid   a mesh of hexahedra, wedges and pyramids with a value at every point:
//                      its surface, the cells of a value range, the part beyond a plane with the
//                      field on the cut, or an isosurface
//
// A colour legend and ticked axes follow whichever is shown.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus    R  reset camera    ESC  quit
//   N  the next scene (or start in one: visutwin-fields 2)      C  cycle the transfer function
//   slice:   P  the plane across x / y / z / oblique      [ ]  move it      K  contour lines (0, 6, 12)
//   glyphs:  G  the vector field / the tensor field       [ ]  fewer / more glyphs
//            M  sized by magnitude on / off
//   grid:    T  threshold on / off      X  clip on / off      I  surface / isosurface
//            [ ]  move the clip plane (or the isovalue, for an isosurface)
//

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "core/log.h"
#include "exampleApp.h"
#include "../components/colorLegend.h"
#include "../components/glyphs.h"
#include "../components/isosurface.h"
#include "../components/slice.h"
#include "../components/unstructuredGrid.h"
#include "../components/volumeAxes.h"
#include "../data/transferFunctionPresets.h"
#include "../generators/vectorFieldGenerators3d.h"

using namespace visutwin::canvas;

namespace
{
    constexpr const char* kSceneNames[3] = {"slice", "glyphs", "unstructured grid"};
    const vis::Domain3D kBox{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};

    vis::Vec3f at(const int i, const int j, const int k, const int n)
    {
        return {-1.0f + 2.0f * float(i) / float(n - 1), -1.0f + 2.0f * float(j) / float(n - 1), -1.0f + 2.0f * float(k) / float(n - 1)};
    }

    /// Two overlapping blobs: a field with a saddle between two tops, for contours to show.
    std::shared_ptr<vis::Volume3D> makeVolume()
    {
        const int n = 64;
        auto volume = std::make_shared<vis::Volume3D>();
        volume->domain = kBox;
        volume->resize({n, n, n});
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const vis::Vec3f p = at(i, j, k, n);
                    const float a = (p[0] - 0.35f) * (p[0] - 0.35f) + p[1] * p[1] + p[2] * p[2];
                    const float b = (p[0] + 0.4f) * (p[0] + 0.4f) + (p[1] - 0.3f) * (p[1] - 0.3f) + (p[2] + 0.2f) * (p[2] + 0.2f);
                    volume->at(i, j, k) = std::exp(-3.0f * a) + 0.7f * std::exp(-4.0f * b);
                }
            }
        }
        volume->quantity = "density";
        volume->touch();
        return volume;
    }

    std::shared_ptr<vis::VectorField3D> makeVectors()
    {
        const int n = 33;
        auto field = std::make_shared<vis::VectorField3D>();
        field->domain = kBox;
        field->resize({n, n, n});
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    field->at(i, j, k) = vis::fieldGenerators3d::tornadoField(at(i, j, k, n), 0.0f, nullptr);
                }
            }
        }
        field->quantity = "speed";
        field->touch();
        return field;
    }

    /// A bar along z, pulled and twisted: tension along it, shear growing with the distance from
    /// its axis.
    std::shared_ptr<vis::TensorField3D> makeTensors()
    {
        const int n = 17;
        auto field = std::make_shared<vis::TensorField3D>();
        field->dims = {n, n, n};
        field->domain = kBox;
        field->values.resize(static_cast<size_t>(n) * n * n);
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const vis::Vec3f p = at(i, j, k, n);
                    field->values[field->index(i, j, k)] = {0.1f, 0.1f, 1.0f, 0.0f, -1.2f * p[1], 1.2f * p[0]};
                }
            }
        }
        field->version = 1;
        return field;
    }

    /// A bent block of n^3 boxes, each a hexahedron, two wedges, or six pyramids about a point at
    /// its centre (whole columns are wedges, so wedges meet in triangles; the rest alternate
    /// hexahedra and pyramids, which meet everything in quadrilaterals). The field is the
    /// distance from a point inside it.
    std::shared_ptr<vis::UnstructuredScalarField3D> makeGrid()
    {
        const int n = 14;
        auto grid = std::make_shared<vis::UnstructuredScalarField3D>();
        auto bent = [](const vis::Vec3f& p) {
            return vis::Vec3f{p[0] + 0.18f * std::sin(1.6f * p[1]), p[1], p[2] + 0.12f * p[0] * p[0] - 0.06f};
        };
        auto vertex = [&](const vis::Vec3f& p) {
            grid->positions.push_back(bent(p));
            const float dx = p[0] - 0.2f, dy = p[1] + 0.1f, dz = p[2] - 0.15f;
            grid->values.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
            return static_cast<uint32_t>(grid->positions.size() - 1);
        };
        for (int k = 0; k <= n; ++k) {
            for (int j = 0; j <= n; ++j) {
                for (int i = 0; i <= n; ++i) {
                    vertex(at(i, j, k, n + 1));
                }
            }
        }
        auto id = [n](const int i, const int j, const int k) { return static_cast<uint32_t>((k * (n + 1) + j) * (n + 1) + i); };
        constexpr std::array<std::array<int, 3>, 8> corner{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
        constexpr std::array<std::array<int, 4>, 6> faces{{{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}}};
        auto cell = [&](const vis::CellType type, const std::initializer_list<uint32_t> vertices) {
            grid->cells.push_back({type, static_cast<uint32_t>(grid->connectivity.size())});
            grid->connectivity.insert(grid->connectivity.end(), vertices);
        };
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    std::array<uint32_t, 8> c{};
                    for (size_t v = 0; v < 8; ++v) {
                        c[v] = id(i + corner[v][0], j + corner[v][1], k + corner[v][2]);
                    }
                    if ((i + j) % 2 == 0) {
                        cell(vis::CellType::Wedge, {c[0], c[1], c[2], c[4], c[5], c[6]});
                        cell(vis::CellType::Wedge, {c[0], c[2], c[3], c[4], c[6], c[7]});
                    } else if (k % 2 == 0) {
                        cell(vis::CellType::Hexahedron, {c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]});
                    } else {
                        const float h = 2.0f / float(n);
                        const uint32_t centre = vertex({-1.0f + (float(i) + 0.5f) * h, -1.0f + (float(j) + 0.5f) * h,
                            -1.0f + (float(k) + 0.5f) * h});
                        for (const auto& f : faces) {
                            cell(vis::CellType::Pyramid, {c[size_t(f[0])], c[size_t(f[1])], c[size_t(f[2])], c[size_t(f[3])], centre});
                        }
                    }
                }
            }
        }
        grid->updateDomain();
        grid->version = 1;
        return grid;
    }
}

int main(const int argc, char** argv)
{
    log::init();
    spdlog::info("*** VisuTwin Fields Example Started ***");

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — Slices, Glyphs And An Unstructured Grid", .screen = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.35f, 0.35f, 0.4f, 1.0f), .exposure = 1.0f, .skyboxMip = 3, .skyboxIntensity = 0.25f});

    // ── The three scenes, each an entity (the slice's with a second one for its isosurface) ──

    Entity* sliceEntity = nullptr;
    Entity* shellEntity = nullptr;
    Entity* glyphEntity = nullptr;
    Entity* gridEntity = nullptr;
    auto* slice = vis::example::addScriptEntity<vis::Slice>(app->engine(), "Slice", &sliceEntity);
    auto* shell = vis::example::addScriptEntity<vis::Isosurface>(app->engine(), "Shell", &shellEntity);
    auto* glyphs = vis::example::addScriptEntity<vis::Glyphs>(app->engine(), "Glyphs", &glyphEntity);
    auto* grid = vis::example::addScriptEntity<vis::UnstructuredGrid>(app->engine(), "Grid", &gridEntity);
    if (!slice || !shell || !glyphs || !grid) {
        spdlog::error("A viz script is missing");
        return 1;
    }

    const auto volume = makeVolume();
    slice->setVolume(volume);
    slice->setContours(6);
    shell->setVolume(volume);
    shell->setIsovalue(0.45f);
    shell->setOpacity(0.25f);
    shell->setColor(Color(0.8f, 0.85f, 0.9f, 1.0f));

    const auto vectors = makeVectors();
    const auto tensors = makeTensors();
    glyphs->setField(vectors);
    glyphs->setStride(4);
    glyphs->setScale(0.08f);

    const auto mesh = makeGrid();
    grid->setField(mesh, "distance");
    grid->setThresholdMin(0.0f);
    grid->setThresholdMax(0.9f);
    grid->setClipNormal(Vector3(0.3f, 0.1f, -1.0f));
    grid->setIsovalue(0.7f);

    // ── The legend and the axes, which follow the scene on show ─────────

    auto* legend = vis::example::addScriptEntity<vis::ColorLegend>(app->engine(), "Legend");
    if (legend) {
        legend->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        legend->setFontSize(15);
        legend->setBarLength(260.0f);
        legend->setMargin(60.0f);
    }
    auto* axes = vis::example::addScriptEntity<vis::VolumeAxes>(app->engine(), "Axes");
    if (axes) {
        axes->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        axes->setFontSize(14);
        axes->setColor(Color(0.85f, 0.88f, 0.95f, 1.0f));
    }

    // The scene to start in can be given on the command line: 1, 2 or 3.
    int scene = argc > 1 ? std::clamp(std::atoi(argv[1]), 1, 3) - 1 : 0;
    const auto showScene = [&] {
        sliceEntity->setEnabled(scene == 0);
        shellEntity->setEnabled(scene == 0);
        glyphEntity->setEnabled(scene == 1);
        gridEntity->setEnabled(scene == 2);
        Entity* source = scene == 0 ? sliceEntity : scene == 1 ? glyphEntity : gridEntity;
        if (legend) legend->setSource(source->id());
        if (axes) axes->setSource(source->id());
        spdlog::info("Scene: {}", kSceneNames[scene]);
    };
    showScene();

    // ── Camera ──────────────────────────────────────────────────────────

    const BoundingBox box(Vector3(0.0f, 0.0f, 0.0f), Vector3(1.0f, 1.0f, 1.0f));
    auto& camera = app->addOrbitCamera(box, Vector3(2.4f, 1.8f, 3.0f), 2.4f, 2.2f);
    camera.focusDistance = 4.0f;

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit; N the next scene, C colours");
    spdlog::info("Slice: P plane, [ ] move, K contours.  Glyphs: G field, [ ] density, M magnitude.  "
                 "Grid: T threshold, X clip, I isosurface, [ ] move");

    const std::vector<std::string> presets = vis::presets::names();
    int planeAxis = 2;                  // across z, as the slice comes
    float along = 0.5f;                 // the slice's place, and the grid's clip plane's
    bool tensorGlyphs = false;

    const auto placeSlice = [&] {
        const Vector3 normals[4] = {Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1), Vector3(0.5f, 0.3f, 1.0f)};
        slice->setNormal(normals[planeAxis]);
        // Along the plane's own axis; the oblique one moves along z.
        const int axis = planeAxis < 3 ? planeAxis : 2;
        slice->setPosition(Vector3(axis == 0 ? along : 0.5f, axis == 1 ? along : 0.5f, axis == 2 ? along : 0.5f));
    };

    app->run(
        [&](const SDL_Event& event) {
            if (event.type != SDL_EVENT_KEY_DOWN) {
                return false;
            }
            const SDL_Keycode key = event.key.key;
            const float step = key == SDLK_RIGHTBRACKET ? 0.05f : -0.05f;
            switch (key) {
            case SDLK_N:
                scene = (scene + 1) % 3;
                showScene();
                return true;
            case SDLK_C: {
                const int next = ((scene == 0 ? slice->transferFunction() : scene == 1 ? glyphs->transferFunction()
                                                                                       : grid->transferFunction()) + 1) %
                                 static_cast<int>(presets.size());
                slice->setTransferFunction(next);
                glyphs->setTransferFunction(next);
                grid->setTransferFunction(next);
                spdlog::info("Transfer function: {}", presets[static_cast<size_t>(next)]);
                return true;
            }
            case SDLK_LEFTBRACKET:
            case SDLK_RIGHTBRACKET:
                if (scene == 0) {
                    along = std::clamp(along + step, 0.0f, 1.0f);
                    placeSlice();
                    spdlog::info("Slice at {:.2f} of the box", along);
                } else if (scene == 1) {
                    glyphs->setStride(glyphs->stride() + (key == SDLK_RIGHTBRACKET ? -1 : 1));
                    spdlog::info("A glyph at every {} samples", glyphs->stride());
                } else if (grid->show() == vis::UnstructuredGrid::Show::Isosurface) {
                    grid->setIsovalue(std::clamp(grid->isovalue() + step, 0.05f, 1.6f));
                    spdlog::info("Isovalue {:.2f}", grid->isovalue());
                } else {
                    const float z = std::clamp(grid->clipPosition().getZ() + step, 0.0f, 1.0f);
                    grid->setClipPosition(Vector3(0.5f, 0.5f, z));
                    spdlog::info("Clip plane at {:.2f} of the box", z);
                }
                return true;
            case SDLK_P:
                if (scene != 0) return false;
                planeAxis = (planeAxis + 1) % 4;
                placeSlice();
                spdlog::info("Slice across {}", planeAxis == 0 ? "x" : planeAxis == 1 ? "y" : planeAxis == 2 ? "z" : "an oblique direction");
                return true;
            case SDLK_K:
                if (scene != 0) return false;
                slice->setContours(slice->contours() == 0 ? 6 : slice->contours() == 6 ? 12 : 0);
                spdlog::info("Contour lines: {}", slice->contours());
                return true;
            case SDLK_G:
                if (scene != 1) return false;
                tensorGlyphs = !tensorGlyphs;
                if (tensorGlyphs) {
                    glyphs->setTensorField(tensors);
                    glyphs->setStride(2);
                } else {
                    glyphs->setField(vectors);
                    glyphs->setStride(4);
                }
                spdlog::info("Glyphs of the {}", tensorGlyphs ? "tensor field: ellipsoids" : "vector field: arrows");
                return true;
            case SDLK_M:
                if (scene != 1) return false;
                glyphs->setScaleByMagnitude(!glyphs->scaleByMagnitude());
                spdlog::info("Glyphs sized by magnitude: {}", glyphs->scaleByMagnitude() ? "yes" : "no");
                return true;
            case SDLK_T:
                if (scene != 2) return false;
                grid->setThreshold(!grid->threshold());
                spdlog::info("Threshold (cells from {:.1f} to {:.1f}): {}", grid->thresholdMin(), grid->thresholdMax(),
                    grid->threshold() ? "on" : "off");
                return true;
            case SDLK_X:
                if (scene != 2) return false;
                grid->setClip(!grid->clip());
                spdlog::info("Clip: {}", grid->clip() ? "on" : "off");
                return true;
            case SDLK_I:
                if (scene != 2) return false;
                grid->setShow(grid->show() == vis::UnstructuredGrid::Show::Surface ? vis::UnstructuredGrid::Show::Isosurface
                                                                                   : vis::UnstructuredGrid::Show::Surface);
                spdlog::info("Showing the {}", grid->show() == vis::UnstructuredGrid::Show::Surface ? "surface" : "isosurface");
                return true;
            default:
                return false;
            }
        },
        [&](float) {});

    spdlog::info("{} cells in the grid; {} glyphs; {} triangles in the slice", grid->cellCount(), glyphs->glyphCount(),
        slice->triangleCount());
    spdlog::info("*** VisuTwin Fields Example Finished ***");
    return 0;
}
