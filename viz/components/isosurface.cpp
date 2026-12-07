// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
#include "isosurface.h"
#include "coloredMesh.h"
#include "finite.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

#include "framework/components/componentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "scene/materials/standardMaterial.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "spdlog/spdlog.h"

#include "../algorithms/flyingEdges3d.h"
#include "../algorithms/marchingCubes.h"
#include "../algorithms/meshFilters.h"
#include "../bridge/isosurfaceMeshBridge.h"

namespace vis
{
    using namespace visutwin::canvas;

    Isosurface::Isosurface()
        : _material(std::make_shared<StandardMaterial>())
    {
        // The look createIsosurfaceMesh gives a surface by default.
        const IsosurfaceMaterialParams defaults;
        _material->setName("isosurface");
        _material->setDiffuse(defaults.baseColor);
        _material->setMetalness(defaults.metalness);
        _material->setUseMetalness(true);
        _material->setGloss(defaults.gloss);
        setTwoSided(defaults.twoSidedLighting);
    }

    Isosurface::~Isosurface() = default;

    void Isosurface::setVolume(std::shared_ptr<const Volume3D> volume)
    {
        _volume = std::move(volume);
        updateValueRange();
    }

    void Isosurface::setIsovalue(const float value)
    {
        if (!std::isfinite(value)) return;
        _isovalue = value;
    }

    void Isosurface::setAlgorithm(const Algorithm value)
    {
        _algorithm = value;
    }

    void Isosurface::setFlipNormals(const bool value)
    {
        _flipNormals = value;
    }

    void Isosurface::setClipMin(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        _clipMin = {std::clamp(value.getX(), 0.0f, 1.0f), std::clamp(value.getY(), 0.0f, 1.0f),
            std::clamp(value.getZ(), 0.0f, 1.0f)};
    }

    void Isosurface::setClipMax(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        _clipMax = {std::clamp(value.getX(), 0.0f, 1.0f), std::clamp(value.getY(), 0.0f, 1.0f),
            std::clamp(value.getZ(), 0.0f, 1.0f)};
    }

    void Isosurface::setLargestRegions(const int value)
    {
        _largestRegions = std::max(value, 0);
    }

    void Isosurface::setSmoothing(const int value)
    {
        _smoothing = std::clamp(value, 0, 1000);
    }

    void Isosurface::setReduction(const float value)
    {
        if (!std::isfinite(value)) return;
        _reduction = std::clamp(value, 0.0f, 0.99f);
    }

    namespace
    {
        /// The surface with only the triangles wholly inside `box`, its vertices renumbered.
        IsosurfaceMesh clipped(const IsosurfaceMesh& surface, const Domain3D& box)
        {
            const auto inside = [&](const Vec3f& p) {
                return p[0] >= box.min[0] && p[0] <= box.max[0] && p[1] >= box.min[1] && p[1] <= box.max[1] &&
                       p[2] >= box.min[2] && p[2] <= box.max[2];
            };
            IsosurfaceMesh out;
            std::vector<uint32_t> remap(surface.vertices.size(), UINT32_MAX);
            for (size_t t = 0; t + 2 < surface.indices.size(); t += 3) {
                const uint32_t* tri = &surface.indices[t];
                if (!inside(surface.vertices[tri[0]].position) || !inside(surface.vertices[tri[1]].position) ||
                    !inside(surface.vertices[tri[2]].position)) {
                    continue;
                }
                for (int k = 0; k < 3; ++k) {
                    uint32_t& index = remap[tri[k]];
                    if (index == UINT32_MAX) {
                        index = static_cast<uint32_t>(out.vertices.size());
                        out.vertices.push_back(surface.vertices[tri[k]]);
                    }
                    out.indices.push_back(index);
                }
            }
            return out;
        }
    }

    Color Isosurface::color() const { return _material->diffuse(); }
    void Isosurface::setColor(const Color& value) { _material->setDiffuse(value); }

    float Isosurface::opacity() const { return _material->opacity(); }

    void Isosurface::setOpacity(const float value)
    {
        if (!std::isfinite(value)) return;
        const float opacity = std::clamp(value, 0.0f, 1.0f);
        const bool blend = opacity < 1.0f;
        _material->setOpacity(opacity);
        // Blending disables depth writes so translucent surfaces blend; switch only on change (it selects a shader).
        if (blend != (_material->alphaMode() == AlphaMode::BLEND)) {
            _material->setAlphaMode(blend ? AlphaMode::BLEND : AlphaMode::OPAQUE);
        }
    }

    float Isosurface::gloss() const { return _material->gloss(); }
    void Isosurface::setGloss(const float value) { if (!std::isfinite(value)) return; _material->setGloss(value); }

    float Isosurface::metalness() const { return _material->metalness(); }
    void Isosurface::setMetalness(const float value) { if (!std::isfinite(value)) return; _material->setMetalness(value); }

    bool Isosurface::twoSided() const { return _material->twoSidedLighting(); }
    void Isosurface::setTwoSided(const bool value)
    {
        _material->setTwoSidedLighting(value);
        _material->setCullMode(value ? CullMode::CULLFACE_NONE : CullMode::CULLFACE_BACK);
    }

    void Isosurface::initialize()
    {
        refresh();
    }

    void Isosurface::update(float /*dt*/)
    {
        refresh();
    }

    void Isosurface::refresh()
    {
        if (!_volume || !_volume->valid()) {
            if (_hasExtracted) {
                clear();
            }
            return;
        }
        // A volume changed in place and touched since it was set.
        if (_rangeVolume != _volume.get() || _rangeVersion != _volume->version) {
            updateValueRange();
        }
        const Key key{_volume.get(), _volume->version, _isovalue, _algorithm, _flipNormals, _clipMin, _clipMax,
            _largestRegions, _smoothing, _reduction};
        if (_hasExtracted && key == _extracted) {
            return;
        }
        _extracted = key;
        _hasExtracted = true;
        extract();
    }

    void Isosurface::extract()
    {
        ++_extractionCount;

        MarchingCubesParams params;
        params.isovalue = _isovalue;
        params.computeNormals = true;
        // Normals and fronts face lower values, higher ones when flipped.
        params.flipNormals = _flipNormals;
        IsosurfaceMesh surface = _algorithm == Algorithm::MarchingCubes
            ? MarchingCubes::extract(*_volume, params)
            : FlyingEdges::extract(*_volume, params);
        if (_clipMin != Vec3f{0.0f, 0.0f, 0.0f} || _clipMax != Vec3f{1.0f, 1.0f, 1.0f}) {
            const Domain3D& d = _volume->domain;
            Domain3D box = d;
            for (int a = 0; a < 3; ++a) {
                const float size = d.max[a] - d.min[a];
                box.min[a] = d.min[a] + size * std::min(_clipMin[a], _clipMax[a]);
                box.max[a] = d.min[a] + size * std::max(_clipMin[a], _clipMax[a]);
            }
            surface = clipped(surface, box);
        }
        if (_largestRegions > 0) {
            surface = keepLargestRegions(surface, static_cast<size_t>(_largestRegions));
        }
        if (_smoothing > 0) {
            MeshSmoothParams smooth;
            smooth.iterations = _smoothing;
            smoothMesh(surface, smooth);
            // Smoothed normals come from triangles already wound as asked, so they agree.
        }
        if (_reduction > 0.0f) {
            MeshDecimateParams decimate;
            decimate.reduction = _reduction;
            surface = decimateMesh(surface, decimate);
        }

        _vertexCount = static_cast<int>(surface.vertexCount());
        _triangleCount = static_cast<int>(surface.triangleCount());
        if (surface.empty()) {
            show(nullptr);
            return;
        }

        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        GraphicsDevice* device = engine ? engine->graphicsDevice().get() : nullptr;
        if (!device) {
            spdlog::warn("[isosurface] entity '{}' has no engine with a graphics device; nothing drawn",
                entity() ? entity()->name() : std::string{});
            show(nullptr);
            return;
        }
        // Keep our own material so a change of look never re-extracts.
        show(createIsosurfaceMesh(device, surface).mesh);
    }

    void Isosurface::show(std::shared_ptr<Mesh> mesh)
    {
        Entity* e = entity();
        if (!e) {
            return;
        }
        auto* render = e->findComponent<RenderComponent>();
        if (!mesh) {
            if (render) {
                detail_components::removeDrawn(*render, _material.get());
            }
            return;
        }
        if (!render) {
            render = static_cast<RenderComponent*>(e->addComponent<RenderComponent>());
            if (!render) {
                spdlog::warn("[isosurface] entity '{}' cannot have a render component (no render system); "
                             "nothing drawn", e->name());
                return;
            }
            _ownsRenderComponent = true;
        }
        // "asset": the render component draws the given mesh, building no primitive of its own.
        render->setType("asset");
        detail_components::removeDrawn(*render, _material.get());
        render->addMeshInstance(std::make_unique<MeshInstance>(std::move(mesh), _material, e));
    }

    void Isosurface::clear()
    {
        _hasExtracted = false;
        _vertexCount = 0;
        _triangleCount = 0;
        show(nullptr);
    }

    void Isosurface::updateValueRange()
    {
        _rangeVolume = _volume.get();
        _rangeVersion = _volume ? _volume->version : 0;
        _valueMin = 0.0f;
        _valueMax = 0.0f;
        if (!_volume) {
            return;
        }
        // Present samples only (Volume3D::missing).
        std::tie(_valueMin, _valueMax) = _volume->valueRange();
    }

    const Material* Isosurface::drawnMaterial() const { return _material.get(); }
}
