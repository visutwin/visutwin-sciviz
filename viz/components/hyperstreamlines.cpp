// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
#include "hyperstreamlines.h"
#include "coloredMesh.h"
#include "finite.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "framework/components/componentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "scene/materials/standardMaterial.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "spdlog/spdlog.h"

#include "../algorithms/halton.h"
#include "../algorithms/parallel.h"
#include "../bridge/tubeMeshBridge.h"
#include "../data/transferFunctionPresets.h"
#include "../bridge/engineShaderBits.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        Vector3 toVector(const Vec3f& v) { return Vector3(v[0], v[1], v[2]); }

        Vec3f clamp01(const Vector3& v)
        {
            return {std::clamp(v.getX(), 0.0f, 1.0f), std::clamp(v.getY(), 0.0f, 1.0f), std::clamp(v.getZ(), 0.0f, 1.0f)};
        }

        constexpr const char* kAlongNames[3] = {"major eigenvalue", "medium eigenvalue", "minor eigenvalue"};
    }

    HyperStreamlines::HyperStreamlines()
        : _material(std::make_shared<StandardMaterial>())
    {
        _material->setName("hyperstreamlines");
        _material->setDiffuse(Color(1.0f, 1.0f, 1.0f, 1.0f));   // the vertex colours carry the colour
        _material->setMetalness(0.0f);
        _material->setUseMetalness(true);
        _material->setGloss(0.45f);
        _material->setShaderVariantKey(_material->shaderVariantKey() | kShaderVariantVertexColors);
        _material->setVertexColorGamma(true);
        const auto names = presets::names();
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == "viridis") _transferFunction = static_cast<int>(i);
        }
    }

    HyperStreamlines::~HyperStreamlines() = default;

    void HyperStreamlines::setSeeds(std::vector<Vec3f> seeds)
    {
        _seeds = std::move(seeds);
        ++_seedsVersion;
    }

    Vector3 HyperStreamlines::seedMin() const { return toVector(_seedMin); }
    void HyperStreamlines::setSeedMin(const Vector3& value) { if (!detail_components::finite(value)) return; _seedMin = clamp01(value); }
    Vector3 HyperStreamlines::seedMax() const { return toVector(_seedMax); }
    void HyperStreamlines::setSeedMax(const Vector3& value) { if (!detail_components::finite(value)) return; _seedMax = clamp01(value); }

    void HyperStreamlines::setTransferFunction(const int value)
    {
        _transferFunction = std::clamp(value, 0, static_cast<int>(presets::names().size()) - 1);
    }

    float HyperStreamlines::opacity() const { return _material->opacity(); }
    void HyperStreamlines::setOpacity(const float value)
    {
        if (!std::isfinite(value)) return;
        const float opacity = std::clamp(value, 0.0f, 1.0f);
        const bool blend = opacity < 1.0f;
        _material->setOpacity(opacity);
        if (blend != (_material->alphaMode() == AlphaMode::BLEND)) {
            _material->setAlphaMode(blend ? AlphaMode::BLEND : AlphaMode::OPAQUE);
        }
    }

    float HyperStreamlines::gloss() const { return _material->gloss(); }
    void HyperStreamlines::setGloss(const float value) { if (!std::isfinite(value)) return; _material->setGloss(value); }

    ColorScale HyperStreamlines::colorScale() const
    {
        ColorScale scale;
        if (_lines.empty()) {
            return scale;
        }
        scale.colors = hyperStreamColors(presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]), _exponent);
        scale.min = _valueMin;
        scale.max = _valueMax;
        scale.quantity = kAlongNames[static_cast<size_t>(_along)];
        scale.valid = true;
        return scale;
    }

    void HyperStreamlines::initialize() { refresh(); }
    void HyperStreamlines::update(float /*dt*/) { refresh(); }

    void HyperStreamlines::refresh()
    {
        if (!_field || !_field->valid()) {
            if (_hasTraced) {
                _hasTraced = false;
                _lines.lines.clear();
                _vertexCount = _triangleCount = 0;
                _valueMin = _valueMax = 0.0f;
                show(nullptr);
            }
            return;
        }
        const TraceKey traceKey{_field.get(), _field->version, _seedsVersion, _seedCount, _seedMin, _seedMax, _along, _steps,
            _stepSize};
        const BuildKey buildKey{_radius, _exponent, _segments, _transferFunction};
        const bool retrace = !_hasTraced || !(traceKey == _traced);
        if (!retrace && buildKey == _built) {
            return;
        }
        _traced = traceKey;
        _built = buildKey;
        _hasTraced = true;
        if (retrace) {
            trace();
        }
        build();
    }

    void HyperStreamlines::trace()
    {
        ++_traceCount;
        const Domain3D& d = _field->domain;
        const float longest = std::max({d.extentX(), d.extentY(), d.extentZ()});

        std::vector<Vec3f> seeds = _seeds;
        if (seeds.empty()) {
            seeds.reserve(static_cast<size_t>(_seedCount));
            for (int i = 0; i < _seedCount; ++i) {
                // Halton in bases 2, 3, 5, from index 1 (index 0 is the corner).
                const float h[3] = {halton(static_cast<size_t>(i) + 1, 2), halton(static_cast<size_t>(i) + 1, 3),
                    halton(static_cast<size_t>(i) + 1, 5)};
                Vec3f p{};
                for (size_t a = 0; a < 3; ++a) {
                    const float lo = std::min(_seedMin[a], _seedMax[a]);
                    const float hi = std::max(_seedMin[a], _seedMax[a]);
                    p[a] = d.min[a] + (lo + (hi - lo) * h[a]) * (d.max[a] - d.min[a]);
                }
                seeds.push_back(p);
            }
        }

        HyperStreamlineParams params;
        params.along = _along;
        params.steps = _steps;
        params.stepSize = _stepSize * longest;
        std::vector<HyperStreamline> traced(seeds.size());
        const HyperStreamlineTracer3D tracer;
        parallelFor(seeds.size(), [&](const size_t i) { traced[i] = tracer.trace(*_field, seeds[i], params, i); }, 4);

        _lines.lines.clear();
        _vertexCount = 0;
        _valueMin = std::numeric_limits<float>::max();
        _valueMax = std::numeric_limits<float>::lowest();
        for (auto& line : traced) {
            if (line.vertices.size() < 2) {
                continue;
            }
            for (const auto& v : line.vertices) {
                _valueMin = std::min(_valueMin, v.eigenvalue);
                _valueMax = std::max(_valueMax, v.eigenvalue);
            }
            _vertexCount += static_cast<int>(line.vertices.size());
            _lines.lines.push_back(std::move(line));
        }
        if (_lines.empty()) {
            _valueMin = _valueMax = 0.0f;
        }
    }

    void HyperStreamlines::build()
    {
        ++_buildCount;
        _triangleCount = 0;
        if (_lines.empty()) {
            show(nullptr);
            return;
        }
        const Domain3D& d = _field->domain;
        HyperStreamTubeParams params;
        params.radius = _radius * std::max({d.extentX(), d.extentY(), d.extentZ()});
        params.widthExponent = _exponent;
        params.colorExponent = _exponent;
        params.segments = _segments;
        params.transferFn = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
        const TubeMesh tubes = hyperStreamTubes(_lines, params);
        _triangleCount = static_cast<int>(tubes.triangleCount());

        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        GraphicsDevice* device = engine ? engine->graphicsDevice().get() : nullptr;
        if (!device) {
            spdlog::warn("[hyperstreamlines] entity '{}' has no engine with a graphics device; nothing drawn",
                entity() ? entity()->name() : std::string{});
            show(nullptr);
            return;
        }
        show(tubes.empty() ? nullptr : createEngineMesh(device, tubes).mesh);
    }

    void HyperStreamlines::show(std::shared_ptr<Mesh> mesh)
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
                spdlog::warn("[hyperstreamlines] entity '{}' cannot have a render component; nothing drawn", e->name());
                return;
            }
            _ownsRenderComponent = true;
        }
        render->setType("asset");
        detail_components::removeDrawn(*render, _material.get());
        render->addMeshInstance(std::make_unique<MeshInstance>(std::move(mesh), _material, e));
    }

    const Material* HyperStreamlines::drawnMaterial() const { return _material.get(); }
}
