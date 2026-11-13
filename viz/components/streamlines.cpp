// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 12.11.2026
//
#include "streamlines.h"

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
#include "../algorithms/integralLineTracer3d.h"
#include "../algorithms/parallel.h"
#include "../bridge/tubeMeshBridge.h"
#include "../data/transferFunctionPresets.h"
#include "../generators/tubeMeshGenerator.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        Vec3f toVec(const Vector3& v) { return {v.getX(), v.getY(), v.getZ()}; }
        Vector3 toVector(const Vec3f& v) { return Vector3(v[0], v[1], v[2]); }

        float longestSide(const Domain3D& domain)
        {
            return std::max({domain.extentX(), domain.extentY(), domain.extentZ()});
        }

        bool finite(const Vec3f& v)
        {
            return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
        }

        float magnitude(const Vec3f& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
    }

    Streamlines::Streamlines()
        : _material(std::make_shared<StandardMaterial>())
    {
        _material->setName("streamlines");
        _material->setDiffuse(Color(1.0f, 1.0f, 1.0f, 1.0f));   // the vertex colours carry the colour
        _material->setMetalness(0.0f);
        _material->setUseMetalness(true);
        _material->setGloss(0.4f);
        // The tubes' vertex colours: speeds through a colormap, authored sRGB.
        constexpr uint64_t vertexColorsBit = 1ull << 21;
        _material->setShaderVariantKey(_material->shaderVariantKey() | vertexColorsBit);
        _material->setVertexColorGamma(true);
    }

    Streamlines::~Streamlines() = default;

    // ── What it traces ─────────────────────────────────────────────────

    void Streamlines::setField(std::shared_ptr<const VectorField3D> field) { _field = std::move(field); }

    void Streamlines::setSeeds(std::vector<Vec3f> seeds)
    {
        _seeds = std::move(seeds);
        ++_seedsVersion;
    }

    void Streamlines::setSeedCount(const int value) { _seedCount = std::clamp(value, 0, 1 << 20); }

    Vector3 Streamlines::seedMin() const { return toVector(_seedMin); }
    void Streamlines::setSeedMin(const Vector3& value)
    {
        const Vec3f v = toVec(value);
        for (int a = 0; a < 3; ++a) _seedMin[a] = std::clamp(v[a], 0.0f, 1.0f);
    }

    Vector3 Streamlines::seedMax() const { return toVector(_seedMax); }
    void Streamlines::setSeedMax(const Vector3& value)
    {
        const Vec3f v = toVec(value);
        for (int a = 0; a < 3; ++a) _seedMax[a] = std::clamp(v[a], 0.0f, 1.0f);
    }

    void Streamlines::setDirection(const Direction value) { _direction = value; }
    void Streamlines::setStepSize(const float value) { _stepSize = std::clamp(value, 1.0e-5f, 1.0f); }
    void Streamlines::setMaxSteps(const int value) { _maxSteps = std::clamp(value, 1, 1 << 20); }

    // ── How it looks ───────────────────────────────────────────────────

    void Streamlines::setRadius(const float value) { _radius = std::clamp(value, 0.0f, 1.0f); }
    void Streamlines::setColorBy(const ColorBy value) { _colorBy = value; }

    void Streamlines::setTransferFunction(const int value)
    {
        const int count = static_cast<int>(presets::names().size());
        _transferFunction = std::clamp(value, 0, count - 1);
    }

    void Streamlines::setColor(const Color& value) { _color = value; }
    void Streamlines::setAutoRange(const bool value) { _autoRange = value; }

    float Streamlines::speedMin() const { return _autoRange ? _lineSpeedMin : _speedMin; }
    void Streamlines::setSpeedMin(const float value)
    {
        if (_autoRange) _speedMax = _lineSpeedMax;   // the other end stays where it was shown
        _speedMin = value;
        _autoRange = false;
    }

    float Streamlines::speedMax() const { return _autoRange ? _lineSpeedMax : _speedMax; }
    void Streamlines::setSpeedMax(const float value)
    {
        if (_autoRange) _speedMin = _lineSpeedMin;
        _speedMax = value;
        _autoRange = false;
    }

    float Streamlines::gloss() const { return _material->gloss(); }
    void Streamlines::setGloss(const float value) { _material->setGloss(value); }

    // ── Tracing and building ───────────────────────────────────────────

    void Streamlines::initialize() { refresh(); }
    void Streamlines::update(float /*dt*/) { refresh(); }

    void Streamlines::refresh()
    {
        if (!_field || !_field->valid()) {
            if (_hasTraced || _hasBuilt) {
                clear();
            }
            return;
        }
        const TraceKey traceKey{_field.get(), _field->version, _seedsVersion, _seedCount, _seedMin, _seedMax,
            _direction, _stepSize, _maxSteps};
        if (!_hasTraced || !(traceKey == _traced)) {
            _traced = traceKey;
            _hasTraced = true;
            trace();
        }
        const BuildKey buildKey{_traceCount, _radius, _colorBy, _transferFunction, _color.r, _color.g, _color.b,
            _color.a, speedMin(), speedMax()};
        if (!_hasBuilt || !(buildKey == _built)) {
            _built = buildKey;
            _hasBuilt = true;
            build();
        }
    }

    std::vector<Vec3f> Streamlines::seedPoints() const
    {
        if (!_seeds.empty()) {
            return _seeds;
        }
        const Domain3D& d = _field->domain;
        std::vector<Vec3f> points;
        points.reserve(static_cast<size_t>(_seedCount));
        for (int i = 0; i < _seedCount; ++i) {
            // Halton in bases 2, 3, 5, from index 1 (index 0 is the corner).
            const float h[3] = {halton(static_cast<size_t>(i) + 1, 2), halton(static_cast<size_t>(i) + 1, 3),
                halton(static_cast<size_t>(i) + 1, 5)};
            Vec3f p{};
            for (int a = 0; a < 3; ++a) {
                const float lo = std::min(_seedMin[a], _seedMax[a]);
                const float hi = std::max(_seedMin[a], _seedMax[a]);
                const float f = lo + (hi - lo) * h[a];
                p[a] = d.min[a] + f * (d.max[a] - d.min[a]);
            }
            points.push_back(p);
        }
        return points;
    }

    void Streamlines::trace()
    {
        ++_traceCount;
        const VectorField3D& field = *_field;
        const float step = _stepSize * longestSide(field.domain);

        IntegralLineTrace3DParams params;
        params.steps = _maxSteps;
        params.stepSize = step;
        params.scheme = TraceIntegrationScheme3D::RK4;
        params.direction = _direction == Direction::Forward ? TraceDirection3D::Forward
            : _direction == Direction::Backward ? TraceDirection3D::Backward : TraceDirection3D::Bidirectional;
        params.minVelocity = 0.5f;   // the samples are unit length, or zero where the field vanishes
        params.minPoints = 2;
        params.closeLoops = true;   // an orbit ends where it started, not after maxSteps of going round

        // Even steps: the direction of the field, its length dropped. A sample with no number
        // (missing data) or no length stops the line.
        const VelocitySampler3D sampler = [&field](const Vec3f& p) -> Vec3f {
            const Vec3f v = field.sampleTrilinear(p);
            const float l = magnitude(v);
            if (!finite(v) || !(l > 0.0f) || !std::isfinite(l)) {
                return {0.0f, 0.0f, 0.0f};
            }
            return {v[0] / l, v[1] / l, v[2] / l};
        };

        const std::vector<Vec3f> seeds = seedPoints();
        std::vector<Polyline3D> traced(seeds.size());
        const IntegralLineTracer3D tracer;
        parallelFor(seeds.size(), [&](const size_t i) {
            Polyline3D line = tracer.trace(sampler, field.domain, seeds[i], params, i);
            // The speed is the field's, not the unit sample's.
            for (auto& vertex : line.vertices) {
                const Vec3f v = field.sampleTrilinear(vertex.position);
                vertex.velocity = v;
                vertex.speed = finite(v) ? magnitude(v) : 0.0f;
            }
            traced[i] = std::move(line);
        }, 4);

        _lines.clear();
        _vertexCount = 0;
        _lineSpeedMin = std::numeric_limits<float>::max();
        _lineSpeedMax = 0.0f;
        for (auto& line : traced) {
            if (line.vertices.size() < params.minPoints) {
                continue;
            }
            for (const auto& vertex : line.vertices) {
                _lineSpeedMin = std::min(_lineSpeedMin, vertex.speed);
                _lineSpeedMax = std::max(_lineSpeedMax, vertex.speed);
            }
            _vertexCount += static_cast<int>(line.vertices.size());
            _lines.add(std::move(line));
        }
        if (_lines.empty()) {
            _lineSpeedMin = _lineSpeedMax = 0.0f;
        }
    }

    void Streamlines::build()
    {
        ++_buildCount;
        if (_lines.empty() || _radius <= 0.0f) {
            show(nullptr);
            return;
        }
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        GraphicsDevice* device = engine ? engine->graphicsDevice().get() : nullptr;
        if (!device) {
            spdlog::warn("[streamlines] entity '{}' has no engine with a graphics device; nothing drawn",
                entity() ? entity()->name() : std::string{});
            show(nullptr);
            return;
        }

        TubeMeshParams params;
        params.radius = _radius * longestSide(_field->domain);
        params.segments = 6;
        params.capEnds = true;
        if (_colorBy == ColorBy::Solid) {
            const Vec4f c{_color.r, _color.g, _color.b, 1.0f};
            params.transferFn.addStop(0.0f, c);
            params.transferFn.addStop(1.0f, c);
        } else {
            const auto names = presets::names();
            params.transferFn = presets::byName(names[static_cast<size_t>(_transferFunction)]);
        }
        params.speedMin = speedMin();
        params.speedMax = std::max(speedMax(), params.speedMin + 1.0e-20f);

        const TubeMesh tubes = TubeMeshGenerator{}.generate(_lines, params);
        if (tubes.empty()) {
            show(nullptr);
            return;
        }
        show(createEngineMesh(device, tubes).mesh);
    }

    void Streamlines::show(std::shared_ptr<Mesh> mesh)
    {
        Entity* e = entity();
        if (!e) {
            return;
        }
        auto* render = e->findComponent<RenderComponent>();
        if (!mesh) {
            if (render) {
                render->clearMeshInstances();
            }
            return;
        }
        if (!render) {
            render = static_cast<RenderComponent*>(e->addComponent<RenderComponent>());
            if (!render) {
                spdlog::warn("[streamlines] entity '{}' cannot have a render component; nothing drawn", e->name());
                return;
            }
            _ownsRenderComponent = true;
        }
        render->setType("asset");
        render->clearMeshInstances();
        render->addMeshInstance(std::make_unique<MeshInstance>(std::move(mesh), _material, e));
    }

    void Streamlines::clear()
    {
        _hasTraced = false;
        _hasBuilt = false;
        _lines.clear();
        _vertexCount = 0;
        _lineSpeedMin = _lineSpeedMax = 0.0f;
        show(nullptr);
    }
}
