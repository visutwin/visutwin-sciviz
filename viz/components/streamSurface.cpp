// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
#include "streamSurface.h"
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

#include "../algorithms/streamSurface3d.h"
#include "../bridge/tubeMeshBridge.h"
#include "../data/transferFunctionPresets.h"
#include "../bridge/engineShaderBits.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        Vec3f toVec(const Vector3& v) { return {v.getX(), v.getY(), v.getZ()}; }
        Vector3 toVector(const Vec3f& v) { return Vector3(v[0], v[1], v[2]); }

        Vec3f clamp01(const Vector3& value)
        {
            const Vec3f v = toVec(value);
            return {std::clamp(v[0], 0.0f, 1.0f), std::clamp(v[1], 0.0f, 1.0f), std::clamp(v[2], 0.0f, 1.0f)};
        }

        /// The unit direction, so the front advances evenly; non-finite data reads as zero, stopping the point.
        class UnitField final : public IVectorField3D
        {
        public:
            explicit UnitField(const VectorField3D& field) : _field(field) {}
            [[nodiscard]] bool isValid() const override { return _field.valid(); }
            [[nodiscard]] const Domain3D& bounds() const override { return _field.domain; }
            [[nodiscard]] Vec3f sampleAt(const Vec3f& p) const override
            {
                const Vec3f v = _field.sampleTrilinear(p);
                const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if (!std::isfinite(l) || !(l > 0.0f)) {
                    return {0.0f, 0.0f, 0.0f};
                }
                return {v[0] / l, v[1] / l, v[2] / l};
            }

        private:
            const VectorField3D& _field;
        };
    }

    StreamSurfaceComponent::StreamSurfaceComponent()
        : _material(std::make_shared<StandardMaterial>())
    {
        _material->setName("streamSurface");
        _material->setDiffuse(Color(1.0f, 1.0f, 1.0f, 1.0f));   // vertex colours carry the colour
        _material->setMetalness(0.0f);
        _material->setUseMetalness(true);
        _material->setGloss(0.35f);
        _material->setShaderVariantKey(_material->shaderVariantKey() | kShaderVariantVertexColors);
        _material->setVertexColorGamma(true);
        setTwoSided(true);
    }

    StreamSurfaceComponent::~StreamSurfaceComponent() = default;

    void StreamSurfaceComponent::setSeeds(std::vector<Vec3f> seeds)
    {
        _seeds = std::move(seeds);
        ++_seedsVersion;
    }

    Vector3 StreamSurfaceComponent::seedStart() const { return toVector(_seedStart); }
    void StreamSurfaceComponent::setSeedStart(const Vector3& value) { if (!detail_components::finite(value)) return; _seedStart = clamp01(value); }
    Vector3 StreamSurfaceComponent::seedEnd() const { return toVector(_seedEnd); }
    void StreamSurfaceComponent::setSeedEnd(const Vector3& value) { if (!detail_components::finite(value)) return; _seedEnd = clamp01(value); }

    void StreamSurfaceComponent::setTransferFunction(const int value)
    {
        const int count = static_cast<int>(presets::names().size());
        _transferFunction = std::clamp(value, 0, count - 1);
    }

    float StreamSurfaceComponent::opacity() const { return _material->opacity(); }
    void StreamSurfaceComponent::setOpacity(const float value)
    {
        if (!std::isfinite(value)) return;
        const float opacity = std::clamp(value, 0.0f, 1.0f);
        const bool blend = opacity < 1.0f;
        _material->setOpacity(opacity);
        if (blend != (_material->alphaMode() == AlphaMode::BLEND)) {
            _material->setAlphaMode(blend ? AlphaMode::BLEND : AlphaMode::OPAQUE);
        }
    }

    float StreamSurfaceComponent::gloss() const { return _material->gloss(); }
    void StreamSurfaceComponent::setGloss(const float value) { if (!std::isfinite(value)) return; _material->setGloss(value); }

    bool StreamSurfaceComponent::twoSided() const { return _material->twoSidedLighting(); }
    void StreamSurfaceComponent::setTwoSided(const bool value)
    {
        _material->setTwoSidedLighting(value);
        _material->setCullMode(value ? CullMode::CULLFACE_NONE : CullMode::CULLFACE_BACK);
    }

    void StreamSurfaceComponent::initialize() { refresh(); }
    void StreamSurfaceComponent::update(float /*dt*/) { refresh(); }

    void StreamSurfaceComponent::refresh()
    {
        if (!_field || !_field->valid()) {
            if (_hasComputed) {
                _hasComputed = false;
                _vertexCount = _triangleCount = 0;
                show(nullptr);
            }
            return;
        }
        const Key key{_field.get(), _field->version, _seedsVersion, _seedStart, _seedEnd, _seedCount, _steps, _stepSize,
            _maxGap, _colorBy, _transferFunction, _color.r, _color.g, _color.b};
        if (_hasComputed && key == _computed) {
            return;
        }
        _computed = key;
        _hasComputed = true;
        compute();
    }

    void StreamSurfaceComponent::compute()
    {
        ++_computeCount;
        const Domain3D& d = _field->domain;
        const float longest = std::max({d.extentX(), d.extentY(), d.extentZ()});

        std::vector<Vec3f> seeds = _seeds;
        if (seeds.size() < 2) {
            seeds.clear();
            for (int i = 0; i < _seedCount; ++i) {
                const float f = static_cast<float>(i) / static_cast<float>(_seedCount - 1);
                Vec3f p{};
                for (int a = 0; a < 3; ++a) {
                    const float frac = _seedStart[a] + (_seedEnd[a] - _seedStart[a]) * f;
                    p[a] = d.min[a] + frac * (d.max[a] - d.min[a]);
                }
                seeds.push_back(p);
            }
        }

        StreamSurfaceParams params;
        params.steps = _steps;
        params.stepSize = _stepSize * longest;   // unit samples: time is distance
        params.maxGap = _maxGap * longest;
        params.minSpeed = 0.5f;                  // unit length, or zero where the flow stops
        const StreamSurface surface = StreamSurface3D::compute(UnitField(*_field), seeds, params);

        _vertexCount = static_cast<int>(surface.positions.size());
        _triangleCount = static_cast<int>(surface.triangleCount());
        if (surface.empty()) {
            show(nullptr);
            return;
        }
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        GraphicsDevice* device = engine ? engine->graphicsDevice().get() : nullptr;
        if (!device) {
            spdlog::warn("[streamSurface] entity '{}' has no engine with a graphics device; nothing drawn",
                entity() ? entity()->name() : std::string{});
            show(nullptr);
            return;
        }

        // The tube bridge's vertex layout carries vertex colours.
        float tMax = 0.0f;
        for (const float t : surface.times) tMax = std::max(tMax, t);
        TransferFunction1D tf;
        if (_colorBy == ColorBy::Solid) {
            tf.addStop(0.0f, {_color.r, _color.g, _color.b, 1.0f});
            tf.addStop(1.0f, {_color.r, _color.g, _color.b, 1.0f});
        } else {
            tf = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
        }
        TubeMesh mesh;
        mesh.vertices.resize(surface.positions.size());
        for (size_t i = 0; i < surface.positions.size(); ++i) {
            auto& v = mesh.vertices[i];
            v.position = surface.positions[i];
            v.normal = surface.normals[i];
            v.color = tf.sample(tMax > 0.0f ? surface.times[i] / tMax : 0.0f);
        }
        mesh.indices = surface.indices;
        show(createEngineMesh(device, mesh).mesh);
    }

    void StreamSurfaceComponent::show(std::shared_ptr<Mesh> mesh)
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
                spdlog::warn("[streamSurface] entity '{}' cannot have a render component; nothing drawn", e->name());
                return;
            }
            _ownsRenderComponent = true;
        }
        render->setType("asset");
        detail_components::removeDrawn(*render, _material.get());
        render->addMeshInstance(std::make_unique<MeshInstance>(std::move(mesh), _material, e));
    }

    const Material* StreamSurfaceComponent::drawnMaterial() const { return _material.get(); }
}
