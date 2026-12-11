// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
#include "particles.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "framework/components/render/renderComponent.h"
#include "framework/entity.h"
#include "scene/materials/standardMaterial.h"

#include "../algorithms/glyphGenerator3d.h"
#include "../data/transferFunctionPresets.h"
#include "coloredMesh.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        float finiteOr(const float value, const float fallback) { return std::isfinite(value) ? value : fallback; }
        Vec3f fraction(const Vector3& v)
        {
            return {std::clamp(v.getX(), 0.0f, 1.0f), std::clamp(v.getY(), 0.0f, 1.0f), std::clamp(v.getZ(), 0.0f, 1.0f)};
        }
    }

    Particles::Particles()
        : _material(detail_components::instanceColorMaterial("particles", 0.3f))
    {
        const auto names = presets::names();
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == "inferno") _transferFunction = static_cast<int>(i);
        }
    }

    Particles::~Particles() = default;

    void Particles::setTimeScale(const float value) { _timeScale = std::max(finiteOr(value, _timeScale), 0.0f); }
    void Particles::setEmitRate(const float value) { _emitRate = std::max(finiteOr(value, _emitRate), 0.0f); }
    void Particles::setLifetimeMin(const float value)
    {
        _lifetimeMin = std::max(finiteOr(value, _lifetimeMin), 1e-3f);
        _lifetimeMax = std::max(_lifetimeMax, _lifetimeMin);
    }
    void Particles::setLifetimeMax(const float value)
    {
        _lifetimeMax = std::max(finiteOr(value, _lifetimeMax), 1e-3f);
        _lifetimeMin = std::min(_lifetimeMin, _lifetimeMax);
    }
    void Particles::setMaxParticles(const int value) { _maxParticles = std::clamp(value, 1, 1'000'000); }
    void Particles::setSeeds(std::vector<Vec3f> seeds) { _seeds = std::move(seeds); }
    Vector3 Particles::seedMin() const { return {_seedMin[0], _seedMin[1], _seedMin[2]}; }
    void Particles::setSeedMin(const Vector3& value) { _seedMin = fraction(value); }
    Vector3 Particles::seedMax() const { return {_seedMax[0], _seedMax[1], _seedMax[2]}; }
    void Particles::setSeedMax(const Vector3& value) { _seedMax = fraction(value); }
    void Particles::setRadius(const float value) { _radius = std::max(finiteOr(value, _radius), 0.0f); }
    void Particles::setTransferFunction(const int value)
    {
        _transferFunction = std::clamp(value, 0, static_cast<int>(presets::names().size()) - 1);
    }
    void Particles::setSpeedMin(const float value)
    {
        _speedMin = finiteOr(value, _speedMin);
        _autoRange = false;
    }
    void Particles::setSpeedMax(const float value)
    {
        _speedMax = finiteOr(value, _speedMax);
        _autoRange = false;
    }

    void Particles::reset()
    {
        _system.clear();
        _time = 0.0f;
        draw();
    }

    void Particles::configure()
    {
        const Domain3D& d = _field->domain;
        ParticleSystemParams& p = _system.params();
        p.maxParticles = static_cast<uint32_t>(_maxParticles);
        p.emitRate = _emitRate;
        p.minLifetime = _lifetimeMin;
        p.maxLifetime = _lifetimeMax;
        p.boundary = _boundary == Boundary::Kill ? BoundaryBehavior::Kill : BoundaryBehavior::Respawn;
        p.seeding = _seeds.empty() ? SeedStrategy::Volume : SeedStrategy::Manual;
        VolumeSeedConfig box;
        for (int a = 0; a < 3; ++a) {
            const float lo = std::min(_seedMin[a], _seedMax[a]), hi = std::max(_seedMin[a], _seedMax[a]);
            box.domainMin[a] = d.min[a] + lo * (d.max[a] - d.min[a]);
            box.domainMax[a] = d.min[a] + hi * (d.max[a] - d.min[a]);
        }
        _system.setVolumeSeed(box);
        _system.setManualSeed({_seeds});

        if (_autoRange && (_rangeOf != _field.get() || _rangeVersion != _field->version)) {
            float slowest = std::numeric_limits<float>::max(), fastest = 0.0f;
            for (const Vec3f& v : _field->values) {
                const float s = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if (std::isfinite(s)) {
                    slowest = std::min(slowest, s);
                    fastest = std::max(fastest, s);
                }
            }
            _speedMin = slowest > fastest ? 0.0f : slowest;
            _speedMax = fastest;
            _rangeOf = _field.get();
            _rangeVersion = _field->version;
        }
    }

    void Particles::step(const float fieldTime)
    {
        if (!_field || !_field->valid()) {
            if (_system.aliveCount() > 0) {
                _system.clear();
            }
            draw();
            return;
        }
        if (!(fieldTime > 0.0f) || !std::isfinite(fieldTime)) {
            return;   // paused, or not a time: what is drawn stays
        }
        configure();
        // Sub-steps keep RK4 stable when a frame (or a hand-made step) is long.
        const int steps = static_cast<int>(std::clamp(std::ceil(fieldTime / 0.05f), 1.0f, 20.0f));   // clamped as a float: the cast is UB out of range
        const float h = fieldTime / static_cast<float>(steps);
        const VectorField3D& field = *_field;
        for (int i = 0; i < steps && h > 0.0f; ++i) {
            _system.emit(h);
            _system.advect([&field](const Vec3f& p) { return field.sampleTrilinear(p); }, field.domain, h);
        }
        _time += fieldTime;
        draw();
    }

    void Particles::draw()
    {
        Entity* e = entity();
        if (!e) {
            return;
        }
        if (!_field || _system.aliveCount() == 0) {
            if (auto* render = e->findComponent<RenderComponent>()) {
                detail_components::removeDrawn(*render, _material.get());
            }
            return;
        }
        const Domain3D& d = _field->domain;
        const float size = _radius * std::max({d.extentX(), d.extentY(), d.extentZ()});
        const TransferFunction1D colors = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
        const float span = _speedMax > _speedMin ? _speedMax - _speedMin : 1.0f;
        const Vec4f solid{_color.r, _color.g, _color.b, 1.0f};

        std::vector<GlyphInstance> instances;
        instances.reserve(_system.aliveCount());
        for (const GPUParticle& p : _system.particles()) {
            if ((p.flags & 1u) == 0) {
                continue;
            }
            // Shrinks over the last 30% of its life rather than fading: no sorting needed.
            const float life = p.lifetime > 0.0f ? p.age / p.lifetime : 0.0f;
            const float r = size * std::clamp((1.0f - life) / 0.3f, 0.0f, 1.0f);
            if (r <= 0.0f) {
                continue;
            }
            GlyphInstance instance;
            instance.model[0] = instance.model[5] = instance.model[10] = r;
            instance.model[12] = p.position[0];
            instance.model[13] = p.position[1];
            instance.model[14] = p.position[2];
            if (_colorBy == ColorBy::Solid) {
                instance.color = solid;
            } else {
                const float s = std::sqrt(p.velocity[0] * p.velocity[0] + p.velocity[1] * p.velocity[1] + p.velocity[2] * p.velocity[2]);
                instance.color = colors.sample(std::clamp((s - _speedMin) / span, 0.0f, 1.0f));
                instance.color[3] = 1.0f;
            }
            instances.push_back(instance);
        }
        const GlyphTemplate shape = _sphere ? GlyphTemplate{} : sphereGlyphTemplate(1);
        detail_components::showInstanced(e, shape, _sphere, instances, _material, _ownsRenderComponent, "particles", &_instanceBuffers);
    }

    ColorScale Particles::colorScale() const
    {
        ColorScale scale;
        if (!_field || !_field->valid() || _colorBy == ColorBy::Solid) {
            return scale;
        }
        scale.colors = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
        scale.min = _speedMin;
        scale.max = _speedMax;
        scale.quantity = "speed";
        scale.unit = _field->unit;
        scale.valid = true;
        return scale;
    }

    const Material* Particles::drawnMaterial() const { return _material.get(); }

    void Particles::initialize() { draw(); }

    void Particles::update(const float dt)
    {
        // A stalled frame (a breakpoint, a window drag) is not a jump in the flow.
        step(_playing ? std::min(dt, 0.1f) * _timeScale : 0.0f);
    }
}
