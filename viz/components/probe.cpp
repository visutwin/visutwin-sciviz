// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "probe.h"

#include <utility>
#include <vector>

#include "framework/components/componentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/entity.h"
#include "scene/materials/standardMaterial.h"

#include "coloredMesh.h"
#include "finite.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        Vec3f fractions(const Vector3& value)
        {
            return {std::clamp(value.getX(), 0.0f, 1.0f), std::clamp(value.getY(), 0.0f, 1.0f), std::clamp(value.getZ(), 0.0f, 1.0f)};
        }

        Vec3f inBox(const Domain3D& d, const Vec3f& f)
        {
            return {d.min[0] + f[0] * (d.max[0] - d.min[0]), d.min[1] + f[1] * (d.max[1] - d.min[1]), d.min[2] + f[2] * (d.max[2] - d.min[2])};
        }
    }

    Probe::Probe()
        : _material(detail_components::instanceColorMaterial("probe", 0.5f))
    {
    }

    Probe::~Probe() = default;

    void Probe::setVolume(std::shared_ptr<const Volume3D> volume)
    {
        _volume = std::move(volume);
        if (_volume) {
            _field.reset();
        }
    }

    void Probe::setField(std::shared_ptr<const VectorField3D> field)
    {
        _field = std::move(field);
        if (_field) {
            _volume.reset();
        }
    }

    void Probe::setPosition(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        _position = fractions(value);
    }

    void Probe::setEnd(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        _end = fractions(value);
    }

    void Probe::initialize() { refresh(); }
    void Probe::update(float /*dt*/) { refresh(); }

    void Probe::refresh()
    {
        const bool vectors = _field && _field->valid();
        const bool scalars = !vectors && _volume && _volume->valid();
        if (!vectors && !scalars) {
            if (_hasComputed) {
                _hasComputed = false;
                _at = {};
                _profile = {};
                if (auto* render = entity() ? entity()->findComponent<RenderComponent>() : nullptr) {
                    detail_components::removeDrawn(*render, _material.get());
                }
            }
            return;
        }
        const Key key{vectors ? static_cast<const void*>(_field.get()) : static_cast<const void*>(_volume.get()),
            vectors ? _field->version : _volume->version, vectors, _shape, _position, _end, _samples, _showMarker,
            _color.r, _color.g, _color.b, _color.a, _size};
        if (_hasComputed && key == _computed) {
            return;
        }
        _computed = key;
        _hasComputed = true;
        compute();
    }

    void Probe::compute()
    {
        ++_computeCount;
        const bool vectors = _field && _field->valid();
        const Domain3D& d = vectors ? _field->domain : _volume->domain;
        const Vec3f from = inBox(d, _position), to = inBox(d, _end);
        const bool line = _shape == Shape::Line;
        _at = vectors ? probeAt(*_field, from) : probeAt(*_volume, from);
        if (line) {
            _profile = vectors ? probeLine(*_field, from, to, _samples) : probeLine(*_volume, from, to, _samples);
        } else {
            _profile = {};
            _profile.samples.push_back(_at);
            if (_at.valid) {
                _profile.validCount = 1;
                _profile.min = _profile.max = _profile.mean = _at.value;
            }
        }

        const bool blend = _color.a < 1.0f;
        if (blend != (_material->alphaMode() == AlphaMode::BLEND)) {
            _material->setAlphaMode(blend ? AlphaMode::BLEND : AlphaMode::OPAQUE);
        }
        std::vector<GlyphInstance> instances;
        GlyphTemplate marker;
        if (_showMarker) {
            const float radius = _size * std::max({d.extentX(), d.extentY(), d.extentZ()});
            marker = probeMarker(from, to, line, radius);
            GlyphInstance one;   // the marker is built where it lies
            one.color = {_color.r, _color.g, _color.b, _color.a};
            instances.push_back(one);
        }
        std::shared_ptr<Mesh> mesh;   // uploaded anew: the marker's shape follows the probe
        detail_components::showInstanced(entity(), marker, mesh, instances, _material, _ownsRenderComponent, "probe");
    }

    const Material* Probe::drawnMaterial() const { return _material.get(); }
}
