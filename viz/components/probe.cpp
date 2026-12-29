// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "probe.h"

#include <atomic>
#include <utility>
#include <vector>

#include "framework/components/componentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/entity.h"
#include "scene/materials/standardMaterial.h"
#include "spdlog/spdlog.h"

#include "../algorithms/detailProbe.h"
#include "../volumeDetail.h"
#include "coloredMesh.h"
#include "detailReads.h"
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

    struct Probe::Details
    {
        struct Key
        {
            std::shared_ptr<const VolumeDetail> detail;
            Vec3f boxMin{}, boxMax{}, from{}, to{};
            int count = 1;
            bool operator==(const Key&) const = default;
        };
        detail_components::DetailReads<Key, ProbeProfile> reads;    // no samples: it could not be read
    };

    Probe::Probe()
        : _details(std::make_unique<Details>())
        , _material(detail_components::instanceColorMaterial("probe", 0.5f))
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
            _next.reset();
        }
    }

    void Probe::setBlend(std::shared_ptr<const Volume3D> next, const float alpha)
    {
        _next = std::move(next);
        _alpha = std::isfinite(alpha) ? std::clamp(alpha, 0.0f, 1.0f) : 0.0f;
    }

    bool Probe::blending() const
    {
        return _volume && _next && _alpha > 0.0f && _next != _volume && _next->valid() && _next->dims == _volume->dims;
    }

    bool Probe::computing() const { return _details->reads.computing(); }

    std::array<Vec3f, 2> Probe::ends(const Domain3D& box) const { return {inBox(box, _position), inBox(box, _end)}; }

    uint64_t Probe::sharpId(const Volume3D& volume) const
    {
        for (const auto& e : _details->reads.entries()) if (e->key.detail == volume.detail && !e->data.samples.empty()) return e->id;
        return 0;
    }

    ProbeProfile Probe::profileOf(const Volume3D& volume) const
    {
        const uint64_t id = sharpId(volume);
        for (const auto& e : _details->reads.entries()) if (id != 0 && e->id == id) return e->data;
        const auto [from, to] = ends(volume.domain);
        if (_shape == Shape::Line) return probeLine(volume, from, to, _samples);
        ProbeProfile one;
        one.samples.push_back(probeAt(volume, from));
        summarize(one);
        return one;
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
        std::vector<Details::Key> wanted;
        for (const Volume3D* v : {_volume.get(), _next.get()}) {
            if (!scalars || !v || !v->valid() || !v->detail) continue;
            const auto [from, to] = ends(v->domain);
            wanted.push_back({v->detail, v->domain.min, v->domain.max, from, _shape == Shape::Line ? to : from, count()});
        }
        if (wanted.empty()) {
            _details->reads.stop();
            _details->reads.clear();
        } else {
            _details->reads.update(wanted, [](const Details::Key& key, const std::atomic<bool>& stop) {
                ProbeProfile out = probeDetail(*key.detail, {key.boxMin, key.boxMax}, key.from, key.to, key.count, &stop);
                if (out.samples.empty() && !stop) spdlog::warn("[probe] the volume cannot be read there; the values are a coarser one's");
                return out;
            });
        }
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
        const bool mixing = scalars && blending();
        const Key key{vectors ? static_cast<const void*>(_field.get()) : static_cast<const void*>(_volume.get()),
            vectors ? _field->version : _volume->version, mixing ? _next.get() : nullptr, mixing ? _next->version : 0,
            scalars ? sharpId(*_volume) : 0, mixing ? sharpId(*_next) : 0, mixing ? _alpha : 0.0f, vectors, _shape, _position, _end, _samples, _showMarker,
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
        const auto [from, to] = ends(d);
        const bool line = _shape == Shape::Line;
        if (!vectors) {
            _profile = profileOf(*_volume);
            if (blending()) blendProfile(_profile, profileOf(*_next), _alpha);
        } else if (line) {
            _profile = probeLine(*_field, from, to, _samples);
        } else {
            _profile = {};
            _profile.samples.push_back(probeAt(*_field, from));
            summarize(_profile);
        }
        _at = _profile.samples.front();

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
