// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
#include "tracedLines.h"

#include <algorithm>
#include <cmath>
#include <iterator>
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
#include "../generators/tubeMeshGenerator.h"
#include "../types/lineScalars.h"
#include "../volume.h"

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
    }

    TracedLines::TracedLines()
        : _material(std::make_shared<StandardMaterial>())
    {
        _material->setName("tracedLines");
        _material->setDiffuse(Color(1.0f, 1.0f, 1.0f, 1.0f));   // the vertex colours carry the colour
        _material->setMetalness(0.0f);
        _material->setUseMetalness(true);
        _material->setGloss(0.4f);
        // The tubes' vertex colours: values through a colormap, authored sRGB.
        constexpr uint64_t vertexColorsBit = 1ull << 21;
        _material->setShaderVariantKey(_material->shaderVariantKey() | vertexColorsBit);
        _material->setVertexColorGamma(true);
    }

    TracedLines::~TracedLines() = default;

    // ── Seeds ──────────────────────────────────────────────────────────

    void TracedLines::setSeeds(std::vector<Vec3f> seeds)
    {
        _seeds = std::move(seeds);
        ++_seedsVersion;
    }

    void TracedLines::setSeedCount(const int value) { _seedCount = std::clamp(value, 0, 1 << 20); }
    Vector3 TracedLines::seedMin() const { return toVector(_seedMin); }
    void TracedLines::setSeedMin(const Vector3& value) { _seedMin = clamp01(value); }
    Vector3 TracedLines::seedMax() const { return toVector(_seedMax); }
    void TracedLines::setSeedMax(const Vector3& value) { _seedMax = clamp01(value); }
    void TracedLines::setDirection(const Direction value) { _direction = value; }
    void TracedLines::setMaxSteps(const int value) { _maxSteps = std::clamp(value, 1, 1 << 20); }

    // ── How it looks ───────────────────────────────────────────────────

    void TracedLines::setRadius(const float value) { _radius = std::clamp(value, 0.0f, 1.0f); }
    void TracedLines::setColorBy(const ColorBy value) { _colorBy = value; }

    void TracedLines::setTransferFunction(const int value)
    {
        const int count = static_cast<int>(presets::names().size());
        _transferFunction = std::clamp(value, 0, count - 1);
    }

    void TracedLines::setColor(const Color& value) { _color = value; }
    void TracedLines::setColorVolume(std::shared_ptr<const Volume3D> volume) { _colorVolume = std::move(volume); }
    void TracedLines::setValueAutoRange(const bool value) { _valueAutoRange = value; }
    int TracedLines::endCount(const LineEnd reason) const
    {
        const auto i = static_cast<size_t>(reason);
        return i < std::size(_endCounts) ? _endCounts[i] : 0;
    }

    std::vector<uint32_t> TracedLines::linesEnding(const LineEnd reason) const
    {
        std::vector<uint32_t> out;
        for (const auto& line : _lines.lines) {
            if (line.endBackward == reason || line.endForward == reason) {
                out.push_back(static_cast<uint32_t>(line.seedIndex));
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    void TracedLines::setHighlightScale(const float value) { _highlightScale = std::clamp(value, 1.0f, 20.0f); }

    bool TracedLines::nearestLine(const Vec3f& point, uint32_t& seedIndex, float* distance) const
    {
        float best = std::numeric_limits<float>::max();
        bool found = false;
        for (const auto& line : _lines.lines) {
            const auto index = static_cast<uint32_t>(line.seedIndex);
            if (_selection && _selection->isFiltered(index)) {
                continue;   // not drawn, so not there to be picked
            }
            for (size_t i = 0; i + 1 < line.vertices.size(); ++i) {
                // The point's distance from the segment between two vertices.
                const Vec3f& a = line.vertices[i].position;
                const Vec3f& b = line.vertices[i + 1].position;
                const Vec3f ab{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
                const Vec3f ap{point[0] - a[0], point[1] - a[1], point[2] - a[2]};
                const float length2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                const float t = length2 > 0.0f
                    ? std::clamp((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / length2, 0.0f, 1.0f) : 0.0f;
                const float dx = ap[0] - t * ab[0], dy = ap[1] - t * ab[1], dz = ap[2] - t * ab[2];
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best) {
                    best = d2;
                    seedIndex = index;
                    found = true;
                }
            }
        }
        if (found && distance) {
            *distance = std::sqrt(best);
        }
        return found;
    }

    float TracedLines::valueMin() const { return _valueAutoRange ? _lineValueMin : _valueMin; }
    void TracedLines::setValueMin(const float value)
    {
        if (_valueAutoRange) _valueMax = _lineValueMax;   // the other end stays where it was shown
        _valueMin = value;
        _valueAutoRange = false;
    }

    float TracedLines::valueMax() const { return _valueAutoRange ? _lineValueMax : _valueMax; }
    void TracedLines::setValueMax(const float value)
    {
        if (_valueAutoRange) _valueMin = _lineValueMin;
        _valueMax = value;
        _valueAutoRange = false;
    }
    void TracedLines::setAutoRange(const bool value) { _autoRange = value; }

    float TracedLines::speedMin() const { return _autoRange ? _lineSpeedMin : _speedMin; }
    void TracedLines::setSpeedMin(const float value)
    {
        if (_autoRange) _speedMax = _lineSpeedMax;   // the other end stays where it was shown
        _speedMin = value;
        _autoRange = false;
    }

    float TracedLines::speedMax() const { return _autoRange ? _lineSpeedMax : _speedMax; }
    void TracedLines::setSpeedMax(const float value)
    {
        if (_autoRange) _speedMin = _lineSpeedMin;
        _speedMax = value;
        _autoRange = false;
    }

    ColorScale TracedLines::colorScale() const
    {
        ColorScale scale;
        if (_lines.empty() || _colorBy == ColorBy::Solid) {
            return scale;
        }
        const auto names = presets::names();
        scale.colors = presets::byName(names[static_cast<size_t>(_transferFunction)]);
        switch (_colorBy) {
            case ColorBy::Speed:
                scale.min = speedMin();
                scale.max = speedMax();
                scale.quantity = "speed";
                scale.unit = fieldUnit();
                break;
            case ColorBy::Time:
                scale.min = _lineTimeMin;
                scale.max = _lineTimeMax;
                scale.quantity = "time";
                break;
            case ColorBy::Volume:
                if (!_colorVolume || !_colorVolume->valid()) {
                    return scale;   // drawn in the solid colour
                }
                scale.min = valueMin();
                scale.max = valueMax();
                scale.quantity = _colorVolume->quantity.empty() ? std::string("value") : _colorVolume->quantity;
                scale.unit = _colorVolume->unit;
                break;
            case ColorBy::Solid:
                return scale;
        }
        scale.valid = true;
        return scale;
    }

    float TracedLines::gloss() const { return _material->gloss(); }
    void TracedLines::setGloss(const float value) { _material->setGloss(value); }

    float TracedLines::longestSide() const
    {
        const Domain3D* d = fieldDomain();
        return d ? std::max({d->extentX(), d->extentY(), d->extentZ()}) : 1.0f;
    }

    // ── Tracing and building ───────────────────────────────────────────

    void TracedLines::initialize() { refresh(); }
    void TracedLines::update(float /*dt*/) { refresh(); }

    void TracedLines::refresh()
    {
        if (!fieldDomain()) {
            if (_hasTraced || _hasBuilt) {
                clear();
            }
            return;
        }
        const SeedKey seedKey{_seedsVersion, _seedCount, _seedMin, _seedMax, _direction, _maxSteps};
        // Both asked every frame: fieldChanged() remembers what it was asked about.
        const bool fieldMoved = fieldChanged();
        if (!_hasTraced || fieldMoved || !(seedKey == _seeded)) {
            _seeded = seedKey;
            _hasTraced = true;
            trace();
        }
        const BuildKey buildKey{_traceCount, _radius, _colorBy, _transferFunction, _color.r, _color.g, _color.b,
            _color.a, speedMin(), speedMax(), _colorVolume.get(), _colorVolume ? _colorVolume->version : 0,
            _valueAutoRange, _valueAutoRange ? 0.0f : _valueMin, _valueAutoRange ? 0.0f : _valueMax,
            _selection.get(), _selection ? _selection->version() : 0, _mutedColor.r, _mutedColor.g, _mutedColor.b,
            _highlightScale};
        if (!_hasBuilt || !(buildKey == _built)) {
            _built = buildKey;
            _hasBuilt = true;
            build();
        }
    }

    std::vector<Vec3f> TracedLines::seedPoints() const
    {
        if (!_seeds.empty()) {
            return _seeds;
        }
        const Domain3D& d = *fieldDomain();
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
                p[a] = d.min[a] + (lo + (hi - lo) * h[a]) * (d.max[a] - d.min[a]);
            }
            points.push_back(p);
        }
        return points;
    }

    void TracedLines::trace()
    {
        ++_traceCount;
        const std::vector<Vec3f> seeds = seedPoints();
        std::vector<Polyline3D> traced(seeds.size());
        parallelFor(seeds.size(), [&](const size_t i) { traced[i] = traceSeed(seeds[i], i); }, 4);

        _lines.clear();
        _vertexCount = 0;
        std::fill(std::begin(_endCounts), std::end(_endCounts), 0);
        _lineSpeedMin = _lineTimeMin = std::numeric_limits<float>::max();
        _lineSpeedMax = _lineTimeMax = std::numeric_limits<float>::lowest();
        for (auto& line : traced) {
            if (line.vertices.size() < 2) {
                continue;
            }
            for (const auto& vertex : line.vertices) {
                _lineSpeedMin = std::min(_lineSpeedMin, vertex.speed);
                _lineSpeedMax = std::max(_lineSpeedMax, vertex.speed);
                _lineTimeMin = std::min(_lineTimeMin, vertex.time);
                _lineTimeMax = std::max(_lineTimeMax, vertex.time);
            }
            _vertexCount += static_cast<int>(line.vertices.size());
            for (const LineEnd end : {line.endBackward, line.endForward}) {
                if (const auto i = static_cast<size_t>(end); i < std::size(_endCounts)) ++_endCounts[i];
            }
            _lines.add(std::move(line));
        }
        if (_lines.empty()) {
            _lineSpeedMin = _lineSpeedMax = _lineTimeMin = _lineTimeMax = 0.0f;
        }
    }

    void TracedLines::build()
    {
        ++_buildCount;
        _drawnLineCount = 0;
        for (const auto& line : _lines.lines) {
            if (!_selection || !_selection->isFiltered(static_cast<uint32_t>(line.seedIndex))) ++_drawnLineCount;
        }
        if (_lines.empty() || _radius <= 0.0f) {
            show(nullptr);
            return;
        }
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        GraphicsDevice* device = engine ? engine->graphicsDevice().get() : nullptr;
        if (!device) {
            spdlog::warn("[viz lines] entity '{}' has no engine with a graphics device; nothing drawn",
                entity() ? entity()->name() : std::string{});
            show(nullptr);
            return;
        }

        TubeMeshParams params;
        params.radius = _radius * longestSide();
        params.segments = 6;
        params.capEnds = true;
        const bool byVolume = _colorBy == ColorBy::Volume && _colorVolume && _colorVolume->valid();
        if (_colorBy == ColorBy::Solid || (_colorBy == ColorBy::Volume && !byVolume)) {
            const Vec4f c{_color.r, _color.g, _color.b, 1.0f};
            params.transferFn.addStop(0.0f, c);
            params.transferFn.addStop(1.0f, c);
        } else {
            const auto names = presets::names();
            params.transferFn = presets::byName(names[static_cast<size_t>(_transferFunction)]);
        }

        // The generator colours by each vertex's speed over [speedMin, speedMax]; by time or by
        // the colour volume, the lines go in with those values in place of their speeds, over
        // the values' own span.
        const LineSet3D* source = &_lines;
        LineSet3D recoloured;
        if (_colorBy == ColorBy::Time) {
            recoloured.lines = _lines.lines;
            for (auto& line : recoloured.lines) {
                for (auto& vertex : line.vertices) {
                    vertex.speed = vertex.time;
                }
            }
            source = &recoloured;
            params.speedMin = _lineTimeMin;
            params.speedMax = std::max(_lineTimeMax, _lineTimeMin + 1.0e-20f);
        } else if (byVolume) {
            // Kept on the lines as a channel, named for what the volume measures.
            const LineChannel& channel = sampleChannel(_lines,
                _colorVolume->quantity.empty() ? std::string("value") : _colorVolume->quantity, *_colorVolume,
                _colorVolume->unit);
            recoloured.lines = _lines.lines;
            size_t next = 0;
            for (auto& line : recoloured.lines) {
                for (auto& vertex : line.vertices) {
                    vertex.speed = channel.values[next++];
                }
            }
            source = &recoloured;
            _lineValueMin = channel.min;
            _lineValueMax = channel.max;
            params.speedMin = valueMin();
            params.speedMax = std::max(valueMax(), params.speedMin + 1.0e-20f);
        } else {
            params.speedMin = speedMin();
            params.speedMax = std::max(speedMax(), params.speedMin + 1.0e-20f);
        }

        TubeMesh tubes;
        if (!_selection) {
            tubes = TubeMeshGenerator{}.generate(*source, params);
        } else {
            // By the selection: filtered lines left out; the rest in up to four lots, each drawn
            // its own way (as it is or muted, at the radius or thicker) and joined into one mesh.
            const bool muting = _selection->hasSelection();
            LineSet3D lots[4];   // bit 0: muted, bit 1: highlighted
            for (const auto& line : source->lines) {
                const auto index = static_cast<uint32_t>(line.seedIndex);
                if (_selection->isFiltered(index)) {
                    continue;
                }
                const int lot = (muting && !_selection->isSelected(index) ? 1 : 0) | (_selection->isHighlighted(index) ? 2 : 0);
                lots[lot].lines.push_back(line);
            }
            for (int lot = 0; lot < 4; ++lot) {
                if (lots[lot].lines.empty()) {
                    continue;
                }
                TubeMeshParams drawn = params;
                if (lot & 1) {
                    const Vec4f c{_mutedColor.r, _mutedColor.g, _mutedColor.b, 1.0f};
                    drawn.transferFn = TransferFunction1D{};
                    drawn.transferFn.addStop(0.0f, c);
                    drawn.transferFn.addStop(1.0f, c);
                }
                if (lot & 2) {
                    drawn.radius *= _highlightScale;
                }
                const TubeMesh part = TubeMeshGenerator{}.generate(lots[lot], drawn);
                const auto base = static_cast<uint32_t>(tubes.vertices.size());
                tubes.vertices.insert(tubes.vertices.end(), part.vertices.begin(), part.vertices.end());
                tubes.indices.reserve(tubes.indices.size() + part.indices.size());
                for (const uint32_t i : part.indices) tubes.indices.push_back(base + i);
            }
        }
        if (tubes.empty()) {
            show(nullptr);
            return;
        }
        show(createEngineMesh(device, tubes).mesh);
    }

    void TracedLines::show(std::shared_ptr<Mesh> mesh)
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
                spdlog::warn("[viz lines] entity '{}' cannot have a render component; nothing drawn", e->name());
                return;
            }
            _ownsRenderComponent = true;
        }
        render->setType("asset");
        render->clearMeshInstances();
        render->addMeshInstance(std::make_unique<MeshInstance>(std::move(mesh), _material, e));
    }

    void TracedLines::clear()
    {
        _hasTraced = false;
        _hasBuilt = false;
        forgetField();
        _lines.clear();
        _vertexCount = 0;
        _lineSpeedMin = _lineSpeedMax = _lineTimeMin = _lineTimeMax = 0.0f;
        _lineValueMin = _lineValueMax = 0.0f;
        _drawnLineCount = 0;
        std::fill(std::begin(_endCounts), std::end(_endCounts), 0);
        show(nullptr);
    }
}
