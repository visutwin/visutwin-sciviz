// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "timeSeriesSource.h"

#include <algorithm>
#include <limits>
#include <vector>

#include "framework/components/script/scriptComponent.h"
#include "framework/entity.h"

#include "dataSetSource.h"
#include "glyphs.h"
#include "isosurface.h"
#include "pathlines.h"
#include "probe.h"
#include "slice.h"
#include "streamSurface.h"
#include "streamlines.h"
#include "volumeRender.h"
#include "../temporal/frameBlend.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        /// The entity's script S, unless removed beside its siblings.
        template <class S>
        S* sibling(Entity& entity)
        {
            auto* scripts = entity.script();
            S* script = scripts ? dynamic_cast<S*>(scripts->get(S::scriptName())) : nullptr;
            return script && !script->parked() ? script : nullptr;
        }
    }

    void TimeSeriesSource::setTime(const float value)
    {
        if (!std::isfinite(value)) return;
        _time = value;
        _followLatest = false;
    }

    template <class T>
    std::shared_ptr<const T> TimeSeriesSource::shown(const TimeSeries<T>& series, Mixed<T>& mixed)
    {
        const auto frames = series.frames();
        if (frames.empty()) {
            return nullptr;
        }
        const auto b = TimeSeries<T>::bracket(frames, _time);
        _frameIndex = static_cast<int>(b.lower);
        _frameTime = frames[b.lower].time;
        const std::shared_ptr<const T>& from = frames[b.lower].data;
        const std::shared_ptr<const T>& to = frames[b.upper].data;
        if (!_interpolate || b.lower == b.upper || !(b.alpha > 0.0f) || !from || !to) {
            mixed = {};
            return from;
        }
        if (mixed.a != from.get() || mixed.b != to.get() || mixed.alpha != b.alpha || !mixed.data) {
            mixed = {from.get(), to.get(), b.alpha, blendFrames(*from, *to, b.alpha)};
        }
        // Frames not sampled alike cannot be mixed: the one in force.
        return mixed.data ? mixed.data : from;
    }

    void TimeSeriesSource::initialize() { refresh(); }

    void TimeSeriesSource::update(const float dt)
    {
        if (_playing && !_followLatest && std::isfinite(dt)) {
            _time += static_cast<double>(dt) * static_cast<double>(_speed);
        }
        refresh();
    }

    void TimeSeriesSource::refresh()
    {
        const bool hasVolumes = _volumes && !_volumes->empty();
        const bool hasFields = _fields && !_fields->empty();
        const bool hasSets = _dataSets && !_dataSets->empty();
        _frameCount = static_cast<int>(hasVolumes ? _volumes->size() : hasFields ? _fields->size() : hasSets ? _dataSets->size() : 0);
        if (!hasVolumes && !hasFields && !hasSets) {
            _timeMin = _timeMax = _frameTime = 0.0;
            _frameIndex = -1;
            return;
        }
        _timeMin = std::numeric_limits<double>::infinity();
        _timeMax = -_timeMin;
        const auto span = [this](const auto& series) {
            _timeMin = std::min(_timeMin, series.timeMin());
            _timeMax = std::max(_timeMax, series.timeMax());
        };
        if (hasVolumes) span(*_volumes);
        if (hasFields) span(*_fields);
        if (hasSets) span(*_dataSets);
        if (_followLatest) {
            _time = _timeMax;
        } else if (_time > _timeMax) {
            _time = _playing && _loop && _speed > 0.0f ? _timeMin : _timeMax;
            if (!_loop) _playing = false;
        } else if (_time < _timeMin) {
            _time = _playing && _loop && _speed < 0.0f ? _timeMax : _timeMin;
            if (!_loop && _speed < 0.0f) _playing = false;
        }

        Entity* e = entity();
        if (!e) {
            return;
        }
        if (hasSets) {
            const auto data = shown(*_dataSets, _mixedSet);
            if (auto* s = sibling<DataSetSource>(*e)) s->setDataSet(data);
        }
        if (hasFields) {
            const auto data = shown(*_fields, _mixedField);
            if (auto* s = sibling<Streamlines>(*e)) s->setField(data);
            if (auto* s = sibling<StreamSurfaceComponent>(*e)) s->setField(data);
            if (auto* s = sibling<Glyphs>(*e)) s->setField(data);
            if (auto* s = sibling<Probe>(*e)) s->setField(data);
            // Pathlines trace through all of it: given again only when it has changed.
            if (auto* lines = sibling<Pathlines>(*e)) {
                const uint64_t version = _fields->version();
                if (lines != _pathlinesGiven || _fields.get() != _pathlinesSeries || version != _pathlinesVersion) {
                    std::vector<std::shared_ptr<const VectorField3D>> fields;
                    std::vector<float> times;
                    for (const Fields::Frame& f : _fields->frames()) {
                        fields.push_back(f.data);
                        times.push_back(static_cast<float>(f.time));
                    }
                    lines->setFields(std::move(fields), std::move(times));
                    _pathlinesGiven = lines;
                    _pathlinesSeries = _fields.get();
                    _pathlinesVersion = version;
                }
            }
        }
        if (hasVolumes) {
            const auto data = shown(*_volumes, _mixedVolume);
            if (auto* s = sibling<Isosurface>(*e)) s->setVolume(data);
            if (auto* s = sibling<VolumeRender>(*e)) s->setVolume(data);
            if (auto* s = sibling<Slice>(*e)) s->setVolume(data);
            if (auto* s = sibling<Probe>(*e)) s->setVolume(data);   // a probe reads the volume when there are both
        }
    }
}
