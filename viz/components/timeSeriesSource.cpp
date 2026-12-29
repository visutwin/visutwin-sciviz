// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "timeSeriesSource.h"
#include "scriptLookup.h"

#include <algorithm>
#include <limits>
#include <vector>

#include "framework/components/script/scriptComponent.h"
#include "framework/entity.h"

#include "dataSetSource.h"
#include "derivedField.h"
#include "glyphs.h"
#include "isosurface.h"
#include "particles.h"
#include "pathlines.h"
#include "probe.h"
#include "slice.h"
#include "streamSurface.h"
#include "streaklines.h"
#include "streamlines.h"
#include "volumeRender.h"
#include "../temporal/frameBlend.h"

namespace vis
{
    using namespace visutwin::canvas;
    using detail_components::scriptOf;

    void TimeSeriesSource::setTime(const float value)
    {
        if (!std::isfinite(value)) return;
        _time = value;
        _followLatest = false;
    }

    template <class T>
    TimeSeriesSource::Between<T> TimeSeriesSource::between(const TimeSeries<T>& series)
    {
        const auto frames = series.frames();
        if (frames.empty()) {
            return {};
        }
        const auto b = TimeSeries<T>::bracket(frames, _time);
        _frameIndex = static_cast<int>(b.lower);
        _frameTime = frames[b.lower].time;
        const std::shared_ptr<const T>& from = frames[b.lower].data;
        const std::shared_ptr<const T>& to = frames[b.upper].data;
        if (!_interpolate || b.lower == b.upper || !(b.alpha > 0.0f) || !from || !to) {
            return {from, nullptr, 0.0f};
        }
        return {from, to, b.alpha};
    }

    template <class T>
    std::shared_ptr<const T> TimeSeriesSource::mixedOf(const Between<T>& pair, Mixed<T>& mixed)
    {
        if (!pair.to) {
            mixed = {};
            return pair.from;
        }
        if (mixed.a != pair.from.get() || mixed.b != pair.to.get() || mixed.alpha != pair.alpha || !mixed.data) {
            mixed = {pair.from.get(), pair.to.get(), pair.alpha, blendFrames(*pair.from, *pair.to, pair.alpha)};
        }
        // Frames not sampled alike cannot be mixed: the one in force.
        return mixed.data ? mixed.data : pair.from;
    }

    std::shared_ptr<const Volume3D> TimeSeriesSource::comingVolume() const
    {
        const auto frames = _volumes->frames();
        if (!_playing || _speed == 0.0f || frames.size() < 2) {
            return nullptr;
        }
        const size_t at = TimeSeries<Volume3D>::bracket(frames, _time).lower, last = frames.size() - 1;
        // In a loop the last frame has no time of its own.
        if (_speed > 0.0f) return at + 1 < last || (at < last && !_loop) ? frames[at + 1].data : _loop ? frames[0].data : nullptr;
        return at > 0 ? frames[at - 1].data : _loop ? frames[last - 1].data : nullptr;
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
            // The dataSet mixes the arrays it hands out.
            const auto pair = between(*_dataSets);
            if (auto* s = scriptOf<DataSetSource>(*e)) {
                s->setDataSet(pair.from);
                s->setBlend(pair.to, pair.alpha);
            }
        }
        if (hasFields) {
            const auto data = mixedOf(between(*_fields), _mixedField);
            if (auto* s = scriptOf<Streamlines>(*e)) s->setField(data);
            if (auto* s = scriptOf<StreamSurfaceComponent>(*e)) s->setField(data);
            if (auto* s = scriptOf<Glyphs>(*e)) s->setField(data);
            if (auto* s = scriptOf<Probe>(*e)) s->setField(data);
            // Pathlines trace through all of it, and follow it as it grows.
            if (auto* lines = scriptOf<Pathlines>(*e)) lines->setSeries(_fields);
            if (auto* lines = scriptOf<Streaklines>(*e)) {
                lines->setSeries(_fields);
                lines->setTime(_time);   // the series' clock, not their own
            }
            if (auto* s = scriptOf<Particles>(*e)) s->setField(data);
            if (auto* s = scriptOf<Slice>(*e)) s->setLicField(data);
            // The frame, not the mix: every mix would make a new LIC volume, or derive anew.
            if (auto* s = scriptOf<Isosurface>(*e)) s->setLicField(between(*_fields).from);
            if (auto* s = scriptOf<DerivedField>(*e)) s->setField(between(*_fields).from);
        }
        if (hasVolumes) {
            const auto pair = between(*_volumes);
            // These two mix the frames as they draw: nothing is copied or uploaded for a time between.
            // One read in parts is read ahead of its turn.
            const auto next = pair.to || !pair.from || !pair.from->detail ? pair.to : comingVolume();
            if (auto* s = scriptOf<VolumeRender>(*e)) {
                s->setVolume(pair.from);
                s->setBlend(next, pair.alpha);
            }
            if (auto* s = scriptOf<Slice>(*e)) {
                s->setVolume(pair.from);
                s->setBlend(next, pair.alpha);
            }
            auto* surface = scriptOf<Isosurface>(*e);
            auto* probe = scriptOf<Probe>(*e);
            // A probe reads the volume when there are both. Of ones read in parts, these two are given both
            // frames, as the mix is of the coarser ones.
            const bool inParts = pair.from && pair.from->detail;
            if (probe && inParts) probe->setVolume(pair.from);
            if (probe) probe->setBlend(inParts ? next : nullptr, pair.alpha);
            if (surface && inParts) surface->setVolume(pair.from);
            if (surface) surface->setBlend(inParts ? next : nullptr, pair.alpha);
            if ((surface || probe) && !inParts) {
                const auto data = mixedOf(pair, _mixedVolume);
                if (surface) surface->setVolume(data);
                if (probe) probe->setVolume(data);
            } else {
                _mixedVolume = {};
            }
        }
    }
}
