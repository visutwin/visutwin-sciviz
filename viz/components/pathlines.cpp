// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
#include "pathlines.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "../algorithms/pathlineTracer3d.h"

namespace vis
{
    namespace
    {
        bool finite(const Vec3f& v) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); }
        float magnitude(const Vec3f& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
    }

    Pathlines::Pathlines()
    {
        setDirection(Direction::Forward);   // particles released at startTime, followed onward
    }

    bool Pathlines::setFields(std::vector<std::shared_ptr<const VectorField3D>> fields, std::vector<float> times)
    {
        if (fields.size() != times.size()) {
            return false;
        }
        for (size_t i = 0; i < fields.size(); ++i) {
            if (!fields[i] || !std::isfinite(times[i]) || (i > 0 && !(times[i] > times[i - 1]))) {
                return false;
            }
        }
        _series.reset();
        _fields = std::move(fields);
        _times = std::move(times);
        return true;
    }

    void Pathlines::setSeries(std::shared_ptr<const TimeSeries<VectorField3D>> series)
    {
        if (series == _series) {
            return;
        }
        _series = std::move(series);
        _seriesVersion = 0;
        if (!_series) {
            _fields.clear();
            _times.clear();
        }
        followSeries();
    }

    void Pathlines::followSeries()
    {
        if (!_series) {
            return;
        }
        const uint64_t version = _series->version();
        if (version == _seriesVersion) {
            return;
        }
        _seriesVersion = version;
        _fields.clear();
        _times.clear();
        for (const auto& frame : _series->frames()) {
            if (frame.data) {
                _fields.push_back(frame.data);
                _times.push_back(static_cast<float>(frame.time));
            }
        }
    }

    void Pathlines::initialize()
    {
        followSeries();
        TracedLines::initialize();
    }

    void Pathlines::update(const float dt)
    {
        followSeries();
        TracedLines::update(dt);
    }

    void Pathlines::setStepSize(const float value) { if (!std::isfinite(value)) return; _stepSize = std::clamp(value, 1.0e-5f, 1.0f); }

    const Domain3D* Pathlines::fieldDomain() const
    {
        if (_fields.empty()) {
            return nullptr;
        }
        for (const auto& f : _fields) {
            if (!f->valid()) {
                return nullptr;
            }
        }
        return &_fields.front()->domain;
    }

    bool Pathlines::fieldChanged()
    {
        Key key;
        key.fields.reserve(_fields.size());
        for (const auto& f : _fields) {
            key.fields.emplace_back(f.get(), f->version);
        }
        key.times = _times;
        key.startTime = _startTime;
        key.duration = _duration;
        key.stepSize = _stepSize;
        const bool changed = !_hasKey || !(key == _key);
        _key = std::move(key);
        _hasKey = true;
        return changed;
    }

    Vec3f Pathlines::sample(const Vec3f& p, const float t) const
    {
        // The snapshots bracketing t (t is within the series: the tracer never steps outside it).
        const auto upper = std::upper_bound(_times.begin(), _times.end(), t);
        const size_t i1 = std::min(static_cast<size_t>(upper - _times.begin()), _times.size() - 1);
        const size_t i0 = i1 > 0 ? i1 - 1 : 0;
        const Vec3f a = _fields[i0]->sampleTrilinear(p);
        Vec3f v = a;
        if (i1 != i0) {
            const float alpha = std::clamp((t - _times[i0]) / (_times[i1] - _times[i0]), 0.0f, 1.0f);
            const Vec3f b = _fields[i1]->sampleTrilinear(p);
            v = {a[0] + (b[0] - a[0]) * alpha, a[1] + (b[1] - a[1]) * alpha, a[2] + (b[2] - a[2]) * alpha};
        }
        return finite(v) ? v : Vec3f{0.0f, 0.0f, 0.0f};   // no number (missing data): the line stops
    }

    Polyline3D Pathlines::traceSeed(const Vec3f& seed, const size_t index) const
    {
        const float t0 = _times.front();
        const float t1 = _times.back();
        const float start = std::clamp(_startTime, t0, t1);
        const float span = std::max(t1 - t0, 1.0e-20f);

        PathlineTraceParams params;
        params.scheme = PathlineIntegrationScheme::RK4;
        params.initialStepSize = _stepSize * span;
        params.maxSteps = maxSteps();
        params.startTime = start;
        params.minVelocity = 1.0e-12f;   // zero (vanishing field, missing data) stops it
        params.minPoints = 2;
        const TimeVaryingSampler3D sampler = [this](const Vec3f& p, const float t) { return sample(p, t); };
        const Domain3D& domain = _fields.front()->domain;

        // Each way as far as the series goes, and no farther than the duration.
        const auto oneWay = [&](const TraceDirection3D way) {
            PathlineTraceParams cfg = params;
            cfg.direction = way;
            const float available = way == TraceDirection3D::Forward ? t1 - start : start - t0;
            cfg.maxTimeSpan = _duration > 0.0f ? std::min(_duration, available) : available;
            if (cfg.maxTimeSpan <= 0.0f) {
                // No time that way (the start is the series' end): it ends on the seed.
                Polyline3D none;
                (way == TraceDirection3D::Forward ? none.endForward : none.endBackward) = LineEnd::TimeLimit;
                return none;
            }
            return PathlineTracer3D{}.trace(sampler, domain, seed, cfg, index);
        };

        Polyline3D line;
        line.seedIndex = index;
        if (direction() == Direction::Forward) {
            line = oneWay(TraceDirection3D::Forward);
        } else if (direction() == Direction::Backward) {
            line = oneWay(TraceDirection3D::Backward);
        } else {
            Polyline3D backward = oneWay(TraceDirection3D::Backward);
            Polyline3D forward = oneWay(TraceDirection3D::Forward);
            line.endBackward = backward.endBackward;
            line.endForward = forward.endForward;
            line.seedVertex = backward.vertices.empty() ? 0 : backward.vertices.size() - 1;
            std::reverse(backward.vertices.begin(), backward.vertices.end());
            if (!backward.vertices.empty() && !forward.vertices.empty()) {
                backward.vertices.pop_back();   // the seed, again at the start of the forward half
            }
            line.vertices = std::move(backward.vertices);
            line.vertices.insert(line.vertices.end(), forward.vertices.begin(), forward.vertices.end());
        }
        line.seedIndex = index;
        for (auto& vertex : line.vertices) {
            vertex.speed = magnitude(vertex.velocity);
        }
        return line;
    }
}
