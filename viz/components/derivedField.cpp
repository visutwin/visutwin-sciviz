// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "derivedField.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

#include "framework/components/script/scriptComponent.h"
#include "framework/entity.h"

#include "isosurface.h"
#include "probe.h"
#include "slice.h"
#include "volumeRender.h"
#include "../algorithms/flowFeatures3d.h"
#include "../algorithms/ftleComputer3d.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        template <class S>
        S* sibling(Entity& entity)
        {
            auto* scripts = entity.script();
            S* script = scripts ? dynamic_cast<S*>(scripts->get(S::scriptName())) : nullptr;
            return script && !script->parked() ? script : nullptr;
        }

        DerivedField::Result derive(const std::shared_ptr<const VectorField3D>& field, const DerivedField::Quantity quantity,
            const float ftleTime, const int ftleResolution, const int ftleSteps)
        {
            using Q = DerivedField::Quantity;
            const auto begin = std::chrono::steady_clock::now();
            auto volume = std::make_shared<Volume3D>();
            float suggested = 0.0f;
            if (quantity == Q::QCriterion || quantity == Q::Lambda2) {
                *volume = quantity == Q::QCriterion ? FlowFeatures3D::qCriterion(*field) : FlowFeatures3D::lambda2(*field);
                volume->quantity = quantity == Q::QCriterion ? "Q criterion" : "lambda2";
            } else {
                FTLEParams params;
                for (int a = 0; a < 3; ++a) params.resolution[a] = ftleResolution > 0 ? ftleResolution : std::min(field->dims[a], 128);
                params.integrationTime = ftleTime;
                params.stepsPerUnitTime = ftleSteps;
                params.direction = quantity == Q::FtleForward ? FTLEDirection::Forward : FTLEDirection::Backward;
                FTLEResult r = FTLEComputer3D::compute(*field, params);
                *volume = std::move(r.volume);
                volume->quantity = quantity == Q::FtleForward ? "FTLE (forward)" : "FTLE (backward)";
                suggested = r.percentile95;
            }
            volume->unit.clear();
            float lo = std::numeric_limits<float>::infinity(), hi = -lo;
            for (const float v : volume->data) {
                if (std::isfinite(v)) {
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
            }
            if (!(lo <= hi)) lo = hi = 0.0f;
            if (quantity == Q::QCriterion) suggested = 0.1f * std::max(hi, 0.0f);
            if (quantity == Q::Lambda2) suggested = 0.1f * std::min(lo, 0.0f);
            volume->markMissing([](const float x) { return !std::isfinite(x); });
            volume->touch();
            const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - begin).count();
            return {std::move(volume), lo, hi, suggested, ms};
        }
    }

    DerivedField::~DerivedField()
    {
        // A worker still running reads the field it holds: wait for it.
        if (_pending.valid()) _pending.wait();
    }

    void DerivedField::setFtleTime(const float value)
    {
        if (std::isfinite(value) && value > 0.0f) _ftleTime = value;
    }

    void DerivedField::setFtleResolution(const int value) { _ftleResolution = std::clamp(value, 0, 512); }

    void DerivedField::setFtleSteps(const int value) { _ftleSteps = std::clamp(value, 1, 1000); }

    DerivedField::Key DerivedField::currentKey() const
    {
        Key key{_field.get(), _field ? _field->version : 0, _quantity};
        if (_quantity == Quantity::FtleForward || _quantity == Quantity::FtleBackward) {
            key.ftleTime = _ftleTime;
            key.ftleResolution = _ftleResolution;
            key.ftleSteps = _ftleSteps;
        }
        return key;
    }

    void DerivedField::start(const Key& key)
    {
        _computed = key;
        _hasComputed = true;
        if (!_field || !_field->valid()) {
            return;
        }
        // Everything the worker needs, by value: the settings may change while it runs.
        _pending = std::async(std::launch::async, derive, _field, _quantity, _ftleTime, _ftleResolution, _ftleSteps);
    }

    void DerivedField::collect(const bool wait)
    {
        if (!_pending.valid()) return;
        if (!wait && _pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        _result = _pending.get();
        _fresh = true;
    }

    void DerivedField::handOut()
    {
        Entity* e = entity();
        if (!e || !_result.volume) return;
        if (auto* s = sibling<VolumeRender>(*e)) {
            s->setVolume(_result.volume);
            s->setBlend(nullptr, 0.0f);
        }
        if (auto* s = sibling<Slice>(*e)) {
            s->setVolume(_result.volume);
            s->setBlend(nullptr, 0.0f);
        }
        if (auto* s = sibling<Probe>(*e)) s->setVolume(_result.volume);
        if (auto* s = sibling<Isosurface>(*e)) {
            s->setVolume(_result.volume);
            if (_fresh && _autoIsovalue) s->setIsovalue(_result.suggested);
        }
        _fresh = false;
    }

    void DerivedField::computeNow()
    {
        collect(true);
        if (const Key key = currentKey(); !_hasComputed || !(key == _computed)) {
            start(key);
            collect(true);
        }
        handOut();
    }

    void DerivedField::initialize() { update(0.0f); }

    void DerivedField::update(float)
    {
        collect(false);
        // One computation at a time; a change meanwhile starts the next when it is done.
        if (const Key key = currentKey(); !_pending.valid() && (!_hasComputed || !(key == _computed))) {
            start(key);
        }
        handOut();
    }
}
