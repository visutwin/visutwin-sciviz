// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 12.11.2026
//
#include "streamlines.h"

#include <algorithm>
#include <cmath>

#include "../algorithms/integralLineTracer3d.h"

namespace vis
{
    namespace
    {
        bool finite(const Vec3f& v) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); }
        float magnitude(const Vec3f& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
    }

    void Streamlines::setStepSize(const float value) { _stepSize = std::clamp(value, 1.0e-5f, 1.0f); }

    const Domain3D* Streamlines::fieldDomain() const
    {
        return _field && _field->valid() ? &_field->domain : nullptr;
    }

    bool Streamlines::fieldChanged()
    {
        const Key key{_field.get(), _field ? _field->version : 0, _stepSize};
        const bool changed = !_hasKey || !(key == _key);
        _key = key;
        _hasKey = true;
        return changed;
    }

    Polyline3D Streamlines::traceSeed(const Vec3f& seed, const size_t index) const
    {
        const VectorField3D& field = *_field;
        IntegralLineTrace3DParams params;
        params.steps = maxSteps();
        params.stepSize = _stepSize * longestSide();
        params.scheme = TraceIntegrationScheme3D::RK4;
        params.direction = direction() == Direction::Forward ? TraceDirection3D::Forward
            : direction() == Direction::Backward ? TraceDirection3D::Backward : TraceDirection3D::Bidirectional;
        params.minVelocity = 0.5f;   // the samples are unit length, or zero where the field vanishes
        params.minPoints = 2;
        params.closeLoops = true;    // an orbit ends where it started, not after maxSteps of going round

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
        Polyline3D line = IntegralLineTracer3D{}.trace(sampler, field.domain, seed, params, index);
        // The speed is the field's, not the unit sample's.
        for (auto& vertex : line.vertices) {
            const Vec3f v = field.sampleTrilinear(vertex.position);
            vertex.velocity = v;
            vertex.speed = finite(v) ? magnitude(v) : 0.0f;
        }
        return line;
    }
}
