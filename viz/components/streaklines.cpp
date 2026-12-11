// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
#include "streaklines.h"

#include <algorithm>
#include <cmath>

namespace vis
{
    namespace
    {
        float magnitude(const Vec3f& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
    }

    void Streaklines::update(const float dt)
    {
        if (_playing && timeMax() > timeMin()) {
            const float span = timeMax() - timeMin();
            const float rate = _timeScale > 0.0f ? _timeScale : span / 10.0f;
            const float t = std::clamp(_time, timeMin(), timeMax()) + std::min(dt, 0.1f) * rate;
            _time = t > timeMax() ? timeMin() + std::fmod(t - timeMin(), span) : t;
        }
        Pathlines::update(dt);
    }

    bool Streaklines::fieldChanged()
    {
        const bool series = Pathlines::fieldChanged();
        const bool mine = !_hasKey || _keyTime != _time || _keyCount != _releaseCount;
        _keyTime = _time;
        _keyCount = _releaseCount;
        _hasKey = true;
        return series || mine;
    }

    Polyline3D Streaklines::traceSeed(const Vec3f& seed, const size_t index) const
    {
        Polyline3D line;
        line.seedIndex = index;
        line.endBackward = LineEnd::NotTraced;
        const Domain3D& domain = *fieldDomain();
        if (!domain.contains(seed)) {
            line.endForward = LineEnd::SeedOutside;
            return line;
        }
        const float t0 = timeMin();
        const float now = std::clamp(_time, t0, timeMax());
        const float span = std::max(timeMax() - t0, 1.0e-20f);
        const float back = duration() > 0.0f ? std::min(duration(), now - t0) : now - t0;
        const float h = stepSize() * span;
        const int count = back > 0.0f ? _releaseCount : 1;

        // Seed outward: the newest particle first. A particle lost (out of the box, or in a field
        // with no number) ends the line, as dye would leave the picture there.
        line.endForward = LineEnd::TimeLimit;
        for (int k = 0; k < count; ++k) {
            const float release = count > 1 ? now - back * static_cast<float>(k) / static_cast<float>(count - 1) : now;
            Vec3f p = seed;
            float t = release;
            bool lost = false;
            while (t < now && !lost) {
                const float step = std::min(h, now - t);
                if (!(t + step > t)) {
                    break;   // below a float's resolution at t: it would never arrive
                }
                const Vec3f k1 = sample(p, t);
                const Vec3f a{p[0] + 0.5f * step * k1[0], p[1] + 0.5f * step * k1[1], p[2] + 0.5f * step * k1[2]};
                const Vec3f k2 = sample(a, t + 0.5f * step);
                const Vec3f b{p[0] + 0.5f * step * k2[0], p[1] + 0.5f * step * k2[1], p[2] + 0.5f * step * k2[2]};
                const Vec3f k3 = sample(b, t + 0.5f * step);
                const Vec3f c{p[0] + step * k3[0], p[1] + step * k3[1], p[2] + step * k3[2]};
                const Vec3f k4 = sample(c, t + step);
                for (int i = 0; i < 3; ++i) {
                    p[i] += step / 6.0f * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4[i]);
                }
                t += step;
                if (!domain.contains(p)) {
                    line.endForward = LineEnd::LeftDomain;
                    lost = true;
                } else if (magnitude(k1) < 1.0e-12f) {
                    line.endForward = LineEnd::SlowSample;
                    lost = true;
                }
            }
            if (lost) {
                break;
            }
            LineVertex3D vertex;
            vertex.position = p;
            vertex.velocity = sample(p, now);
            vertex.speed = magnitude(vertex.velocity);
            vertex.time = now - release;
            line.vertices.push_back(vertex);
        }
        return line;
    }
}
