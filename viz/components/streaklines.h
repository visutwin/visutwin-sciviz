// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Streaklines through a time series of VectorField3D snapshots: at `time`, the curve of particles
// released from each seed at a steady rate over the last `duration`, i.e. what dye injected at the
// seeds would show. Each particle is a pathline from its release to `time`, so the lines are
// recomputed from the series and can be scrubbed back and forth. Playing advances `time` each
// frame, looping over the series. Vertex time is the particle's age (colorBy time).
#pragma once

#include "pathlines.h"

namespace vis
{
    class Streaklines : public Pathlines
    {
    public:
        SCRIPT_NAME("streaklines")

        /// The moment shown, clamped into the series.
        [[nodiscard]] float time() const { return _time; }
        void setTime(float value) { if (std::isfinite(value)) _time = value; }
        /// Particles along each line: one at the seed, the oldest released `duration` ago.
        [[nodiscard]] int releaseCount() const { return _releaseCount; }
        void setReleaseCount(int value) { _releaseCount = std::clamp(value, 2, 1024); }
        [[nodiscard]] bool playing() const { return _playing; }
        void setPlaying(const bool value) { _playing = value; }
        /// Series time per second while playing; 0 plays the whole series in 10 s.
        [[nodiscard]] float timeScale() const { return _timeScale; }
        void setTimeScale(float value) { if (std::isfinite(value)) _timeScale = std::max(value, 0.0f); }

        void update(float dt) override;

    protected:
        [[nodiscard]] bool fieldChanged() override;
        [[nodiscard]] Polyline3D traceSeed(const Vec3f& seed, size_t index) const override;
        void forgetField() override
        {
            Pathlines::forgetField();
            _hasKey = false;
        }

    private:
        float _time = 0.0f;
        int _releaseCount = 64;
        bool _playing = false;
        float _timeScale = 0.0f;
        float _keyTime = 0.0f;
        int _keyCount = 0;
        bool _hasKey = false;
    };
}
