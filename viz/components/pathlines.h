// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Pathlines through a time series of VectorField3D snapshots (linear in time), traced by RK4 from
// `startTime`. Lines stop at the box, at zero or missing velocity, or at the series' ends; there is
// no extrapolation in time. Seeding and drawing come from TracedLines.
#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "tracedLines.h"
#include "../temporal/timeSeries.h"
#include "../types/vectorField3d.h"

namespace vis
{
    class Pathlines : public TracedLines
    {
    public:
        SCRIPT_NAME("pathlines")

        Pathlines();

        /// The series traced through, followed as it grows; null for none. Takes the place of what setFields gave.
        void setSeries(std::shared_ptr<const TimeSeries<VectorField3D>> series);
        [[nodiscard]] const std::shared_ptr<const TimeSeries<VectorField3D>>& series() const { return _series; }

        /// Snapshots of its own in place of a series. Times strictly increasing, one per snapshot;
        /// false (unchanged) when they do not match.
        bool setFields(std::vector<std::shared_ptr<const VectorField3D>> fields, std::vector<float> times);
        [[nodiscard]] const std::vector<std::shared_ptr<const VectorField3D>>& fields() const { return _fields; }
        [[nodiscard]] const std::vector<float>& times() const { return _times; }

        /// Clamped into the series' time range.
        [[nodiscard]] float startTime() const { return _startTime; }
        void setStartTime(float value) { if (!std::isfinite(value)) return; _startTime = value; }

        /// 0 follows particles to the end of the series.
        [[nodiscard]] float duration() const { return _duration; }
        void setDuration(float value) { if (!std::isfinite(value)) return; _duration = std::max(value, 0.0f); }

        /// A fraction of the series' time span.
        [[nodiscard]] float stepSize() const { return _stepSize; }
        void setStepSize(float value);

        [[nodiscard]] float timeMin() const { return _times.empty() ? 0.0f : _times.front(); }
        [[nodiscard]] float timeMax() const { return _times.empty() ? 0.0f : _times.back(); }

        [[nodiscard]] const VectorField3D* fieldTraced() const override { return _fields.empty() ? nullptr : _fields.front().get(); }

        void initialize() override;
        void update(float dt) override;

    protected:
        [[nodiscard]] const Domain3D* fieldDomain() const override;
        [[nodiscard]] bool fieldChanged() override;
        [[nodiscard]] Polyline3D traceSeed(const Vec3f& seed, size_t index) const override;
        void forgetField() override { _hasKey = false; }
        [[nodiscard]] std::string fieldUnit() const override
        {
            return _fields.empty() || !_fields.front() ? std::string{} : _fields.front()->unit;
        }

        /// The velocity at p and t, linear in time between snapshots; zero where there is no number.
        [[nodiscard]] Vec3f sample(const Vec3f& p, float t) const;

    private:

        /// Takes the series' frames when it has changed.
        void followSeries();

        std::shared_ptr<const TimeSeries<VectorField3D>> _series;
        uint64_t _seriesVersion = 0;
        std::vector<std::shared_ptr<const VectorField3D>> _fields;
        std::vector<float> _times;
        float _startTime = 0.0f;
        float _duration = 0.0f;
        float _stepSize = 0.005f;

        struct Key
        {
            std::vector<std::pair<const VectorField3D*, uint64_t>> fields;
            std::vector<float> times;
            float startTime = 0.0f;
            float duration = 0.0f;
            float stepSize = 0.0f;
            bool operator==(const Key&) const = default;
        };
        Key _key;
        bool _hasKey = false;
    };
}
