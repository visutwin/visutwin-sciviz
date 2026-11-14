// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Pathlines of a vector field that changes in time, as a component of an entity: give it a
// series of VectorField3D snapshots and their times, and the entity draws the paths particles
// released at `startTime` actually take while the field changes under them (where streamlines
// freeze the field at one instant). Seeding, drawing and colouring are TracedLines'; coloured by
// time, a line shows when the particle was where.
//
// The field between two snapshots is interpolated linearly in time (trilinearly in space). Each
// line is integrated with RK4 steps of `stepSize` (a fraction of the series' time span), for at
// most `duration` (0: as far as the series goes) and `maxSteps` steps, and ends where it leaves
// the box, where the field vanishes or holds no number (missing data), or where the series ends:
// time beyond the first and last snapshot is never made up. Registered as "pathlines".
//
#pragma once

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "tracedLines.h"
#include "../types/vectorField3d.h"

namespace vis
{
    class Pathlines : public TracedLines
    {
    public:
        SCRIPT_NAME("pathlines")

        Pathlines();

        /// The snapshots and the time each holds (strictly increasing, one per snapshot). False,
        /// and nothing changed, when the two do not match; an empty series draws nothing.
        bool setFields(std::vector<std::shared_ptr<const VectorField3D>> fields, std::vector<float> times);
        [[nodiscard]] const std::vector<std::shared_ptr<const VectorField3D>>& fields() const { return _fields; }
        [[nodiscard]] const std::vector<float>& times() const { return _times; }

        /// When the particles are released, in the series' time (clamped into it).
        [[nodiscard]] float startTime() const { return _startTime; }
        void setStartTime(float value) { _startTime = value; }

        /// How long they are followed; 0 follows them as far as the series goes.
        [[nodiscard]] float duration() const { return _duration; }
        void setDuration(float value) { _duration = std::max(value, 0.0f); }

        /// One step, as a fraction of the series' time span.
        [[nodiscard]] float stepSize() const { return _stepSize; }
        void setStepSize(float value);

        /// The series' first and last time (0 and 0 without one).
        [[nodiscard]] float timeMin() const { return _times.empty() ? 0.0f : _times.front(); }
        [[nodiscard]] float timeMax() const { return _times.empty() ? 0.0f : _times.back(); }

        [[nodiscard]] const VectorField3D* fieldTraced() const override { return _fields.empty() ? nullptr : _fields.front().get(); }

    protected:
        [[nodiscard]] const Domain3D* fieldDomain() const override;
        [[nodiscard]] bool fieldChanged() override;
        [[nodiscard]] Polyline3D traceSeed(const Vec3f& seed, size_t index) const override;
        void forgetField() override { _hasKey = false; }
        [[nodiscard]] std::string fieldUnit() const override
        {
            return _fields.empty() || !_fields.front() ? std::string{} : _fields.front()->unit;
        }

    private:
        [[nodiscard]] Vec3f sample(const Vec3f& p, float t) const;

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
