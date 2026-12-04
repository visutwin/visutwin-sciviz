// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 12.11.2026
//
// Streamlines of a vector field, as a component of an entity: give it a VectorField3D and the
// entity draws the lines a massless particle follows through it with the field frozen, as tubes.
// Seeding, drawing and colouring are TracedLines'.
//
// A script on the entity's script component, drawing through its render component (added when
// the entity has none), like the isosurface. Registered with the engine's property table as
// "streamlines" (vis::registerVizTypes).
//
// Lines are traced with RK4 steps of even length (`stepSize`, a fraction of the box's longest
// side), up to `maxSteps` each way, until they leave the box, reach a point where the field
// vanishes (or holds no number: missing data stops a line), or come back to their seed (an orbit
// ends where it closes). Time along a line is its arc length.
//
#pragma once

#include <memory>

#include "tracedLines.h"
#include "../types/vectorField3d.h"

namespace vis
{
    class Streamlines : public TracedLines
    {
    public:
        SCRIPT_NAME("streamlines")

        /// The field the lines are traced through; null draws nothing. Changing its values in
        /// place must be followed by VectorField3D::touch() for the lines to follow.
        void setField(std::shared_ptr<const VectorField3D> field) { _field = std::move(field); }
        [[nodiscard]] const std::shared_ptr<const VectorField3D>& field() const { return _field; }
        [[nodiscard]] const VectorField3D* fieldTraced() const override { return _field.get(); }

        /// The length of one step, as a fraction of the field's longest side.
        [[nodiscard]] float stepSize() const { return _stepSize; }
        void setStepSize(float value);

    protected:
        [[nodiscard]] const Domain3D* fieldDomain() const override;
        [[nodiscard]] bool fieldChanged() override;
        [[nodiscard]] Polyline3D traceSeed(const Vec3f& seed, size_t index) const override;
        void forgetField() override { _hasKey = false; }
        [[nodiscard]] std::string fieldUnit() const override { return _field ? _field->unit : std::string{}; }

    private:
        std::shared_ptr<const VectorField3D> _field;
        float _stepSize = 0.004f;

        struct Key
        {
            const VectorField3D* field = nullptr;
            uint64_t version = 0;
            float stepSize = 0.0f;
            bool operator==(const Key&) const = default;
        };
        Key _key;
        bool _hasKey = false;
    };
}
