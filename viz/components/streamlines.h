// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 12.11.2026
//
// Streamlines of a VectorField3D as an entity component, drawn as tubes (seeding, drawing and
// colouring come from TracedLines). Registered as "streamlines". RK4 with even steps (`stepSize`,
// a fraction of the box's longest side), up to `maxSteps` each way, stopping at the box, at zero or
// missing velocity, or when the line closes on its seed. Line time is arc length.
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
