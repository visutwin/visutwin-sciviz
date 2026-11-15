// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
// Glyphs of a field, as a component of an entity: a small shape at every `stride`-th sample that
// shows the field there. Of a vector field, arrows along the vectors, as long as the field is
// fast (or all of one length) and coloured by speed. Of a symmetric tensor field, ellipsoids
// along the tensors' eigenvectors, as wide each way as that eigenvalue is large, coloured by the
// von Mises equivalent. The field given last is the one drawn.
//
// `scale` is the size of the largest glyph, as a fraction of the box's longest side. Built on the
// CPU (algorithms/glyphGenerator3d.h), in parallel, and only when the field or the look change.
// Registered as "glyphs".
//
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>

#include "framework/script/script.h"

#include "../data/colorScale.h"
#include "../types/tensorField3d.h"
#include "../types/vectorField3d.h"

namespace visutwin::canvas
{
    class StandardMaterial;
}

namespace vis
{
    class Glyphs : public visutwin::canvas::Script
    {
    public:
        SCRIPT_NAME("glyphs")

        Glyphs();
        ~Glyphs() override;

        /// A vector field to draw arrows of; null (with no tensor field) draws nothing. Takes the
        /// tensor field's place. Changing its values in place must be followed by touch().
        void setField(std::shared_ptr<const VectorField3D> field);
        [[nodiscard]] const std::shared_ptr<const VectorField3D>& field() const { return _field; }
        /// A tensor field to draw ellipsoids of. Takes the vector field's place. Changing its
        /// values in place must be followed by a change of its `version`.
        void setTensorField(std::shared_ptr<const TensorField3D> field);
        [[nodiscard]] const std::shared_ptr<const TensorField3D>& tensorField() const { return _tensors; }

        /// A glyph at every this-many-th sample along each axis.
        [[nodiscard]] int stride() const { return _stride; }
        void setStride(int value) { _stride = std::clamp(value, 1, 256); }
        /// The largest glyph's size (an arrow's length, an ellipsoid's longest half-axis), as a
        /// fraction of the box's longest side.
        [[nodiscard]] float scale() const { return _scale; }
        void setScale(float value) { _scale = std::clamp(value, 1.0e-4f, 1.0f); }
        /// Glyphs are sized by the field's magnitude (an arrow from 30% of the scale at the
        /// slowest to all of it at the fastest; an ellipsoid's axes by its eigenvalues); off,
        /// all are of one size and show direction alone.
        [[nodiscard]] bool scaleByMagnitude() const { return _scaleByMagnitude; }
        void setScaleByMagnitude(bool value) { _scaleByMagnitude = value; }

        /// The colours: an index into presets::names().
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int value);
        [[nodiscard]] float opacity() const;
        void setOpacity(float value);
        [[nodiscard]] float gloss() const;
        void setGloss(float value);

        /// What the colours mean now: speed, or the von Mises equivalent. Not valid with no field.
        [[nodiscard]] ColorScale colorScale() const;

        [[nodiscard]] int glyphCount() const { return _glyphCount; }
        [[nodiscard]] int triangleCount() const { return _triangleCount; }
        /// The range the colours span: the field's speeds, or 0 to its largest eigenvalue.
        [[nodiscard]] float valueMin() const { return _valueMin; }
        [[nodiscard]] float valueMax() const { return _valueMax; }
        [[nodiscard]] uint64_t computeCount() const { return _computeCount; }
        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }

        void refresh();
        void initialize() override;
        void update(float dt) override;

    private:
        void compute();

        std::shared_ptr<const VectorField3D> _field;
        std::shared_ptr<const TensorField3D> _tensors;
        int _stride = 4;
        float _scale = 0.05f;
        bool _scaleByMagnitude = true;
        int _transferFunction = 0;

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;

        struct Key
        {
            const void* field = nullptr;
            uint64_t version = 0;
            bool tensors = false;
            int stride = 0;
            float scale = 0.0f;
            bool scaleByMagnitude = true;
            int transferFunction = 0;
            bool operator==(const Key&) const = default;
        };
        Key _computed;
        bool _hasComputed = false;

        int _glyphCount = 0;
        int _triangleCount = 0;
        float _valueMin = 0.0f, _valueMax = 0.0f;
        uint64_t _computeCount = 0;
        bool _ownsRenderComponent = false;
    };
}
