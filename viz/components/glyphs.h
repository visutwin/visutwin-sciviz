// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
// A glyphs component ("glyphs"): at every `stride`-th sample, arrows for a vector field (coloured by
// speed) or eigenvector-aligned ellipsoids for a symmetric tensor field (coloured by von Mises).
// The field given last is drawn. Arrows are instances of one mesh, drawn in one call (80 bytes a
// glyph); ellipsoids, and arrows in Mesh mode, are one merged mesh. Rebuilt only when the field or look change.
//
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>

#include "framework/script/script.h"

#include "parkable.h"

#include "../data/colorScale.h"
#include "../types/tensorField3d.h"
#include "../types/vectorField3d.h"

namespace visutwin::canvas
{
    class Material;
    class Mesh;
    class StandardMaterial;
}

namespace vis
{
    class Glyphs : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("glyphs")

        /// Instanced: arrows as instances of one mesh. Mesh: every glyph's triangles in one mesh.
        enum class Mode { Instanced, Mesh };

        Glyphs();
        ~Glyphs() override;

        [[nodiscard]] Mode mode() const { return _mode; }
        void setMode(Mode value) { _mode = value; }
        /// How the glyphs are drawn now: ellipsoids are always a mesh (instancing would bend their shading).
        [[nodiscard]] Mode activeMode() const { return _activeMode; }

        /// Null (with no tensor field) draws nothing. Replaces the tensor field. Call touch() after in-place edits.
        void setField(std::shared_ptr<const VectorField3D> field);
        [[nodiscard]] const std::shared_ptr<const VectorField3D>& field() const { return _field; }
        /// Replaces the vector field. Bump its `version` after in-place edits.
        void setTensorField(std::shared_ptr<const TensorField3D> field);
        [[nodiscard]] const std::shared_ptr<const TensorField3D>& tensorField() const { return _tensors; }

        /// Glyph every this-many samples along each axis.
        [[nodiscard]] int stride() const { return _stride; }
        void setStride(int value) { _stride = std::clamp(value, 1, 256); }
        /// The largest glyph's size (arrow length, longest ellipsoid half-axis) as a fraction of the box's longest side.
        [[nodiscard]] float scale() const { return _scale; }
        void setScale(float value) { if (!std::isfinite(value)) return; _scale = std::clamp(value, 1.0e-4f, 1.0f); }
        /// Size by magnitude (arrows from 30% to 100% of scale; ellipsoids by eigenvalue); off, all one size.
        [[nodiscard]] bool scaleByMagnitude() const { return _scaleByMagnitude; }
        void setScaleByMagnitude(bool value) { _scaleByMagnitude = value; }

        /// Index into presets::names().
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int value);
        [[nodiscard]] float opacity() const;
        void setOpacity(float value);
        [[nodiscard]] float gloss() const;
        void setGloss(float value);

        /// Speed or von Mises; invalid with no field.
        [[nodiscard]] ColorScale colorScale() const;

        [[nodiscard]] int glyphCount() const { return _glyphCount; }
        [[nodiscard]] int triangleCount() const { return _triangleCount; }
        /// The field's speeds, or 0 to its largest eigenvalue.
        [[nodiscard]] float valueMin() const { return _valueMin; }
        [[nodiscard]] float valueMax() const { return _valueMax; }
        [[nodiscard]] uint64_t computeCount() const { return _computeCount; }
        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }
        /// The material of the instances this component drew.
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const;

        void refresh();
        void initialize() override;
        void update(float dt) override;

    private:
        void compute();
        /// Removes what either material drew, but for `keep`.
        void clearDrawn(const visutwin::canvas::Material* keep);

        std::shared_ptr<const VectorField3D> _field;
        std::shared_ptr<const TensorField3D> _tensors;
        int _stride = 4;
        float _scale = 0.05f;
        bool _scaleByMagnitude = true;
        int _transferFunction = 0;

        Mode _mode = Mode::Instanced;
        Mode _activeMode = Mode::Mesh;
        float _opacity = 1.0f;

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;            // Mesh mode
        std::shared_ptr<visutwin::canvas::StandardMaterial> _instancedMaterial;
        std::shared_ptr<visutwin::canvas::Mesh> _arrow;                           // the instanced shape

        struct Key
        {
            const void* field = nullptr;
            uint64_t version = 0;
            bool tensors = false;
            int stride = 0;
            float scale = 0.0f;
            bool scaleByMagnitude = true;
            int transferFunction = 0;
            Mode mode = Mode::Mesh;
            float instanceOpacity = 1.0f;   // instances carry it in their colour
            bool operator==(const Key&) const = default;
        };
        Key _computed;
        bool _hasComputed = false;

        int _glyphCount = 0;
        int _triangleCount = 0;
        int _arrowTriangles = 0;
        float _valueMin = 0.0f, _valueMax = 0.0f;
        uint64_t _computeCount = 0;
        bool _ownsRenderComponent = false;
    };
}
