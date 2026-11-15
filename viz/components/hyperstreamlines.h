// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// Hyperstreamlines of a symmetric tensor field, as a component of an entity: lines that follow one
// of the tensor's eigenvector fields (`along`: the major one as it comes, the direction of
// greatest stress or of fastest diffusion), drawn as tubes whose cross-section is an ellipse along
// the other two eigenvectors, as wide each way as that eigenvalue is large, and coloured by the
// eigenvalue followed. One line shows the whole tensor along it (algorithms/hyperstreamlines3d.h).
//
// Seeds: `seedCount` points spread evenly through the box between `seedMin` and `seedMax`
// (fractions of the field's box), or the points setSeeds gives, in the field's coordinates. A line
// goes `steps` steps each way from its seed, each `stepSize` long (a fraction of the box's longest
// side), and ends where it leaves the box or reaches a degenerate point, where the eigenvalue it
// follows meets another. `radius` (the same fraction) is the half-width the largest cross
// eigenvalue of all the lines is drawn with; the others are in proportion, or evened out by
// `exponent` (widths and colours alike) where they span too wide a range to show. Traced on the CPU, in parallel over the seeds, and
// only when the field, the seeds or the tracing change. Registered as "hyperstreamlines".
//
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "../algorithms/hyperstreamlines3d.h"
#include "../data/colorScale.h"
#include "../types/tensorField3d.h"

namespace visutwin::canvas
{
    class Mesh;
    class StandardMaterial;
}

namespace vis
{
    class HyperStreamlines : public visutwin::canvas::Script
    {
    public:
        SCRIPT_NAME("hyperstreamlines")

        HyperStreamlines();
        ~HyperStreamlines() override;

        /// The tensor field; null draws nothing. Changing its values in place must be followed
        /// by a change of its `version` for the lines to follow.
        void setField(std::shared_ptr<const TensorField3D> field) { _field = std::move(field); }
        [[nodiscard]] const std::shared_ptr<const TensorField3D>& field() const { return _field; }

        /// Seeds in the field's own coordinates, used instead of the seed box; empty goes back
        /// to the box.
        void setSeeds(std::vector<Vec3f> seeds);
        [[nodiscard]] const std::vector<Vec3f>& seeds() const { return _seeds; }
        [[nodiscard]] int seedCount() const { return _seedCount; }
        void setSeedCount(int value) { _seedCount = std::clamp(value, 1, 100000); }
        /// The seed box, as fractions (0 to 1) of the field's box on each axis.
        [[nodiscard]] visutwin::canvas::Vector3 seedMin() const;
        void setSeedMin(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 seedMax() const;
        void setSeedMax(const visutwin::canvas::Vector3& value);

        /// The eigenvector field followed.
        [[nodiscard]] TensorEigenvector along() const { return _along; }
        void setAlong(TensorEigenvector value) { _along = value; }
        /// Steps each way from the seed, at most.
        [[nodiscard]] int steps() const { return _steps; }
        void setSteps(int value) { _steps = std::clamp(value, 1, 100000); }
        /// One step, as a fraction of the field's longest side.
        [[nodiscard]] float stepSize() const { return _stepSize; }
        void setStepSize(float value) { _stepSize = std::clamp(value, 1.0e-5f, 1.0f); }

        /// The half-width the largest cross eigenvalue is drawn with, as a fraction of the
        /// field's longest side.
        [[nodiscard]] float radius() const { return _radius; }
        void setRadius(float value) { _radius = std::clamp(value, 1.0e-5f, 1.0f); }
        /// How eigenvalues are drawn across a wide range, in width and in colour alike. At 1
        /// half-widths are in proportion to their eigenvalues and colours run evenly over the
        /// eigenvalue followed; below it (0.5: square roots; down to 0.05) the small ones are
        /// given more: a half-width is the radius times its eigenvalue's share of the largest to
        /// this power, a colour is taken at the eigenvalue's way across its range to this power.
        /// For a field where all but the largest tubes would be threads in one colour. The
        /// colour scale (and a legend showing it) follows.
        [[nodiscard]] float exponent() const { return _exponent; }
        void setExponent(float value) { _exponent = std::clamp(value, 0.05f, 1.0f); }
        /// Round a tube's cross-section.
        [[nodiscard]] int segments() const { return _segments; }
        void setSegments(int value) { _segments = std::clamp(value, 3, 64); }

        /// The colours of the eigenvalue followed: an index into presets::names().
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int value);
        [[nodiscard]] float opacity() const;
        void setOpacity(float value);
        [[nodiscard]] float gloss() const;
        void setGloss(float value);

        /// What the colours mean now: the transfer function (as `exponent` bunches it) over the
        /// range of the eigenvalue followed along the lines drawn. Not valid with no lines.
        [[nodiscard]] ColorScale colorScale() const;

        [[nodiscard]] int lineCount() const { return static_cast<int>(_lines.size()); }
        [[nodiscard]] int vertexCount() const { return _vertexCount; }
        [[nodiscard]] int triangleCount() const { return _triangleCount; }
        /// The eigenvalue followed, at its least and its largest along the lines.
        [[nodiscard]] float valueMin() const { return _valueMin; }
        [[nodiscard]] float valueMax() const { return _valueMax; }
        /// The lines as traced, in the field's coordinates.
        [[nodiscard]] const HyperStreamlineSet& lines() const { return _lines; }
        /// How many times they were traced, and how many times the tubes were built (a change of
        /// look builds them without tracing).
        [[nodiscard]] uint64_t traceCount() const { return _traceCount; }
        [[nodiscard]] uint64_t buildCount() const { return _buildCount; }
        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }

        void refresh();
        void initialize() override;
        void update(float dt) override;

    private:
        void trace();
        void build();
        void show(std::shared_ptr<visutwin::canvas::Mesh> mesh);

        std::shared_ptr<const TensorField3D> _field;
        std::vector<Vec3f> _seeds;
        uint64_t _seedsVersion = 0;
        int _seedCount = 40;
        Vec3f _seedMin{0.0f, 0.0f, 0.0f};
        Vec3f _seedMax{1.0f, 1.0f, 1.0f};
        TensorEigenvector _along = TensorEigenvector::Major;
        int _steps = 300;
        float _stepSize = 0.005f;
        float _radius = 0.02f;
        float _exponent = 1.0f;
        int _segments = 12;
        int _transferFunction = 0;

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;

        // What the lines were traced from, and what the tubes were built from besides.
        struct TraceKey
        {
            const TensorField3D* field = nullptr;
            uint64_t version = 0;
            uint64_t seedsVersion = 0;
            int seedCount = 0;
            Vec3f seedMin{};
            Vec3f seedMax{};
            TensorEigenvector along = TensorEigenvector::Major;
            int steps = 0;
            float stepSize = 0.0f;
            bool operator==(const TraceKey&) const = default;
        };
        struct BuildKey
        {
            float radius = 0.0f;
            float exponent = 1.0f;
            int segments = 0;
            int transferFunction = 0;
            bool operator==(const BuildKey&) const = default;
        };
        TraceKey _traced;
        BuildKey _built;
        bool _hasTraced = false;

        HyperStreamlineSet _lines;
        int _vertexCount = 0;
        int _triangleCount = 0;
        float _valueMin = 0.0f;
        float _valueMax = 0.0f;
        uint64_t _traceCount = 0;
        uint64_t _buildCount = 0;
        bool _ownsRenderComponent = false;
    };
}
