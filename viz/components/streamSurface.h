// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// A stream surface, as a component of an entity: the surface a line of seeds sweeps through a
// steady vector field, built as an advancing front (StreamSurface3D, after Hultquist). Where
// streamlines show where single particles go, the surface shows how the flow twists, folds and
// spreads a whole curve of them.
//
// The seed line runs from `seedStart` to `seedEnd` (fractions of the field's box) with
// `seedCount` points, or through the points setSeeds gives (a polyline in the field's
// coordinates). The front advances `steps` times by `stepSize` (a fraction of the box's longest
// side; the field's direction, its length dropped, so the surface grows evenly), and is refined
// where neighbours drift farther apart than `maxGap` (also a fraction). It tears where the flow
// leaves the box, vanishes or holds no number. Coloured by time from the seed line (how far the
// front had advanced) through a transfer function, or one colour; two-sided by default, since a
// stream surface is seen from both sides. Registered as "streamSurface".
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

#include "../types/vectorField3d.h"

namespace visutwin::canvas
{
    class Mesh;
    class StandardMaterial;
}

namespace vis
{
    class StreamSurfaceComponent : public visutwin::canvas::Script
    {
    public:
        SCRIPT_NAME("streamSurface")

        enum class ColorBy
        {
            Time = 0,
            Solid = 1
        };

        StreamSurfaceComponent();
        ~StreamSurfaceComponent() override;

        void setField(std::shared_ptr<const VectorField3D> field) { _field = std::move(field); }
        [[nodiscard]] const std::shared_ptr<const VectorField3D>& field() const { return _field; }

        /// The seed curve in the field's coordinates (at least two points), used instead of the
        /// seed line; empty goes back to the line.
        void setSeeds(std::vector<Vec3f> seeds);
        [[nodiscard]] const std::vector<Vec3f>& seeds() const { return _seeds; }

        /// The seed line's ends, as fractions (0 to 1) of the field's box.
        [[nodiscard]] visutwin::canvas::Vector3 seedStart() const;
        void setSeedStart(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 seedEnd() const;
        void setSeedEnd(const visutwin::canvas::Vector3& value);
        /// Points along it at the start (refinement adds more as the front spreads).
        [[nodiscard]] int seedCount() const { return _seedCount; }
        void setSeedCount(int value) { _seedCount = std::clamp(value, 2, 4096); }

        [[nodiscard]] int steps() const { return _steps; }
        void setSteps(int value) { _steps = std::clamp(value, 1, 100000); }
        /// One front advance, as a fraction of the field's longest side.
        [[nodiscard]] float stepSize() const { return _stepSize; }
        void setStepSize(float value) { _stepSize = std::clamp(value, 1.0e-5f, 1.0f); }
        /// Neighbours farther apart than this (a fraction of the longest side) get a point between.
        [[nodiscard]] float maxGap() const { return _maxGap; }
        void setMaxGap(float value) { _maxGap = std::clamp(value, 1.0e-4f, 1.0f); }

        [[nodiscard]] ColorBy colorBy() const { return _colorBy; }
        void setColorBy(ColorBy value) { _colorBy = value; }
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int value);
        [[nodiscard]] visutwin::canvas::Color color() const { return _color; }
        void setColor(const visutwin::canvas::Color& value) { _color = value; }
        [[nodiscard]] float opacity() const;
        void setOpacity(float value);
        [[nodiscard]] float gloss() const;
        void setGloss(float value);
        [[nodiscard]] bool twoSided() const;
        void setTwoSided(bool value);

        [[nodiscard]] int vertexCount() const { return _vertexCount; }
        [[nodiscard]] int triangleCount() const { return _triangleCount; }
        [[nodiscard]] uint64_t computeCount() const { return _computeCount; }
        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }

        void refresh();
        void initialize() override;
        void update(float dt) override;

    private:
        void compute();
        void show(std::shared_ptr<visutwin::canvas::Mesh> mesh);

        std::shared_ptr<const VectorField3D> _field;
        std::vector<Vec3f> _seeds;
        uint64_t _seedsVersion = 0;
        Vec3f _seedStart{0.25f, 0.5f, 0.5f};
        Vec3f _seedEnd{0.75f, 0.5f, 0.5f};
        int _seedCount = 32;
        int _steps = 300;
        float _stepSize = 0.004f;
        float _maxGap = 0.01f;
        ColorBy _colorBy = ColorBy::Time;
        int _transferFunction = 0;
        visutwin::canvas::Color _color{0.85f, 0.85f, 0.85f, 1.0f};

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;

        struct Key
        {
            const VectorField3D* field = nullptr;
            uint64_t version = 0;
            uint64_t seedsVersion = 0;
            Vec3f seedStart{};
            Vec3f seedEnd{};
            int seedCount = 0;
            int steps = 0;
            float stepSize = 0.0f;
            float maxGap = 0.0f;
            ColorBy colorBy = ColorBy::Time;
            int transferFunction = 0;
            float r = 0, g = 0, b = 0;
            bool operator==(const Key&) const = default;
        };
        Key _computed;
        bool _hasComputed = false;

        int _vertexCount = 0;
        int _triangleCount = 0;
        uint64_t _computeCount = 0;
        bool _ownsRenderComponent = false;
    };
}
