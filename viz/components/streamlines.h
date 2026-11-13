// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 12.11.2026
//
// Streamlines of a vector field, as a component of an entity: give it a VectorField3D and the
// entity draws the lines a massless particle follows through it, as tubes coloured by the
// field's speed (or one colour).
//
// A script on the entity's script component, drawing through its render component (added when
// the entity has none), like the isosurface. Registered with canvas's property table as
// "streamlines" (vis::registerVizTypes), so its seeding, tracing and look are properties: from
// C++ by name, from the C API, from Julia, in an inspector.
//
// Seeds: `seedCount` points spread evenly (a Halton sequence) through the box between
// `seedMin` and `seedMax`, given as fractions of the field's box, so a flat box seeds a plane;
// or the points setSeeds gives, in the field's own coordinates, which replace them until
// cleared. Lines are traced on the CPU, in parallel over the seeds, with RK4 steps of even
// length (`stepSize`, a fraction of the box's longest side), up to `maxSteps` each way, until
// they leave the box, reach a point where the field vanishes (or holds no number: missing
// data stops a line), or come back to their seed (an orbit ends where it closes). Tracing reruns only when the field, the seeds or the tracing change;
// the radius and colouring rebuild the tubes from the lines already traced, and gloss changes
// the material alone.
//
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "../types/lineSet3d.h"
#include "../types/vectorField3d.h"

namespace visutwin::canvas
{
    class Mesh;
    class StandardMaterial;
}

namespace vis
{
    class Streamlines : public visutwin::canvas::Script
    {
    public:
        SCRIPT_NAME("streamlines")

        enum class Direction
        {
            Forward = 0,
            Backward = 1,
            Both = 2
        };

        enum class ColorBy
        {
            Speed = 0,
            Solid = 1
        };

        Streamlines();
        ~Streamlines() override;

        // ── What it traces ─────────────────────────────────────────────

        /// The field the lines are traced through; null draws nothing. Changing its values in
        /// place must be followed by VectorField3D::touch() for the lines to follow.
        void setField(std::shared_ptr<const VectorField3D> field);
        [[nodiscard]] const std::shared_ptr<const VectorField3D>& field() const { return _field; }

        /// Seeds in the field's own coordinates, used instead of the seed box; empty goes back
        /// to the box.
        void setSeeds(std::vector<Vec3f> seeds);
        [[nodiscard]] const std::vector<Vec3f>& seeds() const { return _seeds; }

        [[nodiscard]] int seedCount() const { return _seedCount; }
        void setSeedCount(int value);

        /// The seed box, as fractions (0 to 1) of the field's box on each axis; a box flat on an
        /// axis seeds a plane.
        [[nodiscard]] visutwin::canvas::Vector3 seedMin() const;
        void setSeedMin(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 seedMax() const;
        void setSeedMax(const visutwin::canvas::Vector3& value);

        [[nodiscard]] Direction direction() const { return _direction; }
        void setDirection(Direction value);

        /// The length of one step, as a fraction of the field's longest side.
        [[nodiscard]] float stepSize() const { return _stepSize; }
        void setStepSize(float value);

        /// Steps each way from the seed, at most.
        [[nodiscard]] int maxSteps() const { return _maxSteps; }
        void setMaxSteps(int value);

        // ── How it looks ───────────────────────────────────────────────

        /// The tubes' radius, as a fraction of the field's longest side.
        [[nodiscard]] float radius() const { return _radius; }
        void setRadius(float value);

        [[nodiscard]] ColorBy colorBy() const { return _colorBy; }
        void setColorBy(ColorBy value);

        /// The transfer-function preset speeds map to, by its index in presets::names().
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int value);

        /// The colour of every line when coloured by `Solid` (sRGB).
        [[nodiscard]] visutwin::canvas::Color color() const { return _color; }
        void setColor(const visutwin::canvas::Color& value);

        /// The speed window follows the traced lines' speeds; off, speedMin and speedMax hold.
        [[nodiscard]] bool autoRange() const { return _autoRange; }
        void setAutoRange(bool value);
        /// The speed mapped to the transfer function's start (sets autoRange off).
        [[nodiscard]] float speedMin() const;
        void setSpeedMin(float value);
        /// The speed mapped to its end (sets autoRange off).
        [[nodiscard]] float speedMax() const;
        void setSpeedMax(float value);

        [[nodiscard]] float gloss() const;
        void setGloss(float value);

        // ── What it traced ─────────────────────────────────────────────

        [[nodiscard]] int lineCount() const { return static_cast<int>(_lines.size()); }
        [[nodiscard]] int vertexCount() const { return _vertexCount; }
        /// The lowest and highest speed along the traced lines (0 and 0 without any).
        [[nodiscard]] float lineSpeedMin() const { return _lineSpeedMin; }
        [[nodiscard]] float lineSpeedMax() const { return _lineSpeedMax; }
        [[nodiscard]] const LineSet3D& lines() const { return _lines; }
        /// How many times the lines were traced, for tests and for telling what a change cost.
        [[nodiscard]] uint64_t traceCount() const { return _traceCount; }
        [[nodiscard]] uint64_t buildCount() const { return _buildCount; }

        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }

        /// Retraces and rebuilds now when something changed; update() calls it every frame.
        void refresh();

        void initialize() override;
        void update(float dt) override;

    private:
        void trace();
        void build();
        void show(std::shared_ptr<visutwin::canvas::Mesh> mesh);
        void clear();
        [[nodiscard]] std::vector<Vec3f> seedPoints() const;

        std::shared_ptr<const VectorField3D> _field;
        std::vector<Vec3f> _seeds;
        uint64_t _seedsVersion = 0;
        int _seedCount = 100;
        Vec3f _seedMin{0.0f, 0.0f, 0.0f};
        Vec3f _seedMax{1.0f, 1.0f, 1.0f};
        Direction _direction = Direction::Both;
        float _stepSize = 0.004f;
        int _maxSteps = 500;

        float _radius = 0.003f;
        ColorBy _colorBy = ColorBy::Speed;
        int _transferFunction = 0;
        visutwin::canvas::Color _color{0.9f, 0.9f, 0.9f, 1.0f};
        bool _autoRange = true;
        float _speedMin = 0.0f;
        float _speedMax = 1.0f;

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;

        // What the lines on show were traced from; a change retraces.
        struct TraceKey
        {
            const VectorField3D* field = nullptr;
            uint64_t version = 0;
            uint64_t seedsVersion = 0;
            int seedCount = 0;
            Vec3f seedMin{};
            Vec3f seedMax{};
            Direction direction = Direction::Both;
            float stepSize = 0.0f;
            int maxSteps = 0;
            bool operator==(const TraceKey&) const = default;
        };
        // What the tubes on show were built with; a change rebuilds them.
        struct BuildKey
        {
            uint64_t traceCount = 0;
            float radius = 0.0f;
            ColorBy colorBy = ColorBy::Speed;
            int transferFunction = 0;
            float r = 0, g = 0, b = 0, a = 0;
            float speedMin = 0.0f;
            float speedMax = 0.0f;
            bool operator==(const BuildKey&) const = default;
        };
        TraceKey _traced;
        BuildKey _built;
        bool _hasTraced = false;
        bool _hasBuilt = false;

        LineSet3D _lines;
        int _vertexCount = 0;
        float _lineSpeedMin = 0.0f;
        float _lineSpeedMax = 0.0f;
        uint64_t _traceCount = 0;
        uint64_t _buildCount = 0;
        bool _ownsRenderComponent = false;
    };
}
