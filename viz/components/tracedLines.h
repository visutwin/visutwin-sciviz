// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// What streamlines and pathlines share: lines traced through a vector field from seeds, drawn
// as tubes. A subclass says what the field is and how one seed is traced; this base seeds,
// draws and colours.
//
// Seeds: `seedCount` points spread evenly (a Halton sequence) through the box between `seedMin`
// and `seedMax`, as fractions of the field's box (flat on an axis, a plane), or the points
// setSeeds gives in the field's own coordinates, which replace them until cleared. Tracing runs
// on the CPU, in parallel over the seeds, and only when the field, the seeds or the tracing
// change; the radius and colouring rebuild the tubes from the lines already traced, and gloss
// changes the material alone.
//
// Colour: by speed (the field's, through a transfer function over a window that follows the
// lines unless set), by time along the line (arc length for a streamline, physical time for a
// pathline, over the lines' own span), by a scalar volume sampled along the lines (temperature
// along streamlines: setColorVolume, over a value window that follows what the lines meet unless
// set), or one colour.
//
// Selection: given a Selection (data/selection.h; the lines are numbered by their seeds), the
// lines it filters out are not drawn, the highlighted ones are drawn thicker, and once any line is
// selected the others are drawn in one muted colour. Several components sharing one Selection
// show the same state. It changes how the traced lines are drawn, never what is traced.
//
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "../data/colorScale.h"
#include "../data/selection.h"
#include "../types/lineSet3d.h"
#include "../types/vectorTypes.h"

namespace visutwin::canvas
{
    class Mesh;
    class StandardMaterial;
}

namespace vis
{
    struct VectorField3D;
    struct Volume3D;

    class TracedLines : public visutwin::canvas::Script
    {
    public:
        enum class Direction
        {
            Forward = 0,
            Backward = 1,
            Both = 2
        };

        enum class ColorBy
        {
            Speed = 0,
            Solid = 1,
            Time = 2,
            Volume = 3      ///< The colour volume's value at each point (setColorVolume).
        };

        TracedLines();
        ~TracedLines() override;

        // ── Seeds ──────────────────────────────────────────────────────

        /// Seeds in the field's own coordinates, used instead of the seed box; empty goes back
        /// to the box.
        void setSeeds(std::vector<Vec3f> seeds);
        [[nodiscard]] const std::vector<Vec3f>& seeds() const { return _seeds; }

        [[nodiscard]] int seedCount() const { return _seedCount; }
        void setSeedCount(int value);

        /// The seed box, as fractions (0 to 1) of the field's box on each axis.
        [[nodiscard]] visutwin::canvas::Vector3 seedMin() const;
        void setSeedMin(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 seedMax() const;
        void setSeedMax(const visutwin::canvas::Vector3& value);

        [[nodiscard]] Direction direction() const { return _direction; }
        void setDirection(Direction value);

        /// Steps each way from the seed, at most.
        [[nodiscard]] int maxSteps() const { return _maxSteps; }
        void setMaxSteps(int value);

        // ── How it looks ───────────────────────────────────────────────

        /// The tubes' radius, as a fraction of the field's longest side.
        [[nodiscard]] float radius() const { return _radius; }
        void setRadius(float value);

        [[nodiscard]] ColorBy colorBy() const { return _colorBy; }
        void setColorBy(ColorBy value);

        /// The transfer-function preset speeds (or times) map to, by index in presets::names().
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int value);

        /// The colour of every line when coloured by `Solid` (sRGB).
        [[nodiscard]] visutwin::canvas::Color color() const { return _color; }
        void setColor(const visutwin::canvas::Color& value);

        /// The speed window follows the traced lines' speeds; off, speedMin and speedMax hold.
        [[nodiscard]] bool autoRange() const { return _autoRange; }
        void setAutoRange(bool value);
        [[nodiscard]] float speedMin() const;
        void setSpeedMin(float value);
        [[nodiscard]] float speedMax() const;
        void setSpeedMax(float value);

        /// The scalar volume the lines are coloured by when colorBy is Volume: sampled at every
        /// vertex and kept as a channel of lines() under the volume's quantity ("value" when it
        /// has none), mapped through the transfer function over the value window. It is sampled
        /// where the lines are, so its box must be in the field's own coordinates. With none
        /// set, colorBy Volume draws the solid colour.
        void setColorVolume(std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& colorVolume() const { return _colorVolume; }

        /// The value window (colorBy Volume) follows the values the lines meet; off, valueMin and
        /// valueMax hold, so a colour keeps its value from one set of lines, or one time step,
        /// to the next. Setting an end turns it off, the other end staying where it was shown.
        [[nodiscard]] bool valueAutoRange() const { return _valueAutoRange; }
        void setValueAutoRange(bool value);
        [[nodiscard]] float valueMin() const;
        void setValueMin(float value);
        [[nodiscard]] float valueMax() const;
        void setValueMax(float value);

        // ── Selection ──────────────────────────────────────────────────

        /// The selection the lines are drawn by, shared with whoever else holds it; null for
        /// none (every line drawn as it is).
        void setSelection(std::shared_ptr<Selection> selection) { _selection = std::move(selection); }
        [[nodiscard]] const std::shared_ptr<Selection>& selection() const { return _selection; }

        /// The colour of the lines that are not selected, while any is (sRGB).
        [[nodiscard]] visutwin::canvas::Color mutedColor() const { return _mutedColor; }
        void setMutedColor(const visutwin::canvas::Color& value) { _mutedColor = value; }

        /// How many times thicker a highlighted line is drawn.
        [[nodiscard]] float highlightScale() const { return _highlightScale; }
        void setHighlightScale(float value);

        /// Lines drawn: those traced, less those the selection filters out.
        [[nodiscard]] int drawnLineCount() const { return _drawnLineCount; }

        /// The traced line nearest a point (in the field's coordinates) among those drawn, by
        /// its seed's index, and how far from the point it passes; false when no line is drawn.
        /// What turns a picked point into the line picked.
        [[nodiscard]] bool nearestLine(const Vec3f& point, uint32_t& seedIndex, float* distance = nullptr) const;

        /// What the lines' colours mean now: the transfer function and the values at its ends,
        /// for speed (in the field's unit), time, or the colour volume's quantity. Not valid
        /// when the lines are one colour, or there are none.
        [[nodiscard]] ColorScale colorScale() const;

        [[nodiscard]] float gloss() const;
        void setGloss(float value);

        // ── What it traced ─────────────────────────────────────────────

        [[nodiscard]] int lineCount() const { return static_cast<int>(_lines.size()); }
        [[nodiscard]] int vertexCount() const { return _vertexCount; }
        [[nodiscard]] float lineSpeedMin() const { return _lineSpeedMin; }
        [[nodiscard]] float lineSpeedMax() const { return _lineSpeedMax; }
        /// The span of time along the lines (their earliest and latest vertex times).
        [[nodiscard]] float lineTimeMin() const { return _lineTimeMin; }
        [[nodiscard]] float lineTimeMax() const { return _lineTimeMax; }
        /// The range of the colour volume's values along the lines, as last drawn with colorBy
        /// Volume; both 0 before that.
        [[nodiscard]] float lineValueMin() const { return _lineValueMin; }
        [[nodiscard]] float lineValueMax() const { return _lineValueMax; }
        [[nodiscard]] const LineSet3D& lines() const { return _lines; }
        /// How many line ends ended for this reason: a line traced both ways has two ends, one
        /// traced one way has one (LineEnd::NotTraced counts the ways not gone). Among the lines
        /// traced, whatever a selection hides.
        [[nodiscard]] int endCount(LineEnd reason) const;
        /// The lines with an end that ended for this reason, by their seeds' indices, in order:
        /// what to hand a selection to filter out, or pick out, the lines that left the box.
        [[nodiscard]] std::vector<uint32_t> linesEnding(LineEnd reason) const;
        [[nodiscard]] uint64_t traceCount() const { return _traceCount; }
        [[nodiscard]] uint64_t buildCount() const { return _buildCount; }

        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }

        /// Retraces and rebuilds now when something changed; update() calls it every frame.
        void refresh();

        void initialize() override;
        void update(float dt) override;

        /// The box of the field the lines are traced through, in the field's coordinates; null
        /// when there is no field.
        [[nodiscard]] const Domain3D* fieldBox() const { return fieldDomain(); }
        /// The field the lines are traced through (a time series' first), for what it says of
        /// itself: its axes' names and units. Null when there is none.
        [[nodiscard]] virtual const VectorField3D* fieldTraced() const { return nullptr; }

    protected:
        /// The box of the field the lines are traced through, or null when there is none.
        [[nodiscard]] virtual const Domain3D* fieldDomain() const = 0;
        /// Whether what the subclass traces from (its field, its stepping) changed since the last
        /// call; it remembers what it was asked about.
        [[nodiscard]] virtual bool fieldChanged() = 0;
        /// One line from a seed in the field's coordinates; each vertex's speed is the field's.
        /// Called in parallel, from several threads at once.
        [[nodiscard]] virtual Polyline3D traceSeed(const Vec3f& seed, size_t index) const = 0;
        /// The unit of the field's vectors (and so of a speed), when it says; empty otherwise.
        [[nodiscard]] virtual std::string fieldUnit() const { return {}; }
        /// Forgets what fieldChanged() remembered, so the next call reports a change.
        virtual void forgetField() = 0;

        [[nodiscard]] float longestSide() const;

    private:
        void trace();
        void build();
        void show(std::shared_ptr<visutwin::canvas::Mesh> mesh);
        void clear();
        [[nodiscard]] std::vector<Vec3f> seedPoints() const;

        std::vector<Vec3f> _seeds;
        uint64_t _seedsVersion = 0;
        int _seedCount = 100;
        Vec3f _seedMin{0.0f, 0.0f, 0.0f};
        Vec3f _seedMax{1.0f, 1.0f, 1.0f};
        Direction _direction = Direction::Both;
        int _maxSteps = 500;

        float _radius = 0.003f;
        ColorBy _colorBy = ColorBy::Speed;
        int _transferFunction = 0;
        visutwin::canvas::Color _color{0.9f, 0.9f, 0.9f, 1.0f};
        bool _autoRange = true;
        float _speedMin = 0.0f;
        float _speedMax = 1.0f;
        std::shared_ptr<const Volume3D> _colorVolume;
        bool _valueAutoRange = true;
        float _valueMin = 0.0f;
        float _valueMax = 1.0f;
        std::shared_ptr<Selection> _selection;
        visutwin::canvas::Color _mutedColor{0.35f, 0.35f, 0.38f, 1.0f};
        float _highlightScale = 1.8f;
        int _drawnLineCount = 0;

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;

        struct SeedKey
        {
            uint64_t seedsVersion = 0;
            int seedCount = 0;
            Vec3f seedMin{};
            Vec3f seedMax{};
            Direction direction = Direction::Both;
            int maxSteps = 0;
            bool operator==(const SeedKey&) const = default;
        };
        struct BuildKey
        {
            uint64_t traceCount = 0;
            float radius = 0.0f;
            ColorBy colorBy = ColorBy::Speed;
            int transferFunction = 0;
            float r = 0, g = 0, b = 0, a = 0;
            float speedMin = 0.0f;
            float speedMax = 0.0f;
            const Volume3D* colorVolume = nullptr;
            uint64_t colorVolumeVersion = 0;
            // The window as set, not as it works out: what the lines meet is known only once
            // they are built, and must not ask for a second build.
            bool valueAutoRange = true;
            float valueMin = 0.0f;
            float valueMax = 0.0f;
            const Selection* selection = nullptr;
            uint64_t selectionVersion = 0;
            float mutedR = 0, mutedG = 0, mutedB = 0;
            float highlightScale = 0.0f;
            bool operator==(const BuildKey&) const = default;
        };
        SeedKey _seeded;
        BuildKey _built;
        bool _hasTraced = false;
        bool _hasBuilt = false;

        LineSet3D _lines;
        int _vertexCount = 0;
        float _lineSpeedMin = 0.0f;
        float _lineSpeedMax = 0.0f;
        float _lineTimeMin = 0.0f;
        float _lineTimeMax = 0.0f;
        float _lineValueMin = 0.0f;
        float _lineValueMax = 0.0f;
        int _endCounts[8] = {};     // by LineEnd
        uint64_t _traceCount = 0;
        uint64_t _buildCount = 0;
        bool _ownsRenderComponent = false;
    };
}
