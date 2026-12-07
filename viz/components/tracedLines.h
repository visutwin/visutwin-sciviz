// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Base of streamlines and pathlines: lines traced from seeds through a vector field, drawn as
// tubes. Subclasses supply the field and trace one seed; this base seeds (Halton in a box, or
// explicit points), colours (speed, time, a scalar volume, or solid) and applies a Selection.
// Tracing runs in parallel on the CPU and only when the field, seeds or tracing change.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "parkable.h"

#include "../data/colorScale.h"
#include "../data/selection.h"
#include "../types/lineSet3d.h"
#include "../types/vectorTypes.h"

namespace visutwin::canvas
{
    class Material;
    class Mesh;
    class StandardMaterial;
}

namespace vis
{
    struct VectorField3D;
    struct Volume3D;

    class TracedLines : public visutwin::canvas::Script, public detail_components::Parkable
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

        /// Seeds in the field's coordinates, replacing the seed box; empty restores the box.
        void setSeeds(std::vector<Vec3f> seeds);
        [[nodiscard]] const std::vector<Vec3f>& seeds() const { return _seeds; }

        [[nodiscard]] int seedCount() const { return _seedCount; }
        void setSeedCount(int value);

        /// The seed box, as fractions (0 to 1) of the field's box.
        [[nodiscard]] visutwin::canvas::Vector3 seedMin() const;
        void setSeedMin(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 seedMax() const;
        void setSeedMax(const visutwin::canvas::Vector3& value);

        [[nodiscard]] Direction direction() const { return _direction; }
        void setDirection(Direction value);

        /// Maximum steps each way from the seed.
        [[nodiscard]] int maxSteps() const { return _maxSteps; }
        void setMaxSteps(int value);

        /// Fraction of the field's longest side.
        [[nodiscard]] float radius() const { return _radius; }
        void setRadius(float value);

        [[nodiscard]] ColorBy colorBy() const { return _colorBy; }
        void setColorBy(ColorBy value);

        /// Index into presets::names().
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int value);

        /// sRGB.
        [[nodiscard]] visutwin::canvas::Color color() const { return _color; }
        void setColor(const visutwin::canvas::Color& value);

        /// The speed window follows the traced lines; off, speedMin and speedMax hold.
        [[nodiscard]] bool autoRange() const { return _autoRange; }
        void setAutoRange(bool value);
        [[nodiscard]] float speedMin() const;
        void setSpeedMin(float value);
        [[nodiscard]] float speedMax() const;
        void setSpeedMax(float value);

        /// Scalar volume for colorBy Volume, sampled per vertex and kept as a channel of lines(). Its box
        /// must be in the field's coordinates. With none set, colorBy Volume draws the solid colour.
        void setColorVolume(std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& colorVolume() const { return _colorVolume; }

        /// The value window follows the values the lines meet; off (or after setting an end), valueMin and
        /// valueMax hold so colours stay stable across time steps.
        [[nodiscard]] bool valueAutoRange() const { return _valueAutoRange; }
        void setValueAutoRange(bool value);
        [[nodiscard]] float valueMin() const;
        void setValueMin(float value);
        [[nodiscard]] float valueMax() const;
        void setValueMax(float value);

        /// Shared with whoever else holds it; null draws every line as is.
        void setSelection(std::shared_ptr<Selection> selection) { _selection = std::move(selection); }
        [[nodiscard]] const std::shared_ptr<Selection>& selection() const { return _selection; }

        /// Colour of unselected lines while any is selected (sRGB).
        [[nodiscard]] visutwin::canvas::Color mutedColor() const { return _mutedColor; }
        void setMutedColor(const visutwin::canvas::Color& value) { _mutedColor = value; }

        [[nodiscard]] float highlightScale() const { return _highlightScale; }
        void setHighlightScale(float value);

        /// Traced lines less those the selection filters out.
        [[nodiscard]] int drawnLineCount() const { return _drawnLineCount; }

        /// The drawn line nearest a point (field coordinates), by seed index; false when none is drawn.
        /// Used to turn a pick into a line.
        [[nodiscard]] bool nearestLine(const Vec3f& point, uint32_t& seedIndex, float* distance = nullptr) const;

        /// The transfer function and window behind the current colours; invalid for solid colour or no lines.
        [[nodiscard]] ColorScale colorScale() const;

        [[nodiscard]] float gloss() const;
        void setGloss(float value);

        [[nodiscard]] int lineCount() const { return static_cast<int>(_lines.size()); }
        [[nodiscard]] int vertexCount() const { return _vertexCount; }
        [[nodiscard]] float lineSpeedMin() const { return _lineSpeedMin; }
        [[nodiscard]] float lineSpeedMax() const { return _lineSpeedMax; }
        /// The span of time along the lines (their earliest and latest vertex times).
        [[nodiscard]] float lineTimeMin() const { return _lineTimeMin; }
        [[nodiscard]] float lineTimeMax() const { return _lineTimeMax; }
        /// Colour volume range along the lines, as last drawn with colorBy Volume; 0 before that.
        [[nodiscard]] float lineValueMin() const { return _lineValueMin; }
        [[nodiscard]] float lineValueMax() const { return _lineValueMax; }
        [[nodiscard]] const LineSet3D& lines() const { return _lines; }
        /// Line ends that ended for this reason (two per line traced both ways), ignoring the selection.
        [[nodiscard]] int endCount(LineEnd reason) const;
        /// Seed indices of lines with an end for this reason, e.g. to hand to a selection.
        [[nodiscard]] std::vector<uint32_t> linesEnding(LineEnd reason) const;
        [[nodiscard]] uint64_t traceCount() const { return _traceCount; }
        [[nodiscard]] uint64_t buildCount() const { return _buildCount; }

        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }
        /// The material of the instances this component drew.
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const;

        /// Retraces and rebuilds now when something changed; update() calls it every frame.
        void refresh();

        void initialize() override;
        void update(float dt) override;

        [[nodiscard]] const Domain3D* fieldBox() const { return fieldDomain(); }
        /// The traced field (a series' first), for its axis names and units; null when none.
        [[nodiscard]] virtual const VectorField3D* fieldTraced() const { return nullptr; }

    protected:
        [[nodiscard]] virtual const Domain3D* fieldDomain() const = 0;
        /// Whether the subclass's field or stepping changed since the last call.
        [[nodiscard]] virtual bool fieldChanged() = 0;
        /// One line from a seed in field coordinates, vertex speed included. Called concurrently.
        [[nodiscard]] virtual Polyline3D traceSeed(const Vec3f& seed, size_t index) const = 0;
        [[nodiscard]] virtual std::string fieldUnit() const { return {}; }
        /// Makes the next fieldChanged() report a change.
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
            // The window as set: the lines' range is known only after building, which must not trigger a rebuild.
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
