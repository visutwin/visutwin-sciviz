// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// Ticked axes along the edges of a box of data: where in space another entity's visualization
// is, in the data's own coordinates. Point it at an entity with a volumeRender, isosurface,
// streamlines, pathlines or streamSurface (`source`) and it draws one edge of that data's box
// for each of x, y and z, ticked at round numbers and titled with the axis's name and unit
// ("x (Angstrom)"), which a volume or a vector field carries (axisNames, axisUnits); an axis with
// no name is titled x, y or z. The box's other edges can be drawn with it (`showBox`).
//
// The axes follow the source: its entity's place and turn, and a new volume or box. By default
// they also follow the view (`placement` outside): each axis is drawn on the edge of the box's
// outline that is lowest on the screen, its ticks and labels pointing away from the box, so the
// numbers are never behind the data. `placement` corner keeps them on the three edges that meet
// at the box's low corner.
//
// It is a script on an entity of its own. The lines are the scene's one-frame lines, in the
// world; the labels and titles are text elements on a screen (a screen component, added when the
// entity has none), put each frame where the camera sees their ticks, so they stay upright and
// one size. That takes a camera (`camera`; with none, the first enabled one below the root) and
// a font file as the colour legend's (`fontFile`); without either the lines are drawn alone.
// Registered with the engine's property table as "volumeAxes" (vis::registerVizTypes).
//
// Follows what Inviwo's volume axis shows (three ticked, captioned axes on a volume's box); no
// Inviwo code is included.
//
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/math/color.h"
#include "framework/entityId.h"
#include "framework/script/script.h"

#include "../data/axisTicks.h"
#include "../types/vectorTypes.h"

namespace visutwin::canvas
{
    class CameraComponent;
    class Entity;
    struct FontResource;
}

namespace vis
{
    class VolumeAxes : public visutwin::canvas::Script
    {
    public:
        SCRIPT_NAME("volumeAxes")

        enum class Placement
        {
            Outside = 0,    ///< On the box's outline as the camera sees it, lowest on the screen.
            Corner = 1      ///< On the three edges meeting at the box's low corner.
        };

        VolumeAxes();
        ~VolumeAxes() override;

        /// The entity whose data's box is given axes: its volumeRender's volume, else its
        /// isosurface's, else the field of its streamlines, pathlines or streamSurface. None
        /// (0), or an entity with none of them, draws nothing.
        [[nodiscard]] visutwin::canvas::EntityId source() const { return _source; }
        void setSource(visutwin::canvas::EntityId id) { _source = id; }

        /// The camera the labels are placed for, and the outline is taken from; none (0) for the
        /// first enabled camera below the engine's root.
        [[nodiscard]] visutwin::canvas::EntityId camera() const { return _camera; }
        void setCamera(visutwin::canvas::EntityId id) { _camera = id; }

        /// An axis's name in place of the volume's own (axis 0, 1, 2 for x, y, z); the unit and
        /// the labels' common exponent still follow it in brackets. Empty for the volume's own.
        [[nodiscard]] const std::string& title(int axis) const { return _titles[index(axis)]; }
        void setTitle(int axis, std::string value) { _titles[index(axis)] = std::move(value); }

        [[nodiscard]] const std::string& fontFile() const { return _fontFile; }
        void setFontFile(std::string path) { _fontFile = std::move(path); }
        /// A font the application loaded itself, used in place of fontFile; it must outlive the
        /// axes. Null goes back to fontFile.
        void setFont(visutwin::canvas::FontResource* font) { _givenFont = font; }

        [[nodiscard]] int fontSize() const { return _fontSize; }
        void setFontSize(int value);

        /// About how many ticks on each axis; they fall on round numbers.
        [[nodiscard]] int tickCount() const { return _tickCount; }
        void setTickCount(int value);

        /// A tick mark's length, as a fraction of the box's longest side.
        [[nodiscard]] float tickLength() const { return _tickLength; }
        void setTickLength(float value);

        [[nodiscard]] Placement placement() const { return _placement; }
        void setPlacement(Placement value) { _placement = value; }

        /// Whether the box's other edges are drawn too, dimmer than the axes.
        [[nodiscard]] bool showBox() const { return _showBox; }
        void setShowBox(bool value) { _showBox = value; }

        /// The colour of the lines and the text.
        [[nodiscard]] visutwin::canvas::Color color() const { return _color; }
        void setColor(const visutwin::canvas::Color& value) { _color = value; }

        // ── What it shows ──────────────────────────────────────────────

        /// Whether axes are drawn now (the source has data with a box).
        [[nodiscard]] bool shown() const { return _shown; }
        /// An axis's title as drawn ("x (Angstrom)"); worked out with or without a font.
        [[nodiscard]] const std::string& caption(int axis) const { return _captions[index(axis)]; }
        /// An axis's tick labels from its start, joined by spaces ("-2 0 2").
        [[nodiscard]] const std::string& tickLabels(int axis) const { return _tickLabels[index(axis)]; }
        /// The ends of an axis, in the data's coordinates.
        [[nodiscard]] float rangeMin(int axis) const { return _box.min[index(axis)]; }
        [[nodiscard]] float rangeMax(int axis) const { return _box.max[index(axis)]; }
        /// Whether the labels and titles are drawn (a font and a screen are there).
        [[nodiscard]] bool hasText() const { return _hasText; }
        /// Which of an axis's four edges it is drawn on now: 0 to 3, the low or high side of the
        /// next axis (bit 0) and of the one after (bit 1); -1 when it is not drawn.
        [[nodiscard]] int edge(int axis) const { return _edges[index(axis)]; }
        [[nodiscard]] uint64_t buildCount() const { return _buildCount; }

        [[nodiscard]] bool ownsScreenComponent() const { return _ownsScreen; }

        /// Takes away the text it made. The axes' removal calls it; the entity's own destruction
        /// takes the text with it.
        void clear();

        void initialize() override;
        void postUpdate(float dt) override;

    private:
        struct Label
        {
            visutwin::canvas::EntityId entity{};
            float value = 0.0f;         // along the axis, in the data's coordinates
            float width = 0.0f, height = 0.0f;
        };
        struct Axis
        {
            AxisScale scale;
            std::vector<Label> labels;  // one for each tick, when there is text
            Label title;
        };

        [[nodiscard]] static size_t index(const int axis) { return static_cast<size_t>(axis < 0 ? 0 : axis > 2 ? 2 : axis); }
        [[nodiscard]] bool sourceBox(visutwin::canvas::Entity*& entity, Domain3D& box, std::array<std::string, 3>& names,
            std::array<std::string, 3>& units) const;
        [[nodiscard]] visutwin::canvas::FontResource* font();
        [[nodiscard]] visutwin::canvas::CameraComponent* viewCamera();
        void build(const std::array<std::string, 3>& names, const std::array<std::string, 3>& units);
        void draw(visutwin::canvas::Entity& source, visutwin::canvas::CameraComponent* camera);

        visutwin::canvas::EntityId _source{};
        visutwin::canvas::EntityId _camera{};
        std::array<std::string, 3> _titles;
        std::string _fontFile;
        int _fontSize = 13;
        int _tickCount = 5;
        float _tickLength = 0.02f;
        Placement _placement = Placement::Outside;
        bool _showBox = true;
        visutwin::canvas::Color _color{1.0f, 1.0f, 1.0f, 1.0f};

        visutwin::canvas::FontResource* _givenFont = nullptr;
        std::unique_ptr<visutwin::canvas::FontResource> _loadedFont;
        std::string _loadedFontFile;
        visutwin::canvas::EntityId _group{};       // the element the text is below
        visutwin::canvas::EntityId _foundCamera{};

        Domain3D _box{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
        std::array<Axis, 3> _axes;
        std::array<std::string, 3> _captions;
        std::array<std::string, 3> _tickLabels;
        std::array<int, 3> _edges{-1, -1, -1};
        uint64_t _builtKey = 0;
        bool _hasBuilt = false;
        bool _shown = false;
        bool _hasText = false;
        bool _ownsScreen = false;
        uint64_t _buildCount = 0;
    };
}
