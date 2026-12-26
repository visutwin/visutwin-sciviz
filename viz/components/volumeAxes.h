// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// Ticked x/y/z axes on the box of another entity's data (volumeRender, isosurface, streamlines,
// pathlines or streamSurface), titled with axis name and unit ("x (Angstrom)"). By default each
// axis sits on the screen-lowest edge of the box outline. Labels are screen text elements and need
// a camera and a font; without them only lines are drawn. Registered as "volumeAxes".
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/math/color.h"
#include "framework/entityId.h"
#include "framework/script/script.h"

#include "parkable.h"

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
    class VolumeAxes : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("volumeAxes")

        enum class Placement
        {
            Outside = 0,    ///< The box outline edge lowest on screen.
            Corner = 1      ///< The three edges meeting at the box's low corner.
        };

        VolumeAxes();
        ~VolumeAxes() override;

        /// Entity whose data box gets axes: its volumeRender's volume, else isosurface's, else the field of
        /// its streamlines, pathlines or streamSurface. 0 draws nothing.
        [[nodiscard]] visutwin::canvas::EntityId source() const { return _source; }
        void setSource(visutwin::canvas::EntityId id) { _source = id; }

        /// Camera for label placement and outline; 0 for the first enabled camera below the root.
        [[nodiscard]] visutwin::canvas::EntityId camera() const { return _camera; }
        void setCamera(visutwin::canvas::EntityId id) { _camera = id; }

        /// Overrides axis i's name (unit and common exponent still follow in brackets); empty keeps the volume's.
        [[nodiscard]] const std::string& title(int axis) const { return _titles[index(axis)]; }
        void setTitle(int axis, std::string value) { _titles[index(axis)] = std::move(value); }

        [[nodiscard]] const std::string& fontFile() const { return _fontFile; }
        void setFontFile(std::string path) { _fontFile = std::move(path); }
        /// Application-loaded font used instead of fontFile; must outlive the axes. Null reverts to fontFile.
        void setFont(visutwin::canvas::FontResource* font) { _givenFont = font; }

        [[nodiscard]] int fontSize() const { return _fontSize; }
        void setFontSize(int value);

        /// Approximate tick count per axis; ticks fall on round numbers.
        [[nodiscard]] int tickCount() const { return _tickCount; }
        void setTickCount(int value);

        /// Tick length as a fraction of the box's longest side, as drawn.
        [[nodiscard]] float tickLength() const { return _tickLength; }
        void setTickLength(float value);

        [[nodiscard]] Placement placement() const { return _placement; }
        void setPlacement(Placement value) { _placement = value; }

        /// Also draw the box's other edges, dimmer.
        [[nodiscard]] bool showBox() const { return _showBox; }
        void setShowBox(bool value) { _showBox = value; }

        /// Whether an axis has its ticks, labels and title; without them its edges are the box's.
        [[nodiscard]] bool showAxis(int axis) const { return _showAxis[index(axis)]; }
        void setShowAxis(int axis, bool value) { _showAxis[index(axis)] = value; }

        [[nodiscard]] visutwin::canvas::Color color() const { return _color; }
        void setColor(const visutwin::canvas::Color& value) { _color = value; }

        [[nodiscard]] bool shown() const { return _shown; }
        /// An axis's title as drawn ("x (Angstrom)"); worked out with or without a font.
        [[nodiscard]] const std::string& caption(int axis) const { return _captions[index(axis)]; }
        /// An axis's tick labels joined by spaces ("-2 0 2").
        [[nodiscard]] const std::string& tickLabels(int axis) const { return _tickLabels[index(axis)]; }
        /// An axis's ends, in data coordinates.
        /// In the box's coordinates; the tick labels add the data's origin (Domain3D::origin).
        [[nodiscard]] float rangeMin(int axis) const { return _box.min[index(axis)]; }
        [[nodiscard]] float rangeMax(int axis) const { return _box.max[index(axis)]; }
        /// Whether the labels and titles are drawn (a font and a screen are there).
        [[nodiscard]] bool hasText() const { return _hasText; }
        /// Edge an axis is drawn on: 0-3 (bit 0: low/high side of the next axis, bit 1: of the one after); -1 if not drawn.
        [[nodiscard]] int edge(int axis) const { return _edges[index(axis)]; }
        [[nodiscard]] uint64_t buildCount() const { return _buildCount; }

        [[nodiscard]] bool ownsScreenComponent() const { return _ownsScreen; }

        /// Removes the text it made; called on removal (entity destruction takes the text anyway).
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
        std::array<bool, 3> _showAxis{true, true, true};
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
