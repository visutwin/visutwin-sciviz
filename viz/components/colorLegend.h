// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// A colour legend: what the colours of another entity's visualization mean, drawn over the view
// in a corner of the screen. Point it at an entity with a volumeRender, streamlines or pathlines
// (`source`) and it shows that component's colours as a bar from the value at their start to the
// value at their end, ticked at round numbers, titled with what the values measure and their
// unit ("temperature (K)"); numbers too large or small to read share a power of a thousand in the
// title ("pressure (x10^3 Pa)"). It follows its source: a new transfer function, window, volume
// or colouring redraws it, and a source that colours by nothing (lines in one colour, no volume)
// hides it.
//
// It is a script on an entity of its own, which it makes a screen (a screen component, added
// when the entity has none); the bar, ticks and text are element entities below it, made and
// remade by the script. Registered with the engine's property table as "colorLegend"
// (vis::registerVizTypes).
//
// The text is the engine's (text elements), which draw with a font read from a file: the JSON
// font format the engine reads (an MSDF font such as its Roboto, a `.json` beside its atlas images).
// Neither the engine nor viz installs one, so the application gives the file (`fontFile`, or a font
// it has loaded itself through setFont). With no font the bar and its ticks are drawn without
// labels or title.
//
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/math/color.h"
#include "framework/entityId.h"
#include "framework/script/script.h"

#include "../data/colorScale.h"

namespace visutwin::canvas
{
    class Entity;
    class Texture;
    struct FontResource;
}

namespace vis
{
    class ColorLegend : public visutwin::canvas::Script
    {
    public:
        SCRIPT_NAME("colorLegend")

        enum class Corner
        {
            BottomRight = 0,
            TopRight = 1,
            BottomLeft = 2,
            TopLeft = 3
        };

        ColorLegend();
        ~ColorLegend() override;

        /// The entity whose colours it explains: its volumeRender, else its streamlines, else
        /// its pathlines. None (0), or an entity with none of them, draws nothing.
        [[nodiscard]] visutwin::canvas::EntityId source() const { return _source; }
        void setSource(visutwin::canvas::EntityId id) { _source = id; }

        /// Which of a volumeRender's volumes it explains: 0 for the volume itself, 1 to
        /// VolumeRender::kMaxChannels for a channel mixed into it. Other sources have only 0.
        [[nodiscard]] int channel() const { return _channel; }
        void setChannel(int value) { _channel = value < 0 ? 0 : value; }

        /// The title in place of the source's quantity; the unit and the labels' common exponent
        /// still follow it in brackets. Empty for the source's own.
        [[nodiscard]] const std::string& title() const { return _title; }
        void setTitle(std::string value) { _title = std::move(value); }

        /// The font file the text is drawn with (the engine's JSON font format); empty for none. A
        /// file that cannot be read is said once in the log, and the legend goes without text.
        [[nodiscard]] const std::string& fontFile() const { return _fontFile; }
        void setFontFile(std::string path);

        /// A font the application loaded itself, used in place of fontFile; it must outlive the
        /// legend. Null goes back to fontFile.
        void setFont(visutwin::canvas::FontResource* font);

        [[nodiscard]] int fontSize() const { return _fontSize; }
        void setFontSize(int value);

        /// About how many ticks; they fall on round numbers, so there may be one more or fewer.
        [[nodiscard]] int tickCount() const { return _tickCount; }
        void setTickCount(int value);

        [[nodiscard]] Corner corner() const { return _corner; }
        void setCorner(Corner value) { _corner = value; }

        /// The bar's size and its distance from the screen's edges, in the screen's pixels.
        [[nodiscard]] float barWidth() const { return _barWidth; }
        void setBarWidth(float value);
        [[nodiscard]] float barLength() const { return _barLength; }
        void setBarLength(float value);
        [[nodiscard]] float margin() const { return _margin; }
        void setMargin(float value);

        /// The colour of the text and the tick marks.
        [[nodiscard]] visutwin::canvas::Color textColor() const { return _textColor; }
        void setTextColor(const visutwin::canvas::Color& value) { _textColor = value; }

        // ── What it shows ──────────────────────────────────────────────

        /// Whether a legend is drawn now (the source colours by a value).
        [[nodiscard]] bool shown() const { return _shown; }
        /// The values at the bar's two ends.
        [[nodiscard]] float rangeMin() const { return _rangeMin; }
        [[nodiscard]] float rangeMax() const { return _rangeMax; }
        /// The title as drawn ("pressure (x10^3 Pa)"); it is worked out with or without a font.
        [[nodiscard]] const std::string& caption() const { return _caption; }
        /// The ticks' labels, from the bar's start, joined by spaces ("0 50 100").
        [[nodiscard]] const std::string& tickLabels() const { return _tickLabels; }
        /// How many ticks the bar has, and whether their labels and the title are drawn (a font
        /// is there).
        [[nodiscard]] int ticks() const { return _ticks; }
        [[nodiscard]] bool hasText() const { return _hasText; }
        [[nodiscard]] uint64_t buildCount() const { return _buildCount; }

        [[nodiscard]] bool ownsScreenComponent() const { return _ownsScreen; }

        /// Redraws now when something changed; update() calls it every frame.
        void refresh();
        /// Takes away what it drew (the elements below its entity). The legend's removal calls
        /// it; the entity's own destruction takes them with it.
        void clear();

        void initialize() override;
        void update(float dt) override;

    private:
        [[nodiscard]] ColorScale sourceScale() const;
        [[nodiscard]] visutwin::canvas::FontResource* font();
        void build(const ColorScale& scale);

        visutwin::canvas::EntityId _source{};
        int _channel = 0;
        std::string _title;
        std::string _fontFile;
        int _fontSize = 13;
        int _tickCount = 5;
        Corner _corner = Corner::BottomRight;
        float _barWidth = 18.0f;
        float _barLength = 220.0f;
        float _margin = 20.0f;
        visutwin::canvas::Color _textColor{1.0f, 1.0f, 1.0f, 1.0f};

        visutwin::canvas::FontResource* _givenFont = nullptr;
        std::unique_ptr<visutwin::canvas::FontResource> _loadedFont;
        std::string _loadedFontFile;        // what _loadedFont was read from, or was tried from
        std::shared_ptr<visutwin::canvas::Texture> _barTexture;
        visutwin::canvas::EntityId _group{};   // the element everything drawn is below

        uint64_t _builtKey = 0;
        bool _hasBuilt = false;
        bool _shown = false;
        bool _hasText = false;
        bool _ownsScreen = false;
        float _rangeMin = 0.0f;
        float _rangeMax = 0.0f;
        std::string _caption;
        std::string _tickLabels;
        int _ticks = 0;
        uint64_t _buildCount = 0;
    };
}
