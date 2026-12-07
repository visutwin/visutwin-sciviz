// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Colour legend for another entity's volumeRender, streamlines or pathlines, drawn as a screen
// overlay with round-number ticks and a "quantity (unit)" title; follows its source and hides
// when the source colours by nothing. Registered as "colorLegend".
//
// Text needs an engine JSON/MSDF font, which neither engine nor viz installs: set fontFile or
// setFont, else bar and ticks are drawn without labels.
//
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/math/color.h"
#include "framework/entityId.h"
#include "framework/script/script.h"

#include "parkable.h"

#include "../data/colorScale.h"

namespace visutwin::canvas
{
    class Entity;
    class Texture;
    struct FontResource;
}

namespace vis
{
    class ColorLegend : public visutwin::canvas::Script, public detail_components::Parkable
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

        /// Entity whose colours are explained (volumeRender, else streamlines, else pathlines);
        /// 0 draws nothing.
        [[nodiscard]] visutwin::canvas::EntityId source() const { return _source; }
        void setSource(visutwin::canvas::EntityId id) { _source = id; }

        /// volumeRender only: 0 for the volume, 1..VolumeRender::kMaxChannels for a mixed channel.
        [[nodiscard]] int channel() const { return _channel; }
        void setChannel(int value) { _channel = value < 0 ? 0 : value; }

        /// Overrides the source's quantity; unit and common exponent are still appended. Empty for default.
        [[nodiscard]] const std::string& title() const { return _title; }
        void setTitle(std::string value) { _title = std::move(value); }

        /// Engine JSON font; empty for none. An unreadable file is logged once and text is skipped.
        [[nodiscard]] const std::string& fontFile() const { return _fontFile; }
        void setFontFile(std::string path);

        /// Overrides fontFile; must outlive the legend. Null reverts to fontFile.
        void setFont(visutwin::canvas::FontResource* font);

        [[nodiscard]] int fontSize() const { return _fontSize; }
        void setFontSize(int value);

        /// Approximate; ticks fall on round numbers.
        [[nodiscard]] int tickCount() const { return _tickCount; }
        void setTickCount(int value);

        [[nodiscard]] Corner corner() const { return _corner; }
        void setCorner(Corner value) { _corner = value; }

        /// In screen pixels.
        [[nodiscard]] float barWidth() const { return _barWidth; }
        void setBarWidth(float value);
        [[nodiscard]] float barLength() const { return _barLength; }
        void setBarLength(float value);
        [[nodiscard]] float margin() const { return _margin; }
        void setMargin(float value);

        /// Text and tick colour.
        [[nodiscard]] visutwin::canvas::Color textColor() const { return _textColor; }
        void setTextColor(const visutwin::canvas::Color& value) { _textColor = value; }

        /// False when the source colours by nothing.
        [[nodiscard]] bool shown() const { return _shown; }
        [[nodiscard]] float rangeMin() const { return _rangeMin; }
        [[nodiscard]] float rangeMax() const { return _rangeMax; }
        /// E.g. "pressure (x10^3 Pa)"; computed even without a font.
        [[nodiscard]] const std::string& caption() const { return _caption; }
        /// Space-separated, from the bar's start ("0 50 100").
        [[nodiscard]] const std::string& tickLabels() const { return _tickLabels; }
        [[nodiscard]] int ticks() const { return _ticks; }
        [[nodiscard]] bool hasText() const { return _hasText; }
        [[nodiscard]] uint64_t buildCount() const { return _buildCount; }

        [[nodiscard]] bool ownsScreenComponent() const { return _ownsScreen; }

        /// Redraws if needed; update() already calls it every frame.
        void refresh();
        /// Removes the drawn elements; called when the legend is removed.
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
        std::string _loadedFontFile;
        std::shared_ptr<visutwin::canvas::Texture> _barTexture;
        visutwin::canvas::EntityId _group{};   // parent of all drawn elements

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
