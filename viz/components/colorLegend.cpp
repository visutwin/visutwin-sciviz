// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
#include "colorLegend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <string_view>
#include <utility>

#include "core/math/vector2.h"
#include "core/math/vector4.h"
#include "framework/components/componentSystem.h"
#include "framework/components/element/elementComponent.h"
#include "framework/components/screen/screenComponent.h"
#include "framework/components/script/scriptComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "framework/handlers/fontResource.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/texture.h"
#include "spdlog/spdlog.h"

#include "../data/axisTicks.h"
#include "glyphs.h"
#include "hyperstreamlines.h"
#include "pathlines.h"
#include "slice.h"
#include "unstructuredGrid.h"
#include "streamlines.h"
#include "volumeRender.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        constexpr int kBarTexels = 256;
        constexpr float kTickLength = 5.0f;
        constexpr float kLabelGap = 4.0f;

        template <class S>
        S* scriptOf(Entity& entity)
        {
            auto* scripts = entity.script();
            return scripts ? dynamic_cast<S*>(scripts->get(S::scriptName())) : nullptr;
        }

        /// FNV-1a over whatever decides what is drawn.
        struct Hash
        {
            uint64_t value = 1469598103934665603ull;

            void bytes(const void* data, const size_t size)
            {
                const auto* p = static_cast<const unsigned char*>(data);
                for (size_t i = 0; i < size; ++i) {
                    value = (value ^ p[i]) * 1099511628211ull;
                }
            }
            template <class T>
            void add(const T& v) { bytes(&v, sizeof(v)); }
            void add(const std::string& s)
            {
                add(s.size());
                bytes(s.data(), s.size());
            }
        };

        ElementComponent* addElement(Engine* engine, Entity* parent, const char* name, const ElementDesc& desc)
        {
            auto* entity = new Entity();
            entity->setEngine(engine);
            entity->setName(name);
            auto* element = static_cast<ElementComponent*>(entity->addComponent<ElementComponent>());
            if (!element) {
                delete entity;
                return nullptr;
            }
            element->setup(desc);
            parent->addChild(entity);
            return element;
        }
    }

    ColorLegend::ColorLegend() = default;
    ColorLegend::~ColorLegend() = default;

    void ColorLegend::setFontFile(std::string path) { _fontFile = std::move(path); }
    void ColorLegend::setFont(FontResource* font) { _givenFont = font; }
    void ColorLegend::setFontSize(const int value) { _fontSize = std::clamp(value, 4, 200); }
    void ColorLegend::setTickCount(const int value) { _tickCount = std::clamp(value, 2, 50); }
    void ColorLegend::setBarWidth(const float value) { _barWidth = std::clamp(value, 1.0f, 2000.0f); }
    void ColorLegend::setBarLength(const float value) { _barLength = std::clamp(value, 8.0f, 8000.0f); }
    void ColorLegend::setMargin(const float value) { _margin = std::clamp(value, 0.0f, 8000.0f); }

    void ColorLegend::initialize() { refresh(); }
    void ColorLegend::update(float /*dt*/) { refresh(); }

    ColorScale ColorLegend::sourceScale() const
    {
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        Entity* source = engine && _source ? engine->entityById(_source) : nullptr;
        if (!source) {
            return {};
        }
        if (const auto* render = scriptOf<VolumeRender>(*source)) {
            return render->channelColorScale(_channel);
        }
        if (const auto* lines = scriptOf<Streamlines>(*source)) {
            return lines->colorScale();
        }
        if (const auto* paths = scriptOf<Pathlines>(*source)) {
            return paths->colorScale();
        }
        if (const auto* hyper = scriptOf<HyperStreamlines>(*source)) {
            return hyper->colorScale();
        }
        if (const auto* slice = scriptOf<Slice>(*source)) {
            return slice->colorScale();
        }
        if (const auto* glyphs = scriptOf<Glyphs>(*source)) {
            return glyphs->colorScale();
        }
        if (const auto* grid = scriptOf<UnstructuredGrid>(*source)) {
            return grid->colorScale();
        }
        return {};
    }

    FontResource* ColorLegend::font()
    {
        if (_givenFont) {
            return _givenFont;
        }
        if (_fontFile != _loadedFontFile) {
            // Read once for each file named, whether or not it could be.
            _loadedFontFile = _fontFile;
            _loadedFont.reset();
            Engine* engine = entity() ? entity()->findEngine() : nullptr;
            if (!_fontFile.empty() && engine && engine->graphicsDevice()) {
                if (auto loaded = loadBitmapFontResource(_fontFile, engine->graphicsDevice()); loaded && *loaded) {
                    _loadedFont.reset(*loaded);
                } else {
                    spdlog::warn("[colorLegend] the font {} could not be read; the legend is drawn without text", _fontFile);
                }
            }
        }
        return _loadedFont.get();
    }

    void ColorLegend::refresh()
    {
        if (!entity() || !entity()->findEngine()) {
            return;
        }
        const ColorScale scale = sourceScale();

        Hash key;
        key.add(scale.valid);
        if (scale.valid) {
            // The colours as they will be drawn, the numbers, the words and the layout.
            for (int i = 0; i < kBarTexels; ++i) {
                key.add(scale.colors.sample(static_cast<float>(i) / static_cast<float>(kBarTexels - 1)));
            }
            key.add(scale.min);
            key.add(scale.max);
            key.add(scale.quantity);
            key.add(scale.unit);
            key.add(_title);
            key.add(_fontFile);
            key.add(_givenFont);
            key.add(_fontSize);
            key.add(_tickCount);
            key.add(_corner);
            key.add(_barWidth);
            key.add(_barLength);
            key.add(_margin);
            key.add(_textColor.r);
            key.add(_textColor.g);
            key.add(_textColor.b);
            key.add(_textColor.a);
        }
        if (_hasBuilt && key.value == _builtKey) {
            return;
        }
        _builtKey = key.value;
        _hasBuilt = true;
        build(scale);
    }

    void ColorLegend::clear()
    {
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        if (Entity* group = engine && _group ? engine->entityById(_group) : nullptr) {
            group->destroy();   // and the elements below it
        }
        _group = {};
        _shown = false;
        _hasText = false;
        _ticks = 0;
        _caption.clear();
        _tickLabels.clear();
        _rangeMin = _rangeMax = 0.0f;
    }

    void ColorLegend::build(const ColorScale& scale)
    {
        ++_buildCount;
        clear();
        if (!scale.valid) {
            return;
        }
        Entity* e = entity();
        Engine* engine = e->findEngine();

        // The numbers and the words, which need nothing of the screen.
        const AxisScale axis = niceTicks(scale.min, scale.max, _tickCount);
        _rangeMin = scale.min;
        _rangeMax = scale.max;
        _ticks = static_cast<int>(axis.ticks.size());
        _caption = axisCaption(_title.empty() ? std::string_view(scale.quantity) : std::string_view(_title), scale.unit,
            axis.exponent);
        for (const auto& tick : axis.ticks) {
            if (!_tickLabels.empty()) _tickLabels += ' ';
            _tickLabels += tick.label;
        }
        _shown = true;

        auto* screen = e->findComponent<ScreenComponent>();
        if (!screen) {
            screen = static_cast<ScreenComponent*>(e->addComponent<ScreenComponent>());
            if (!screen) {
                spdlog::warn("[colorLegend] entity '{}' cannot have a screen component (the engine has no screen "
                             "system); nothing drawn", e->name());
                return;
            }
            _ownsScreen = true;
        }
        screen->setScreenSpace(true);

        // The bar's colours: one texel wide, the scale's start in the last row. Opaque: the
        // legend says which colour a value has, not how much of it shows.
        if (engine->graphicsDevice()) {
            std::vector<uint8_t> texels(static_cast<size_t>(kBarTexels) * 4);
            for (int row = 0; row < kBarTexels; ++row) {
                const float t = 1.0f - static_cast<float>(row) / static_cast<float>(kBarTexels - 1);
                const Vec4f c = scale.colors.sample(t);
                for (int k = 0; k < 3; ++k) {
                    texels[static_cast<size_t>(row) * 4 + k] =
                        static_cast<uint8_t>(std::lround(std::clamp(c[static_cast<size_t>(k)], 0.0f, 1.0f) * 255.0f));
                }
                texels[static_cast<size_t>(row) * 4 + 3] = 255;
            }
            // One texture for the legend's life, written over when the colours change: the
            // elements hold it by address, and a new one at an old one's address would be taken
            // for the old.
            if (!_barTexture) {
                TextureOptions options;
                options.width = 1;
                options.height = kBarTexels;
                options.depth = 1;
                options.format = PixelFormat::PIXELFORMAT_RGBA8;
                options.mipmaps = false;
                options.numLevels = 1;
                options.minFilter = FilterMode::FILTER_LINEAR;
                options.magFilter = FilterMode::FILTER_LINEAR;
                options.name = "ColorLegendBar";
                _barTexture = std::make_shared<Texture>(engine->graphicsDevice().get(), options);
                _barTexture->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
                _barTexture->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            }
            _barTexture->setLevelData(0, texels.data(), texels.size());
            _barTexture->upload();
        }

        FontResource* face = font();
        _hasText = face != nullptr;
        const auto size = static_cast<float>(_fontSize);

        // Everything is below one group element, held in the chosen corner. Its children are
        // placed from its bottom left corner, in the screen's pixels.
        const bool right = _corner == Corner::BottomRight || _corner == Corner::TopRight;
        const bool top = _corner == Corner::TopRight || _corner == Corner::TopLeft;
        const float ax = right ? 1.0f : 0.0f, ay = top ? 1.0f : 0.0f;
        ElementComponent* group = addElement(engine, e, "colorLegend", {.type = ElementType::Group,
            .anchor = Vector4(ax, ay, ax, ay), .pivot = Vector2(ax, ay), .width = _barWidth, .height = _barLength});
        if (!group) {
            spdlog::warn("[colorLegend] entity '{}' cannot have elements (the engine has no element system); "
                         "nothing drawn", e->name());
            return;
        }
        Entity* parent = group->entity();
        _group = parent->id();

        const ElementDesc corner{.type = ElementType::Image, .anchor = Vector4(0.0f, 0.0f, 0.0f, 0.0f),
            .pivot = Vector2(0.0f, 0.0f)};
        const auto text = [&](const std::string& words, const Vector2& pivot, const float x, const float y) {
            ElementComponent* element = addElement(engine, parent, "colorLegendText", {.type = ElementType::Text,
                .anchor = Vector4(0.0f, 0.0f, 0.0f, 0.0f), .pivot = pivot});
            if (!element) {
                return 0.0f;
            }
            element->setFontResource(face);
            element->setFontSize(_fontSize);
            element->setColor(_textColor);
            element->setText(words);
            element->entity()->setLocalPosition(x, y, 0.0f);
            return element->measureLayout().width;
        };

        if (ElementComponent* bar = addElement(engine, parent, "colorLegendBar", corner)) {
            bar->setWidth(_barWidth);
            bar->setHeight(_barLength);
            if (_barTexture) bar->setTexture(_barTexture.get());
        }

        float labelsWidth = 0.0f;
        for (const auto& tick : axis.ticks) {
            const float y = tick.position * _barLength;
            if (ElementComponent* mark = addElement(engine, parent, "colorLegendTick", corner)) {
                mark->setWidth(kTickLength);
                mark->setHeight(1.0f);
                mark->setColor(_textColor);
                mark->entity()->setLocalPosition(_barWidth, y - 0.5f, 0.0f);
            }
            if (face) {
                labelsWidth = std::max(labelsWidth,
                    text(tick.label, Vector2(0.0f, 0.5f), _barWidth + kTickLength + kLabelGap, y));
            }
        }

        float width = _barWidth + kTickLength + (face ? kLabelGap + labelsWidth : 0.0f);
        float height = _barLength;
        if (face && !_caption.empty()) {
            width = std::max(width, text(_caption, Vector2(0.0f, 0.0f), 0.0f, _barLength + 0.5f * size));
            height += 1.7f * size;
        }

        // The group is as large as what is in it, so the corner it is held by is the corner of
        // all of it, a margin in from the screen's.
        group->setWidth(width);
        group->setHeight(height);
        parent->setLocalPosition(right ? -_margin : _margin, top ? -_margin : _margin, 0.0f);
    }
}
