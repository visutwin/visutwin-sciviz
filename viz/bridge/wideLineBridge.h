// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// LineSet3D as engine wide lines: flat strips with per-point colour and width, the whole set in one
// instanced draw. The cheap alternative to the tube bridge; pixel widths keep thin lines visible.
//
//   vis::WideLineSet lines(engine.get(), graphicsDevice);
//   lines.setScreenSize(windowWidth, windowHeight);
//   lines.build(traced, {.minWidth = 1.5f, .maxWidth = 5.0f});
//   lines.update();   // every frame

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "../data/lineColorRamps.h"
#include "../types/lineScalars.h"
#include "../types/lineSet3d.h"

#include "core/math/color.h"
#include "framework/entity.h"
#include "scene/graphics/wideLine.h"
#include "scene/graphics/wideLineRenderer.h"

namespace visutwin::canvas
{
    class Engine;
    class GraphicsDevice;
}

namespace vis
{
    /// Maps a normalised scalar in [0, 1] to a colour.
    using LineColorMap = std::function<visutwin::canvas::Color(float)>;

    /// Ready-made colour ramps over a normalised scalar.
    namespace lineColorMaps
    {
        inline visutwin::canvas::Color lerp(const visutwin::canvas::Color& a,
                                            const visutwin::canvas::Color& b,
                                            const float t)
        {
            return visutwin::canvas::Color(a.r + (b.r - a.r) * t,
                                           a.g + (b.g - a.g) * t,
                                           a.b + (b.b - a.b) * t,
                                           1.0f);
        }

        /// Teal to orange through a desaturated midpoint (diverging).
        inline LineColorMap tealOrange()
        {
            return [](const float t) {
                const visutwin::canvas::Color low(0.05f, 0.62f, 0.63f, 1.0f);
                const visutwin::canvas::Color mid(0.82f, 0.80f, 0.74f, 1.0f);
                const visutwin::canvas::Color high(0.96f, 0.48f, 0.11f, 1.0f);
                return t < 0.5f ? lerp(low, mid, t * 2.0f) : lerp(mid, high, (t - 0.5f) * 2.0f);
            };
        }

        /// Blue-white-red cool-warm diverging ramp.
        inline LineColorMap coolWarm()
        {
            return [](const float t) {
                const visutwin::canvas::Color low(0.23f, 0.30f, 0.75f, 1.0f);
                const visutwin::canvas::Color mid(0.87f, 0.87f, 0.87f, 1.0f);
                const visutwin::canvas::Color high(0.71f, 0.02f, 0.15f, 1.0f);
                return t < 0.5f ? lerp(low, mid, t * 2.0f) : lerp(mid, high, (t - 0.5f) * 2.0f);
            };
        }

        /// Vortex rotation rate, blue to amber; same stops as the tubes so both representations agree.
        inline LineColorMap vortexRate()
        {
            return [](const float t) {
                static const TransferFunction1D ramp = colorRamps::vortexRate();
                const Vec4f c = ramp.sample(t);
                return visutwin::canvas::Color(c[0], c[1], c[2], 1.0f);
            };
        }

        /// Axial escape: teal arriving, orange leaving along the axis; same stops as the tubes.
        inline LineColorMap axialEscape()
        {
            return [](const float t) {
                static const TransferFunction1D ramp = colorRamps::axialEscape();
                const Vec4f c = ramp.sample(t);
                return visutwin::canvas::Color(c[0], c[1], c[2], 1.0f);
            };
        }

        /// Dark blue to yellow via green, the tube bridge's sequential speed ramp.
        inline LineColorMap speedRamp()
        {
            return [](const float t) {
                const visutwin::canvas::Color stops[4] = {
                    visutwin::canvas::Color(0.10f, 0.12f, 0.42f, 1.0f),
                    visutwin::canvas::Color(0.09f, 0.55f, 0.62f, 1.0f),
                    visutwin::canvas::Color(0.38f, 0.78f, 0.35f, 1.0f),
                    visutwin::canvas::Color(0.99f, 0.90f, 0.24f, 1.0f),
                };
                const float scaled = std::clamp(t, 0.0f, 1.0f) * 3.0f;
                const int index = std::min(static_cast<int>(scaled), 2);
                return lerp(stops[index], stops[index + 1], scaled - static_cast<float>(index));
            };
        }
    }

    struct WideLineStyle
    {
        /// Width at the low and high end of the scalar range; pixels by default, or world units.
        float minWidth = 1.5f;
        float maxWidth = 5.0f;
        visutwin::canvas::LineWidthUnits widthUnits = visutwin::canvas::LineWidthUnits::Pixels;

        visutwin::canvas::LineCap cap = visutwin::canvas::LineCap::Round;
        visutwin::canvas::LineJoin join = visutwin::canvas::LineJoin::Round;

        /// Dash and gap in world units; both zero draws solid.
        float dashLength = 0.0f;
        float gapLength = 0.0f;

        /// Scalar range: explicit bounds, log ramp, and tail trimming when taken from the set.
        ScalarRangeParams range{};

        /// Keep every Nth point; each dropped point saves a segment instance.
        int pointStride = 1;

        /// Drop lines shorter than this after striding (a WideLine needs at least 2 points).
        size_t minPointCount = 2;

        /// Placement (scale then translation) applied to every point: the shader ignores the entity
        /// transform, so this must match any scaled tube mesh it should overlay.
        float scale = 1.0f;
        Vec3f translation{0.0f, 0.0f, 0.0f};

        /// Defaults to lineColorMaps::speedRamp() and lineScalars::speed().
        LineColorMap colorMap{};
        LineScalarFn scalar{};
    };

    /// Owns the WideLine storage for one LineSet3D and its renderer. The renderer attaches to the
    /// engine root on construction and detaches on destruction: keep this alive while visible.
    class WideLineSet
    {
    public:
        WideLineSet(visutwin::canvas::Engine* engine,
                    std::shared_ptr<visutwin::canvas::GraphicsDevice> device)
            : _renderer(std::make_unique<visutwin::canvas::WideLineRenderer>(engine, std::move(device)))
        {
        }

        /// Pixel widths need the render target size; re-send on resize.
        void setScreenSize(const float width, const float height)
        {
            _renderer->setScreenSize(width, height);
        }

        /// Replaces every line with `set`; returns the number surviving the stride and length filters.
        size_t build(const LineSet3D& set, const WideLineStyle& style = {})
        {
            clear();

            const LineColorMap colorMap = style.colorMap ? style.colorMap : lineColorMaps::speedRamp();
            const LineScalarFn scalar = style.scalar ? style.scalar : lineScalars::speed();
            const int stride = std::max(style.pointStride, 1);
            const ScalarMapping mapping = resolveScalarMapping(set, scalar, style.range, stride);

            _renderer->setWidthUnits(style.widthUnits);

            for (const auto& polyline : set.lines) {
                auto line = std::make_unique<visutwin::canvas::WideLine>();
                if (!fill(*line, polyline, style, colorMap, scalar, stride, mapping)) {
                    continue;
                }
                _renderer->add(line.get());
                _lines.push_back(std::move(line));
            }

            _renderer->update();
            return _lines.size();
        }

        /// Uploads anything that changed; cheap, meant to be called every frame.
        void update() { _renderer->update(); }

        void clear()
        {
            for (const auto& line : _lines) {
                _renderer->remove(line.get());
            }
            _lines.clear();
        }

        /// Shows or hides every line, keeping the uploaded instance data.
        void setVisible(const bool visible) const
        {
            if (auto* entity = _renderer->entity()) {
                entity->setEnabled(visible);
            }
        }

        [[nodiscard]] size_t lineCount() const { return _lines.size(); }

        /// Direct access for what the style does not cover, e.g. closing or retiring one line.
        [[nodiscard]] visutwin::canvas::WideLineRenderer* renderer() const { return _renderer.get(); }
        [[nodiscard]] const std::vector<std::unique_ptr<visutwin::canvas::WideLine>>& lines() const
        {
            return _lines;
        }

    private:
        /// Fills one WideLine, returning false when too few points survive.
        static bool fill(visutwin::canvas::WideLine& line,
                         const Polyline3D& polyline,
                         const WideLineStyle& style,
                         const LineColorMap& colorMap,
                         const LineScalarFn& scalar,
                         const int stride,
                         const ScalarMapping& mapping)
        {
            const size_t step = static_cast<size_t>(stride);
            const size_t kept = polyline.size() == 0 ? 0 : (polyline.size() - 1) / step + 1;
            if (kept < std::max(style.minPointCount, static_cast<size_t>(2))) {
                return false;
            }

            std::vector<float> positions;
            std::vector<float> colors;
            std::vector<float> widths;
            positions.reserve(kept * 3);
            colors.reserve(kept * 3);
            widths.reserve(kept);

            for (size_t i = 0; i < polyline.size(); i += step) {
                const auto& vertex = polyline.vertices[i];
                positions.push_back(vertex.position[0] * style.scale + style.translation[0]);
                positions.push_back(vertex.position[1] * style.scale + style.translation[1]);
                positions.push_back(vertex.position[2] * style.scale + style.translation[2]);

                const float t = mapping.normalize(scalar(polyline, i));
                const auto color = colorMap(t);
                colors.push_back(color.r);
                colors.push_back(color.g);
                colors.push_back(color.b);

                widths.push_back(style.minWidth + (style.maxWidth - style.minWidth) * t);
            }

            line.setPoints(positions, colors, widths);
            line.setCap(style.cap);
            line.setJoin(style.join);
            if (style.dashLength > 0.0f || style.gapLength > 0.0f) {
                line.setDash(style.dashLength, style.gapLength);
            }
            return true;
        }

        // Lines first: the renderer holds raw pointers to them, so it is destroyed before they are.
        std::vector<std::unique_ptr<visutwin::canvas::WideLine>> _lines;
        std::unique_ptr<visutwin::canvas::WideLineRenderer> _renderer;
    };
}
