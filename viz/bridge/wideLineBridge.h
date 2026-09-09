//
// Bridge: vis::LineSet3D -> VisuTwin Canvas WideLine / WideLineRenderer.
//
// The tube bridge turns each polyline into a swept surface: real geometry, lit by
// the standard material, and the right choice when the line has to read as a solid
// object. This bridge is the flat alternative. Every polyline becomes one WideLine
// with a colour and a width PER POINT, and the whole set is drawn in a single
// instanced call, one instance per segment. A field of a few thousand streamlines
// costs one draw instead of one mesh each, and a screen-space width keeps thin
// lines visible when the camera pulls back.
//
// Usage:
//   vis::WideLineSet lines(engine.get(), graphicsDevice);
//   lines.setScreenSize(windowWidth, windowHeight);
//   lines.build(traced, {.minWidth = 1.5f, .maxWidth = 5.0f});
//   ... every frame:
//   lines.update();
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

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

    /// Picks the scalar that drives colour and width at one point of a polyline.
    /// Taking the whole line rather than the vertex lets a map use neighbouring
    /// points — curvature, or the rotation rate of a swirling field.
    using LineScalarFn = std::function<float(const Polyline3D& line, size_t index)>;

    /// Ready-made colour ramps. Each takes a normalised scalar and returns a colour.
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

        /// Teal for low, orange for high, through a desaturated midpoint. Diverging
        /// ramps read as "slower here, faster there" without implying a zero point.
        inline LineColorMap tealOrange()
        {
            return [](const float t) {
                const visutwin::canvas::Color low(0.05f, 0.62f, 0.63f, 1.0f);
                const visutwin::canvas::Color mid(0.82f, 0.80f, 0.74f, 1.0f);
                const visutwin::canvas::Color high(0.96f, 0.48f, 0.11f, 1.0f);
                return t < 0.5f ? lerp(low, mid, t * 2.0f) : lerp(mid, high, (t - 0.5f) * 2.0f);
            };
        }

        /// Blue through white to red: the standard cool-warm diverging ramp.
        inline LineColorMap coolWarm()
        {
            return [](const float t) {
                const visutwin::canvas::Color low(0.23f, 0.30f, 0.75f, 1.0f);
                const visutwin::canvas::Color mid(0.87f, 0.87f, 0.87f, 1.0f);
                const visutwin::canvas::Color high(0.71f, 0.02f, 0.15f, 1.0f);
                return t < 0.5f ? lerp(low, mid, t * 2.0f) : lerp(mid, high, (t - 0.5f) * 2.0f);
            };
        }

        /// Dark blue to yellow through green, the same sequence the tube bridge uses
        /// for speed. Sequential, so it carries magnitude rather than deviation.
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

    /// Ready-made scalar selectors.
    namespace lineScalars
    {
        /// Speed as recorded by the tracer.
        inline LineScalarFn speed()
        {
            return [](const Polyline3D& line, const size_t index) {
                return line.vertices[index].speed;
            };
        }

        /// Angular rotation rate about `axis` through `origin`: the tangential part
        /// of the velocity divided by the distance from the axis. Two points can
        /// share a speed and still rotate at very different rates, which is what
        /// separates a tight inner core from a slow outer swirl.
        inline LineScalarFn angularRate(const Vec3f& origin = {0.0f, 0.0f, 0.0f},
                                        const Vec3f& axis = {0.0f, 1.0f, 0.0f})
        {
            return [origin, axis](const Polyline3D& line, const size_t index) {
                const auto& vertex = line.vertices[index];

                // Split the offset from the axis into its axial and radial parts.
                const float dx = vertex.position[0] - origin[0];
                const float dy = vertex.position[1] - origin[1];
                const float dz = vertex.position[2] - origin[2];
                const float along = dx * axis[0] + dy * axis[1] + dz * axis[2];
                const float rx = dx - along * axis[0];
                const float ry = dy - along * axis[1];
                const float rz = dz - along * axis[2];
                const float radius = std::sqrt(rx * rx + ry * ry + rz * rz);
                if (radius < 1.0e-6f) {
                    return 0.0f;
                }

                // The azimuthal direction is the axis crossed with the radial one.
                const float ax = axis[1] * rz - axis[2] * ry;
                const float ay = axis[2] * rx - axis[0] * rz;
                const float az = axis[0] * ry - axis[1] * rx;
                const float tangential =
                    (vertex.velocity[0] * ax + vertex.velocity[1] * ay + vertex.velocity[2] * az) / radius;

                return std::abs(tangential) / radius;
            };
        }

        /// Position along the line, from 0 at the first point to 1 at the last.
        /// Useful for fading a trajectory into its own tail.
        inline LineScalarFn arcFraction()
        {
            return [](const Polyline3D& line, const size_t index) {
                return line.size() < 2
                    ? 0.0f
                    : static_cast<float>(index) / static_cast<float>(line.size() - 1);
            };
        }
    }

    /// How a LineSet3D is turned into wide lines.
    struct WideLineStyle
    {
        /// Width at the low and high end of the scalar range. Pixels by default;
        /// world units follow the geometry and shrink with distance.
        float minWidth = 1.5f;
        float maxWidth = 5.0f;
        visutwin::canvas::LineWidthUnits widthUnits = visutwin::canvas::LineWidthUnits::Pixels;

        visutwin::canvas::LineCap cap = visutwin::canvas::LineCap::Round;
        visutwin::canvas::LineJoin join = visutwin::canvas::LineJoin::Round;

        /// Dash and gap in world units along the line. Both zero draws it solid.
        float dashLength = 0.0f;
        float gapLength = 0.0f;

        /// Scalar range mapped onto [0, 1]. Leave them equal to take the range from
        /// the set itself, which is what you want unless several sets must share a
        /// legend.
        float scalarMin = 0.0f;
        float scalarMax = 0.0f;

        /// Spread the ramp over the logarithm of the scalar instead of the scalar.
        /// A quantity concentrated near a singularity — angular rate in a vortex
        /// core, speed near a blowup — covers many decades, and a linear ramp puts
        /// all but a handful of points in the bottom bin. Values at or below zero
        /// are floored at a millionth of the largest, so the ramp keeps six decades.
        bool logScalar = false;

        /// Keep every Nth point. Traced lines are often far denser than the screen
        /// can show, and every dropped point is one fewer segment instance.
        int pointStride = 1;

        /// Drop lines shorter than this after striding. Two points is the minimum a
        /// WideLine accepts.
        size_t minPointCount = 2;

        /// Placement, applied to every point as scale then translation. The wide-line
        /// shader works from world-space points and ignores the renderer entity's
        /// transform, so a set that has to sit where a scaled tube mesh sits must
        /// carry the same placement here.
        float scale = 1.0f;
        Vec3f translation{0.0f, 0.0f, 0.0f};

        /// Defaults to lineColorMaps::speedRamp() and lineScalars::speed().
        LineColorMap colorMap{};
        LineScalarFn scalar{};
    };

    /**
     * Owns the WideLine storage for one LineSet3D plus the renderer that draws it.
     *
     * The renderer attaches its own entity to the engine root on construction and
     * detaches on destruction, so this object is the whole lifetime: keep it alive
     * for as long as the lines should be on screen.
     */
    class WideLineSet
    {
    public:
        WideLineSet(visutwin::canvas::Engine* engine,
                    std::shared_ptr<visutwin::canvas::GraphicsDevice> device)
            : _renderer(std::make_unique<visutwin::canvas::WideLineRenderer>(engine, std::move(device)))
        {
        }

        /// Pixel widths need the render target size, and it has to be re-sent when
        /// the window resizes. World widths ignore it.
        void setScreenSize(const float width, const float height)
        {
            _renderer->setScreenSize(width, height);
        }

        /// Replace every line with the contents of `set`. Returns the number of
        /// lines that survived the stride and length filters.
        size_t build(const LineSet3D& set, const WideLineStyle& style = {})
        {
            clear();

            const LineColorMap colorMap = style.colorMap ? style.colorMap : lineColorMaps::speedRamp();
            const LineScalarFn scalar = style.scalar ? style.scalar : lineScalars::speed();
            const int stride = std::max(style.pointStride, 1);
            const ScalarMapping mapping = resolveMapping(set, style, scalar, stride);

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

        /// Uploads anything that changed. Cheap when nothing did, so calling it
        /// every frame is the intended use.
        void update() { _renderer->update(); }

        void clear()
        {
            for (const auto& line : _lines) {
                _renderer->remove(line.get());
            }
            _lines.clear();
        }

        /// Show or hide every line at once, keeping the uploaded instance data.
        void setVisible(const bool visible) const
        {
            if (auto* entity = _renderer->entity()) {
                entity->setEnabled(visible);
            }
        }

        [[nodiscard]] size_t lineCount() const { return _lines.size(); }

        /// Direct access for anything the style struct does not cover, such as
        /// closing a line or retiring one on its own.
        [[nodiscard]] visutwin::canvas::WideLineRenderer* renderer() const { return _renderer.get(); }
        [[nodiscard]] const std::vector<std::unique_ptr<visutwin::canvas::WideLine>>& lines() const
        {
            return _lines;
        }

    private:
        /// Turns a raw scalar into the [0, 1] the ramps are indexed by.
        struct ScalarMapping
        {
            float low = 0.0f;
            float span = 1.0f;
            bool logarithmic = false;
            float floorValue = 1.0e-12f;

            [[nodiscard]] float transform(const float value) const
            {
                return logarithmic ? std::log10(std::max(value, floorValue)) : value;
            }

            [[nodiscard]] float normalize(const float value) const
            {
                return std::clamp((transform(value) - low) / span, 0.0f, 1.0f);
            }
        };

        /// The range the colour and width ramps are stretched over. An explicit
        /// range in the style is taken as given; otherwise it comes from the set.
        static ScalarMapping resolveMapping(const LineSet3D& set,
                                            const WideLineStyle& style,
                                            const LineScalarFn& scalar,
                                            const int stride)
        {
            ScalarMapping mapping;
            mapping.logarithmic = style.logScalar;

            float low = style.scalarMin;
            float high = style.scalarMax;

            if (high <= low) {
                low = std::numeric_limits<float>::max();
                high = std::numeric_limits<float>::lowest();
                for (const auto& polyline : set.lines) {
                    for (size_t i = 0; i < polyline.size(); i += static_cast<size_t>(stride)) {
                        const float value = scalar(polyline, i);
                        low = std::min(low, value);
                        high = std::max(high, value);
                    }
                }
            }

            // Six decades below the top is enough to show structure without the
            // ramp being dominated by whatever the smallest sample happened to be.
            if (mapping.logarithmic) {
                mapping.floorValue = std::max(high, 1.0e-30f) * 1.0e-6f;
                low = std::max(low, mapping.floorValue);
            }

            mapping.low = mapping.transform(low);
            mapping.span = std::max(mapping.transform(std::max(high, low)) - mapping.low, 1.0e-6f);
            return mapping;
        }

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

        std::unique_ptr<visutwin::canvas::WideLineRenderer> _renderer;
        std::vector<std::unique_ptr<visutwin::canvas::WideLine>> _lines;
    };
}
