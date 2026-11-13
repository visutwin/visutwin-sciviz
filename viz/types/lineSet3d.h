//
// 3D stream line / integral line data structures.
// Direct 3D extension of lineSet2d.h.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "lineEnd.h"
#include "vectorTypes.h"

namespace vis
{
    struct LineVertex3D
    {
        Vec3f position{0.0f, 0.0f, 0.0f};
        Vec3f velocity{0.0f, 0.0f, 0.0f};
        float speed = 0.0f;
        float time = 0.0f;
    };

    struct Polyline3D
    {
        std::vector<LineVertex3D> vertices{};
        size_t seedIndex = 0;
        /// Where the seed is among the vertices: 0 for a line traced one way, the join for one
        /// traced both ways.
        size_t seedVertex = 0;
        /// Why the line ends at its first vertex (the backward trace) and at its last (the
        /// forward one); NotTraced for a way that was not gone. A line traced backward alone
        /// runs from its seed, so there it is the last vertex endBackward speaks of.
        LineEnd endBackward = LineEnd::NotTraced;
        LineEnd endForward = LineEnd::NotTraced;

        [[nodiscard]] bool empty() const { return vertices.empty(); }
        [[nodiscard]] size_t size() const { return vertices.size(); }
    };

    /// A named scalar along the lines of a set: one value for every vertex, the lines one after
    /// another in the set's order (LineSet3D::firstVertexOf says where each begins). What the
    /// tracer records per vertex (velocity, speed, time) stays in LineVertex3D; a channel is for
    /// anything else: a second field sampled along the lines (temperature along streamlines),
    /// or a scalar worked out from them (lineScalars.h: computeChannel, sampleChannel).
    struct LineChannel
    {
        std::string name;
        std::string unit;            ///< May be empty.
        std::vector<float> values;
        float min = 0.0f;            ///< The finite values' range; both 0 when there is none.
        float max = 0.0f;

        /// Sets min and max from the values.
        void updateRange()
        {
            bool any = false;
            for (const float v : values) {
                if (!std::isfinite(v)) continue;
                min = any ? std::min(min, v) : v;
                max = any ? std::max(max, v) : v;
                any = true;
            }
            if (!any) min = max = 0.0f;
        }
    };

    struct LineSet3D
    {
        std::vector<Polyline3D> lines{};
        /// Scalars along the lines, by name. They describe the lines as they were when the
        /// channel was made: clear() and add() drop them, and so must whatever else changes
        /// `lines` (channelsFit says whether they still match).
        std::vector<LineChannel> channels{};
        uint64_t version = 0;

        void clear()
        {
            lines.clear();
            channels.clear();
            ++version;
        }

        void add(Polyline3D line)
        {
            lines.push_back(std::move(line));
            channels.clear();
            ++version;
        }

        /// The channel of that name, or null.
        [[nodiscard]] const LineChannel* channel(const std::string_view name) const
        {
            for (const auto& c : channels) {
                if (c.name == name) return &c;
            }
            return nullptr;
        }

        /// Adds a channel, or replaces the one of its name; its range is worked out here. False
        /// (and nothing changed) when it does not hold one value per vertex.
        bool setChannel(LineChannel channel)
        {
            if (channel.values.size() != totalVertexCount()) return false;
            channel.updateRange();
            for (auto& c : channels) {
                if (c.name == channel.name) {
                    c = std::move(channel);
                    ++version;
                    return true;
                }
            }
            channels.push_back(std::move(channel));
            ++version;
            return true;
        }

        /// Whether every channel still holds one value per vertex.
        [[nodiscard]] bool channelsFit() const
        {
            const size_t total = totalVertexCount();
            return std::all_of(channels.begin(), channels.end(),
                [total](const LineChannel& c) { return c.values.size() == total; });
        }

        /// Where line `index`'s values begin in a channel.
        [[nodiscard]] size_t firstVertexOf(const size_t index) const
        {
            size_t first = 0;
            for (size_t i = 0; i < index && i < lines.size(); ++i) {
                first += lines[i].vertices.size();
            }
            return first;
        }

        [[nodiscard]] size_t totalVertexCount() const
        {
            size_t total = 0;
            for (const auto& line : lines) {
                total += line.vertices.size();
            }
            return total;
        }

        [[nodiscard]] float maxSpeed() const
        {
            float maxValue = 0.0f;
            for (const auto& line : lines) {
                for (const auto& vertex : line.vertices) {
                    maxValue = std::max(maxValue, vertex.speed);
                }
            }
            return maxValue;
        }

        [[nodiscard]] bool empty() const { return lines.empty(); }
        [[nodiscard]] size_t size() const { return lines.size(); }
    };
}
