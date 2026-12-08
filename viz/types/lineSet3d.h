// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// 3D integral lines (streamlines, pathlines) and per-vertex scalar channels.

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
        /// Why each direction's trace ended (NotTraced if not run). A backward-only line runs from
        /// its seed, so endBackward then describes its last vertex.
        LineEnd endBackward = LineEnd::NotTraced;
        LineEnd endForward = LineEnd::NotTraced;

        [[nodiscard]] bool empty() const { return vertices.empty(); }
        [[nodiscard]] size_t size() const { return vertices.size(); }
    };

    /// A named per-vertex scalar over all lines in order (see LineSet3D::firstVertexOf), for data
    /// beyond LineVertex3D's tracer values (see lineScalars.h).
    struct LineChannel
    {
        std::string name;
        std::string unit;            ///< May be empty.
        std::vector<float> values;
        float min = 0.0f;            ///< Range of finite values; both 0 when none.
        float max = 0.0f;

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
        /// Valid only for the lines they were made for: clear() and add() drop them, as must any
        /// other change to `lines` (see channelsFit).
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

        [[nodiscard]] const LineChannel* channel(const std::string_view name) const
        {
            for (const auto& c : channels) {
                if (c.name == name) return &c;
            }
            return nullptr;
        }

        /// Adds or replaces by name and computes its range; false if the size is not one per vertex.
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
