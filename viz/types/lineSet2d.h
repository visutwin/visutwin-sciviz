#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "vectorTypes.h"

namespace vis
{
    struct LineVertex2D
    {
        Vec2f position{0.0f, 0.0f};
        Vec2f velocity{0.0f, 0.0f};
        float speed = 0.0f;
        float time = 0.0f;
    };

    struct Polyline2D
    {
        std::vector<LineVertex2D> vertices{};
        size_t seedIndex = 0;

        [[nodiscard]] bool empty() const { return vertices.empty(); }
        [[nodiscard]] size_t size() const { return vertices.size(); }
    };

    struct LineSet2D
    {
        std::vector<Polyline2D> lines{};
        uint64_t version = 0;

        void clear()
        {
            lines.clear();
            ++version;
        }

        void add(Polyline2D line)
        {
            lines.push_back(std::move(line));
            ++version;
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
