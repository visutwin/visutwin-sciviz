// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "vectorTypes.h"

namespace vis
{
    struct VectorField2D
    {
        Vec2i dims{0, 0};
        Domain2D domain{};
        std::vector<Vec2f> values{};
        uint64_t version = 0;

        [[nodiscard]] bool valid() const
        {
            return dims[0] > 0 && dims[1] > 0 &&
                   values.size() == static_cast<size_t>(dims[0]) * static_cast<size_t>(dims[1]);
        }

        [[nodiscard]] size_t size() const { return values.size(); }

        void resize(const Vec2i newDims)
        {
            dims = newDims;
            const auto w = std::max(0, dims[0]);
            const auto h = std::max(0, dims[1]);
            values.assign(static_cast<size_t>(w) * static_cast<size_t>(h), Vec2f{0.0f, 0.0f});
            ++version;
        }

        [[nodiscard]] bool inBounds(const int x, const int y) const
        {
            return x >= 0 && y >= 0 && x < dims[0] && y < dims[1];
        }

        [[nodiscard]] size_t index(const int x, const int y) const
        {
            return static_cast<size_t>(y) * static_cast<size_t>(dims[0]) + static_cast<size_t>(x);
        }

        [[nodiscard]] const Vec2f& at(const int x, const int y) const
        {
            return values[index(x, y)];
        }

        [[nodiscard]] Vec2f& at(const int x, const int y)
        {
            return values[index(x, y)];
        }

        [[nodiscard]] Vec2f sampleNearest(const Vec2f worldPos) const
        {
            // A NaN coordinate survives the clamp, and casting it is UB.
            if (!valid() || std::isnan(worldPos[0]) || std::isnan(worldPos[1])) {
                return {0.0f, 0.0f};
            }

            const float u = toUnitX(worldPos[0]);
            const float v = toUnitY(worldPos[1]);
            const int x = static_cast<int>(std::round(u * static_cast<float>(dims[0] - 1)));
            const int y = static_cast<int>(std::round(v * static_cast<float>(dims[1] - 1)));
            return at(std::clamp(x, 0, dims[0] - 1), std::clamp(y, 0, dims[1] - 1));
        }

    private:
        [[nodiscard]] float toUnitX(const float worldX) const
        {
            const float span = std::max(domain.width(), 1.0e-20f);
            return std::clamp((worldX - domain.min[0]) / span, 0.0f, 1.0f);
        }

        [[nodiscard]] float toUnitY(const float worldY) const
        {
            const float span = std::max(domain.height(), 1.0e-20f);
            return std::clamp((worldY - domain.min[1]) / span, 0.0f, 1.0f);
        }
    };
}
