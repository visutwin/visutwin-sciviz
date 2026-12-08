// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "vectorTypes.h"

namespace vis
{
    enum class SeedSpace2D
    {
        Data,
        World
    };

    struct SeedSet2D
    {
        std::vector<Vec2f> positions{};
        SeedSpace2D space = SeedSpace2D::World;
        uint64_t version = 0;

        void clear()
        {
            positions.clear();
            ++version;
        }

        void reserve(const size_t count)
        {
            positions.reserve(count);
        }

        void add(const Vec2f seed)
        {
            positions.push_back(seed);
            ++version;
        }

        [[nodiscard]] bool empty() const { return positions.empty(); }
        [[nodiscard]] size_t size() const { return positions.size(); }
    };
}
