//
// 3D seed point collections for integral line tracing.
// Direct 3D extension of seedSet2d.h.
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "vectorTypes.h"

namespace vis
{
    enum class SeedSpace3D
    {
        Data,
        World
    };

    struct SeedSet3D
    {
        std::vector<Vec3f> positions{};
        SeedSpace3D space = SeedSpace3D::World;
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

        void add(const Vec3f& seed)
        {
            positions.push_back(seed);
            ++version;
        }

        [[nodiscard]] bool empty() const { return positions.empty(); }
        [[nodiscard]] size_t size() const { return positions.size(); }
    };
}
