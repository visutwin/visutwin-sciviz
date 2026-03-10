#pragma once

#include <array>
#include <cstdint>

namespace vis
{
    using Vec2f = std::array<float, 2>;
    using Vec3f = std::array<float, 3>;
    using Vec4f = std::array<float, 4>;
    using Vec2i = std::array<int, 2>;
    using Vec3i = std::array<int, 3>;

    struct Domain2D
    {
        Vec2f min{0.0f, 0.0f};
        Vec2f max{1.0f, 1.0f};

        [[nodiscard]] float width() const { return max[0] - min[0]; }
        [[nodiscard]] float height() const { return max[1] - min[1]; }
    };

    struct Domain3D
    {
        Vec3f min{0.0f, 0.0f, 0.0f};
        Vec3f max{1.0f, 1.0f, 1.0f};

        [[nodiscard]] float extentX() const { return max[0] - min[0]; }
        [[nodiscard]] float extentY() const { return max[1] - min[1]; }
        [[nodiscard]] float extentZ() const { return max[2] - min[2]; }

        [[nodiscard]] Vec3f center() const
        {
            return {(min[0] + max[0]) * 0.5f,
                    (min[1] + max[1]) * 0.5f,
                    (min[2] + max[2]) * 0.5f};
        }

        [[nodiscard]] bool contains(const Vec3f& p) const
        {
            return p[0] >= min[0] && p[0] <= max[0] &&
                   p[1] >= min[1] && p[1] <= max[1] &&
                   p[2] >= min[2] && p[2] <= max[2];
        }
    };
}
