//
// Maximum Intensity Projection (MIP) component for volume ray-casting.
//
// Simplest rendering mode — tracks the maximum scalar value along each ray
// and outputs it as a grayscale color.  No transfer function, no lighting,
// no extra textures or uniforms required.
//

#pragma once

#include "../shaderComponent.h"

namespace vis
{
    class MaxIntensityProjectionComponent final : public ShaderComponent
    {
    public:
        [[nodiscard]] std::string identifier() const override
        {
            return "MIP";
        }

        [[nodiscard]] std::string segmentCode(ShaderSegment segment) const override
        {
            switch (segment) {
                case ShaderSegment::Setup:
                    return R"(    float maxVal = 0.0;
)";

                case ShaderSegment::Loop:
                    return R"(        maxVal = max(maxVal, scalar);
)";

                case ShaderSegment::Post:
                    return R"(    result = float4(float3(maxVal), maxVal > 0.001 ? 1.0 : 0.0);
)";
            }
            return {};
        }
    };

}  // namespace vis
