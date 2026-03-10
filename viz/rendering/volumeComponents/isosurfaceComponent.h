//
// Isosurface extraction component for volume ray-casting.
//
// First-hit isosurface rendering via zero-crossing detection between adjacent
// samples.  When a crossing is found, binary refinement narrows the position
// to sub-voxel accuracy, a gradient normal is computed, and (if
// VOL_GRADIENT_LIGHTING is enabled) Blinn-Phong lighting is applied.
//
// Component uniforms (buffer(6)):
//   isovalue (float) — the scalar threshold for surface detection
//

#pragma once

#include "../shaderComponent.h"

namespace vis
{
    class IsosurfaceComponent final : public ShaderComponent
    {
    public:
        [[nodiscard]] std::string identifier() const override
        {
            return "Isosurface";
        }

        [[nodiscard]] std::vector<ComponentUniformField> uniformFields() const override
        {
            return {
                {"isovalue", "float", 4, 4}
            };
        }

        [[nodiscard]] std::string segmentCode(ShaderSegment segment) const override
        {
            switch (segment) {
                case ShaderSegment::Setup:
                    return R"(    float4 isoResult = float4(0.0);
    float prevScalar = -1.0;
)";

                case ShaderSegment::Loop:
                    return R"(        // Isosurface zero-crossing detection
        if (prevScalar >= 0.0) {
            bool crossing = (prevScalar < comp.isovalue && scalar >= comp.isovalue) ||
                            (prevScalar >= comp.isovalue && scalar < comp.isovalue);
            if (crossing) {
                // Binary refinement for sub-voxel accuracy (5 iterations)
                float tLow = t - u.stepSize;
                float tHigh = t;
                float3 refinedUvw = uvw;
                for (int r = 0; r < 5; ++r) {
                    float tMid = 0.5 * (tLow + tHigh);
                    float3 midPos = localOrigin + localDir * tMid;
                    float3 midUvw = (midPos - u.volumeMin) / volumeExtent;
                    float midScalar = volumeTexture.sample(linearSampler, midUvw).r;
                    if ((prevScalar < comp.isovalue) == (midScalar < comp.isovalue)) {
                        tLow = tMid;
                    } else {
                        tHigh = tMid;
                        refinedUvw = midUvw;
                    }
                }

                // Default isosurface color (gray)
                float3 isoColor = float3(0.8);

#if VOL_GRADIENT_LIGHTING
                // Compute gradient normal at the refined position
                float3 normal = computeGradient(volumeTexture, linearSampler, refinedUvw, texelSize);
                float3 lit = blinnPhong(normal, viewDir, u.lightDir, u.lightColor,
                                        u.ambient, u.specularPower, u.specularIntensity);
                isoColor *= lit;
#endif

                isoResult = float4(isoColor, 1.0);
                break;  // first-hit: stop marching
            }
        }
        prevScalar = scalar;
)";

                case ShaderSegment::Post:
                    return R"(    result = isoResult;
)";
            }
            return {};
        }
    };

}  // namespace vis
