//
// Transfer function compositing component for volume ray-casting.
//
// Default DVR (Direct Volume Rendering) mode.  Samples a 1D transfer function
// texture to map scalar values to RGBA colors, then composites front-to-back
// with premultiplied alpha and early ray termination.
//
// When combined with GradientLightingComponent (VOL_GRADIENT_LIGHTING=1),
// gradient-based Blinn-Phong lighting is applied to non-transparent samples.
//
// Texture requirements:
//   Slot 1: tfTexture (texture2d<float>) — Nx1 RGBA transfer function lookup
//
// Optional depth integration:
//   Slot 2: depthTexture (texture2d<float>) — scene depth for compositing
//

#pragma once

#include "../shaderComponent.h"

namespace vis
{
    class TransferFunctionComponent final : public ShaderComponent
    {
    public:
        /// Whether to include scene depth texture for depth compositing.
        bool useDepthTexture = true;

        [[nodiscard]] std::string identifier() const override
        {
            return "TransferFunction";
        }

        [[nodiscard]] std::string defines() const override
        {
            return "#define VOL_USE_TF 1\n";
        }

        [[nodiscard]] std::vector<ComponentTextureSlot> textureSlots() const override
        {
            std::vector<ComponentTextureSlot> slots;
            slots.push_back({"tfTexture", "texture2d<float>", 1});
            if (useDepthTexture) {
                slots.push_back({"depthTexture", "texture2d<float>", 2});
            }
            return slots;
        }

        [[nodiscard]] std::string segmentCode(ShaderSegment segment) const override
        {
            switch (segment) {
                case ShaderSegment::Setup:
                    return R"(    float4 accum = float4(0.0);  // accumulated color (premultiplied alpha)
)";

                case ShaderSegment::Loop:
                    return R"(        // Transfer function lookup
        float4 tfColor = tfTexture.sample(linearSampler, float2(scalar, 0.5));

        // Opacity correction for step size (Beer-Lambert approximation)
        tfColor.a *= u.densityScale * u.stepSize * 200.0;
        tfColor.a = clamp(tfColor.a, 0.0, 1.0);

        // Skip transparent samples
        if (tfColor.a > 0.001) {
#if VOL_GRADIENT_LIGHTING
            // Gradient-based lighting
            float3 gradient = computeGradient(volumeTexture, linearSampler, uvw, texelSize);
            float gradMag = length(float3(
                volumeTexture.sample(linearSampler, uvw + float3(texelSize.x, 0, 0)).r -
                volumeTexture.sample(linearSampler, uvw - float3(texelSize.x, 0, 0)).r,
                volumeTexture.sample(linearSampler, uvw + float3(0, texelSize.y, 0)).r -
                volumeTexture.sample(linearSampler, uvw - float3(0, texelSize.y, 0)).r,
                volumeTexture.sample(linearSampler, uvw + float3(0, 0, texelSize.z)).r -
                volumeTexture.sample(linearSampler, uvw - float3(0, 0, texelSize.z)).r
            ));

            // Only apply lighting where there is a meaningful gradient
            float3 lit;
            if (gradMag > 0.01) {
                lit = blinnPhong(gradient, viewDir, u.lightDir, u.lightColor,
                                 u.ambient, u.specularPower, u.specularIntensity);
            } else {
                lit = u.lightColor * (u.ambient + 0.3);  // ambient-only for flat regions
            }
            tfColor.rgb *= lit;
#endif

            // Front-to-back premultiplied alpha compositing
            accum.rgb += (1.0 - accum.a) * tfColor.rgb * tfColor.a;
            accum.a   += (1.0 - accum.a) * tfColor.a;

            // Early ray termination
            if (accum.a >= u.opacityThreshold) {
                break;
            }
        }
)";

                case ShaderSegment::Post:
                    return R"(    // Output premultiplied alpha
    result = accum;
)";
            }
            return {};
        }
    };

}  // namespace vis
