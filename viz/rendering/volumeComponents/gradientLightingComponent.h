//
// Gradient lighting component for volume ray-casting.
//
// Additive component that provides central-difference gradient estimation
// and Blinn-Phong lighting helper functions.  Does NOT contribute segment
// code — lighting is activated inside compositing components (TransferFunction,
// Isosurface) via `#if VOL_GRADIENT_LIGHTING` guards.
//
// This component sets the VOL_GRADIENT_LIGHTING define and provides:
//   computeGradient()  — central-difference gradient estimation on 3D texture
//   blinnPhong()       — Blinn-Phong shading on the gradient normal
//

#pragma once

#include "../shaderComponent.h"

namespace vis
{
    class GradientLightingComponent final : public ShaderComponent
    {
    public:
        [[nodiscard]] std::string identifier() const override
        {
            return "GradientLighting";
        }

        [[nodiscard]] std::string defines() const override
        {
            return "#define VOL_GRADIENT_LIGHTING 1\n";
        }

        [[nodiscard]] std::string helperFunctions() const override
        {
            return R"(// Central-difference gradient estimation on the 3D volume texture.
float3 computeGradient(texture3d<float> vol, sampler s, float3 uvw, float3 texelSize)
{
    float dx = vol.sample(s, uvw + float3(texelSize.x, 0, 0)).r
             - vol.sample(s, uvw - float3(texelSize.x, 0, 0)).r;
    float dy = vol.sample(s, uvw + float3(0, texelSize.y, 0)).r
             - vol.sample(s, uvw - float3(0, texelSize.y, 0)).r;
    float dz = vol.sample(s, uvw + float3(0, 0, texelSize.z)).r
             - vol.sample(s, uvw - float3(0, 0, texelSize.z)).r;
    float3 grad = float3(dx, dy, dz);
    float len = length(grad);
    return len > 1e-6 ? grad / len : float3(0.0);
}

// Blinn-Phong lighting on the gradient normal.
float3 blinnPhong(float3 normal, float3 viewDir, float3 lightDir,
                  float3 lightColor, float ambient,
                  float specPower, float specIntensity)
{
    float NdotL = max(dot(normal, lightDir), 0.0);
    float3 halfVec = normalize(lightDir + viewDir);
    float NdotH = max(dot(normal, halfVec), 0.0);
    float spec = pow(NdotH, specPower) * specIntensity;
    return lightColor * (ambient + NdotL + spec);
}
)";
        }

        [[nodiscard]] std::string segmentCode([[maybe_unused]] ShaderSegment segment) const override
        {
            // Lighting is activated via #if VOL_GRADIENT_LIGHTING inside
            // compositing components (TransferFunction, Isosurface), not
            // via segment injection.
            return {};
        }
    };

}  // namespace vis
