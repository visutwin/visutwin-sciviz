// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// CPU image-space Line Integral Convolution: noise convolved along streamlines of a 2D velocity
// image (the GPU path is MetalLICPass). Supports animated LIC and contrast stretching.
// After Cabral & Leedom, "Imaging vector fields using line integral convolution" (SIGGRAPH 1993).
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "../types/vectorField3d.h"
#include "../types/vectorTypes.h"
#include "parallel.h"

namespace vis
{
    /// Screen-space velocity per pixel.
    struct VelocityImage2D
    {
        int width  = 0;
        int height = 0;
        std::vector<Vec2f> data;  ///< Row-major: data[y * width + x]

        void resize(int w, int h)
        {
            width  = w;
            height = h;
            data.assign(static_cast<size_t>(w) * h, Vec2f{0.0f, 0.0f});
        }

        [[nodiscard]] bool valid() const
        {
            return width > 0 && height > 0 &&
                   data.size() == static_cast<size_t>(width) * height;
        }

        [[nodiscard]] const Vec2f& at(int x, int y) const
        {
            return data[static_cast<size_t>(y) * width + x];
        }

        [[nodiscard]] Vec2f& at(int x, int y)
        {
            return data[static_cast<size_t>(y) * width + x];
        }

        /// Bilinear, in fractional pixel coordinates.
        [[nodiscard]] Vec2f sample(float fx, float fy) const
        {
            if (std::isnan(fx) || std::isnan(fy)) return {0.0f, 0.0f};
            const float cx = std::clamp(fx, 0.0f, static_cast<float>(width - 1));
            const float cy = std::clamp(fy, 0.0f, static_cast<float>(height - 1));

            const int x0 = std::clamp(static_cast<int>(std::floor(cx)), 0, width - 1);
            const int y0 = std::clamp(static_cast<int>(std::floor(cy)), 0, height - 1);
            const int x1 = std::min(x0 + 1, width - 1);
            const int y1 = std::min(y0 + 1, height - 1);

            const float tx = cx - static_cast<float>(x0);
            const float ty = cy - static_cast<float>(y0);

            const Vec2f& v00 = at(x0, y0);
            const Vec2f& v10 = at(x1, y0);
            const Vec2f& v01 = at(x0, y1);
            const Vec2f& v11 = at(x1, y1);

            return {
                (1-tx)*(1-ty)*v00[0] + tx*(1-ty)*v10[0] + (1-tx)*ty*v01[0] + tx*ty*v11[0],
                (1-tx)*(1-ty)*v00[1] + tx*(1-ty)*v10[1] + (1-tx)*ty*v01[1] + tx*ty*v11[1]
            };
        }
    };

    struct GrayImage2D
    {
        int width  = 0;
        int height = 0;
        std::vector<float> data;  ///< Row-major, values in [0, 1].

        void resize(int w, int h)
        {
            width  = w;
            height = h;
            data.assign(static_cast<size_t>(w) * h, 0.0f);
        }

        [[nodiscard]] bool valid() const
        {
            return width > 0 && height > 0 &&
                   data.size() == static_cast<size_t>(width) * height;
        }

        [[nodiscard]] float at(int x, int y) const
        {
            return data[static_cast<size_t>(y) * width + x];
        }

        [[nodiscard]] float& at(int x, int y)
        {
            return data[static_cast<size_t>(y) * width + x];
        }

        /// Bilinear, wrapping so the noise tiles seamlessly.
        [[nodiscard]] float sampleWrapped(float fx, float fy) const
        {
            if (!std::isfinite(fx) || !std::isfinite(fy)) return 0.0f;
            fx = std::fmod(fx, static_cast<float>(width));
            fy = std::fmod(fy, static_cast<float>(height));
            if (fx < 0.0f) fx += static_cast<float>(width);
            if (fy < 0.0f) fy += static_cast<float>(height);

            const int x0 = static_cast<int>(std::floor(fx)) % width;
            const int y0 = static_cast<int>(std::floor(fy)) % height;
            const int x1 = (x0 + 1) % width;
            const int y1 = (y0 + 1) % height;

            const float tx = fx - std::floor(fx);
            const float ty = fy - std::floor(fy);

            return (1-tx)*(1-ty)*at(x0, y0) + tx*(1-ty)*at(x1, y0) +
                   (1-tx)*ty*at(x0, y1)     + tx*ty*at(x1, y1);
        }
    };

    struct LICParams
    {
        /// Steps each way; kernel length is 2 * integrationSteps + 1.
        int integrationSteps = 30;

        /// In pixels.
        float stepSize = 1.0f;

        /// Side of the tiled noise texture.
        int noiseSize = 200;

        bool contrastEnhance = true;

        /// Contrast enhancement target range.
        float contrastLo = 0.1f;
        float contrastHi = 0.9f;

        /// Phase for animated LIC (OLIC), wraps at 1; ~0.02 per frame animates smoothly.
        float animationPhase = 0.0f;

        /// Pixels slower than this are flat gray (stagnation).
        float minVelocity = 1.0e-6f;

        uint32_t noiseSeed = 42;
    };

    class SurfaceLIC
    {
    public:
        /// White noise, uniform in [0, 1].
        [[nodiscard]] static GrayImage2D generateNoise(int size, uint32_t seed = 42);

        /// LIC image at the velocity image's resolution; velocity is in pixels per step and
        /// `noise` is tiled (generated when empty).
        [[nodiscard]] static GrayImage2D compute(
            const VelocityImage2D& velocity,
            const GrayImage2D& noise,
            const LICParams& params = {});

        /// Samples the field on the horizontal slice y = sliceY and maps XZ to screen XY.
        [[nodiscard]] static VelocityImage2D projectVelocityField(
            const VectorField3D& field,
            int imageWidth, int imageHeight,
            float sliceY = 0.0f);

        [[nodiscard]] static VelocityImage2D projectAnalyticField(
            const AnalyticVectorField3D& field,
            int imageWidth, int imageHeight,
            float sliceY = 0.0f,
            float time = 0.0f);

    private:
        /// Stretches the value histogram to fill [lo, hi].
        static void enhanceContrast(GrayImage2D& img, float lo, float hi);
    };
} // namespace vis
