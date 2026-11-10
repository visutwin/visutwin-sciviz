//
// Image-space Line Integral Convolution (LIC) for flow visualization.
//
// Convolves a noise texture along streamlines of a 2D velocity field
// to produce a dense flow-direction texture.  Unlike tube-based methods,
// LIC shows flow direction at every pixel of the image.
//
// This is a CPU implementation suitable for offline computation or
// real-time preview at moderate resolutions (~512×512).  A GPU Metal
// compute shader implementation exists in MetalLICPass for full-resolution
// real-time rendering.
//
// Algorithm (Cabral & Leedom, 1993):
//   For each pixel:
//     1. Trace a streamline forward and backward through the velocity field
//     2. Accumulate noise texture values along the streamline
//     3. Divide by total arc length → smoothed gray value
//
// Features:
//   - Configurable integration length (L steps forward + L backward)
//   - Animated LIC via noise phase offset (OLIC)
//   - Contrast enhancement (histogram stretching)
//   - Handles zero-velocity regions (stagnation points)
//
// References:
//   - Cabral & Leedom, "Imaging vector fields using line integral
//     convolution" (SIGGRAPH 1993)
//   - Stalling & Hege, "Fast and resolution independent line integral
//     convolution" (1995)
//   - Laramee et al., "ISA and IBFVS: Image space based visualization
//     of flow on surfaces" (2003)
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

#include "../types/vectorTypes.h"
#include "parallel.h"

namespace vis
{
    // ── LIC image types ─────────────────────────────────────────────────

    /// 2D image of Vec2f — stores screen-space projected velocity per pixel.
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

        /// Bilinear interpolation of velocity at fractional pixel coords.
        [[nodiscard]] Vec2f sample(float fx, float fy) const
        {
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

    /// Grayscale image for noise and LIC output.
    struct GrayImage2D
    {
        int width  = 0;
        int height = 0;
        std::vector<float> data;  ///< Row-major: data[y * width + x], values in [0, 1]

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

        /// Bilinear interpolation at fractional pixel coords.
        /// Wraps (tiles) the noise texture for seamless tiling.
        [[nodiscard]] float sampleWrapped(float fx, float fy) const
        {
            // Tile/wrap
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

    // ── Parameters ──────────────────────────────────────────────────────

    struct LICParams
    {
        /// Number of integration steps in each direction (forward + backward).
        /// Total kernel length = 2 * integrationSteps + 1.
        /// VTK default: L=40.  Good range: 20–50.
        int integrationSteps = 30;

        /// Step size in pixel units.
        /// VTK default: 0.01 (normalized), which is ~1 pixel.
        float stepSize = 1.0f;

        /// Noise texture size (tiled across the image).
        /// VTK default: 200×200.  Smaller = less memory, LIC hides tiling.
        int noiseSize = 200;

        /// Apply contrast enhancement after LIC.
        bool contrastEnhance = true;

        /// Target range for contrast enhancement [lo, hi].
        float contrastLo = 0.1f;
        float contrastHi = 0.9f;

        /// Phase offset for animated LIC (0 to 1, wraps).
        /// Advance by ~0.02 per frame for smooth animation.
        float animationPhase = 0.0f;

        /// Minimum velocity magnitude to consider a pixel as "flowing".
        /// Below this, output is flat gray (stagnation).
        float minVelocity = 1.0e-6f;

        /// Random seed for noise generation (0 = use default).
        uint32_t noiseSeed = 42;
    };

    // ── LIC engine ──────────────────────────────────────────────────────

    class SurfaceLIC
    {
    public:
        // ── Noise generation ─────────────────────────────────────────

        /// Generate white noise texture (uniform random in [0, 1]).
        [[nodiscard]] static GrayImage2D generateNoise(int size, uint32_t seed = 42)
        {
            GrayImage2D noise;
            noise.resize(size, size);

            std::mt19937 rng(seed);
            std::uniform_real_distribution<float> dist(0.0f, 1.0f);

            for (auto& v : noise.data) {
                v = dist(rng);
            }

            return noise;
        }

        // ── LIC convolution ──────────────────────────────────────────

        /// Compute LIC image from a velocity field and noise texture.
        ///
        /// @param velocity  Screen-space velocity per pixel (Vec2f, pixel units/step).
        /// @param noise     Tiled noise texture (auto-generated if empty).
        /// @param params    LIC parameters.
        /// @return          Grayscale LIC image at velocity image resolution.
        [[nodiscard]] static GrayImage2D compute(
            const VelocityImage2D& velocity,
            const GrayImage2D& noise,
            const LICParams& params = {})
        {
            if (!velocity.valid()) return {};

            const int w = velocity.width;
            const int h = velocity.height;

            // Generate noise if not provided
            GrayImage2D noiseImg = noise;
            if (!noiseImg.valid()) {
                noiseImg = generateNoise(params.noiseSize, params.noiseSeed);
            }

            GrayImage2D result;
            result.resize(w, h);

            const float phaseOffset = params.animationPhase *
                static_cast<float>(params.noiseSize);
            const int L = std::max(1, params.integrationSteps);
            const float dt = params.stepSize;

            // Rows in parallel: every pixel reads the shared images and writes only itself.
            parallelFor(static_cast<size_t>(h), [&](const size_t row) {
                const int py = static_cast<int>(row);
                for (int px = 0; px < w; ++px) {
                    const Vec2f& vel = velocity.at(px, py);
                    const float speed = std::sqrt(vel[0]*vel[0] + vel[1]*vel[1]);

                    if (speed < params.minVelocity) {
                        result.at(px, py) = 0.5f;  // Stagnation → neutral gray
                        continue;
                    }

                    float sum = 0.0f;
                    float weightSum = 0.0f;

                    // Sample at the center pixel
                    const float centerNoise = noiseImg.sampleWrapped(
                        static_cast<float>(px) + phaseOffset,
                        static_cast<float>(py));
                    sum += centerNoise;
                    weightSum += 1.0f;

                    // Trace forward
                    float fx = static_cast<float>(px);
                    float fy = static_cast<float>(py);

                    for (int i = 0; i < L; ++i) {
                        const Vec2f v = velocity.sample(fx, fy);
                        const float s = std::sqrt(v[0]*v[0] + v[1]*v[1]);
                        if (s < params.minVelocity) break;

                        // Normalize and step
                        fx += (v[0] / s) * dt;
                        fy += (v[1] / s) * dt;

                        // Bounds check
                        if (fx < 0.0f || fx >= static_cast<float>(w) ||
                            fy < 0.0f || fy >= static_cast<float>(h)) break;

                        const float n = noiseImg.sampleWrapped(fx + phaseOffset, fy);
                        const float weight = 1.0f;  // Uniform kernel (box filter)
                        sum += n * weight;
                        weightSum += weight;
                    }

                    // Trace backward
                    fx = static_cast<float>(px);
                    fy = static_cast<float>(py);

                    for (int i = 0; i < L; ++i) {
                        const Vec2f v = velocity.sample(fx, fy);
                        const float s = std::sqrt(v[0]*v[0] + v[1]*v[1]);
                        if (s < params.minVelocity) break;

                        fx -= (v[0] / s) * dt;
                        fy -= (v[1] / s) * dt;

                        if (fx < 0.0f || fx >= static_cast<float>(w) ||
                            fy < 0.0f || fy >= static_cast<float>(h)) break;

                        const float n = noiseImg.sampleWrapped(fx + phaseOffset, fy);
                        const float weight = 1.0f;
                        sum += n * weight;
                        weightSum += weight;
                    }

                    result.at(px, py) = (weightSum > 0.0f) ? (sum / weightSum) : 0.5f;
                }
            });

            // Contrast enhancement
            if (params.contrastEnhance) {
                enhanceContrast(result, params.contrastLo, params.contrastHi);
            }

            return result;
        }

        // ── Velocity field projection ────────────────────────────────

        /// Project a 3D VectorField3D onto a 2D image plane.
        ///
        /// For each pixel, sample the 3D velocity at the corresponding
        /// world position (using view-projection inverse + depth), then
        /// project to screen-space 2D direction.
        ///
        /// Simplified version: project velocity at volume surface by
        /// sampling at a horizontal slice and projecting XZ → screen XY.
        [[nodiscard]] static VelocityImage2D projectVelocityField(
            const VectorField3D& field,
            int imageWidth, int imageHeight,
            float sliceY = 0.0f)
        {
            VelocityImage2D img;
            img.resize(imageWidth, imageHeight);

            const auto& dom = field.domain;

            for (int py = 0; py < imageHeight; ++py) {
                const float v = static_cast<float>(py) / static_cast<float>(imageHeight - 1);
                const float wz = dom.min[2] + v * dom.extentZ();

                for (int px = 0; px < imageWidth; ++px) {
                    const float u = static_cast<float>(px) / static_cast<float>(imageWidth - 1);
                    const float wx = dom.min[0] + u * dom.extentX();

                    const Vec3f worldPos = {wx, sliceY, wz};
                    const Vec3f vel = field.sampleTrilinear(worldPos);

                    // Project 3D velocity to 2D screen:
                    // X axis → screen X, Z axis → screen Y (top-down view)
                    // Scale to pixel units
                    const float scaleX = static_cast<float>(imageWidth) / dom.extentX();
                    const float scaleZ = static_cast<float>(imageHeight) / dom.extentZ();

                    img.at(px, py) = {vel[0] * scaleX, vel[2] * scaleZ};
                }
            }

            return img;
        }

        /// Project an AnalyticVectorField3D onto a 2D image plane.
        [[nodiscard]] static VelocityImage2D projectAnalyticField(
            const AnalyticVectorField3D& field,
            int imageWidth, int imageHeight,
            float sliceY = 0.0f,
            float time = 0.0f)
        {
            VelocityImage2D img;
            img.resize(imageWidth, imageHeight);

            const auto& dom = field.domain;

            for (int py = 0; py < imageHeight; ++py) {
                const float v = static_cast<float>(py) / static_cast<float>(imageHeight - 1);
                const float wz = dom.min[2] + v * dom.extentZ();

                for (int px = 0; px < imageWidth; ++px) {
                    const float u = static_cast<float>(px) / static_cast<float>(imageWidth - 1);
                    const float wx = dom.min[0] + u * dom.extentX();

                    const Vec3f worldPos = {wx, sliceY, wz};
                    const Vec3f vel = field.sampleFn(worldPos, time, field.userData);

                    const float scaleX = static_cast<float>(imageWidth) / dom.extentX();
                    const float scaleZ = static_cast<float>(imageHeight) / dom.extentZ();

                    img.at(px, py) = {vel[0] * scaleX, vel[2] * scaleZ};
                }
            }

            return img;
        }

    private:
        /// Histogram-based contrast enhancement.
        /// Stretches the value distribution to fill [lo, hi].
        static void enhanceContrast(GrayImage2D& img, float lo, float hi)
        {
            if (img.data.empty()) return;

            // Find actual range
            float minVal = img.data[0];
            float maxVal = img.data[0];
            for (const float v : img.data) {
                minVal = std::min(minVal, v);
                maxVal = std::max(maxVal, v);
            }

            const float range = maxVal - minVal;
            if (range < 1.0e-10f) return;

            const float targetRange = hi - lo;
            const float scale = targetRange / range;

            for (auto& v : img.data) {
                v = lo + (v - minVal) * scale;
                v = std::clamp(v, 0.0f, 1.0f);
            }
        }
    };

} // namespace vis
