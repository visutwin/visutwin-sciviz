// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
#include "surfaceLIC.h"

namespace vis
{
    GrayImage2D SurfaceLIC::generateNoise(int size, uint32_t seed)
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

    GrayImage2D SurfaceLIC::compute(
        const VelocityImage2D& velocity,
        const GrayImage2D& noise,
        const LICParams& params)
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

    VelocityImage2D SurfaceLIC::projectVelocityField(
        const VectorField3D& field,
        int imageWidth, int imageHeight,
        float sliceY)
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

    VelocityImage2D SurfaceLIC::projectAnalyticField(
        const AnalyticVectorField3D& field,
        int imageWidth, int imageHeight,
        float sliceY,
        float time)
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

    void SurfaceLIC::enhanceContrast(GrayImage2D& img, float lo, float hi)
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
} // namespace vis
