// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// TransferFunction1D as an Nx1 RGBA lookup texture for shaders.
//
//   auto tfTex = TransferFunctionTexture::create(vis::presets::viridis(), device);
//   // shader: float4 color = tfTexture.sample(sampler, float2(scalarValue, 0.5));
//

#pragma once

#include <cassert>
#include <memory>

#include "transferFunction.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/texture.h"

namespace vis
{
    struct TransferFunctionTexture
    {
        /// Nx1 2D texture rather than a 1D one, for simpler sampling and compatibility.
        std::shared_ptr<visutwin::canvas::Texture> texture;

        int resolution = 0;

        /// RGBA32F, or RGBA8 if `compact`.
        [[nodiscard]] static std::shared_ptr<TransferFunctionTexture> create(
            const TransferFunction1D& tf,
            visutwin::canvas::GraphicsDevice* device,
            int resolution = 256,
            bool compact = false)
        {
            assert(device);
            assert(resolution > 0);

            auto result = std::make_shared<TransferFunctionTexture>();
            result->resolution = resolution;

            if (compact) {
                result->texture = createRGBA8(tf, device, resolution);
            } else {
                result->texture = createRGBA32F(tf, device, resolution);
            }

            return result;
        }

    private:
        [[nodiscard]] static std::shared_ptr<visutwin::canvas::Texture> createRGBA32F(
            const TransferFunction1D& tf,
            visutwin::canvas::GraphicsDevice* device,
            int resolution)
        {
            visutwin::canvas::TextureOptions opts;
            opts.width    = static_cast<uint32_t>(resolution);
            opts.height   = 1;
            opts.depth    = 1;
            opts.format   = visutwin::canvas::PixelFormat::PIXELFORMAT_RGBA32F;
            opts.volume   = false;
            opts.mipmaps  = false;
            opts.numLevels = 1;
            opts.minFilter = visutwin::canvas::FilterMode::FILTER_LINEAR;
            opts.magFilter = visutwin::canvas::FilterMode::FILTER_LINEAR;
            opts.name     = "TransferFunction_" + tf.name();

            auto tex = std::make_shared<visutwin::canvas::Texture>(device, opts);

            const auto lut = tf.generateLUTFlat(resolution);
            const auto* rawBytes = reinterpret_cast<const uint8_t*>(lut.data());
            const size_t dataSize = lut.size() * sizeof(float);
            tex->setLevelData(0, rawBytes, dataSize);
            tex->upload();

            return tex;
        }

        [[nodiscard]] static std::shared_ptr<visutwin::canvas::Texture> createRGBA8(
            const TransferFunction1D& tf,
            visutwin::canvas::GraphicsDevice* device,
            int resolution)
        {
            visutwin::canvas::TextureOptions opts;
            opts.width    = static_cast<uint32_t>(resolution);
            opts.height   = 1;
            opts.depth    = 1;
            opts.format   = visutwin::canvas::PixelFormat::PIXELFORMAT_RGBA8;
            opts.volume   = false;
            opts.mipmaps  = false;
            opts.numLevels = 1;
            opts.minFilter = visutwin::canvas::FilterMode::FILTER_LINEAR;
            opts.magFilter = visutwin::canvas::FilterMode::FILTER_LINEAR;
            opts.name     = "TransferFunction_" + tf.name();

            auto tex = std::make_shared<visutwin::canvas::Texture>(device, opts);

            const auto lut = tf.generateLUT(resolution);
            std::vector<uint8_t> rgba8(static_cast<size_t>(resolution) * 4);
            for (size_t i = 0; i < lut.size(); ++i) {
                rgba8[i * 4 + 0] = static_cast<uint8_t>(std::clamp(lut[i][0] * 255.0f, 0.0f, 255.0f));
                rgba8[i * 4 + 1] = static_cast<uint8_t>(std::clamp(lut[i][1] * 255.0f, 0.0f, 255.0f));
                rgba8[i * 4 + 2] = static_cast<uint8_t>(std::clamp(lut[i][2] * 255.0f, 0.0f, 255.0f));
                rgba8[i * 4 + 3] = static_cast<uint8_t>(std::clamp(lut[i][3] * 255.0f, 0.0f, 255.0f));
            }
            tex->setLevelData(0, rgba8.data(), rgba8.size());
            tex->upload();

            return tex;
        }
    };

}  // namespace vis
