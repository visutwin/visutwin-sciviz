//
// GPU-side transfer function lookup texture (1D RGBA, 256 or 1024 entries).
//
// Converts a TransferFunction1D into a canvas engine Texture that shaders
// can sample with a normalized scalar to obtain an RGBA color.
//
// Usage:
//   auto tf = vis::presets::viridis();
//   auto tfTex = TransferFunctionTexture::create(tf, device);
//   // Bind tfTex->texture to a fragment shader texture slot.
//   // In shader: float4 color = tfTexture.sample(sampler, float2(scalarValue, 0.5));
//

#pragma once

#include <cassert>
#include <memory>

#include "transferFunction.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/texture.h"

namespace vis
{
    /// GPU representation of a TransferFunction1D as a 1D RGBA texture.
    struct TransferFunctionTexture
    {
        /// The 1D texture (stored as a Nx1 2D texture, since Metal has no
        /// dedicated 1D texture type — MTL::TextureType1D exists but a Nx1
        /// 2D texture is universally compatible and trivially sampled).
        std::shared_ptr<visutwin::canvas::Texture> texture;

        /// Resolution of the lookup table.
        int resolution = 0;

        /// Create a GPU lookup texture from a transfer function.
        /// The texture is Nx1 RGBA32F (or RGBA8 if compact=true).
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
                // RGBA8 — 4 bytes per entry, suitable for most visualization
                result->texture = createRGBA8(tf, device, resolution);
            } else {
                // RGBA32F — 16 bytes per entry, full precision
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

            // Generate flat RGBA32F lookup table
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

            // Generate RGBA8 lookup table (quantized to 8-bit per channel)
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
