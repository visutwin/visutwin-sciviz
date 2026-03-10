//
// GPU representation of a VectorField3D as a Metal 3D texture (RGBA32F).
// Channels: R = vx, G = vy, B = vz, A = magnitude.
// Suitable for GPU-side flow visualization (LIC, particle advection, arrow glyphs).
//

#pragma once

#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "gpuRepresentation.h"
#include "../types/vectorField3d.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/texture.h"

namespace vis
{
    struct VectorFieldTexture3D final : GpuRepresentationBase
    {
        /// The 3D Metal texture (RGBA32F: xyz velocity + magnitude).
        std::shared_ptr<visutwin::canvas::Texture> texture;

        /// Domain bounding box copied from the source VectorField3D, so that
        /// shaders can map texture coordinates to world space.
        Domain3D domain{};

        /// Precomputed scalar range of the velocity magnitude,
        /// useful for transfer function normalization in shaders.
        float minMagnitude = 0.0f;
        float maxMagnitude = 0.0f;

        /// Create a 3D RGBA32F texture from a VectorField3D and upload its data.
        /// Repacks Vec3f[] to float4[] with magnitude in the alpha channel.
        [[nodiscard]] static std::shared_ptr<VectorFieldTexture3D> createFrom(
            const VectorField3D& field,
            visutwin::canvas::GraphicsDevice* device)
        {
            assert(device);
            if (!field.valid()) {
                return nullptr;
            }

            auto result = std::make_shared<VectorFieldTexture3D>();
            result->domain = field.domain;

            // Repack Vec3f[] -> float4[] with magnitude in alpha
            const size_t voxelCount = field.values.size();
            std::vector<float> rgba(voxelCount * 4);

            float minMag = std::numeric_limits<float>::max();
            float maxMag = 0.0f;

            for (size_t i = 0; i < voxelCount; ++i) {
                const auto& v = field.values[i];
                const float mag = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                rgba[i * 4 + 0] = v[0];
                rgba[i * 4 + 1] = v[1];
                rgba[i * 4 + 2] = v[2];
                rgba[i * 4 + 3] = mag;
                minMag = std::min(minMag, mag);
                maxMag = std::max(maxMag, mag);
            }

            result->minMagnitude = (voxelCount > 0) ? minMag : 0.0f;
            result->maxMagnitude = maxMag;

            visutwin::canvas::TextureOptions opts;
            opts.width    = static_cast<uint32_t>(field.dims[0]);
            opts.height   = static_cast<uint32_t>(field.dims[1]);
            opts.depth    = static_cast<uint32_t>(field.dims[2]);
            opts.format   = visutwin::canvas::PixelFormat::PIXELFORMAT_RGBA32F;
            opts.volume   = true;
            opts.mipmaps  = false;
            opts.numLevels = 1;
            opts.minFilter = visutwin::canvas::FilterMode::FILTER_LINEAR;
            opts.magFilter = visutwin::canvas::FilterMode::FILTER_LINEAR;
            opts.name     = "VectorFieldTexture3D";

            result->texture = std::make_shared<visutwin::canvas::Texture>(device, opts);

            const auto* rawBytes = reinterpret_cast<const uint8_t*>(rgba.data());
            const size_t dataSize = rgba.size() * sizeof(float);
            result->texture->setLevelData(0, rawBytes, dataSize);
            result->texture->upload();

            return result;
        }
    };

}  // namespace vis
