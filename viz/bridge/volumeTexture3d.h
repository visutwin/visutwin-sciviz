//
// GPU representation of a Volume3D as a Metal 3D texture (R32F).
// Stores a single scalar channel per voxel, suitable for volume
// ray-casting or isosurface extraction shaders.
//

#pragma once

#include <cassert>
#include <memory>
#include <vector>

#include "gpuRepresentation.h"
#include "../volume.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/texture.h"

namespace vis
{
    struct VolumeTexture3D final : GpuRepresentationBase
    {
        /// The 3D Metal texture (R32F, one float per voxel).
        std::shared_ptr<visutwin::canvas::Texture> texture;

        /// Domain bounding box copied from the source Volume3D, so that
        /// shaders can map texture coordinates to world space.
        Domain3D domain{};

        /// As createFrom, with the volume's missing samples uploaded as `missingAs` in place of
        /// whatever they store. Given a value far below any real one, a shader can tell a sample
        /// that touches a gap: linear filtering drags it far below the data too.
        [[nodiscard]] static std::shared_ptr<VolumeTexture3D> createFrom(
            const Volume3D& vol,
            visutwin::canvas::GraphicsDevice* device,
            const float missingAs)
        {
            if (!vol.valid() || !vol.hasMissing()) {
                return createFrom(vol, device);
            }
            std::vector<float> filled = vol.data;
            for (size_t i = 0; i < filled.size(); ++i) {
                if (vol.missing[i]) filled[i] = missingAs;
            }
            return upload(vol, device, filled.data());
        }

        /// Create a 3D R32F texture from a Volume3D and upload its data.
        [[nodiscard]] static std::shared_ptr<VolumeTexture3D> createFrom(
            const Volume3D& vol,
            visutwin::canvas::GraphicsDevice* device)
        {
            return upload(vol, device, vol.data.data());
        }

    private:
        [[nodiscard]] static std::shared_ptr<VolumeTexture3D> upload(
            const Volume3D& vol,
            visutwin::canvas::GraphicsDevice* device,
            const float* samples)
        {
            assert(device);
            if (!vol.valid()) {
                return nullptr;
            }

            auto result = std::make_shared<VolumeTexture3D>();
            result->domain = vol.domain;

            visutwin::canvas::TextureOptions opts;
            opts.width    = static_cast<uint32_t>(vol.dims[0]);
            opts.height   = static_cast<uint32_t>(vol.dims[1]);
            opts.depth    = static_cast<uint32_t>(vol.dims[2]);
            opts.format   = visutwin::canvas::PixelFormat::PIXELFORMAT_R32F;
            opts.volume   = true;
            opts.mipmaps  = false;
            opts.numLevels = 1;
            opts.minFilter = visutwin::canvas::FilterMode::FILTER_LINEAR;
            opts.magFilter = visutwin::canvas::FilterMode::FILTER_LINEAR;
            opts.name     = "VolumeTexture3D";

            result->texture = std::make_shared<visutwin::canvas::Texture>(device, opts);

            // Volume3D stores floats in row-major order (x varies fastest),
            // which matches Metal's expected memory layout for replaceRegion.
            const auto* rawBytes = reinterpret_cast<const uint8_t*>(samples);
            const size_t dataSize = vol.data.size() * sizeof(float);
            result->texture->setLevelData(0, rawBytes, dataSize);
            result->texture->upload();

            return result;
        }
    };

}  // namespace vis
