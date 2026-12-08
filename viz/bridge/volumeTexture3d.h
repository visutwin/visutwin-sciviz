// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Volume3D as an R32F 3D texture.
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
        std::shared_ptr<visutwin::canvas::Texture> texture;

        /// Copied from the source volume, to map texture coordinates to world space.
        Domain3D domain{};

        /// As createFrom, with missing samples uploaded as `missingAs`. A value far below the data
        /// lets a shader detect samples touching a gap (filtering drags them far below too).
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

            // Volume3D's x-fastest layout matches what replaceRegion expects.
            const auto* rawBytes = reinterpret_cast<const uint8_t*>(samples);
            const size_t dataSize = vol.data.size() * sizeof(float);
            result->texture->setLevelData(0, rawBytes, dataSize);
            result->texture->upload();

            return result;
        }
    };

}  // namespace vis
