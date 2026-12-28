// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Volume3D as a 3D texture: R32F, or one of the smaller formats of volumeEncoding.h.
//

#pragma once

#include <cassert>
#include <cstdint>
#include <memory>
#include <vector>

#include "gpuRepresentation.h"
#include "volumeEncoding.h"
#include "../volume.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/texture.h"

namespace vis
{
    namespace detail_volumeTexture
    {
        /// An engine from before the 16-bit formats has neither, and answers no volume size.
        template <class Format>
        [[nodiscard]] constexpr bool engineHasHalf() { return requires { Format::PIXELFORMAT_R16F; }; }

        template <class Device>
        [[nodiscard]] VolumeFormatSupport formatSupport(const Device& device)
        {
            VolumeFormatSupport has;
            has.half = engineHasHalf<visutwin::canvas::PixelFormat>();
            if constexpr (requires { device.textureNorm16Filterable(); }) {
                has.normalized16 = device.textureNorm16Filterable();
            }
            return has;
        }

        template <class Format = visutwin::canvas::PixelFormat>
        [[nodiscard]] Format pixelFormat(const VolumePrecision precision)
        {
            if constexpr (engineHasHalf<Format>()) {
                if (precision == VolumePrecision::Half) return Format::PIXELFORMAT_R16F;
                if (precision == VolumePrecision::Normalized16) return Format::PIXELFORMAT_R16;
            }
            return precision == VolumePrecision::Normalized8 ? Format::PIXELFORMAT_R8 : Format::PIXELFORMAT_R32F;
        }

        /// One level, clamped at the edges, nothing in it yet.
        inline std::shared_ptr<visutwin::canvas::Texture> plainTexture(visutwin::canvas::GraphicsDevice* device, const Vec3i& size,
            const visutwin::canvas::PixelFormat format, const visutwin::canvas::FilterMode filter, const char* name)
        {
            using namespace visutwin::canvas;
            TextureOptions options;
            options.width = static_cast<uint32_t>(size[0]);
            options.height = static_cast<uint32_t>(size[1]);
            options.depth = static_cast<uint32_t>(size[2]);
            options.format = format;
            options.volume = true;
            options.mipmaps = false;
            options.numLevels = 1;
            options.minFilter = filter;
            options.magFilter = filter;
            options.name = name;
            auto texture = std::make_shared<Texture>(device, options);
            texture->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            texture->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            texture->setAddressW(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            return texture;
        }
    }

    /// The longest side of a volume texture on the device.
    template <class Device>
    [[nodiscard]] int maxVolumeTextureSize(const Device& device)
    {
        if constexpr (requires { device.maxVolumeSize(); }) {
            return device.maxVolumeSize();
        } else {
            return 2048;    // Metal's, and what desktop Vulkan has at least
        }
    }

    struct VolumeTexture3D final : GpuRepresentationBase
    {
        std::shared_ptr<visutwin::canvas::Texture> texture;

        /// Copied from the source volume, to map texture coordinates to world space.
        Domain3D domain{};

        VolumePrecision precision = VolumePrecision::Full;
        VolumeDecode decode{};      ///< From texels to values, once filled.

        /// As createFrom, with missing samples uploaded as `missingAs`. A value far below the data
        /// lets a shader detect samples touching a gap (filtering drags them far below too).
        [[nodiscard]] static std::shared_ptr<VolumeTexture3D> createFrom(
            const Volume3D& vol,
            visutwin::canvas::GraphicsDevice* device,
            const float missingAs)
        {
            auto result = create(vol, device);
            if (result) result->fill(vol, missingAs);
            return result;
        }

        [[nodiscard]] static std::shared_ptr<VolumeTexture3D> createFrom(
            const Volume3D& vol,
            visutwin::canvas::GraphicsDevice* device)
        {
            auto result = create(vol, device);
            if (result) result->upload(vol.data);
            return result;
        }

        /// The texture for the volume, without its samples: fill() follows. Null for an invalid one,
        /// or one longer than a texture can be. `precision` is one the device has (usablePrecision).
        [[nodiscard]] static std::shared_ptr<VolumeTexture3D> create(
            const Volume3D& vol,
            visutwin::canvas::GraphicsDevice* device,
            const VolumePrecision precision = VolumePrecision::Full)
        {
            assert(device);
            const int longest = maxVolumeTextureSize(*device);
            if (!vol.valid() || vol.dims[0] > longest || vol.dims[1] > longest || vol.dims[2] > longest) {
                return nullptr;
            }

            auto result = std::make_shared<VolumeTexture3D>();
            result->domain = vol.domain;
            result->precision = precision;

            visutwin::canvas::TextureOptions opts;
            opts.width    = static_cast<uint32_t>(vol.dims[0]);
            opts.height   = static_cast<uint32_t>(vol.dims[1]);
            opts.depth    = static_cast<uint32_t>(vol.dims[2]);
            opts.format   = detail_volumeTexture::pixelFormat(precision);
            opts.volume   = true;
            opts.mipmaps  = false;
            opts.numLevels = 1;
            opts.minFilter = visutwin::canvas::FilterMode::FILTER_LINEAR;
            opts.magFilter = visutwin::canvas::FilterMode::FILTER_LINEAR;
            opts.name     = "VolumeTexture3D";

            result->texture = std::make_shared<visutwin::canvas::Texture>(device, opts);
            return result;
        }

        /// Uploads the samples of the volume it was created for, missing ones as `missingAs`.
        void fill(const Volume3D& vol, const float missingAs)
        {
            if (precision != VolumePrecision::Full) {
                const auto [lo, hi] = vol.valueRange();
                decode = volumeDecodeFor(precision, lo, hi);
                const auto texels = encodeSamples(vol.data.size(), precision, decode,
                    [&vol](const size_t i) { return vol.isMissing(i) ? kVolumeMissingValue : vol.data[i]; });
                texture->setLevelData(0, texels.data(), texels.size());
                texture->upload();
                return;
            }
            if (!vol.hasMissing()) {
                upload(vol.data);
                return;
            }
            std::vector<float> filled = vol.data;
            for (size_t i = 0; i < filled.size(); ++i) {
                if (vol.missing[i]) filled[i] = missingAs;
            }
            upload(filled);
        }

    private:
        void upload(const std::vector<float>& samples)
        {
            // Volume3D's x-fastest layout matches what replaceRegion expects.
            texture->setLevelData(0, reinterpret_cast<const uint8_t*>(samples.data()), samples.size() * sizeof(float));
            texture->upload();
        }
    };

}  // namespace vis
