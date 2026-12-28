// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
#include "brickedVolume.h"

#include <algorithm>
#include <chrono>
#include <utility>

#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/texture.h"

#include "volumeTexture3d.h"
#include "../algorithms/volumeBricks.h"
#include "../components/backgroundReads.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        // Below this the work costs less than the frames of delay a thread adds.
        constexpr size_t kBackgroundBytes = size_t{128} << 20;

        std::shared_ptr<Texture> volumeTexture(GraphicsDevice* device, const Vec3i& size, const PixelFormat format, const FilterMode filter,
            const char* name)
        {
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

    struct BrickedVolume::Packed
    {
        BrickPlan plan;
        PackedBricks bricks;
        VolumeDecode decode{};
        VolumePrecision precision = VolumePrecision::Full;
    };

    BrickedVolume::BrickedVolume() = default;
    BrickedVolume::~BrickedVolume() = default;

    bool BrickedVolume::wanted(const Want& want)
    {
        if (_volume != want.volume.get() || _version != want.volume->version || _precision != want.precision || _budget != want.budgetBytes) {
            return true;
        }
        if (_look == want.look) {
            return false;
        }
        // A look that shows less than fits may be drawn finer; at the finest level, only a brick
        // that is not there makes a difference.
        const std::vector<uint32_t> visible = visibleBricks(_ranges, want.look);
        if (_shown && _shown->level == 0 && std::all_of(visible.begin(), visible.end(), [this](const uint32_t b) { return _kept[b] != 0; })) {
            _look = want.look;
            return false;
        }
        return true;
    }

    void BrickedVolume::start(const Want& want, GraphicsDevice* device)
    {
        if (_volume != want.volume.get() || _version != want.volume->version || !_levels) {
            _levels = std::make_shared<BrickLevels>();
        }
        _volume = want.volume.get();
        _version = want.volume->version;
        _precision = want.precision;
        _budget = want.budgetBytes;
        _look = want.look;
        const bool background = want.volume->data.size() * sizeof(float) >= kBackgroundBytes;
        _packing = std::async(background ? std::launch::async : std::launch::deferred,
            [want, levels = _levels, support = detail_volumeTexture::formatSupport(*device), maxSide = maxVolumeTextureSize(*device),
                read = detail_components::BackgroundRead(want.volume)]() mutable {
                const detail_components::BackgroundRead reading = std::move(read);
                auto out = std::make_unique<Packed>();
                const bool gaps = want.precision != VolumePrecision::Full && hasGaps(*want.volume);
                out->precision = usablePrecision(want.precision, gaps, support);
                const auto [lo, hi] = want.volume->valueRange();
                out->decode = volumeDecodeFor(out->precision, lo, hi);
                out->plan = levels->plan(want.volume, want.look, bytesPerSample(out->precision), want.budgetBytes, maxSide);
                out->bricks = packBricks(*out->plan.volume, out->plan.ranges, out->plan.bricks, out->plan.layout, out->precision, out->decode);
                return out;
            });
    }

    bool BrickedVolume::update(const Want& want, GraphicsDevice* device)
    {
        if (!want.volume || !want.volume->valid() || !device) {
            return false;
        }
        bool changed = false;
        const auto show = [&] {
            _shown = std::move(_next);
            _ranges = std::move(_nextRanges);
            _kept = std::move(_nextKept);
            changed = true;
        };
        if (_uploading.valid()) {
            if (_uploading.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
            _uploading.get();
            show();
        }
        if (!_packing.valid() && wanted(want)) {
            start(want, device);
        }
        if (!_packing.valid() || _packing.wait_for(std::chrono::seconds(0)) == std::future_status::timeout) {
            return changed;
        }
        const std::unique_ptr<Packed> packed = _packing.get();   // runs a deferred one here

        auto next = std::make_unique<Shown>();
        next->decode = packed->decode;
        next->precision = packed->precision;
        next->domain = packed->plan.volume->domain;
        next->dims = packed->plan.volume->dims;
        next->counts = packed->plan.ranges.cells;
        next->level = packed->plan.level;
        next->bricks = packed->plan.bricks.size();
        next->bytes = packed->bricks.texels.size();
        for (size_t a = 0; a < 3; ++a) next->atlasTexels[a] = packed->bricks.layout[a] * kBrickSamples;
        next->atlas = volumeTexture(device, next->atlasTexels, detail_volumeTexture::pixelFormat(packed->precision), FilterMode::FILTER_LINEAR,
            "VolumeBricks");
        next->index = volumeTexture(device, next->counts, PixelFormat::PIXELFORMAT_RGBA32F, FilterMode::FILTER_NEAREST, "VolumeBrickIndex");
        next->index->setLevelData(0, reinterpret_cast<const uint8_t*>(packed->bricks.index.data()), packed->bricks.index.size() * sizeof(float));
        next->index->upload();
        _nextKept.assign(packed->plan.ranges.size(), 0);
        for (const uint32_t b : packed->plan.bricks) _nextKept[b] = 1;
        _nextRanges = std::move(packed->plan.ranges);
        _next = std::move(next);

        const auto upload = [atlas = _next->atlas, texels = std::move(packed->bricks.texels)] {
            atlas->setLevelData(0, texels.data(), texels.size());
            atlas->upload();
        };
        // Vulkan's uploads belong to the drawing thread.
        if (_next->bytes >= kBackgroundBytes && device->shaderLanguage() == ShaderLanguage::Msl) {
            _uploading = std::async(std::launch::async, upload);
            return changed;
        }
        upload();
        show();
        return changed;
    }
}
