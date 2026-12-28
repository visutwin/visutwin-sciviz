// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "sharedVolumeTexture.h"

#include <mutex>
#include <vector>

#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/texture.h"

#include "../components/backgroundReads.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        struct Entry
        {
            std::weak_ptr<const Volume3D> volume;   // weak: an address reused by another volume is not a match
            const GraphicsDevice* device = nullptr;
            uint64_t version = 0;
            VolumePrecision precision = VolumePrecision::Full;   // as asked for
            std::weak_ptr<VolumeTexture3D> texture;
        };

        std::mutex gMutex;
        std::vector<Entry> gEntries;

        // Below this an upload costs less than the frame of delay the detour may add.
        constexpr size_t kBackgroundBytes = size_t{128} << 20;

        std::shared_ptr<VolumeTexture3D> findLocked(const std::shared_ptr<const Volume3D>& volume, const GraphicsDevice* device,
            const VolumePrecision precision)
        {
            std::erase_if(gEntries, [](const Entry& e) { return e.texture.expired(); });
            for (const Entry& e : gEntries) {
                if (e.device == device && e.version == volume->version && e.precision == precision && e.volume.lock() == volume) {
                    return e.texture.lock();
                }
            }
            return nullptr;
        }

        std::shared_ptr<VolumeTexture3D> createFor(const Volume3D& volume, GraphicsDevice* device, const VolumePrecision wanted)
        {
            const bool gaps = wanted != VolumePrecision::Full && hasGaps(volume);
            return VolumeTexture3D::create(volume, device,
                usablePrecision(wanted, gaps, detail_volumeTexture::formatSupport(*device)));
        }

        void fill(VolumeTexture3D& texture, const Volume3D& volume)
        {
            texture.fill(volume, kVolumeMissingValue);
            texture.texture->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            texture.texture->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            texture.texture->setAddressW(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        }
    }

    std::shared_ptr<VolumeTexture3D> sharedVolumeTexture(const std::shared_ptr<const Volume3D>& volume, GraphicsDevice* device,
        const VolumePrecision precision)
    {
        if (!volume || !device || !volume->valid()) {
            return nullptr;
        }
        std::lock_guard lock(gMutex);
        if (auto found = findLocked(volume, device, precision)) {
            return found;
        }
        auto texture = createFor(*volume, device, precision);
        if (!texture) {
            return nullptr;
        }
        fill(*texture, *volume);
        gEntries.push_back({volume, device, volume->version, precision, texture});
        return texture;
    }

    std::future<std::shared_ptr<VolumeTexture3D>> uploadVolumeTexture(const std::shared_ptr<const Volume3D>& volume,
        GraphicsDevice* device, const VolumePrecision precision)
    {
        const bool background = volume && device && volume->valid() && volume->data.size() * sizeof(float) >= kBackgroundBytes &&
            device->shaderLanguage() == ShaderLanguage::Msl;
        std::shared_ptr<VolumeTexture3D> texture;
        if (background) {
            std::lock_guard lock(gMutex);
            texture = findLocked(volume, device, precision);
        }
        if (!background || texture) {
            std::promise<std::shared_ptr<VolumeTexture3D>> done;
            done.set_value(texture ? std::move(texture) : sharedVolumeTexture(volume, device, precision));
            return done.get_future();
        }
        texture = createFor(*volume, device, precision);   // here: the device's bookkeeping is not locked
        if (!texture) {
            std::promise<std::shared_ptr<VolumeTexture3D>> none;
            none.set_value(nullptr);
            return none.get_future();
        }
        return std::async(std::launch::async, [volume, device, precision, version = volume->version, texture = std::move(texture),
            read = detail_components::BackgroundRead(volume)]() mutable {
            {
                const detail_components::BackgroundRead reading = std::move(read);
                fill(*texture, *volume);
            }
            std::lock_guard lock(gMutex);
            gEntries.push_back({volume, device, version, precision, texture});
            return std::move(texture);
        });
    }

    size_t sharedVolumeTextureCount()
    {
        std::lock_guard lock(gMutex);
        size_t alive = 0;
        for (const Entry& e : gEntries) {
            alive += e.texture.expired() ? 0 : 1;
        }
        return alive;
    }
}
