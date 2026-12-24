// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "sharedVolumeTexture.h"

#include <mutex>
#include <vector>

#include "platform/graphics/texture.h"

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
            std::weak_ptr<VolumeTexture3D> texture;
        };

        std::mutex gMutex;
        std::vector<Entry> gEntries;
    }

    std::shared_ptr<VolumeTexture3D> sharedVolumeTexture(const std::shared_ptr<const Volume3D>& volume, GraphicsDevice* device)
    {
        if (!volume || !device || !volume->valid()) {
            return nullptr;
        }
        std::lock_guard lock(gMutex);
        std::erase_if(gEntries, [](const Entry& e) { return e.texture.expired(); });
        for (const Entry& e : gEntries) {
            if (e.device == device && e.version == volume->version && e.volume.lock() == volume) {
                return e.texture.lock();
            }
        }
        std::shared_ptr<VolumeTexture3D> texture = VolumeTexture3D::createFrom(*volume, device, kVolumeMissingValue);
        if (!texture || !texture->texture) {
            return nullptr;
        }
        texture->texture->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        texture->texture->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        texture->texture->setAddressW(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        // Claimed now: the engine syncs its texture table before a draw claims the index, so the
        // first draw would miss the volume, and data that changes every frame would never show.
        (void)texture->texture->bindlessIndex();
        gEntries.push_back({volume, device, volume->version, texture});
        return texture;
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
