// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// One GPU upload of a volume for every component drawing it: the texture is found by the volume,
// its version, the precision and the device, and freed when its last holder lets go.
#pragma once

#include <cstddef>
#include <future>
#include <memory>

#include "volumeEncoding.h"
#include "volumeTexture3d.h"

namespace visutwin::canvas { class GraphicsDevice; }

namespace vis
{
    /// The volume's texture, clamped to its edges, missing samples as kVolumeMissingValue. Callers
    /// with the same volume at the same version on the same device get the same texture; hold the
    /// result for as long as it is drawn. Null for no or an invalid volume, no device, or a volume
    /// longer than maxVolumeTextureSize(). The texture is shared: do not change its sampling.
    /// `precision` is what is wanted; the texture has the nearest the device and the data allow,
    /// and its `decode` turns texels into values.
    [[nodiscard]] std::shared_ptr<VolumeTexture3D> sharedVolumeTexture(const std::shared_ptr<const Volume3D>& volume,
        visutwin::canvas::GraphicsDevice* device, VolumePrecision precision = VolumePrecision::Full);

    /// Uploads a large volume on another thread, so a new one does not hold up drawing: keep drawing
    /// the old volume until the result is ready, then give the new one to the components, which find
    /// its texture with sharedVolumeTexture(). Hold the result until they have drawn it. The volume
    /// must not change meanwhile, and the device must outlive the future (its destructor waits).
    /// The result is ready at once for a small volume, one already uploaded, and on Vulkan, whose
    /// uploads belong to the drawing thread. Call it on that thread.
    [[nodiscard]] std::future<std::shared_ptr<VolumeTexture3D>> uploadVolumeTexture(
        const std::shared_ptr<const Volume3D>& volume, visutwin::canvas::GraphicsDevice* device,
        VolumePrecision precision = VolumePrecision::Full);

    /// How many volume textures are alive now, for tests and statistics.
    [[nodiscard]] size_t sharedVolumeTextureCount();
}
