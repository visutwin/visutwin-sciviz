// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// One GPU upload of a volume for every component drawing it: the texture is found by the volume,
// its version and the device, and freed when its last holder lets go.
#pragma once

#include <cstddef>
#include <memory>

#include "volumeTexture3d.h"

namespace visutwin::canvas { class GraphicsDevice; }

namespace vis
{
    /// What missing samples upload as: far below any data, so a shader can tell them (and samples
    /// filtered against them) apart. Real data below -1e30 would read as missing.
    inline constexpr float kVolumeMissingValue = -3.0e38f;

    /// The volume's texture, clamped to its edges, missing samples as kVolumeMissingValue. Callers
    /// with the same volume at the same version on the same device get the same texture; hold the
    /// result for as long as it is drawn. Null for no or an invalid volume, or no device.
    /// The texture is shared: do not change its sampling.
    [[nodiscard]] std::shared_ptr<VolumeTexture3D> sharedVolumeTexture(const std::shared_ptr<const Volume3D>& volume,
        visutwin::canvas::GraphicsDevice* device);

    /// How many volume textures are alive now, for tests and statistics.
    [[nodiscard]] size_t sharedVolumeTextureCount();
}
