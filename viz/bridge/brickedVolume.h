// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// A volume too large for one texture, as an atlas of the bricks that show under the current look
// (algorithms/volumeBricks.h) and an index of where each is. Kept up to date by update().
//
#pragma once

#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <vector>

#include "volumeEncoding.h"
#include "../rendering/volumeOccupancy.h"
#include "../volume.h"

namespace visutwin::canvas
{
    class GraphicsDevice;
    class Texture;
}

namespace vis
{
    struct BrickLevels;

    class BrickedVolume
    {
    public:
        struct Want
        {
            std::shared_ptr<const Volume3D> volume;
            VolumePrecision precision = VolumePrecision::Full;
            size_t budgetBytes = 0;             ///< For the atlas.
            VolumeVisibility look;
        };

        /// What to draw.
        struct Shown
        {
            std::shared_ptr<visutwin::canvas::Texture> atlas;   ///< Samples, encoded as `decode` says.
            std::shared_ptr<visutwin::canvas::Texture> index;   ///< PackedBricks::index, a texel for each brick.
            VolumeDecode decode{};
            VolumeDecode nextDecode{};          ///< Of the step blended towards (streamedBricks.h).
            int firstPlane = 0, nextPlane = 0;  ///< Of the index, along z: where each step's bricks begin.
            int planes = 1;                     ///< Of the index.
            VolumePrecision precision = VolumePrecision::Full;
            Domain3D domain{};
            Vec3i dims{2, 2, 2};                ///< Samples along each axis at the level drawn.
            Vec3i counts{1, 1, 1};              ///< Bricks along each axis.
            Vec3i atlasTexels{1, 1, 1};
            int level = 0;                      ///< Every 2^level-th sample of the volume.
            size_t bricks = 0;                  ///< In the atlas.
            size_t bytes = 0;
        };

        BrickedVolume();
        ~BrickedVolume();
        BrickedVolume(const BrickedVolume&) = delete;
        BrickedVolume& operator=(const BrickedVolume&) = delete;

        /// Makes the bricks over when the volume, the budget or the look asks for others; true when
        /// shown() changed. A large volume is cut on another thread and shown() stays as it was until
        /// that is done. A look needing no brick beyond those kept changes nothing.
        bool update(const Want& want, visutwin::canvas::GraphicsDevice* device);

        /// Null before the first bricks are there.
        [[nodiscard]] const Shown* shown() const { return _shown.get(); }
        /// Bricks are being made on another thread.
        [[nodiscard]] bool busy() const { return _packing.valid() || _uploading.valid(); }

    private:
        struct Packed;
        [[nodiscard]] bool wanted(const Want& want);
        void start(const Want& want, visutwin::canvas::GraphicsDevice* device);

        std::unique_ptr<Shown> _shown, _next;
        VolumeRangeGrid _ranges, _nextRanges;       // of the level shown, and which bricks are kept
        std::vector<uint8_t> _kept, _nextKept;
        std::shared_ptr<BrickLevels> _levels;       // of the volume cut last
        std::future<std::unique_ptr<Packed>> _packing;
        std::future<void> _uploading;

        // What was cut last.
        const Volume3D* _volume = nullptr;
        uint64_t _version = 0;
        VolumePrecision _precision = VolumePrecision::Full;
        size_t _budget = 0;
        VolumeVisibility _look;
    };
}
