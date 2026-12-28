// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// A volume too large for memory (volumeDetail.h), as an atlas of bricks of different levels: those
// the view and the look ask for (algorithms/brickSelection.h), read on another thread and drawn
// from coarser ones until they are there. Kept up to date by update().
//
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "brickedVolume.h"
#include "../algorithms/brickSelection.h"
#include "../volumeDetail.h"

namespace vis
{
    class StreamedBricks
    {
    public:
        struct Want
        {
            std::shared_ptr<const VolumeDetail> detail;
            VolumePrecision precision = VolumePrecision::Full;
            size_t budgetBytes = 0;             ///< For the atlas. The coarsest level always fits.
            size_t memoryBytes = 0;             ///< For bricks read before, in main memory.
            VolumeVisibility look;
            BrickView view;
        };

        StreamedBricks();
        ~StreamedBricks();
        StreamedBricks(const StreamedBricks&) = delete;
        StreamedBricks& operator=(const StreamedBricks&) = delete;

        /// Asks for what the view needs and brings in what has been read; between frames, on the
        /// drawing thread.
        void update(const Want& want, visutwin::canvas::GraphicsDevice* device);

        /// As BrickedVolume::shown(): there from the first update on. `level` is that of the finest
        /// brick, `dims` those of the full volume.
        [[nodiscard]] const BrickedVolume::Shown* shown() const { return _shown.get(); }
        /// Bricks are still to come.
        [[nodiscard]] bool busy() const { return _stale || _missing > 0; }

    private:
        class Loader;
        struct Slot
        {
            BrickId id;
            uint64_t used = 0;                  ///< The selection that last had it; 0: free.
        };

        void reset(const Want& want, visutwin::canvas::GraphicsDevice* device);
        void select(const Want& want);
        void bringIn(visutwin::canvas::GraphicsDevice* device);
        [[nodiscard]] int32_t& slotOf(const BrickId& b) { return _slotOf[size_t(b.level)][b.index]; }
        void place(uint32_t finest);
        void placeUnder(const BrickId& b);
        void sendIndex(visutwin::canvas::GraphicsDevice* device);

        std::shared_ptr<const VolumeDetail> _detail;
        VolumePrecision _asked = VolumePrecision::Full;
        size_t _budget = 0;
        BrickTree _tree;
        std::unique_ptr<BrickedVolume::Shown> _shown;
        std::unique_ptr<Loader> _loader;

        Vec3i _layout{1, 1, 1};
        std::vector<Slot> _slots;
        std::vector<std::vector<int32_t>> _slotOf;  // by level and brick; -1: not in the atlas
        size_t _fixed = 0;                          // slots of the coarsest level
        std::vector<uint8_t> _atlasTexels;          // only for engines that cannot write a part of a texture
        std::vector<uint8_t> _shows;                // of the finest bricks, under _look
        std::vector<float> _index;                  // PackedBricks::index, with a scale for the 1
        std::vector<uint8_t> _changedPlanes;        // of the index

        VolumeVisibility _look;
        BrickView _view;
        std::vector<BrickId> _wanted;
        uint64_t _selection = 0;
        size_t _missing = 0;
        bool _stale = false;                        // the view or look moved on since the selection
        std::chrono::steady_clock::time_point _selectedAt{}, _sentAt{};
    };
}
