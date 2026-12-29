// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// A volume too large for memory (volumeDetail.h), as an atlas of bricks of different levels: those
// the view and the look ask for (algorithms/brickSelection.h), read on another thread and drawn
// from coarser ones until they are there. Kept up to date by update().
//
// A second volume on the same grid, the next step of a series, can be there too, to be blended with
// or to take the first one's place at once. The two share the atlas, each with the same bricks.
//
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <unordered_set>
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
            std::shared_ptr<const VolumeDetail> next;   ///< Null, or one that alike() holds for.
            bool blending = false;              ///< `next` shows already: its bricks are read alongside, not after.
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

        /// On one grid: the two can be blended.
        [[nodiscard]] static bool alike(const VolumeDetail& a, const VolumeDetail& b);

        /// Asks for what the view needs and brings in what has been read; between frames, on the
        /// drawing thread.
        void update(const Want& want, visutwin::canvas::GraphicsDevice* device);

        /// As BrickedVolume::shown(): there from the first update on. `level` is that of the finest
        /// brick of the first volume, `dims` those of the full volume, `bricks` counts both volumes'; `domain` is not set.
        [[nodiscard]] const BrickedVolume::Shown* shown() const { return _held ? _held.get() : _shown.get(); }
        /// Bricks are still to come.
        [[nodiscard]] bool busy() const { return _stale || _held || _steps[0].missing + _steps[1].missing > 0; }

    private:
        class Loader;
        struct Slot
        {
            BrickId id;
            size_t step = 0;
            uint64_t used = 0;                  ///< The selection that last had it; 0: free.
        };
        struct Step
        {
            std::shared_ptr<const VolumeDetail> detail;     // null: none
            std::unique_ptr<Loader> loader;
            std::vector<std::vector<int32_t>> slotOf;       // by level and brick; -1: not in the atlas
            size_t missing = 0;
            bool asked = false;                             // the loader has the selection
        };

        [[nodiscard]] Vec3i layoutFor(bool two, size_t brickBytes, int maxSide) const;
        void makeAtlas(const Want& want, visutwin::canvas::GraphicsDevice* device);
        void setStep(size_t s, std::shared_ptr<const VolumeDetail> detail, size_t memory);
        void retire(std::unique_ptr<Loader> loader);
        void select(const Want& want);
        void ask(bool blending);
        void bringIn(visutwin::canvas::GraphicsDevice* device);
        [[nodiscard]] int32_t& slotOf(const size_t s, const BrickId& b) { return _steps[s].slotOf[size_t(b.level)][b.index]; }
        [[nodiscard]] size_t fixedSlots() const { return _two ? 2 * _fixed : _fixed; }
        void place(size_t s, uint32_t finest);
        void placeAll();
        [[nodiscard]] bool standsIn(const Slot& slot) const;
        void placeUnder(size_t s, const BrickId& b);
        void sendIndex(visutwin::canvas::GraphicsDevice* device);

        std::array<Step, 2> _steps;
        size_t _own = 0;                            // the first volume's; the other is the next one's
        std::vector<std::future<void>> _retired;    // loaders finishing their last brick
        VolumePrecision _asked = VolumePrecision::Full;
        size_t _budget = 0;
        bool _gaps = false;                         // in a step so far
        BrickTree _tree;                            // of what either step holds
        std::unique_ptr<BrickedVolume::Shown> _shown;
        /// The atlas before, drawn while a larger one takes what is in main memory, over some frames.
        std::unique_ptr<BrickedVolume::Shown> _held;
        std::shared_ptr<const VolumeDetail> _heldOf;

        Vec3i _layout{1, 1, 1};
        std::vector<Slot> _slots;
        bool _two = false;                          // each step has its fixed slots; else the first alone
        size_t _fixed = 0;                          // slots of the coarsest level, for each step
        bool _refill = false;                       // a new atlas has not yet taken all that is in main memory
        std::vector<uint8_t> _atlasTexels;          // only for engines that cannot write a part of a texture
        std::vector<uint8_t> _shows;                // of the finest bricks, under _look
        std::vector<float> _index;                  // PackedBricks::index, with a scale for the 1; a step after the other
        std::vector<uint8_t> _changedPlanes;        // of the index

        VolumeVisibility _look;
        BrickView _view;
        std::vector<BrickId> _wanted;
        std::unordered_set<uint64_t> _wantedKeys, _above;   // and those that hold one of them
        uint64_t _selection = 0;
        bool _changed = false;                      // the steps or the atlas did, since the selection
        bool _stale = false;                        // the view or look moved on since the selection
        std::chrono::steady_clock::time_point _selectedAt{}, _sentAt{};
    };
}
