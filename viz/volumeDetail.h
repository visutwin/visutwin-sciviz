// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// A volume too large for memory: a Volume3D holds a coarser one of the whole (the overview), and
// its `detail` reads the rest where it is kept, a box at a time. VolumeRender draws the detail the
// view needs; everything else works on the overview.
//
//   struct MyDetail : VolumeDetail { bool read(...) const override; };
//   auto detail = std::make_shared<MyDetail>();                  // sets dims and domain
//   auto volume = makeOverview(detail, 64'000'000);              // algorithms/volumeOverview.h
//
#pragma once

#include <span>
#include <vector>

#include "rendering/volumeOccupancy.h"
#include "volume.h"

namespace vis
{
    struct VolumeDetail
    {
        VolumeDetail() = default;
        virtual ~VolumeDetail() = default;
        VolumeDetail(const VolumeDetail&) = delete;
        VolumeDetail& operator=(const VolumeDetail&) = delete;

        /// The samples from `first` on, x fastest, missing ones NaN; false when they cannot be read.
        /// The box lies within dims. Called from worker threads, possibly several at once.
        [[nodiscard]] virtual bool read(const Vec3i& first, const Vec3i& count, std::span<float> out) const = 0;

        Vec3i dims{0, 0, 0};            ///< At full resolution.
        Domain3D domain{};
        int slabDepth = 1;              ///< Slices along z best read together (a file's chunks).
        bool nearest = false;           ///< Values name kinds: coarser samples are single ones, not means.

        // Filled in by makeOverview().
        VolumeRangeGrid ranges;         ///< Of each brick at full resolution, as brickRanges() has them.
        float min = 0.0f, max = 0.0f;
        bool gaps = false;              ///< Some samples are missing.
        /// The whole at the levels from `coarseLevel` on (levelDims), so that only finer bricks are read.
        int coarseLevel = 1;
        std::vector<Volume3D> coarse;

        [[nodiscard]] int levels() const { return coarseLevel + int(coarse.size()); }
    };
}
