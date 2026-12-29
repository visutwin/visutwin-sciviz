// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 29.12.2026
//
// Grids of upright columns too large for memory (weather and ocean models: a longitude and
// latitude for each column, a height or depth for each sample), read in parts as an even volume.
// The samples are those resampleToVolume() gives for the whole grid.
//
//   struct MySource : ColumnSource { ... };                      // sets dims, x and y
//   std::string error;
//   auto detail = columnVolume(std::make_shared<MySource>(), {}, Resampling::Linear, error);
//   auto volume = makeOverview(detail, 64'000'000);              // algorithms/volumeOverview.h
//
#pragma once

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "resampleGrid3d.h"
#include "../volumeDetail.h"

namespace vis
{
    struct ColumnSource
    {
        ColumnSource() = default;
        virtual ~ColumnSource() = default;
        ColumnSource(const ColumnSource&) = delete;
        ColumnSource& operator=(const ColumnSource&) = delete;

        /// Of the samples from `first` on, i fastest; false when they cannot be read. Missing values
        /// are NaN. Called from worker threads, possibly several at once.
        [[nodiscard]] virtual bool heights(const Vec3i& first, const Vec3i& count, std::span<double> out) const = 0;
        [[nodiscard]] virtual bool values(const Vec3i& first, const Vec3i& count, std::span<float> out) const = 0;

        Vec3i dims{0, 0, 0};
        std::vector<double> x, y;       ///< Of each column, i fastest, NaN for none. columnVolume() takes them.
        int layerDepth = 1;             ///< Layers best read together (a file's chunks).
        size_t atOnce = size_t{1} << 24;    ///< Samples held while going through the whole, twice over; a layer at least.
    };

    /// Where the columns of a grid stand in a volume, for the other steps of a series.
    struct ColumnLayout;

    /// Goes through the heights once. `dims` {0, 0, 0} picks as fine a volume as resampleDims() does
    /// without a cap. Null, with the reason in `error`, when heights cannot be read or neither rise
    /// nor fall throughout, or the columns do not make a grid.
    ///
    /// `layout` is set to the volume's. One given is kept to, box and all, when the columns stand
    /// where they did; the heights are then only looked at by makeOverview(), which is null when they
    /// have left the box: call again with `wider` for one that holds both. Heights that move a little
    /// from step to step so soon stay in one box.
    [[nodiscard]] std::shared_ptr<VolumeDetail> columnVolume(const std::shared_ptr<ColumnSource>& source, Vec3i dims, Resampling how,
        std::string& error, std::shared_ptr<const ColumnLayout>* layout = nullptr, bool wider = false);
}
