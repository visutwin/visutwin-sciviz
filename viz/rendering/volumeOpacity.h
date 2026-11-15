// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// The numbers behind a volume rendering's opacity functions, apart from any GPU: an opacity
// function (OpacityFunction1D, data/transferFunction.h) sampled into the table a lookup texture
// holds, the ramp gradient opacity uses when no function is given, and how steep a volume gets
// (the range a gradient-opacity function spans).
//
// Gradient opacity scales a sample's opacity by a function of how fast the field changes there:
// low where it is even, high where it changes, so the insides of things go clear and the
// boundaries between them stay. Follows the scalar-opacity and gradient-opacity functions of
// VTK's vtkVolumeProperty; no VTK code is included.
//
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "../algorithms/parallel.h"
#include "../data/transferFunction.h"
#include "../volume.h"

namespace vis
{
    /// `function` at `count` places from `lo` to `hi`, the first at lo and the last at hi, each
    /// held to 0..1: entry i of a lookup table read at i / (count - 1).
    [[nodiscard]] inline std::vector<float> opacityTable(const OpacityFunction1D& function, const float lo, const float hi,
        const int count = 256)
    {
        std::vector<float> table(static_cast<size_t>(std::max(count, 1)));
        for (size_t i = 0; i < table.size(); ++i) {
            const float t = table.size() > 1 ? static_cast<float>(i) / static_cast<float>(table.size() - 1) : 0.0f;
            table[i] = std::clamp(function.sample(lo + (hi - lo) * t), 0.0f, 1.0f);
        }
        return table;
    }

    /// The function gradient opacity uses when none is given by hand: 0 up to `low`, 1 from
    /// `high`, linear between (a step at `low` when high is not above it).
    [[nodiscard]] inline OpacityFunction1D gradientOpacityRamp(const float low, const float high)
    {
        if (!(high > low)) {
            return OpacityFunction1D({{low, 0.0f}, {std::nextafter(low, low + 1.0f), 1.0f}});
        }
        return OpacityFunction1D({{low, 0.0f}, {high, 1.0f}});
    }

    /// The largest gradient magnitude of a volume, in its values for each unit of distance across
    /// its box: central differences between the samples either side (one-sided at the faces, as a
    /// clamped texture gives the raymarch), leaving out any that touches a missing or non-finite
    /// sample. 0 for a volume without two samples on some axis, or with no gradient to take.
    [[nodiscard]] inline float volumeGradientMax(const Volume3D& volume)
    {
        if (!volume.valid() || volume.dims[0] < 2 || volume.dims[1] < 2 || volume.dims[2] < 2) {
            return 0.0f;
        }
        const int nx = volume.dims[0], ny = volume.dims[1], nz = volume.dims[2];
        // As the raymarch measures it: the difference of the samples a voxel either side, over
        // two voxels' width.
        const float sx = static_cast<float>(nx - 1) / (2.0f * std::max(volume.domain.extentX(), 1.0e-30f));
        const float sy = static_cast<float>(ny - 1) / (2.0f * std::max(volume.domain.extentY(), 1.0e-30f));
        const float sz = static_cast<float>(nz - 1) / (2.0f * std::max(volume.domain.extentZ(), 1.0e-30f));
        auto present = [&volume](const size_t i) { return !volume.isMissing(i) && std::isfinite(volume.data[i]); };
        const unsigned chunks = parallelThreads(static_cast<size_t>(nz), 4);
        std::vector<float> largest(chunks, 0.0f);
        parallelChunks(static_cast<size_t>(nz), chunks, [&](const unsigned chunk, const size_t zBegin, const size_t zEnd) {
            float best = 0.0f;
            for (int z = static_cast<int>(zBegin); z < static_cast<int>(zEnd); ++z) {
                const int z0 = std::max(z - 1, 0), z1 = std::min(z + 1, nz - 1);
                for (int y = 0; y < ny; ++y) {
                    const int y0 = std::max(y - 1, 0), y1 = std::min(y + 1, ny - 1);
                    for (int x = 0; x < nx; ++x) {
                        const int x0 = std::max(x - 1, 0), x1 = std::min(x + 1, nx - 1);
                        const size_t around[6] = {volume.index(x0, y, z), volume.index(x1, y, z), volume.index(x, y0, z),
                            volume.index(x, y1, z), volume.index(x, y, z0), volume.index(x, y, z1)};
                        bool whole = true;
                        for (const size_t i : around) {
                            whole = whole && present(i);
                        }
                        if (!whole) {
                            continue;
                        }
                        const float gx = (volume.data[around[1]] - volume.data[around[0]]) * sx;
                        const float gy = (volume.data[around[3]] - volume.data[around[2]]) * sy;
                        const float gz = (volume.data[around[5]] - volume.data[around[4]]) * sz;
                        best = std::max(best, gx * gx + gy * gy + gz * gz);
                    }
                }
            }
            largest[chunk] = best;
        });
        return std::sqrt(*std::max_element(largest.begin(), largest.end()));
    }
}
