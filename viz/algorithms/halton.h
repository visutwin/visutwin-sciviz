// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Halton low-discrepancy sequence for seeding: even coverage without random clumps or grid aliasing.
//
#pragma once

#include <cstddef>

namespace vis
{
    /// The index-th Halton coordinate in `base`, in [0, 1). Index 0 gives 0, so seeding starts at 1.
    inline float halton(size_t index, const int base)
    {
        const auto b = static_cast<size_t>(base);
        float f = 1.0f;
        float r = 0.0f;
        while (index > 0) {
            f /= static_cast<float>(base);
            r += f * static_cast<float>(index % b);
            index /= b;
        }
        return r;
    }
}
