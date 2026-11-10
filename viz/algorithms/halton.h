// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The Halton low-discrepancy sequence, for seeding: points that fill a domain evenly without the
// clumps of uniform random ones or the aliasing of a grid. A point's coordinates are the radical
// inverses of its index in co-prime bases, 2, 3 and 5 by convention for three dimensions.
//
#pragma once

#include <cstddef>

namespace vis
{
    /// The radical inverse of `index` in `base` (its base-`base` digits mirrored behind the
    /// point): the index-th Halton coordinate in that base, in [0, 1). Index 0 gives 0, so
    /// seeding usually starts at 1.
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
