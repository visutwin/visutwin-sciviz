// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Setters ignore non-finite input: a NaN in a cache key never compares equal, so it would rebuild every frame.
#pragma once

#include <cmath>

#include "core/math/vector3.h"

namespace vis::detail_components
{
    [[nodiscard]] inline bool finite(const visutwin::canvas::Vector3& v)
    {
        return std::isfinite(v.getX()) && std::isfinite(v.getY()) && std::isfinite(v.getZ());
    }
}
