// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Why a traced line ends, recorded per direction from the seed (endBackward, endForward) so lines
// can be sorted by it.
//
#pragma once

#include <cstdint>

namespace vis
{
    enum class LineEnd : uint8_t
    {
        NotTraced = 0,  ///< Not requested, or skipped (a closed loop keeps only its forward half).
        StepLimit,      ///< The line could have gone on.
        LeftDomain,
        SlowSample,     ///< Slower than the tracer's minimum: vanishing field or no data.
        Stalled,        ///< Near a stagnation point.
        Closed,         ///< Returned to its seed.
        TimeLimit,      ///< A pathline used up its time span.
        SeedOutside     ///< No line at all.
    };

    [[nodiscard]] constexpr const char* lineEndName(const LineEnd end)
    {
        switch (end) {
            case LineEnd::NotTraced: return "notTraced";
            case LineEnd::StepLimit: return "stepLimit";
            case LineEnd::LeftDomain: return "leftDomain";
            case LineEnd::SlowSample: return "slowSample";
            case LineEnd::Stalled: return "stalled";
            case LineEnd::Closed: return "closed";
            case LineEnd::TimeLimit: return "timeLimit";
            case LineEnd::SeedOutside: return "seedOutside";
        }
        return "unknown";
    }
}
