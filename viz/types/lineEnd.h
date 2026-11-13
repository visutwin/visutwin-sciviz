// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Why a traced line ends where it does. A tracer records one for each way it went from the seed
// (Polyline2D / Polyline3D: endBackward, endForward), so what was traced can be sorted by it:
// the lines that left the box apart from those that died in a stagnation point or simply ran out
// of steps.
//
#pragma once

#include <cstdint>

namespace vis
{
    enum class LineEnd : uint8_t
    {
        NotTraced = 0,  ///< This way was not asked for (or was skipped: a closed loop is its forward half alone).
        StepLimit,      ///< Every step allowed was taken; the line could have gone on.
        LeftDomain,     ///< The next point was outside the field's domain.
        SlowSample,     ///< The field there is slower than the tracer's minimum: it vanishes, or holds no data.
        Stalled,        ///< A step advanced too little to count (slopes cancelling near a stagnation point).
        Closed,         ///< The line came back to its seed and was closed there.
        TimeLimit,      ///< A pathline reached the end of the time it may span.
        SeedOutside     ///< The seed itself is outside the domain: there is no line.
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
