// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// What a component's colours mean: the colours, the values at their two ends, and what those
// values measure. A component that colours by a value says it this way (VolumeRender::colorScale,
// TracedLines::colorScale), and a legend draws it (components/colorLegend.h).
//
#pragma once

#include <string>

#include "transferFunction.h"

namespace vis
{
    struct ColorScale
    {
        TransferFunction1D colors;  ///< From `min` at 0 to `max` at 1.
        float min = 0.0f;
        float max = 1.0f;
        std::string quantity;       ///< What the values measure; may be empty.
        std::string unit;           ///< May be empty.
        bool valid = false;         ///< False when nothing is coloured by a value now.
    };
}
