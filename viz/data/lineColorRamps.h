//
// Colour ramps shared by the two line representations.
//
// Tubes want a TransferFunction1D and wide lines want a function returning an
// engine colour, so a ramp defined in one place has to be readable as both.
// The stops are the single source of truth; the two accessors are views of it.
//

#pragma once

#include <vector>

#include "transferFunction.h"

namespace vis
{
    namespace colorRamps
    {
        /**
         * Rotation rate in a vortex: deep blue where the fluid barely turns,
         * through royal blue and turquoise, to amber where it turns fastest.
         *
         * Matched to the figure at the head of OpenAI's Navier-Stokes post, where
         * orange marks faster angular rotation and teal slower. The pale band near
         * the top is what keeps the two ends from meeting as a hard seam, and it
         * lands where the rotation rate crosses from the outer swirl into the core.
         *
         * These are base colours for a lit surface, and a lit tube against a dark
         * ground loses most of its lower half to shadow. That is why even the cold
         * end is a saturated blue rather than a navy: a stop dark enough to look
         * right on a swatch disappears entirely once it is shaded.
         */
        inline const std::vector<TFStop>& vortexRateStops()
        {
            static const std::vector<TFStop> stops = {
                {0.00f, {0.098f, 0.267f, 0.639f, 1.0f}},   // deep blue
                {0.18f, {0.114f, 0.451f, 0.878f, 1.0f}},   // royal blue
                {0.38f, {0.129f, 0.667f, 0.910f, 1.0f}},   // blue-cyan
                {0.56f, {0.271f, 0.878f, 0.949f, 1.0f}},   // cyan
                {0.70f, {0.580f, 0.945f, 0.941f, 1.0f}},   // turquoise
                {0.82f, {0.945f, 0.902f, 0.804f, 1.0f}},   // pale
                {0.91f, {0.976f, 0.769f, 0.322f, 1.0f}},   // amber
                {1.00f, {0.929f, 0.545f, 0.098f, 1.0f}},   // orange
            };
            return stops;
        }

        /// The same ramp as a transfer function, for the tube generator.
        inline TransferFunction1D vortexRate()
        {
            return TransferFunction1D(vortexRateStops(), "vortex-rate");
        }
    }
}
