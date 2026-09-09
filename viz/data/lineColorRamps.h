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
         * Rotation rate in a vortex: teal where the fluid barely turns, deepening
         * through blue, to amber where it turns fastest.
         *
         * Matched to the figure at the head of OpenAI's Navier-Stokes post. Its
         * caption says orange marks faster angular rotation and TEAL slower, and
         * the image bears that out: measured by distance from the drawn axis, the
         * outermost trajectories there are 99% teal, the middle band blue, and the
         * warm tones appear only in the innermost band. Teal therefore belongs at
         * the cold end and blue in the middle, which is the opposite of the more
         * usual blue-to-cyan direction.
         *
         * The stop positions are set from the traced field rather than by eye.
         * With the colour range anchored between four and half a core radius, the
         * mean normalized value inside one core radius is 0.83, between one and
         * two it is 0.52, between two and three 0.14, and beyond three it pins at
         * zero. The warm stop therefore has to start below 0.8 or the core comes
         * out blue.
         *
         * The jump from deep blue into amber is abrupt on purpose. There is no
         * transitional band in the original either: the warm core simply sits
         * inside the blue coil, and the pale highlights on it are the lighting,
         * not a stop.
         *
         * These are base colours for a lit surface, and a lit tube against a dark
         * ground loses most of its lower half to shadow, so every stop is more
         * saturated than it would be on a swatch.
         */
        inline const std::vector<TFStop>& vortexRateStops()
        {
            static const std::vector<TFStop> stops = {
                {0.00f, {0.322f, 0.941f, 0.949f, 1.0f}},   // teal, slowest
                {0.18f, {0.157f, 0.784f, 0.929f, 1.0f}},   // teal-blue
                {0.40f, {0.114f, 0.478f, 0.878f, 1.0f}},   // royal blue
                {0.62f, {0.110f, 0.286f, 0.667f, 1.0f}},   // deep blue
                {0.74f, {0.898f, 0.541f, 0.114f, 1.0f}},   // amber
                {1.00f, {0.976f, 0.780f, 0.341f, 1.0f}},   // bright amber, fastest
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
