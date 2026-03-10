//
// Preset transfer functions for scientific visualization.
//
// Each preset returns a TransferFunction1D with carefully chosen color stops.
// The stop values approximate well-known scientific colormaps from matplotlib,
// Inviwo, and ParaView.
//
// Available presets:
//   viridis    - perceptually uniform, blue→green→yellow (default for scientific viz)
//   plasma     - perceptually uniform, purple→orange→yellow
//   inferno    - perceptually uniform, black→purple→orange→yellow
//   coolwarm   - diverging, blue→white→red (centered at 0.5)
//   rainbow    - classic spectral, blue→cyan→green→yellow→red
//   heat       - sequential, blue→cyan→green→yellow→red (4-stop, matches legacy)
//   grayscale  - linear black→white
//   turbo      - improved rainbow, dark blue→cyan→green→yellow→red→dark red
//

#pragma once

#include "transferFunction.h"

namespace vis::presets
{
    /// Viridis: perceptually uniform sequential colormap.
    /// Approximated with 9 control points sampled from the matplotlib viridis LUT.
    inline TransferFunction1D viridis()
    {
        return TransferFunction1D({
            {0.000f, {0.267f, 0.005f, 0.329f, 1.0f}},  // dark purple
            {0.125f, {0.283f, 0.141f, 0.458f, 1.0f}},  // purple
            {0.250f, {0.254f, 0.265f, 0.530f, 1.0f}},  // blue-purple
            {0.375f, {0.207f, 0.372f, 0.553f, 1.0f}},  // teal
            {0.500f, {0.128f, 0.492f, 0.521f, 1.0f}},  // dark teal
            {0.625f, {0.148f, 0.614f, 0.413f, 1.0f}},  // green
            {0.750f, {0.360f, 0.722f, 0.261f, 1.0f}},  // yellow-green
            {0.875f, {0.666f, 0.806f, 0.098f, 1.0f}},  // yellow-green
            {1.000f, {0.993f, 0.906f, 0.144f, 1.0f}},  // yellow
        }, "viridis");
    }

    /// Plasma: perceptually uniform sequential colormap.
    /// Approximated with 9 control points sampled from matplotlib plasma.
    inline TransferFunction1D plasma()
    {
        return TransferFunction1D({
            {0.000f, {0.050f, 0.030f, 0.528f, 1.0f}},  // dark blue-purple
            {0.125f, {0.294f, 0.012f, 0.631f, 1.0f}},  // purple
            {0.250f, {0.491f, 0.012f, 0.658f, 1.0f}},  // magenta-purple
            {0.375f, {0.647f, 0.107f, 0.575f, 1.0f}},  // magenta
            {0.500f, {0.779f, 0.236f, 0.448f, 1.0f}},  // pink-red
            {0.625f, {0.882f, 0.370f, 0.313f, 1.0f}},  // orange-red
            {0.750f, {0.951f, 0.521f, 0.172f, 1.0f}},  // orange
            {0.875f, {0.986f, 0.697f, 0.025f, 1.0f}},  // yellow-orange
            {1.000f, {0.940f, 0.975f, 0.131f, 1.0f}},  // yellow
        }, "plasma");
    }

    /// Inferno: perceptually uniform sequential colormap.
    /// Approximated with 9 control points sampled from matplotlib inferno.
    inline TransferFunction1D inferno()
    {
        return TransferFunction1D({
            {0.000f, {0.001f, 0.001f, 0.014f, 1.0f}},  // near-black
            {0.125f, {0.120f, 0.047f, 0.282f, 1.0f}},  // dark purple
            {0.250f, {0.316f, 0.072f, 0.429f, 1.0f}},  // purple
            {0.375f, {0.508f, 0.099f, 0.393f, 1.0f}},  // magenta-purple
            {0.500f, {0.686f, 0.163f, 0.287f, 1.0f}},  // red-magenta
            {0.625f, {0.843f, 0.288f, 0.154f, 1.0f}},  // orange-red
            {0.750f, {0.949f, 0.460f, 0.029f, 1.0f}},  // orange
            {0.875f, {0.985f, 0.697f, 0.081f, 1.0f}},  // yellow-orange
            {1.000f, {0.988f, 0.998f, 0.645f, 1.0f}},  // pale yellow
        }, "inferno");
    }

    /// Coolwarm: diverging colormap centered at 0.5.
    /// Blue (cold) → White (neutral) → Red (warm).
    inline TransferFunction1D coolwarm()
    {
        return TransferFunction1D({
            {0.000f, {0.230f, 0.299f, 0.754f, 1.0f}},  // cool blue
            {0.250f, {0.554f, 0.627f, 0.896f, 1.0f}},  // light blue
            {0.500f, {0.866f, 0.866f, 0.866f, 1.0f}},  // near-white
            {0.750f, {0.893f, 0.548f, 0.483f, 1.0f}},  // light red
            {1.000f, {0.706f, 0.016f, 0.150f, 1.0f}},  // warm red
        }, "coolwarm");
    }

    /// Rainbow: classic spectral colormap.
    /// Blue → Cyan → Green → Yellow → Red.
    inline TransferFunction1D rainbow()
    {
        return TransferFunction1D({
            {0.000f, {0.000f, 0.000f, 1.000f, 1.0f}},  // blue
            {0.250f, {0.000f, 1.000f, 1.000f, 1.0f}},  // cyan
            {0.500f, {0.000f, 1.000f, 0.000f, 1.0f}},  // green
            {0.750f, {1.000f, 1.000f, 0.000f, 1.0f}},  // yellow
            {1.000f, {1.000f, 0.000f, 0.000f, 1.0f}},  // red
        }, "rainbow");
    }

    /// Heat: blue → cyan → green → yellow → red (matches legacy heatTransferFunction).
    /// Identical to the original 4-segment heat colormap from tubeMeshGenerator.h.
    inline TransferFunction1D heat()
    {
        return TransferFunction1D({
            {0.000f, {0.000f, 0.000f, 1.000f, 1.0f}},  // blue
            {0.250f, {0.000f, 1.000f, 1.000f, 1.0f}},  // cyan
            {0.500f, {0.000f, 1.000f, 0.000f, 1.0f}},  // green
            {0.750f, {1.000f, 1.000f, 0.000f, 1.0f}},  // yellow
            {1.000f, {1.000f, 0.000f, 0.000f, 1.0f}},  // red
        }, "heat");
    }

    /// Grayscale: linear black → white.
    inline TransferFunction1D grayscale()
    {
        return TransferFunction1D({
            {0.0f, {0.0f, 0.0f, 0.0f, 1.0f}},
            {1.0f, {1.0f, 1.0f, 1.0f, 1.0f}},
        }, "grayscale");
    }

    /// Turbo: improved rainbow with better perceptual uniformity.
    /// Approximated with 9 control points from the Google turbo colormap.
    inline TransferFunction1D turbo()
    {
        return TransferFunction1D({
            {0.000f, {0.190f, 0.072f, 0.232f, 1.0f}},  // dark blue
            {0.125f, {0.121f, 0.342f, 0.801f, 1.0f}},  // blue
            {0.250f, {0.131f, 0.620f, 0.938f, 1.0f}},  // cyan-blue
            {0.375f, {0.170f, 0.837f, 0.637f, 1.0f}},  // cyan-green
            {0.500f, {0.424f, 0.948f, 0.297f, 1.0f}},  // green-yellow
            {0.625f, {0.739f, 0.932f, 0.125f, 1.0f}},  // yellow-green
            {0.750f, {0.948f, 0.745f, 0.140f, 1.0f}},  // orange
            {0.875f, {0.992f, 0.466f, 0.140f, 1.0f}},  // red-orange
            {1.000f, {0.480f, 0.015f, 0.010f, 1.0f}},  // dark red
        }, "turbo");
    }

    /// Get a preset by name (case-insensitive).
    /// Returns viridis as default if name is not recognized.
    inline TransferFunction1D byName(const std::string& name)
    {
        // Simple case-insensitive comparison
        auto lower = [](std::string s) {
            std::transform(s.begin(), s.end(), s.begin(),
                [](unsigned char c) { return std::tolower(c); });
            return s;
        };

        const auto n = lower(name);

        if (n == "viridis")   return viridis();
        if (n == "plasma")    return plasma();
        if (n == "inferno")   return inferno();
        if (n == "coolwarm")  return coolwarm();
        if (n == "rainbow")   return rainbow();
        if (n == "heat")      return heat();
        if (n == "grayscale") return grayscale();
        if (n == "turbo")     return turbo();

        return viridis();  // default
    }

    /// List all available preset names.
    inline std::vector<std::string> names()
    {
        return {"viridis", "plasma", "inferno", "coolwarm", "rainbow", "heat", "grayscale", "turbo"};
    }

}  // namespace vis::presets
