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

#include "colormaps.h"
#include "transferFunction.h"

namespace vis::presets
{
    /// A transfer function through a colormap table's stops, evenly spaced, opaque.
    inline TransferFunction1D fromTable(const colormaps::Table& table, const char* name)
    {
        std::vector<TFStop> stops;
        stops.reserve(table.size());
        for (size_t i = 0; i < table.size(); ++i) {
            const auto& c = table[i];
            stops.push_back({static_cast<float>(i) / static_cast<float>(table.size() - 1), {c[0], c[1], c[2], 1.0f}});
        }
        return TransferFunction1D(std::move(stops), name);
    }
    /// Viridis: perceptually uniform sequential colormap (colormaps::kViridis, from matplotlib).
    inline TransferFunction1D viridis()
    {
        return fromTable(colormaps::kViridis, "viridis");
    }

    /// Plasma: perceptually uniform sequential colormap (colormaps::kPlasma, from matplotlib).
    inline TransferFunction1D plasma()
    {
        return fromTable(colormaps::kPlasma, "plasma");
    }

    /// Inferno: perceptually uniform sequential colormap (colormaps::kInferno, from matplotlib).
    inline TransferFunction1D inferno()
    {
        return fromTable(colormaps::kInferno, "inferno");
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
