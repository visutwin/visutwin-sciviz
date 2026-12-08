// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Preset transfer functions approximating well-known colormaps (matplotlib, Inviwo, ParaView).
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

    inline TransferFunction1D viridis()
    {
        return fromTable(colormaps::kViridis, "viridis");
    }

    inline TransferFunction1D plasma()
    {
        return fromTable(colormaps::kPlasma, "plasma");
    }

    inline TransferFunction1D inferno()
    {
        return fromTable(colormaps::kInferno, "inferno");
    }

    /// Diverging, centred at 0.5.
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

    /// Matches the legacy 4-segment heat colormap.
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

    inline TransferFunction1D grayscale()
    {
        return TransferFunction1D({
            {0.0f, {0.0f, 0.0f, 0.0f, 1.0f}},
            {1.0f, {1.0f, 1.0f, 1.0f, 1.0f}},
        }, "grayscale");
    }

    /// Turbo (Google): 9-stop approximation.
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

    /// Case-insensitive; unknown names give viridis.
    inline TransferFunction1D byName(const std::string& name)
    {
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

    inline std::vector<std::string> names()
    {
        return {"viridis", "plasma", "inferno", "coolwarm", "rainbow", "heat", "grayscale", "turbo"};
    }

}  // namespace vis::presets
