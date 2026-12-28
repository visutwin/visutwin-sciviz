// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// Light through a volume (volumeLightGrid.h), against exp(-depth) worked out by hand.

#include <cmath>
#include <iostream>
#include <vector>

#include "support/check.h"
#include "viz/rendering/volumeLightGrid.h"

using namespace vis;
using namespace vis::test;

namespace
{
    /// A 2 x 1 x 1 box of one value.
    Volume3D uniform(const float value)
    {
        Volume3D v;
        v.resize({9, 5, 5});
        v.domain = {{0, 0, 0}, {2, 1, 1}};
        std::fill(v.data.begin(), v.data.end(), value);
        return v;
    }

    float lit(const std::vector<float>& t, const Vec3i& cells, const int x, const int y, const int z, const size_t light = 0)
    {
        return t[((size_t(z) * size_t(cells[1]) + size_t(y)) * size_t(cells[0]) + size_t(x)) * kGridLights + light];
    }
}

int main()
{
    const Vec3f whole[2] = {{0, 0, 0}, {1, 1, 1}};
    const Vec3i cells = lightGridCells({2, 1, 1}, 32);
    std::cout << "extinction\n";
    const Volume3D v = uniform(0.5f);
    VolumeAbsorption look;
    look.volume = &v;
    look.density = 3.0f;
    const ExtinctionGrid grid = volumeExtinctionGrid({&look, 1}, {}, cells, whole[0], whole[1]);
    {
        check(cells == Vec3i{32, 16, 16}, "cubic cells");
        check(near(grid.at({0.5f, 0.5f, 0.5f}), 1.5f, 1.0e-5f) && grid.at({1.5f, 0.5f, 0.5f}) == 0.0f, "the ramp's opacity inside, none outside");
        VolumeAbsorption cut = look;
        cut.threshold = 0.5f;
        check(volumeExtinctionGrid({&cut, 1}, {}, cells, whole[0], whole[1]).empty(), "nothing at the threshold");
        const std::vector<float> table{0, 0, 0, 0, 0, 0, 0, 1};
        VolumeAbsorption tabled = look;
        tabled.transferTable = table;
        check(near(volumeExtinctionGrid({&tabled, 1}, {}, cells, whole[0], whole[1]).at({0.5f, 0.5f, 0.5f}), 1.5f, 1.0e-4f), "a table's alpha");
        const VolumeAbsorption two[2] = {look, look};
        check(near(volumeExtinctionGrid(two, {}, cells, whole[0], whole[1]).at({0.5f, 0.5f, 0.5f}), 3.0f, 1.0e-4f), "channels add");
        const Volume3D dim = uniform(0.0f);
        check(near(volumeExtinctionGrid({&look, 1}, {&dim, 0.0f, 1.0f, 0.5f}, cells, whole[0], whole[1]).at({0.5f, 0.5f, 0.5f}), 0.75f, 1.0e-4f),
            "a detail volume thins");
        const ExtinctionGrid clipped = volumeExtinctionGrid({&look, 1}, {}, cells, {0.5f, 0, 0}, whole[1]);
        check(clipped.at({0.25f, 0.5f, 0.5f}) == 0.0f && clipped.at({0.75f, 0.5f, 0.5f}) > 1.4f, "what is clipped away shadows nothing");
        Volume3D missing = uniform(0.5f);
        missing.missing.assign(missing.data.size(), 1);
        VolumeAbsorption none = look;
        none.volume = &missing;
        check(volumeExtinctionGrid({&none, 1}, {}, cells, whole[0], whole[1]).empty(), "nor does missing data");
    }

    std::cout << "\nlight\n";
    {
        GridLight sun;                          // from +x
        sun.toLight = {0.5f, 0.0f, 0.0f};       // a unit of distance is half the box
        GridLight lamp;                         // a unit past the box's top, over its middle
        lamp.directional = false;
        lamp.position = {0.5f, 2.0f, 0.5f};
        lamp.sideLength = {2.0f, 1.0f, 1.0f};
        const GridLight lights[2] = {sun, lamp};
        const auto t = lightTransmittance(grid, lights);
        bool right = true;
        for (int x = 0; x < cells[0]; ++x) {
            const float distance = 2.0f * (1.0f - (float(x) + 0.5f) / 32.0f);
            right = right && near(lit(t, cells, x, 8, 8), std::exp(-1.5f * distance), 0.01f);
        }
        check(right, "a directional light fades as exp(-extinction * distance) along its way");
        check(near(lit(t, cells, 16, 15, 8, 1), std::exp(-1.5f / 32.0f), 0.01f) && near(lit(t, cells, 16, 0, 8, 1), std::exp(-1.5f * 31.0f / 32.0f), 0.02f),
            "a lamp's fades only inside the box");
        check(lit(t, cells, 3, 3, 3, 2) == 1.0f, "a light there is none of: 1");
        lamp.position = {0.5f, 0.5f, 0.5f};
        const auto within = lightTransmittance(grid, {&lamp, 1});
        check(lit(within, cells, 16, 8, 8) > 0.9f && near(lit(within, cells, 0, 8, 8), std::exp(-1.5f * (31.0f / 32.0f)), 0.03f),
            "one inside the box is met where it is");
        const ExtinctionGrid clear = volumeExtinctionGrid({}, {}, cells, whole[0], whole[1]);
        check(lit(lightTransmittance(clear, lights), cells, 0, 0, 0) == 1.0f, "an empty volume lets all through");
    }

    std::cout << "\nsurfaces and shadows\n";
    {
        Volume3D ramp = uniform(0.0f);
        for (size_t i = 0; i < ramp.data.size(); ++i) ramp.data[i] = float(i % 9) / 8.0f;    // x across the box
        VolumeAbsorption surface;
        surface.volume = &ramp;
        surface.density = 0.0f;
        surface.isosurface = true;
        surface.isovalue = 0.51f;
        surface.isoAlpha = 0.6f;
        const ExtinctionGrid layer = volumeExtinctionGrid({&surface, 1}, {}, cells, whole[0], whole[1]);
        GridLight sun;
        sun.toLight = {0.5f, 0.0f, 0.0f};
        const auto t = lightTransmittance(layer, {&sun, 1});
        check(near(lit(t, cells, 2, 8, 8), 0.4f, 0.03f) && lit(t, cells, 30, 8, 8) == 1.0f, "light past an isosurface is what its opacity leaves");

        const auto texel = [](const BoxShadow& s, const size_t face, const size_t x, const size_t y) { return s.lost[(face * 17 + y) * 17 + x]; };
        const BoxShadow thrown = lightBoxShadow(grid, sun, 17);
        check(thrown.faces == std::array<bool, 6>{true, false, false, false, false, false} && near(texel(thrown, 0, 8, 8), 1.0f - std::exp(-3.0f), 0.01f) &&
                  texel(thrown, 1, 8, 8) == 0.0f,
            "its shadow: what is lost through the box, on the face the light leaves by");
        GridLight slanted;
        slanted.toLight = {0.3f, 0.4f, 0.0f};
        const BoxShadow two = lightBoxShadow(grid, slanted, 17);
        check(two.faces == std::array<bool, 6>{true, false, true, false, false, false} && texel(two, 0, 16, 8) < 0.02f &&
                  texel(two, 0, 0, 8) > 0.8f && near(texel(two, 0, 0, 8), texel(two, 2, 0, 8), 1.0e-5f),
            "a slanted one leaves by two, which agree along their edge");
        GridLight near1;
        near1.directional = false;
        near1.position = {0.5f, 0.5f, 0.5f};
        near1.sideLength = {2.0f, 2.0f, 2.0f};
        const BoxShadow around = lightBoxShadow(grid, near1, 17);
        check(around.faces == std::array<bool, 6>{true, true, true, true, true, true} && near(texel(around, 0, 8, 8), 1.0f - std::exp(-1.5f), 0.02f),
            "one inside the box throws it all around");
        near1.position = {0.5f, 3.0f, 0.5f};
        const BoxShadow above = lightBoxShadow(grid, near1, 17);
        check(above.faces == std::array<bool, 6>{true, true, true, false, true, true} && near(texel(above, 2, 8, 8), 1.0f - std::exp(-3.0f), 0.01f) &&
                  !above.empty() && lightBoxShadow(volumeExtinctionGrid({}, {}, cells, whole[0], whole[1]), near1, 17).empty(),
            "one above it, down and to the sides; an empty volume none");
    }
    return finish("volume-light-grid");
}
