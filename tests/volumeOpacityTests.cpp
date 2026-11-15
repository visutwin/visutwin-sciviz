// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// The opacity functions of a volume rendering, apart from any GPU (data/transferFunction.h's
// OpacityFunction1D, rendering/volumeOpacity.h): a function's value between and beyond its stops,
// the table a lookup texture holds of it, gradient opacity's ramp, and a volume's largest
// gradient, which must be what the raymarch shader measures: the difference of the samples a
// voxel either side, over two voxels' width, in the volume's values for each unit of its box.

#include <cmath>
#include <iostream>
#include <limits>

#include "support/check.h"
#include "viz/rendering/volumeOpacity.h"
#include "viz/types/gridHelpers3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    template <class F>
    Volume3D volumeOf(const Vec3i dims, const Domain3D& box, F&& f)
    {
        Volume3D v;
        v.domain = box;
        v.resize(dims);
        for (int z = 0; z < dims[2]; ++z)
            for (int y = 0; y < dims[1]; ++y)
                for (int x = 0; x < dims[0]; ++x) {
                    v.at(x, y, z) = f(Vec3f{box.min[0] + box.extentX() * x / (dims[0] - 1), box.min[1] + box.extentY() * y / (dims[1] - 1),
                        box.min[2] + box.extentZ() * z / (dims[2] - 1)});
                }
        v.touch();
        return v;
    }
}

int main()
{
    std::cout << "an opacity function\n";
    {
        const OpacityFunction1D f({{0.8f, 1.0f}, {0.2f, 0.0f}, {0.5f, 0.6f}, {std::numeric_limits<float>::quiet_NaN(), 0.3f}});
        check(f.stops().size() == 3 && f.stops()[0].position == 0.2f && f.stops()[2].position == 0.8f,
            "stops are kept in order of position; one that is not a number is dropped");
        check(f.sample(0.2f) == 0.0f && f.sample(0.5f) == 0.6f && f.sample(0.8f) == 1.0f, "at a stop it is the stop's opacity");
        check(near(f.sample(0.35f), 0.3f, 1e-6f) && near(f.sample(0.65f), 0.8f, 1e-6f), "linear between two stops");
        check(f.sample(-3.0f) == 0.0f && f.sample(7.0f) == 1.0f, "the first and the last hold beyond them");
        check(OpacityFunction1D().sample(0.3f) == 1.0f && OpacityFunction1D().empty(), "with no stops it is 1 everywhere");
        const OpacityFunction1D step({{0.5f, 0.0f}, {0.5f, 1.0f}});
        check(step.sample(0.49f) == 0.0f && step.sample(0.51f) == 1.0f, "two stops at one position make a step");

        const auto table = opacityTable(f, 0.0f, 1.0f, 11);
        check(table.size() == 11 && table[0] == 0.0f && near(table[5], 0.6f, 1e-6f) && table[10] == 1.0f && near(table[3], 0.2f, 1e-6f),
            "a table of it: entry i at i / (count - 1) of the way from lo to hi");
        const auto shifted = opacityTable(OpacityFunction1D({{100.0f, 0.0f}, {200.0f, 1.0f}}), 100.0f, 300.0f, 5);
        check(shifted[0] == 0.0f && near(shifted[1], 0.5f, 1e-6f) && shifted[2] == 1.0f && shifted[4] == 1.0f,
            "over any span: a function at data values laid across a window");
        const auto held = opacityTable(OpacityFunction1D({{0.0f, -2.0f}, {1.0f, 5.0f}}), 0.0f, 1.0f, 3);
        check(held[0] == 0.0f && held[2] == 1.0f, "opacities are held to 0..1");
    }

    std::cout << "\ngradient opacity's ramp\n";
    {
        const auto ramp = gradientOpacityRamp(0.1f, 0.5f);
        check(ramp.sample(0.0f) == 0.0f && ramp.sample(0.1f) == 0.0f && near(ramp.sample(0.3f), 0.5f, 1e-6f) && ramp.sample(0.5f) == 1.0f &&
                  ramp.sample(1.0f) == 1.0f,
            "nothing up to low, all from high, linear between");
        const auto step = gradientOpacityRamp(0.4f, 0.4f);
        check(step.sample(0.39f) == 0.0f && step.sample(0.41f) == 1.0f, "high not above low: a step at low");
        const auto all = gradientOpacityRamp(0.0f, 0.0f);
        check(all.sample(0.001f) == 1.0f, "both 0: everything with any gradient keeps its opacity");
    }

    std::cout << "\na volume's largest gradient\n";
    {
        // 3x - 4z over a box 2 x 5 x 4: the gradient is (3, 0, -4), 5 long, everywhere.
        const Domain3D box{{-1.0f, 0.0f, 1.0f}, {1.0f, 5.0f, 5.0f}};
        const Volume3D linear = volumeOf({9, 6, 17}, box, [](const Vec3f& p) { return 3.0f * p[0] - 4.0f * p[2]; });
        check(near(volumeGradientMax(linear), 5.0f, 1e-3f), "a linear field's is its gradient, whatever the box and the sample counts");
        // The faces see half of it, as a clamped texture gives the raymarch: never more.
        const Volume3D thin = volumeOf({2, 2, 2}, {{0, 0, 0}, {1, 1, 1}}, [](const Vec3f& p) { return p[0]; });
        check(near(volumeGradientMax(thin), 0.5f, 1e-5f), "two samples across: the one-sided difference over two voxels' width");

        // A ball's edge 0.25 wide from 1 to 0: about 4 at its steepest, 0 inside and out.
        const Volume3D ball = volumeOf({65, 65, 65}, {{-1, -1, -1}, {1, 1, 1}}, [](const Vec3f& p) {
            return std::clamp((0.75f - vecmath::length(p)) / 0.25f, 0.0f, 1.0f);
        });
        const float steepest = volumeGradientMax(ball);
        check(steepest > 3.6f && steepest <= 4.0f + 1e-3f, "a ball's is its edge's slope");
        setMaxThreads(1);
        check(volumeGradientMax(ball) == steepest, "the same on one thread");
        setMaxThreads(0);

        Volume3D spiked = linear;
        spiked.at(4, 3, 8) = 1.0e6f;
        check(volumeGradientMax(spiked) > 1.0e4f, "a spike raises it");
        spiked.markMissing(1.0e6f);
        check(near(volumeGradientMax(spiked), 5.0f, 1e-3f), "marked missing, the differences that touch it are left out");
        check(volumeGradientMax(volumeOf({9, 9, 9}, {{0, 0, 0}, {1, 1, 1}}, [](const Vec3f&) { return 2.0f; })) == 0.0f &&
                  volumeGradientMax(Volume3D{}) == 0.0f,
            "an even field and an empty volume have none");
    }

    return finish("volume-opacity");
}
