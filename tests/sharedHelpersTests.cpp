// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The helpers that replaced viz's copies: the Halton sequence (six copies before) and the
// colormaps (three hand-written viridis approximations and the presets' own tables before). Each
// is checked against known values, and the presets against the tables they now read.

#include <cmath>
#include <iostream>

#include "support/check.h"
#include "viz/algorithms/halton.h"
#include "viz/data/colormaps.h"
#include "viz/data/transferFunctionPresets.h"

using namespace vis;
using namespace vis::test;

int main()
{
    std::cout << std::unitbuf;

    std::cout << "halton\n";
    check(halton(0, 2) == 0.0f && halton(1, 2) == 0.5f && halton(2, 2) == 0.25f && halton(3, 2) == 0.75f &&
              halton(4, 2) == 0.125f,
        "base 2: 0, 1/2, 1/4, 3/4, 1/8");
    check(near(halton(1, 3), 1.0f / 3, 1e-7f) && near(halton(2, 3), 2.0f / 3, 1e-7f) &&
              near(halton(3, 3), 1.0f / 9, 1e-7f) && near(halton(4, 3), 4.0f / 9, 1e-7f),
        "base 3: 1/3, 2/3, 1/9, 4/9");
    {
        bool inside = true;
        for (size_t i = 0; i < 10000; ++i) {
            for (const int base : {2, 3, 5}) {
                const float h = halton(i, base);
                inside = inside && h >= 0.0f && h < 1.0f;
            }
        }
        check(inside, "always in [0, 1)");
    }

    std::cout << "\ncolormaps\n";
    auto same = [](const Vec4f& c, const float r, const float g, const float b) {
        return near(c[0], r, 1e-3f) && near(c[1], g, 1e-3f) && near(c[2], b, 1e-3f) && c[3] == 1.0f;
    };
    // matplotlib's first and last entries.
    check(same(colormaps::viridis(0.0f), 0.267f, 0.0049f, 0.3294f) && same(colormaps::viridis(1.0f), 0.9932f, 0.9062f, 0.1439f),
        "viridis runs from matplotlib's dark violet to its yellow");
    check(same(colormaps::viridis(0.5f), 0.1276f, 0.5669f, 0.5506f), "through its teal at the middle");
    check(same(colormaps::plasma(0.0f), 0.0504f, 0.0298f, 0.528f) && same(colormaps::inferno(1.0f), 0.9884f, 0.9984f, 0.6449f),
        "plasma and inferno end as matplotlib's do");
    check(same(colormaps::viridis(-3.0f), 0.267f, 0.0049f, 0.3294f) && same(colormaps::viridis(7.0f), 0.9932f, 0.9062f, 0.1439f) &&
              same(colormaps::viridis(NAN), 0.267f, 0.0049f, 0.3294f),
        "values outside [0, 1] clamp, and NaN takes the low end");
    {
        bool agree = true;
        const auto tf = presets::viridis();
        for (int i = 0; i <= 100; ++i) {
            const float t = i / 100.0f;
            const Vec4f a = tf.sample(t);
            const Vec4f b = colormaps::viridis(t);
            agree = agree && near(a[0], b[0], 1e-5f) && near(a[1], b[1], 1e-5f) && near(a[2], b[2], 1e-5f);
        }
        check(agree, "the viridis preset is the same table");
    }

    return finish("shared-helpers");
}
