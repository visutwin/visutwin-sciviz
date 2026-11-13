// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Where an axis is ticked and what the ticks say (viz/data/axisTicks.h): round numbers inside
// the range, labelled with as many digits as the step needs, a common power of a thousand taken
// out into the caption.

#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "support/check.h"
#include "viz/data/axisTicks.h"

using namespace vis;
using namespace vis::test;

namespace
{
    std::vector<std::string> labels(const AxisScale& scale)
    {
        std::vector<std::string> out;
        for (const auto& tick : scale.ticks) out.push_back(tick.label);
        return out;
    }

    using L = std::vector<std::string>;
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "round numbers in the range\n";
    {
        const auto unit = niceTicks(0.0, 1.0);
        check(labels(unit) == L{"0.0", "0.2", "0.4", "0.6", "0.8", "1.0"} && near(static_cast<float>(unit.step), 0.2f, 1e-6f) &&
                  unit.exponent == 0 && unit.decimals == 1,
            "0 to 1: every 0.2, one digit after the point, both ends kept though they are sums of the step");
        check(unit.ticks.front().position == 0.0f && unit.ticks.back().position == 1.0f &&
                  near(unit.ticks[2].position, 0.4f, 1e-6f),
            "each tick's position is its place along the range");
        check(labels(niceTicks(0.0, 100.0)) == L{"0", "20", "40", "60", "80", "100"}, "0 to 100: every 20, no point");
        check(labels(niceTicks(-1.0, 1.0)) == L{"-1.0", "-0.5", "0.0", "0.5", "1.0"}, "-1 to 1: every 0.5, and 0 is not \"-0.0\"");
        const auto kelvin = niceTicks(273.15, 310.0);
        check(labels(kelvin) == L{"280", "290", "300", "310"} && kelvin.ticks.front().position > 0.15f &&
                  kelvin.ticks.front().position < 0.2f,
            "273.15 to 310: the tens inside it; the range keeps its own ends, so the first tick is not at 0");
        check(labels(niceTicks(0.0, 1.0, 3)) == L{"0.0", "0.5", "1.0"} && labels(niceTicks(0.0, 1.0, 11)).size() == 11,
            "fewer or more ticks when asked for");
        check(labels(niceTicks(0.0, 7.0)) == L{"0", "2", "4", "6"}, "an end that is not a round number has no tick");
    }

    std::cout << "\nlarge and small numbers\n";
    {
        const auto pascal = niceTicks(0.0, 250000.0);
        check(labels(pascal) == L{"0", "50", "100", "150", "200", "250"} && pascal.exponent == 3,
            "0 to 250000: labels in thousands, the exponent 3 for the caption");
        check(near(static_cast<float>(pascal.ticks[1].value), 50000.0f, 1e-3f), "the ticks' values stay the axis's own numbers");
        const auto small = niceTicks(0.0, 0.004);
        check(labels(small) == L{"0", "1", "2", "3", "4"} && small.exponent == -3, "0 to 0.004: in thousandths, exponent -3");
        const auto mega = niceTicks(1.0e6, 3.0e6);
        check(labels(mega) == L{"1.0", "1.5", "2.0", "2.5", "3.0"} && mega.exponent == 6, "1e6 to 3e6: in millions");
        check(niceTicks(0.0, 9999.0).exponent == 0 && niceTicks(0.0, 0.05).exponent == 0,
            "four digits before the point, or one zero after it, are read as they are");
    }

    std::cout << "\nodd ranges\n";
    {
        const auto down = niceTicks(1.0, 0.0);
        check(labels(down) == L{"0.0", "0.2", "0.4", "0.6", "0.8", "1.0"} && down.ticks.front().position == 1.0f &&
                  down.ticks.back().position == 0.0f,
            "an axis running downward has the same ticks, their positions counted from its start");
        const auto one = niceTicks(5.0, 5.0);
        check(labels(one) == L{"5"} && one.step == 0.0, "a range of one value has that value as its one tick");
        check(niceTicks(0.0, std::numeric_limits<double>::infinity()).ticks.empty() &&
                  niceTicks(std::numeric_limits<double>::quiet_NaN(), 1.0).ticks.empty(),
            "a range that is not finite has none");
    }

    std::cout << "\ncaptions\n";
    {
        check(axisCaption("temperature", "K") == "temperature (K)", "a quantity and its unit");
        check(axisCaption("pressure", "Pa", 3) == "pressure (x10^3 Pa)", "with the exponent taken out of the labels");
        check(axisCaption("", "", -3) == "(x10^-3)" && axisCaption("density", "") == "density" && axisCaption("", "m/s") == "(m/s)" &&
                  axisCaption("", "").empty(),
            "whichever of the three there are");
    }
    return finish("axis-ticks");
}
