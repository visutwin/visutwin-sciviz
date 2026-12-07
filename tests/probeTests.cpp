// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Probing a field (viz/algorithms/probe.h): the value at a point and along a line, where there
// is none, and the marker's shape.

#include <cmath>
#include <iostream>
#include <limits>

#include "support/check.h"
#include "viz/algorithms/probe.h"

using namespace vis;
using namespace vis::test;

int main()
{
    // x + 10 y over [0, 4] x [0, 2] x [0, 1] on 5 x 3 x 2 samples: linear, so read exactly.
    Volume3D volume;
    volume.domain = {{0.0f, 0.0f, 0.0f}, {4.0f, 2.0f, 1.0f}};
    volume.resize({5, 3, 2});
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 5; ++x) volume.at(x, y, z) = static_cast<float>(x) + 10.0f * static_cast<float>(y);
    volume.touch();

    ProbeSample s = probeAt(volume, {2.5f, 0.5f, 0.3f});
    check(s.valid && near(s.value, 7.5f, 1e-5f), "a point between samples: the value interpolated");
    check(probeAt(volume, {4.0f, 2.0f, 1.0f}).valid && near(probeAt(volume, {4.0f, 2.0f, 1.0f}).value, 24.0f, 1e-5f),
        "a corner of the box is in it");
    check(!probeAt(volume, {4.1f, 1.0f, 0.5f}).valid && !probeAt(volume, {2.0f, -0.1f, 0.5f}).valid &&
              probeAt(volume, {4.1f, 1.0f, 0.5f}).value == 0.0f,
        "outside the box: no value");
    check(!probeAt(volume, {std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.5f}).valid &&
              !probeAt(volume, {std::numeric_limits<float>::infinity(), 1.0f, 0.5f}).valid && !probeAt(Volume3D{}, {0, 0, 0}).valid,
        "a point that is not a number, or no volume: no value");

    ProbeProfile line = probeLine(volume, {0.0f, 1.0f, 0.5f}, {4.0f, 1.0f, 0.5f}, 9);
    check(line.samples.size() == 9 && line.validCount == 9 && near(line.length, 4.0f, 1e-6f) && near(line.samples[3].distance, 1.5f, 1e-6f) &&
              near(line.samples[3].value, 11.5f, 1e-5f),
        "a line across x: nine samples, each where and what it should be");
    check(near(line.min, 10.0f, 1e-5f) && near(line.max, 14.0f, 1e-5f) && near(line.mean, 12.0f, 1e-5f), "its least, largest and mean");
    check(probeLine(volume, {0, 0, 0}, {1, 0, 0}, 0).samples.size() == 2, "never fewer than the two ends");

    // The column x = 2 is missing.
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 3; ++y) volume.at(2, y, z) = std::numeric_limits<float>::quiet_NaN();
    volume.markMissing([](const float v) { return !std::isfinite(v); });
    line = probeLine(volume, {0.0f, 1.0f, 0.5f}, {4.0f, 1.0f, 0.5f}, 9);
    // At x = 1.5 and 2 the nearest sample is the missing one; at 2.5 it is the next.
    check(line.validCount == 7 && !line.samples[3].valid && !line.samples[4].valid && line.samples[4].value == 0.0f && line.samples[5].valid &&
              near(line.min, 10.0f, 1e-5f) && near(line.max, 14.0f, 1e-5f),
        "across missing samples: no value there, the rest read as before");
    const ProbeProfile through = probeLine(volume, {-2.0f, 1.0f, 0.5f}, {1.0f, 1.0f, 0.5f}, 4);
    check(through.validCount == 2 && !through.samples[0].valid && !through.samples[1].valid && through.samples[2].valid,
        "a line starting outside: valid from where it enters the box");
    const ProbeProfile nothing = probeLine(volume, {9, 9, 9}, {10, 9, 9}, 5);
    check(nothing.validCount == 0 && nothing.min == 0.0f && nothing.max == 0.0f && nothing.mean == 0.0f, "wholly outside: no values, zeros");

    // (3, 4 x, 0): length 5 at x = 1.
    VectorField3D field;
    field.domain = {{0.0f, 0.0f, 0.0f}, {2.0f, 1.0f, 1.0f}};
    field.resize({3, 2, 2});
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 3; ++x) field.at(x, y, z) = {3.0f, 4.0f * static_cast<float>(x), 0.0f};
    field.touch();
    s = probeAt(field, {1.0f, 0.5f, 0.5f});
    check(s.valid && near(s.value, 5.0f, 1e-5f) && near(s.vector[0], 3.0f, 1e-6f) && near(s.vector[1], 4.0f, 1e-6f),
        "a vector field: the vector, and its length as the value");
    const ProbeProfile speeds = probeLine(field, {0.0f, 0.5f, 0.5f}, {2.0f, 0.5f, 0.5f}, 3);
    check(near(speeds.min, 3.0f, 1e-5f) && near(speeds.max, std::sqrt(73.0f), 1e-4f) && !probeAt(field, {3.0f, 0.5f, 0.5f}).valid,
        "along a line through it; outside, no value");

    const GlyphTemplate ball = probeMarker({1, 2, 3}, {1, 2, 3}, false, 0.5f);
    bool onBall = !ball.positions.empty() && ball.positions.size() == ball.normals.size() && ball.indices.size() % 3 == 0;
    for (const Vec3f& p : ball.positions) {
        onBall &= near(std::hypot(p[0] - 1.0f, p[1] - 2.0f, p[2] - 3.0f), 0.5f, 1e-4f);
    }
    check(onBall, "a point's marker: a ball of the radius about it");
    const GlyphTemplate rod = probeMarker({0, 0, 0}, {0, 0, 2}, true, 0.5f);
    bool inRange = rod.positions.size() > 2 * ball.positions.size();
    float low = 0.0f, high = 0.0f;
    for (const uint32_t index : rod.indices) inRange &= index < rod.positions.size();
    for (const Vec3f& p : rod.positions) {
        low = std::min(low, p[2]);
        high = std::max(high, p[2]);
        inRange &= std::hypot(p[0], p[1]) <= 0.5f + 1e-4f;
    }
    check(inRange && near(low, -0.5f, 1e-4f) && near(high, 2.5f, 1e-4f), "a line's: a ball at each end and a rod between");
    check(probeMarker({0, 0, 0}, {0, 0, 0}, true, 0.5f).positions.size() == 2 * ball.positions.size(), "a line of no length: no rod");

    return finish("probe");
}
