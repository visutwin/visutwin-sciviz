// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Marching squares (ContourExtractor3D::marchingSquares) on one cell, every configuration.
//
// The lookup table must match the corner bits the classification sets: a table written for
// another corner order cuts edges with no crossing, whose interpolated points then clamp to
// a cell corner. So each configuration is checked edge by edge: every edge whose two corners
// classify differently is cut exactly once, and no other edge is. The two saddles are
// checked for the side they resolve to: the inside corners join through the centre when the
// cell-centre average is inside, and are cut off separately when it is not.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "support/check.h"
#include "viz/algorithms/contourExtractor3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    // The edge of the unit cell a point lies on: 0 bottom, 1 right, 2 top, 3 left; -1 for a
    // corner or a point on no edge.
    int edgeOf(const Vec3f& p)
    {
        constexpr float e = 1e-5f;
        const bool x0 = std::abs(p[0]) < e, x1 = std::abs(p[0] - 1.0f) < e;
        const bool y0 = std::abs(p[1]) < e, y1 = std::abs(p[1] - 1.0f) < e;
        if ((x0 || x1) && (y0 || y1)) return -1;
        if (y0) return 0;
        if (x1) return 1;
        if (y1) return 2;
        if (x0) return 3;
        return -1;
    }

    // One cell with corners v0 (0,0), v1 (1,0), v2 (0,1), v3 (1,1): corner c is 1 when bit c
    // of `config` is set, 0 otherwise.
    SliceImage2D cell(const int config)
    {
        SliceImage2D slice;
        slice.resize(2, 2);
        for (int c = 0; c < 4; ++c) {
            const int x = c & 1, y = c >> 1;
            slice.at(x, y) = (config >> c) & 1 ? 1.0f : 0.0f;
            slice.positions[static_cast<size_t>(y) * 2 + x] = {float(x), float(y), 0.0f};
        }
        return slice;
    }
}

int main()
{
    std::cout << std::unitbuf;

    // Edge e joins these corners (the extractor's numbering).
    constexpr int edgeCorners[4][2] = {{0, 1}, {1, 3}, {2, 3}, {0, 2}};

    std::cout << "every configuration cuts exactly the edges with a crossing\n";
    for (const float iso : {0.4f, 0.6f}) {
        bool allOnEdges = true;
        bool allCutOnce = true;
        for (int config = 0; config < 16; ++config) {
            const auto segments = ContourExtractor3D::marchingSquares(cell(config), iso);
            int used[4] = {0, 0, 0, 0};
            for (const auto& s : segments) {
                const int a = edgeOf(s.a), b = edgeOf(s.b);
                if (a < 0 || b < 0) {
                    allOnEdges = false;
                    continue;
                }
                ++used[a];
                ++used[b];
            }
            for (int e = 0; e < 4; ++e) {
                const bool crossed = ((config >> edgeCorners[e][0]) & 1) != ((config >> edgeCorners[e][1]) & 1);
                if (used[e] != (crossed ? 1 : 0)) {
                    allCutOnce = false;
                    std::cout << "    config " << config << ", iso " << iso << ": edge " << e << " cut "
                              << used[e] << " times\n";
                }
            }
        }
        const std::string at = " (iso " + std::to_string(iso).substr(0, 3) + ")";
        check(allOnEdges, "every segment ends inside an edge, never at a corner" + at);
        check(allCutOnce, "every crossed edge is cut once and no other edge is" + at);
    }

    std::cout << "\nsaddles resolve by the cell-centre average\n";
    {
        // The pairs of edges a saddle's two segments join, smaller edge first.
        auto pairsOf = [](const std::vector<ContourExtractor3D::Segment>& segments) {
            std::vector<std::pair<int, int>> pairs;
            for (const auto& s : segments) {
                const int a = edgeOf(s.a), b = edgeOf(s.b);
                pairs.emplace_back(std::min(a, b), std::max(a, b));
            }
            std::sort(pairs.begin(), pairs.end());
            return pairs;
        };
        // {0,3} + {1,2} cut off corners v0 and v3; {0,1} + {2,3} cut off v1 and v2.
        const std::vector<std::pair<int, int>> cutV0V3{{0, 3}, {1, 2}};
        const std::vector<std::pair<int, int>> cutV1V2{{0, 1}, {2, 3}};

        // The centre average of a saddle of 0s and 1s is 0.5: inside at iso 0.4, outside at 0.6.
        check(pairsOf(ContourExtractor3D::marchingSquares(cell(6), 0.4f)) == cutV0V3,
            "v1, v2 inside, centre inside: they join, v0 and v3 are cut off");
        check(pairsOf(ContourExtractor3D::marchingSquares(cell(6), 0.6f)) == cutV1V2,
            "v1, v2 inside, centre outside: v1 and v2 are cut off on their own");
        check(pairsOf(ContourExtractor3D::marchingSquares(cell(9), 0.4f)) == cutV1V2,
            "v0, v3 inside, centre inside: they join, v1 and v2 are cut off");
        check(pairsOf(ContourExtractor3D::marchingSquares(cell(9), 0.6f)) == cutV0V3,
            "v0, v3 inside, centre outside: v0 and v3 are cut off on their own");
    }

    std::cout << "\ncontours of a known field\n";
    {
        // f(x, y) = x on a 5 x 5 grid over [0, 4]^2: the 1.5 contour is the line x = 1.5.
        SliceImage2D slice;
        slice.resize(5, 5);
        for (int y = 0; y < 5; ++y) {
            for (int x = 0; x < 5; ++x) {
                slice.at(x, y) = float(x);
                slice.positions[static_cast<size_t>(y) * 5 + x] = {float(x), float(y), 0.0f};
            }
        }
        ContourParams params;
        params.isovalues = {1.5f};
        const auto lines = ContourExtractor3D::extractContours(slice, params);
        bool onLine = lines.size() == 1;
        for (const auto& line : lines.lines) {
            for (const auto& p : line.points) {
                onLine = onLine && near(p[0], 1.5f, 1e-5f);
            }
        }
        check(onLine, "f = x gives one polyline, on x = 1.5");
        check(lines.size() == 1 && lines.lines[0].points.size() == 5 && !lines.lines[0].closed,
            "one open line through the four cells it crosses (five points)");
    }

    return finish("contour");
}
