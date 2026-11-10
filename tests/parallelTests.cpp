// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The parallel CPU algorithms against their serial runs. Each splits its work into contiguous
// chunks and joins the chunks' results in order, so a parallel run must give EXACTLY what a
// serial one (setMaxThreads(1)) gives: the same vertices in the same order, the same voxels, the
// same pixels. Then the loop itself (every index once, exceptions carried out) and a grid sampled
// from many threads at once.

#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "support/check.h"
#include "viz/algorithms/ftleComputer3d.h"
#include "viz/algorithms/glyphGenerator3d.h"
#include "viz/algorithms/marchingCubes.h"
#include "viz/algorithms/parallel.h"
#include "viz/algorithms/surfaceLIC.h"
#include "viz/generators/vectorFieldGenerators3d.h"
#include "viz/generators/volumeGenerators3d.h"
#include "viz/types/unstructuredGrid3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    template <class T>
    bool sameBytes(const std::vector<T>& a, const std::vector<T>& b)
    {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }

    /// f(serial) == f(parallel), with the result's comparison `same`.
    template <class F, class Same>
    bool serialEqualsParallel(F&& f, Same&& same)
    {
        setMaxThreads(1);
        const auto serial = f();
        setMaxThreads(0);
        const auto parallel = f();
        return same(serial, parallel);
    }
}

int main()
{
    std::cout << std::unitbuf;
    std::cout << "  (" << std::thread::hardware_concurrency() << " hardware threads)\n";

    std::cout << "the loop\n";
    {
        std::vector<std::atomic<int>> hits(100003);
        parallelFor(hits.size(), [&](const size_t i) { hits[i].fetch_add(1); });
        bool once = true;
        for (const auto& h : hits) {
            once = once && h.load() == 1;
        }
        check(once, "parallelFor visits every index exactly once");
        check(parallelThreads(100000) > 1 || std::thread::hardware_concurrency() == 1, "and uses several threads");
        bool thrown = false;
        try {
            parallelFor(1000, [](const size_t i) {
                if (i == 777) {
                    throw std::runtime_error("chunk failed");
                }
            });
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        check(thrown, "an exception in a chunk reaches the caller");
        setMaxThreads(1);
        check(parallelThreads(100000) == 1, "setMaxThreads(1) makes it serial");
        setMaxThreads(0);
    }

    std::cout << "\nsame results as serially\n";
    {
        const Domain3D domain{{-1, -1, -1}, {1, 1, 1}};
        const auto volume = volumeGenerators3d::makeTangle({48, 48, 48}, domain);
        MarchingCubesParams params;
        params.isovalue = 0.5f;   // the generator normalizes to [0, 1]
        check(serialEqualsParallel([&] { return MarchingCubes::extract(*volume, params); },
                  [](const IsosurfaceMesh& a, const IsosurfaceMesh& b) {
                      return !a.empty() && sameBytes(a.vertices, b.vertices) && sameBytes(a.indices, b.indices);
                  }),
            "marching cubes: the same vertices and triangles, in the same order");
    }
    {
        const Domain3D domain{{-1, -1, -1}, {1, 1, 1}};
        const auto field = fieldGenerators3d::makeTornado(domain);
        FTLEParams params;
        params.resolution = {20, 20, 20};
        params.integrationTime = 1.0f;
        check(serialEqualsParallel([&] { return FTLEComputer3D::compute(field, params).volume.data; },
                  [](const std::vector<float>& a, const std::vector<float>& b) { return !a.empty() && sameBytes(a, b); }),
            "FTLE: the same field, voxel for voxel");
    }
    {
        VelocityImage2D velocity;
        velocity.resize(96, 64);
        for (int y = 0; y < 64; ++y) {
            for (int x = 0; x < 96; ++x) {
                velocity.at(x, y) = {-(static_cast<float>(y) - 32.0f), static_cast<float>(x) - 48.0f};
            }
        }
        check(serialEqualsParallel([&] { return SurfaceLIC::compute(velocity, {}).data; },
                  [](const std::vector<float>& a, const std::vector<float>& b) { return !a.empty() && sameBytes(a, b); }),
            "LIC: the same image, pixel for pixel");
    }
    {
        VectorField3D field;
        field.domain = {{-1, -1, -1}, {1, 1, 1}};
        field.resize({12, 10, 9});
        for (int z = 0; z < 9; ++z) {
            for (int y = 0; y < 10; ++y) {
                for (int x = 0; x < 12; ++x) {
                    field.values[field.index(x, y, z)] = {static_cast<float>(y) - 5, static_cast<float>(x) - 6, 0.5f};
                }
            }
        }
        const auto run = [&] { return generateArrowGlyphs(field); };
        check(serialEqualsParallel(run, [](const GlyphMesh& a, const GlyphMesh& b) {
                  return a.glyphCount > 0 && a.glyphCount == b.glyphCount && sameBytes(a.vertices, b.vertices) &&
                         sameBytes(a.indices, b.indices);
              }),
            "arrow glyphs: the same mesh");
        GlyphPlacement zero;
        zero.stride = {0, 0, 0};
        check(generateArrowGlyphs(field, {}, zero).glyphCount == run().glyphCount,
            "a stride of 0 counts as 1 (it used to divide by zero, then loop forever)");
    }

    std::cout << "\na grid sampled from many threads\n";
    {
        // A row of 64 unit hexahedra whose value is x; its locator is built by whichever thread
        // samples first.
        UnstructuredScalarField3D grid;
        const int n = 64;
        for (int k = 0; k < 2; ++k) {
            for (int j = 0; j < 2; ++j) {
                for (int i = 0; i <= n; ++i) {
                    grid.positions.push_back({static_cast<float>(i), static_cast<float>(j), static_cast<float>(k)});
                    grid.values.push_back(static_cast<float>(i));
                }
            }
        }
        auto id = [n](const int i, const int j, const int k) { return static_cast<uint32_t>((k * 2 + j) * (n + 1) + i); };
        for (int c = 0; c < n; ++c) {
            grid.cells.push_back({CellType::Hexahedron, static_cast<uint32_t>(grid.connectivity.size())});
            for (const auto [i, j, k] : {std::array{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1},
                     {1, 1, 1}, {0, 1, 1}}) {
                grid.connectivity.push_back(id(c + i, j, k));
            }
        }
        grid.updateDomain();
        std::vector<float> got(20000);
        parallelFor(got.size(), [&](const size_t s) {
            got[s] = grid.sampleAt({0.01f + 63.98f * static_cast<float>(s) / static_cast<float>(got.size()), 0.5f, 0.5f});
        });
        bool exact = true;
        for (size_t s = 0; s < got.size(); ++s) {
            exact = exact && near(got[s], 0.01f + 63.98f * static_cast<float>(s) / static_cast<float>(got.size()), 1e-3f);
        }
        check(exact, "20000 concurrent samples of a fresh grid: its locator built once, every answer right");
    }

    return finish("parallel");
}
