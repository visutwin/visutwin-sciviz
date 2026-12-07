// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Parallel CPU algorithms must give EXACTLY the serial (setMaxThreads(1)) result, since chunks
// are joined in order. Also checks the loop itself and concurrent grid sampling.

#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "support/check.h"
#include "viz/algorithms/flyingEdges3d.h"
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
        // Every chunk fails: one exception comes back, after all of them have run.
        std::atomic<int> ran{0};
        int caught = 0;
        try {
            parallelChunks(8, 8, [&](const unsigned c, size_t, size_t) {
                ++ran;
                throw std::runtime_error("chunk " + std::to_string(c));
            });
        } catch (const std::runtime_error&) {
            ++caught;
        }
        check(caught == 1 && ran == 8, "when every chunk fails, all still run and one exception is rethrown");
        // One fails: the others' work is done all the same.
        std::vector<int> done(64, 0);
        bool failed = false;
        try {
            parallelChunks(done.size(), 4, [&](const unsigned c, const size_t begin, const size_t end) {
                if (c == 2) {
                    throw std::logic_error("the third chunk");
                }
                for (size_t i = begin; i < end; ++i) done[i] = 1;
            });
        } catch (const std::logic_error&) {
            failed = true;
        }
        int finished = 0;
        for (const int d : done) finished += d;
        check(failed && finished == 48, "when one fails, the rest finish their part and the failure's type is kept");
        // The caller's own chunk failing does not leave the workers unjoined.
        bool first = false;
        std::atomic<int> others{0};
        try {
            parallelChunks(4, 4, [&](const unsigned c, size_t, size_t) {
                if (c == 0) {
                    throw std::runtime_error("the caller's chunk");
                }
                ++others;
            });
        } catch (const std::runtime_error&) {
            first = true;
        }
        check(first && others == 3, "the calling thread's own chunk may be the one that fails");
        bool none = true;
        parallelChunks(0, 4, [&](unsigned, size_t, size_t) { none = false; });
        check(none, "nothing to do: the body is not called");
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
        const auto sameMesh = [](const IsosurfaceMesh& a, const IsosurfaceMesh& b) {
            return !a.empty() && sameBytes(a.vertices, b.vertices) && sameBytes(a.indices, b.indices);
        };
        check(serialEqualsParallel([&] { return FlyingEdges::extract(*volume, params); }, sameMesh),
            "flying edges: the same vertices and triangles, in the same order");
        bool inRange = true;
        const IsosurfaceMesh joined = FlyingEdges::extract(*volume, params);
        for (const uint32_t i : joined.indices) inRange &= i < joined.vertices.size();
        check(inRange && joined.indices.size() % 3 == 0, "every index of the joined runs is a vertex of the mesh");
        // Gaps: cells touching a missing sample are skipped and their orphaned vertices dropped.
        auto gappy = volumeGenerators3d::makeTangle({40, 40, 64}, domain);
        gappy->missing.assign(gappy->data.size(), 0);
        for (size_t i = 0; i < gappy->missing.size(); i += 37) gappy->missing[i] = 1;
        gappy->touch();
        check(serialEqualsParallel([&] { return FlyingEdges::extract(*gappy, params); }, sameMesh),
            "and with missing samples");
        // A volume of few slabs (one run) and a flat one.
        const auto thin = volumeGenerators3d::makeTangle({48, 48, 3}, domain);
        check(serialEqualsParallel([&] { return FlyingEdges::extract(*thin, params); }, sameMesh), "and with too few slabs to split");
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
        // 64 unit hexahedra valued x; the locator is built lazily by whichever thread samples first.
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
        auto id = [](const int i, const int j, const int k) { return static_cast<uint32_t>((k * 2 + j) * (n + 1) + i); };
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
