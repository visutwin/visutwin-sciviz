// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// GPU marching cubes (GpuMarchingCubes) must match the CPU extractors on the sphere |p| = 0.5,
// including orientation: by default surfaces face lower values (inward here), and each triangle's
// CCW front must agree with its normals.

// This executable's metal-cpp implementation unit.
#ifdef VISUTWIN_HAS_METAL
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define MTK_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include <QuartzCore/QuartzCore.hpp>
#endif

#include <SDL3/SDL.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "platform/graphics/graphicsDeviceCreate.h"

#include "support/check.h"
#include "viz/algorithms/gpuMarchingCubes.h"
#include "viz/algorithms/marchingCubes.h"

using namespace visutwin::canvas;
using namespace vis;
using namespace vis::test;

namespace
{
    constexpr int N = 33;

    struct Facing
    {
        size_t triangles = 0;
        float normalsOutward = 0.0f;   // share of vertex normals pointing away from the origin
        float facesOutward = 0.0f;     // share of counter-clockwise fronts facing away from it
        bool agree = false;            // every triangle with an area faces as its normals point
        float radiusError = 1.0f;      // largest distance of a vertex from the sphere
    };

    // Unindexed 56-byte vertices: position (3 floats) at 0, normal (3) at 12.
    Facing facing(const uint8_t* bytes, const uint32_t vertexCount)
    {
        Facing f;
        f.triangles = vertexCount / 3;
        size_t normalsOut = 0, facesOut = 0, disagree = 0;
        float worst = 0.0f;
        auto read = [&](const uint32_t i, float out[6]) { std::memcpy(out, bytes + static_cast<size_t>(i) * 56, 24); };
        for (uint32_t t = 0; t < f.triangles; ++t) {
            float a[6], b[6], c[6];
            read(3 * t, a);
            read(3 * t + 1, b);
            read(3 * t + 2, c);
            for (const float* v : {a, b, c}) {
                normalsOut += v[0] * v[3] + v[1] * v[4] + v[2] * v[5] > 0.0f ? 1 : 0;
                worst = std::max(worst, std::abs(std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) - 0.5f));
            }
            const float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
            const float e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
            const float n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
            if (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] < 1e-14f) {
                continue;
            }
            facesOut += n[0] * a[0] + n[1] * a[1] + n[2] * a[2] > 0.0f ? 1 : 0;
            disagree += n[0] * a[3] + n[1] * a[4] + n[2] * a[5] > 0.0f ? 0 : 1;
        }
        f.normalsOutward = vertexCount ? static_cast<float>(normalsOut) / static_cast<float>(vertexCount) : 0.0f;
        f.facesOutward = f.triangles ? static_cast<float>(facesOut) / static_cast<float>(f.triangles) : 0.0f;
        f.agree = f.triangles > 0 && disagree == 0;
        f.radiusError = worst;
        return f;
    }

    Facing extract(GpuMarchingCubes& gpu, const Volume3D& volume, const bool flip)
    {
        MarchingCubesParams params;
        params.isovalue = 0.5f;
        params.flipNormals = flip;
        const IsosurfaceBridgeResult result = gpu.extract(volume, params);
        if (!result.vertexBuffer) {
            return {};
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(result.vertexBuffer->numBytes()));
        if (!result.vertexBuffer->read(0, bytes.size(), bytes.data())) {
            return {};
        }
        return facing(bytes.data(), static_cast<uint32_t>(result.vertexBuffer->numVertices()));
    }
}

int main()
{
    std::cout << std::unitbuf;

    const Backend backend = defaultBackend();
    if (backend == Backend::Metal) {
        SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");
    }
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        std::cout << "  skipped: no video (" << SDL_GetError() << ")\n";
        return finish("gpu-marching-cubes");
    }
    SDL_Window* window = SDL_CreateWindow("gpu-marching-cubes", 64, 64,
        SDL_WINDOW_HIDDEN | (backend == Backend::Vulkan ? SDL_WINDOW_VULKAN : SDL_WINDOW_METAL));
    // The SDL renderer only supplies Metal's layer.
    SDL_Renderer* renderer = window && backend == Backend::Metal ? SDL_CreateRenderer(window, nullptr) : nullptr;
    GraphicsDeviceOptions options;
    options.backend = backend;
    options.window = window;
    options.swapChain = renderer ? SDL_GetRenderMetalLayer(renderer) : nullptr;
    const bool ready = window && (backend != Backend::Metal || options.swapChain);
    std::shared_ptr<GraphicsDevice> device = ready ? createGraphicsDevice(options) : nullptr;
    if (!check(device != nullptr, std::string("a ") + backendName(backend) + " device in a hidden window")) {
        return finish("gpu-marching-cubes");
    }

    Volume3D volume;
    volume.domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
    volume.resize({N, N, N});
    for (int z = 0; z < N; ++z) {
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                const float px = -1.0f + 2.0f * x / (N - 1), py = -1.0f + 2.0f * y / (N - 1), pz = -1.0f + 2.0f * z / (N - 1);
                volume.at(x, y, z) = std::sqrt(px * px + py * py + pz * pz);
            }
        }
    }
    volume.touch();

    {
        GpuMarchingCubes gpu(device.get());
        check(gpu.isAvailable(), "the kernel compiles");
        const Facing fallback = extract(gpu, volume, false);
        const Facing flipped = extract(gpu, volume, true);

        MarchingCubesParams cpuParams;
        cpuParams.isovalue = 0.5f;
        const size_t cpuTriangles = MarchingCubes::extract(volume, cpuParams).triangleCount();

        std::cout << "default\n";
        check(fallback.triangles == cpuTriangles, "as many triangles as the CPU marching cubes (" +
            std::to_string(fallback.triangles) + " and " + std::to_string(cpuTriangles) + ")");
        check(fallback.radiusError < 0.02f, "on the sphere of radius 0.5");
        check(fallback.normalsOutward == 0.0f, "normals toward lower values: into the sphere");
        check(fallback.facesOutward == 0.0f, "fronts the same way (" + std::to_string(fallback.facesOutward) +
            " face out)");
        check(fallback.agree, "every triangle facing as its normals point");

        std::cout << "\nflipped\n";
        check(flipped.normalsOutward == 1.0f, "normals toward higher values: out of the sphere");
        check(flipped.facesOutward == 1.0f, "fronts the same way (" + std::to_string(flipped.facesOutward) +
            " face out)");
        check(flipped.agree, "every triangle facing as its normals point");

        std::cout << "\nmissing samples\n";
        // A slab of the sphere's far side is missing: neither extractor draws a surface through it.
        Volume3D holed = volume;
        holed.markMissing([&, i = size_t{0}](float) mutable {
            const size_t z = i++ / (static_cast<size_t>(holed.dims[0]) * static_cast<size_t>(holed.dims[1]));
            return z >= static_cast<size_t>(holed.dims[2]) * 2 / 3;
        });
        const size_t cpuHoled = MarchingCubes::extract(holed, cpuParams).triangleCount();
        const Facing gapped = extract(gpu, holed, false);
        check(cpuHoled > 0 && cpuHoled < cpuTriangles, "the CPU surface loses the triangles of the missing slab");
        check(gapped.triangles == cpuHoled, "and the GPU one loses the same (" + std::to_string(gapped.triangles) + " and " +
            std::to_string(cpuHoled) + ")");
        check(gapped.radiusError < 0.02f && gapped.normalsOutward == 0.0f,
            "what is left is on the sphere, its normals not bent by the gap");
    }

    device.reset();
    if (renderer) {
        SDL_DestroyRenderer(renderer);
    }
    SDL_DestroyWindow(window);
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
    return finish("gpu-marching-cubes");
}
