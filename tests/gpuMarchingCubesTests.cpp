// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The Metal marching cubes (the engine's MetalMarchingCubesPass, behind GpuMarchingCubes) on this
// machine's GPU, in a hidden window: it must extract the surface the CPU extractors do, facing
// the same way. Its output buffer is shared memory, so the vertices are read back as written.
//
// The volume is the distance from the origin over [-1, 1]^3, whose surface at 0.5 is the sphere
// of radius 0.5. By default a surface faces toward lower values (MarchingCubesParams::
// flipNormals), here into the sphere; flipped, out of it. Faces and normals must agree: a
// triangle's counter-clockwise front on the side its normals point.

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define MTK_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION

#include <SDL3/SDL.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>

#include <QuartzCore/QuartzCore.hpp>

#include "platform/graphics/graphicsDeviceCreate.h"
#include "platform/graphics/metal/metalGraphicsDevice.h"
#include "platform/graphics/metal/metalMarchingCubesPass.h"

#include "support/check.h"
#include "viz/algorithms/marchingCubes.h"
#include "viz/bridge/volumeTexture3d.h"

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

    Facing extract(MetalMarchingCubesPass& pass, Texture* texture, const bool flip)
    {
        MCComputeParams params{};
        params.dimsX = params.dimsY = params.dimsZ = N;
        params.isovalue = 0.5f;
        params.domainMinX = params.domainMinY = params.domainMinZ = -1.0f;
        params.domainMaxX = params.domainMaxY = params.domainMaxZ = 1.0f;
        params.texelSizeX = params.texelSizeY = params.texelSizeZ = 1.0f / (N - 1);
        params.flipNormals = flip ? 1u : 0u;
        const MCExtractResult result = pass.extract(texture, params);
        if (!result.success || !result.vertexBuffer) {
            return {};
        }
        pass.waitUntilCompleted();   // extract() only queues the vertex generation
        const Facing f = facing(static_cast<const uint8_t*>(result.vertexBuffer->contents()), result.vertexCount);
        result.vertexBuffer->release();   // handed over at +1
        return f;
    }
}

int main()
{
    std::cout << std::unitbuf;

    SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        std::cout << "  skipped: no video (" << SDL_GetError() << ")\n";
        return finish("gpu-marching-cubes");
    }
    SDL_Window* window = SDL_CreateWindow("gpu-marching-cubes", 64, 64, SDL_WINDOW_HIDDEN | SDL_WINDOW_METAL);
    SDL_Renderer* renderer = window ? SDL_CreateRenderer(window, nullptr) : nullptr;
    void* layer = renderer ? SDL_GetRenderMetalLayer(renderer) : nullptr;
    GraphicsDeviceOptions options;
    options.backend = Backend::Metal;
    options.window = window;
    options.swapChain = layer;
    std::shared_ptr<GraphicsDevice> device = layer ? createGraphicsDevice(options) : nullptr;
    auto* metal = dynamic_cast<MetalGraphicsDevice*>(device.get());
    if (!check(metal != nullptr, "a Metal device in a hidden window")) {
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
        auto texture = VolumeTexture3D::createFrom(volume, device.get());
        MetalMarchingCubesPass pass(metal);
        const Facing fallback = extract(pass, texture->texture.get(), false);
        const Facing flipped = extract(pass, texture->texture.get(), true);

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
    }

    device.reset();
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
    return finish("gpu-marching-cubes");
}
