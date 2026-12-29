// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 29.12.2026
//
// The camera's depth map, which a volume stops at, holds an opaque slice where it is drawn and not
// where it has no data: with 4 samples a pixel, when a pass of its own writes it, as with one.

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
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "framework/components/camera/cameraComponent.h"
#include "framework/components/camera/cameraComponentSystem.h"
#include "framework/components/render/renderComponentSystem.h"
#include "framework/components/script/scriptComponent.h"
#include "framework/components/script/scriptComponentSystem.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "framework/script/scriptRegistry.h"
#include "platform/graphics/graphicsDeviceCreate.h"
#include "platform/graphics/sceneMapHandles.h"
#include "platform/graphics/texture.h"
#include "scene/camera.h"
#include "scene/materials/material.h"

#include "support/check.h"
#include "viz/components/slice.h"

using namespace visutwin::canvas;
using namespace vis::test;

namespace
{
    constexpr int kSize = 256;

    template <typename M>
    constexpr bool kHasDepthShader = requires(M& m) { m.setDepthShader(std::shared_ptr<Shader>{}); };
}

int main()
{
    std::cout << std::unitbuf;
    if constexpr (!kHasDepthShader<Material>) {
        std::cout << "  skipped: this engine has no depth shaders\n";
        return finish("slice-depth");
    }
    const Backend backend = defaultBackend();
    if (backend == Backend::Metal) SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        std::cout << "  skipped: no video (" << SDL_GetError() << ")\n";
        return finish("slice-depth");
    }
    SDL_Window* window = SDL_CreateWindow("slice-depth", kSize, kSize,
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
        return finish("slice-depth");
    }
    {
        AppOptions app;
        app.graphicsDevice = device;
        app.registerComponentSystem<RenderComponentSystem>();
        app.registerComponentSystem<CameraComponentSystem>();
        app.registerComponentSystem<ScriptComponentSystem>();
        auto engine = std::make_shared<Engine>(window);
        engine->init(app);
        engine->scripts()->registerType<vis::Slice>();
        engine->setDeferUnreadyDraws(false);
        engine->start();
        const auto add = [&](const char* name) {
            auto entity = std::make_unique<Entity>();
            Entity* e = entity.get();
            e->setEngine(engine.get());
            e->setName(name);
            engine->root()->addChild(std::move(entity));
            return e;
        };

        Entity* eye = add("Camera");
        eye->setLocalPosition(0.0f, 5.0f, 9.0f);
        eye->setLocalEulerAngles(-29.0f, 0.0f, 0.0f);
        auto* camera = static_cast<CameraComponent*>(eye->addComponent<CameraComponent>());
        camera->requestSceneDepthMap(true);     // as a volume does

        // Far wider than the slice's unit quad, with a hole through the middle.
        auto volume = std::make_shared<vis::Volume3D>();
        volume->domain = {{-4.0f, -2.0f, -3.0f}, {4.0f, 2.0f, 3.0f}};
        volume->resize({49, 25, 37});
        for (int z = 0; z < 37; ++z) {
            for (int y = 0; y < 25; ++y) {
                for (int x = 0; x < 49; ++x) {
                    const float dx = (x - 24) / 24.0f, dz = (z - 18) / 18.0f;
                    volume->at(x, y, z) = dx * dx + dz * dz < 0.1f ? std::numeric_limits<float>::quiet_NaN() : 1.0f - y / 24.0f;
                }
            }
        }
        volume->markMissing([](const float v) { return std::isnan(v); });
        volume->touch();

        const auto addScript = [](Entity* e, auto* type) {
            using T = std::remove_pointer_t<decltype(type)>;
            auto* scripts = static_cast<ScriptComponent*>(e->addComponent<ScriptComponent>());
            return static_cast<T*>(scripts->create<T>());
        };
        auto* slice = addScript(add("Slice"), static_cast<vis::Slice*>(nullptr));
        if (!check(slice != nullptr, "a slice")) return finish("slice-depth");
        slice->setNormal({0.0f, 1.0f, 0.0f});
        slice->setVolume(volume);

        const auto depths = [&](const int samples) {
            auto rendering = camera->rendering();
            rendering.useCameraFrame = true;
            rendering.samples = samples;
            camera->setRendering(rendering);
            for (int i = 0; i < 8; ++i) {
                engine->update(1.0f / 60.0f);
                engine->render();
            }
            std::vector<uint8_t> bytes;
            const auto map = camera->camera()->sceneDepthMapHandle()->texture.lock();
            if (map) map->read(bytes);
            std::vector<float> values(bytes.size() / sizeof(float));
            std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
            return values;
        };
        const auto one = depths(1), four = depths(4);
        size_t near = 0, apart = 0;
        for (size_t i = 0; i < one.size() && i < four.size(); ++i) {
            near += one[i] < 0.9999f;
            apart += std::abs(one[i] - four[i]) > 1.0e-3f;
        }
        std::cout << "  of " << one.size() << " texels " << near << " show the slice; " << apart << " differ with 4 samples\n";
        check(!one.empty() && one.size() == four.size() && near > one.size() / 10 && near < one.size(), "the slice is in the depth map");
        check(apart < near / 20, "with 4 samples it is where it is drawn, its hole left out");
    }
    device.reset();
    if (renderer) SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return finish("slice-depth");
}
