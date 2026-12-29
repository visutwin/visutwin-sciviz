// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Shared setup for interactive examples: SDL window, device, engine and systems, look and lights,
// orbit camera, optional widget-kit panels, frame loop with standard keys, and ordered teardown.
// Keep objects owning engine resources in locals declared AFTER the app, so they are destroyed first.
//
//   auto app = vis::example::ExampleApp::create({.title = "Tornado"});
//   app->addKeyAndFillLights();
//   app->addOrbitCamera(vis::example::entityBounds(content), Vector3(0, 10, 25));
//   app->run([&](const SDL_Event& e) { return false; }, [&](float dt) { ... });
//
#pragma once

#include <SDL3/SDL.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/math/color.h"
#include "core/math/vector2.h"
#include "core/math/vector3.h"
#include "core/shape/boundingBox.h"
#include "extras/script/cameraControls.h"
#include "framework/appOptions.h"
#include "framework/assets/asset.h"
#include "framework/components/animation/animationComponentSystem.h"
#include "framework/components/camera/cameraComponent.h"
#include "framework/components/camera/cameraComponentSystem.h"
#include "framework/components/componentSystem.h"
#include "framework/components/element/elementComponentSystem.h"
#include "framework/components/light/lightComponent.h"
#include "framework/components/light/lightComponentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/components/render/renderComponentSystem.h"
#include "framework/components/screen/screenComponent.h"
#include "framework/components/screen/screenComponentSystem.h"
#include "framework/components/script/scriptComponent.h"
#include "framework/components/script/scriptComponentSystem.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "framework/handlers/fontResource.h"
#include "framework/ui/widgets.h"
#include "platform/graphics/graphicsDeviceCreate.h"
#include "platform/input/keyboard.h"
#include "platform/input/mouse.h"
#include "platform/input/touchDevice.h"
#include "scene/scene.h"
#include "spdlog/spdlog.h"

#ifndef VISUTWIN_ENGINE_ASSETS_DIR
#define VISUTWIN_ENGINE_ASSETS_DIR ""
#endif

namespace vis::example
{
    /// `ENV["VISUTWIN_ENGINE_ASSETS"]` or the build-time engine assets directory, joined with the path.
    inline std::string canvasAsset(const std::string& relative)
    {
        const char* fromEnvironment = std::getenv("VISUTWIN_ENGINE_ASSETS");
        const std::string root = fromEnvironment && *fromEnvironment ? fromEnvironment : VISUTWIN_ENGINE_ASSETS_DIR;
        return root.empty() ? relative : root + "/" + relative;
    }

    /// World bounds of everything the entity and its descendants draw; a 0.5 half-size box at
    /// the entity when it draws nothing.
    inline visutwin::canvas::BoundingBox entityBounds(visutwin::canvas::Entity* entity)
    {
        using namespace visutwin::canvas;
        BoundingBox box;
        box.setCenter(0, 0, 0);
        box.setHalfExtents(0, 0, 0);
        if (!entity) {
            return box;
        }
        bool any = false;
        for (auto* render : entity->findComponents<RenderComponent>()) {
            auto* owner = render ? render->entity() : nullptr;
            if (!owner || (owner != entity && !owner->isDescendantOf(entity))) {
                continue;
            }
            for (auto* instance : render->meshInstances()) {
                if (instance) {
                    box.add(instance->aabb());
                    any = true;
                }
            }
        }
        if (!any) {
            box.setCenter(entity->position());
            box.setHalfExtents(0.5f, 0.5f, 0.5f);
        }
        return box;
    }

    /// A viz script S on a new entity under the root (or on `owner`); null on failure.
    template <class S>
    S* addScriptEntity(visutwin::canvas::Engine& engine, const char* name, visutwin::canvas::Entity** owner = nullptr)
    {
        using namespace visutwin::canvas;
        if (!engine.scripts()->has(S::scriptName())) {
            engine.scripts()->template registerType<S>();
        }
        auto* entity = new Entity();
        entity->setEngine(&engine);
        entity->setName(name);
        entity->addComponent<ScriptComponent>();
        engine.root()->addChild(entity);
        if (owner) {
            *owner = entity;
        }
        return entity->script()->template create<S>();
    }

    class ExampleApp
    {
    public:
        struct Options
        {
            std::string title = "VisuTwin";
            int width = 1100;           ///< In points.
            int height = 800;
            /// The widget kit (kit()) and a screen in window points for its panels (uiScreen()).
            bool ui = false;
            bool screen = false;        ///< Screen and element systems (needed by colorLegend).
        };

        struct Look
        {
            visutwin::canvas::Color ambient{0.3f, 0.3f, 0.35f, 1.0f};
            float exposure = 1.2f;
            /// Under the engine's assets; empty for none.
            std::string envAtlas = "cubemaps/helipad-env-atlas.png";
            int skyboxMip = 2;
            float skyboxIntensity = 0.3f;
        };

        struct OrbitCamera
        {
            visutwin::canvas::Entity* entity = nullptr;
            visutwin::canvas::CameraComponent* camera = nullptr;
            visutwin::canvas::CameraControls* controls = nullptr;
            visutwin::canvas::Vector3 focus;    ///< Where F looks.
            float focusDistance = 10.0f;
            float radius = 1.0f;                ///< The framed content's size.
        };

        /// Null, with the reason logged, when the window, device or engine cannot be made.
        static std::unique_ptr<ExampleApp> create(const Options& options)
        {
            using namespace visutwin::canvas;
            std::unique_ptr<ExampleApp> app(new ExampleApp());
            // Resolved before the window: Vulkan needs a window flag, Metal a CAMetalLayer from an
            // SDL renderer. VISUTWIN_BACKEND chooses among the built backends.
            const Backend backend = defaultBackend();
            if (backend == Backend::Metal) {
                SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");
            }
            if (!SDL_Init(SDL_INIT_VIDEO)) {
                spdlog::error("SDL could not start: {}", SDL_GetError());
                return nullptr;
            }
            app->_sdl = true;
            app->_window = SDL_CreateWindow(options.title.c_str(), options.width, options.height,
                SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_RESIZABLE
                    | (backend == Backend::Vulkan ? SDL_WINDOW_VULKAN : SDL_WINDOW_METAL));
            if (!app->_window) {
                spdlog::error("No window: {}", SDL_GetError());
                return nullptr;
            }
            GraphicsDeviceOptions deviceOptions;
            deviceOptions.backend = backend;
            deviceOptions.window = app->_window;
            // The SDL renderer only supplies Metal's layer; on Vulkan it would compete as a presenter.
            if (backend == Backend::Metal) {
                app->_renderer = SDL_CreateRenderer(app->_window, nullptr);
                deviceOptions.swapChain = app->_renderer ? SDL_GetRenderMetalLayer(app->_renderer) : nullptr;
                if (!deviceOptions.swapChain) {
                    spdlog::error("No Metal layer: {}", SDL_GetError());
                    return nullptr;
                }
                SDL_SetRenderVSync(app->_renderer, SDL_RENDERER_VSYNC_ADAPTIVE);
            }
            app->_device = createGraphicsDevice(deviceOptions);
            if (!app->_device) {
                spdlog::error("No {} graphics device", backendName(backend));
                return nullptr;
            }

            AppOptions engineOptions;
            engineOptions.graphicsDevice = app->_device;
            engineOptions.keyboard = std::make_shared<Keyboard>();
            engineOptions.mouse = std::make_shared<Mouse>();
            engineOptions.touch = std::make_shared<TouchDevice>();
            engineOptions.registerComponentSystem<RenderComponentSystem>();
            engineOptions.registerComponentSystem<CameraComponentSystem>();
            engineOptions.registerComponentSystem<AnimationComponentSystem>();
            engineOptions.registerComponentSystem<LightComponentSystem>();
            engineOptions.registerComponentSystem<ScriptComponentSystem>();
            if (options.ui) {
                ui::WidgetKit::registerSystems(engineOptions);
            } else if (options.screen) {
                engineOptions.registerComponentSystem<ScreenComponentSystem>();
                engineOptions.registerComponentSystem<ElementComponentSystem>();
                // Elements are drawn by the element input.
                engineOptions.elementInput = std::make_shared<ElementInput>();
            }
            app->_engine = std::make_shared<Engine>(app->_window);
            app->_engine->init(engineOptions);
            app->_engine->setCanvasFillMode(FillMode::FILLMODE_FILL_WINDOW);
            app->_engine->setCanvasResolution(ResolutionMode::RESOLUTION_AUTO);
            app->_engine->start();

            if (options.ui && !app->createUi()) {
                return nullptr;
            }
            return app;
        }

        ExampleApp(const ExampleApp&) = delete;
        ExampleApp& operator=(const ExampleApp&) = delete;

        ~ExampleApp()
        {
            _kit.reset();
            _font.reset();
            _boldFont.reset();
            // The scene holds the atlas texture by raw pointer, and the texture needs the device.
            if (_engine && _engine->scene()) {
                _engine->scene()->setEnvAtlas(nullptr);
            }
            _envAtlas.reset();
            if (_engine) {
                _engine->destroy();
                _engine.reset();
            }
            if (_afterEngine) {
                _afterEngine();
            }
            _device.reset();
            if (_renderer) {
                SDL_DestroyRenderer(_renderer);
            }
            if (_window) {
                SDL_DestroyWindow(_window);
            }
            if (_sdl) {
                SDL_Quit();
            }
        }

        [[nodiscard]] visutwin::canvas::Engine& engine() const { return *_engine; }
        [[nodiscard]] const std::shared_ptr<visutwin::canvas::Engine>& enginePtr() const { return _engine; }
        [[nodiscard]] visutwin::canvas::Scene& scene() const { return *_engine->scene(); }
        [[nodiscard]] const std::shared_ptr<visutwin::canvas::GraphicsDevice>& device() const { return _device; }
        [[nodiscard]] SDL_Window* window() const { return _window; }
        /// The widget kit (Options::ui), or null; its panels go with the app.
        [[nodiscard]] visutwin::canvas::ui::WidgetKit* kit() const { return _kit.get(); }
        /// The screen the kit's panels go on (Options::ui), or null.
        [[nodiscard]] visutwin::canvas::Entity* uiScreen() const { return _uiScreen; }
        [[nodiscard]] OrbitCamera& camera() { return _camera; }

        /// In points, the unit of screen-space line widths.
        [[nodiscard]] std::pair<float, float> windowSize() const
        {
            int w = 0, h = 0;
            SDL_GetWindowSize(_window, &w, &h);
            return {static_cast<float>(w), static_cast<float>(h)};
        }

        /// Ambient, exposure and environment atlas. False when the atlas fails to load (the scene
        /// goes on without it).
        bool setLook(const Look& look)
        {
            using namespace visutwin::canvas;
            auto& s = scene();
            s.setAmbientLight(look.ambient.r, look.ambient.g, look.ambient.b);
            s.setExposure(look.exposure);
            s.setSkyboxMip(look.skyboxMip);
            s.setSkyboxIntensity(look.skyboxIntensity);
            if (look.envAtlas.empty()) {
                return true;
            }
            const std::string path = canvasAsset(look.envAtlas);
            auto atlas = std::make_unique<Asset>(look.envAtlas, AssetType::TEXTURE, path,
                AssetData{.type = TextureType::TEXTURETYPE_RGBP, .mipmaps = false});
            const auto resource = atlas->resource();
            if (!resource) {
                spdlog::warn("No environment atlas at {} (set VISUTWIN_ENGINE_ASSETS to the engine's assets)", path);
                return false;
            }
            s.setEnvAtlas(std::get<Texture*>(*resource));
            _envAtlas = std::move(atlas);
            return true;
        }

        /// Euler angles in degrees.
        visutwin::canvas::LightComponent* addLight(const visutwin::canvas::Vector3& eulerAngles,
            const float intensity = 1.0f, const visutwin::canvas::Color& color = visutwin::canvas::Color(1, 1, 1, 1))
        {
            using namespace visutwin::canvas;
            auto* light = new Entity();
            light->setEngine(_engine.get());
            auto* component = static_cast<LightComponent*>(light->addComponent<LightComponent>());
            light->setLocalEulerAngles(eulerAngles.getX(), eulerAngles.getY(), eulerAngles.getZ());
            if (component) {
                component->setIntensity(intensity);
                component->setColor(color);
            }
            _engine->root()->addChild(light);
            return component;
        }

        /// Key light from the upper right and a cool fill opposite.
        void addKeyAndFillLights()
        {
            using visutwin::canvas::Color;
            using visutwin::canvas::Vector3;
            addLight(Vector3(55, 40, 0));
            addLight(Vector3(30, -120, 0), 0.4f, Color(0.7f, 0.8f, 1.0f, 1.0f));
        }

        /// Orbit camera at `position` around `frame`'s centre, speeds scaled to its size (at least
        /// `minDistance` away); TAA available but off. F returns to it.
        OrbitCamera& addOrbitCamera(const visutwin::canvas::BoundingBox& frame, const visutwin::canvas::Vector3& position,
            const float minDistance = 15.0f, const float distanceFactor = 3.5f)
        {
            using namespace visutwin::canvas;
            auto* entity = new Entity();
            entity->setEngine(_engine.get());
            entity->setName("Camera");
            auto* camera = static_cast<CameraComponent*>(entity->addComponent<CameraComponent>());
            entity->addComponent<ScriptComponent>();
            entity->setPosition(position);
            _engine->root()->addChild(entity);

            const float radius = std::max(frame.halfExtents().length(), 1.0f);
            auto* controls = entity->script()->create<CameraControls>();
            const float distance = std::max(radius * distanceFactor, minDistance);
            controls->setFocusPoint(frame.center());
            controls->setEnableFly(false);
            controls->setMoveSpeed(2.0f * radius);
            controls->setMoveFastSpeed(4.0f * radius);
            controls->setMoveSlowSpeed(radius);
            controls->setOrbitDistance(distance);
            controls->storeResetState();

            if (camera) {
                auto taa = camera->taa();
                taa.enabled = false;
                taa.highQuality = true;
                taa.jitter = 0.7f;
                camera->setTaa(taa);
            }
            // One pixel per point: drawn at twice the size and scaled down, for what MSAA leaves rough
            // (shader-drawn lines, a raymarch, highlights). A retina screen has the pixels already.
            if (camera && SDL_GetWindowPixelDensity(_window) < 1.5f) {
                auto rendering = camera->rendering();
                rendering.renderTargetScale = 2.0f;
                rendering.samples = 4;
                camera->setRendering(rendering);
            }
            _camera = {entity, camera, controls, frame.center(), std::max(radius * 2.0f, minDistance * 0.5f), radius};
            return _camera;
        }

        /// `world` in the kit's screen (window points, top left); nothing when behind the camera.
        [[nodiscard]] std::optional<visutwin::canvas::Vector2> projectToUi(const visutwin::canvas::Vector3& world) const
        {
            if (!_camera.camera) {
                return std::nullopt;
            }
            const auto [w, h] = windowSize();
            const auto screen = _camera.camera->worldToScreen(world, w, h);
            if (screen.getZ() <= 0.0f) {
                return std::nullopt;
            }
            return visutwin::canvas::Vector2(screen.getX(), screen.getY());
        }

        /// Runs after the engine is gone and before the device: release GPU resources here.
        void afterEngineDestroyed(std::function<void()> release) { _afterEngine = std::move(release); }

        /// Delivers pending events to the engine (panels first), then to `onEvent`. Keys it does
        /// not take get the standard bindings: Escape, F, R, T (TAA), Y, [ ], N (normal debug).
        /// False once the window is to close.
        bool pollEvents(const std::function<bool(const SDL_Event&)>& onEvent = {})
        {
            bool open = true;
            SDL_Event event;
            while (SDL_PollEvent(&event)) {
                _engine->handleInputEvent(event);
                trackUiPress(event);
                if (event.type == SDL_EVENT_QUIT) {
                    open = false;
                    continue;
                }
                if (onEvent && onEvent(event)) {
                    continue;
                }
                if (event.type == SDL_EVENT_KEY_DOWN && !standardKey(event.key.key)) {
                    open = false;
                }
            }
            return open;
        }

        /// Seconds since the previous call (the first: since create).
        float frameTime()
        {
            const uint64_t now = SDL_GetPerformanceCounter();
            const double dt = static_cast<double>(now - _lastCounter) / static_cast<double>(SDL_GetPerformanceFrequency());
            _lastCounter = now;
            return static_cast<float>(dt);
        }

        /// Until the window closes or Escape: wait for the frame slot (so input is fresh),
        /// pollEvents(onEvent), onFrame(dt), update, render.
        void run(const std::function<bool(const SDL_Event&)>& onEvent = {},
            const std::function<void(float)>& onFrame = {})
        {
            frameTime();
            loadScriptedKeys();
            while (true) {
                _engine->waitForNextFrame();
                pushScriptedKeys();
                if (!pollEvents(onEvent)) {
                    break;
                }
                const float dt = frameTime();
                if (onFrame) {
                    onFrame(dt);
                }
                _engine->update(dt);
                _engine->render();
            }
        }

    private:
        ExampleApp() : _lastCounter(SDL_GetPerformanceCounter()) {}

        // Keys pressed without a keyboard, to drive an example from a script:
        // VISUTWIN_EXAMPLE_KEYS="2:Space 4.5:] 8:Escape" presses each (SDL's key names) that many
        // seconds after run() starts; "3:@400,300" moves the pointer there, in window points.
        struct ScriptedKey
        {
            double at = 0.0;
            SDL_Keycode key = SDLK_UNKNOWN;     // unknown: the pointer
            float x = 0.0f, y = 0.0f;
        };
        void loadScriptedKeys()
        {
            _scriptedFrom = SDL_GetPerformanceCounter();
            const char* script = std::getenv("VISUTWIN_EXAMPLE_KEYS");
            if (!script) {
                return;
            }
            const std::string text(script);
            for (size_t at = 0; at < text.size();) {
                const size_t end = std::min(text.find(' ', at), text.size());
                const std::string item = text.substr(at, end - at);
                at = end + 1;
                const size_t colon = item.find(':');
                if (item.empty() || colon == std::string::npos) {
                    continue;
                }
                ScriptedKey pointer{.at = std::atof(item.substr(0, colon).c_str())};
                if (std::sscanf(item.c_str() + colon, ":@%f,%f", &pointer.x, &pointer.y) == 2) {
                    _scriptedKeys.push_back(pointer);
                    continue;
                }
                const SDL_Keycode key = SDL_GetKeyFromName(item.substr(colon + 1).c_str());
                if (key == SDLK_UNKNOWN) {
                    spdlog::warn("VISUTWIN_EXAMPLE_KEYS: no key is named '{}'", item.substr(colon + 1));
                    continue;
                }
                _scriptedKeys.push_back({std::atof(item.substr(0, colon).c_str()), key});
            }
            std::stable_sort(_scriptedKeys.begin(), _scriptedKeys.end(), [](const ScriptedKey& a, const ScriptedKey& b) { return a.at < b.at; });
        }
        void pushScriptedKeys()
        {
            const double now = static_cast<double>(SDL_GetPerformanceCounter() - _scriptedFrom) /
                               static_cast<double>(SDL_GetPerformanceFrequency());
            while (_scriptedNext < _scriptedKeys.size() && _scriptedKeys[_scriptedNext].at <= now) {
                const ScriptedKey& next = _scriptedKeys[_scriptedNext++];
                SDL_Event event{};
                if (next.key == SDLK_UNKNOWN) {
                    event.type = SDL_EVENT_MOUSE_MOTION;
                    event.motion.windowID = SDL_GetWindowID(_window);
                    event.motion.x = next.x;
                    event.motion.y = next.y;
                } else {
                    event.type = SDL_EVENT_KEY_DOWN;
                    event.key.key = next.key;
                    event.key.down = true;
                }
                SDL_PushEvent(&event);
            }
        }
        std::vector<ScriptedKey> _scriptedKeys;
        size_t _scriptedNext = 0;
        uint64_t _scriptedFrom = 0;

        // True when the key was a standard one or none; false for Escape.
        bool standardKey(const SDL_Keycode key)
        {
            auto* camera = _camera.camera;
            auto setTaa = [&](auto change, const char* what) {
                if (!camera) {
                    return;
                }
                auto taa = camera->taa();
                change(taa);
                camera->setTaa(taa);
                spdlog::info("TAA {}: enabled={}, highQuality={}, jitter={:.2f}", what, taa.enabled, taa.highQuality, taa.jitter);
            };
            switch (key) {
            case SDLK_ESCAPE:
                return false;
            case SDLK_F:
                if (_camera.controls) {
                    _camera.controls->focus(_camera.focus, _camera.focusDistance);
                }
                break;
            case SDLK_R:
                if (_camera.controls) {
                    _camera.controls->reset();
                }
                break;
            case SDLK_T:
                setTaa([](auto& t) { t.enabled = !t.enabled; }, "toggle");
                break;
            case SDLK_Y:
                setTaa([](auto& t) { t.highQuality = !t.highQuality; }, "quality");
                break;
            case SDLK_LEFTBRACKET:
                setTaa([](auto& t) { t.jitter = std::max(0.0f, t.jitter - 0.1f); }, "jitter");
                break;
            case SDLK_RIGHTBRACKET:
                setTaa([](auto& t) { t.jitter = std::min(2.0f, t.jitter + 0.1f); }, "jitter");
                break;
            case SDLK_N: {
                const bool enabled = !scene().debugNormalMapsEnabled();
                scene().setDebugNormalMapsEnabled(enabled);
                spdlog::info("Normal map debug: {}", enabled ? "on" : "off");
                break;
            }
            default:
                break;
            }
            return true;
        }

        bool createUi()
        {
            using namespace visutwin::canvas;
            const auto load = [this](const char* name) {
                const auto font = loadBitmapFontResource(canvasAsset(name), _device);
                return std::unique_ptr<FontResource>(font ? *font : nullptr);
            };
            _font = load("fonts/roboto-regular.json");
            _boldFont = load("fonts/roboto-bold.json");
            if (!_font) {
                spdlog::error("No UI font at {} (set VISUTWIN_ENGINE_ASSETS to the engine's assets)",
                    canvasAsset("fonts/roboto-regular.json"));
                return false;
            }
            _kit = std::make_unique<ui::WidgetKit>(_engine.get(), ui::Theme{.font = _font.get(), .boldFont = _boldFont.get()});
            _uiScreen = _kit->createScreen()->entity();
            return true;
        }

        // The camera ignores the pointer over a panel; a drag keeps the owner it started with.
        void trackUiPress(const SDL_Event& event)
        {
            if (!_kit) {
                return;
            }
            if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                if (_buttonsDown++ == 0) {
                    _pressOnUi = _engine->pointerOverUi();
                }
            } else if (event.type == SDL_EVENT_MOUSE_BUTTON_UP && _buttonsDown > 0) {
                if (--_buttonsDown == 0) {
                    _pressOnUi = false;
                }
            } else if (event.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
                _buttonsDown = 0;
                _pressOnUi = false;
            }
            if (_camera.controls) {
                _camera.controls->setInputBlocked(_pressOnUi || (_engine->pointerOverUi() && _buttonsDown == 0));
            }
        }

        bool _sdl = false;
        SDL_Window* _window = nullptr;
        SDL_Renderer* _renderer = nullptr;
        std::shared_ptr<visutwin::canvas::GraphicsDevice> _device;
        std::shared_ptr<visutwin::canvas::Engine> _engine;
        std::unique_ptr<visutwin::canvas::FontResource> _font;
        std::unique_ptr<visutwin::canvas::FontResource> _boldFont;
        std::unique_ptr<visutwin::canvas::ui::WidgetKit> _kit;
        visutwin::canvas::Entity* _uiScreen = nullptr;
        int _buttonsDown = 0;
        bool _pressOnUi = false;
        std::function<void()> _afterEngine;
        std::unique_ptr<visutwin::canvas::Asset> _envAtlas;
        OrbitCamera _camera;
        uint64_t _lastCounter = 0;
    };
}
