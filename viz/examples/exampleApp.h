// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// What every interactive example and demo sets up the same way, once: an SDL window with the
// graphics device, an engine with the render, camera, animation, light and script systems and the
// mouse, keyboard and touch devices camera controls read, the scene's look and environment atlas,
// directional lights, an orbit camera framed on the content, optional panels drawn with the
// engine's widget kit (framework/ui), the frame loop with the standard keys, and the teardown in
// the order the device needs (the panels and their fonts, the atlas, the engine, the device, then
// SDL).
//
// An example builds its own content between create() and run(), and keeps whatever owns engine
// objects in locals declared AFTER the app, so they go before it.
//
//   auto app = vis::example::ExampleApp::create({.title = "Tornado"});
//   if (!app) return 1;
//   app->setLook({.ambient = Color(0.3f, 0.3f, 0.35f), .exposure = 1.2f});
//   app->addKeyAndFillLights();
//   ... build the content ...
//   app->addOrbitCamera(vis::example::entityBounds(content), Vector3(0, 10, 25));
//   app->run([&](const SDL_Event& e) { return false; }, [&](float dt) { ... });
//
#pragma once

#include <SDL3/SDL.h>

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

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
    /// A file under visutwin-engine's assets directory: `ENV["VISUTWIN_ENGINE_ASSETS"]` when set,
    /// otherwise the directory the build found (a sibling visutwin-engine checkout's `assets`).
    inline std::string canvasAsset(const std::string& relative)
    {
        const char* fromEnvironment = std::getenv("VISUTWIN_ENGINE_ASSETS");
        const std::string root = fromEnvironment && *fromEnvironment ? fromEnvironment : VISUTWIN_ENGINE_ASSETS_DIR;
        return root.empty() ? relative : root + "/" + relative;
    }

    /// The world box around everything the entity and its descendants draw; a half-size 0.5 box
    /// at the entity when it draws nothing.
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

    /// A viz script of type S (a volumeRender, streamlines, a colorLegend) on a new entity below
    /// the engine's root; `owner`, when given, is that entity. Null when it cannot be made.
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
            int width = 1100;           ///< The window, in points.
            int height = 800;
            /// The widget kit (kit()) and a screen in window points for its panels (uiScreen()).
            bool ui = false;
            bool screen = false;        ///< The screen and element systems, which a colorLegend draws with.
        };

        /// The scene's light and environment.
        struct Look
        {
            visutwin::canvas::Color ambient{0.3f, 0.3f, 0.35f, 1.0f};
            float exposure = 1.2f;
            /// Under the engine's assets; empty for none.
            std::string envAtlas = "cubemaps/helipad-env-atlas.png";
            int skyboxMip = 2;
            float skyboxIntensity = 0.3f;
        };

        /// A camera with orbit controls, and what it was framed on.
        struct OrbitCamera
        {
            visutwin::canvas::Entity* entity = nullptr;
            visutwin::canvas::CameraComponent* camera = nullptr;
            visutwin::canvas::CameraControls* controls = nullptr;
            visutwin::canvas::Vector3 focus;    ///< Where F looks.
            float focusDistance = 10.0f;        ///< And from how far.
            float radius = 1.0f;                ///< The framed content's size.
        };

        /// The window, the device and the engine; null, with the reason logged, when one of them
        /// cannot be made.
        static std::unique_ptr<ExampleApp> create(const Options& options)
        {
            using namespace visutwin::canvas;
            std::unique_ptr<ExampleApp> app(new ExampleApp());
            // Resolved before the window exists: Vulkan needs its window flag, Metal a CAMetalLayer
            // off an SDL renderer of the same window. VISUTWIN_BACKEND chooses among the backends
            // the engine was built with.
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
            // The SDL renderer only supplies Metal's layer; over a Vulkan window it would be a
            // second, competing presenter.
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
            // Camera controls read the engine's input devices; the loop feeds them.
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
            // The panels draw with the kit's texture and the fonts.
            _kit.reset();
            _font.reset();
            _boldFont.reset();
            // The scene holds the atlas's texture by raw pointer, and the texture needs the device.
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

        /// The window's size now, in points: what screen-space line widths are given in.
        [[nodiscard]] std::pair<float, float> windowSize() const
        {
            int w = 0, h = 0;
            SDL_GetWindowSize(_window, &w, &h);
            return {static_cast<float>(w), static_cast<float>(h)};
        }

        /// Ambient light, exposure and the environment atlas (kept until the app goes). False
        /// when the atlas cannot be loaded; the scene goes on without it.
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

        /// A directional light turned by Euler angles (degrees).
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

        /// The examples' usual pair: a key light from the upper right and a cool fill opposite.
        void addKeyAndFillLights()
        {
            using visutwin::canvas::Color;
            using visutwin::canvas::Vector3;
            addLight(Vector3(55, 40, 0));
            addLight(Vector3(30, -120, 0), 0.4f, Color(0.7f, 0.8f, 1.0f, 1.0f));
        }

        /// A camera at `position` orbiting the centre of `frame`, its speeds and distance set from
        /// the frame's size (at least `minDistance` away), TAA available but off. F returns to it.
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
            _camera = {entity, camera, controls, frame.center(), std::max(radius * 2.0f, minDistance * 0.5f), radius};
            return _camera;
        }

        /// Where `world` is in the kit's screen (window points from the top left), or nothing when
        /// it is behind the camera: where a label pinned to a point in the scene goes.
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

        /// Runs at teardown once the engine is gone and before the device is: where GPU
        /// resources the engine's entities used (and something else still owns) are released.
        void afterEngineDestroyed(std::function<void()> release) { _afterEngine = std::move(release); }

        /// Delivers the pending events: each to the engine (its panels first, then its input
        /// devices; the camera's controls stop for a press that began on a panel), then to `onEvent`.
        /// When `onEvent` does not take a key (returns false), the standard keys apply: Escape
        /// quits, F focuses, R resets the camera, T toggles TAA, Y its quality, [ and ] its
        /// jitter, N the normal-map debug view. False once the window is to close.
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

        /// The seconds since the previous call (the first: since create).
        float frameTime()
        {
            const uint64_t now = SDL_GetPerformanceCounter();
            const double dt = static_cast<double>(now - _lastCounter) / static_cast<double>(SDL_GetPerformanceFrequency());
            _lastCounter = now;
            return static_cast<float>(dt);
        }

        /// Until the window closes or Escape: wait for the frame slot (so the input polled next is
        /// as fresh as the frame can show), pollEvents(onEvent), onFrame(dt), update, render.
        void run(const std::function<bool(const SDL_Event&)>& onEvent = {},
            const std::function<void(float)>& onFrame = {})
        {
            frameTime();
            while (true) {
                _engine->waitForNextFrame();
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

        // A pointer over a panel is the panel's: the camera must not turn or zoom under it. A drag
        // that began in the scene keeps the camera wherever it goes; one that began on a panel
        // never moves it.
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
