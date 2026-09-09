//
// Navier-Stokes blowup core.
//
// A snapshot of local incompressible motion: trajectories spiralling inward and
// stretching along the axis, coloured by angular rotation rate rather than
// speed. Orange turns faster, teal slower. The rate also depends on radius,
// which is why the ramp is logarithmic — linear, the whole picture is one
// colour.
//
// The field models the inner core of the singularity described in Section 2.1
// of OpenAI's Navier-Stokes writeup. Its radial extent shrinks as tau^(1/2) and
// its axial extent as tau^(1/2-h), so lowering tau with the bracket keys
// collapses the core into an increasingly slender column while its speeds rise.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus on scene    R  reset camera     ESC  quit
//   [  ]  step tau toward and away from the singular time
//   SPACE  run the collapse: sweep tau down to the singular time and back
//   L  switch tubes / wide lines             K  cycle the colour source
//   A  cycle anti-aliasing: off, standard, high
//

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define MTK_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION

#include <SDL3/SDL.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <future>
#include <iostream>
#include <iterator>
#include <utility>

#include <QuartzCore/QuartzCore.hpp>

#include "cameraControls.h"
#include "log.h"
#include "../bridge/navierStokesScene.h"

#include "core/shape/boundingBox.h"
#include "framework/appOptions.h"
#include "framework/constants.h"
#include "framework/engine.h"
#include "framework/components/animation/animationComponentSystem.h"
#include "framework/components/camera/cameraComponentSystem.h"
#include "framework/components/light/lightComponentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/components/render/renderComponentSystem.h"
#include "framework/components/script/scriptComponentSystem.h"
#include "platform/graphics/graphicsDeviceCreate.h"

constexpr int WINDOW_WIDTH = 1100;
constexpr int WINDOW_HEIGHT = 800;

using namespace visutwin::canvas;

namespace
{
    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;

    /// The three ways of colouring the trajectories the figure makes sense of.
    enum class ColorSource { RotationRate, Speed, Position };

    /// Apply a colour source to both representations at once, so switching it
    /// means the same thing whichever one is on screen.
    void applyColorSource(vis::NavierStokesSceneParams& params, const ColorSource source)
    {
        params.tubeParams = vis::navierStokesTubeParams();
        params.wideLineStyle = vis::navierStokesWideLineStyle();

        switch (source) {
        case ColorSource::Speed:
            // Speed alone hides the core: the fastest fluid is not the fastest
            // turning, which is exactly the distinction the caption draws.
            params.tubeParams.scalarFn = vis::lineScalars::speed();
            params.tubeParams.scalarRange.logScalar = false;
            params.wideLineStyle.scalar = vis::lineScalars::speed();
            params.wideLineStyle.range.logScalar = false;
            break;
        case ColorSource::Position:
            params.tubeParams.scalarFn = vis::lineScalars::arcFraction();
            params.tubeParams.scalarRange.logScalar = false;
            params.wideLineStyle.scalar = vis::lineScalars::arcFraction();
            params.wideLineStyle.range.logScalar = false;
            break;
        case ColorSource::RotationRate:
        default:
            break;
        }
    }

    /// Anti-aliasing settings for the offscreen scene target.
    ///
    /// Thin tubes crossing each other are the worst case for aliasing: at this
    /// gauge the coil turns into moire long before the geometry is wrong.
    /// Multisampling softens the edges; the render scale draws the scene larger
    /// than the output and lets the compose blit filter it back down, which also
    /// catches the shading between edges that multisampling alone leaves alone.
    ///
    /// Measured on this scene as mean squared edge gradient, where lower is a
    /// softer, better resolved edge: scale 1 gives 9009, scale 2 gives 6859,
    /// scale 3 gives 6349, scale 4 gives 6333. Past two the returns are small and
    /// the cost is quadratic, so ultra exists for stills rather than for use.
    ///
    /// Those numbers only hold since the compose pass learned to reduce over the
    /// whole footprint. Before that a scale above two made the image WORSE than
    /// scale one, because the single bilinear tap it fetched with covers the
    /// footprint exactly at two and only a corner of it above.
    struct AaLevel
    {
        const char* name;
        int samples;
        float renderScale;
    };

    constexpr AaLevel kAaLevels[] = {
        {"off", 1, 1.0f},
        {"standard", 4, 1.0f},
        {"high", 4, 2.0f},
        {"ultra", 4, 3.0f},
    };

    void applyAa(CameraComponent* cameraComp, const AaLevel& level, const int deviceMaxSamples)
    {
        if (!cameraComp) {
            return;
        }

        // Ask for no more than the device grants. Over-asking is silently clamped
        // deeper down, which makes a log line claiming eight samples a lie.
        const int samples = std::min(level.samples, std::max(deviceMaxSamples, 1));

        auto rendering = cameraComp->rendering();
        rendering.toneMapping = TONEMAP_ACES;
        rendering.samples = samples;
        rendering.renderTargetScale = level.renderScale;
        cameraComp->setRendering(rendering);

        spdlog::info("Anti-aliasing: {} ({}x MSAA, render scale {:.1f})",
            level.name, samples, level.renderScale);
    }

    const char* nameOf(const ColorSource source)
    {
        switch (source) {
        case ColorSource::Speed:    return "speed";
        case ColorSource::Position: return "position along the trajectory";
        default:                    return "angular rotation rate, log ramp";
        }
    }
}

int main()
{
    log::init();

    const auto shutdown = []() {
        if (renderer) {
            SDL_DestroyRenderer(renderer);
            renderer = nullptr;
        }
        if (window) {
            SDL_DestroyWindow(window);
            window = nullptr;
        }
        SDL_Quit();
    };

    spdlog::info("*** VisuTwin Navier-Stokes Core Started ***");

    SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");
    SDL_Init(SDL_INIT_VIDEO);

    window = SDL_CreateWindow(
        "VisuTwin — Navier-Stokes Core", WINDOW_WIDTH, WINDOW_HEIGHT,
        SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_RESIZABLE
    );
    if (!window) {
        std::cerr << "SDL Window Creation Failed" << std::endl;
        shutdown();
        return -1;
    }
    renderer = SDL_CreateRenderer(window, nullptr);
    if (!renderer) {
        std::cerr << "SDL Renderer Creation Failed" << std::endl;
        shutdown();
        return -1;
    }
    SDL_SetRenderVSync(renderer, SDL_RENDERER_VSYNC_ADAPTIVE);

    auto* swapchain = static_cast<CA::MetalLayer*>(SDL_GetRenderMetalLayer(renderer));
    if (!swapchain) {
        std::cerr << "Unable to get render Metal layer" << std::endl;
        shutdown();
        return -1;
    }

    auto device = createGraphicsDevice(GraphicsDeviceOptions{.swapChain = swapchain, .window = window});
    if (!device) {
        std::cerr << "Unable to create graphics device" << std::endl;
        shutdown();
        return -1;
    }

    AppOptions createOptions;
    auto graphicsDevice = std::shared_ptr<GraphicsDevice>(std::move(device));
    createOptions.graphicsDevice = graphicsDevice;
    createOptions.registerComponentSystem<RenderComponentSystem>();
    createOptions.registerComponentSystem<CameraComponentSystem>();
    createOptions.registerComponentSystem<AnimationComponentSystem>();
    createOptions.registerComponentSystem<LightComponentSystem>();
    createOptions.registerComponentSystem<ScriptComponentSystem>();

    auto engine = std::make_shared<Engine>(window);
    engine->init(createOptions);
    engine->setCanvasFillMode(FillMode::FILLMODE_FILL_WINDOW);
    engine->setCanvasResolution(ResolutionMode::RESOLUTION_AUTO);
    engine->start();

    const auto scene = engine->scene();
    scene->setAmbientLight(0.16f, 0.18f, 0.24f);
    scene->setExposure(1.35f);

    // Wide lines are unlit; this is for the tubes. A key from above and a cool
    // fill from the far side keep a round tube reading as round against a dark
    // ground, where a single light leaves half of it invisible.
    auto* keyLight = new Entity();
    keyLight->setEngine(engine.get());
    auto* keyComp = static_cast<LightComponent*>(keyLight->addComponent<LightComponent>());
    keyLight->setLocalEulerAngles(52, 35, 0);
    if (keyComp) {
        keyComp->setIntensity(2.4f);
        keyComp->setColor(Color(1.0f, 0.97f, 0.92f, 1.0f));
    }
    engine->root()->addChild(keyLight);

    auto* fillLight = new Entity();
    fillLight->setEngine(engine.get());
    auto* fillComp = static_cast<LightComponent*>(fillLight->addComponent<LightComponent>());
    fillLight->setLocalEulerAngles(20, -135, 0);
    if (fillComp) {
        fillComp->setIntensity(0.9f);
        fillComp->setColor(Color(0.65f, 0.78f, 1.0f, 1.0f));
    }
    engine->root()->addChild(fillLight);

    // ── Core ────────────────────────────────────────────────────────────

    vis::NavierStokesSceneParams params;

    // tau is the time remaining before the singularity. Starting well short of
    // it keeps the first frame legible; the bracket keys walk it down.
    params.coreParams.tau = 0.30f;

    // The true exponent is below 1/100, at which the core looks round on screen.
    // The paper exaggerates it in its own schematic and so does this.
    params.coreParams.h = 0.30f;

    // Tubes carry the figure and wide lines are built alongside them, so L can
    // swap to the cheap representation of the same trajectories.
    applyColorSource(params, ColorSource::RotationRate);

    auto core = vis::buildNavierStokesScene(engine.get(), graphicsDevice, params);
    if (!core) {
        spdlog::error("Failed to build the Navier-Stokes core visualization");
        shutdown();
        return -1;
    }
    core->scene()->setScreenSize(static_cast<float>(WINDOW_WIDTH), static_cast<float>(WINDOW_HEIGHT));

    // ── Camera ──────────────────────────────────────────────────────────

    // Frame the seeded region rather than the trace domain: the trajectories
    // stay near where they started, and the domain is only a stopping condition.
    // Viewed from slightly above the dividing plane, so both the inward spiral and
    // the axial outflow read.
    // Frame whichever of the two measured extents is larger. The column is much
    // taller than the swept disc is wide, so framing on the radius alone runs the
    // top and bottom off the screen.
    const auto [tracedHalfHeight, tracedRadius] = core->tracedExtent();
    const float sceneRadius =
        std::max(params.scale * std::max(tracedHalfHeight, tracedRadius), 1.0f);

    auto* camera = new Entity();
    camera->setEngine(engine.get());
    auto* cameraComp = static_cast<CameraComponent*>(camera->addComponent<CameraComponent>());
    camera->addComponent<ScriptComponent>();
    camera->setPosition(sceneRadius * 2.4f, sceneRadius * 1.1f, sceneRadius * 1.7f);
    engine->root()->addChild(camera);

    if (cameraComp && cameraComp->camera()) {
        cameraComp->camera()->setClearColor(Color(0.002f, 0.0025f, 0.004f, 1.0f));
        cameraComp->camera()->setNearClip(0.05f);
        cameraComp->camera()->setFarClip(400.0f);
    }

    auto* cameraControls = camera->script()->create<CameraControls>();
    cameraControls->setFocusPoint(Vector3(0.0f, 0.0f, 0.0f));
    cameraControls->setEnableFly(false);
    cameraControls->setMoveSpeed(2.0f * sceneRadius);
    cameraControls->setMoveFastSpeed(4.0f * sceneRadius);
    cameraControls->setMoveSlowSpeed(sceneRadius);
    cameraControls->setOrbitDistance(sceneRadius * 2.9f);
    cameraControls->storeResetState();

    // A display that is not high density has one device pixel per screen pixel,
    // so it needs the most help. A high-density one is already supersampling in
    // hardware and the render scale on top buys little for four times the pixels.
    const float pixelDensity = SDL_GetWindowPixelDensity(window);
    const int deviceMaxSamples = graphicsDevice->maxSamples();
    int aaLevel = pixelDensity < 1.5f ? 2 : 1;
    applyAa(cameraComp, kAaLevels[aaLevel], deviceMaxSamples);

    if (cameraComp) {
        // Temporal accumulation is the wrong tool here. Every frame of the
        // collapse is a fresh trace, so there is no previous frame to reuse and
        // TAA would smear one core across the next.
        auto taa = cameraComp->taa();
        taa.enabled = false;
        cameraComp->setTaa(taa);
    }

    // ── Main loop ───────────────────────────────────────────────────────

    ColorSource colorSource = ColorSource::RotationRate;

    // The collapse animation sweeps tau between these, geometrically rather than
    // linearly: every length and speed in the core is a power of tau, so equal
    // steps in its logarithm are what look like an even collapse.
    constexpr float kTauStart = 0.40f;
    constexpr float kTauEnd = 0.05f;
    constexpr float kSweepSeconds = 7.0f;

    bool animating = false;
    float sweepPhase = 0.0f;      // 0..2, a ping-pong over the tau range
    double rebuildSeconds = 0.05; // measured below, and the animation paces to it
    uint64_t lastRetraceEnd = SDL_GetPerformanceCounter();

    // Tracing and sweeping are pure CPU and take most of a rebuild; only the
    // upload needs the graphics device. So the first two run on a worker while
    // this thread keeps drawing and answering the mouse, and the result is
    // collected and uploaded here when it is ready. One job in flight at a time:
    // a second would only compete with the first for cores.
    std::future<vis::NavierStokesCoreFrame> pending;
    uint64_t pendingStarted = 0;

    // Frame and rebuild counters, reported once a second while the collapse runs
    // so its cost is something you can read rather than only feel in the mouse.
    double statWindow = 0.0;
    int statFrames = 0;
    int statRebuilds = 0;

    // Retracing on every tau step is the honest thing to do: the trajectories are
    // a property of the field at that instant, not something that can be warped
    // from the previous one.
    // A rebuild traces every trajectory and sweeps every tube from scratch, and
    // none of it can be reused from the frame before, because the trajectories
    // belong to the field at that instant. At full detail that is 71 ms of CPU
    // and 107 MB of vertex data; draft, with fewer trajectories, fewer steps and
    // fewer tube segments, costs 29 ms and 33 MB.
    const auto settleParams = [&](const float tau, const bool draft) {
        params.coreParams.tau = std::clamp(tau, 0.02f, 0.9f);
        applyColorSource(params, colorSource);
        params.seedsPerRing = draft ? 9 : 13;
        params.traceParams.steps = draft ? 450 : 600;
        params.tubeParams.segments = draft ? 6 : 10;
        params.initialRepresentation = core->scene()->representation();
    };

    const auto adopt = [&](vis::NavierStokesCoreFrame frame) {
        auto rebuilt = vis::uploadNavierStokesFrame(engine.get(), graphicsDevice, std::move(frame));
        if (!rebuilt) {
            spdlog::warn("[NavierStokes] Retrace produced nothing; keeping the current core");
            return;
        }
        core = std::move(rebuilt);
        core->scene()->setScreenSize(static_cast<float>(WINDOW_WIDTH), static_cast<float>(WINDOW_HEIGHT));
    };

    /// Rebuild on this thread, start to finish. For the discrete steps, where
    /// there is nothing else to do while it runs.
    const auto retrace = [&](const float tau, const bool draft) {
        const uint64_t started = SDL_GetPerformanceCounter();
        settleParams(tau, draft);
        adopt(vis::prepareNavierStokesFrame(params));
        lastRetraceEnd = SDL_GetPerformanceCounter();
        rebuildSeconds = static_cast<double>(lastRetraceEnd - started)
            / static_cast<double>(SDL_GetPerformanceFrequency());
    };

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("Core: [ ] step tau, SPACE run the collapse");
    spdlog::info("Draw: L tubes/wide lines, K colour source, A cycle anti-aliasing");

    bool running = true;
    const uint64_t perfFreq = SDL_GetPerformanceFrequency();
    uint64_t prevCounter = SDL_GetPerformanceCounter();

    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE) {
                running = false;
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_LEFTBRACKET) {
                retrace(params.coreParams.tau * 0.75f, false);
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_RIGHTBRACKET) {
                retrace(params.coreParams.tau / 0.75f, false);
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_SPACE) {
                animating = !animating;
                if (!animating) {
                    if (pending.valid()) {
                        pending.wait();
                        pending = {};
                    }
                    // Put the detail back on the frame the user is left looking at.
                    retrace(params.coreParams.tau, false);
                }
                spdlog::info("Collapse: {} ({:.0f} ms per rebuild)",
                    animating ? "running" : "paused", rebuildSeconds * 1000.0);
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_L) {
                core->scene()->toggleRepresentation();
                spdlog::info("Representation: {}",
                    core->scene()->representation() == vis::LineRepresentation::WideLines
                        ? "wide lines" : "tubes");
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_K) {
                colorSource = colorSource == ColorSource::RotationRate ? ColorSource::Speed
                            : colorSource == ColorSource::Speed        ? ColorSource::Position
                                                                       : ColorSource::RotationRate;
                // The tubes bake their colours into the mesh, so a colour change
                // means rebuilding rather than restyling.
                retrace(params.coreParams.tau, animating);
                spdlog::info("Colour source: {}", nameOf(colorSource));
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_A && cameraComp) {
                aaLevel = (aaLevel + 1) % static_cast<int>(std::size(kAaLevels));
                applyAa(cameraComp, kAaLevels[aaLevel], deviceMaxSamples);
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_F && cameraControls) {
                cameraControls->focus(Vector3(0.0f, 0.0f, 0.0f), sceneRadius * 2.0f);
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_R && cameraControls) {
                cameraControls->reset();
            } else if (event.type == SDL_EVENT_MOUSE_WHEEL && cameraControls) {
                cameraControls->addZoomInput(event.wheel.y);
            } else if (event.type == SDL_EVENT_PINCH_UPDATE && cameraControls) {
                cameraControls->addZoomInput((event.pinch.scale - 1.0f) * 10.0f);
            }
        }

        const uint64_t nowCounter = SDL_GetPerformanceCounter();
        const double dtSeconds = static_cast<double>(nowCounter - prevCounter) / static_cast<double>(perfFreq);
        prevCounter = nowCounter;

        if (animating) {
            sweepPhase += static_cast<float>(dtSeconds) / kSweepSeconds;
            while (sweepPhase >= 2.0f) {
                sweepPhase -= 2.0f;
            }

            // One job in flight is the whole pacing rule. This thread never waits
            // on the worker, so the collapse advances at whatever rate the worker
            // sustains, about twenty frames a second, while the window stays at
            // its refresh rate. While the rebuild ran here instead it needed a
            // wall-time budget to leave room for input, and even then the loop
            // managed a fifth of the refresh rate.
            if (!pending.valid()) {
                const float u = sweepPhase <= 1.0f ? sweepPhase : 2.0f - sweepPhase;
                settleParams(kTauStart * std::pow(kTauEnd / kTauStart, u), true);
                pendingStarted = SDL_GetPerformanceCounter();
                // By value: the worker must not read params while this thread
                // walks tau on for the next frame.
                pending = std::async(std::launch::async,
                    [snapshot = params]() { return vis::prepareNavierStokesFrame(snapshot); });
            }

            ++statFrames;
            statWindow += dtSeconds;
            if (statWindow >= 1.0) {
                spdlog::info("Collapse: {:.0f} frames/s, {:.0f} rebuilds/s, {:.0f} ms each",
                    statFrames / statWindow, statRebuilds / statWindow, rebuildSeconds * 1000.0);
                statWindow = 0.0;
                statFrames = 0;
                statRebuilds = 0;
            }
        }

        // Collect a finished job. Uploading is the only part that needs the
        // device, and it is the cheap part.
        if (pending.valid() &&
            pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            adopt(pending.get());
            pending = {};
            lastRetraceEnd = SDL_GetPerformanceCounter();
            rebuildSeconds = static_cast<double>(lastRetraceEnd - pendingStarted)
                / static_cast<double>(perfFreq);
            ++statRebuilds;
        }

        core->scene()->update();
        engine->update(static_cast<float>(dtSeconds));
        engine->render();
    }

    // The worker holds a copy of the params, not the scene, but it still has to
    // finish before the engine and device go away underneath the upload path.
    if (pending.valid()) {
        pending.wait();
    }

    shutdown();
    spdlog::info("*** VisuTwin Navier-Stokes Core Finished ***");
    return 0;
}
