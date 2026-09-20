//
// Navier-Stokes blowup core.
//
// A local incompressible motion collapsing onto a point: trajectories spiralling
// inward along a dividing plane and escaping along the axis, while the region
// they live in shrinks and everything in it speeds up. The field models the inner
// core of the singularity described in Section 2.1 of OpenAI's Navier-Stokes
// writeup.
//
// The camera holds the core at a constant size, the way a microscope held on a
// shrinking sample would, so what the collapse looks like is not a figure getting
// smaller but a column getting slender and a flow winding tighter. The two
// numbers that cannot survive that framing are printed instead: how much of its
// starting radius the core has left, and how much of its starting energy.
//
// Those two are the claim. Speeds rise without bound as tau falls, and the energy
// in the core falls to nothing anyway, because the region it occupies collapses
// faster than the speeds in it grow. Energy goes as tau^(1/2-3h), so that holds
// only while h < 1/6, which is why the exaggeration this picture uses is bounded
// and not a matter of taste.
//
// Nothing is retraced while it runs. The field is exactly self-similar, so the
// trace at one tau is the trace at every tau under a turn and a stretch, and the
// tube mesh carries per vertex the one quantity that turn needs. Tau is a uniform.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus on scene    R  reset camera     ESC  quit
//   [  ]  step tau toward and away from the singular time
//   SPACE  pause and resume the collapse, which starts running
//   G  guided framing: keep the figure framed as it stretches, or explore freely
//   L  switch tubes / wide lines             K  cycle the colour source
//   M  cycle anti-aliasing: off, standard, high
//   B  cycle effects: ambient occlusion and bloom are on; B cycles them off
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
#include <numbers>
#include <utility>

#include <QuartzCore/QuartzCore.hpp>

#include "extras/script/cameraControls.h"
#include "core/log.h"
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
#include "platform/input/keyboard.h"
#include "platform/input/mouse.h"
#include "platform/input/touchDevice.h"
#include "platform/graphics/metal/metalGraphicsDevice.h"
#include "scene/graphics/renderPassConstants.h"

#include "overlay/imguiOverlay.h"
#define IMGUI_IMPL_METAL_CPP
#include <imgui.h>

constexpr int WINDOW_WIDTH = 1100;
constexpr int WINDOW_HEIGHT = 800;

using namespace visutwin::canvas;

namespace
{
    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;

    /// The three ways of colouring the trajectories the figure makes sense of.
    enum class ColorSource { RotationRate, AxialEscape, Speed };

    /// Apply a colour source to both representations at once, so switching it
    /// means the same thing whichever one is on screen.
    void applyColorSource(vis::NavierStokesSceneParams& params, const ColorSource source)
    {
        params.tubeParams = vis::navierStokesTubeParams();
        params.wideLineStyle = vis::navierStokesWideLineStyle();
        params.colorByAxialEscape = source == ColorSource::AxialEscape;

        switch (source) {
        case ColorSource::Speed:
            // Speed alone hides the core: the fastest fluid is not the fastest
            // turning, which is exactly the distinction the caption draws.
            params.tubeParams.scalarFn = vis::lineScalars::speed();
            params.tubeParams.scalarRange.logScalar = false;
            params.wideLineStyle.scalar = vis::lineScalars::speed();
            params.wideLineStyle.range.logScalar = false;
            break;
        case ColorSource::AxialEscape:
            // Resolved during the sweep, where the range can be quoted in core
            // heights rather than guessed from the points.
            break;
        case ColorSource::RotationRate:
        default:
            break;
        }
    }

    const char* nameOf(const ColorSource source)
    {
        switch (source) {
        case ColorSource::Speed:       return "speed";
        case ColorSource::AxialEscape: return "distance escaped along the axis";
        default:                       return "angular rotation rate, log ramp";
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

    /// Optional effects, cycled by one key so every combination can be compared.
    ///
    /// Ambient occlusion runs in LIGHTING mode, not the default combine mode.
    /// Combine multiplies occlusion into the finished image, which would darken
    /// the picture by how densely the tubes are packed — a different quantity
    /// from the one the colour encodes, and indistinguishable from it once drawn.
    /// Lighting mode folds it into the shading instead, which reads as solidity
    /// without touching the hue: measured against the plain frame it moves colour
    /// by one and a half degrees.
    ///
    /// Bloom is the more invasive of the two. It lifts the background off black
    /// and spreads light past where a tube actually is, trading a little
    /// positional honesty for making the fast-turning core read as intense.
    enum class Effects { None, Ao, Bloom, AoAndBloom };

    const char* nameOf(const Effects effects)
    {
        switch (effects) {
        case Effects::Ao:         return "ambient occlusion";
        case Effects::Bloom:      return "bloom";
        case Effects::AoAndBloom: return "ambient occlusion + bloom";
        default:                  return "none";
        }
    }

    /// `occlusionUsable` is the caller's answer to whether the mesh on the GPU is
    /// the shape on screen.
    ///
    /// Occlusion is built on the depth prepass, and the prepass draws casters
    /// through the engine's shared depth-only program rather than through the
    /// material's own vertex stage — so while the collapse is running there, the
    /// prepass records the figure as traced and the occlusion would belong to a
    /// shape nobody is looking at. Better to drop the effect for those frames
    /// than to shade the picture by a shadow of a different object.
    void applyEffects(CameraComponent* cameraComp, const Effects effects,
                      const bool occlusionUsable)
    {
        if (!cameraComp) {
            return;
        }
        const bool wantAo = effects == Effects::Ao || effects == Effects::AoAndBloom;
        const bool bloom = effects == Effects::Bloom || effects == Effects::AoAndBloom;

        auto ssao = cameraComp->ssao();
        ssao.enabled = wantAo && occlusionUsable;
        ssao.type = SSAOTYPE_LIGHTING;
        ssao.intensity = 0.9f;
        // In world units, and a tube is under a tenth of one across. The default
        // of 30 would sample the whole figure and occlude everything equally.
        ssao.radius = 3.0f;
        ssao.samples = 16;
        ssao.blurEnabled = true;
        cameraComp->setSsao(ssao);

        auto rendering = cameraComp->rendering();
        rendering.bloomIntensity = bloom ? 0.035f : 0.0f;
        rendering.bloomBlurLevel = 8;
        cameraComp->setRendering(rendering);
    }

    /// What the figure is doing, in one line, keyed off how far in it is.
    const char* captionFor(const vis::NavierStokesCollapse& collapse)
    {
        if (collapse.radiusFraction > 0.85f) {
            return "Inward spiral. Axial escape.";
        }
        if (collapse.radiusFraction > 0.05f) {
            return "Smaller region. Faster flow.";
        }
        if (collapse.energyFraction > 0.35f) {
            return "Faster flow, and less energy in the core.";
        }
        return "Unbounded speed. Vanishing energy. No smooth continuation.";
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

    // The camera controls read the keyboard and mouse THROUGH the engine, not from
    // SDL, so without these the script that orbits, pans and zooms returns on its
    // first line every frame and the camera never moves. The loop below has to
    // forward each event for the same reason.
    createOptions.keyboard = std::make_shared<Keyboard>();
    createOptions.mouse = std::make_shared<Mouse>();
    createOptions.touch = std::make_shared<TouchDevice>();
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

    // The tau the field is traced at, and from here on the unit every other tau
    // is quoted against: the core radius at this instant is "100% of start".
    // Nothing about the picture depends on the value itself, since the collapse
    // is scale-free — only on how far the sweep below travels from it.
    constexpr float kReferenceTau = 0.30f;
    params.coreParams.tau = kReferenceTau;

    // The true exponent is below 1/100, at which the core looks round on screen.
    // The paper exaggerates it in its own schematic and so does this. Held below
    // 1/6 so the core's energy still vanishes as the singular time approaches,
    // which is the half of the claim a picture can get wrong without looking it.
    params.coreParams.h = 0.12f;

    // Tubes carry the figure and wide lines are built alongside them, so L can
    // swap to the cheap representation of the same trajectories.
    ColorSource colorSource = ColorSource::RotationRate;
    applyColorSource(params, colorSource);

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
    // top and bottom off the screen — and it only grows taller from here.
    const auto [startHalfHeight, startRadiusInField] = core->tracedExtent();
    const float startRadius = params.scale * std::max(startHalfHeight, startRadiusInField);

    auto* camera = new Entity();
    camera->setEngine(engine.get());
    auto* cameraComp = static_cast<CameraComponent*>(camera->addComponent<CameraComponent>());
    camera->addComponent<ScriptComponent>();
    camera->setPosition(startRadius * 2.4f, startRadius * 1.1f, startRadius * 1.7f);
    engine->root()->addChild(camera);

    if (cameraComp && cameraComp->camera()) {
        cameraComp->camera()->setClearColor(Color(0.002f, 0.0025f, 0.004f, 1.0f));
        cameraComp->camera()->setNearClip(0.05f);
        cameraComp->camera()->setFarClip(400.0f);
    }

    // Distance that keeps the whole figure on screen, fitted to the frustum rather
    // than taken as a multiple of the figure's size.
    //
    // A multiple cannot serve both ends of this sweep. At the reference tau the
    // disc of incoming blades is the widest thing in the picture and the height
    // that has to fit is the window's narrow axis; five decades later the column
    // is several times taller than the disc is wide and the two have traded
    // places. One constant tuned for either end clips the other.
    //
    // The margin is for the tail the extent measurement deliberately leaves out:
    // it is a high quantile, not a maximum, so a few trajectories always reach
    // past it and would otherwise cross the edge of the screen.
    constexpr float kFramingMargin = 1.3f;
    const auto framingDistance = [&]() {
        const auto [halfHeight, radius] = core->tracedExtent();

        float halfAngleTan = 0.414f;   // a 45 degree field, if the camera is not up yet
        bool fovIsHorizontal = false;
        if (cameraComp && cameraComp->camera()) {
            halfAngleTan = std::tan(cameraComp->camera()->fov() * 0.5f * std::numbers::pi_v<float> / 180.0f);
            fovIsHorizontal = cameraComp->camera()->horizontalFov();
        }

        int windowWidth = WINDOW_WIDTH;
        int windowHeight = WINDOW_HEIGHT;
        SDL_GetWindowSize(window, &windowWidth, &windowHeight);
        const float aspect = static_cast<float>(std::max(windowWidth, 1))
            / static_cast<float>(std::max(windowHeight, 1));

        const float tanVertical = fovIsHorizontal ? halfAngleTan / aspect : halfAngleTan;
        const float tanHorizontal = fovIsHorizontal ? halfAngleTan : halfAngleTan * aspect;

        const float needVertical = params.scale * halfHeight / std::max(tanVertical, 1.0e-3f);
        const float needHorizontal = params.scale * radius / std::max(tanHorizontal, 1.0e-3f);
        return std::max(std::max(needVertical, needHorizontal) * kFramingMargin, 1.0f);
    };

    auto* cameraControls = camera->script()->create<CameraControls>();
    cameraControls->setFocusPoint(Vector3(0.0f, 0.0f, 0.0f));
    cameraControls->setEnableFly(false);
    cameraControls->setMoveSpeed(2.0f * startRadius);
    cameraControls->setMoveFastSpeed(4.0f * startRadius);
    cameraControls->setMoveSlowSpeed(startRadius);
    cameraControls->setOrbitDistance(framingDistance());
    cameraControls->storeResetState();

    // Both on by default: the occlusion gives the bundle solidity where the tubes
    // pack together, and the bloom makes the fast-turning core read as intense
    // rather than merely orange. E cycles them off for comparison.
    Effects effects = Effects::AoAndBloom;
    bool occlusionUsable = !core->geometryIsStale();
    applyEffects(cameraComp, effects, occlusionUsable);
    spdlog::info("Effects: {}", nameOf(effects));

    // A display that is not high density has one device pixel per screen pixel,
    // so it needs the most help. A high-density one is already supersampling in
    // hardware and the render scale on top buys little for four times the pixels.
    const float pixelDensity = SDL_GetWindowPixelDensity(window);
    const int deviceMaxSamples = graphicsDevice->maxSamples();
    int aaLevel = pixelDensity < 1.5f ? 2 : 1;
    applyAa(cameraComp, kAaLevels[aaLevel], deviceMaxSamples);

    if (cameraComp) {
        // Temporal accumulation is the wrong tool here. The figure moves every
        // frame of the collapse and TAA would smear one instant across the next.
        auto taa = cameraComp->taa();
        taa.enabled = false;
        cameraComp->setTaa(taa);
    }

    // ── Readout ─────────────────────────────────────────────────────────

    auto* metalDevice = static_cast<MetalGraphicsDevice*>(graphicsDevice.get());
    ImGuiOverlay overlay;
    overlay.init(metalDevice, window);

    engine->on("postrender", [&]() {
        int ww = 0, wh = 0;
        SDL_GetWindowSize(window, &ww, &wh);
        overlay.setWindowSize(ww, wh);
        overlay.beginFrame();

        const auto& collapse = core->collapse();

        ImGui::SetNextWindowPos(ImVec2(16.0f, 16.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(360.0f, 0.0f));
        ImGui::Begin("Core", nullptr,
            ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoTitleBar |
            ImGuiWindowFlags_AlwaysAutoResize);

        ImGui::TextColored(ImVec4(0.94f, 0.96f, 0.98f, 1.0f), "The vanishing core");
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.45f, 0.55f, 0.62f, 0.9f), "NAVIER-STOKES");
        ImGui::Separator();
        ImGui::Spacing();

        // The radius is the number the picture cannot show, because holding the
        // core at a constant size is precisely dividing it out. Enough decimals
        // that it keeps moving after it stops being a percentage.
        ImGui::TextColored(ImVec4(0.45f, 0.55f, 0.62f, 0.9f), "MAGNIFIED VIEW");
        ImGui::Text("Core radius   %.4g%% of start", 100.0 * collapse.radiusFraction);
        ImGui::Text("Core speeds   %.4g x start", collapse.speedFactor);
        ImGui::Spacing();

        ImGui::TextColored(ImVec4(0.45f, 0.55f, 0.62f, 0.9f), "CORE ENERGY");
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, ImVec4(0.93f, 0.60f, 0.20f, 1.0f));
        char energyLabel[32];
        std::snprintf(energyLabel, sizeof(energyLabel), "%.3g%%", 100.0 * collapse.energyFraction);
        ImGui::ProgressBar(std::clamp(collapse.energyFraction, 0.0f, 1.0f),
            ImVec2(-1.0f, ImGui::GetFontSize() * 0.85f), energyLabel);
        ImGui::PopStyleColor();

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::TextWrapped("%s", captionFor(collapse));
        ImGui::TextColored(ImVec4(0.45f, 0.55f, 0.62f, 0.8f), "tau %.3g", collapse.tau);
        ImGui::TextColored(ImVec4(0.45f, 0.55f, 0.62f, 0.8f), "colour: %s", nameOf(colorSource));
        ImGui::End();

        overlay.endFrame();
        overlay.renderToGPU();
    });

    // ── Main loop ───────────────────────────────────────────────────────

    // The collapse sweeps tau geometrically rather than linearly: every length and
    // speed in the core is a power of tau, so equal steps in its logarithm are
    // what look like an even collapse. Six decades, which is where the radius
    // reaches a thousandth of its start and the column five times its height.
    constexpr float kTauEnd = 3.0e-7f;
    constexpr float kSweepSeconds = 11.0f;
    constexpr float kStepFactor = 0.35f;

    // How long tau has to hold still before the collapse is folded back into the
    // geometry. Long enough that walking the bracket keys does not start a sweep
    // per press, short enough that letting go feels like it settles.
    constexpr double kSettleSeconds = 0.4;

    float tau = kReferenceTau;

    // Running on arrival. The collapse is what the figure is about and it now
    // costs nothing to show; a still of one instant is the thing this used to be
    // stuck with, not the thing worth opening on. SPACE stops it.
    bool animating = true;
    float sweepPhase = 0.0f;      // 0..2, a ping-pong over the tau range
    bool guidedFraming = true;

    // Re-baking is the only expensive thing left, and it is not on the critical
    // path: the picture is already correct without it. So it runs on a worker and
    // is collected whenever it happens to be ready, with one job in flight at a
    // time — a second would only compete with the first for cores.
    double sweepWindow = 0.0;
    int sweepFrames = 0;

    std::future<vis::NavierStokesCoreFrame> pending;
    double sinceTauChanged = 0.0;
    bool rebakeWanted = false;

    const auto frameParams = [&]() {
        vis::NavierStokesSceneParams settled = params;
        applyColorSource(settled, colorSource);
        settled.initialRepresentation = core->scene()->representation();
        return settled;
    };

    const auto adopt = [&](vis::NavierStokesCoreFrame frame) {
        auto rebuilt = vis::uploadNavierStokesFrame(engine.get(), graphicsDevice, std::move(frame));
        if (!rebuilt) {
            spdlog::warn("[NavierStokes] Re-bake produced nothing; keeping the current core");
            return;
        }
        core = std::move(rebuilt);
        core->setTau(tau);
        spdlog::info("[NavierStokes] Collapse folded into the geometry at tau={:.3g}; "
            "occlusion is honest again", tau);
        core->scene()->setScreenSize(static_cast<float>(WINDOW_WIDTH), static_cast<float>(WINDOW_HEIGHT));
    };

    /// Put the figure at a tau. Free — one uniform — which is the whole point.
    const auto goTo = [&](const float next) {
        tau = std::clamp(next, kTauEnd, 0.9f);
        core->setTau(tau);
        sinceTauChanged = 0.0;
        rebakeWanted = true;

        if (guidedFraming && cameraControls) {
            cameraControls->setOrbitDistance(framingDistance());
        }
    };

    // The scene starts at the tau it was traced at; say where it should actually
    // be, so the picture and the readout agree from the first frame whether or not
    // those are the same number.
    goTo(tau);

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("Core: [ ] step tau, SPACE run the collapse, G guided framing");
    spdlog::info("Draw: L tubes/wide lines, K colour source, M anti-aliasing, B effects");
    spdlog::info("[NavierStokes] Traced once at tau={:.3g}; every other tau is that trace turned and stretched",
        kReferenceTau);

    bool running = true;
    const uint64_t perfFreq = SDL_GetPerformanceFrequency();
    uint64_t prevCounter = SDL_GetPerformanceCounter();

    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            // Both, always. ImGui reports whether it RECOGNISED an event, not
            // whether it should own it, so branching on that return would hand the
            // overlay every keystroke and leave the camera and the controls below
            // with nothing. What decides ownership is the capture flags, read
            // after the fact.
            overlay.processEvent(event);
            engine->handleInputEvent(event);

            // Dragging on the panel should not also orbit the scene behind it.
            if (cameraControls) {
                cameraControls->setInputBlocked(overlay.wantCaptureMouse());
            }

            // No matching gate for the keyboard. The overlay turns on ImGui's
            // keyboard navigation, which makes it claim the keyboard for as long
            // as it has anything focusable — so asking it would hand it every key
            // and leave none of the controls below reachable. There is nothing to
            // type into here: the panel is a readout.

            if (event.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE) {
                running = false;
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_LEFTBRACKET) {
                animating = false;
                goTo(tau * kStepFactor);
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_RIGHTBRACKET) {
                animating = false;
                goTo(tau / kStepFactor);
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_SPACE) {
                animating = !animating;
                if (animating) {
                    // Pick up the sweep where tau already is, so starting it does
                    // not jump the figure back to wherever the phase was left.
                    const float u = std::log(tau / kReferenceTau) / std::log(kTauEnd / kReferenceTau);
                    sweepPhase = std::clamp(u, 0.0f, 1.0f);
                }
                spdlog::info("Collapse: {}", animating ? "running" : "paused");
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_G) {
                guidedFraming = !guidedFraming;
                if (guidedFraming && cameraControls) {
                    cameraControls->setOrbitDistance(framingDistance());
                }
                spdlog::info("Framing: {}", guidedFraming ? "guided" : "explore freely");
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_L) {
                core->scene()->toggleRepresentation();
                spdlog::info("Representation: {}",
                    core->scene()->representation() == vis::LineRepresentation::WideLines
                        ? "wide lines" : "tubes");
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_K) {
                colorSource = colorSource == ColorSource::RotationRate ? ColorSource::AxialEscape
                            : colorSource == ColorSource::AxialEscape  ? ColorSource::Speed
                                                                       : ColorSource::RotationRate;
                // The tubes bake their colours into the mesh, so a colour change
                // means re-sweeping. It is the same job as a re-bake and goes the
                // same way: onto the worker, collected when it is ready.
                rebakeWanted = true;
                sinceTauChanged = kSettleSeconds;
                spdlog::info("Colour source: {}", nameOf(colorSource));
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_B && cameraComp) {
                effects = effects == Effects::None  ? Effects::Ao
                        : effects == Effects::Ao    ? Effects::Bloom
                        : effects == Effects::Bloom ? Effects::AoAndBloom
                                                    : Effects::None;
                applyEffects(cameraComp, effects, occlusionUsable);
                spdlog::info("Effects: {}", nameOf(effects));
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_M && cameraComp) {
                aaLevel = (aaLevel + 1) % static_cast<int>(std::size(kAaLevels));
                applyAa(cameraComp, kAaLevels[aaLevel], deviceMaxSamples);
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_F && cameraControls) {
                cameraControls->focus(Vector3(0.0f, 0.0f, 0.0f), framingDistance());
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_R && cameraControls) {
                cameraControls->reset();
            } else if (event.type == SDL_EVENT_MOUSE_WHEEL && cameraControls) {
                // Zooming is the user taking the camera over. Keeping the guided
                // distance after that would drag the view back on the next step.
                guidedFraming = false;
                cameraControls->addZoomInput(event.wheel.y);
            } else if (event.type == SDL_EVENT_PINCH_UPDATE && cameraControls) {
                guidedFraming = false;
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
            const float u = sweepPhase <= 1.0f ? sweepPhase : 2.0f - sweepPhase;
            goTo(kReferenceTau * std::pow(kTauEnd / kReferenceTau, u));

            // The old collapse retraced the field for every frame of this and ran
            // at a fifth of the refresh rate. Reporting it is how that stays true.
            ++sweepFrames;
            sweepWindow += dtSeconds;
            if (sweepWindow >= 2.0) {
                spdlog::info("Collapse: {:.0f} frames/s at tau={:.3g}",
                    sweepFrames / sweepWindow, tau);
                sweepWindow = 0.0;
                sweepFrames = 0;
            }
        } else {
            sinceTauChanged += dtSeconds;
        }

        // Fold the collapse back into the geometry once tau holds still. Nothing
        // on screen changes when this lands — it is the same shape, swept rather
        // than deformed — but the depth prepass can see it afterwards, and so can
        // the occlusion built on that.
        if (rebakeWanted && !pending.valid() && sinceTauChanged >= kSettleSeconds) {
            rebakeWanted = false;
            pending = std::async(std::launch::async,
                [settled = frameParams(), lines = core->scene()->lines(),
                 residual = core->residualCurl(), total = core->collapse().curl]() {
                    return vis::rebakeNavierStokesFrame(settled, lines, residual, total);
                });
        }

        if (pending.valid() &&
            pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            adopt(pending.get());
            pending = {};
        }

        if (cameraComp) {
            const bool nowUsable = !core->geometryIsStale();
            if (nowUsable != occlusionUsable) {
                occlusionUsable = nowUsable;
                applyEffects(cameraComp, effects, occlusionUsable);
            }
        }

        core->update();
        engine->update(static_cast<float>(dtSeconds));
        engine->render();
    }

    // The worker holds copies, not the scene, but it still has to finish before
    // the engine and device go away underneath the upload path.
    if (pending.valid()) {
        pending.wait();
    }

    overlay.shutdown();
    shutdown();
    spdlog::info("*** VisuTwin Navier-Stokes Core Finished ***");
    return 0;
}
