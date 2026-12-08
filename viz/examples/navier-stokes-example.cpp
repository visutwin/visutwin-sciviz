// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Navier-Stokes blowup core (after Section 2.1 of OpenAI's Navier-Stokes writeup): trajectories
// spiral in along a dividing plane and escape along the axis while the core collapses. The camera
// holds the core at constant size, so core radius and energy are printed instead. Tau is a uniform;
// nothing is retraced.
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

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <future>
#include <iterator>
#include <numbers>
#include <utility>

#include "core/log.h"
#include "exampleApp.h"
#include "../bridge/navierStokesScene.h"
#include "scene/graphics/renderPassConstants.h"


using namespace visutwin::canvas;

namespace
{
    enum class ColorSource { RotationRate, AxialEscape, Speed };

    /// Apply a colour source to both representations at once.
    void applyColorSource(vis::NavierStokesSceneParams& params, const ColorSource source)
    {
        params.tubeParams = vis::navierStokesTubeParams();
        params.wideLineStyle = vis::navierStokesWideLineStyle();
        params.colorByAxialEscape = source == ColorSource::AxialEscape;

        switch (source) {
        case ColorSource::Speed:
            // Speed alone hides the core: the fastest fluid is not the fastest turning.
            params.tubeParams.scalarFn = vis::lineScalars::speed();
            params.tubeParams.scalarRange.logScalar = false;
            params.wideLineStyle.scalar = vis::lineScalars::speed();
            params.wideLineStyle.range.logScalar = false;
            break;
        case ColorSource::AxialEscape:
            // Resolved during the sweep, where the range is quoted in core heights.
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

    /// Anti-aliasing for the offscreen target: MSAA plus a render scale that the compose
    /// blit filters back down. Above scale 2 returns are small and cost is quadratic.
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

        // Over-asking is silently clamped deeper down, so clamp here to log the truth.
        const int samples = std::min(level.samples, std::max(deviceMaxSamples, 1));

        cameraComp->setToneMapping(TONEMAP_ACES);

        auto rendering = cameraComp->rendering();
        rendering.samples = samples;
        rendering.renderTargetScale = level.renderScale;
        cameraComp->setRendering(rendering);

        spdlog::info("Anti-aliasing: {} ({}x MSAA, render scale {:.1f})",
            level.name, samples, level.renderScale);
    }

    /// Optional effects, cycled by one key. AO runs in LIGHTING mode: combine mode would
    /// darken by tube density, which reads as a colour change.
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

    /// `occlusionUsable`: whether the GPU mesh is the shape on screen. The depth prepass
    /// bypasses the collapse vertex stage, so AO is dropped while the collapse is unbaked.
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
        // World units; a tube is under 0.1 across, and the default of 30 occludes everything.
        ssao.radius = 3.0f;
        ssao.samples = 16;
        ssao.blurEnabled = true;
        cameraComp->setSsao(ssao);

        auto rendering = cameraComp->rendering();
        rendering.bloomIntensity = bloom ? 0.035f : 0.0f;
        rendering.bloomBlurLevel = 8;
        cameraComp->setRendering(rendering);
    }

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

    spdlog::info("*** VisuTwin Navier-Stokes Core Started ***");

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — Navier-Stokes Core", .ui = true});
    if (!app) {
        return 1;
    }
    auto* engine = &app->engine();
    const auto& graphicsDevice = app->device();
    app->setLook({.ambient = Color(0.16f, 0.18f, 0.24f, 1.0f), .exposure = 1.35f, .envAtlas = ""});

    // Key from above plus a cool fill from the far side keep tubes reading round (tubes only).
    app->addLight(Vector3(52, 35, 0), 2.4f, Color(1.0f, 0.97f, 0.92f, 1.0f));
    app->addLight(Vector3(20, -135, 0), 0.9f, Color(0.65f, 0.78f, 1.0f, 1.0f));

    vis::NavierStokesSceneParams params;

    // Reference tau: the unit other taus are quoted against ("100% of start").
    constexpr float kReferenceTau = 0.30f;
    params.coreParams.tau = kReferenceTau;

    // The true exponent is below 1/100 (core looks round); exaggerated like the paper's
    // schematic, but held below 1/6 so core energy still vanishes.
    params.coreParams.h = 0.12f;

    ColorSource colorSource = ColorSource::RotationRate;
    applyColorSource(params, colorSource);

    auto core = vis::buildNavierStokesScene(engine, graphicsDevice, params);
    if (!core) {
        spdlog::error("Failed to build the Navier-Stokes core visualization");
        return 1;
    }
    const auto applyScreenSize = [&]() {
        const auto [w, h] = app->windowSize();
        core->scene()->setScreenSize(w, h);
    };
    applyScreenSize();

    // Frame the seeded region (not the trace domain), slightly above the dividing plane,
    // on whichever measured extent is larger.
    const auto [startHalfHeight, startRadiusInField] = core->tracedExtent();
    const float startRadius = params.scale * std::max(startHalfHeight, startRadiusInField);

    BoundingBox startFrame;
    startFrame.setCenter(0.0f, 0.0f, 0.0f);
    startFrame.setHalfExtents(startRadius, 0.0f, 0.0f);
    auto& orbit = app->addOrbitCamera(startFrame,
        Vector3(startRadius * 2.4f, startRadius * 1.1f, startRadius * 1.7f), 1.0f);
    auto* cameraComp = orbit.camera;

    if (cameraComp && cameraComp->camera()) {
        cameraComp->camera()->setClearColor(Color(0.002f, 0.0025f, 0.004f, 1.0f));
        cameraComp->camera()->setNearClip(0.05f);
        cameraComp->camera()->setFarClip(400.0f);
    }

    // Fit distance to the frustum: the limiting extent swaps from disc width to column height
    // over the sweep. The margin covers trajectories past the quantile extent.
    constexpr float kFramingMargin = 1.3f;
    const auto framingDistance = [&]() {
        const auto [halfHeight, radius] = core->tracedExtent();

        float halfAngleTan = 0.414f;   // a 45 degree field, if the camera is not up yet
        bool fovIsHorizontal = false;
        if (cameraComp && cameraComp->camera()) {
            halfAngleTan = std::tan(cameraComp->camera()->fov() * 0.5f * std::numbers::pi_v<float> / 180.0f);
            fovIsHorizontal = cameraComp->camera()->horizontalFov();
        }

        const auto [windowWidth, windowHeight] = app->windowSize();
        const float aspect = std::max(windowWidth, 1.0f) / std::max(windowHeight, 1.0f);

        const float tanVertical = fovIsHorizontal ? halfAngleTan / aspect : halfAngleTan;
        const float tanHorizontal = fovIsHorizontal ? halfAngleTan : halfAngleTan * aspect;

        const float needVertical = params.scale * halfHeight / std::max(tanVertical, 1.0e-3f);
        const float needHorizontal = params.scale * radius / std::max(tanHorizontal, 1.0e-3f);
        return std::max(std::max(needVertical, needHorizontal) * kFramingMargin, 1.0f);
    };

    auto* cameraControls = orbit.controls;
    cameraControls->setMoveSpeed(2.0f * startRadius);
    cameraControls->setMoveFastSpeed(4.0f * startRadius);
    cameraControls->setMoveSlowSpeed(startRadius);
    cameraControls->setOrbitDistance(framingDistance());
    cameraControls->storeResetState();

    // Both on by default; B cycles them off for comparison.
    Effects effects = Effects::AoAndBloom;
    bool occlusionUsable = !core->geometryIsStale();
    applyEffects(cameraComp, effects, occlusionUsable);
    spdlog::info("Effects: {}", nameOf(effects));

    // A high-density display already supersamples in hardware, so the render scale buys little.
    const float pixelDensity = SDL_GetWindowPixelDensity(app->window());
    const int deviceMaxSamples = graphicsDevice->maxSamples();
    int aaLevel = pixelDensity < 1.5f ? 2 : 1;
    applyAa(cameraComp, kAaLevels[aaLevel], deviceMaxSamples);

    if (cameraComp) {
        // No TAA: the figure moves every frame and TAA would smear it.
        auto taa = cameraComp->taa();
        taa.enabled = false;
        cameraComp->setTaa(taa);
    }

    const Color muted(0.45f, 0.55f, 0.62f, 1.0f);
    ui::Panel* readout = app->kit()->createPanel(app->uiScreen(), {.offset = Vector2(16.0f, 16.0f), .width = 360.0f,
                                                                   .titleBar = false});
    ui::Container* heading = readout->row();
    heading->label("The vanishing core", {.bold = true, .color = Color(0.94f, 0.96f, 0.98f, 1.0f)});
    heading->label("NAVIER-STOKES", {.color = muted});
    readout->separator();

    // The radius is the number the picture cannot show (the camera divides it out).
    readout->label("MAGNIFIED VIEW", {.color = muted});
    ui::Label* radiusText = readout->label("");
    ui::Label* speedText = readout->label("");
    readout->label("CORE ENERGY", {.color = muted});
    ui::ProgressBar* energyBar = readout->progressBar();
    energyBar->setColor(Color(0.93f, 0.60f, 0.20f, 1.0f));
    readout->separator();
    ui::Label* caption = readout->label("", {.wrap = true});
    ui::Label* tauText = readout->label("", {.color = muted});
    ui::Label* colourText = readout->label("", {.color = muted});

    const auto updateReadout = [&]() {
        const auto& collapse = core->collapse();
        char text[96];
        std::snprintf(text, sizeof(text), "Core radius   %.4g%% of start", 100.0 * collapse.radiusFraction);
        radiusText->setText(text);
        std::snprintf(text, sizeof(text), "Core speeds   %.4g x start", static_cast<double>(collapse.speedFactor));
        speedText->setText(text);
        energyBar->setFraction(std::clamp(collapse.energyFraction, 0.0f, 1.0f));
        std::snprintf(text, sizeof(text), "%.3g%%", 100.0 * collapse.energyFraction);
        energyBar->setOverlay(text);
        caption->setText(captionFor(collapse));
        std::snprintf(text, sizeof(text), "tau %.3g", static_cast<double>(collapse.tau));
        tauText->setText(text);
        colourText->setText(std::string("colour: ") + nameOf(colorSource));
    };

    // Sweep tau geometrically: every length and speed is a power of tau.
    constexpr float kTauEnd = 3.0e-7f;
    constexpr float kSweepSeconds = 11.0f;
    constexpr float kStepFactor = 0.35f;

    // How long tau must hold still before the collapse is re-baked into the geometry.
    constexpr double kSettleSeconds = 0.4;

    float tau = kReferenceTau;

    bool animating = true;
    float sweepPhase = 0.0f;      // 0..2, a ping-pong over the tau range
    bool guidedFraming = true;

    // Re-baking runs on a worker, one job in flight; the picture is correct without it.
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
        auto rebuilt = vis::uploadNavierStokesFrame(engine, graphicsDevice, std::move(frame));
        if (!rebuilt) {
            spdlog::warn("[NavierStokes] Re-bake produced nothing; keeping the current core");
            return;
        }
        core = std::move(rebuilt);
        core->setTau(tau);
        spdlog::info("[NavierStokes] Collapse folded into the geometry at tau={:.3g}; "
            "occlusion is honest again", tau);
        applyScreenSize();
    };

    /// Put the figure at a tau; one uniform write.
    const auto goTo = [&](const float next) {
        tau = std::clamp(next, kTauEnd, 0.9f);
        core->setTau(tau);
        sinceTauChanged = 0.0;
        rebakeWanted = true;

        if (guidedFraming && cameraControls) {
            cameraControls->setOrbitDistance(framingDistance());
        }
    };

    // Sync the scene to the starting tau so picture and readout agree from the first frame.
    goTo(tau);

    spdlog::info("Controls: LMB/RMB orbit, Shift/MMB pan, Wheel zoom, F focus, R reset, ESC quit");
    spdlog::info("Core: [ ] step tau, SPACE run the collapse, G guided framing");
    spdlog::info("Draw: L tubes/wide lines, K colour source, M anti-aliasing, B effects");
    spdlog::info("[NavierStokes] Traced once at tau={:.3g}; every other tau is that trace turned and stretched",
        kReferenceTau);

    app->frameTime();
    bool running = true;
    while (running) {
        // Wait for the frame slot before polling input, so input is as fresh as possible.
        engine->waitForNextFrame();
        // Unhandled events fall through to the app's standard keys (Esc, T, N).
        running = app->pollEvents([&](const SDL_Event& event) -> bool {
            if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_LEFTBRACKET) {
                animating = false;
                goTo(tau * kStepFactor);
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_RIGHTBRACKET) {
                animating = false;
                goTo(tau / kStepFactor);
            } else if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_SPACE) {
                animating = !animating;
                if (animating) {
                    // Resume the sweep from the current tau rather than the old phase.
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
                // Tube colours are baked into the mesh, so a colour change needs a re-sweep.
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
                // Zooming hands the camera to the user; stop guided framing.
                guidedFraming = false;
            } else {
                return false;
            }
            return true;
        });
        if (!running) {
            break;
        }

        const double dtSeconds = app->frameTime();

        if (animating) {
            sweepPhase += static_cast<float>(dtSeconds) / kSweepSeconds;
            while (sweepPhase >= 2.0f) {
                sweepPhase -= 2.0f;
            }
            const float u = sweepPhase <= 1.0f ? sweepPhase : 2.0f - sweepPhase;
            goTo(kReferenceTau * std::pow(kTauEnd / kReferenceTau, u));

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

        // Fold the collapse back into the geometry once tau holds still, so the depth
        // prepass and AO see it.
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
        updateReadout();
        engine->update(static_cast<float>(dtSeconds));
        engine->render();
    }

    // The worker must finish before the engine and device go away.
    if (pending.valid()) {
        pending.wait();
    }

    spdlog::info("*** VisuTwin Navier-Stokes Core Finished ***");
    return 0;
}
