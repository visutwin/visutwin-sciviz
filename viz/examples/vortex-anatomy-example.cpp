// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Vortex Anatomy: two antiparallel vortex tubes that pinch and reconnect into hairpins. The flow is a
// kinematic model (Biot-Savart of prescribed filaments plus an axial core flow), not a simulation.
// Layers: Q / lambda2 cores, forward and backward FTLE, a stream surface, pathlines, critical points,
// a contour slice and a line probe.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom
//   F  focus    R  reset camera    ESC  quit
//   1..5  story modes:
//         1 Vortex Cores   2 LCS Skeleton   3 Ribbon Roll-up   4 Cross-Section Lab   5 Full Symphony
//   Space  play / pause        [ ]  step time (mode 4: move the slice)
//   Q  Q-criterion / -lambda2 cores    B  axes on / off
//   hover a pathline  highlight    click  select / deselect    A  clear selection
//

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/log.h"
#include "exampleApp.h"

#include "../algorithms/flowFeatures3d.h"
#include "../algorithms/ftleComputer3d.h"
#include "../algorithms/parallel.h"
#include "../components/colorLegend.h"
#include "../components/isosurface.h"
#include "../components/pathlines.h"
#include "../components/probe.h"
#include "../components/slice.h"
#include "../components/streamSurface.h"
#include "../components/timeSeriesSource.h"
#include "../components/volumeAxes.h"
#include "../components/volumeRender.h"
#include "../data/selection.h"
#include "../data/transferFunctionPresets.h"
#include "../temporal/timeSeries.h"
#include "../types/timeVaryingSampler3d.h"

using namespace visutwin::canvas;

namespace
{
    constexpr int kFrames = 25;
    constexpr float kTimeSpan = 12.0f;          // s: a few turns around a core
    constexpr vis::Vec3i kDims{64, 40, 40};
    const vis::Domain3D kDomain{{0.0f, 0.0f, 0.0f}, {16.0f, 10.0f, 10.0f}};
    constexpr float kCoreRadius = 1.15f;
    constexpr float kCirculation = 24.0f;
    constexpr float kAxialFlow = 0.34f;         // per unit of filament length; about 0.95 m/s on a core
    constexpr float kHalfGap = 2.85f;           // tube axes at z = 5 -/+ this, far from the pinch
    constexpr float kPinchX = 8.0f;
    constexpr int kMaxMarkers = 8;

    constexpr const char* kModeNames[5] = {
        "1  Vortex Cores",
        "2  LCS Skeleton",
        "3  Ribbon Roll-up",
        "4  Cross-Section Lab",
        "5  Full Symphony"
    };

    float smoothstep(const float edge0, const float edge1, const float x)
    {
        const float u = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
        return u * u * (3.0f - 2.0f * u);
    }

    struct Filament
    {
        std::vector<vis::Vec3f> points;
    };

    /// Biot-Savart with a Rosenhead core, plus a flow along the core away from the pinch plane.
    vis::Vec3f induced(const Filament& filament, const vis::Vec3f& p)
    {
        constexpr float kInvFourPi = 0.0795774715f;
        const float sigma2 = kCoreRadius * kCoreRadius;
        vis::Vec3f u{0.0f, 0.0f, 0.0f};
        for (size_t i = 0; i + 1 < filament.points.size(); ++i) {
            const vis::Vec3f& a = filament.points[i];
            const vis::Vec3f& b = filament.points[i + 1];
            const vis::Vec3f dl{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
            const vis::Vec3f mid{0.5f * (a[0] + b[0]), 0.5f * (a[1] + b[1]), 0.5f * (a[2] + b[2])};
            const vis::Vec3f r{p[0] - mid[0], p[1] - mid[1], p[2] - mid[2]};
            const float r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            const float d2 = r2 + sigma2;
            const float swirl = kCirculation * kInvFourPi / (d2 * std::sqrt(d2));
            u[0] += (dl[1] * r[2] - dl[2] * r[1]) * swirl;
            u[1] += (dl[2] * r[0] - dl[0] * r[2]) * swirl;
            u[2] += (dl[0] * r[1] - dl[1] * r[0]) * swirl;
            // Along the tangent, towards +x for x > 8 and -x for x < 8; none where the filament runs across x.
            const float length = std::sqrt(dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2]);
            if (r2 < 12.0f * sigma2) {
                const float axial = kAxialFlow * std::tanh((mid[0] - kPinchX) * 0.45f) * std::exp(-r2 / (1.9f * sigma2)) *
                    dl[0] / std::max(length, 1.0e-6f);
                u[0] += dl[0] * axial;
                u[1] += dl[1] * axial;
                u[2] += dl[2] * axial;
            }
        }
        return u;
    }

    /// Two antiparallel filaments bowing in towards (8, 5, 5).
    std::array<Filament, 2> approachingFilaments(const float u)
    {
        constexpr int kSegs = 24;
        const float approach = smoothstep(0.0f, 0.65f, u);
        Filament front, back;
        for (int i = 0; i <= kSegs; ++i) {
            const float s = float(i) / float(kSegs);
            const auto point = [&](const float x, const float side) -> vis::Vec3f {
                const float dx = (x - kPinchX) / 3.6f;
                const float bump = approach * std::exp(-dx * dx);
                return {x, 5.0f + 0.55f * bump, 5.0f + side * (kHalfGap - 2.05f * bump)};
            };
            front.points.push_back(point(-2.5f + 21.0f * s, -1.0f));
            back.points.push_back(point(18.5f - 21.0f * s, 1.0f));
        }
        return {std::move(front), std::move(back)};
    }

    /// How far each hairpin's tip has drawn back from the pinch plane.
    float tipRetreat(const float u)
    {
        return 0.65f + 2.35f * smoothstep(0.32f, 1.0f, u);
    }

    /// The two hairpins they become, their tips drawing apart along x.
    std::array<Filament, 2> hairpinFilaments(const float u)
    {
        constexpr int kHalfSegs = 14;
        const float recoil = smoothstep(0.32f, 1.0f, u);
        const float tipLeft = kPinchX - tipRetreat(u);
        const float tipRight = kPinchX + tipRetreat(u);
        const float lift = 0.65f * (1.0f - 0.30f * recoil);
        Filament left, right;
        for (int i = -kHalfSegs; i <= kHalfSegs; ++i) {
            const float s = float(i) / float(kHalfSegs);
            const float y = 5.0f + lift * std::exp(-4.0f * s * s);
            const float dz = kHalfGap * std::tanh(2.4f * s);
            left.points.push_back({-2.5f + (tipLeft + 2.5f) * (1.0f - s * s), y, 5.0f + dz});
            right.points.push_back({18.5f - (18.5f - tipRight) * (1.0f - s * s), y, 5.0f - dz});
        }
        return {std::move(left), std::move(right)};
    }

    /// The flow at progress u in [0, 1], in the frame the tubes rest in.
    std::shared_ptr<vis::VectorField3D> makeReconnectionField(const float u)
    {
        const auto before = approachingFilaments(u);
        const auto after = hairpinFilaments(u);
        const float w = smoothstep(0.25f, 0.78f, u);

        const auto raw = [&](const vis::Vec3f& p) -> vis::Vec3f {
            vis::Vec3f v{0.0f, 0.0f, 0.0f};
            const auto add = [&](const std::array<Filament, 2>& pair, const float weight) {
                if (weight <= 0.0f) {
                    return;
                }
                for (const Filament& filament : pair) {
                    const vis::Vec3f part = induced(filament, p);
                    for (int c = 0; c < 3; ++c) {
                        v[c] += weight * part[c];
                    }
                }
            };
            add(before, 1.0f - w);
            add(after, w);
            return v;
        };

        // Each tube is carried along y by the other; measured on the axes away from the pinch.
        float drift = 0.0f;
        for (const float x : {1.5f, 14.5f}) {
            for (const float side : {-1.0f, 1.0f}) {
                drift += 0.25f * raw({x, 5.0f, 5.0f + side * kHalfGap})[1];
            }
        }

        auto field = std::make_shared<vis::VectorField3D>();
        field->domain = kDomain;
        field->resize(kDims);
        field->quantity = "velocity";
        field->unit = "m/s";
        field->axisNames = {"x", "y", "z"};
        field->axisUnits = {"mm", "mm", "mm"};

        vis::parallelChunks(static_cast<size_t>(kDims[2]), vis::parallelThreads(static_cast<size_t>(kDims[2])),
            [&](unsigned, const size_t zBegin, const size_t zEnd) {
                for (size_t k = zBegin; k < zEnd; ++k) {
                    const float z = kDomain.min[2] + kDomain.extentZ() * float(k) / float(kDims[2] - 1);
                    for (int j = 0; j < kDims[1]; ++j) {
                        const float y = kDomain.min[1] + kDomain.extentY() * float(j) / float(kDims[1] - 1);
                        for (int i = 0; i < kDims[0]; ++i) {
                            const float x = kDomain.min[0] + kDomain.extentX() * float(i) / float(kDims[0] - 1);
                            vis::Vec3f v = raw({x, y, z});
                            v[1] -= drift;
                            field->at(i, j, static_cast<int>(k)) = v;
                        }
                    }
                }
            });
        field->touch();
        return field;
    }

    void describe(vis::Volume3D& vol, const vis::VectorField3D& field, const char* quantity, const char* unit)
    {
        vol.quantity = quantity;
        vol.unit = unit;
        vol.axisNames = field.axisNames;
        vol.axisUnits = field.axisUnits;
        vol.touch();
    }

    std::shared_ptr<vis::Volume3D> makeSpeedVolume(const vis::VectorField3D& field)
    {
        auto vol = std::make_shared<vis::Volume3D>();
        vol->domain = field.domain;
        vol->resize(field.dims);
        for (size_t i = 0; i < field.values.size(); ++i) {
            const vis::Vec3f& v = field.values[i];
            vol->data[i] = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }
        describe(*vol, field, "speed", "m/s");
        return vol;
    }

    /// Negated, so cores are positive as with Q.
    std::shared_ptr<vis::Volume3D> makeNegLambda2Volume(const vis::VectorField3D& field)
    {
        auto vol = std::make_shared<vis::Volume3D>(vis::FlowFeatures3D::lambda2(field));
        for (float& v : vol->data) {
            v = -v;
        }
        describe(*vol, field, "-lambda2", "1/s^2");
        return vol;
    }

    std::shared_ptr<vis::Volume3D> makeQCriterionVolume(const vis::VectorField3D& field)
    {
        auto vol = std::make_shared<vis::Volume3D>(vis::FlowFeatures3D::qCriterion(field));
        describe(*vol, field, "Q", "1/s^2");
        return vol;
    }

    /// The axis of the z > 5 tube where it crosses x: the largest Q there, refined by its neighbours.
    vis::Vec3f coreAt(const vis::Volume3D& q, const float x)
    {
        const int i = std::clamp(static_cast<int>(std::lround((x - kDomain.min[0]) / kDomain.extentX() * float(kDims[0] - 1))),
            0, kDims[0] - 1);
        int bestJ = kDims[1] / 2, bestK = 3 * kDims[2] / 4;
        float best = -std::numeric_limits<float>::max();
        for (int k = kDims[2] / 2 + 1; k < kDims[2] - 1; ++k) {
            for (int j = 1; j < kDims[1] - 1; ++j) {
                if (q.at(i, j, k) > best) {
                    best = q.at(i, j, k);
                    bestJ = j;
                    bestK = k;
                }
            }
        }
        float sum = 0.0f, sumJ = 0.0f, sumK = 0.0f;
        for (int k = bestK - 1; k <= bestK + 1; ++k) {
            for (int j = bestJ - 1; j <= bestJ + 1; ++j) {
                const float weight = std::max(q.at(i, j, k), 0.0f);
                sum += weight;
                sumJ += weight * float(j);
                sumK += weight * float(k);
            }
        }
        const float j = sum > 0.0f ? sumJ / sum : float(bestJ);
        const float k = sum > 0.0f ? sumK / sum : float(bestK);
        return {kDomain.min[0] + kDomain.extentX() * float(i) / float(kDims[0] - 1),
            kDomain.min[1] + kDomain.extentY() * j / float(kDims[1] - 1),
            kDomain.min[2] + kDomain.extentZ() * k / float(kDims[2] - 1)};
    }

    /// A short line along the core, just outside it: one radius, so the surface winds as a band.
    std::vector<vis::Vec3f> ribbonSeeds(const vis::Vec3f& core)
    {
        constexpr int kCount = 10;
        std::vector<vis::Vec3f> seeds;
        for (int i = 0; i < kCount; ++i) {
            seeds.push_back({core[0] + 0.9f * (float(i) / float(kCount - 1) - 0.5f), core[1] + 1.0f, core[2]});
        }
        return seeds;
    }

    /// One 1-2-1 pass along each axis: takes the voxel steps off the ridges.
    void soften(vis::Volume3D& vol)
    {
        const int n[3] = {vol.dims[0], vol.dims[1], vol.dims[2]};
        std::vector<float> line;
        for (int axis = 0; axis < 3; ++axis) {
            const int a = (axis + 1) % 3, b = (axis + 2) % 3;
            line.resize(static_cast<size_t>(n[axis]));
            for (int q = 0; q < n[b]; ++q) {
                for (int p = 0; p < n[a]; ++p) {
                    int at[3];
                    at[a] = p;
                    at[b] = q;
                    for (int i = 0; i < n[axis]; ++i) {
                        at[axis] = i;
                        line[static_cast<size_t>(i)] = vol.at(at[0], at[1], at[2]);
                    }
                    for (int i = 0; i < n[axis]; ++i) {
                        at[axis] = i;
                        const float before = line[static_cast<size_t>(std::max(i - 1, 0))];
                        const float after = line[static_cast<size_t>(std::min(i + 1, n[axis] - 1))];
                        vol.at(at[0], at[1], at[2]) = 0.25f * before + 0.5f * line[static_cast<size_t>(i)] + 0.25f * after;
                    }
                }
            }
        }
    }

    /// FTLE grows where particles leave the box; faded out near the walls, and the low end cut to leave the ridges.
    void keepRidges(vis::Volume3D& vol)
    {
        soften(vol);
        const float hi = std::max(vol.valueRange().second, 1.0e-6f);
        const int nx = vol.dims[0], ny = vol.dims[1], nz = vol.dims[2];
        for (int k = 0; k < nz; ++k) {
            const float fz = float(k) / float(nz - 1);
            const float mz = smoothstep(0.0f, 0.14f, fz) * smoothstep(0.0f, 0.14f, 1.0f - fz);
            for (int j = 0; j < ny; ++j) {
                const float fy = float(j) / float(ny - 1);
                const float my = smoothstep(0.0f, 0.14f, fy) * smoothstep(0.0f, 0.14f, 1.0f - fy);
                for (int i = 0; i < nx; ++i) {
                    const float fx = float(i) / float(nx - 1);
                    const float mx = smoothstep(0.0f, 0.10f, fx) * smoothstep(0.0f, 0.10f, 1.0f - fx);
                    vol.at(i, j, k) = mx * my * mz * std::max(vol.at(i, j, k), 0.0f) / hi;
                }
            }
        }
        vol.touch();
    }

    /// Repelling ridges: clear, then amber to magenta.
    std::vector<vis::TFStop> forwardFtleStops()
    {
        return {
            {0.00f, {0.90f, 0.45f, 0.10f, 0.00f}},
            {0.60f, {0.95f, 0.50f, 0.12f, 0.00f}},
            {0.74f, {1.00f, 0.62f, 0.16f, 0.30f}},
            {0.86f, {0.98f, 0.30f, 0.55f, 0.80f}},
            {1.00f, {1.00f, 0.85f, 0.70f, 1.00f}},
        };
    }

    /// Attracting ridges: clear, then cyan.
    std::vector<vis::TFStop> backwardFtleStops()
    {
        return {
            {0.00f, {0.05f, 0.60f, 0.90f, 0.00f}},
            {0.60f, {0.05f, 0.65f, 0.92f, 0.00f}},
            {0.74f, {0.10f, 0.78f, 0.98f, 0.30f}},
            {0.86f, {0.40f, 0.94f, 1.00f, 0.80f}},
            {1.00f, {0.90f, 1.00f, 1.00f, 1.00f}},
        };
    }

    bool isSaddle(const vis::CriticalPointType type)
    {
        return type == vis::CriticalPointType::Saddle || type == vis::CriticalPointType::SpiralSaddle;
    }

    Color colorOfCriticalPoint(const vis::CriticalPointType type)
    {
        switch (type) {
        case vis::CriticalPointType::Saddle:
        case vis::CriticalPointType::SpiralSaddle:
            return Color(1.00f, 0.16f, 0.22f, 1.0f);
        case vis::CriticalPointType::SpiralSource:
        case vis::CriticalPointType::SpiralSink:
            return Color(0.12f, 0.95f, 0.45f, 1.0f);
        case vis::CriticalPointType::Source:
        case vis::CriticalPointType::Sink:
            return Color(1.00f, 0.80f, 0.20f, 1.0f);
        default:
            return Color(0.85f, 0.92f, 1.00f, 1.0f);
        }
    }

    /// Rings of seeds inside both tubes, either side of the pinch.
    std::vector<vis::Vec3f> pathlineSeeds()
    {
        constexpr float kPi = 3.14159265f;
        constexpr float kRadii[3] = {0.45f, 0.75f, 1.05f};
        std::vector<vis::Vec3f> seeds;
        for (const float x : {5.6f, 10.4f}) {
            for (const float side : {-1.0f, 1.0f}) {
                for (int a = 0; a < 3; ++a) {
                    const float angle = 2.0f * kPi * float(a) / 3.0f + (side > 0.0f ? 0.6f : 0.0f);
                    seeds.push_back({x, 5.0f + kRadii[a] * std::sin(angle), 5.0f + side * kHalfGap + kRadii[a] * std::cos(angle)});
                }
            }
        }
        return seeds;
    }

    int presetIndex(const std::string& name)
    {
        const auto names = vis::presets::names();
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == name) {
                return static_cast<int>(i);
            }
        }
        return 0;
    }

    template <class S>
    S* addScript(Engine& engine, Entity* entity)
    {
        if (!engine.scripts()->has(S::scriptName())) {
            engine.scripts()->template registerType<S>();
        }
        return entity->script()->template create<S>();
    }

    /// The nearest drawn line within `reach` of the ray.
    bool lineUnderRay(const vis::Pathlines& lines, const vis::Selection& selection, const Vector3& origin,
        const Vector3& direction, const float reach, uint32_t& seedIndex)
    {
        float best = std::numeric_limits<float>::max();
        bool found = false;
        for (const vis::Polyline3D& line : lines.lines().lines) {
            const auto seed = static_cast<uint32_t>(line.seedIndex);
            if (selection.isFiltered(seed)) {
                continue;
            }
            for (const vis::LineVertex3D& vertex : line.vertices) {
                const Vector3 to = Vector3(vertex.position[0], vertex.position[1], vertex.position[2]) - origin;
                const float along = to.dot(direction);
                if (along <= 0.0f) {
                    continue;
                }
                const float across = (to - direction * along).length();
                if (across <= reach && along < best) {
                    best = along;
                    seedIndex = seed;
                    found = true;
                }
            }
        }
        return found;
    }

    Vector3 fraction(const vis::Vec3f& p)
    {
        return {(p[0] - kDomain.min[0]) / kDomain.extentX(), (p[1] - kDomain.min[1]) / kDomain.extentY(),
            (p[2] - kDomain.min[2]) / kDomain.extentZ()};
    }
}

int main(const int argc, char** argv)
{
    log::init();
    spdlog::info("*** VisuTwin Vortex Anatomy Example Started ***");

    auto app = vis::example::ExampleApp::create(
        {.title = "VisuTwin — Vortex Anatomy", .width = 1280, .height = 860, .ui = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.14f, 0.16f, 0.22f, 1.0f), .exposure = 1.15f, .skyboxMip = 4, .skyboxIntensity = 0.025f});
    app->addKeyAndFillLights();

    // The series and what is derived from each frame.
    const auto t0 = std::chrono::steady_clock::now();
    const auto velocitySeries = std::make_shared<vis::TimeSeries<vis::VectorField3D>>(kFrames);
    const auto qSeries = std::make_shared<vis::TimeSeries<vis::Volume3D>>(kFrames);
    const auto l2Series = std::make_shared<vis::TimeSeries<vis::Volume3D>>(kFrames);
    const auto speedSeries = std::make_shared<vis::TimeSeries<vis::Volume3D>>(kFrames);
    std::vector<std::vector<vis::CriticalPoint>> criticalPoints(kFrames);
    std::vector<vis::Vec3f> ribbonCores(kFrames);
    std::shared_ptr<const vis::VectorField3D> firstField;

    float qMax = 0.0f, l2Max = 0.0f, speedMax = 0.0f;
    for (int f = 0; f < kFrames; ++f) {
        const float u = float(f) / float(kFrames - 1);
        const float time = u * kTimeSpan;
        auto vel = makeReconnectionField(u);
        auto qVol = makeQCriterionVolume(*vel);
        auto l2Vol = makeNegLambda2Volume(*vel);
        auto spdVol = makeSpeedVolume(*vel);

        qMax = std::max(qMax, qVol->valueRange().second);
        l2Max = std::max(l2Max, l2Vol->valueRange().second);
        speedMax = std::max(speedMax, spdVol->valueRange().second);
        ribbonCores[static_cast<size_t>(f)] = coreAt(*qVol, std::min(6.2f, kPinchX - tipRetreat(u) - 1.2f));

        // Zeros near the walls are the box's doing, not the flow's.
        for (const vis::CriticalPoint& cp : vis::FlowFeatures3D::criticalPoints(*vel)) {
            const Vector3 at = fraction(cp.position);
            if (std::min({at.getX(), at.getY(), at.getZ()}) > 0.08f && std::max({at.getX(), at.getY(), at.getZ()}) < 0.92f) {
                criticalPoints[static_cast<size_t>(f)].push_back(cp);
            }
        }
        if (!firstField) {
            firstField = vel;
        }
        velocitySeries->push(time, std::move(vel));
        qSeries->push(time, std::move(qVol));
        l2Series->push(time, std::move(l2Vol));
        speedSeries->push(time, std::move(spdVol));
    }
    const float seriesMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // FTLE over a window about the pinch: forward for the repelling ridges, backward for the attracting ones.
    // Computed behind the scene, which opens without it.
    using FtlePair = std::array<std::shared_ptr<vis::Volume3D>, 2>;
    std::future<FtlePair> ftleJob = std::async(std::launch::async, [frames = velocitySeries->frames(), firstField] {
        const auto sampler = vis::makeTimeVaryingSampler(frames);
        vis::FTLEParams params;
        params.resolution = {88, 55, 55};
        params.startTime = 0.5f * kTimeSpan;
        params.integrationTime = 4.5f;
        params.stepsPerUnitTime = 5;
        const auto ftle = [&](const vis::FTLEDirection direction, const char* quantity) {
            params.direction = direction;
            auto vol = std::make_shared<vis::Volume3D>(vis::FTLEComputer3D::compute(sampler, kDomain, params).volume);
            keepRidges(*vol);
            describe(*vol, *firstField, quantity, "");
            return vol;
        };
        return FtlePair{ftle(vis::FTLEDirection::Forward, "FTLE, forward (of max)"),
            ftle(vis::FTLEDirection::Backward, "FTLE, backward (of max)")};
    });
    spdlog::info("{} frames of {}x{}x{} in {:.0f} ms; Q max {:.2f}, speed max {:.2f}", kFrames, kDims[0], kDims[1], kDims[2],
        seriesMs, qMax, speedMax);

    const float initialTime = 0.5f * kTimeSpan;
    const float across = std::max({kDomain.extentX(), kDomain.extentY(), kDomain.extentZ()});
    std::vector<vis::TimeSeriesSource*> clocks;
    const auto addClock = [&](const char* name, Entity** entity) {
        auto* clock = vis::example::addScriptEntity<vis::TimeSeriesSource>(app->engine(), name, entity);
        if (clock) {
            clock->setFollowLatest(false);
            clock->setLoop(true);
            clock->setSpeed(1.2f);
            clocks.push_back(clock);
        }
        return clock;
    };

    // Cores: a Q (or -lambda2) isosurface, with a probe on the same volume for the readout.
    Entity* coresEntity = nullptr;
    auto* coresClock = addClock("Cores", &coresEntity);
    auto* cores = coresClock ? addScript<vis::Isosurface>(app->engine(), coresEntity) : nullptr;
    auto* coreProbe = cores ? addScript<vis::Probe>(app->engine(), coresEntity) : nullptr;
    if (!cores || !coreProbe) {
        spdlog::error("No isosurface");
        return 1;
    }
    coresClock->setVolumes(qSeries);
    coresClock->setInterpolate(true);
    bool useLambda2 = false;
    constexpr float kCoreLevel = 0.17f;
    cores->setAlgorithm(vis::Isosurface::Algorithm::FlyingEdges);
    cores->setSmoothing(5);
    cores->setIsovalue(kCoreLevel * qMax);
    cores->setColor(Color(0.86f, 0.92f, 1.00f, 1.0f));
    cores->setGloss(0.94f);
    cores->setMetalness(0.32f);

    // LCS: both FTLE volumes in one raymarch.
    Entity* lcsEntity = nullptr;
    auto* lcs = vis::example::addScriptEntity<vis::VolumeRender>(app->engine(), "LCS", &lcsEntity);
    if (!lcs) {
        spdlog::error("No volumeRender");
        return 1;
    }
    lcs->setTransferStops(forwardFtleStops());
    lcs->setOpacityFrom(vis::VolumeRender::OpacityFrom::TransferFunction);
    lcs->setSteps(320);
    lcs->setLighting(false);
    lcs->setEmptySpaceSkipping(true);
    lcs->setChannelTransferStops(1, backwardFtleStops());
    const auto setLcsDensity = [&](const float density) {
        lcs->setDensity(density / across);
        auto look = lcs->channelLook(1);
        look.enabled = true;
        look.opacityFrom = vis::VolumeRender::OpacityFrom::TransferFunction;
        look.density = density / across;
        lcs->setChannelLook(1, look);
    };

    // Ribbon: a stream surface started across the wall of the near tube.
    Entity* ribbonEntity = nullptr;
    auto* ribbonClock = addClock("Ribbon", &ribbonEntity);
    auto* ribbon = ribbonClock ? addScript<vis::StreamSurfaceComponent>(app->engine(), ribbonEntity) : nullptr;
    if (!ribbon) {
        spdlog::error("No streamSurface");
        return 1;
    }
    ribbonClock->setFields(velocitySeries);
    ribbonClock->setInterpolate(false);
    ribbon->setSteps(320);
    ribbon->setStepSize(0.004f);
    ribbon->setMaxGap(0.012f);
    ribbon->setColorBy(vis::StreamSurfaceComponent::ColorBy::Time);
    ribbon->setTransferFunction(presetIndex("viridis"));
    ribbon->setOpacity(0.62f);
    ribbon->setGloss(0.8f);
    ribbon->setTwoSided(true);

    // Pathlines through the whole series.
    Entity* pathlinesEntity = nullptr;
    auto* pathlinesClock = addClock("Pathlines", &pathlinesEntity);
    auto* pathlines = pathlinesClock ? addScript<vis::Pathlines>(app->engine(), pathlinesEntity) : nullptr;
    if (!pathlines) {
        spdlog::error("No pathlines");
        return 1;
    }
    const auto selection = std::make_shared<vis::Selection>();
    pathlinesClock->setFields(velocitySeries);
    pathlines->setSeeds(pathlineSeeds());
    pathlines->setStartTime(0.04f * kTimeSpan);
    pathlines->setDuration(0.80f * kTimeSpan);
    pathlines->setStepSize(0.003f);
    pathlines->setRadius(0.0042f);
    pathlines->setColorBy(vis::TracedLines::ColorBy::Speed);
    pathlines->setTransferFunction(presetIndex("plasma"));
    pathlines->setSelection(selection);
    pathlines->setMutedColor(Color(0.30f, 0.32f, 0.40f, 1.0f));
    pathlines->setHighlightScale(1.8f);
    pathlines->setGloss(0.82f);

    // Critical points: a point probe each, coloured by type.
    std::array<Entity*, kMaxMarkers> markerEntities{};
    std::array<vis::Probe*, kMaxMarkers> markers{};
    for (int i = 0; i < kMaxMarkers; ++i) {
        markers[static_cast<size_t>(i)] = vis::example::addScriptEntity<vis::Probe>(app->engine(), "CriticalPoint",
            &markerEntities[static_cast<size_t>(i)]);
        if (!markers[static_cast<size_t>(i)]) {
            spdlog::error("No probe");
            return 1;
        }
        markers[static_cast<size_t>(i)]->setField(firstField);
        markers[static_cast<size_t>(i)]->setShape(vis::Probe::Shape::Point);
    }
    bool showMarkers = true;
    int markedFrame = -1;
    const auto updateMarkers = [&](const int frame, const bool force = false) {
        const int at = std::clamp(frame, 0, kFrames - 1);
        if (at == markedFrame && !force) {
            return;
        }
        markedFrame = at;
        const auto& points = criticalPoints[static_cast<size_t>(at)];
        for (size_t i = 0; i < markers.size(); ++i) {
            const bool used = showMarkers && i < points.size();
            markerEntities[i]->setEnabled(used);
            if (used) {
                markers[i]->setPosition(fraction(points[i].position));
                markers[i]->setColor(colorOfCriticalPoint(points[i].type));
                markers[i]->setSize(isSaddle(points[i].type) ? 0.020f : 0.017f);
            }
        }
    };

    // Slice of speed, with contours.
    Entity* sliceEntity = nullptr;
    auto* sliceClock = addClock("Slice", &sliceEntity);
    auto* slice = sliceClock ? addScript<vis::Slice>(app->engine(), sliceEntity) : nullptr;
    if (!slice) {
        spdlog::error("No slice");
        return 1;
    }
    sliceClock->setVolumes(speedSeries);
    sliceClock->setInterpolate(true);
    float sliceY = 0.5f;
    slice->setMode(vis::Slice::Mode::Gpu);
    slice->setNormal(Vector3(0.0f, 1.0f, 0.0f));
    slice->setTransferFunction(presetIndex("viridis"));
    slice->setWindowMin(0.0f);
    slice->setWindowMax(0.8f * speedMax);
    slice->setContours(9);
    slice->setContourColor(Color(0.95f, 0.97f, 1.0f, 1.0f));

    // Line probe through the pinch; the cores' probe reads Q along the same line.
    Entity* probeEntity = nullptr;
    auto* probeClock = addClock("Probe", &probeEntity);
    auto* probe = probeClock ? addScript<vis::Probe>(app->engine(), probeEntity) : nullptr;
    if (!probe) {
        spdlog::error("No probe");
        return 1;
    }
    probeClock->setFields(velocitySeries);
    probeClock->setInterpolate(true);
    for (vis::Probe* p : {probe, coreProbe}) {
        p->setShape(vis::Probe::Shape::Line);
        p->setPosition(Vector3(0.40f, 0.08f, 0.30f));
        p->setEnd(Vector3(0.60f, 0.94f, 0.70f));
        p->setSamples(96);
    }
    coreProbe->setShowMarker(false);
    probe->setColor(Color(1.00f, 0.95f, 0.62f, 1.0f));
    probe->setSize(0.006f);

    for (vis::TimeSeriesSource* clock : clocks) {
        clock->setTime(initialTime);
    }

    Entity* legendEntity = nullptr;
    auto* legend = vis::example::addScriptEntity<vis::ColorLegend>(app->engine(), "Legend", &legendEntity);
    if (legend) {
        legend->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        legend->setFontSize(15);
        legend->setBarLength(200.0f);
        legend->setMargin(28.0f);
    }
    auto* axes = vis::example::addScriptEntity<vis::VolumeAxes>(app->engine(), "Axes");
    if (axes) {
        axes->setFontFile(vis::example::canvasAsset("fonts/roboto-regular.json"));
        axes->setFontSize(14);
        axes->setColor(Color(0.58f, 0.63f, 0.72f, 1.0f));
        axes->setShowBox(true);
        axes->setSource(coresEntity->id());
    }

    // Readout.
    const Color muted(0.55f, 0.62f, 0.72f, 1.0f);
    ui::Panel* readout = app->kit()->createPanel(app->uiScreen(),
        {.offset = Vector2(16.0f, 16.0f), .width = 330.0f, .titleBar = false, .opacity = 0.5f});
    readout->label("Vortex Anatomy", {.bold = true, .color = Color(0.94f, 0.96f, 0.98f, 1.0f)});
    ui::Label* modeText = readout->label("");
    ui::Label* timeText = readout->label("", {.color = muted});
    readout->separator();
    readout->label("LINE PROBE", {.color = muted});
    ui::Label* speedText = readout->label("");
    ui::Label* coreText = readout->label("");
    readout->separator();
    ui::Label* pickText = readout->label("", {.color = muted});
    readout->label("1-5 modes   Space play   [ ] step   Q criterion   A clear", {.wrap = true, .color = muted});

    int mode = argc > 1 ? std::clamp(std::atoi(argv[1]), 1, 5) : 5;
    const auto applyMode = [&] {
        lcsEntity->setEnabled(mode == 2 || mode == 5);
        ribbonEntity->setEnabled(mode == 3 || mode == 5);
        pathlinesEntity->setEnabled(mode == 3 || mode == 5);
        sliceEntity->setEnabled(mode == 4 || mode == 5);
        probeEntity->setEnabled(mode == 4 || mode == 5);
        showMarkers = mode == 1 || mode == 5;
        updateMarkers(coresClock->frameIndex(), true);

        constexpr float kCoreOpacity[5] = {0.85f, 0.22f, 0.40f, 0.18f, 0.42f};
        cores->setOpacity(kCoreOpacity[mode - 1]);
        setLcsDensity(mode == 5 ? 3.0f : 7.0f);
        sliceY = mode == 4 ? 0.52f : 0.16f;
        slice->setPosition(Vector3(0.5f, sliceY, 0.5f));
        slice->setOpacity(mode == 4 ? 0.92f : 0.55f);

        if (legend) {
            legendEntity->setEnabled(mode != 1);
            legend->setSource(mode == 2 ? lcsEntity->id() : mode == 4 ? sliceEntity->id() : pathlinesEntity->id());
        }
        modeText->setText(kModeNames[mode - 1]);
        spdlog::info("Mode {}", kModeNames[mode - 1]);
    };
    applyMode();

    const Vector3 centre(8.0f, 5.0f, 5.0f);
    const BoundingBox box(centre, Vector3(8.0f, 5.0f, 5.0f));
    auto& camera = app->addOrbitCamera(box, centre + Vector3(-9.0f, 8.0f, 20.0f), across * 1.15f, 2.2f);
    camera.focusDistance = across * 1.50f;

    const auto rayAt = [&](const float x, const float y, Vector3& eye, Vector3& dir) {
        if (!pathlinesEntity->enabled() || !camera.camera || !camera.entity) {
            return false;
        }
        eye = camera.entity->position();
        dir = (camera.camera->screenToWorld(x, y, 1.0f) - eye).normalized();
        return true;
    };

    int pressX = 0, pressY = 0;
    bool pressed = false;
    int ribbonFrame = -1;
    char text[128];

    app->run(
        [&](const SDL_Event& event) {
            if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN && event.button.button == SDL_BUTTON_LEFT) {
                pressX = static_cast<int>(event.button.x);
                pressY = static_cast<int>(event.button.y);
                pressed = true;
                return false;
            }
            if (event.type == SDL_EVENT_MOUSE_BUTTON_UP && event.button.button == SDL_BUTTON_LEFT && pressed) {
                pressed = false;
                const int dx = static_cast<int>(event.button.x) - pressX;
                const int dy = static_cast<int>(event.button.y) - pressY;
                Vector3 eye, dir;
                uint32_t seed = 0;
                if (dx * dx + dy * dy <= 16 && rayAt(event.button.x, event.button.y, eye, dir) &&
                    lineUnderRay(*pathlines, *selection, eye, dir, 0.3f, seed)) {
                    selection->toggleSelected(seed);
                }
                return false;
            }
            if (event.type == SDL_EVENT_MOUSE_MOTION && !pressed) {
                Vector3 eye, dir;
                uint32_t seed = 0;
                if (rayAt(event.motion.x, event.motion.y, eye, dir) && lineUnderRay(*pathlines, *selection, eye, dir, 0.3f, seed)) {
                    selection->highlight(std::array{seed});
                } else {
                    selection->highlight({});
                }
                return false;
            }
            if (event.type != SDL_EVENT_KEY_DOWN) {
                return false;
            }
            const SDL_Keycode key = event.key.key;
            switch (key) {
            case SDLK_1: case SDLK_2: case SDLK_3: case SDLK_4: case SDLK_5:
                mode = static_cast<int>(key - SDLK_1) + 1;
                applyMode();
                return true;
            case SDLK_SPACE: {
                const bool play = !coresClock->playing();
                for (vis::TimeSeriesSource* clock : clocks) {
                    clock->setPlaying(play);
                }
                return true;
            }
            case SDLK_LEFTBRACKET:
            case SDLK_RIGHTBRACKET: {
                const float dir = key == SDLK_RIGHTBRACKET ? 1.0f : -1.0f;
                if (mode == 4) {
                    sliceY = std::clamp(sliceY + 0.04f * dir, 0.04f, 0.96f);
                    slice->setPosition(Vector3(0.5f, sliceY, 0.5f));
                } else {
                    const float next = std::clamp(coresClock->time() + dir * kTimeSpan / float(kFrames - 1), 0.0f, kTimeSpan);
                    for (vis::TimeSeriesSource* clock : clocks) {
                        clock->setPlaying(false);
                        clock->setTime(next);
                    }
                }
                return true;
            }
            case SDLK_Q:
                useLambda2 = !useLambda2;
                coresClock->setVolumes(useLambda2 ? l2Series : qSeries);
                cores->setIsovalue(kCoreLevel * (useLambda2 ? l2Max : qMax));
                spdlog::info("Cores by {}", useLambda2 ? "-lambda2" : "Q");
                return true;
            case SDLK_A:
                selection->select({});
                return true;
            case SDLK_B:
                if (axes) {
                    axes->setEnabled(!axes->enabled());
                }
                return true;
            default:
                return false;
            }
        },
        [&](float) {
            if (ftleJob.valid() && ftleJob.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                const FtlePair pair = ftleJob.get();
                lcs->setVolume(pair[0]);
                lcs->setChannelVolume(1, pair[1]);
                const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
                spdlog::info("FTLE both ways ready {:.0f} ms after start", ms);
            }
            const int frame = std::clamp(coresClock->frameIndex(), 0, kFrames - 1);
            updateMarkers(frame);
            if (frame != ribbonFrame) {
                ribbonFrame = frame;
                ribbon->setSeeds(ribbonSeeds(ribbonCores[static_cast<size_t>(frame)]));
            }

            std::snprintf(text, sizeof(text), "t = %.2f s of %.0f%s", coresClock->time(), kTimeSpan,
                coresClock->playing() ? "" : "   (paused)");
            timeText->setText(text);
            if (probeEntity->enabled() && probe->validCount() > 0) {
                std::snprintf(text, sizeof(text), "speed  %.2f / %.2f / %.2f m/s", probe->valueMin(), probe->mean(), probe->valueMax());
                speedText->setText(text);
                std::snprintf(text, sizeof(text), "%s  %.2f / %.2f / %.2f 1/s^2", useLambda2 ? "-lambda2" : "Q", coreProbe->valueMin(),
                    coreProbe->mean(), coreProbe->valueMax());
                coreText->setText(text);
            } else {
                speedText->setText("min / mean / max in modes 4 and 5");
                coreText->setText("");
            }
            if (pathlinesEntity->enabled()) {
                std::snprintf(text, sizeof(text), "%d pathlines, %zu selected (click one)", pathlines->lineCount(),
                    selection->selected().count());
                pickText->setText(text);
            } else {
                pickText->setText(mode == 2 ? "FTLE over t = 6 +/- 4.5 s; it does not follow the clock" : "");
            }
        });

    spdlog::info("*** VisuTwin Vortex Anatomy Example Finished ***");
    return 0;
}
