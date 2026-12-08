// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// Particle system for dense flow visualization: CPU lifecycle and advection (ParticleSystem3D),
// with a Metal compute path (MetalParticleComputePass) for millions of particles. Colour maps
// normalized age (or speed) through a TransferFunction1D, fading alpha after fadeStart.
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

#include "../data/transferFunction.h"
#include "../data/transferFunctionPresets.h"
#include "../types/vectorTypes.h"
#include "../types/fieldSampler3d.h"

namespace vis
{
enum class SeedStrategy : uint8_t
{
    Volume,
    Surface,
    Grid,
    Manual
};

enum class BoundaryBehavior : uint8_t
{
    Respawn,  ///< Respawn at the seed position with a new lifetime.
    Clamp,
    Reflect,
    Kill      ///< Mark dead, no respawn.
};

enum class AdvectionScheme : uint8_t
{
    Euler,
    RK2,
    RK4
};

/// Per-particle data shared with Metal: 48 bytes, 16-byte aligned (packed_float3 in MSL).
struct alignas(16) GPUParticle
{
    float position[3];      ///< World space.
    float age;              ///< Seconds.
    float velocity[3];
    float lifetime;         ///< Seconds.
    float seedPosition[3];
    uint32_t flags;         ///< Bit 0: alive. Bits 1-2: seed strategy.
};
static_assert(sizeof(GPUParticle) == 48, "GPUParticle must be 48 bytes");

struct VolumeSeedConfig
{
    Vec3f domainMin{-1.0f, -1.0f, -1.0f};
    Vec3f domainMax{ 1.0f,  1.0f,  1.0f};
};

struct SurfaceSeedConfig
{
    std::vector<Vec3f> vertices;
    std::vector<std::array<uint32_t, 3>> triangles;

    std::vector<float> cumulativeArea;

    /// Builds the area CDF for area-weighted triangle selection.
    void buildCDF()
    {
        cumulativeArea.resize(triangles.size());
        float totalArea = 0.0f;
        for (size_t i = 0; i < triangles.size(); ++i) {
            const auto& [i0, i1, i2] = triangles[i];
            const auto& v0 = vertices[i0];
            const auto& v1 = vertices[i1];
            const auto& v2 = vertices[i2];
            const float ex1 = v1[0]-v0[0], ey1 = v1[1]-v0[1], ez1 = v1[2]-v0[2];
            const float ex2 = v2[0]-v0[0], ey2 = v2[1]-v0[1], ez2 = v2[2]-v0[2];
            const float cx = ey1*ez2 - ez1*ey2;
            const float cy = ez1*ex2 - ex1*ez2;
            const float cz = ex1*ey2 - ey1*ex2;
            totalArea += 0.5f * std::sqrt(cx*cx + cy*cy + cz*cz);
            cumulativeArea[i] = totalArea;
        }
        if (totalArea > 0.0f) {
            for (auto& a : cumulativeArea) a /= totalArea;
        }
    }
};

struct GridSeedConfig
{
    Vec3i resolution{10, 10, 10};
    Vec3f domainMin{-1.0f, -1.0f, -1.0f};
    Vec3f domainMax{ 1.0f,  1.0f,  1.0f};
};

struct ManualSeedConfig
{
    std::vector<Vec3f> positions;
};

struct ParticleSystemParams
{
    uint32_t maxParticles    = 500'000;
    float    emitRate        = 5000.0f;  ///< Per second.
    float    minLifetime     = 2.0f;     ///< Seconds.
    float    maxLifetime     = 8.0f;     ///< Seconds.
    float    dt              = 1.0f / 60.0f;

    AdvectionScheme  scheme   = AdvectionScheme::RK4;
    BoundaryBehavior boundary = BoundaryBehavior::Respawn;
    SeedStrategy     seeding  = SeedStrategy::Volume;

    float    particleSize   = 2.0f;    ///< Pixels.
    float    fadeStart       = 0.7f;    ///< Age ratio where the alpha fade begins.
    bool     velocityColoring = true;   ///< Colour by speed instead of age.
    float    speedMin        = 0.0f;
    float    speedMax        = 10.0f;
};

struct ParticleSystemStats
{
    uint32_t aliveCount    = 0;
    uint32_t totalEmitted  = 0;
    uint32_t totalExpired  = 0;
    float    meanAge       = 0.0f;
    float    meanSpeed     = 0.0f;
    float    maxSpeed      = 0.0f;
    double   advectTimeMs  = 0.0;
    double   colorTimeMs   = 0.0;
};

/// Point-primitive vertex: position + linear premultiplied RGBA, 28 bytes.
struct RenderParticle
{
    float px, py, pz;
    float cr, cg, cb, ca;
};
static_assert(sizeof(RenderParticle) == 28, "RenderParticle must be 28 bytes");

class ParticleSystem3D
{
public:
    explicit ParticleSystem3D(const ParticleSystemParams& params = {});

    void setParams(const ParticleSystemParams& p) { params_ = p; syncCapacity(); }
    const ParticleSystemParams& params() const { return params_; }
    /// A changed maxParticles takes effect at the next seed, emit, advect or render call.
    ParticleSystemParams& params() { return params_; }

    void setVolumeSeed(const VolumeSeedConfig& config) { volumeSeed_ = config; }
    void setSurfaceSeed(const SurfaceSeedConfig& config);
    void setGridSeed(const GridSeedConfig& config) { gridSeed_ = config; }
    void setManualSeed(const ManualSeedConfig& config) { manualSeed_ = config; }

    void setTransferFunction(const TransferFunction1D& tf) { tf_ = tf; }

    void seedInitial(uint32_t count);

    /// Emits particles continuously; call once per frame.
    void emit(float dt);

    /// Advects alive particles; the sampler returns the velocity at a world-space position.
    void advect(const std::function<Vec3f(const Vec3f&)>& velocitySampler,
                const Domain3D& domain, float dt);

    template <VectorFieldSamplable3D Field>
    void advect(const Field& field, float dt)
    {
        auto sampler = makeVelocitySampler(field, false);
        advect(sampler, field.domain, dt);
    }

    /// Alive particles packed for vertex upload, coloured by age or speed.
    const std::vector<RenderParticle>& generateRenderData();

    const std::vector<GPUParticle>& particles() const { return particles_; }
    std::vector<GPUParticle>& particles() { return particles_; }
    uint32_t aliveCount() const { return aliveCount_; }
    const ParticleSystemStats& stats() const { return stats_; }
    const std::vector<RenderParticle>& renderParticles() const { return renderParticles_; }

    const std::vector<uint32_t>& aliveIndices();

    void clear();

private:
    // Resizes particles_ to params_.maxParticles, which callers may change behind our back.
    void syncCapacity();

    Vec3f generateSeedPosition();

    Vec3f seedVolume();

    Vec3f seedSurface();

    Vec3f seedGrid();

    Vec3f seedManual();

    Vec3f integrateStep(const std::function<Vec3f(const Vec3f&)>& sampler,
                        const Vec3f& pos, float h) const;

    static Vec3f integrateEuler(const std::function<Vec3f(const Vec3f&)>& s,
                                const Vec3f& p, float h);

    static Vec3f integrateRK2(const std::function<Vec3f(const Vec3f&)>& s,
                              const Vec3f& p, float h);

    static Vec3f integrateRK4(const std::function<Vec3f(const Vec3f&)>& s,
                              const Vec3f& p, float h);

    void handleExpired(GPUParticle& p, const Domain3D& domain);

    void handleBoundary(GPUParticle& p, Vec3f& newPos, const Domain3D& domain);

    float randomFloat(float lo, float hi);

    ParticleSystemParams params_;

    std::vector<GPUParticle> particles_;
    std::vector<RenderParticle> renderParticles_;
    std::vector<uint32_t> aliveIndices_;

    uint32_t aliveCount_ = 0;
    float emitAccumulator_ = 0.0f;

    VolumeSeedConfig volumeSeed_;
    SurfaceSeedConfig surfaceSeed_;
    GridSeedConfig gridSeed_;
    ManualSeedConfig manualSeed_;
    uint32_t gridSeedIndex_ = 0;
    uint32_t manualSeedIndex_ = 0;

    TransferFunction1D tf_ = presets::turbo();

    ParticleSystemStats stats_{};

    std::mt19937 rng_;
};
} // namespace vis
