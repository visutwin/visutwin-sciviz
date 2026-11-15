//
// GPU-accelerated particle system for dense flow visualization.
//
// Two execution paths:
//
//   CPU path  (~200K particles at 60 fps)
//     ParticleSystem3D manages lifecycle, RK4 advection, age-based
//     coloring on the CPU.  Each frame the alive particles are packed
//     into an interleaved vertex buffer for rendering.
//
//   GPU path  (millions of particles)
//     MetalParticleComputePass advects particles entirely on the GPU
//     via a Metal compute kernel (RK4 with trilinear-interpolated 3D
//     velocity texture).  The output is a vertex buffer ready for
//     point-primitive rendering.
//
// Seeding strategies:
//   - Volume   — uniform random within an axis-aligned box
//   - Surface  — uniform random on a triangle mesh surface
//   - Grid     — regular lattice within a domain
//   - Manual   — user-specified positions
//
// Age-based coloring:
//   Each particle's normalized age  t = age / lifetime  is mapped
//   through a TransferFunction1D to produce an RGBA color.  A fade
//   ramp  alpha *= smoothstep(1, fadeStart, t)  gives a soft fade-out
//   at end of life.
//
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
// ═══════════════════════════════════════════════════════════════════════
// Enumerations
// ═══════════════════════════════════════════════════════════════════════

/// Particle seeding strategy.
enum class SeedStrategy : uint8_t
{
    Volume,   ///< Uniform random within an axis-aligned box.
    Surface,  ///< Uniform random on a triangle mesh surface.
    Grid,     ///< Regular lattice within a domain.
    Manual    ///< User-specified positions.
};

/// Behavior when a particle exits the velocity field domain.
enum class BoundaryBehavior : uint8_t
{
    Respawn,  ///< Respawn at seed position with new lifetime.
    Clamp,    ///< Clamp position to domain boundary.
    Reflect,  ///< Reflect velocity at domain boundary.
    Kill      ///< Mark as dead (no respawn).
};

/// Numerical integration scheme for advection.
enum class AdvectionScheme : uint8_t
{
    Euler,    ///< Forward Euler  (1 sample/step).
    RK2,     ///< Midpoint RK2   (2 samples/step).
    RK4      ///< Classical RK4  (4 samples/step).
};

// ═══════════════════════════════════════════════════════════════════════
// GPU Particle Layout
// ═══════════════════════════════════════════════════════════════════════

/// Per-particle data laid out for Metal compute and rendering.
/// 48 bytes, 16-byte aligned — compatible with `packed_float3` in MSL.
struct alignas(16) GPUParticle
{
    float position[3];      ///< World-space position.
    float age;              ///< Current age in seconds.
    float velocity[3];      ///< Current velocity vector.
    float lifetime;         ///< Total lifetime in seconds.
    float seedPosition[3];  ///< Respawn position.
    uint32_t flags;         ///< Bit 0: alive.  Bits 1-2: seed strategy.
};
static_assert(sizeof(GPUParticle) == 48, "GPUParticle must be 48 bytes");

// ═══════════════════════════════════════════════════════════════════════
// Seed Configurations
// ═══════════════════════════════════════════════════════════════════════

/// Volume seed: random positions inside an axis-aligned box.
struct VolumeSeedConfig
{
    Vec3f domainMin{-1.0f, -1.0f, -1.0f};
    Vec3f domainMax{ 1.0f,  1.0f,  1.0f};
};

/// Surface seed: random barycentric positions on a triangle mesh.
struct SurfaceSeedConfig
{
    std::vector<Vec3f> vertices;
    std::vector<std::array<uint32_t, 3>> triangles;

    /// Pre-computed cumulative area for triangle selection.
    std::vector<float> cumulativeArea;

    /// Build cumulative area CDF for weighted random triangle selection.
    void buildCDF()
    {
        cumulativeArea.resize(triangles.size());
        float totalArea = 0.0f;
        for (size_t i = 0; i < triangles.size(); ++i) {
            const auto& [i0, i1, i2] = triangles[i];
            const auto& v0 = vertices[i0];
            const auto& v1 = vertices[i1];
            const auto& v2 = vertices[i2];
            // Cross product magnitude / 2
            const float ex1 = v1[0]-v0[0], ey1 = v1[1]-v0[1], ez1 = v1[2]-v0[2];
            const float ex2 = v2[0]-v0[0], ey2 = v2[1]-v0[1], ez2 = v2[2]-v0[2];
            const float cx = ey1*ez2 - ez1*ey2;
            const float cy = ez1*ex2 - ex1*ez2;
            const float cz = ex1*ey2 - ey1*ex2;
            totalArea += 0.5f * std::sqrt(cx*cx + cy*cy + cz*cz);
            cumulativeArea[i] = totalArea;
        }
        // Normalize
        if (totalArea > 0.0f) {
            for (auto& a : cumulativeArea) a /= totalArea;
        }
    }
};

/// Grid seed: regular lattice positions.
struct GridSeedConfig
{
    Vec3i resolution{10, 10, 10};
    Vec3f domainMin{-1.0f, -1.0f, -1.0f};
    Vec3f domainMax{ 1.0f,  1.0f,  1.0f};
};

/// Manual seed: user-specified positions.
struct ManualSeedConfig
{
    std::vector<Vec3f> positions;
};

// ═══════════════════════════════════════════════════════════════════════
// Particle System Parameters
// ═══════════════════════════════════════════════════════════════════════

struct ParticleSystemParams
{
    uint32_t maxParticles    = 500'000;  ///< Maximum particle count.
    float    emitRate        = 5000.0f;  ///< Particles emitted per second.
    float    minLifetime     = 2.0f;     ///< Minimum particle lifetime (seconds).
    float    maxLifetime     = 8.0f;     ///< Maximum particle lifetime (seconds).
    float    dt              = 1.0f / 60.0f; ///< Integration timestep.

    AdvectionScheme  scheme   = AdvectionScheme::RK4;
    BoundaryBehavior boundary = BoundaryBehavior::Respawn;
    SeedStrategy     seeding  = SeedStrategy::Volume;

    // Rendering
    float    particleSize   = 2.0f;    ///< Point size in pixels.
    float    fadeStart       = 0.7f;    ///< Age ratio where alpha fade begins.
    bool     velocityColoring = true;   ///< Color by speed magnitude (vs. age).
    float    speedMin        = 0.0f;    ///< Minimum speed for TF mapping.
    float    speedMax        = 10.0f;   ///< Maximum speed for TF mapping.
};

// ═══════════════════════════════════════════════════════════════════════
// Particle System Statistics
// ═══════════════════════════════════════════════════════════════════════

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

// ═══════════════════════════════════════════════════════════════════════
// Render-Ready Particle (for bridge upload)
// ═══════════════════════════════════════════════════════════════════════

/// Compact per-particle vertex data for point-primitive rendering.
/// 28 bytes: position (12) + color RGBA (16).
struct RenderParticle
{
    float px, py, pz;       ///< World position.
    float cr, cg, cb, ca;   ///< RGBA color (linear, pre-multiplied alpha).
};
static_assert(sizeof(RenderParticle) == 28, "RenderParticle must be 28 bytes");

// ═══════════════════════════════════════════════════════════════════════
// ParticleSystem3D — CPU-side particle management
// ═══════════════════════════════════════════════════════════════════════

class ParticleSystem3D
{
public:
    // ─── Construction ─────────────────────────────────────────────────

    explicit ParticleSystem3D(const ParticleSystemParams& params = {});

    // ─── Configuration ────────────────────────────────────────────────

    void setParams(const ParticleSystemParams& p) { params_ = p; }
    const ParticleSystemParams& params() const { return params_; }
    ParticleSystemParams& params() { return params_; }

    void setVolumeSeed(const VolumeSeedConfig& config) { volumeSeed_ = config; }
    void setSurfaceSeed(const SurfaceSeedConfig& config);
    void setGridSeed(const GridSeedConfig& config) { gridSeed_ = config; }
    void setManualSeed(const ManualSeedConfig& config) { manualSeed_ = config; }

    /// Set transfer function for age/speed → color mapping.
    void setTransferFunction(const TransferFunction1D& tf) { tf_ = tf; }

    // ─── Seeding ──────────────────────────────────────────────────────

    /// Generate initial seed positions and emit a burst of particles.
    void seedInitial(uint32_t count);

    /// Emit particles continuously (called each frame).
    void emit(float dt);

    // ─── Advection ────────────────────────────────────────────────────

    /// Advect all alive particles through the velocity field.
    /// The sampler returns the velocity at a world-space position.
    void advect(const std::function<Vec3f(const Vec3f&)>& velocitySampler,
                const Domain3D& domain, float dt);

    /// Advect using a VectorField3D (concept-based overload).
    template <VectorFieldSamplable3D Field>
    void advect(const Field& field, float dt)
    {
        auto sampler = makeVelocitySampler(field, false);
        advect(sampler, field.domain, dt);
    }

    // ─── Color & Render ───────────────────────────────────────────────

    /// Generate render-ready particle data with age-based coloring.
    /// Returns the alive particles packed for vertex upload.
    const std::vector<RenderParticle>& generateRenderData();

    // ─── Access ───────────────────────────────────────────────────────

    const std::vector<GPUParticle>& particles() const { return particles_; }
    std::vector<GPUParticle>& particles() { return particles_; }
    uint32_t aliveCount() const { return aliveCount_; }
    const ParticleSystemStats& stats() const { return stats_; }
    const std::vector<RenderParticle>& renderParticles() const { return renderParticles_; }

    /// Get indices of alive particles (computed on demand).
    const std::vector<uint32_t>& aliveIndices();

    /// Reset all particles to dead state.
    void clear();

private:
    // ─── Seed Position Generation ─────────────────────────────────────

    Vec3f generateSeedPosition();

    Vec3f seedVolume();

    Vec3f seedSurface();

    Vec3f seedGrid();

    Vec3f seedManual();

    // ─── Integration ──────────────────────────────────────────────────

    Vec3f integrateStep(const std::function<Vec3f(const Vec3f&)>& sampler,
                        const Vec3f& pos, float h) const;

    static Vec3f integrateEuler(const std::function<Vec3f(const Vec3f&)>& s,
                                const Vec3f& p, float h);

    static Vec3f integrateRK2(const std::function<Vec3f(const Vec3f&)>& s,
                              const Vec3f& p, float h);

    static Vec3f integrateRK4(const std::function<Vec3f(const Vec3f&)>& s,
                              const Vec3f& p, float h);

    // ─── Boundary & Lifecycle ─────────────────────────────────────────

    void handleExpired(GPUParticle& p, const Domain3D& domain);

    void handleBoundary(GPUParticle& p, Vec3f& newPos, const Domain3D& domain);

    // ─── Utilities ────────────────────────────────────────────────────

    float randomFloat(float lo, float hi);

    // ─── State ────────────────────────────────────────────────────────

    ParticleSystemParams params_;

    std::vector<GPUParticle> particles_;
    std::vector<RenderParticle> renderParticles_;
    std::vector<uint32_t> aliveIndices_;

    uint32_t aliveCount_ = 0;
    float emitAccumulator_ = 0.0f;

    // Seed configs
    VolumeSeedConfig volumeSeed_;
    SurfaceSeedConfig surfaceSeed_;
    GridSeedConfig gridSeed_;
    ManualSeedConfig manualSeed_;
    uint32_t gridSeedIndex_ = 0;
    uint32_t manualSeedIndex_ = 0;

    // Coloring
    TransferFunction1D tf_ = presets::turbo();

    // Statistics
    ParticleSystemStats stats_{};

    // RNG
    std::mt19937 rng_;
};
} // namespace vis
