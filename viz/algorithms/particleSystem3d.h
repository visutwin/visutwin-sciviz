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

    explicit ParticleSystem3D(const ParticleSystemParams& params = {})
        : params_(params)
        , rng_(std::random_device{}())
    {
        particles_.resize(params.maxParticles);
        renderParticles_.reserve(params.maxParticles);
        aliveIndices_.reserve(params.maxParticles);
        emitAccumulator_ = 0.0f;
    }

    // ─── Configuration ────────────────────────────────────────────────

    void setParams(const ParticleSystemParams& p) { params_ = p; }
    const ParticleSystemParams& params() const { return params_; }
    ParticleSystemParams& params() { return params_; }

    void setVolumeSeed(const VolumeSeedConfig& config) { volumeSeed_ = config; }
    void setSurfaceSeed(const SurfaceSeedConfig& config)
    {
        surfaceSeed_ = config;
        surfaceSeed_.buildCDF();
    }
    void setGridSeed(const GridSeedConfig& config) { gridSeed_ = config; }
    void setManualSeed(const ManualSeedConfig& config) { manualSeed_ = config; }

    /// Set transfer function for age/speed → color mapping.
    void setTransferFunction(const TransferFunction1D& tf) { tf_ = tf; }

    // ─── Seeding ──────────────────────────────────────────────────────

    /// Generate initial seed positions and emit a burst of particles.
    void seedInitial(uint32_t count)
    {
        count = std::min(count, params_.maxParticles);
        for (uint32_t i = 0; i < count; ++i) {
            auto& p = particles_[i];
            Vec3f seed = generateSeedPosition();
            p.position[0] = seed[0];
            p.position[1] = seed[1];
            p.position[2] = seed[2];
            p.seedPosition[0] = seed[0];
            p.seedPosition[1] = seed[1];
            p.seedPosition[2] = seed[2];
            p.velocity[0] = p.velocity[1] = p.velocity[2] = 0.0f;
            // Stagger ages for visual variety
            p.age = randomFloat(0.0f, params_.maxLifetime);
            p.lifetime = randomFloat(params_.minLifetime, params_.maxLifetime);
            p.flags = 1u; // alive
        }
        aliveCount_ = count;
        stats_.totalEmitted += count;
    }

    /// Emit particles continuously (called each frame).
    void emit(float dt)
    {
        emitAccumulator_ += params_.emitRate * dt;
        const auto toEmit = static_cast<uint32_t>(emitAccumulator_);
        emitAccumulator_ -= static_cast<float>(toEmit);

        uint32_t emitted = 0;
        for (uint32_t i = 0; i < params_.maxParticles && emitted < toEmit; ++i) {
            auto& p = particles_[i];
            if ((p.flags & 1u) == 0) { // dead slot
                Vec3f seed = generateSeedPosition();
                p.position[0] = seed[0];
                p.position[1] = seed[1];
                p.position[2] = seed[2];
                p.seedPosition[0] = seed[0];
                p.seedPosition[1] = seed[1];
                p.seedPosition[2] = seed[2];
                p.velocity[0] = p.velocity[1] = p.velocity[2] = 0.0f;
                p.age = 0.0f;
                p.lifetime = randomFloat(params_.minLifetime, params_.maxLifetime);
                p.flags = 1u;
                ++emitted;
            }
        }
        stats_.totalEmitted += emitted;
    }

    // ─── Advection ────────────────────────────────────────────────────

    /// Advect all alive particles through the velocity field.
    /// The sampler returns the velocity at a world-space position.
    void advect(const std::function<Vec3f(const Vec3f&)>& velocitySampler,
                const Domain3D& domain, float dt)
    {
        namespace chrono = std::chrono;
        const auto t0 = chrono::steady_clock::now();

        uint32_t alive = 0;
        float sumAge = 0.0f, sumSpeed = 0.0f, maxSpeed = 0.0f;

        for (uint32_t i = 0; i < params_.maxParticles; ++i) {
            auto& p = particles_[i];
            if ((p.flags & 1u) == 0) continue; // skip dead

            // Age
            p.age += dt;
            if (p.age >= p.lifetime) {
                handleExpired(p, domain);
                if ((p.flags & 1u) == 0) {
                    ++stats_.totalExpired;
                    continue;
                }
            }

            // Advect
            Vec3f pos{p.position[0], p.position[1], p.position[2]};
            Vec3f newPos = integrateStep(velocitySampler, pos, dt);

            // Boundary check
            if (!domain.contains(newPos)) {
                handleBoundary(p, newPos, domain);
                if ((p.flags & 1u) == 0) continue;
            } else {
                p.position[0] = newPos[0];
                p.position[1] = newPos[1];
                p.position[2] = newPos[2];
            }

            // Update velocity (for coloring)
            Vec3f vel = velocitySampler(Vec3f{p.position[0], p.position[1], p.position[2]});
            p.velocity[0] = vel[0];
            p.velocity[1] = vel[1];
            p.velocity[2] = vel[2];

            const float speed = std::sqrt(vel[0]*vel[0] + vel[1]*vel[1] + vel[2]*vel[2]);
            sumAge += p.age;
            sumSpeed += speed;
            maxSpeed = std::max(maxSpeed, speed);
            ++alive;
        }

        aliveCount_ = alive;
        stats_.aliveCount = alive;
        stats_.meanAge = alive > 0 ? sumAge / static_cast<float>(alive) : 0.0f;
        stats_.meanSpeed = alive > 0 ? sumSpeed / static_cast<float>(alive) : 0.0f;
        stats_.maxSpeed = maxSpeed;

        const auto t1 = chrono::steady_clock::now();
        stats_.advectTimeMs = chrono::duration<double, std::milli>(t1 - t0).count();
    }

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
    const std::vector<RenderParticle>& generateRenderData()
    {
        namespace chrono = std::chrono;
        const auto t0 = chrono::steady_clock::now();

        renderParticles_.clear();
        renderParticles_.reserve(aliveCount_);

        for (uint32_t i = 0; i < params_.maxParticles; ++i) {
            const auto& p = particles_[i];
            if ((p.flags & 1u) == 0) continue;

            RenderParticle rp{};
            rp.px = p.position[0];
            rp.py = p.position[1];
            rp.pz = p.position[2];

            // Map to [0, 1] for transfer function
            float t;
            if (params_.velocityColoring) {
                const float speed = std::sqrt(
                    p.velocity[0]*p.velocity[0] +
                    p.velocity[1]*p.velocity[1] +
                    p.velocity[2]*p.velocity[2]);
                t = (params_.speedMax > params_.speedMin)
                    ? std::clamp((speed - params_.speedMin) /
                                 (params_.speedMax - params_.speedMin), 0.0f, 1.0f)
                    : 0.0f;
            } else {
                // Color by age
                t = (p.lifetime > 0.0f) ? std::clamp(p.age / p.lifetime, 0.0f, 1.0f) : 0.0f;
            }

            const Vec4f color = tf_.sample(t);
            rp.cr = color[0];
            rp.cg = color[1];
            rp.cb = color[2];
            rp.ca = color[3];

            // Age-based fade-out
            const float ageRatio = (p.lifetime > 0.0f) ? p.age / p.lifetime : 1.0f;
            if (ageRatio > params_.fadeStart && params_.fadeStart < 1.0f) {
                const float fadeFactor = 1.0f - (ageRatio - params_.fadeStart) /
                                                 (1.0f - params_.fadeStart);
                rp.ca *= std::max(fadeFactor, 0.0f);
            }

            renderParticles_.push_back(rp);
        }

        const auto t1 = chrono::steady_clock::now();
        stats_.colorTimeMs = chrono::duration<double, std::milli>(t1 - t0).count();

        return renderParticles_;
    }

    // ─── Access ───────────────────────────────────────────────────────

    const std::vector<GPUParticle>& particles() const { return particles_; }
    std::vector<GPUParticle>& particles() { return particles_; }
    uint32_t aliveCount() const { return aliveCount_; }
    const ParticleSystemStats& stats() const { return stats_; }
    const std::vector<RenderParticle>& renderParticles() const { return renderParticles_; }

    /// Get indices of alive particles (computed on demand).
    const std::vector<uint32_t>& aliveIndices()
    {
        aliveIndices_.clear();
        for (uint32_t i = 0; i < params_.maxParticles; ++i) {
            if (particles_[i].flags & 1u) {
                aliveIndices_.push_back(i);
            }
        }
        return aliveIndices_;
    }

    /// Reset all particles to dead state.
    void clear()
    {
        for (auto& p : particles_) p.flags = 0;
        aliveCount_ = 0;
        emitAccumulator_ = 0.0f;
        stats_ = {};
    }

private:
    // ─── Seed Position Generation ─────────────────────────────────────

    Vec3f generateSeedPosition()
    {
        switch (params_.seeding) {
            case SeedStrategy::Volume:  return seedVolume();
            case SeedStrategy::Surface: return seedSurface();
            case SeedStrategy::Grid:    return seedGrid();
            case SeedStrategy::Manual:  return seedManual();
        }
        return seedVolume();
    }

    Vec3f seedVolume()
    {
        return Vec3f{
            randomFloat(volumeSeed_.domainMin[0], volumeSeed_.domainMax[0]),
            randomFloat(volumeSeed_.domainMin[1], volumeSeed_.domainMax[1]),
            randomFloat(volumeSeed_.domainMin[2], volumeSeed_.domainMax[2])
        };
    }

    Vec3f seedSurface()
    {
        if (surfaceSeed_.triangles.empty() || surfaceSeed_.vertices.empty()) {
            return seedVolume(); // fallback
        }
        if (surfaceSeed_.cumulativeArea.empty()) {
            surfaceSeed_.buildCDF();
        }

        // Select triangle weighted by area
        const float r = randomFloat(0.0f, 1.0f);
        auto it = std::lower_bound(surfaceSeed_.cumulativeArea.begin(),
                                    surfaceSeed_.cumulativeArea.end(), r);
        size_t triIdx = static_cast<size_t>(
            std::distance(surfaceSeed_.cumulativeArea.begin(), it));
        triIdx = std::min(triIdx, surfaceSeed_.triangles.size() - 1);

        const auto& [i0, i1, i2] = surfaceSeed_.triangles[triIdx];
        const auto& v0 = surfaceSeed_.vertices[i0];
        const auto& v1 = surfaceSeed_.vertices[i1];
        const auto& v2 = surfaceSeed_.vertices[i2];

        // Random barycentric coordinates (uniform on triangle)
        float u = randomFloat(0.0f, 1.0f);
        float v = randomFloat(0.0f, 1.0f);
        if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
        const float w = 1.0f - u - v;

        return Vec3f{
            w * v0[0] + u * v1[0] + v * v2[0],
            w * v0[1] + u * v1[1] + v * v2[1],
            w * v0[2] + u * v1[2] + v * v2[2]
        };
    }

    Vec3f seedGrid()
    {
        const auto [rx, ry, rz] = gridSeed_.resolution;
        const int total = rx * ry * rz;
        if (total <= 0) return seedVolume();

        const int idx = gridSeedIndex_ % total;
        ++gridSeedIndex_;

        const int iz = idx / (rx * ry);
        const int iy = (idx / rx) % ry;
        const int ix = idx % rx;

        return Vec3f{
            gridSeed_.domainMin[0] + (static_cast<float>(ix) + 0.5f) /
                static_cast<float>(rx) * (gridSeed_.domainMax[0] - gridSeed_.domainMin[0]),
            gridSeed_.domainMin[1] + (static_cast<float>(iy) + 0.5f) /
                static_cast<float>(ry) * (gridSeed_.domainMax[1] - gridSeed_.domainMin[1]),
            gridSeed_.domainMin[2] + (static_cast<float>(iz) + 0.5f) /
                static_cast<float>(rz) * (gridSeed_.domainMax[2] - gridSeed_.domainMin[2])
        };
    }

    Vec3f seedManual()
    {
        if (manualSeed_.positions.empty()) return seedVolume();
        const size_t idx = manualSeedIndex_ % manualSeed_.positions.size();
        ++manualSeedIndex_;
        return manualSeed_.positions[idx];
    }

    // ─── Integration ──────────────────────────────────────────────────

    Vec3f integrateStep(const std::function<Vec3f(const Vec3f&)>& sampler,
                        const Vec3f& pos, float h) const
    {
        switch (params_.scheme) {
            case AdvectionScheme::Euler:
                return integrateEuler(sampler, pos, h);
            case AdvectionScheme::RK2:
                return integrateRK2(sampler, pos, h);
            case AdvectionScheme::RK4:
                return integrateRK4(sampler, pos, h);
        }
        return integrateRK4(sampler, pos, h);
    }

    static Vec3f integrateEuler(const std::function<Vec3f(const Vec3f&)>& s,
                                const Vec3f& p, float h)
    {
        const auto k1 = s(p);
        return Vec3f{p[0] + h*k1[0], p[1] + h*k1[1], p[2] + h*k1[2]};
    }

    static Vec3f integrateRK2(const std::function<Vec3f(const Vec3f&)>& s,
                              const Vec3f& p, float h)
    {
        const auto k1 = s(p);
        const Vec3f mid{p[0] + 0.5f*h*k1[0], p[1] + 0.5f*h*k1[1], p[2] + 0.5f*h*k1[2]};
        const auto k2 = s(mid);
        return Vec3f{p[0] + h*k2[0], p[1] + h*k2[1], p[2] + h*k2[2]};
    }

    static Vec3f integrateRK4(const std::function<Vec3f(const Vec3f&)>& s,
                              const Vec3f& p, float h)
    {
        const auto k1 = s(p);
        const Vec3f p2{p[0]+0.5f*h*k1[0], p[1]+0.5f*h*k1[1], p[2]+0.5f*h*k1[2]};
        const auto k2 = s(p2);
        const Vec3f p3{p[0]+0.5f*h*k2[0], p[1]+0.5f*h*k2[1], p[2]+0.5f*h*k2[2]};
        const auto k3 = s(p3);
        const Vec3f p4{p[0]+h*k3[0], p[1]+h*k3[1], p[2]+h*k3[2]};
        const auto k4 = s(p4);

        constexpr float s6 = 1.0f / 6.0f;
        return Vec3f{
            p[0] + s6 * h * (k1[0] + 2.0f*k2[0] + 2.0f*k3[0] + k4[0]),
            p[1] + s6 * h * (k1[1] + 2.0f*k2[1] + 2.0f*k3[1] + k4[1]),
            p[2] + s6 * h * (k1[2] + 2.0f*k2[2] + 2.0f*k3[2] + k4[2])
        };
    }

    // ─── Boundary & Lifecycle ─────────────────────────────────────────

    void handleExpired(GPUParticle& p, const Domain3D& domain)
    {
        if (params_.boundary == BoundaryBehavior::Kill) {
            p.flags = 0; // dead
            return;
        }
        // Respawn
        Vec3f seed{p.seedPosition[0], p.seedPosition[1], p.seedPosition[2]};
        if (!domain.contains(seed)) {
            seed = generateSeedPosition();
        }
        p.position[0] = seed[0];
        p.position[1] = seed[1];
        p.position[2] = seed[2];
        p.seedPosition[0] = seed[0];
        p.seedPosition[1] = seed[1];
        p.seedPosition[2] = seed[2];
        p.velocity[0] = p.velocity[1] = p.velocity[2] = 0.0f;
        p.age = 0.0f;
        p.lifetime = randomFloat(params_.minLifetime, params_.maxLifetime);
    }

    void handleBoundary(GPUParticle& p, Vec3f& newPos, const Domain3D& domain)
    {
        switch (params_.boundary) {
            case BoundaryBehavior::Respawn:
                handleExpired(p, domain);
                break;
            case BoundaryBehavior::Clamp:
                newPos[0] = std::clamp(newPos[0], domain.min[0], domain.max[0]);
                newPos[1] = std::clamp(newPos[1], domain.min[1], domain.max[1]);
                newPos[2] = std::clamp(newPos[2], domain.min[2], domain.max[2]);
                p.position[0] = newPos[0];
                p.position[1] = newPos[1];
                p.position[2] = newPos[2];
                break;
            case BoundaryBehavior::Reflect: {
                // Simple reflect: flip velocity component that exits
                for (int d = 0; d < 3; ++d) {
                    if (newPos[d] < domain.min[d] || newPos[d] > domain.max[d]) {
                        p.velocity[d] = -p.velocity[d];
                        newPos[d] = std::clamp(newPos[d], domain.min[d], domain.max[d]);
                    }
                }
                p.position[0] = newPos[0];
                p.position[1] = newPos[1];
                p.position[2] = newPos[2];
                break;
            }
            case BoundaryBehavior::Kill:
                p.flags = 0;
                ++stats_.totalExpired;
                break;
        }
    }

    // ─── Utilities ────────────────────────────────────────────────────

    float randomFloat(float lo, float hi)
    {
        std::uniform_real_distribution<float> dist(lo, hi);
        return dist(rng_);
    }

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
