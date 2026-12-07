// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
#include "particleSystem3d.h"

#include <chrono>

namespace vis
{
ParticleSystem3D::ParticleSystem3D(const ParticleSystemParams& params)
    : params_(params)
    , rng_(std::random_device{}())
{
    particles_.resize(params.maxParticles);
    renderParticles_.reserve(params.maxParticles);
    aliveIndices_.reserve(params.maxParticles);
    emitAccumulator_ = 0.0f;
}

void ParticleSystem3D::syncCapacity()
{
    if (particles_.size() == params_.maxParticles) return;
    particles_.resize(params_.maxParticles);   // new slots are dead (flags 0)
    uint32_t alive = 0;
    for (const auto& p : particles_) alive += p.flags & 1u;
    aliveCount_ = alive;
    stats_.aliveCount = alive;
}

void ParticleSystem3D::setSurfaceSeed(const SurfaceSeedConfig& config)
{
    surfaceSeed_ = config;
    surfaceSeed_.buildCDF();
}

void ParticleSystem3D::seedInitial(uint32_t count)
{
    syncCapacity();
    count = std::min(count, params_.maxParticles);
    for (uint32_t i = 0; i < count; ++i) {
        auto& p = particles_[i];
        if ((p.flags & 1u) == 0) ++aliveCount_;
        Vec3f seed = generateSeedPosition();
        p.position[0] = seed[0];
        p.position[1] = seed[1];
        p.position[2] = seed[2];
        p.seedPosition[0] = seed[0];
        p.seedPosition[1] = seed[1];
        p.seedPosition[2] = seed[2];
        p.velocity[0] = p.velocity[1] = p.velocity[2] = 0.0f;
        p.age = randomFloat(0.0f, params_.maxLifetime);
        p.lifetime = randomFloat(params_.minLifetime, params_.maxLifetime);
        p.flags = 1u; // alive
    }
    stats_.aliveCount = aliveCount_;
    stats_.totalEmitted += count;
}

void ParticleSystem3D::emit(float dt)
{
    syncCapacity();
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
    aliveCount_ += emitted;
    stats_.aliveCount = aliveCount_;
    stats_.totalEmitted += emitted;
}

void ParticleSystem3D::advect(const std::function<Vec3f(const Vec3f&)>& velocitySampler,
            const Domain3D& domain, float dt)
{
    namespace chrono = std::chrono;
    const auto t0 = chrono::steady_clock::now();

    syncCapacity();
    uint32_t alive = 0;
    float sumAge = 0.0f, sumSpeed = 0.0f, maxSpeed = 0.0f;

    for (uint32_t i = 0; i < params_.maxParticles; ++i) {
        auto& p = particles_[i];
        if ((p.flags & 1u) == 0) continue; // skip dead

        p.age += dt;
        if (p.age >= p.lifetime) {
            handleExpired(p, domain);
            if ((p.flags & 1u) == 0) {
                ++stats_.totalExpired;
                continue;
            }
        }

        Vec3f pos{p.position[0], p.position[1], p.position[2]};
        Vec3f newPos = integrateStep(velocitySampler, pos, dt);

        if (!domain.contains(newPos)) {
            handleBoundary(p, newPos, domain);
            if ((p.flags & 1u) == 0) continue;
        } else {
            p.position[0] = newPos[0];
            p.position[1] = newPos[1];
            p.position[2] = newPos[2];
        }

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

const std::vector<RenderParticle>& ParticleSystem3D::generateRenderData()
{
    namespace chrono = std::chrono;
    const auto t0 = chrono::steady_clock::now();

    syncCapacity();
    renderParticles_.clear();
    renderParticles_.reserve(aliveCount_);

    for (uint32_t i = 0; i < params_.maxParticles; ++i) {
        const auto& p = particles_[i];
        if ((p.flags & 1u) == 0) continue;

        RenderParticle rp{};
        rp.px = p.position[0];
        rp.py = p.position[1];
        rp.pz = p.position[2];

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
            t = (p.lifetime > 0.0f) ? std::clamp(p.age / p.lifetime, 0.0f, 1.0f) : 0.0f;
        }

        const Vec4f color = tf_.sample(t);
        rp.cr = color[0];
        rp.cg = color[1];
        rp.cb = color[2];
        rp.ca = color[3];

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

const std::vector<uint32_t>& ParticleSystem3D::aliveIndices()
{
    syncCapacity();
    aliveIndices_.clear();
    for (uint32_t i = 0; i < params_.maxParticles; ++i) {
        if (particles_[i].flags & 1u) {
            aliveIndices_.push_back(i);
        }
    }
    return aliveIndices_;
}

void ParticleSystem3D::clear()
{
    for (auto& p : particles_) p.flags = 0;
    aliveCount_ = 0;
    emitAccumulator_ = 0.0f;
    stats_ = {};
}

Vec3f ParticleSystem3D::generateSeedPosition()
{
    switch (params_.seeding) {
        case SeedStrategy::Volume:  return seedVolume();
        case SeedStrategy::Surface: return seedSurface();
        case SeedStrategy::Grid:    return seedGrid();
        case SeedStrategy::Manual:  return seedManual();
    }
    return seedVolume();
}

Vec3f ParticleSystem3D::seedVolume()
{
    return Vec3f{
        randomFloat(volumeSeed_.domainMin[0], volumeSeed_.domainMax[0]),
        randomFloat(volumeSeed_.domainMin[1], volumeSeed_.domainMax[1]),
        randomFloat(volumeSeed_.domainMin[2], volumeSeed_.domainMax[2])
    };
}

Vec3f ParticleSystem3D::seedSurface()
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

Vec3f ParticleSystem3D::seedGrid()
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

Vec3f ParticleSystem3D::seedManual()
{
    if (manualSeed_.positions.empty()) return seedVolume();
    const size_t idx = manualSeedIndex_ % manualSeed_.positions.size();
    ++manualSeedIndex_;
    return manualSeed_.positions[idx];
}

Vec3f ParticleSystem3D::integrateStep(const std::function<Vec3f(const Vec3f&)>& sampler,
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

Vec3f ParticleSystem3D::integrateEuler(const std::function<Vec3f(const Vec3f&)>& s,
                            const Vec3f& p, float h)
{
    const auto k1 = s(p);
    return Vec3f{p[0] + h*k1[0], p[1] + h*k1[1], p[2] + h*k1[2]};
}

Vec3f ParticleSystem3D::integrateRK2(const std::function<Vec3f(const Vec3f&)>& s,
                          const Vec3f& p, float h)
{
    const auto k1 = s(p);
    const Vec3f mid{p[0] + 0.5f*h*k1[0], p[1] + 0.5f*h*k1[1], p[2] + 0.5f*h*k1[2]};
    const auto k2 = s(mid);
    return Vec3f{p[0] + h*k2[0], p[1] + h*k2[1], p[2] + h*k2[2]};
}

Vec3f ParticleSystem3D::integrateRK4(const std::function<Vec3f(const Vec3f&)>& s,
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

void ParticleSystem3D::handleExpired(GPUParticle& p, const Domain3D& domain)
{
    if (params_.boundary == BoundaryBehavior::Kill) {
        p.flags = 0; // dead
        return;
    }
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

void ParticleSystem3D::handleBoundary(GPUParticle& p, Vec3f& newPos, const Domain3D& domain)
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
            // Mirror the overshoot back inside; velocity is resampled by the caller.
            for (int d = 0; d < 3; ++d) {
                if (newPos[d] < domain.min[d]) {
                    newPos[d] = 2.0f * domain.min[d] - newPos[d];
                } else if (newPos[d] > domain.max[d]) {
                    newPos[d] = 2.0f * domain.max[d] - newPos[d];
                }
                newPos[d] = std::clamp(newPos[d], domain.min[d], domain.max[d]);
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

float ParticleSystem3D::randomFloat(float lo, float hi)
{
    std::uniform_real_distribution<float> dist(lo, hi);
    return dist(rng_);
}
} // namespace vis
