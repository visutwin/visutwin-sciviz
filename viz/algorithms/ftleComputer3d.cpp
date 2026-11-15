// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
#include "ftleComputer3d.h"

namespace vis
{
    FTLEResult FTLEComputer3D::compute(
        const TimeVaryingSampler3D& sampler,
        const Domain3D& domain,
        const FTLEParams& params)
    {
        const auto startClock = std::chrono::high_resolution_clock::now();

        const int nx = std::max(2, params.resolution[0]);
        const int ny = std::max(2, params.resolution[1]);
        const int nz = std::max(2, params.resolution[2]);
        const auto totalParticles = static_cast<size_t>(nx) * ny * nz;

        // ── Stage 1: SEED ───────────────────────────────────────────
        // Compute grid spacing in world coordinates.
        const float dx = domain.extentX() / static_cast<float>(nx - 1);
        const float dy = domain.extentY() / static_cast<float>(ny - 1);
        const float dz = domain.extentZ() / static_cast<float>(nz - 1);

        // Allocate flow map: final positions of all particles.
        std::vector<Vec3f> flowMap(totalParticles);

        // Integration parameters
        const float T = params.integrationTime;
        const float sign = (params.direction == FTLEDirection::Forward) ? 1.0f : -1.0f;
        const float absT = std::abs(T);
        const int totalSteps = std::max(1, static_cast<int>(absT * params.stepsPerUnitTime));
        const float dt = (sign * absT) / static_cast<float>(totalSteps);

        // ── Stage 2: ADVECT ─────────────────────────────────────────
        // Integrate each particle via time-coupled RK4 from the shared
        // odeIntegrator3d.h. Normalization (if requested) is baked into
        // the sampler wrapper so the integrator stays field-agnostic.
        const bool normalize = params.normalizeSamples;
        const TimedSampler3D f = [&sampler, normalize](const Vec3f& p, float t) -> Vec3f {
            Vec3f v = sampler(p, t);
            if (normalize) {
                const float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
                if (l > 0.0f) { v[0] /= l; v[1] /= l; v[2] /= l; }
            }
            return v;
        };

        const RK4Integrator3D rk4;
        const OdeStepParams3D stepParams{}; // unused for fixed-step RK4

        // Each z-slice on its own thread; every voxel writes only its own entry.
        parallelFor(static_cast<size_t>(nz), [&](const size_t slice) {
            const int iz = static_cast<int>(slice);
            const float wz = domain.min[2] + static_cast<float>(iz) * dz;

            for (int iy = 0; iy < ny; ++iy) {
                const float wy = domain.min[1] + static_cast<float>(iy) * dy;

                for (int ix = 0; ix < nx; ++ix) {
                    const float wx = domain.min[0] + static_cast<float>(ix) * dx;
                    const auto idx = static_cast<size_t>(iz) * (ny * nx)
                                   + static_cast<size_t>(iy) * nx + ix;

                    Vec3f pos = {wx, wy, wz};
                    float t = params.startTime;

                    // RK4 integration loop
                    for (int step = 0; step < totalSteps; ++step) {
                        const OdeStepResult3D r = rk4.step(f, pos, t, dt, stepParams);

                        // Domain boundary check
                        if (!domain.contains(r.xNext)) {
                            break;  // Park particle at last valid position
                        }

                        // Stagnation check (uses raw sampler so
                        // normalization doesn't mask a true zero).
                        const Vec3f v = sampler(r.xNext, r.tNext);
                        const float speed = vecLength(v);
                        if (speed < params.minVelocity) {
                            break;
                        }

                        pos = r.xNext;
                        t = r.tNext;
                    }

                    flowMap[idx] = pos;
                }
            }
        });

        // ── Stage 3 & 4: GRADIENT + FTLE ────────────────────────────
        // For each interior grid point, compute the spatial gradient ∇φ
        // via central finite differences, form the Cauchy-Green tensor,
        // compute its maximum eigenvalue, and derive the FTLE.

        Volume3D vol;
        vol.dims = {nx, ny, nz};
        vol.domain = domain;
        vol.spacing = {dx, dy, dz};
        vol.data.assign(totalParticles, 0.0f);

        const float invT = (absT > 1.0e-10f) ? 1.0f / (2.0f * absT) : 0.0f;

        // Each z-slice on its own thread; every voxel writes only its own entry.
        parallelFor(static_cast<size_t>(nz), [&](const size_t slice) {
            const int iz = static_cast<int>(slice);
            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    const auto idx = static_cast<size_t>(iz) * (ny * nx)
                                   + static_cast<size_t>(iy) * nx + ix;

                    // Central differences (clamp at boundaries)
                    const int ixm = std::max(ix - 1, 0);
                    const int ixp = std::min(ix + 1, nx - 1);
                    const int iym = std::max(iy - 1, 0);
                    const int iyp = std::min(iy + 1, ny - 1);
                    const int izm = std::max(iz - 1, 0);
                    const int izp = std::min(iz + 1, nz - 1);

                    // Actual spacing for the finite difference stencil
                    const float hx = static_cast<float>(ixp - ixm) * dx;
                    const float hy = static_cast<float>(iyp - iym) * dy;
                    const float hz = static_cast<float>(izp - izm) * dz;

                    // Skip degenerate stencils
                    if (hx < 1.0e-20f || hy < 1.0e-20f || hz < 1.0e-20f) {
                        vol.data[idx] = 0.0f;
                        continue;
                    }

                    // Flow map lookups
                    auto fmIdx = [&](int i, int j, int k) -> size_t {
                        return static_cast<size_t>(k) * (ny * nx)
                             + static_cast<size_t>(j) * nx + i;
                    };

                    const Vec3f& phiXp = flowMap[fmIdx(ixp, iy, iz)];
                    const Vec3f& phiXm = flowMap[fmIdx(ixm, iy, iz)];
                    const Vec3f& phiYp = flowMap[fmIdx(ix, iyp, iz)];
                    const Vec3f& phiYm = flowMap[fmIdx(ix, iym, iz)];
                    const Vec3f& phiZp = flowMap[fmIdx(ix, iy, izp)];
                    const Vec3f& phiZm = flowMap[fmIdx(ix, iy, izm)];

                    // ∇φ = 3×3 Jacobian of the flow map
                    // Row i = d(phi_i)/d(x_j) for j = x, y, z
                    const float J00 = (phiXp[0] - phiXm[0]) / hx;
                    const float J01 = (phiYp[0] - phiYm[0]) / hy;
                    const float J02 = (phiZp[0] - phiZm[0]) / hz;

                    const float J10 = (phiXp[1] - phiXm[1]) / hx;
                    const float J11 = (phiYp[1] - phiYm[1]) / hy;
                    const float J12 = (phiZp[1] - phiZm[1]) / hz;

                    const float J20 = (phiXp[2] - phiXm[2]) / hx;
                    const float J21 = (phiYp[2] - phiYm[2]) / hy;
                    const float J22 = (phiZp[2] - phiZm[2]) / hz;

                    // Cauchy-Green strain tensor: C = Jᵀ J (symmetric 3×3)
                    const float C00 = J00*J00 + J10*J10 + J20*J20;
                    const float C01 = J00*J01 + J10*J11 + J20*J21;
                    const float C02 = J00*J02 + J10*J12 + J20*J22;
                    const float C11 = J01*J01 + J11*J11 + J21*J21;
                    const float C12 = J01*J02 + J11*J12 + J21*J22;
                    const float C22 = J02*J02 + J12*J12 + J22*J22;

                    // Maximum eigenvalue of symmetric 3×3 matrix
                    // using the trigonometric (Cardano) method.
                    const float lambdaMax = maxEigenvalue3x3Symmetric(
                        C00, C01, C02,
                             C11, C12,
                                  C22);

                    // FTLE = (1 / |2T|) * ln(√λ_max) = (1 / |4T|) * ln(λ_max)
                    float ftle = 0.0f;
                    if (lambdaMax > 1.0f) {
                        ftle = invT * std::log(std::sqrt(lambdaMax));
                    }

                    if (params.maxFTLE > 0.0f) {
                        ftle = std::min(ftle, params.maxFTLE);
                    }

                    vol.data[idx] = ftle;
                }
            }
        });

        // ── Compute statistics ──────────────────────────────────────
        FTLEResult result;
        result.volume = std::move(vol);

        if (!result.volume.data.empty()) {
            result.minValue = *std::min_element(
                result.volume.data.begin(), result.volume.data.end());
            result.maxValue = *std::max_element(
                result.volume.data.begin(), result.volume.data.end());

            // 95th percentile via partial sort
            std::vector<float> sorted = result.volume.data;
            const auto p95Idx = static_cast<size_t>(
                0.95f * static_cast<float>(sorted.size()));
            if (p95Idx < sorted.size()) {
                std::nth_element(sorted.begin(),
                    sorted.begin() + static_cast<ptrdiff_t>(p95Idx),
                    sorted.end());
                result.percentile95 = sorted[p95Idx];
            } else {
                result.percentile95 = result.maxValue;
            }
        }

        const auto endClock = std::chrono::high_resolution_clock::now();
        result.computeTimeMs = std::chrono::duration<float, std::milli>(
            endClock - startClock).count();

        return result;
    }

    FTLEResult FTLEComputer3D::compute(
        const AnalyticVectorField3D& field,
        const FTLEParams& params)
    {
        if (!field.valid()) return {};
        auto sampler = makeTimeVaryingSampler(field, params.normalizeSamples);
        return compute(sampler, field.domain, params);
    }

    FTLEResult FTLEComputer3D::compute(
        const VectorField3D& field,
        const FTLEParams& params)
    {
        if (!field.valid()) return {};
        auto sampler = [&field](const Vec3f& pos, float /*t*/) -> Vec3f {
            return field.sampleTrilinear(pos);
        };
        return compute(TimeVaryingSampler3D(sampler), field.domain, params);
    }

    float FTLEComputer3D::maxEigenvalue3x3Symmetric(
        float a, float b, float c,
                 float d, float e,
                          float f)
    {
        // Shift matrix so trace = 0 for better numerical stability
        const float trace = a + d + f;
        const float shift = trace / 3.0f;
        const float a0 = a - shift;
        const float d0 = d - shift;
        const float f0 = f - shift;

        // Invariants of the shifted matrix
        // q = (1/6) * ||A - (trace/3)*I||²_F  (half of the second invariant)
        const float q = (a0*a0 + d0*d0 + f0*f0 + 2.0f*(b*b + c*c + e*e)) / 6.0f;

        if (q < 1.0e-20f) {
            // Matrix is approximately a scalar multiple of identity.
            // All eigenvalues ≈ shift.
            return shift;
        }

        // Determinant of the shifted matrix
        const float det = a0 * (d0*f0 - e*e)
                        - b * (b*f0 - e*c)
                        + c * (b*e - d0*c);

        // r = det / 2  (half determinant, normalized by q^(3/2))
        const float qCubed = q * q * q;
        const float r = det * 0.5f;

        // Clamp r / sqrt(q³) to [-1, 1] for acos stability
        const float sqrtQ3 = std::sqrt(qCubed);
        float cosTheta = (sqrtQ3 > 1.0e-20f) ? std::clamp(r / sqrtQ3, -1.0f, 1.0f) : 0.0f;
        const float theta = std::acos(cosTheta) / 3.0f;

        // The three eigenvalues
        const float sqrtQ = std::sqrt(q);
        const float lam1 = shift + 2.0f * sqrtQ * std::cos(theta);
        const float lam2 = shift + 2.0f * sqrtQ * std::cos(theta - 2.09439510239f);  // 2π/3
        const float lam3 = shift + 2.0f * sqrtQ * std::cos(theta + 2.09439510239f);

        return std::max({lam1, lam2, lam3});
    }

    float FTLEComputer3D::vecLength(const Vec3f& v)
    {
        return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    }
} // namespace vis
