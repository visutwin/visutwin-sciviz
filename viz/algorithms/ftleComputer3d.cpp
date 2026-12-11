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

        // Stage 1: seed grid.
        const float dx = domain.extentX() / static_cast<float>(nx - 1);
        const float dy = domain.extentY() / static_cast<float>(ny - 1);
        const float dz = domain.extentZ() / static_cast<float>(nz - 1);

        std::vector<Vec3f> flowMap(totalParticles);

        const float T = params.integrationTime;
        const float sign = (params.direction == FTLEDirection::Forward) ? 1.0f : -1.0f;
        const float absT = std::abs(T);
        const int totalSteps = std::max(1, static_cast<int>(absT * params.stepsPerUnitTime));
        const float dt = (sign * absT) / static_cast<float>(totalSteps);

        // Stage 2: advect. Normalization lives in the sampler wrapper so the integrator stays field-agnostic.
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
            if (params.cancel && params.cancel->load(std::memory_order_relaxed)) return;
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

                    for (int step = 0; step < totalSteps; ++step) {
                        const OdeStepResult3D r = rk4.step(f, pos, t, dt, stepParams);

                        if (!domain.contains(r.xNext)) {
                            break;  // Park particle at last valid position
                        }

                        // Raw sampler, so normalization doesn't mask a true zero.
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

        // Stages 3-4: flow-map gradient (central differences) -> Cauchy-Green tensor -> max eigenvalue -> FTLE.

        Volume3D vol;
        vol.dims = {nx, ny, nz};
        vol.domain = domain;
        vol.spacing = {dx, dy, dz};
        vol.data.assign(totalParticles, 0.0f);

        const double invT = (absT > 1.0e-10f) ? 1.0 / static_cast<double>(absT) : 0.0;

        // Each z-slice on its own thread; every voxel writes only its own entry.
        parallelFor(static_cast<size_t>(nz), [&](const size_t slice) {
            const int iz = static_cast<int>(slice);
            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    const auto idx = static_cast<size_t>(iz) * (ny * nx)
                                   + static_cast<size_t>(iy) * nx + ix;

                    const int ixm = std::max(ix - 1, 0);
                    const int ixp = std::min(ix + 1, nx - 1);
                    const int iym = std::max(iy - 1, 0);
                    const int iyp = std::min(iy + 1, ny - 1);
                    const int izm = std::max(iz - 1, 0);
                    const int izp = std::min(iz + 1, nz - 1);

                    const float hx = static_cast<float>(ixp - ixm) * dx;
                    const float hy = static_cast<float>(iyp - iym) * dy;
                    const float hz = static_cast<float>(izp - izm) * dz;

                    if (hx < 1.0e-20f || hy < 1.0e-20f || hz < 1.0e-20f) {
                        vol.data[idx] = 0.0f;
                        continue;
                    }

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

                    // Jacobian of the flow map: row i = d(phi_i)/d(x_j).
                    const float J00 = (phiXp[0] - phiXm[0]) / hx;
                    const float J01 = (phiYp[0] - phiYm[0]) / hy;
                    const float J02 = (phiZp[0] - phiZm[0]) / hz;

                    const float J10 = (phiXp[1] - phiXm[1]) / hx;
                    const float J11 = (phiYp[1] - phiYm[1]) / hy;
                    const float J12 = (phiZp[1] - phiZm[1]) / hz;

                    const float J20 = (phiXp[2] - phiXm[2]) / hx;
                    const float J21 = (phiYp[2] - phiYm[2]) / hy;
                    const float J22 = (phiZp[2] - phiZm[2]) / hz;

                    // Cauchy-Green strain tensor: C = Jᵀ J (symmetric 3×3); double, as J² overflows float.
                    const double j00 = J00, j01 = J01, j02 = J02, j10 = J10, j11 = J11, j12 = J12,
                                 j20 = J20, j21 = J21, j22 = J22;
                    const double C00 = j00*j00 + j10*j10 + j20*j20;
                    const double C01 = j00*j01 + j10*j11 + j20*j21;
                    const double C02 = j00*j02 + j10*j12 + j20*j22;
                    const double C11 = j01*j01 + j11*j11 + j21*j21;
                    const double C12 = j01*j02 + j11*j12 + j21*j22;
                    const double C22 = j02*j02 + j12*j12 + j22*j22;

                    // Trigonometric (Cardano) method for symmetric 3x3.
                    const double lambdaMax = maxEigenvalue3x3Symmetric(
                        C00, C01, C02,
                             C11, C12,
                                  C22);

                    // FTLE = (1 / |T|) * ln(√λ_max) = (1 / |2T|) * ln(λ_max)
                    float ftle = 0.0f;
                    if (lambdaMax > 1.0) {
                        ftle = static_cast<float>(invT * 0.5 * std::log(lambdaMax));
                    }

                    if (params.maxFTLE > 0.0f) {
                        ftle = std::min(ftle, params.maxFTLE);
                    }

                    vol.data[idx] = ftle;
                }
            }
        });

        FTLEResult result;
        result.volume = std::move(vol);

        if (!result.volume.data.empty()) {
            result.minValue = *std::min_element(
                result.volume.data.begin(), result.volume.data.end());
            result.maxValue = *std::max_element(
                result.volume.data.begin(), result.volume.data.end());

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
        // Raw: compute() normalizes itself and needs true speeds for minVelocity.
        auto sampler = makeTimeVaryingSampler(field, false);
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

    double FTLEComputer3D::maxEigenvalue3x3Symmetric(
        double a, double b, double c,
                  double d, double e,
                            double f)
    {
        // Unit scale, so q³ and the determinant cannot overflow.
        const double scale = std::max({std::abs(a), std::abs(b), std::abs(c),
                                       std::abs(d), std::abs(e), std::abs(f)});
        if (!(scale > 0.0) || !std::isfinite(scale)) {
            return scale;
        }
        a /= scale; b /= scale; c /= scale; d /= scale; e /= scale; f /= scale;

        // Shift so trace = 0 for numerical stability.
        const double shift = (a + d + f) / 3.0;
        const double a0 = a - shift;
        const double d0 = d - shift;
        const double f0 = f - shift;

        // q = (1/6) * ||A - (trace/3)*I||²_F
        const double q = (a0*a0 + d0*d0 + f0*f0 + 2.0*(b*b + c*c + e*e)) / 6.0;

        if (q < 1.0e-30) {
            // Near-scalar multiple of identity: all eigenvalues ≈ shift.
            return shift * scale;
        }

        const double det = a0 * (d0*f0 - e*e)
                         - b * (b*f0 - e*c)
                         + c * (b*e - d0*c);

        // Clamp to [-1, 1] for acos stability.
        const double cosTheta = std::clamp(0.5 * det / std::sqrt(q * q * q), -1.0, 1.0);
        const double theta = std::acos(cosTheta) / 3.0;

        // theta is in [0, π/3], where this root is the largest.
        return (shift + 2.0 * std::sqrt(q) * std::cos(theta)) * scale;
    }

    float FTLEComputer3D::vecLength(const Vec3f& v)
    {
        return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    }
} // namespace vis
