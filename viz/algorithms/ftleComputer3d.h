//
// 3D Finite-Time Lyapunov Exponent (FTLE) computation.
//
// The FTLE field measures the maximum stretching rate of infinitesimal
// fluid parcels over a finite integration time T.  Ridges of the FTLE
// scalar field correspond to Lagrangian Coherent Structures (LCS) —
// material transport barriers in the flow.
//
// Algorithm (4 stages):
//   1. SEED   — place particles on a regular 3D grid covering the domain
//   2. ADVECT — integrate each particle for time T via time-coupled RK4
//               (forward T → repelling LCS, backward T → attracting LCS)
//   3. GRADIENT — compute spatial gradient ∇φ of the flow map via central
//                 finite differences of final particle positions
//   4. FTLE   — compute max eigenvalue of 3×3 Cauchy-Green strain tensor
//               C = (∇φ)ᵀ(∇φ), then FTLE = (1/|2T|) * ln(√λ_max)
//
// Output is a scalar Volume3D that plugs directly into MarchingCubes::extract()
// for isosurface extraction of LCS ridges.
//
// The computation is embarrassingly parallel — each particle trajectory
// is independent.  This CPU implementation is suitable for preview
// resolutions (64³–128³); a Metal compute shader would give ~20–50× speedup.
//
// References:
//   - Shadden et al., "Definition and properties of Lagrangian coherent
//     structures from finite-time Lyapunov exponents" (Physica D, 2005)
//   - Haller, "Lagrangian Coherent Structures" (Ann. Rev. Fluid Mech., 2015)
//   - Brunton & Rowley, "Fast computation of FTLE fields for unsteady
//     flows" (Chaos, 2010)
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../volume.h"
#include "../types/timeVaryingSampler3d.h"
#include "../types/vectorTypes.h"

namespace vis
{
    // ── Parameters ──────────────────────────────────────────────────────

    enum class FTLEDirection
    {
        Forward,    ///< Forward-time FTLE → repelling LCS.
        Backward    ///< Backward-time FTLE → attracting LCS.
    };

    struct FTLEParams
    {
        /// Grid resolution for the FTLE field.
        /// Total particles = nx * ny * nz.
        Vec3i resolution{64, 64, 64};

        /// Integration time T (in time units).
        /// Longer T reveals larger-scale LCS; shorter T shows local structures.
        /// For Isabel (48 timesteps), 6–12 is a good range.
        float integrationTime = 10.0f;

        /// Start time for the advection.
        float startTime = 0.0f;

        /// Direction: forward (repelling LCS) or backward (attracting LCS).
        FTLEDirection direction = FTLEDirection::Forward;

        /// Number of RK4 sub-steps per unit time.
        /// Higher values improve accuracy.  ~10 per timestep unit recommended.
        int stepsPerUnitTime = 10;

        /// Minimum velocity magnitude for early termination.
        float minVelocity = 1.0e-8f;

        /// Whether to normalize velocity samples (unit-speed advection).
        bool normalizeSamples = false;

        /// Clamp maximum FTLE value (0 = no clamp).
        /// Useful to avoid extreme outliers at domain boundaries.
        float maxFTLE = 0.0f;
    };

    // ── FTLE result ─────────────────────────────────────────────────────

    struct FTLEResult
    {
        Volume3D volume;            ///< FTLE scalar field.
        float minValue = 0.0f;      ///< Min FTLE value in the field.
        float maxValue = 0.0f;      ///< Max FTLE value in the field.
        float percentile95 = 0.0f;  ///< 95th percentile (good isosurface threshold).
        float computeTimeMs = 0.0f; ///< Wall-clock computation time.
    };

    // ── FTLE Computer ───────────────────────────────────────────────────

    class FTLEComputer3D
    {
    public:
        /// Compute the FTLE field from a time-varying velocity field.
        ///
        /// @param sampler  Time-varying velocity sampler (handles temporal interpolation).
        /// @param domain   Spatial domain bounding box.
        /// @param params   FTLE computation parameters.
        /// @return         FTLEResult containing the scalar Volume3D.
        [[nodiscard]] static FTLEResult compute(
            const TimeVaryingSampler3D& sampler,
            const Domain3D& domain,
            const FTLEParams& params = {})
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
            // Integrate each particle via time-coupled RK4.
            for (int iz = 0; iz < nz; ++iz) {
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
                            const Vec3f newPos = advectRK4(sampler, pos, t, dt,
                                                           params.normalizeSamples);

                            // Domain boundary check
                            if (!domain.contains(newPos)) {
                                break;  // Park particle at last valid position
                            }

                            // Stagnation check
                            const Vec3f v = sampler(newPos, t + dt);
                            const float speed = vecLength(v);
                            if (speed < params.minVelocity) {
                                break;
                            }

                            pos = newPos;
                            t += dt;
                        }

                        flowMap[idx] = pos;
                    }
                }
            }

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

            for (int iz = 0; iz < nz; ++iz) {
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
            }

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

        /// Convenience: compute FTLE from an AnalyticVectorField3D.
        [[nodiscard]] static FTLEResult compute(
            const AnalyticVectorField3D& field,
            const FTLEParams& params = {})
        {
            if (!field.valid()) return {};
            auto sampler = makeTimeVaryingSampler(field, params.normalizeSamples);
            return compute(sampler, field.domain, params);
        }

        /// Convenience: compute FTLE from a steady VectorField3D.
        /// In steady flow, forward-time LCS = backward-time LCS, so the
        /// direction parameter still matters for visualization.
        [[nodiscard]] static FTLEResult compute(
            const VectorField3D& field,
            const FTLEParams& params = {})
        {
            if (!field.valid()) return {};
            auto sampler = [&field](const Vec3f& pos, float /*t*/) -> Vec3f {
                return field.sampleTrilinear(pos);
            };
            return compute(TimeVaryingSampler3D(sampler), field.domain, params);
        }

    private:
        // ── Time-coupled RK4 ─────────────────────────────────────────
        //
        // Classical 4th-order Runge-Kutta with time advancing at each stage:
        //   k1 = v(x, t)
        //   k2 = v(x + h/2*k1, t + h/2)
        //   k3 = v(x + h/2*k2, t + h/2)
        //   k4 = v(x + h*k3,   t + h)
        //
        [[nodiscard]] static Vec3f advectRK4(
            const TimeVaryingSampler3D& sampler,
            const Vec3f& pos, float t, float h,
            bool normalize)
        {
            const float h2 = h * 0.5f;

            Vec3f k1 = sampler(pos, t);
            if (normalize) normalizeVec(k1);
            const Vec3f p1 = {pos[0]+k1[0]*h2, pos[1]+k1[1]*h2, pos[2]+k1[2]*h2};

            Vec3f k2 = sampler(p1, t + h2);
            if (normalize) normalizeVec(k2);
            const Vec3f p2 = {pos[0]+k2[0]*h2, pos[1]+k2[1]*h2, pos[2]+k2[2]*h2};

            Vec3f k3 = sampler(p2, t + h2);
            if (normalize) normalizeVec(k3);
            const Vec3f p3 = {pos[0]+k3[0]*h, pos[1]+k3[1]*h, pos[2]+k3[2]*h};

            Vec3f k4 = sampler(p3, t + h);
            if (normalize) normalizeVec(k4);

            return {
                pos[0] + (k1[0] + 2.0f*(k2[0]+k3[0]) + k4[0]) * h / 6.0f,
                pos[1] + (k1[1] + 2.0f*(k2[1]+k3[1]) + k4[1]) * h / 6.0f,
                pos[2] + (k1[2] + 2.0f*(k2[2]+k3[2]) + k4[2]) * h / 6.0f
            };
        }

        // ── Maximum eigenvalue of symmetric 3×3 matrix ───────────────
        //
        // Uses the closed-form trigonometric (Cardano) solution.
        // Numerically stable via Harari's atan2 improvement.
        //
        // Input: upper triangle of the symmetric matrix
        //   | a  b  c |
        //   |    d  e |
        //   |       f |
        //
        // References:
        //   - Smith, "Eigenvalues of a symmetric 3×3 matrix" (CACM, 1961)
        //   - Kopp, "Efficient numerical diagonalization of Hermitian 3×3
        //     matrices" (IJMPC, 2008)
        //
        [[nodiscard]] static float maxEigenvalue3x3Symmetric(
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

        // ── Vec3f helpers ────────────────────────────────────────────
        [[nodiscard]] static float vecLength(const Vec3f& v)
        {
            return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        }

        static void normalizeVec(Vec3f& v)
        {
            const float l = vecLength(v);
            if (l > 0.0f) { v[0] /= l;  v[1] /= l;  v[2] /= l; }
        }
    };

} // namespace vis
