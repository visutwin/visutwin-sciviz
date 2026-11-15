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
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../volume.h"
#include "../types/timeVaryingSampler3d.h"
#include "../types/vectorTypes.h"
#include "odeIntegrator3d.h"
#include "parallel.h"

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
            const FTLEParams& params = {});

        /// Convenience: compute FTLE from an AnalyticVectorField3D.
        [[nodiscard]] static FTLEResult compute(
            const AnalyticVectorField3D& field,
            const FTLEParams& params = {});

        /// Convenience: compute FTLE from a steady VectorField3D.
        /// In steady flow, forward-time LCS = backward-time LCS, so the
        /// direction parameter still matters for visualization.
        [[nodiscard]] static FTLEResult compute(
            const VectorField3D& field,
            const FTLEParams& params = {});

    private:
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
                              float f);

        // ── Vec3f helpers ────────────────────────────────────────────
        [[nodiscard]] static float vecLength(const Vec3f& v);
    };
} // namespace vis
