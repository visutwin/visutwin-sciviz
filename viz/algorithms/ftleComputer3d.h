// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// 3D finite-time Lyapunov exponent (FTLE) field: seed a grid, advect by RK4 for time T, take the
// flow-map gradient, FTLE = ln(sqrt(lambda_max(C))) / |T|. Ridges are Lagrangian coherent structures.
// Shadden et al., Physica D 2005.

#pragma once

#include <algorithm>
#include <atomic>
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
    enum class FTLEDirection
    {
        Forward,    ///< Repelling LCS.
        Backward    ///< Attracting LCS.
    };

    struct FTLEParams
    {
        Vec3i resolution{64, 64, 64};

        /// Longer T reveals larger-scale structures.
        float integrationTime = 10.0f;

        float startTime = 0.0f;

        FTLEDirection direction = FTLEDirection::Forward;

        int stepsPerUnitTime = 10;

        /// Speed below which a particle stops.
        float minVelocity = 1.0e-8f;

        /// Unit-speed advection.
        bool normalizeSamples = false;

        /// 0 = no clamp; avoids outliers at domain boundaries.
        float maxFTLE = 0.0f;

        /// Set from another thread to give up early: what comes back then is not an FTLE.
        const std::atomic<bool>* cancel = nullptr;
    };

    struct FTLEResult
    {
        Volume3D volume;
        float minValue = 0.0f;
        float maxValue = 0.0f;
        float percentile95 = 0.0f;  ///< A good isosurface threshold.
        float computeTimeMs = 0.0f;
    };

    class FTLEComputer3D
    {
    public:
        [[nodiscard]] static FTLEResult compute(
            const TimeVaryingSampler3D& sampler,
            const Domain3D& domain,
            const FTLEParams& params = {});

        [[nodiscard]] static FTLEResult compute(
            const AnalyticVectorField3D& field,
            const FTLEParams& params = {});

        [[nodiscard]] static FTLEResult compute(
            const VectorField3D& field,
            const FTLEParams& params = {});

    private:
        // Closed-form trigonometric solution on the upper triangle (Smith, CACM 1961; Kopp, IJMPC 2008).
        [[nodiscard]] static double maxEigenvalue3x3Symmetric(
            double a, double b, double c,
                      double d, double e,
                                double f);

        [[nodiscard]] static float vecLength(const Vec3f& v);
    };
} // namespace vis
