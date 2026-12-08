// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// Procedural 3D vector fields (tornado, Lorenz, ABC, vortex), usable as AnalyticVectorField3D::SampleFn.
// Tornado and Lorenz inspired by Inviwo's tornadogenerator.cpp and lorenzsystem.cpp.

#pragma once

#include <cmath>

#include "../types/vectorField3d.h"

namespace vis
{
    namespace fieldGenerators3d
    {
        // Tornado: a spiral vortex whose centre oscillates with z and time and whose radius grows with z.

        struct TornadoParams
        {
            float spiralScale = 3.0f;
            float verticalRise = 0.3f;
            float radialSuction = 0.15f;
            float centerAmplitude = 0.1f;
            float centerFreqX = 0.04f;
            float centerFreqY = 0.03f;
            float centerPhaseX = 10.0f;
            float centerPhaseY = 3.0f;
        };

        inline Vec3f tornadoField(const Vec3f& pos, const float time, const void* userData)
        {
            const auto* params = static_cast<const TornadoParams*>(userData);
            TornadoParams p;
            if (params) {
                p = *params;
            }

            const float x = pos[0];
            const float y = pos[1];
            const float z = pos[2];

            const float zn = std::clamp(z * 0.5f + 0.5f, 0.0f, 1.0f); // assumes z in [-1, 1]

            const float xc = p.centerAmplitude * std::sin(p.centerFreqX * time + p.centerPhaseX * zn);
            const float yc = p.centerAmplitude * std::cos(p.centerFreqY * time + p.centerPhaseY * zn);

            const float r = 0.1f + 0.4f * zn * zn + 0.1f * zn * std::sin(8.0f * zn);

            const float dx = x - xc;
            const float dy = y - yc;
            const float dist = std::sqrt(dx * dx + dy * dy);

            const float scale = p.spiralScale * std::exp(-dist / std::max(r, 0.01f));

            const float vx = scale * (-dy);
            const float vy = scale * (dx);

            const float vz = p.verticalRise * std::exp(-dist * dist / std::max(r * r, 0.001f));

            const float radial = -p.radialSuction * scale;
            const float invDist = (dist > 1.0e-6f) ? 1.0f / dist : 0.0f;

            return {
                vx + radial * dx * invDist,
                vy + radial * dy * invDist,
                vz
            };
        }

        // Lorenz attractor: dx/dt = σ(y-x), dy/dt = x(ρ-z)-y, dz/dt = xy-βz.

        struct LorenzParams
        {
            float sigma = 10.0f;
            float rho = 28.0f;
            float beta = 8.0f / 3.0f;
            float scale = 0.01f; // Lorenz velocities are large
        };

        inline Vec3f lorenzField(const Vec3f& pos, float /*time*/, const void* userData)
        {
            const auto* params = static_cast<const LorenzParams*>(userData);
            LorenzParams p;
            if (params) {
                p = *params;
            }

            const float x = pos[0];
            const float y = pos[1];
            const float z = pos[2];

            return {
                p.scale * p.sigma * (y - x),
                p.scale * (x * (p.rho - z) - y),
                p.scale * (x * y - p.beta * z)
            };
        }

        // Arnold-Beltrami-Childress flow: v = (A sin z + C cos y, B sin x + A cos z, C sin y + B cos x).

        struct ABCFlowParams
        {
            float A = 1.732050808f; // sqrt(3)
            float B = 1.414213562f; // sqrt(2)
            float C = 1.0f;
        };

        inline Vec3f abcFlowField(const Vec3f& pos, float /*time*/, const void* userData)
        {
            const auto* params = static_cast<const ABCFlowParams*>(userData);
            ABCFlowParams p;
            if (params) {
                p = *params;
            }

            const float x = pos[0];
            const float y = pos[1];
            const float z = pos[2];

            return {
                p.A * std::sin(z) + p.C * std::cos(y),
                p.B * std::sin(x) + p.A * std::cos(z),
                p.C * std::sin(y) + p.B * std::cos(x)
            };
        }

        inline Vec3f vortexField(const Vec3f& pos, float /*time*/, const void* /*userData*/)
        {
            const float r2 = pos[0] * pos[0] + pos[1] * pos[1];
            const float k = 1.0f / (0.2f + r2);
            return {-pos[1] * k, pos[0] * k, 0.1f};
        }

        inline AnalyticVectorField3D makeTornado(const Domain3D& domain, const float time = 0.0f,
                                                  const TornadoParams* params = nullptr)
        {
            AnalyticVectorField3D field;
            field.domain = domain;
            field.sampleFn = &tornadoField;
            field.userData = params;
            field.time = time;
            return field;
        }

        inline AnalyticVectorField3D makeLorenz(const Domain3D& domain, const LorenzParams* params = nullptr)
        {
            AnalyticVectorField3D field;
            field.domain = domain;
            field.sampleFn = &lorenzField;
            field.userData = params;
            field.time = 0.0f;
            return field;
        }

        inline AnalyticVectorField3D makeABCFlow(const Domain3D& domain, const ABCFlowParams* params = nullptr)
        {
            AnalyticVectorField3D field;
            field.domain = domain;
            field.sampleFn = &abcFlowField;
            field.userData = params;
            field.time = 0.0f;
            return field;
        }
    }
}
