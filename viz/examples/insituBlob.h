// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The stand-in simulation of the in-situ examples: a density blob orbiting the y axis inside
// [-1, 1]^3, and the velocity carrying it. Engine-free, so the simulation process needs only
// visutwin::viz-insitu.
//
#pragma once

#include <cmath>
#include <memory>

#include "../types/vectorField3d.h"
#include "../volume.h"

namespace vis::example::blob
{
    inline const Domain3D kBox{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};

    inline Vec3f at(const int i, const int j, const int k, const int n)
    {
        return {-1.0f + 2.0f * float(i) / float(n - 1), -1.0f + 2.0f * float(j) / float(n - 1), -1.0f + 2.0f * float(k) / float(n - 1)};
    }

    /// Where the blob is after turning `angle` radians round the y axis, bobbing.
    inline Vec3f centre(const double angle)
    {
        const auto a = static_cast<float>(angle);
        return {0.5f * std::cos(a), 0.3f * std::sin(0.5f * a), 0.5f * std::sin(a)};
    }

    /// The blob, breathing with `time`, over a faint one fixed at the centre. `sharpness` scales
    /// how tight it is.
    inline std::shared_ptr<Volume3D> density(const double time, const double angle, const float sharpness = 1.0f, const int n = 48)
    {
        auto volume = std::make_shared<Volume3D>();
        volume->domain = kBox;
        volume->resize({n, n, n});
        const Vec3f c = centre(angle);
        const float sharp = sharpness * (7.0f + 3.0f * static_cast<float>(std::sin(1.7 * time)));
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const Vec3f p = at(i, j, k, n);
                    const float d = (p[0] - c[0]) * (p[0] - c[0]) + (p[1] - c[1]) * (p[1] - c[1]) + (p[2] - c[2]) * (p[2] - c[2]);
                    volume->at(i, j, k) = std::exp(-sharp * d) + 0.35f * std::exp(-2.0f * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]));
                }
            }
        }
        volume->quantity = "density";
        volume->touch();
        return volume;
    }

    /// Rotation about the y axis at `spin`, with a draught up through the blob.
    inline std::shared_ptr<VectorField3D> velocity(const double angle, const float spin = 0.8f, const int n = 17)
    {
        auto field = std::make_shared<VectorField3D>();
        field->domain = kBox;
        field->resize({n, n, n});
        const Vec3f c = centre(angle);
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const Vec3f p = at(i, j, k, n);
                    const float d = (p[0] - c[0]) * (p[0] - c[0]) + (p[2] - c[2]) * (p[2] - c[2]);
                    field->at(i, j, k) = {-spin * p[2], 1.5f * std::exp(-6.0f * d), spin * p[0]};
                }
            }
        }
        field->quantity = "speed";
        field->touch();
        return field;
    }
}
