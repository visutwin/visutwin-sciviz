// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Concepts for sampleable fields, and factories that turn any conforming grid into a
// runtime VelocitySampler3D / ScalarSampler3D.
//

#pragma once

#include <cmath>
#include <concepts>
#include <functional>

#include "vectorTypes.h"

namespace vis
{
    using ScalarSampler3D = std::function<float(const Vec3f&)>;

    /// Satisfied by VectorField3D, RectilinearVectorField3D, CurvilinearVectorField3D,
    /// UnstructuredVectorField3D.
    template <typename T>
    concept VectorFieldSamplable3D = requires(const T& field, const Vec3f& pos) {
        { field.sampleTrilinear(pos) } -> std::convertible_to<Vec3f>;
        { field.valid() } -> std::convertible_to<bool>;
        { field.domain } -> std::convertible_to<const Domain3D&>;
    };

    /// Satisfied by Volume3D, RectilinearScalarField3D, CurvilinearScalarField3D,
    /// UnstructuredScalarField3D.
    template <typename T>
    concept ScalarFieldSamplable3D = requires(const T& field, const Vec3f& pos) {
        { field.sampleTrilinear(pos) } -> std::convertible_to<float>;
        { field.valid() } -> std::convertible_to<bool>;
        { field.domain } -> std::convertible_to<const Domain3D&>;
    };

    /// Returns a VelocitySampler3D (as in integralLineTracer3d.h). Captures the field by
    /// reference: the field must outlive the sampler.
    template <VectorFieldSamplable3D Field>
    [[nodiscard]] std::function<Vec3f(const Vec3f&)> makeVelocitySampler(
        const Field& field, const bool normalize = false)
    {
        return [&field, normalize](const Vec3f& pos) -> Vec3f {
            Vec3f v = field.sampleTrilinear(pos);
            if (normalize) {
                const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if (l > 0.0f) {
                    v[0] /= l;
                    v[1] /= l;
                    v[2] /= l;
                }
            }
            return v;
        };
    }

    /// Captures the field by reference: the field must outlive the sampler.
    template <ScalarFieldSamplable3D Field>
    [[nodiscard]] ScalarSampler3D makeScalarSampler(const Field& field)
    {
        return [&field](const Vec3f& pos) -> float {
            return field.sampleTrilinear(pos);
        };
    }

}  // namespace vis
