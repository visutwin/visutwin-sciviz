//
// Unified field sampling concepts and generic sampler factories.
//
// Defines C++23 concepts that describe what a "sampleable field" looks like,
// enabling generic algorithms to work across all grid types at compile time.
//
// The existing VelocitySampler3D (std::function<Vec3f(const Vec3f&)>) remains
// the runtime-polymorphic interface for IntegralLineTracer3D.  The concepts
// here provide compile-time constraints + generic factory functions that
// produce VelocitySampler3D / ScalarSampler3D from any conforming grid type.
//
// Existing VectorField3D and Volume3D satisfy these concepts without changes.
//

#pragma once

#include <cmath>
#include <concepts>
#include <functional>

#include "vectorTypes.h"

namespace vis
{
    /// Scalar sampler function type (analogous to VelocitySampler3D for scalars).
    using ScalarSampler3D = std::function<float(const Vec3f&)>;

    // ── Concepts ─────────────────────────────────────────────────────────

    /// A type that can trilinearly sample a Vec3f at a world position.
    /// Satisfied by: VectorField3D, RectilinearVectorField3D,
    ///               CurvilinearVectorField3D, UnstructuredVectorField3D.
    template <typename T>
    concept VectorFieldSamplable3D = requires(const T& field, const Vec3f& pos) {
        { field.sampleTrilinear(pos) } -> std::convertible_to<Vec3f>;
        { field.valid() } -> std::convertible_to<bool>;
        { field.domain } -> std::convertible_to<const Domain3D&>;
    };

    /// A type that can trilinearly sample a scalar float at a world position.
    /// Satisfied by: Volume3D, RectilinearScalarField3D,
    ///               CurvilinearScalarField3D, UnstructuredScalarField3D.
    template <typename T>
    concept ScalarFieldSamplable3D = requires(const T& field, const Vec3f& pos) {
        { field.sampleTrilinear(pos) } -> std::convertible_to<float>;
        { field.valid() } -> std::convertible_to<bool>;
        { field.domain } -> std::convertible_to<const Domain3D&>;
    };

    // ── Generic sampler factories ────────────────────────────────────────

    /// Create a VelocitySampler3D from any vector field that satisfies
    /// VectorFieldSamplable3D.  The returned sampler captures a reference
    /// to the field — the field must outlive the sampler.
    ///
    /// Note: VelocitySampler3D is defined in integralLineTracer3d.h as
    /// std::function<Vec3f(const Vec3f&)>.  We forward-declare the factory
    /// here and use the same type.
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

    /// Create a ScalarSampler3D from any scalar field that satisfies
    /// ScalarFieldSamplable3D.
    template <ScalarFieldSamplable3D Field>
    [[nodiscard]] ScalarSampler3D makeScalarSampler(const Field& field)
    {
        return [&field](const Vec3f& pos) -> float {
            return field.sampleTrilinear(pos);
        };
    }

}  // namespace vis
