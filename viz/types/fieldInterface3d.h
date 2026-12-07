// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Abstract 3D scalar/vector field interfaces, so consumer nodes (streamline, pathline, FTLE, ...)
// treat uniform, rectilinear, curvilinear, unstructured and analytic grids alike. Only validity,
// bounds and point sampling are exposed. AnyData is keyed by exact typeid, so the list of concrete
// types lives in fieldInterfaceRegistry3d.h.
//

#pragma once

#include "vectorTypes.h"

namespace vis
{
    /// Implemented by VectorField3D, AnalyticVectorField3D and the rectilinear, curvilinear
    /// and unstructured vector fields.
    class IVectorField3D
    {
    public:
        virtual ~IVectorField3D() = default;

        [[nodiscard]] virtual bool isValid() const = 0;

        /// World-space AABB of the domain.
        [[nodiscard]] virtual const Domain3D& bounds() const = 0;

        /// Behaviour at or outside the bounds is implementation-defined (typically clamped).
        [[nodiscard]] virtual Vec3f sampleAt(const Vec3f& worldPos) const = 0;

        /// Cell bounding-box diagonal (as VTK measures it) at a position, for steps in cell
        /// lengths; 0 outside the grid or for analytic fields.
        [[nodiscard]] virtual float cellLengthAt(const Vec3f& /*worldPos*/) const { return 0.0f; }
    };

    class IScalarField3D
    {
    public:
        virtual ~IScalarField3D() = default;

        [[nodiscard]] virtual bool isValid() const = 0;

        [[nodiscard]] virtual const Domain3D& bounds() const = 0;

        [[nodiscard]] virtual float sampleAt(const Vec3f& worldPos) const = 0;
    };

} // namespace vis
