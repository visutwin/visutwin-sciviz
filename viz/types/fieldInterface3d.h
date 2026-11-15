// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Abstract 3D scalar/vector field interfaces.
//
// A minimal runtime-polymorphic view of scalar and vector fields that
// lets consumer nodes (streamline, pathline, streakline, FTLE) treat
// the concrete grid variants — uniform, rectilinear, curvilinear,
// unstructured, and analytic — through a single base class. This
// replaces the 5-branch `is<ConcreteType>()` cascades that used to
// live in every such node.
//
// Design notes:
//   * The interface exposes only what algorithms actually call:
//     validity, bounding box, point sampling. No cell iteration,
//     no dims — nodes that need those continue to take the concrete
//     type directly.
//   * Method names are chosen to avoid colliding with the pre-existing
//     concrete API (`valid()`, public `domain` data member, and
//     `sampleTrilinear` / `sample` methods). Each concrete struct adds
//     three one-line overrides that forward to its existing API, so no
//     member renames are required.
//   * AnyData stores values tagged by exact typeid; it does not do a
//     polymorphic lookup. A small helper lives in
//     fieldInterfaceRegistry3d.h to convert an AnyData holding any
//     registered concrete field into a `shared_ptr<const IXxxField3D>`.
//     That header is the single place the list of concrete types lives
//     — adding a new grid type is a one-line edit there, not a change
//     to every consumer node.
//

#pragma once

#include "vectorTypes.h"

namespace vis
{
    /// Abstract interface for 3D vector fields.
    ///
    /// Concrete implementations: VectorField3D (regular grid),
    /// AnalyticVectorField3D (procedural), RectilinearVectorField3D
    /// (non-uniform axis spacing), CurvilinearVectorField3D
    /// (body-fitted), UnstructuredVectorField3D (tet/hex mesh).
    class IVectorField3D
    {
    public:
        virtual ~IVectorField3D() = default;

        /// True if the field can be sampled (dimensions, buffers, etc. are valid).
        [[nodiscard]] virtual bool isValid() const = 0;

        /// World-space axis-aligned bounding box of the field's domain.
        [[nodiscard]] virtual const Domain3D& bounds() const = 0;

        /// Sample the velocity at a world-space position. Behavior at or
        /// outside the bounds is defined by the concrete implementation
        /// (typically clamped edge sampling).
        [[nodiscard]] virtual Vec3f sampleAt(const Vec3f& worldPos) const = 0;

        /// The size of the grid cell at a world-space position: the diagonal of its bounding
        /// box (as VTK measures a cell's length), so a tracer can step by a fraction of a cell
        /// wherever the grid is fine or coarse. 0 where there is no cell: outside the grid, or
        /// in a field with no grid at all (an analytic one).
        [[nodiscard]] virtual float cellLengthAt(const Vec3f& /*worldPos*/) const { return 0.0f; }
    };

    /// Abstract interface for 3D scalar fields.
    ///
    /// Concrete implementations: Volume3D (regular grid),
    /// RectilinearScalarField3D, CurvilinearScalarField3D,
    /// UnstructuredScalarField3D.
    class IScalarField3D
    {
    public:
        virtual ~IScalarField3D() = default;

        /// True if the field can be sampled.
        [[nodiscard]] virtual bool isValid() const = 0;

        /// World-space axis-aligned bounding box.
        [[nodiscard]] virtual const Domain3D& bounds() const = 0;

        /// Sample the scalar at a world-space position.
        [[nodiscard]] virtual float sampleAt(const Vec3f& worldPos) const = 0;
    };

} // namespace vis
