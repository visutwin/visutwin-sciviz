// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Rectilinear and curvilinear grids resampled onto a uniform grid over their box, so every
// component that takes a Volume3D or VectorField3D (volume rendering, slices, isosurfaces,
// streamlines, glyphs, probes) shows them. Trilinear, as the grids sample themselves, or nearest
// for scalars that name a kind (land use, a mask), whose averages mean nothing.
//
//   auto volume = resampleToVolume(*grid);              // resolution from the grid
//   auto finer  = resampleToVolume(*grid, {256, 128, 64});
//
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "../types/curvilinearGrid3d.h"
#include "../types/rectilinearGrid3d.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace vis
{
    enum class Resampling : uint8_t { Linear, Nearest };

    /// The default cap on a resampled grid's points: 256^3.
    inline constexpr size_t kResampleMaxPoints = size_t(1) << 24;

    /// Rectilinear: each axis as fine as its finest spacing, and no coarser than the grid.
    /// Scaled down evenly to stay within `maxPoints`; at least 2 along each axis.
    [[nodiscard]] Vec3i resampleDims(const RectilinearScalarField3D& grid, size_t maxPoints = kResampleMaxPoints);
    [[nodiscard]] Vec3i resampleDims(const RectilinearVectorField3D& grid, size_t maxPoints = kResampleMaxPoints);

    /// Curvilinear: as many points as the grid has, spaced evenly over its box. A grid of upright
    /// columns (each with one x and y, as ocean and weather models have) is instead as fine in z as
    /// nine of ten of its layers need, up to 256: its z is often of another unit.
    [[nodiscard]] Vec3i resampleDims(const CurvilinearScalarField3D& grid, size_t maxPoints = kResampleMaxPoints);
    [[nodiscard]] Vec3i resampleDims(const CurvilinearVectorField3D& grid, size_t maxPoints = kResampleMaxPoints);

    /// Null for an invalid grid or dims below 2. `dims` {0, 0, 0} picks resampleDims(grid).
    /// A curvilinear grid's samples outside its cells are missing (volumes) or zero (vectors); in
    /// upright columns, those within half a step of a column's ends take the end's value, so that
    /// thin columns are not lost. Points with a non-finite position have no cells.
    [[nodiscard]] std::shared_ptr<Volume3D> resampleToVolume(const RectilinearScalarField3D& grid, Vec3i dims = {0, 0, 0},
        Resampling how = Resampling::Linear);
    [[nodiscard]] std::shared_ptr<Volume3D> resampleToVolume(const CurvilinearScalarField3D& grid, Vec3i dims = {0, 0, 0},
        Resampling how = Resampling::Linear);
    [[nodiscard]] std::shared_ptr<VectorField3D> resampleToVectorField(const RectilinearVectorField3D& grid, Vec3i dims = {0, 0, 0});
    [[nodiscard]] std::shared_ptr<VectorField3D> resampleToVectorField(const CurvilinearVectorField3D& grid, Vec3i dims = {0, 0, 0});
}
