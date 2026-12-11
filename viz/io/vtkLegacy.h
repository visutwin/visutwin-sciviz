// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Legacy VTK files (ASCII or big-endian BINARY) to and from viz's grid types: STRUCTURED_POINTS,
// RECTILINEAR_GRID, STRUCTURED_GRID and UNSTRUCTURED_GRID (tet/hex/wedge/pyramid, voxels as hex).
// Reads the first one-component SCALARS and first VECTORS of POINT_DATA; missing samples are NaN.
// Without point ones, those of CELL_DATA are read and averaged to the points. On STRUCTURED_POINTS
// the first TENSORS (or TENSORS6) is read too, as its symmetric part.
//
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "ioCommon.h"
#include "../types/curvilinearGrid3d.h"
#include "../types/rectilinearGrid3d.h"
#include "../types/tensorField3d.h"
#include "../types/unstructuredGrid3d.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace vis::io
{
    namespace detail_vtk
    {

        /// A field's quantity from its array name: the name as the file has it, or nothing for
        /// the placeholders the writers here give an unnamed field, which say nothing about it.
        std::string quantityOf(const std::string& name);

        /// The array name a field is written under: `name` when given, else its quantity as one
        /// token, else `fallback`.
        std::string arrayName(const std::string& name, std::string quantity, const char* fallback);

        /// A volume's samples, the missing ones as NaN.
        std::vector<float> withNaN(const Volume3D& v);

        /// Accumulates cell values onto points: each point gets the plain mean of the cells around
        /// it (VTK's vtkCellDataToPointData). A cell with a non-finite component is skipped; a
        /// point with no cell left is NaN.
        template <class T>
        struct CellsToPoints
        {
            const std::vector<T>& cells;
            size_t width;
            std::vector<double> sum;
            std::vector<uint32_t> count;

            CellsToPoints(const std::vector<T>& c, const size_t w, const size_t points)
                : cells(c), width(w), sum(points * w, 0.0), count(points, 0) {}

            void add(const size_t cell, const size_t point)
            {
                const T* v = cells.data() + cell * width;
                for (size_t k = 0; k < width; ++k) {
                    if (!std::isfinite(double(v[k]))) return;
                }
                for (size_t k = 0; k < width; ++k) sum[point * width + k] += double(v[k]);
                ++count[point];
            }

            std::vector<T> finish() const
            {
                std::vector<T> out(sum.size());
                for (size_t p = 0; p < count.size(); ++p) {
                    for (size_t k = 0; k < width; ++k) {
                        out[p * width + k] = count[p] ? T(sum[p * width + k] / count[p]) : std::numeric_limits<T>::quiet_NaN();
                    }
                }
                return out;
            }
        };

        /// The cell count of a structured grid of `dims` points: one cell along a flat axis.
        inline size_t structuredCellCount(const Vec3i dims)
        {
            return size_t(std::max(dims[0] - 1, 1)) * size_t(std::max(dims[1] - 1, 1)) * size_t(std::max(dims[2] - 1, 1));
        }

        /// Cell values of a structured grid (x fastest), `width` per cell, as point values.
        template <class T>
        std::vector<T> structuredCellsToPoints(const std::vector<T>& cells, const Vec3i dims, const size_t width)
        {
            const int cx = std::max(dims[0] - 1, 1), cy = std::max(dims[1] - 1, 1), cz = std::max(dims[2] - 1, 1);
            CellsToPoints<T> acc(cells, width, size_t(dims[0]) * size_t(dims[1]) * size_t(dims[2]));
            size_t p = 0;
            for (int k = 0; k < dims[2]; ++k) {
                for (int j = 0; j < dims[1]; ++j) {
                    for (int i = 0; i < dims[0]; ++i, ++p) {
                        for (int c = std::max(k - 1, 0); c <= std::min(k, cz - 1); ++c) {
                            for (int b = std::max(j - 1, 0); b <= std::min(j, cy - 1); ++b) {
                                for (int a = std::max(i - 1, 0); a <= std::min(i, cx - 1); ++a) {
                                    acc.add((size_t(c) * size_t(cy) + size_t(b)) * size_t(cx) + size_t(a), p);
                                }
                            }
                        }
                    }
                }
            }
            return acc.finish();
        }

        /// Cell values of an unstructured grid, `width` per cell, as point values.
        template <class T>
        std::vector<T> unstructuredCellsToPoints(const std::vector<T>& values, const std::vector<CellDescriptor>& cells,
            const std::vector<uint32_t>& connectivity, const size_t pointCount, const size_t width)
        {
            CellsToPoints<T> acc(values, width, pointCount);
            for (size_t c = 0; c < cells.size(); ++c) {
                const uint32_t* ids = connectivity.data() + cells[c].offset;
                for (int v = 0; v < cellVertexCount(cells[c].type); ++v) acc.add(c, ids[v]);
            }
            return acc.finish();
        }
    }

    /// What a VTK file held: the grid fields for its dataset type that it had data for.
    struct VtkData
    {
        std::string title;
        std::string dataset;          ///< "STRUCTURED_POINTS", ...
        std::string scalarName, vectorName, tensorName;
        bool scalarsFromCells = false, vectorsFromCells = false, tensorsFromCells = false;   ///< cell arrays averaged to the points

        std::shared_ptr<Volume3D> volume;
        std::shared_ptr<VectorField3D> vectorField;
        std::shared_ptr<TensorField3D> tensorField;   ///< STRUCTURED_POINTS only
        std::shared_ptr<RectilinearScalarField3D> rectilinearScalars;
        std::shared_ptr<RectilinearVectorField3D> rectilinearVectors;
        std::shared_ptr<CurvilinearScalarField3D> curvilinearScalars;
        std::shared_ptr<CurvilinearVectorField3D> curvilinearVectors;
        std::shared_ptr<UnstructuredScalarField3D> unstructuredScalars;
        std::shared_ptr<UnstructuredVectorField3D> unstructuredVectors;
    };

    [[nodiscard]] Result<VtkData> readVtk(const std::string& path);

    /// STRUCTURED_POINTS with point SCALARS `name`; left empty, the volume's quantity (spaces
    /// as '_'), or "scalars" when it has none.
    bool writeVtk(const std::string& path, const Volume3D& v, const bool binary = true,
        const std::string& name = {}, std::string* error = nullptr);

    /// STRUCTURED_POINTS with point VECTORS `name`; left empty, the field's quantity (spaces as
    /// '_'), or "vectors" when it has none.
    bool writeVtk(const std::string& path, const VectorField3D& f, const bool binary = true,
        const std::string& name = {}, std::string* error = nullptr);

    /// STRUCTURED_POINTS with point TENSORS `name` ("tensors" when empty), nine values a point.
    bool writeVtk(const std::string& path, const TensorField3D& t, const bool binary = true,
        const std::string& name = {}, std::string* error = nullptr);

    /// UNSTRUCTURED_GRID (classic CELLS list) with point SCALARS `name`.
    bool writeVtk(const std::string& path, const UnstructuredScalarField3D& g, const bool binary = true,
        const std::string& name = "scalars", std::string* error = nullptr);
}
