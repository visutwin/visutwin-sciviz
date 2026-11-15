// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Legacy VTK files (.vtk, "# vtk DataFile Version 2.0 - 5.1"), ASCII or BINARY (big-endian), to
// and from viz's grid types:
//
//   STRUCTURED_POINTS   Volume3D (scalars) / VectorField3D (vectors)
//   RECTILINEAR_GRID    RectilinearScalarField3D / RectilinearVectorField3D
//   STRUCTURED_GRID     CurvilinearScalarField3D / CurvilinearVectorField3D
//   UNSTRUCTURED_GRID   UnstructuredScalarField3D / UnstructuredVectorField3D (tetrahedra, type
//                       10, hexahedra, 12, wedges, 13, and pyramids, 14, in VTK's corner order,
//                       which is viz's, and voxels, 11, as hexahedra; the
//                       classic CELLS list and the 5.1 OFFSETS / CONNECTIVITY form)
//
// The first SCALARS (one component) and the first VECTORS of the POINT_DATA are read; either
// may be missing. Written: Volume3D, VectorField3D and the unstructured scalar field, with
// missing samples as NaN. A Volume3D's or VectorField3D's quantity is its array's name, both ways
// (the format has nowhere to put a unit).
//
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "ioCommon.h"
#include "../types/curvilinearGrid3d.h"
#include "../types/rectilinearGrid3d.h"
#include "../types/unstructuredGrid3d.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace vis::io
{
    namespace detail_vtk
    {
        // What the XML reader and writer (vtkXml.cpp) share with these.

        /// A field's quantity from its array name: the name as the file has it, or nothing for
        /// the placeholders the writers here give an unnamed field, which say nothing about it.
        std::string quantityOf(const std::string& name);

        /// The array name a field is written under: `name` when given, else its quantity as one
        /// token, else `fallback`.
        std::string arrayName(const std::string& name, std::string quantity, const char* fallback);

        /// A volume's samples, the missing ones as NaN.
        std::vector<float> withNaN(const Volume3D& v);
    }

    /// What a VTK file held: the grid fields for its dataset type that it had data for.
    struct VtkData
    {
        std::string title;
        std::string dataset;          ///< "STRUCTURED_POINTS", ...
        std::string scalarName, vectorName;

        std::shared_ptr<Volume3D> volume;
        std::shared_ptr<VectorField3D> vectorField;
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

    /// UNSTRUCTURED_GRID (classic CELLS list) with point SCALARS `name`.
    bool writeVtk(const std::string& path, const UnstructuredScalarField3D& g, const bool binary = true,
        const std::string& name = "scalars", std::string* error = nullptr);
}
