// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// Reader/writer for VTK serial XML files: .vti, .vtr, .vts, .vtu (tets, hexes, wedges, pyramids,
// voxels) and .pvd series. Handles ascii, binary and appended arrays, either byte order, and zlib
// (built-in inflater); LZ4/LZMA, multi-piece, parallel and PolyData are not read. Cell arrays are
// averaged to the points.
// Input is untrusted (see ioCommon.h): every declared size is checked before allocation.
//
#pragma once

#include <string>
#include <vector>

#include "ioCommon.h"
#include "vtkLegacy.h"

namespace vis::io
{
    struct VtkArrayInfo
    {
        std::string name;
        int components = 1;
        bool pointData = true;   ///< false: cell data, averaged to the points when read
        std::string unit;        ///< UNITS_LABEL
    };

    /// `dataset` is the file's type ("ImageData", ...); scalarName / vectorName are the arrays read.
    struct VtkXmlData : VtkData
    {
        std::vector<VtkArrayInfo> arrays;   ///< every point and cell array, in file order
        std::string scalarUnit, vectorUnit;
        std::optional<double> time;         ///< field data's TimeValue
    };

    /// Arrays to read by name, point arrays before cell arrays; empty picks the active point array,
    /// else the first, else the same among the cell arrays.
    struct VtkXmlSelection
    {
        std::string scalars;   ///< one-component
        std::string vectors;   ///< three-component
    };

    struct PvdStep
    {
        double time = 0.0;
        std::string file;    ///< resolved against the .pvd's folder if relative
        std::string group, part;
    };

    struct PvdSeries
    {
        std::vector<PvdStep> steps;
    };

    /// Reads one scalar and one vector array (see VtkXmlSelection) plus the list of all arrays.
    [[nodiscard]] Result<VtkXmlData> readVtkXml(const std::string& path, const VtkXmlSelection& select = {});

    /// Lists the files and times of a series; the files themselves are not opened.
    [[nodiscard]] Result<PvdSeries> readPvd(const std::string& path);

    /// Array name defaults to the volume's quantity, else "scalars". Missing samples are written as NaN.
    bool writeVti(const std::string& path, const Volume3D& v, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr);

    /// Array name defaults to the field's quantity, else "vectors".
    bool writeVti(const std::string& path, const VectorField3D& f, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr);

    /// RectilinearGrid (.vtr), StructuredGrid (.vts) and UnstructuredGrid (.vtu) files of one point
    /// array, named "scalars" or "vectors" when `name` is empty. A grid far from zero has its
    /// coordinates written in doubles; a scalar NaN is a missing sample.
    bool writeVtr(const std::string& path, const RectilinearScalarField3D& g, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr);
    bool writeVtr(const std::string& path, const RectilinearVectorField3D& g, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr);
    bool writeVts(const std::string& path, const CurvilinearScalarField3D& g, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr);
    bool writeVts(const std::string& path, const CurvilinearVectorField3D& g, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr);
    bool writeVtu(const std::string& path, const UnstructuredScalarField3D& g, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr);
    bool writeVtu(const std::string& path, const UnstructuredVectorField3D& g, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr);
}
