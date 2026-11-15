// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// VTK's XML files (the serial ones ParaView and most solvers write) to viz's grid types:
//
//   .vti  ImageData          Volume3D (scalars) / VectorField3D (vectors)
//   .vtr  RectilinearGrid    RectilinearScalarField3D / RectilinearVectorField3D
//   .vts  StructuredGrid     CurvilinearScalarField3D / CurvilinearVectorField3D
//   .vtu  UnstructuredGrid   UnstructuredScalarField3D / UnstructuredVectorField3D (tetrahedra,
//                            type 10, hexahedra, 12, wedges, 13, pyramids, 14, and voxels, 11,
//                            as hexahedra)
//   .pvd  Collection         the time steps of a series: a time and a file each (readPvd)
//
// Every way the format stores an array is read: ascii, binary (base64 in the element) and
// appended (raw or base64), with 32- or 64-bit block headers, either byte order, any integer or
// float type, uncompressed or zlib-compressed (the inflater is below: viz's readers need nothing
// but the standard library). LZ4 and LZMA compression are refused, saying so.
//
// A file may hold many point arrays. readVtkXml() lists them all (VtkXmlData::arrays, with the
// cell arrays, which are listed but not read) and reads one scalar array and one vector array:
// the ones the caller names, else the ones the file marks active (PointData's Scalars / Vectors),
// else the first of each. An array's UNITS_LABEL information key is its unit, and the field data's
// TimeValue the file's time.
//
// Written: Volume3D and VectorField3D as .vti (writeVti), base64 or ascii, little-endian, with
// the quantity as the array's name and the unit as its UNITS_LABEL.
//
// Not read: several pieces in one file, the parallel formats (.pvti, .pvtu, ...), PolyData,
// multi-block files, cell data, and an ImageData whose Direction is not the identity.
//
// A file is untrusted input (see ioCommon.h): the XML's depth is bounded, every declared size is
// checked against the bytes that are there before anything is allocated, and a compressed block
// is inflated into a buffer of exactly the size the array needs, never more.
//
#pragma once

#include <string>
#include <vector>

#include "ioCommon.h"
#include "vtkLegacy.h"

namespace vis::io
{
    /// An array a VTK XML file holds.
    struct VtkArrayInfo
    {
        std::string name;
        int components = 1;
        bool pointData = true;   ///< false: cell data, which is listed but not read
        std::string unit;        ///< its UNITS_LABEL, when it has one
    };

    /// What a VTK XML file held. `dataset` is the file's type ("ImageData", ...), and
    /// scalarName / vectorName the arrays that were read.
    struct VtkXmlData : VtkData
    {
        std::vector<VtkArrayInfo> arrays;   ///< every point and cell array, in file order
        std::string scalarUnit, vectorUnit;
        std::optional<double> time;         ///< the field data's TimeValue
    };

    /// Which point arrays to read, by name; empty: the file's active one, else its first.
    struct VtkXmlSelection
    {
        std::string scalars;   ///< a one-component array
        std::string vectors;   ///< a three-component array
    };

    /// One step of a .pvd series.
    struct PvdStep
    {
        double time = 0.0;
        std::string file;    ///< beside the .pvd when the collection gives a relative path
        std::string group, part;
    };

    struct PvdSeries
    {
        std::vector<PvdStep> steps;   ///< in file order
    };

    /// Reads a .vti, .vtr, .vts or .vtu file: its grid with one scalar and one vector point array
    /// (see VtkXmlSelection), and the list of every array it holds.
    [[nodiscard]] Result<VtkXmlData> readVtkXml(const std::string& path, const VtkXmlSelection& select = {});

    /// Reads a .pvd collection: the files of a time series and their times. A relative file name
    /// is resolved against the .pvd's folder; the files themselves are not opened.
    [[nodiscard]] Result<PvdSeries> readPvd(const std::string& path);

    /// A .vti of point scalars `name`; left empty, the volume's quantity, or "scalars" when it
    /// has none. Missing samples are written as NaN, and the volume's unit as UNITS_LABEL.
    bool writeVti(const std::string& path, const Volume3D& v, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr);

    /// A .vti of point vectors `name`; left empty, the field's quantity, or "vectors" when it has
    /// none.
    bool writeVti(const std::string& path, const VectorField3D& f, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr);
}
