// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The file readers and writers: round trips through every writer (ASCII and binary), files
// written by hand for what the writers do not produce (other sample types and byte orders,
// detached data, the 5.1 cell layout, rectilinear and curvilinear grids), and hostile or broken
// files, which must give an error, not a crash or a huge allocation.

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

#include "support/check.h"
#include "viz/io/volumeFiles.h"
#include "viz/io/vtkLegacy.h"

using namespace vis;
using namespace vis::io;
using namespace vis::test;

namespace
{
    std::filesystem::path dir;

    std::string file(const std::string& name) { return (dir / name).string(); }

    void write(const std::string& name, const std::string& text, const std::vector<uint8_t>& bytes = {})
    {
        std::ofstream out(file(name), std::ios::binary);
        out << text;
        out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    }

    Volume3D sampleVolume()
    {
        Volume3D v;
        v.domain = {{-1.0f, 0.5f, 2.0f}, {1.0f, 1.5f, 6.0f}};
        v.resize({5, 3, 4});
        for (size_t i = 0; i < v.data.size(); ++i) v.data[i] = 0.25f * float(i) - 3.0f;
        v.data[7] = -999.0f;
        v.markMissing(-999.0f);
        return v;
    }

    bool sameVolume(const Volume3D& a, const Volume3D& b)
    {
        if (a.dims != b.dims || a.data.size() != b.data.size() || a.hasMissing() != b.hasMissing()) return false;
        for (int k = 0; k < 3; ++k) {
            if (!near(a.domain.min[k], b.domain.min[k], 1e-5f) || !near(a.domain.max[k], b.domain.max[k], 1e-5f)) return false;
        }
        for (size_t i = 0; i < a.data.size(); ++i) {
            if (a.isMissing(i) != b.isMissing(i)) return false;
            if (!a.isMissing(i) && a.data[i] != b.data[i]) return false;
        }
        return true;
    }

    UnstructuredScalarField3D sampleUnstructured()
    {
        UnstructuredScalarField3D g;
        for (int k = 0; k < 2; ++k)
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 3; ++i) {
                    g.positions.push_back({float(i), float(j), float(k)});
                    g.values.push_back(float(i) + 0.5f * float(j) + 0.25f * float(k));
                }
        auto id = [](int i, int j, int k) { return uint32_t((k * 2 + j) * 3 + i); };
        g.cells.push_back({CellType::Hexahedron, 0});
        for (const auto [i, j, k] : {std::array{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}})
            g.connectivity.push_back(id(i, j, k));
        g.cells.push_back({CellType::Tetrahedron, uint32_t(g.connectivity.size())});
        for (const uint32_t v : {id(1, 0, 0), id(2, 0, 0), id(2, 1, 0), id(2, 0, 1)}) g.connectivity.push_back(v);
        g.updateDomain();
        return g;
    }

    std::vector<uint8_t> bigEndian16(const std::vector<uint16_t>& v)
    {
        std::vector<uint8_t> out;
        for (const auto x : v) { out.push_back(uint8_t(x >> 8)); out.push_back(uint8_t(x)); }
        return out;
    }
}

int main()
{
    std::cout << std::unitbuf;
    dir = std::filesystem::temp_directory_path() / ("visutwin-viz-io-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);

    std::cout << "NRRD\n";
    {
        const Volume3D v = sampleVolume();
        std::string error;
        const bool written = writeNrrd(file("v.nrrd"), v, &error);
        const auto back = readNrrd(file("v.nrrd"));
        check(written && back && sameVolume(v, *back.value), "a volume survives a write and a read: dims, box, values, missing samples");
        check(back && back.value->quantity.empty() && back.value->unit.empty(), "one with no quantity or unit reads back with none");
    }
    {
        Volume3D v = sampleVolume();
        v.quantity = "air temperature";
        v.unit = "K";
        const bool written = writeNrrd(file("q.nrrd"), v);
        const auto back = readNrrd(file("q.nrrd"));
        check(written && back && sameVolume(v, *back.value) && back.value->quantity == "air temperature" && back.value->unit == "K",
            "its quantity and unit go through the header's content and sample units");
    }
    {
        write("u16.nrrd", "NRRD0004\n# comment\ntype: unsigned short\ndimension: 3\nsizes: 2 2 1\nencoding: raw\nendian: big\n"
                          "spacings: 0.5 2 1\nspace origin: (1,2,3)\nkey:=value\n\n",
            bigEndian16({1, 2, 300, 65535}));
        const auto r = readNrrd(file("u16.nrrd"));
        check(r && r.value->data == std::vector<float>{1, 2, 300, 65535} && near(r.value->domain.max[0], 1.5f, 1e-6f) &&
                  near(r.value->domain.max[1], 4.0f, 1e-6f),
            "big-endian uint16 with spacings and an origin");
    }
    {
        write("d.nhdr", "NRRD0004\ntype: float\ndimension: 3\nsizes: 2 1 1\nencoding: raw\nendian: little\ndata file: d.raw\nbyte skip: 4\n");
        std::vector<uint8_t> raw(4, 0xAB);
        appendFloat(raw, 1.5f, false);
        appendFloat(raw, -2.5f, false);
        write("d.raw", "", raw);
        const auto r = readNrrd(file("d.nhdr"));
        check(r && r.value->data == std::vector<float>{1.5f, -2.5f}, "a detached data file with a byte skip");
    }
    {
        write("t.nrrd", "NRRD0004\ntype: double\ndimension: 3\nsizes: 3 1 1\nencoding: text\n\n0.5 -1e3\n7\n");
        const auto r = readNrrd(file("t.nrrd"));
        check(r && r.value->data == std::vector<float>{0.5f, -1000.0f, 7.0f}, "text encoding");
    }
    {
        write("gz.nrrd", "NRRD0004\ntype: float\ndimension: 3\nsizes: 1 1 1\nencoding: gzip\nendian: little\n\nxxxx");
        const auto r = readNrrd(file("gz.nrrd"));
        check(!r && r.error.find("zlib") != std::string::npos, "gzip is refused, saying why");
        write("huge.nrrd", "NRRD0004\ntype: float\ndimension: 3\nsizes: 100000 100000 100000\nencoding: raw\nendian: little\n\nxxxx");
        check(!readNrrd(file("huge.nrrd")), "absurd sizes in a tiny file are refused before allocating");
        write("short.nrrd", "NRRD0004\ntype: float\ndimension: 3\nsizes: 4 4 4\nencoding: raw\nendian: little\n\nxxxx");
        const auto s = readNrrd(file("short.nrrd"));
        check(!s && s.error.find("shorter") != std::string::npos, "and so is data shorter than its header says");
        write("rot.nrrd", "NRRD0004\ntype: float\ndimension: 3\nsizes: 1 1 1\nspace directions: (0,1,0) (1,0,0) (0,0,1)\n"
                          "encoding: raw\nendian: little\n\nxxxx");
        check(!readNrrd(file("rot.nrrd")), "rotated space directions are refused (a Volume3D's axes are the world's)");
    }

    std::cout << "\nraw\n";
    {
        write("v.raw", "16-byte header..", bigEndian16({10, 20, 30, 40, 50, 60}));
        RawVolumeLayout layout;
        layout.dims = {3, 2, 1};
        layout.type = SampleType::UInt16;
        layout.bigEndian = true;
        layout.headerBytes = 16;
        const auto r = readRawVolume(file("v.raw"), layout);
        check(r && r.value->data == std::vector<float>{10, 20, 30, 40, 50, 60}, "a described layout: header skipped, byte order swapped");
        layout.dims = {3, 2, 2};
        check(!readRawVolume(file("v.raw"), layout), "a layout larger than the file is refused");
    }

    std::cout << "\nInviwo .dat\n";
    {
        write("b.raw", "", bigEndian16({0, 100, 200, 300, 400, 500, 600, 1000}));
        write("b.dat", "# a comment\nRawfile: b.raw\nResolution: 2 2 2\nFormat: UINT16\nByteOrder: BigEndian\n"
                       "DataRange: 0 1000\nValueRange: 0.0 0.5\nValueUnit: e/Angstrom^3\nValueName: Charge Density\n"
                       "BasisVector1: 4.0 0.0 0.0\nBasisVector2: 0.0 6.0 0.0\nBasisVector3: 0.0 0.0 8.0\n"
                       "Wrapping: Repeat Repeat Repeat\nAxisNames: x y z\nAxisUnits: Angstrom Angstrom nm\n");
        const auto r = readInviwoDat(file("b.dat"));
        check(r && r.value->axisNames == std::array<std::string, 3>{"x", "y", "z"} &&
                  r.value->axisUnits == std::array<std::string, 3>{"Angstrom", "Angstrom", "nm"}, "AxisNames and AxisUnits name the axes");
        check(r && r.value->dims == Vec3i{2, 2, 2} && near(r.value->data[1], 0.05f, 1e-6f) && near(r.value->data[7], 0.5f, 1e-6f),
            "the stored numbers are mapped from the data range onto the value range");
        check(r && r.value->quantity == "Charge Density" && r.value->unit == "e/Angstrom^3", "ValueName and ValueUnit are the quantity and unit");
        check(r && near(r.value->domain.min[0], -2.0f, 1e-6f) && near(r.value->domain.max[1], 3.0f, 1e-6f) &&
                  near(r.value->domain.max[2], 4.0f, 1e-6f), "the box is the basis vectors', centred on the origin");

        write("o.dat", "ObjectFileName: b.raw\nResolution: 2 2 2\nFormat: USHORT\nByteOrder: BigEndian\nSliceThickness: 1 2 3\nOffset: 10 20 30\n"
                       "Axis2Name: depth below surface\nAxis3Unit: km\n");
        const auto o = readInviwoDat(file("o.dat"));
        check(o && o.value->axisNames[1] == "depth below surface" && o.value->axisNames[0].empty() && o.value->axisUnits[2] == "km",
            "an axis named or given a unit alone (Axis2Name, Axis3Unit)");
        check(o && o.value->data[7] == 1000.0f && o.value->quantity.empty(), "with no value range the samples are as stored (older key names read too)");
        check(o && near(o.value->domain.min[0], 10.0f, 1e-6f) && near(o.value->domain.max[0], 12.0f, 1e-6f) &&
                  near(o.value->domain.max[2], 36.0f, 1e-6f), "an offset places the box's corner; spacing times resolution is its size");

        write("big.dat", "Rawfile: b.raw\nResolution: 2 2 3\nFormat: UINT16\n");
        check(!readInviwoDat(file("big.dat")), "a resolution larger than the raw file is refused");
        write("huge.dat", "Rawfile: b.raw\nResolution: 100000 100000 100000\nFormat: UINT8\n");
        check(!readInviwoDat(file("huge.dat")), "an absurd resolution is refused before allocating");
        write("vec.dat", "Rawfile: b.raw\nResolution: 1 1 1\nFormat: Vec3FLOAT32\n");
        check(!readInviwoDat(file("vec.dat")), "several channels are refused");
        write("rot.dat", "Rawfile: b.raw\nResolution: 2 2 2\nFormat: UINT16\nBasisVector1: 1 1 0\nBasisVector2: 0 1 0\nBasisVector3: 0 0 1\n");
        check(!readInviwoDat(file("rot.dat")), "basis vectors off the axes are refused");
        write("other.dat", "", {1, 0, 2, 0, 3});
        check(!readInviwoDat(file("other.dat")) && !readInviwoDat(file("none.dat")), "some other .dat, or none, is refused");
    }

    std::cout << "\nVTK\n";
    for (const bool binary : {false, true}) {
        const std::string mode = binary ? " (binary)" : " (ASCII)";
        const Volume3D v = sampleVolume();
        writeVtk(file("v.vtk"), v, binary, "density");
        const auto r = readVtk(file("v.vtk"));
        check(r && r.value->volume && sameVolume(v, *r.value->volume) && r.value->scalarName == "density",
            "structured points: a volume round trip" + mode);

        VectorField3D f;
        f.domain = {{0, 0, 0}, {2, 1, 1}};
        f.resize({3, 2, 2});
        for (size_t i = 0; i < f.values.size(); ++i) f.values[i] = {float(i), -float(i), 0.5f};
        check(r && r.value->volume && r.value->volume->quantity == "density", "the scalars' name is the volume's quantity" + mode);
        {
            Volume3D named = sampleVolume();
            named.quantity = "wind speed";
            writeVtk(file("n.vtk"), named, binary);
            const auto rn = readVtk(file("n.vtk"));
            check(rn && rn.value->volume && rn.value->scalarName == "wind_speed" && rn.value->volume->quantity == "wind_speed",
                "written with no name, a volume's quantity names its scalars (one token: spaces as '_')" + mode);
            writeVtk(file("u.vtk"), sampleVolume(), binary);
            const auto ru = readVtk(file("u.vtk"));
            check(ru && ru.value->volume && ru.value->scalarName == "scalars" && ru.value->volume->quantity.empty(),
                "and one with none is written as \"scalars\", which reads back as no quantity" + mode);
        }
        writeVtk(file("f.vtk"), f, binary);
        const auto rf = readVtk(file("f.vtk"));
        check(rf && rf.value->vectorField && rf.value->vectorField->values == f.values && rf.value->vectorField->dims == f.dims,
            "structured points: a vector field round trip" + mode);

        const auto g = sampleUnstructured();
        writeVtk(file("g.vtk"), g, binary, "t");
        const auto rg = readVtk(file("g.vtk"));
        const auto& u = rg.value ? rg.value->unstructuredScalars : nullptr;
        check(u && u->positions == g.positions && u->values == g.values && u->connectivity == g.connectivity &&
                  u->cells.size() == 2 && u->cells[1].type == CellType::Tetrahedron,
            "unstructured: hexahedron and tetrahedron round trip" + mode);
    }
    {
        write("rect.vtk", "# vtk DataFile Version 3.0\nrect\nASCII\nDATASET RECTILINEAR_GRID\nDIMENSIONS 2 3 1\n"
                          "X_COORDINATES 2 float\n0 10\nY_COORDINATES 3 float\n0 1 5\nZ_COORDINATES 1 float\n0\n"
                          "POINT_DATA 6\nSCALARS s float\nLOOKUP_TABLE default\n1 2 3 4 5 6\nVECTORS w double\n"
                          "1 0 0 0 1 0 0 0 1 1 1 0 0 1 1 1 0 1\n");
        const auto r = readVtk(file("rect.vtk"));
        const auto& s = r.value ? r.value->rectilinearScalars : nullptr;
        check(s && s->yCoords == std::vector<float>{0, 1, 5} && s->values == std::vector<float>{1, 2, 3, 4, 5, 6} &&
                  r.value->rectilinearVectors && r.value->rectilinearVectors->values[3] == Vec3f{1, 1, 0},
            "a rectilinear grid with scalars and vectors");
    }
    {
        write("curv.vtk", "# vtk DataFile Version 3.0\ncurv\nASCII\nDATASET STRUCTURED_GRID\nDIMENSIONS 2 2 2\nPOINTS 8 float\n"
                          "0 0 0 1 0 0 0 1 0 1 1 0 0 0 1 1 0 1 0.2 1 1 1 1 1\nPOINT_DATA 8\nSCALARS s float 1\nLOOKUP_TABLE t\n"
                          "0 1 2 3 4 5 6 7\n");
        const auto r = readVtk(file("curv.vtk"));
        const auto& c = r.value ? r.value->curvilinearScalars : nullptr;
        check(c && c->dims == Vec3i{2, 2, 2} && c->positions[6] == Vec3f{0.2f, 1, 1} && c->values[7] == 7.0f,
            "a curvilinear grid");
    }
    {
        write("v51.vtk", "# vtk DataFile Version 5.1\nnew cells\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 4 float\n"
                         "0 0 0 1 0 0 0 1 0 0 0 1\nCELLS 2 4\nOFFSETS vtktypeint64\n0 4\nCONNECTIVITY vtktypeint64\n0 1 2 3\n"
                         "CELL_TYPES 1\n10\nPOINT_DATA 4\nSCALARS s float 1\nLOOKUP_TABLE default\n0 1 2 3\n");
        const auto r = readVtk(file("v51.vtk"));
        check(r && r.value->unstructuredScalars && r.value->unstructuredScalars->cells.size() == 1, "the 5.1 OFFSETS / CONNECTIVITY cells");
    }
    {
        write("tri.vtk", "# vtk DataFile Version 3.0\ntri\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 3 float\n0 0 0 1 0 0 0 1 0\n"
                         "CELLS 1 4\n3 0 1 2\nCELL_TYPES 1\n5\nPOINT_DATA 3\nSCALARS s float 1\nLOOKUP_TABLE default\n0 1 2\n");
        const auto r = readVtk(file("tri.vtk"));
        check(!r && r.error.find("cell type 5") != std::string::npos, "a triangle cell is refused, by type");
        write("bad.vtk", "# vtk DataFile Version 3.0\nbad\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS 1000 1000 1000\n"
                         "POINT_DATA 1000000000\nSCALARS s float 1\nLOOKUP_TABLE default\nxxxx");
        check(!readVtk(file("bad.vtk")), "a billion declared values in a tiny file are refused before allocating");
        write("idx.vtk", "# vtk DataFile Version 3.0\nidx\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 4 float\n0 0 0 1 0 0 0 1 0 0 0 1\n"
                         "CELLS 1 5\n4 0 1 2 9\nCELL_TYPES 1\n10\nPOINT_DATA 4\nSCALARS s float 1\nLOOKUP_TABLE default\n0 1 2 3\n");
        const auto ri = readVtk(file("idx.vtk"));
        check(!ri && ri.error.find("point 9") != std::string::npos, "a cell naming a point that is not there is refused");
    }

    std::filesystem::remove_all(dir);
    return finish("file-formats");
}
