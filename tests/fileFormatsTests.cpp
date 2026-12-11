// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// File readers and writers: round trips, hand-written files for what the writers don't produce,
// and broken files that must fail cleanly. The zlib XML fixtures come from support/makeVtkXmlFixtures.py.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>

#include "support/check.h"
#include "support/vtkXmlFixtures.h"
#include "viz/io/volumeFiles.h"
#include "viz/io/vtkLegacy.h"
#include "viz/io/vtkXml.h"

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
        // gzip of eight floats 0, 1.5, ... (made with a file name in its header), and of 4096 floats
        // (i * 7) % 13 at level 9: fixed and dynamic Huffman blocks.
        const std::vector<uint8_t> small = {
            0x1f, 0x8b, 0x08, 0x08, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0x64, 0x61, 0x74, 0x61, 0x2e, 0x72, 0x61, 0x77, 0x00, 0x63,
            0x60, 0x00, 0x81, 0x03, 0xf6, 0x0c, 0x0c, 0x0e, 0x0e, 0x0c, 0x0c, 0x13, 0x80, 0xf8, 0x00, 0x10, 0x7f, 0x00, 0x62, 0x01,
            0x47, 0x06, 0x06, 0x0d, 0x47, 0x00, 0x97, 0xe7, 0x0c, 0xed, 0x20, 0x00, 0x00, 0x00,
        };
        const std::vector<uint8_t> large = {
            0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0xed, 0xcb, 0x41, 0x11, 0x80, 0x30, 0x0c, 0x44, 0xd1, 0x48,
            0x40, 0x02, 0x12, 0x70, 0xd0, 0xe0, 0xac, 0x52, 0x2a, 0x05, 0x29, 0x95, 0xc2, 0xe2, 0x81, 0xe3, 0xcb, 0x4c, 0xe6, 0xef,
            0xe5, 0x55, 0x7d, 0xb7, 0xbb, 0x6a, 0x8e, 0x8c, 0x3b, 0x9f, 0x7d, 0xa4, 0x9d, 0x9e, 0xe9, 0x4c, 0xaf, 0x74, 0xa5, 0x9d,
            0x3e, 0x5d, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30,
            0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3,
            0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3, 0xfc, 0x6a, 0x5e, 0x72, 0xf7, 0x28, 0x31, 0x00, 0x40, 0x00, 0x00,
        };
        const std::string head = "NRRD0004\ntype: float\ndimension: 3\nencoding: gzip\nendian: little\n";
        write("gz.nrrd", head + "sizes: 2 2 2\n\n", small);
        const auto r = readNrrd(file("gz.nrrd"));
        check(r && r.value->data == std::vector<float>{0.0f, 1.5f, 3.0f, 4.5f, 6.0f, 7.5f, 9.0f, 10.5f}, "gzip encoding");
        write("gz16.nrrd", head + "sizes: 16 16 16\n\n", large);
        const auto big = readNrrd(file("gz16.nrrd"));
        bool same = big && big.value->data.size() == 4096;
        for (size_t i = 0; same && i < 4096; ++i) same = big.value->data[i] == static_cast<float>((i * 7) % 13);
        check(same, "and a stream of dynamic Huffman blocks");
        auto bad = small;
        bad[bad.size() - 6] ^= 1u;   // in its CRC-32
        write("gzbad.nrrd", head + "sizes: 2 2 2\n\n", bad);
        const auto refused = readNrrd(file("gzbad.nrrd"));
        check(!refused && refused.error.find("checksum") != std::string::npos, "a stream that fails its checksum is refused");
        write("gzshort.nrrd", head + "sizes: 2 2 4\n\n", small);
        write("gzlong.nrrd", head + "sizes: 2 2 1\n\n", small);
        write("gzcut.nrrd", head + "sizes: 2 2 2\n\n", std::vector<uint8_t>(small.begin(), small.begin() + 30));
        write("gzhuge.nrrd", head + "sizes: 1000 1000 1000\n\n", small);
        check(!readNrrd(file("gzshort.nrrd")) && !readNrrd(file("gzlong.nrrd")) && !readNrrd(file("gzcut.nrrd")),
            "and so is one holding fewer or more samples than the sizes say, or cut off");
        check(!readNrrd(file("gzhuge.nrrd")), "a billion samples from a tiny stream are refused before allocating");
        write("bz.nrrd", "NRRD0004\ntype: float\ndimension: 3\nsizes: 1 1 1\nencoding: bzip2\nendian: little\n\nxxxx");
        check(!readNrrd(file("bz.nrrd")), "bzip2 is refused");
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

        TensorField3D t;
        t.dims = {2, 2, 2};
        t.domain = {{0, 0, 0}, {1, 1, 1}};
        t.values.resize(8);
        for (size_t i = 0; i < 8; ++i) t.values[i] = {1.0f + float(i), 2.0f, 3.0f, 0.5f * float(i), -0.25f, 4.0f};
        writeVtk(file("t.vtk"), t, binary, "stress");
        const auto rt = readVtk(file("t.vtk"));
        check(rt && rt.value->tensorField && rt.value->tensorField->valid() && rt.value->tensorField->values == t.values &&
                  rt.value->tensorName == "stress" && !rt.value->volume,
            "structured points: a tensor field round trip" + mode);

        const auto g = sampleUnstructured();
        writeVtk(file("g.vtk"), g, binary, "t");
        const auto rg = readVtk(file("g.vtk"));
        const auto& u = rg.value ? rg.value->unstructuredScalars : nullptr;
        check(u && u->positions == g.positions && u->values == g.values && u->connectivity == g.connectivity &&
                  u->cells.size() == 2 && u->cells[1].type == CellType::Tetrahedron,
            "unstructured: hexahedron and tetrahedron round trip" + mode);

        // A wedge on a pyramid.
        UnstructuredScalarField3D w;
        w.positions = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0.5f, 0.5f, 1}, {0, 0, -1}, {1, 0, -1}, {0, 1, -1}};
        w.values = {0, 1, 2, 3, 4, 5, 6, 7};
        w.cells = {{CellType::Pyramid, 0}, {CellType::Wedge, 5}};
        w.connectivity = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 3};
        w.updateDomain();
        writeVtk(file("w.vtk"), w, binary, "t");
        const auto rw = readVtk(file("w.vtk"));
        const auto& uw = rw.value ? rw.value->unstructuredScalars : nullptr;
        check(uw && uw->positions == w.positions && uw->values == w.values && uw->connectivity == w.connectivity &&
                  uw->cells.size() == 2 && uw->cells[0].type == CellType::Pyramid && uw->cells[1].type == CellType::Wedge &&
                  uw->cells[1].offset == 5,
            "unstructured: pyramid and wedge round trip" + mode);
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
        write("vox.vtk", "# vtk DataFile Version 3.0\nvoxel and wedge\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 10 float\n"
                         "0 0 0 1 0 0 0 1 0 1 1 0 0 0 1 1 0 1 0 1 1 1 1 1 2 0 0 2 0 1\n"
                         "CELLS 2 16\n8 0 1 2 3 4 5 6 7\n6 1 8 3 5 9 7\nCELL_TYPES 2\n11\n13\n"
                         "POINT_DATA 10\nSCALARS x float 1\nLOOKUP_TABLE default\n0 1 0 1 0 1 0 1 2 2\n");
        const auto rvox = readVtk(file("vox.vtk"));
        const auto& vox = rvox.value ? rvox.value->unstructuredScalars : nullptr;
        check(vox && vox->cells.size() == 2 && vox->cells[0].type == CellType::Hexahedron && vox->cells[1].type == CellType::Wedge &&
                  vox->connectivity == std::vector<uint32_t>{0, 1, 3, 2, 4, 5, 7, 6, 1, 8, 3, 5, 9, 7},
            "a voxel (type 11) is read as a hexahedron, its points reordered; a wedge (13) as it is");
        check(vox && near(vox->sampleAt({0.25f, 0.5f, 0.75f}), 0.25f, 1e-5f) && near(vox->sampleAt({1.5f, 0.2f, 0.5f}), 1.5f, 1e-5f),
            "and both sample the field x they carry");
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

    std::cout << "\nVTK XML\n";
    for (const bool binary : {false, true}) {
        const std::string mode = binary ? " (base64)" : " (ASCII)";
        Volume3D v = sampleVolume();
        v.quantity = "wind speed";
        v.unit = "m/s <gust>";
        writeVti(file("v.vti"), v, binary);
        const auto r = readVtkXml(file("v.vti"));
        check(r && r.value->volume && sameVolume(v, *r.value->volume) && r.value->dataset == "ImageData",
            "image data: a volume round trip, missing samples included" + mode);
        check(r && r.value->volume && r.value->volume->quantity == "wind speed" && r.value->volume->unit == "m/s <gust>" &&
                  r.value->arrays.size() == 1 && r.value->arrays[0].unit == "m/s <gust>",
            "the array's name is the quantity, spaces and all, and its UNITS_LABEL the unit" + mode);

        VectorField3D f;
        f.domain = {{0, 0, 0}, {2, 1, 1}};
        f.resize({3, 2, 2});
        for (size_t i = 0; i < f.values.size(); ++i) f.values[i] = {float(i), -float(i), 0.5f};
        writeVti(file("f.vti"), f, binary);
        const auto rf = readVtkXml(file("f.vti"));
        check(rf && rf.value->vectorField && !rf.value->volume && rf.value->vectorField->values == f.values &&
                  rf.value->vectorField->dims == f.dims && rf.value->vectorField->quantity.empty(),
            "image data: a vector field round trip" + mode);

        RectilinearScalarField3D rs;
        rs.xCoords = {0.0f, 0.5f, 2.0f};
        rs.yCoords = {-1.0f, 1.0f};
        rs.zCoords = {0.0f, 3.0f};
        for (int i = 0; i < 12; ++i) rs.values.push_back(float(i) * 0.25f);
        rs.values[5] = std::numeric_limits<float>::quiet_NaN();
        rs.updateDomain();
        writeVtr(file("rs.vtr"), rs, binary, "depth");
        const auto rr = readVtkXml(file("rs.vtr"));
        const auto& gr = rr.value ? rr.value->rectilinearScalars : nullptr;
        bool sameValues = gr && gr->values.size() == rs.values.size();
        for (size_t i = 0; sameValues && i < rs.values.size(); ++i) {
            sameValues = gr->values[i] == rs.values[i] || (std::isnan(gr->values[i]) && std::isnan(rs.values[i]));
        }
        check(sameValues && gr->xCoords == rs.xCoords && gr->yCoords == rs.yCoords && gr->zCoords == rs.zCoords &&
                  rr.value->scalarName == "depth" && rr.value->dataset == "RectilinearGrid",
            "rectilinear: a scalar grid round trip, a NaN included" + mode);

        RectilinearVectorField3D rv;
        rv.xCoords = rs.xCoords, rv.yCoords = rs.yCoords, rv.zCoords = rs.zCoords;
        for (int i = 0; i < 12; ++i) rv.values.push_back({float(i), 1.0f, -float(i)});
        rv.domain.origin = {500000.0, 6000000.0, 0.0};   // far from zero: written in doubles
        rv.updateDomain();
        writeVtr(file("rv.vtr"), rv, binary);
        const auto rrv = readVtkXml(file("rv.vtr"));
        const auto& gv = rrv.value ? rrv.value->rectilinearVectors : nullptr;
        check(gv && gv->values == rv.values && gv->domain.origin[0] + double(gv->xCoords[1]) == 500000.5 &&
                  gv->domain.origin[1] + double(gv->yCoords[0]) == 5999999.0 && rrv.value->vectorName == "vectors",
            "rectilinear: a vector grid far from zero keeps its place" + mode);

        CurvilinearScalarField3D cs;
        cs.dims = {3, 2, 2};
        for (int k = 0; k < 2; ++k)
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 3; ++i) {
                    cs.positions.push_back({float(i) + 0.25f * float(j), float(j), float(k) + 0.125f * float(i)});
                    cs.values.push_back(float(i + 10 * j + 100 * k));
                }
        cs.updateDomain();
        writeVts(file("cs.vts"), cs, binary, "t");
        const auto rc = readVtkXml(file("cs.vts"));
        const auto& gc = rc.value ? rc.value->curvilinearScalars : nullptr;
        check(gc && gc->dims == cs.dims && gc->positions == cs.positions && gc->values == cs.values && rc.value->dataset == "StructuredGrid",
            "curvilinear: a scalar grid round trip" + mode);

        CurvilinearVectorField3D cv;
        cv.dims = cs.dims;
        cv.positions = cs.positions;
        for (size_t i = 0; i < cs.positions.size(); ++i) cv.values.push_back({float(i), 0.5f, 2.0f});
        cv.updateDomain();
        writeVts(file("cv.vts"), cv, binary, "u");
        const auto rcv = readVtkXml(file("cv.vts"));
        check(rcv && rcv.value->curvilinearVectors && rcv.value->curvilinearVectors->values == cv.values &&
                  rcv.value->curvilinearVectors->positions == cv.positions,
            "curvilinear: a vector grid round trip" + mode);

        const auto us = sampleUnstructured();
        writeVtu(file("us.vtu"), us, binary, "t");
        const auto ru = readVtkXml(file("us.vtu"));
        const auto& gu = ru.value ? ru.value->unstructuredScalars : nullptr;
        check(gu && gu->positions == us.positions && gu->values == us.values && gu->connectivity == us.connectivity &&
                  gu->cells.size() == 2 && gu->cells[0].type == CellType::Hexahedron && gu->cells[1].type == CellType::Tetrahedron &&
                  gu->cells[1].offset == 8,
            "unstructured: hexahedron and tetrahedron round trip" + mode);

        UnstructuredVectorField3D uv;
        uv.positions = us.positions;
        uv.cells = us.cells;
        uv.connectivity = us.connectivity;
        for (size_t i = 0; i < us.positions.size(); ++i) uv.values.push_back({float(i), -1.0f, 0.0f});
        uv.updateDomain();
        writeVtu(file("uv.vtu"), uv, binary);
        const auto ruv = readVtkXml(file("uv.vtu"));
        check(ruv && ruv.value->unstructuredVectors && ruv.value->unstructuredVectors->values == uv.values &&
                  ruv.value->unstructuredVectors->cells.size() == 2,
            "unstructured: a vector grid round trip" + mode);

        std::string why;
        check(!writeVtr(file("bad.vtr"), RectilinearScalarField3D{}, binary, {}, &why) && !why.empty() &&
                  !writeVts(file("bad.vts"), CurvilinearScalarField3D{}, binary) && !writeVtu(file("bad.vtu"), UnstructuredScalarField3D{}, binary),
            "an empty grid is not written" + mode);
    }
    {
        // Appended raw data, big-endian, 32-bit headers; two scalar arrays, a vector array, cell
        // data, a time, and an extent that does not start at 0.
        std::vector<uint8_t> blob;
        auto be = [&](const uint32_t v, const int bytes) { for (int i = bytes - 1; i >= 0; --i) blob.push_back(uint8_t(v >> (8 * i))); };
        be(8 * 2, 4);
        for (int i = 0; i < 8; ++i) be(uint32_t(uint16_t(int16_t(i * 100 - 300))), 2);   // "a", Int16
        const size_t offsetB = blob.size();
        be(8 * 4, 4);
        for (int i = 0; i < 8; ++i) { const float x = float(i) + 0.5f; uint32_t u; std::memcpy(&u, &x, 4); be(u, 4); }   // "b", Float32
        const size_t offsetW = blob.size();
        be(24, 4);
        for (int i = 0; i < 24; ++i) be(uint32_t(i), 1);   // "w", UInt8 x 3
        std::vector<uint8_t> tail(blob);
        const std::string closing = "\n</AppendedData>\n</VTKFile>\n";
        tail.insert(tail.end(), closing.begin(), closing.end());
        write("app.vti",
            "<?xml version=\"1.0\"?>\n<!-- by hand -->\n<VTKFile type=\"ImageData\" version=\"0.1\" byte_order=\"BigEndian\">\n"
            "<ImageData WholeExtent=\"2 3 0 1 0 1\" Origin=\"10 0 0\" Spacing=\"2 1 1\">\n"
            "<FieldData><DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"ascii\">1.25</DataArray></FieldData>\n"
            "<Piece Extent=\"2 3 0 1 0 1\">\n<PointData Scalars=\"b\">\n"
            "<DataArray type=\"Int16\" Name=\"a\" format=\"appended\" offset=\"0\"/>\n"
            "<DataArray type=\"Float32\" Name=\"b\" format=\"appended\" offset=\"" + std::to_string(offsetB) + "\">\n"
            "<InformationKey name=\"UNITS_LABEL\" location=\"vtkDataArray\">K</InformationKey></DataArray>\n"
            "<DataArray type='UInt8' Name='w' NumberOfComponents='3' format='appended' offset='" + std::to_string(offsetW) + "'/>\n"
            "</PointData>\n<CellData><DataArray type=\"Float32\" Name=\"c\" format=\"ascii\">7</DataArray></CellData>\n"
            "</Piece>\n</ImageData>\n<AppendedData encoding=\"raw\">\n_", tail);
        const auto r = readVtkXml(file("app.vti"));
        check(r && r.value->volume && r.value->scalarName == "b" && r.value->volume->data[3] == 3.5f && r.value->volume->unit == "K",
            "appended raw, big-endian: the active scalar array is the one read");
        check(r && r.value->volume && near(r.value->volume->domain.min[0], 14.0f, 1e-6f) && near(r.value->volume->domain.max[0], 16.0f, 1e-6f),
            "an extent that starts at 2 places the box 2 spacings from the origin");
        check(r && r.value->vectorField && r.value->vectorField->values[7] == Vec3f{21, 22, 23}, "its vector array beside it");
        check(r && r.value->time && *r.value->time == 1.25, "the field data's TimeValue is the file's time");
        check(r && r.value->arrays.size() == 4 && r.value->arrays[2].components == 3 && r.value->arrays[1].unit == "K" &&
                  r.value->arrays[3].name == "c" && !r.value->arrays[3].pointData,
            "every array is listed, the cell array as cell data");
        const auto ra = readVtkXml(file("app.vti"), {.scalars = "a"});
        check(ra && ra.value->volume && ra.value->volume->data[0] == -300.0f && ra.value->volume->data[7] == 400.0f,
            "an array asked for by name is the one read");
        const auto rn = readVtkXml(file("app.vti"), {.scalars = "nope"});
        check(!rn && rn.error.find("a, b, w") != std::string::npos, "one that is not there is refused, listing those that are");
    }
    {
        auto pattern = [](const size_t i) { return float((i * 7) % 50) * 0.5f - 3.0f; };
        auto holdsPattern = [&](const Result<VtkXmlData>& r) {
            if (!r || !r.value->volume || r.value->volume->data.size() != 4096) return false;
            for (size_t i = 0; i < 4096; ++i) if (r.value->volume->data[i] != pattern(i)) return false;
            return true;
        };
        write("zi.vti", "", fixtures::zInline);
        const auto ri = readVtkXml(file("zi.vti"));
        check(holdsPattern(ri), "zlib, inline base64: four blocks of dynamic Huffman codes, the last one partial");
        write("zb.vti", "", fixtures::zAppendedBase64);
        check(holdsPattern(readVtkXml(file("zb.vti"), {.scalars = "p"})), "zlib, appended base64: the second array, at its offset");
        const auto rm = readVtkXml(file("zb.vti"));
        check(rm && rm.value->volume && rm.value->scalarName == "mask" && rm.value->volume->data[300] == float(300 % 251),
            "and the first, uint8 in fixed Huffman codes");
        write("zr.vti", "", fixtures::zAppendedRaw);
        const auto rr = readVtkXml(file("zr.vti"));
        check(rr && rr.value->volume && rr.value->volume->data[5] == 7.5f && rr.value->vectorField &&
                  rr.value->vectorField->values[3] == Vec3f{3, -3, 6} && near(rr.value->volume->domain.max[2], 5.0f, 1e-6f),
            "zlib, appended raw, big-endian with 64-bit headers: float64 scalars and stored int16 vectors");

        // Damage: a flipped byte in the compressed stream, and a file cut short.
        std::vector<uint8_t> bad = fixtures::zAppendedRaw;
        const std::string marker = "\n_";
        const auto at = std::search(bad.begin(), bad.end(), marker.begin(), marker.end());
        bad[size_t(at - bad.begin()) + 2 + 4 * 8 + 6] ^= 0x55;   // inside the first block's zlib stream
        write("zx.vti", "", bad);
        const auto rx = readVtkXml(file("zx.vti"));
        check(!rx && rx.error.find("zlib") != std::string::npos, "a damaged zlib block is refused, saying so");
        std::vector<uint8_t> cut(fixtures::zInline.begin(), fixtures::zInline.begin() + 700);
        const std::string rest = "\n</DataArray>\n</PointData>\n</Piece>\n</ImageData>\n</VTKFile>\n";
        cut.insert(cut.end(), rest.begin(), rest.end());
        write("zc.vti", "", cut);
        check(!readVtkXml(file("zc.vti")), "and so is one whose base64 ends early");
    }
    {
        write("rect.vtr", "<VTKFile type=\"RectilinearGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
                          "<RectilinearGrid WholeExtent=\"0 1 0 2 0 0\"><Piece Extent=\"0 1 0 2 0 0\">\n"
                          "<PointData><DataArray type=\"Float32\" Name=\"s\" format=\"ascii\">1 2 3 4 5 6</DataArray>\n"
                          "<DataArray type=\"Float64\" Name=\"w\" NumberOfComponents=\"3\" format=\"ascii\">\n"
                          "1 0 0 0 1 0 0 0 1 1 1 0 0 1 1 1 0 1</DataArray></PointData>\n"
                          "<Coordinates><DataArray type=\"Float32\" Name=\"x\" format=\"ascii\">0 10</DataArray>\n"
                          "<DataArray type=\"Float32\" Name=\"y\" format=\"ascii\">0 1 5</DataArray>\n"
                          "<DataArray type=\"Float32\" Name=\"z\" format=\"ascii\">0</DataArray></Coordinates>\n"
                          "</Piece></RectilinearGrid></VTKFile>\n");
        const auto r = readVtkXml(file("rect.vtr"));
        const auto& s = r.value ? r.value->rectilinearScalars : nullptr;
        check(s && s->yCoords == std::vector<float>{0, 1, 5} && s->values == std::vector<float>{1, 2, 3, 4, 5, 6} &&
                  r.value->rectilinearVectors && r.value->rectilinearVectors->values[3] == Vec3f{1, 1, 0},
            "a rectilinear grid with scalars and vectors");

        write("curv.vts", "<VTKFile type=\"StructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
                          "<StructuredGrid WholeExtent=\"0 1 0 1 0 1\"><Piece Extent=\"0 1 0 1 0 1\">\n"
                          "<PointData Scalars=\"s\"><DataArray type=\"Int32\" Name=\"s\" format=\"ascii\">0 1 2 3 4 5 6 7</DataArray></PointData>\n"
                          "<Points><DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n"
                          "0 0 0 1 0 0 0 1 0 1 1 0 0 0 1 1 0 1 0.2 1 1 1 1 1</DataArray></Points>\n"
                          "</Piece></StructuredGrid></VTKFile>\n");
        const auto rc = readVtkXml(file("curv.vts"));
        const auto& c = rc.value ? rc.value->curvilinearScalars : nullptr;
        check(c && c->valid() && c->dims == Vec3i{2, 2, 2} && c->positions[6] == Vec3f{0.2f, 1, 1} && c->values[7] == 7.0f,
            "a curvilinear grid");

        auto vtu = [](const std::string& connectivity, const std::string& offsets, const std::string& types, const int cells) {
            return "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
                   "<UnstructuredGrid><Piece NumberOfPoints=\"5\" NumberOfCells=\"" + std::to_string(cells) + "\">\n"
                   "<PointData><DataArray type=\"Float32\" Name=\"t\" format=\"ascii\">0 1 2 3 4</DataArray></PointData>\n"
                   "<Points><DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n"
                   "0 0 0 1 0 0 0 1 0 0 0 1 1 1 1</DataArray></Points>\n"
                   "<Cells><DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">" + connectivity + "</DataArray>\n"
                   "<DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">" + offsets + "</DataArray>\n"
                   "<DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">" + types + "</DataArray></Cells>\n"
                   "</Piece></UnstructuredGrid></VTKFile>\n";
        };
        write("u.vtu", vtu("0 1 2 3 1 2 3 4", "4 8", "10 10", 2));
        const auto ru = readVtkXml(file("u.vtu"));
        const auto& u = ru.value ? ru.value->unstructuredScalars : nullptr;
        check(u && u->valid() && u->cells.size() == 2 && u->cells[1].offset == 4 && u->connectivity[7] == 4 && u->values[4] == 4.0f,
            "an unstructured grid: two tetrahedra, their offsets being where each one ends");
        write("p.vtu", vtu("0 1 2 3 4 0 1 2 3", "5 9", "14 10", 2));
        const auto rp = readVtkXml(file("p.vtu"));
        const auto& up = rp.value ? rp.value->unstructuredScalars : nullptr;
        check(up && up->cells.size() == 2 && up->cells[0].type == CellType::Pyramid && up->cells[1].type == CellType::Tetrahedron &&
                  up->cells[1].offset == 5,
            "a pyramid (type 14) beside a tetrahedron");
        write("badp.vtu", vtu("0 1 2 3", "4", "14", 1));
        check(!readVtkXml(file("badp.vtu")), "a pyramid of four points is refused");
        write("tri.vtu", vtu("0 1 2", "3", "5", 1));
        const auto rt = readVtkXml(file("tri.vtu"));
        check(!rt && rt.error.find("cell type 5") != std::string::npos, "a triangle cell is refused, by type");
        write("idx.vtu", vtu("0 1 2 9", "4", "10", 1));
        const auto ri = readVtkXml(file("idx.vtu"));
        check(!ri && ri.error.find("point 9") != std::string::npos, "a cell naming a point that is not there is refused");
        write("off.vtu", vtu("0 1 2 3", "4 2", "10 10", 2));
        check(!readVtkXml(file("off.vtu")), "and so are offsets that run backwards");
    }
    {
        write("series.pvd", "<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\">\n<Collection>\n"
                            "<DataSet timestep=\"0\" group=\"\" part=\"0\" file=\"steps/a.vti\"/>\n"
                            "<DataSet timestep=\"0.5\" group=\"\" part=\"0\" file=\"steps/b.vti\"/>\n</Collection>\n</VTKFile>\n");
        const auto r = readPvd(file("series.pvd"));
        check(r && r.value->steps.size() == 2 && r.value->steps[1].time == 0.5 &&
                  std::filesystem::path(r.value->steps[1].file) == dir / "steps" / "b.vti",
            "a .pvd collection: each step's time and its file, beside the .pvd");
        const auto rv = readVtkXml(file("series.pvd"));
        check(!rv && rv.error.find("readPvd") != std::string::npos && !readPvd(file("u.vtu")),
            "a collection is not a grid, nor a grid a collection");
    }
    {
        auto image = [](const std::string& attributes, const std::string& extent, const std::string& array) {
            return "<VTKFile type=\"ImageData\" " + attributes + ">\n<ImageData WholeExtent=\"" + extent + "\">\n<Piece Extent=\"" + extent +
                   "\">\n<PointData>" + array + "</PointData>\n</Piece>\n</ImageData>\n</VTKFile>\n";
        };
        const std::string one = "<DataArray type=\"Float32\" Name=\"s\" format=\"ascii\">1</DataArray>";
        write("ok.vti", image("version=\"0.1\"", "0 0 0 0 0 0", one));
        check(bool(readVtkXml(file("ok.vti"))), "the smallest image: one sample");
        write("huge.vti", image("version=\"0.1\"", "0 999 0 999 0 999", "<DataArray type=\"Float32\" Name=\"s\" format=\"binary\">AAAA</DataArray>"));
        check(!readVtkXml(file("huge.vti")), "a billion declared values in a tiny file are refused before allocating");
        write("blocks.vti", image("version=\"0.1\" compressor=\"vtkZLibDataCompressor\"", "0 99 0 99 0 99",
                                  "<DataArray type=\"Float32\" Name=\"s\" format=\"binary\">QEIPAAQAAAAAAAAA</DataArray>"));
        const auto rb = readVtkXml(file("blocks.vti"));
        check(!rb, "a million declared blocks in a tiny file are refused too");
        write("lz4.vti", image("version=\"0.1\" compressor=\"vtkLZ4DataCompressor\"", "0 0 0 0 0 0", one));
        const auto rl = readVtkXml(file("lz4.vti"));
        check(!rl && rl.error.find("vtkLZ4DataCompressor") != std::string::npos, "LZ4 compression is refused, by name");
        write("short.vti", image("version=\"0.1\"", "0 1 0 0 0 0", one));
        check(!readVtkXml(file("short.vti")), "an ASCII array with too few numbers is refused");
        write("size.vti", image("version=\"0.1\"", "0 1 0 0 0 0", "<DataArray type=\"Float32\" Name=\"s\" format=\"binary\">BAAAAAAAgD8=</DataArray>"));
        const auto rs = readVtkXml(file("size.vti"));
        check(!rs && rs.error.find("4 bytes") != std::string::npos, "a binary array holding fewer bytes than its points need is refused");
        write("par.pvti", "<VTKFile type=\"PImageData\" version=\"0.1\"><PImageData WholeExtent=\"0 0 0 0 0 0\"/></VTKFile>");
        const auto rp = readVtkXml(file("par.pvti"));
        check(!rp && rp.error.find("parallel") != std::string::npos, "a parallel file is refused, saying to open a piece");
        std::string deep = "<VTKFile type=\"ImageData\">";
        for (int i = 0; i < 100000; ++i) deep += "<a>";
        write("deep.vti", deep);
        check(!readVtkXml(file("deep.vti")), "elements nested a hundred thousand deep are refused");
        write("open.vti", "<VTKFile type=\"ImageData\"><ImageData WholeExtent=\"0 0 0 0 0 0\"><Piece>");
        write("junk.vti", "\x01\x02<<<>>>&&&\"");
        write("legacy.vti", "# vtk DataFile Version 3.0\n");
        check(!readVtkXml(file("open.vti")) && !readVtkXml(file("junk.vti")) && !readVtkXml(file("legacy.vti")) && !readVtkXml(file("none.vti")),
            "unclosed elements, junk, a legacy file and no file at all are refused");
    }

    std::cout << "\nCell data\n";
    {
        // 3 x 2 x 1 points, 2 x 1 x 1 cells: the middle column is shared by both.
        write("cells.vti", "<VTKFile type=\"ImageData\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
                           "<ImageData WholeExtent=\"0 2 0 1 0 0\" Origin=\"0 0 0\" Spacing=\"1 1 1\"><Piece Extent=\"0 2 0 1 0 0\">\n"
                           "<CellData><DataArray type=\"Float32\" Name=\"c\" format=\"ascii\">1 3</DataArray></CellData>\n"
                           "</Piece></ImageData></VTKFile>\n");
        const auto r = readVtkXml(file("cells.vti"));
        check(r && r.value->volume && r.value->scalarsFromCells && r.value->scalarName == "c" &&
                  r.value->volume->data == std::vector<float>{1, 2, 3, 1, 2, 3},
            "image data with only a cell array: each point the mean of the cells around it");

        const auto rc = readVtkXml(file("app.vti"), {.scalars = "c"});
        check(rc && rc.value->volume && rc.value->scalarsFromCells && rc.value->volume->data == std::vector<float>(8, 7.0f),
            "a cell array asked for by name, beside point arrays");
        const auto rp = readVtkXml(file("app.vti"));
        check(rp && !rp.value->scalarsFromCells && rp.value->scalarName == "b", "point arrays come before cell arrays");

        // Two tetrahedra sharing points 1, 2, 3; point scalars, and cell scalars and vectors.
        write("cells.vtu", "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\">\n"
                           "<UnstructuredGrid><Piece NumberOfPoints=\"5\" NumberOfCells=\"2\">\n"
                           "<PointData><DataArray type=\"Float32\" Name=\"t\" format=\"ascii\">0 1 2 3 4</DataArray></PointData>\n"
                           "<CellData><DataArray type=\"Float64\" Name=\"k\" format=\"ascii\">2 4</DataArray>\n"
                           "<DataArray type=\"Float32\" Name=\"v\" NumberOfComponents=\"3\" format=\"ascii\">1 0 0 3 0 0</DataArray></CellData>\n"
                           "<Points><DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n"
                           "0 0 0 1 0 0 0 1 0 0 0 1 1 1 1</DataArray></Points>\n"
                           "<Cells><DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">0 1 2 3 1 2 3 4</DataArray>\n"
                           "<DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">4 8</DataArray>\n"
                           "<DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">10 10</DataArray></Cells>\n"
                           "</Piece></UnstructuredGrid></VTKFile>\n");
        const auto ru = readVtkXml(file("cells.vtu"), {.scalars = "k"});
        const auto& us = ru.value ? ru.value->unstructuredScalars : nullptr;
        check(us && us->values == std::vector<float>{2, 3, 3, 3, 4}, "an unstructured grid's cell scalars, by name");
        const auto& uv = ru.value ? ru.value->unstructuredVectors : nullptr;
        check(uv && ru.value->vectorsFromCells && uv->values[0] == Vec3f{1, 0, 0} && uv->values[2] == Vec3f{2, 0, 0} &&
                  uv->values[4] == Vec3f{3, 0, 0},
            "and its cell vectors, taken with no point vectors there");
        const auto rw = readVtkXml(file("cells.vtu"), {.vectors = "k"});
        check(!rw && rw.error.find("t, k, v") != std::string::npos, "a cell array of the wrong width is refused, listing every array");
    }
    {
        write("cells.vtk", "# vtk DataFile Version 3.0\ncells\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS 3 2 1\n"
                           "ORIGIN 0 0 0\nSPACING 1 1 1\nCELL_DATA 2\nSCALARS c float 1\nLOOKUP_TABLE default\n1 3\n");
        const auto r = readVtk(file("cells.vtk"));
        check(r && r.value->volume && r.value->scalarsFromCells && r.value->volume->data == std::vector<float>{1, 2, 3, 1, 2, 3},
            "legacy: structured points with only CELL_DATA");
        write("both.vtk", "# vtk DataFile Version 3.0\nboth\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS 3 2 1\n"
                          "ORIGIN 0 0 0\nSPACING 1 1 1\nCELL_DATA 2\nSCALARS c float 1\nLOOKUP_TABLE default\n1 3\n"
                          "NORMALS n float\n0 0 1 0 0 1\nPOINT_DATA 6\nSCALARS p float 1\nLOOKUP_TABLE default\n0 1 2 3 4 5\n");
        const auto rb = readVtk(file("both.vtk"));
        check(rb && rb.value->volume && rb.value->scalarName == "c", "cell data ends where an array it does not read starts");
        write("both2.vtk", "# vtk DataFile Version 3.0\nboth\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS 3 2 1\n"
                           "ORIGIN 0 0 0\nSPACING 1 1 1\nCELL_DATA 2\nSCALARS c float 1\nLOOKUP_TABLE default\n1 3\n"
                           "POINT_DATA 6\nSCALARS p float 1\nLOOKUP_TABLE default\n0 1 2 3 4 5\n");
        const auto r2 = readVtk(file("both2.vtk"));
        check(r2 && r2.value->volume && !r2.value->scalarsFromCells && r2.value->volume->data[5] == 5.0f,
            "point data after cell data is read, and comes first");
        write("ucells.vtk", "# vtk DataFile Version 5.1\nucells\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 5 float\n"
                            "0 0 0 1 0 0 0 1 0 0 0 1 1 1 1\nCELLS 3 8\nOFFSETS vtktypeint64\n0 4 8\nCONNECTIVITY vtktypeint64\n"
                            "0 1 2 3 1 2 3 4\nCELL_TYPES 2\n10\n10\nCELL_DATA 2\nVECTORS v float\n1 0 0 3 0 0\n");
        const auto ru = readVtk(file("ucells.vtk"));
        const auto& uv = ru.value ? ru.value->unstructuredVectors : nullptr;
        check(uv && ru.value->vectorsFromCells && uv->values[0] == Vec3f{1, 0, 0} && uv->values[1] == Vec3f{2, 0, 0},
            "legacy: an unstructured grid's cell vectors");
        write("bad-cells.vtk", "# vtk DataFile Version 3.0\nbad\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS 3 2 1\n"
                               "ORIGIN 0 0 0\nSPACING 1 1 1\nCELL_DATA 3\nSCALARS c float 1\nLOOKUP_TABLE default\n1 2 3\n");
        const auto rx = readVtk(file("bad-cells.vtk"));
        check(!rx && rx.error.find("cell data") != std::string::npos, "CELL_DATA of the wrong count is refused");

        const std::string head = "# vtk DataFile Version 5.1\ntensors\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 1 1\n"
                                 "ORIGIN 0 0 0\nSPACING 1 1 1\n";
        write("t9.vtk", head + "POINT_DATA 2\nTENSORS s float\n1 2 3\n4 5 6\n7 8 9\n\n1 0 0\n0 1 0\n0 0 1\n");
        const auto t9 = readVtk(file("t9.vtk"));
        check(t9 && t9.value->tensorField && t9.value->tensorField->values[0] == Vec6f{1, 5, 9, 3, 5, 7} &&
                  t9.value->tensorField->values[1] == Vec6f{1, 1, 1, 0, 0, 0},
            "legacy: TENSORS are read as their symmetric part");
        write("t6.vtk", head + "POINT_DATA 2\nTENSORS6 s float\n1 2 3 4 5 6\n0 0 0 0 0 0\n");
        const auto t6 = readVtk(file("t6.vtk"));
        check(t6 && t6.value->tensorField && t6.value->tensorField->values[0] == Vec6f{1, 2, 3, 4, 6, 5},
            "legacy: TENSORS6 (XX YY ZZ XY YZ XZ) are reordered");
        write("tshort.vtk", head + "POINT_DATA 2\nTENSORS s float\n1 2 3 4 5 6 7 8 9\n");
        check(!readVtk(file("tshort.vtk")), "legacy: TENSORS cut short are refused");
        write("tboth.vtk", head + "POINT_DATA 2\nSCALARS a float 1\nLOOKUP_TABLE default\n1 2\nTENSORS6 s float\n1 2 3 4 5 6\n0 0 0 0 0 0\n");
        const auto tb = readVtk(file("tboth.vtk"));
        check(tb && tb.value->volume && tb.value->tensorField, "legacy: tensors beside scalars are both read");
    }
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const auto p = detail_vtk::structuredCellsToPoints(std::vector<float>{1, nan}, Vec3i{3, 1, 1}, 1);
        check(p.size() == 3 && p[0] == 1.0f && p[1] == 1.0f && std::isnan(p[2]), "a NaN cell is skipped; a point with no other is NaN");
    }

    std::filesystem::remove_all(dir);
    return finish("file-formats");
}
