// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Hostile and malformed files: every reader must refuse them cleanly, before allocating what a
// header merely claims. The loaders that log through spdlog are tested where it is on the include path.

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "support/check.h"
#include "viz/io/volumeFiles.h"
#include "viz/io/vtkLegacy.h"
#include "viz/io/vtkXml.h"

#if __has_include(<spdlog/spdlog.h>)
#define VIZ_TEST_LOADERS 1
#include <spdlog/spdlog.h>
#include "viz/loaders/ddsDecompressor.h"
#include "viz/loaders/demLoader.h"
#include "viz/loaders/flywireFieldLoader.h"
// Engine-library sources, compiled in here so the test needs no engine.
#include "viz/loaders/isabelDataLoader.cpp"
#include "viz/loaders/pvmLoader.cpp"
#endif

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

    bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

    std::vector<uint8_t> floats(const std::vector<float>& v, const bool bigEndian = false)
    {
        std::vector<uint8_t> out;
        for (const float x : v) appendFloat(out, x, bigEndian);
        return out;
    }

    void appendUInt(std::vector<uint8_t>& out, const uint64_t v, const int bytes)
    {
        for (int i = 0; i < bytes; ++i) out.push_back(uint8_t(v >> (8 * i)));
    }

    std::string base64(const std::vector<uint8_t>& bytes)
    {
        static constexpr char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        for (size_t i = 0; i < bytes.size(); i += 3) {
            const size_t left = bytes.size() - i;
            const uint32_t v = uint32_t(bytes[i]) << 16 | (left > 1 ? uint32_t(bytes[i + 1]) << 8 : 0u) | (left > 2 ? uint32_t(bytes[i + 2]) : 0u);
            out += digits[v >> 18];
            out += digits[(v >> 12) & 63];
            out += left > 1 ? digits[(v >> 6) & 63] : '=';
            out += left > 2 ? digits[v & 63] : '=';
        }
        return out;
    }

    std::string image(const std::string& attributes, const std::string& extent, const std::string& array, const std::string& tail = {})
    {
        return "<VTKFile type=\"ImageData\" " + attributes + ">\n<ImageData WholeExtent=\"" + extent + "\">\n<Piece Extent=\"" + extent +
               "\">\n<PointData>" + array + "</PointData>\n</Piece>\n</ImageData>\n" + tail + "</VTKFile>\n";
    }

    const std::string tetra = "# vtk DataFile Version 3.0\nhostile\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 4 float\n0 0 0 1 0 0 0 1 0 0 0 1\n";
    const std::string tetraData = "POINT_DATA 4\nSCALARS s float 1\nLOOKUP_TABLE default\n0 1 2 3\n";

#ifdef VIZ_TEST_LOADERS
    /// Bits MSB first, as the DDS reader takes them.
    struct BitWriter
    {
        std::vector<uint8_t> bytes;
        int used = 0;

        void put(const uint32_t value, const int bits)
        {
            for (int b = bits - 1; b >= 0; --b) {
                if (used % 8 == 0) bytes.push_back(0);
                if ((value >> b) & 1u) bytes.back() |= uint8_t(0x80u >> (used % 8));
                ++used;
            }
        }
    };

    std::vector<uint8_t> flywire(const uint32_t version, const int32_t x, const int32_t y, const int32_t z, const uint32_t flags,
        const std::vector<float>& payload)
    {
        FlyWireFieldHeader h{};
        std::memcpy(h.magic, "VF3D", 4);
        h.version = version;
        h.dimX = x;
        h.dimY = y;
        h.dimZ = z;
        h.domainMax[0] = h.domainMax[1] = h.domainMax[2] = 1.0f;
        h.flags = flags;
        std::vector<uint8_t> out(sizeof(h));
        std::memcpy(out.data(), &h, sizeof(h));
        const auto body = floats(payload);
        out.insert(out.end(), body.begin(), body.end());
        return out;
    }
#endif
}

int main()
{
    std::cout << std::unitbuf;
    dir = std::filesystem::temp_directory_path() / ("visutwin-viz-untrusted-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir / "sub");

    std::cout << "VTK XML\n";
    {
        // 2^30 floats declared; before the fix each of these sized the output first.
        std::vector<uint8_t> head;
        appendUInt(head, uint64_t{1} << 32, 8);
        appendUInt(head, 0, 4);
        const std::string big = "0 1023 0 1023 0 1023";
        write("b64.vti", image("header_type=\"UInt64\"", big, "<DataArray type=\"Float32\" Name=\"s\" format=\"binary\">" + base64(head) + "</DataArray>"));
        const auto rb = readVtkXml(file("b64.vti"));
        check(!rb && has(rb.error, "ends inside"), "a binary array claiming 4 GiB in a few bytes is refused before allocating");

        write("raw.vti", image("header_type=\"UInt64\"", big, "<DataArray type=\"Float32\" Name=\"s\" format=\"appended\" offset=\"0\"/>",
                             "<AppendedData encoding=\"raw\">_" + std::string(head.begin(), head.end()) + "</AppendedData>\n"));
        const auto rr = readVtkXml(file("raw.vti"));
        check(!rr && has(rr.error, "ends inside"), "and so is a raw appended one");

        // One zlib block said to inflate to 512 MiB from 8 bytes.
        std::vector<uint8_t> blocks;
        appendUInt(blocks, 1, 4);
        appendUInt(blocks, uint64_t{1} << 29, 4);
        appendUInt(blocks, 0, 4);
        appendUInt(blocks, 8, 4);
        appendUInt(blocks, 0x0101010101010101ull, 8);
        write("z.vti", image("compressor=\"vtkZLibDataCompressor\"", "0 511 0 511 0 511",
                           "<DataArray type=\"Float32\" Name=\"s\" format=\"binary\">" + base64(blocks) + "</DataArray>"));
        const auto rz = readVtkXml(file("z.vti"));
        check(!rz && has(rz.error, "too short"), "a compressed block claiming more than deflate can expand to is refused before allocating");
    }

    std::cout << "\nlegacy VTK\n";
    {
        const std::string head = "# vtk DataFile Version 3.0\nhostile\nASCII\nDATASET UNSTRUCTURED_GRID\n";
        // 3 * count wraps to 2.
        write("wrap.vtk", head + "POINTS 6148914691236517206 float\n0 0 0\n");
        const auto rw = readVtk(file("wrap.vtk"));
        check(!rw && has(rw.error, "bad count"), "a POINTS count whose triple overflows is refused");
        // 4 * components wraps to 4.
        write("comps.vtk", tetra + "POINT_DATA 4\nSCALARS s float 4611686018427387905\nLOOKUP_TABLE default\n0 1 2 3\n");
        check(!readVtk(file("comps.vtk")), "and so is a SCALARS component count that overflows");
        write("pd.vtk", tetra + "POINT_DATA 6148914691236517206\nVECTORS v float\n0 0\n");
        check(!readVtk(file("pd.vtk")), "and a POINT_DATA count");

        write("nanid.vtk", tetra + "CELLS 1 5\n4 0 1 2 nan\nCELL_TYPES 1\n10\n" + tetraData);
        const auto rn = readVtk(file("nanid.vtk"));
        check(!rn && has(rn.error, "names point"), "a NaN vertex id is refused");
        write("negid.vtk", tetra + "CELLS 1 5\n4 0 1 2 -1\nCELL_TYPES 1\n10\n" + tetraData);
        check(!readVtk(file("negid.vtk")), "and a negative one");
        write("bigid.vtk", tetra + "CELLS 1 5\n4 0 1 2 1e300\nCELL_TYPES 1\n10\n" + tetraData);
        check(!readVtk(file("bigid.vtk")), "and one beyond any integer");
        write("nancount.vtk", tetra + "CELLS 1 5\nnan 0 1 2 3\nCELL_TYPES 1\n10\n" + tetraData);
        const auto rc = readVtk(file("nancount.vtk"));
        check(!rc && has(rc.error, "CELLS list"), "a NaN cell size is refused");
        write("negcount.vtk", tetra + "CELLS 1 5\n-4 0 1 2 3\nCELL_TYPES 1\n10\n" + tetraData);
        check(!readVtk(file("negcount.vtk")), "and a negative one");
        write("bigcount.vtk", tetra + "CELLS 1 5\n1e300 0 1 2 3\nCELL_TYPES 1\n10\n" + tetraData);
        check(!readVtk(file("bigcount.vtk")), "and a huge one");
        write("nantype.vtk", tetra + "CELLS 1 5\n4 0 1 2 3\nCELL_TYPES 1\nnan\n" + tetraData);
        const auto rt = readVtk(file("nantype.vtk"));
        check(!rt && has(rt.error, "cell type"), "a NaN cell type is refused");
        const std::string v51 = "CONNECTIVITY vtktypeint64\n0 1 2 3\nCELL_TYPES 1\n10\n" + tetraData;
        write("nanoff.vtk", tetra + "CELLS 2 4\nOFFSETS vtktypeint64\n0 nan\n" + v51);
        const auto ro = readVtk(file("nanoff.vtk"));
        check(!ro && has(ro.error, "OFFSETS"), "a NaN 5.1 offset is refused");
        write("negoff.vtk", tetra + "CELLS 2 4\nOFFSETS vtktypeint64\n-4 0\n" + v51);
        check(!readVtk(file("negoff.vtk")), "and a negative one");
        write("ok.vtk", tetra + "CELLS 1 5\n4 0 1 2 3\nCELL_TYPES 1\n10\n" + tetraData);
        check(bool(readVtk(file("ok.vtk"))), "the same file with honest cells still reads");
    }

    std::cout << "\ndetached data files\n";
    {
        const auto two = floats({1.5f, -2.5f});
        write("secret.raw", "", two);
        write("sub/inner.raw", "", two);
        const std::string nhdr = "NRRD0004\ntype: float\ndimension: 3\nsizes: 2 1 1\nencoding: raw\nendian: little\ndata file: ";
        write("sub/up.nhdr", nhdr + "../secret.raw\n");
        const auto up = readNrrd(file("sub/up.nhdr"));
        check(!up && has(up.error, "beside its header"), "a NRRD data file above the header's folder is refused");
        write("abs.nhdr", nhdr + file("secret.raw") + "\n");
        check(!readNrrd(file("abs.nhdr")), "and an absolute one");
        write("sneak.nhdr", nhdr + "sub/../../" + dir.filename().string() + "/secret.raw\n");
        check(!readNrrd(file("sneak.nhdr")), "and one that leaves and comes back");
        write("down.nhdr", nhdr + "sub/inner.raw\n");
        const auto down = readNrrd(file("down.nhdr"));
        check(down && down.value->data == std::vector<float>{1.5f, -2.5f}, "one in a subfolder is read");
        write("round.nhdr", nhdr + "sub/../secret.raw\n");
        check(bool(readNrrd(file("round.nhdr"))), "and one that only looks like it leaves");

        const std::string dat = "Resolution: 2 1 1\nFormat: FLOAT32\nRawfile: ";
        write("sub/up.dat", dat + "../secret.raw\n");
        const auto upDat = readInviwoDat(file("sub/up.dat"));
        check(!upDat && has(upDat.error, "beside its header"), "an Inviwo raw file above the header's folder is refused");
        write("abs.dat", dat + file("secret.raw") + "\n");
        check(!readInviwoDat(file("abs.dat")), "and an absolute one");
        write("down.dat", dat + "sub/inner.raw\n");
        const auto downDat = readInviwoDat(file("down.dat"));
        check(downDat && downDat.value->data == std::vector<float>{1.5f, -2.5f}, "one in a subfolder is read");
    }

    std::cout << "\nNRRD\n";
    {
        const std::string head = "NRRD0004\ntype: float\ndimension: 3\nsizes: 3 2 1\nencoding: text\n";
        const std::string body = "\n1 2 3 4 5 6\n";
        write("spaced.nrrd", head + "space directions: (0.5, 0, 0) (0, 2, 0) (0, 0, 3)\nspace origin: (1, 2, 3)\n" + body);
        const auto s = readNrrd(file("spaced.nrrd"));
        check(s && near(s.value->domain.min[0], 1.0f, 1e-6f) && near(s.value->domain.max[0], 2.0f, 1e-6f) &&
                  near(s.value->domain.max[1], 4.0f, 1e-6f) && near(s.value->domain.max[2], 6.0f, 1e-6f),
            "space directions with spaces inside the tuples");
        write("neg.nrrd", head + "space directions: (-0.5,0,0) (0,-2,0) (0,0,3)\nspace origin: (1,2,3)\n" + body);
        const auto n = readNrrd(file("neg.nrrd"));
        check(n && near(n.value->domain.min[0], 0.0f, 1e-6f) && near(n.value->domain.max[0], 1.0f, 1e-6f) &&
                  near(n.value->domain.min[1], 0.0f, 1e-6f) && near(n.value->domain.max[1], 2.0f, 1e-6f),
            "a negative direction puts the origin at the box's far side");
        check(n && n.value->data == std::vector<float>{6, 5, 4, 3, 2, 1}, "and its samples are reversed along that axis, so each stays where it was");
        write("zero.nrrd", head + "space directions: (0,0,0) (0,1,0) (0,0,1)\n" + body);
        check(!readNrrd(file("zero.nrrd")), "a direction of no length is refused");
        write("two.nrrd", head + "space directions: (1,0,0) (0,1,0)\n" + body);
        write("open.nrrd", head + "space directions: (1,0,0) (0,1,0) (0,0,1\n" + body);
        write("four.nrrd", head + "space directions: (1,0,0) (0,1,0) (0,0,1) (1,1,1)\n" + body);
        check(!readNrrd(file("two.nrrd")) && !readNrrd(file("open.nrrd")) && !readNrrd(file("four.nrrd")),
            "and so are two tuples, an unclosed one and four");
        write("text.nrrd", "NRRD0004\ntype: float\ndimension: 3\nsizes: 1000 1000 1000\nencoding: text\n\n1 2 3\n");
        const auto t = readNrrd(file("text.nrrd"));
        check(!t && has(t.error, "too short"), "a billion text samples in a tiny file are refused before allocating");
    }

#ifdef VIZ_TEST_LOADERS
    spdlog::set_level(spdlog::level::off);

    std::cout << "\nDDS\n";
    {
        BitWriter w;
        w.put(0, 2);    // stride 1
        w.put(0, 16);   // strip 1
        w.put(3, 7);    // a run of three 8-bit deltas
        w.put(7, 3);
        for (const uint32_t delta : {129u, 130u, 128u}) w.put(delta, 8);
        w.put(0, 7);
        check(dds::decode(w.bytes.data(), w.bytes.size()) == std::vector<uint8_t>{1, 3, 3}, "a small stream decodes");

        const uint8_t byte = 0;
        check(dds::decode(&byte, 0xFFFFFFFEu).empty(), "a chunk size that wraps the 4-byte padding is refused, not copied");

        // 100 runs of 127 zero-width samples: 12700 bytes from 130.
        BitWriter bomb;
        bomb.put(0, 18);
        for (int i = 0; i < 100; ++i) {
            bomb.put(127, 7);
            bomb.put(0, 3);
        }
        bomb.put(0, 7);
        check(dds::decode(bomb.bytes.data(), bomb.bytes.size()).size() == 12700, "runs with no bits a sample decode");
        check(dds::decode(bomb.bytes.data(), bomb.bytes.size(), 0, 1000).empty(), "and are refused past the output cap");
    }

    std::cout << "\nPVM\n";
    {
        write("ok.pvm", "PVM\n2 2 1\n1\n", {0, 255, 51, 102});
        const auto ok = loadPvm(file("ok.pvm"));
        check(ok.success && ok.volume->data.size() == 4 && near(ok.volume->data[1], 1.0f, 1e-6f) && near(ok.volume->data[2], 0.2f, 1e-6f),
            "a small volume reads");
        bool threw = false;
        auto refused = [&](const std::string& name, const std::string& text) {
            write(name, text);
            try {
                return !loadPvm(file(name)).success;
            } catch (...) {
                threw = true;
                return false;
            }
        };
        check(refused("w.pvm", "PVM\nabc 2 2\n1\nxxxx") && refused("d.pvm", "PVM\n2 2 2x\n1\nxxxx") &&
                  refused("big.pvm", "PVM\n99999999999999999999 2 2\n1\nxxxx") && refused("c.pvm", "PVM\n2 2 2\n?\nxxxx"),
            "garbage and out-of-range dimensions and components are refused");
        check(refused("s.pvm", "PVM2\n1 1 1\n1 x 1\n1\nxxxx") && refused("nan.pvm", "PVM2\n1 1 1\n1 nan 1\n1\nxxxx"),
            "and garbage and NaN scales");
        check(!threw, "none of them by throwing");
        check(refused("huge.pvm", "PVM\n1000 1000 1000\n1\nxxxx"), "a billion voxels in a tiny file are refused before allocating");
        check(refused("wrap.pvm", "PVM\n65536 65536 65536\n1\nxxxx") && refused("max.pvm", "PVM\n2147483647 2147483647 2147483647\n1\nxxxx"),
            "and dimensions whose product overflows");
        check(refused("comp.pvm", "PVM\n2 2 1\n2147483647\nxxxx") && refused("short.pvm", "PVM\n2 2 1\n2\nxxxxxxx"),
            "and components the payload cannot hold");
        check(refused("empty.pvm", "") && refused("head.pvm", "PVM\n2 2 1\n1\n"), "an empty file and a bare header are refused");
        check(!loadPvm(file("sub")).success, "and a directory");
    }

    std::cout << "\nESRI ASCII grid\n";
    {
        const std::string head = "ncols 3\nnrows 2\nxllcorner 10\nyllcorner 20\ncellsize 5\n";
        write("bare.asc", head + "1 2 3\n4 5 6\n");
        const auto bare = loadEsriAsciiGrid(file("bare.asc"));
        check(bare.success && bare.heightfield->at(0, 1) == 1.0f && bare.heightfield->at(2, 1) == 3.0f && bare.heightfield->at(0, 0) == 4.0f,
            "a grid with no NODATA_value keeps its first row");
        write("nodata.asc", head + "NODATA_value -1\n1 2 3\n4 5 6\n");
        const auto full = loadEsriAsciiGrid(file("nodata.asc"));
        check(full.success && full.heightfield->nodata == -1.0f && full.heightfield->data == bare.heightfield->data, "and reads as one that has it");
        write("neg.asc", head + "-1 -2 -3\n.5 5 6\n");
        const auto neg = loadEsriAsciiGrid(file("neg.asc"));
        check(neg.success && neg.heightfield->at(0, 1) == -1.0f && neg.heightfield->at(0, 0) == 0.5f, "a first row starting with a sign too");
        write("huge.asc", "ncols 40000\nnrows 40000\nxllcorner 0\nyllcorner 0\ncellsize 1\n1 2 3\n");
        check(!loadEsriAsciiGrid(file("huge.asc")).success, "a billion cells in a tiny file are refused before allocating");
        write("wrap.asc", "ncols 2147483647\nnrows 2147483647\nxllcorner 0\nyllcorner 0\ncellsize 1\n1 2 3\n");
        write("junk.asc", "ncols abc\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\n1 2 3\n");
        write("short.asc", head + "1 2 3\n4 5\n");
        check(!loadEsriAsciiGrid(file("wrap.asc")).success && !loadEsriAsciiGrid(file("junk.asc")).success &&
                  !loadEsriAsciiGrid(file("short.asc")).success,
            "and so are overflowing, garbage and short ones");
    }

    std::cout << "\nFlyWire .vf3\n";
    {
        write("ok.vf3", "", flywire(1, 2, 1, 1, 0, {1, 2, 3, 4, 5, 6}));
        const auto ok = loadFlyWireField(file("ok.vf3"));
        check(ok.success && ok.field->values.size() == 2 && ok.field->values[1] == Vec3f{4, 5, 6}, "a small field reads");
        write("huge.vf3", "", flywire(1, 1000, 1000, 1000, 0, {1, 2, 3}));
        check(!loadFlyWireField(file("huge.vf3")).success, "a billion vectors in a tiny file are refused before allocating");
        write("wrap.vf3", "", flywire(1, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0, {1, 2, 3}));
        write("neg.vf3", "", flywire(1, -1, 1, 1, 0, {1, 2, 3}));
        check(!loadFlyWireField(file("wrap.vf3")).success && !loadFlyWireField(file("neg.vf3")).success, "and overflowing and negative dims");
        write("dens.vf3", "", flywire(2, 2, 1, 1, FlyWireHasDensity, {1, 2, 3, 4, 5, 6, 9, 7, 8}));
        const auto dens = loadFlyWireField(file("dens.vf3"));
        check(dens.success && dens.density && dens.density->data == std::vector<float>{7, 8} && dens.rawMaxDensity == 9.0f, "a density channel reads");
        write("cut.vf3", "", flywire(2, 2, 1, 1, FlyWireHasDensity, {1, 2, 3, 4, 5, 6, 9, 7}));
        const auto cut = loadFlyWireField(file("cut.vf3"));
        check(cut.success && !cut.density, "a truncated one is dropped, the field kept");
    }

    std::cout << "\nIsabel\n";
    {
        IsabelConfig config;
        config.dataDir = (dir / "").string();
        const auto few = floats({1, 2, 3, 4}, true);
        for (const char* name : {"CLOUDf01.bin", "Uf01.bin", "Vf01.bin", "Wf01.bin"}) write(name, "", few);
        const auto a = loadIsabelScalar(IsabelVariable::Cloud, 1, config, 10);
        const auto b = loadIsabelScalar(IsabelVariable::Cloud, 1, config, 25);
        check(a.success && b.success && a.volume->dims == Vec3i{50, 10, 50} && b.volume->dims == Vec3i{20, 4, 20}, "subsampling thins the grid");
        check(a.success && b.success && a.volume->domain.min == b.volume->domain.min && a.volume->domain.max == b.volume->domain.max &&
                  near(a.volume->domain.max[0], 1000.0f, 1e-3f) && near(a.volume->domain.max[1], 150.0f, 1e-3f),
            "and leaves the domain the full grid's");
        check(a.success && b.success && near(a.volume->spacing[0], 40.0f, 1e-4f) && near(b.volume->spacing[1], 75.0f, 1e-4f),
            "the spacing grows with the stride");
        const auto zero = loadIsabelScalar(IsabelVariable::Cloud, 1, config, 0);
        check(zero.success && zero.volume->dims == Vec3i{500, 100, 500} && zero.volume->data.size() == size_t{25000000},
            "a subsample of 0 is the full grid");
        const auto far = loadIsabelScalar(IsabelVariable::Cloud, 1, config, 1 << 30);
        check(far.success && far.volume->dims == Vec3i{5, 1, 5} && far.volume->domain.max == a.volume->domain.max,
            "one past the depth is clamped to it");
        const auto w = loadIsabelWind(1, config, -7);
        const auto w50 = loadIsabelWind(1, config, 50);
        check(w50.success && w50.field->dims == Vec3i{10, 2, 10} && near(w50.field->domain.max[2], 1000.0f, 1e-3f) &&
                  w50.field->values[0] == Vec3f{1, 1, 1},
            "the wind field keeps the full domain too");
        check(w.success && w.field->dims == Vec3i{500, 100, 500} && w.field->domain.max == w50.field->domain.max,
            "and a negative subsample is the full grid");
    }
#else
    std::cout << "\n(the DDS, PVM, DEM, FlyWire and Isabel loaders log through spdlog, which is not on the include path: not tested here)\n";
#endif

    std::filesystem::remove_all(dir);
    return finish("untrustedInput");
}
