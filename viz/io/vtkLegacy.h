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

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <string>

#include "ioCommon.h"
#include "../types/curvilinearGrid3d.h"
#include "../types/rectilinearGrid3d.h"
#include "../types/unstructuredGrid3d.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace vis::io
{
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

    namespace detail_vtk
    {
        constexpr size_t kMaxItems = size_t{1} << 31;

        /// Tokens and binary blocks over the file's bytes.
        struct Cursor
        {
            const std::vector<uint8_t>& bytes;
            size_t pos = 0;
            bool binary = false;
            std::string error;

            bool atEnd()
            {
                skipSpace();
                return pos >= bytes.size();
            }
            void skipSpace()
            {
                while (pos < bytes.size() && std::isspace(bytes[pos])) ++pos;
            }
            std::string token()
            {
                skipSpace();
                const size_t start = pos;
                while (pos < bytes.size() && !std::isspace(bytes[pos])) ++pos;
                return std::string(bytes.begin() + std::ptrdiff_t(start), bytes.begin() + std::ptrdiff_t(pos));
            }
            std::string restOfLine()
            {
                const size_t start = pos;
                while (pos < bytes.size() && bytes[pos] != '\n') ++pos;
                std::string line(bytes.begin() + std::ptrdiff_t(start), bytes.begin() + std::ptrdiff_t(pos));
                if (pos < bytes.size()) ++pos;
                return std::string(trim(line));
            }
            bool integer(long long& out)
            {
                const std::string t = token();
                try {
                    size_t used = 0;
                    out = std::stoll(t, &used);
                    return used == t.size();
                } catch (...) {
                    return false;
                }
            }

            /// `count` numbers of the VTK `type`, ASCII or binary; empty with `error` set on
            /// failure. The size is checked against the bytes left before anything is allocated.
            std::vector<double> numbers(const size_t count, const std::string& type)
            {
                std::vector<double> out;
                if (count > kMaxItems) {
                    error = "too many values (" + std::to_string(count) + ")";
                    return out;
                }
                if (binary) {
                    const auto t = sampleType(type);
                    if (!t) {
                        error = "unsupported binary VTK type " + type;
                        return out;
                    }
                    // The block starts after the keyword line's newline.
                    while (pos < bytes.size() && bytes[pos] != '\n') ++pos;
                    if (pos < bytes.size()) ++pos;
                    const size_t n = sampleSize(*t);
                    if (bytes.size() - pos < count * n) {
                        error = "the file ends inside a block of " + std::to_string(count) + " " + type + " values";
                        return out;
                    }
                    out.resize(count);
                    for (size_t i = 0; i < count; ++i) out[i] = readSample(bytes.data() + pos, i, *t, true);
                    pos += count * n;
                    return out;
                }
                if ((bytes.size() - std::min(pos, bytes.size())) / 2 < count) {   // each ASCII number takes 2+ bytes
                    error = "the file is too short for " + std::to_string(count) + " values";
                    return out;
                }
                out.resize(count);
                for (size_t i = 0; i < count; ++i) {
                    const std::string t = token();
                    char* end = nullptr;
                    out[i] = std::strtod(t.c_str(), &end);
                    if (t.empty() || end != t.c_str() + t.size()) {
                        // VTK writes nan / inf in several spellings.
                        if (t == "nan" || t == "NaN" || t == "-nan" || t == "inf" || t == "-inf") {
                            out[i] = t[0] == '-' && t != "-nan" ? -INFINITY : (t.find("inf") != std::string::npos ? INFINITY : NAN);
                        } else {
                            error = "expected a number, found '" + t + "'";
                            out.clear();
                            return out;
                        }
                    }
                }
                return out;
            }

            static std::optional<SampleType> sampleType(std::string t)
            {
                for (auto& c : t) c = char(std::tolower(static_cast<unsigned char>(c)));
                if (t == "float" || t == "vtktypefloat32") return SampleType::Float32;
                if (t == "double" || t == "vtktypefloat64") return SampleType::Float64;
                if (t == "int" || t == "vtktypeint32") return SampleType::Int32;
                if (t == "unsigned_int" || t == "vtktypeuint32") return SampleType::UInt32;
                if (t == "short" || t == "vtktypeint16") return SampleType::Int16;
                if (t == "unsigned_short" || t == "vtktypeuint16") return SampleType::UInt16;
                if (t == "char" || t == "vtktypeint8") return SampleType::Int8;
                if (t == "unsigned_char" || t == "vtktypeuint8") return SampleType::UInt8;
                return std::nullopt;   // 64-bit integers: not in a binary block here
            }
        };

        template <class Grid>
        void fillValues(Grid& g, const std::vector<double>& v, const int components)
        {
            using Value = typename decltype(g.values)::value_type;
            const size_t n = v.size() / size_t(components);
            g.values.resize(n);
            for (size_t i = 0; i < n; ++i) {
                if constexpr (std::is_same_v<Value, float>) {
                    g.values[i] = float(v[i * size_t(components)]);
                } else {
                    g.values[i] = {float(v[i * 3]), float(v[i * 3 + 1]), float(v[i * 3 + 2])};
                }
            }
        }
    }

    namespace detail_vtk
    {
        /// A field's quantity from its array name: the name as the file has it, or nothing for
        /// the placeholders the writers here give an unnamed field, which say nothing about it.
        inline std::string quantityOf(const std::string& name)
        {
            return name == "scalars" || name == "vectors" ? std::string{} : name;
        }

        /// The array name a field is written under: `name` when given, else its quantity as one
        /// token, else `fallback`.
        inline std::string arrayName(const std::string& name, std::string quantity, const char* fallback)
        {
            if (!name.empty()) return name;
            for (auto& c : quantity) {
                if (std::isspace(static_cast<unsigned char>(c))) c = '_';
            }
            return quantity.empty() ? std::string(fallback) : quantity;
        }
    }

    [[nodiscard]] inline Result<VtkData> readVtk(const std::string& path)
    {
        using namespace detail_vtk;
        using R = Result<VtkData>;
        const auto file = readFile(path);
        if (!file) return R::fail("cannot read " + path);
        Cursor in{*file};
        auto out = std::make_shared<VtkData>();
        auto fail = [&](const std::string& why) { return R::fail(path + ": " + why); };

        const std::string magic = in.restOfLine();
        if (magic.rfind("# vtk DataFile", 0) != 0) return fail("not a legacy VTK file");
        out->title = in.restOfLine();
        const std::string format = in.token();
        if (format == "BINARY") in.binary = true;
        else if (format != "ASCII") return fail("expected ASCII or BINARY, found " + format);
        if (in.token() != "DATASET") return fail("expected DATASET");
        out->dataset = in.token();

        long long dims[3] = {0, 0, 0};
        Vec3f origin{0, 0, 0}, spacing{1, 1, 1};
        std::vector<double> coords[3], points;
        std::vector<CellDescriptor> cells;
        std::vector<uint32_t> connectivity;
        std::vector<double> scalars, vectors;
        int scalarComponents = 1;
        size_t pointCount = 0;

        // Reads "n type" then n * width numbers.
        auto block = [&](const size_t width) -> std::vector<double> {
            long long n = 0;
            if (!in.integer(n) || n < 0) {
                in.error = "a bad count";
                return {};
            }
            const std::string type = in.token();
            return in.numbers(size_t(n) * width, type);
        };
        std::vector<double> rawOffsets, rawConnectivity, rawCells, cellTypes;
        while (!in.atEnd()) {
            std::string key = in.token();
            if (key == "DIMENSIONS") {
                if (!in.integer(dims[0]) || !in.integer(dims[1]) || !in.integer(dims[2])) return fail("bad DIMENSIONS");
            } else if (key == "ORIGIN" || key == "SPACING" || key == "ASPECT_RATIO") {
                // Three ASCII numbers, in a BINARY file too.
                Vec3f& target = key == "ORIGIN" ? origin : spacing;
                for (int a = 0; a < 3; ++a) {
                    const std::string t = in.token();
                    char* end = nullptr;
                    target[a] = std::strtof(t.c_str(), &end);
                    if (t.empty() || end != t.c_str() + t.size()) return fail("bad " + key);
                }
            } else if (key == "X_COORDINATES" || key == "Y_COORDINATES" || key == "Z_COORDINATES") {
                coords[key[0] - 'X'] = block(1);
            } else if (key == "POINTS") {
                points = block(3);
                pointCount = points.size() / 3;
            } else if (key == "CELLS") {
                long long a = 0, b = 0;
                if (!in.integer(a) || !in.integer(b) || a < 0 || b < 0) return fail("bad CELLS");
                // 5.1 writes "CELLS offsets connectivity" then OFFSETS / CONNECTIVITY blocks.
                const size_t save = in.pos;
                if (in.token() == "OFFSETS") {
                    rawOffsets = in.numbers(size_t(a), in.token());
                    if (in.token() != "CONNECTIVITY") return fail("expected CONNECTIVITY");
                    rawConnectivity = in.numbers(size_t(b), in.token());
                } else {
                    in.pos = save;
                    rawCells = in.numbers(size_t(b), "int");
                }
            } else if (key == "CELL_TYPES") {
                long long n = 0;
                if (!in.integer(n) || n < 0) return fail("bad CELL_TYPES");
                cellTypes = in.numbers(size_t(n), "int");
            } else if (key == "POINT_DATA") {
                long long n = 0;
                if (!in.integer(n) || n < 0) return fail("bad POINT_DATA");
                pointCount = size_t(n);
            } else if (key == "SCALARS") {
                const std::string name = in.token(), type = in.token();
                // An optional component count, then LOOKUP_TABLE name.
                const size_t save = in.pos;
                std::string next = in.token();
                long long comps = 1;
                if (next != "LOOKUP_TABLE") {
                    try { comps = std::stoll(next); } catch (...) { return fail("bad SCALARS component count"); }
                    next = in.token();
                }
                if (next != "LOOKUP_TABLE") { in.pos = save; return fail("expected LOOKUP_TABLE after SCALARS"); }
                in.token();   // the table's name
                const auto values = in.numbers(pointCount * size_t(std::max<long long>(comps, 1)), type);
                if (scalars.empty() && comps == 1) {
                    scalars = values;
                    out->scalarName = name;
                    scalarComponents = 1;
                }
            } else if (key == "VECTORS") {
                const std::string name = in.token(), type = in.token();
                const auto values = in.numbers(pointCount * 3, type);
                if (vectors.empty()) {
                    vectors = values;
                    out->vectorName = name;
                }
            } else if (key == "CELL_DATA" || key == "FIELD" || key == "METADATA") {
                break;   // cell data and field arrays are not read
            } else if (key == "LOOKUP_TABLE" || key == "NORMALS" || key == "TEXTURE_COORDINATES" || key == "TENSORS" ||
                       key == "COLOR_SCALARS") {
                return fail(key + " arrays are not read; only SCALARS and VECTORS");
            } else {
                return fail("unexpected keyword " + key);
            }
            if (!in.error.empty()) return fail(in.error);
        }
        if (scalars.empty() && vectors.empty()) return fail("no point SCALARS or VECTORS");

        const auto structuredCount = product(dims[0], dims[1], dims[2], kMaxItems);
        auto expect = [&](const std::vector<double>& v, const size_t width, const size_t n) { return v.empty() || v.size() == n * width; };
        const Vec3i d{int(dims[0]), int(dims[1]), int(dims[2])};

        if (out->dataset == "STRUCTURED_POINTS") {
            if (!structuredCount || !expect(scalars, 1, *structuredCount) || !expect(vectors, 3, *structuredCount))
                return fail("the point data does not match DIMENSIONS");
            Domain3D domain{origin, origin};
            for (int a = 0; a < 3; ++a) domain.max[a] = origin[a] + spacing[a] * float(std::max(d[a] - 1, 1));
            if (!scalars.empty()) {
                auto v = std::make_shared<Volume3D>();
                v->dims = d;
                v->domain = domain;
                v->spacing = spacing;
                v->data.resize(scalars.size());
                for (size_t i = 0; i < scalars.size(); ++i) v->data[i] = float(scalars[i]);
                v->markMissing([](const float x) { return !std::isfinite(x); });
                v->quantity = quantityOf(out->scalarName);
                v->touch();
                out->volume = v;
            }
            if (!vectors.empty()) {
                auto f = std::make_shared<VectorField3D>();
                f->domain = domain;
                f->resize(d);
                for (size_t i = 0; i < f->values.size(); ++i) f->values[i] = {float(vectors[3 * i]), float(vectors[3 * i + 1]), float(vectors[3 * i + 2])};
                f->quantity = quantityOf(out->vectorName);
                out->vectorField = f;
            }
        } else if (out->dataset == "RECTILINEAR_GRID") {
            if (!structuredCount || coords[0].size() != size_t(d[0]) || coords[1].size() != size_t(d[1]) || coords[2].size() != size_t(d[2]) ||
                !expect(scalars, 1, *structuredCount) || !expect(vectors, 3, *structuredCount))
                return fail("the coordinates or point data do not match DIMENSIONS");
            auto setAxes = [&](auto& g) {
                g.xCoords.assign(coords[0].begin(), coords[0].end());
                g.yCoords.assign(coords[1].begin(), coords[1].end());
                g.zCoords.assign(coords[2].begin(), coords[2].end());
                g.updateDomain();
            };
            if (!scalars.empty()) {
                auto g = std::make_shared<RectilinearScalarField3D>();
                setAxes(*g);
                fillValues(*g, scalars, 1);
                out->rectilinearScalars = g;
            }
            if (!vectors.empty()) {
                auto g = std::make_shared<RectilinearVectorField3D>();
                setAxes(*g);
                fillValues(*g, vectors, 3);
                out->rectilinearVectors = g;
            }
        } else if (out->dataset == "STRUCTURED_GRID") {
            if (!structuredCount || points.size() != *structuredCount * 3 || !expect(scalars, 1, *structuredCount) ||
                !expect(vectors, 3, *structuredCount))
                return fail("the points or point data do not match DIMENSIONS");
            auto setPoints = [&](auto& g) {
                g.dims = d;
                g.positions.resize(*structuredCount);
                for (size_t i = 0; i < *structuredCount; ++i) g.positions[i] = {float(points[3 * i]), float(points[3 * i + 1]), float(points[3 * i + 2])};
                g.updateDomain();
            };
            if (!scalars.empty()) {
                auto g = std::make_shared<CurvilinearScalarField3D>();
                setPoints(*g);
                fillValues(*g, scalars, 1);
                out->curvilinearScalars = g;
            }
            if (!vectors.empty()) {
                auto g = std::make_shared<CurvilinearVectorField3D>();
                setPoints(*g);
                fillValues(*g, vectors, 3);
                out->curvilinearVectors = g;
            }
        } else if (out->dataset == "UNSTRUCTURED_GRID") {
            const size_t np = points.size() / 3;
            if (np == 0 || !expect(scalars, 1, np) || !expect(vectors, 3, np)) return fail("the points and point data do not match");
            // Cells as (offset, count) into a vertex list, from either form.
            std::vector<std::pair<size_t, size_t>> spans;
            std::vector<double> ids;
            if (!rawCells.empty()) {
                for (size_t i = 0; i < rawCells.size();) {
                    const auto n = size_t(rawCells[i]);
                    if (i + 1 + n > rawCells.size()) return fail("the CELLS list runs past its size");
                    spans.push_back({ids.size(), n});
                    ids.insert(ids.end(), rawCells.begin() + std::ptrdiff_t(i + 1), rawCells.begin() + std::ptrdiff_t(i + 1 + n));
                    i += 1 + n;
                }
            } else {
                ids = rawConnectivity;
                for (size_t i = 0; i + 1 < rawOffsets.size(); ++i) {
                    const auto a = size_t(rawOffsets[i]), b = size_t(rawOffsets[i + 1]);
                    if (b < a || b > ids.size()) return fail("bad OFFSETS");
                    spans.push_back({a, b - a});
                }
            }
            if (spans.size() != cellTypes.size()) return fail("CELLS and CELL_TYPES disagree on the cell count");
            auto setCells = [&](auto& g) -> std::string {
                g.positions.resize(np);
                for (size_t i = 0; i < np; ++i) g.positions[i] = {float(points[3 * i]), float(points[3 * i + 1]), float(points[3 * i + 2])};
                for (size_t c = 0; c < spans.size(); ++c) {
                    const int type = int(cellTypes[c]);
                    // A voxel (11) is a hexahedron with its points in another order.
                    const auto known = cellTypeFromVtk(type == 11 ? 12 : type);
                    if (!known || spans[c].second != size_t(cellVertexCount(*known))) {
                        return "cell type " + std::to_string(type) +
                               " is not read (tetrahedra 10, voxels 11, hexahedra 12, wedges 13 and pyramids 14 are)";
                    }
                    const CellType ct = *known;
                    g.cells.push_back({ct, uint32_t(g.connectivity.size())});
                    for (size_t k = 0; k < spans[c].second; ++k) {
                        const double id = ids[spans[c].first + k];
                        if (id < 0 || id >= double(np)) return "a cell names point " + std::to_string(static_cast<long long>(id)) + " of " + std::to_string(np);
                        g.connectivity.push_back(uint32_t(id));
                    }
                    if (type == 11) {
                        const auto first = g.connectivity.end() - 8;
                        std::swap(first[2], first[3]);
                        std::swap(first[6], first[7]);
                    }
                }
                g.updateDomain();
                return {};
            };
            if (!scalars.empty()) {
                auto g = std::make_shared<UnstructuredScalarField3D>();
                if (auto why = setCells(*g); !why.empty()) return fail(why);
                fillValues(*g, scalars, 1);
                out->unstructuredScalars = g;
            }
            if (!vectors.empty()) {
                auto g = std::make_shared<UnstructuredVectorField3D>();
                if (auto why = setCells(*g); !why.empty()) return fail(why);
                fillValues(*g, vectors, 3);
                out->unstructuredVectors = g;
            }
        } else {
            return fail("dataset " + out->dataset + " is not read");
        }
        return {out, {}};
    }

    // ── Writing ─────────────────────────────────────────────────────────

    namespace detail_vtk
    {
        inline std::string header(const std::string& title, const bool binary)
        {
            return "# vtk DataFile Version 3.0\n" + (title.empty() ? std::string("visutwin-viz") : title) + "\n" +
                   (binary ? "BINARY\n" : "ASCII\n");
        }

        /// A float block: big-endian binary, or ASCII 9 digits.
        inline void floats(std::string& text, std::vector<uint8_t>& body, const bool binary, const std::vector<float>& v)
        {
            if (binary) {
                for (const float x : v) appendFloat(body, x, true);
                body.push_back('\n');
            } else {
                std::ostringstream s;
                s.precision(9);
                for (size_t i = 0; i < v.size(); ++i) s << v[i] << ((i + 1) % 9 ? ' ' : '\n');
                s << '\n';
                const std::string t = s.str();
                body.insert(body.end(), t.begin(), t.end());
            }
            (void)text;
        }

        inline void line(std::vector<uint8_t>& body, const std::string& s) { body.insert(body.end(), s.begin(), s.end()); }

        inline std::vector<float> withNaN(const Volume3D& v)
        {
            std::vector<float> out(v.data);
            for (size_t i = 0; i < out.size(); ++i) if (v.isMissing(i)) out[i] = NAN;
            return out;
        }
    }

    /// STRUCTURED_POINTS with point SCALARS `name`; left empty, the volume's quantity (spaces
    /// as '_'), or "scalars" when it has none.
    inline bool writeVtk(const std::string& path, const Volume3D& v, const bool binary = true,
        const std::string& name = {}, std::string* error = nullptr)
    {
        using namespace detail_vtk;
        if (!v.valid()) { if (error) *error = "the volume is not valid"; return false; }
        std::vector<uint8_t> body;
        std::ostringstream h;
        h.precision(9);
        h << "DATASET STRUCTURED_POINTS\nDIMENSIONS " << v.dims[0] << ' ' << v.dims[1] << ' ' << v.dims[2] << "\nORIGIN "
          << v.domain.min[0] << ' ' << v.domain.min[1] << ' ' << v.domain.min[2] << "\nSPACING ";
        for (int a = 0; a < 3; ++a) h << (v.domain.max[a] - v.domain.min[a]) / float(std::max(v.dims[a] - 1, 1)) << (a < 2 ? ' ' : '\n');
        h << "POINT_DATA " << v.data.size() << "\nSCALARS " << arrayName(name, v.quantity, "scalars")
          << " float 1\nLOOKUP_TABLE default\n";
        line(body, h.str());
        std::string unused;
        floats(unused, body, binary, withNaN(v));
        return writeFile(path, header("visutwin-viz volume", binary), body, error);
    }

    /// STRUCTURED_POINTS with point VECTORS `name`; left empty, the field's quantity (spaces as
    /// '_'), or "vectors" when it has none.
    inline bool writeVtk(const std::string& path, const VectorField3D& f, const bool binary = true,
        const std::string& name = {}, std::string* error = nullptr)
    {
        using namespace detail_vtk;
        if (!f.valid()) { if (error) *error = "the field is not valid"; return false; }
        std::vector<uint8_t> body;
        std::ostringstream h;
        h.precision(9);
        h << "DATASET STRUCTURED_POINTS\nDIMENSIONS " << f.dims[0] << ' ' << f.dims[1] << ' ' << f.dims[2] << "\nORIGIN "
          << f.domain.min[0] << ' ' << f.domain.min[1] << ' ' << f.domain.min[2] << "\nSPACING ";
        for (int a = 0; a < 3; ++a) h << (f.domain.max[a] - f.domain.min[a]) / float(std::max(f.dims[a] - 1, 1)) << (a < 2 ? ' ' : '\n');
        h << "POINT_DATA " << f.values.size() << "\nVECTORS " << arrayName(name, f.quantity, "vectors") << " float\n";
        line(body, h.str());
        std::vector<float> flat;
        flat.reserve(f.values.size() * 3);
        for (const auto& v : f.values) flat.insert(flat.end(), v.begin(), v.end());
        std::string unused;
        floats(unused, body, binary, flat);
        return writeFile(path, header("visutwin-viz vector field", binary), body, error);
    }

    /// UNSTRUCTURED_GRID (classic CELLS list) with point SCALARS `name`.
    inline bool writeVtk(const std::string& path, const UnstructuredScalarField3D& g, const bool binary = true,
        const std::string& name = "scalars", std::string* error = nullptr)
    {
        using namespace detail_vtk;
        if (!g.valid()) { if (error) *error = "the grid is not valid"; return false; }
        std::vector<uint8_t> body;
        line(body, "DATASET UNSTRUCTURED_GRID\nPOINTS " + std::to_string(g.positions.size()) + " float\n");
        std::vector<float> flat;
        for (const auto& p : g.positions) flat.insert(flat.end(), p.begin(), p.end());
        std::string unused;
        floats(unused, body, binary, flat);
        size_t listSize = 0;
        for (const auto& c : g.cells) listSize += 1 + size_t(c.type);
        line(body, "CELLS " + std::to_string(g.cells.size()) + " " + std::to_string(listSize) + "\n");
        auto ints = [&](const std::vector<int32_t>& v) {
            if (binary) {
                for (const int32_t x : v) {
                    const uint32_t u = uint32_t(x);
                    const uint8_t b[4] = {uint8_t(u >> 24), uint8_t(u >> 16), uint8_t(u >> 8), uint8_t(u)};
                    body.insert(body.end(), b, b + 4);
                }
                body.push_back('\n');
            } else {
                std::string s;
                for (const int32_t x : v) s += std::to_string(x) + ' ';
                line(body, s + "\n");
            }
        };
        std::vector<int32_t> list, types;
        for (const auto& c : g.cells) {
            list.push_back(int32_t(c.type));
            for (int k = 0; k < int(c.type); ++k) list.push_back(int32_t(g.connectivity[c.offset + size_t(k)]));
            types.push_back(vtkCellType(c.type));
        }
        ints(list);
        line(body, "CELL_TYPES " + std::to_string(g.cells.size()) + "\n");
        ints(types);
        line(body, "POINT_DATA " + std::to_string(g.positions.size()) + "\nSCALARS " + name + " float 1\nLOOKUP_TABLE default\n");
        floats(unused, body, binary, g.values);
        return writeFile(path, header("visutwin-viz unstructured grid", binary), body, error);
    }
}
