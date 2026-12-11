// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
#include "vtkLegacy.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <sstream>

namespace vis::io
{
    namespace detail_vtk
    {
        constexpr size_t kMaxItems = size_t{1} << 31;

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

            /// `count` numbers of VTK `type`; empty with `error` set on failure. Size is checked
            /// against the remaining bytes before allocating.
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
                    for (size_t i = 0; i < count; ++i) out[i] = readSampleDouble(bytes.data() + pos, i, *t, true);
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

        /// `x` as an index no greater than `limit`; nothing for a negative, NaN or larger one.
        inline std::optional<size_t> indexUpTo(const double x, const size_t limit)
        {
            if (!(x >= 0.0 && x <= double(limit))) return std::nullopt;
            return size_t(x);
        }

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
        /// The array name as the field's quantity, or nothing for the writers' unnamed placeholders.
        std::string quantityOf(const std::string& name)
        {
            return name == "scalars" || name == "vectors" ? std::string{} : name;
        }

        /// `name` if given, else the quantity as one token, else `fallback`.
        std::string arrayName(const std::string& name, std::string quantity, const char* fallback)
        {
            if (!name.empty()) return name;
            for (auto& c : quantity) {
                if (std::isspace(static_cast<unsigned char>(c))) c = '_';
            }
            return quantity.empty() ? std::string(fallback) : quantity;
        }
    }

    Result<VtkData> readVtk(const std::string& path)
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
        Vec3d origin{0, 0, 0};
        Vec3f spacing{1, 1, 1};
        std::vector<double> coords[3], points;
        std::vector<CellDescriptor> cells;
        std::vector<uint32_t> connectivity;
        std::vector<double> scalars, vectors, tensors, cellScalars, cellVectors, cellTensors;
        std::string cellScalarName, cellVectorName, cellTensorName;
        size_t pointCount = 0, cellDataCount = 0;
        bool inCells = false;   // between CELL_DATA and POINT_DATA

        auto block = [&](const size_t width) -> std::vector<double> {
            long long n = 0;
            if (!in.integer(n) || n < 0 || size_t(n) > kMaxItems) {   // bounded before the multiply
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
                for (int a = 0; a < 3; ++a) {
                    const std::string t = in.token();
                    char* end = nullptr;
                    const double value = std::strtod(t.c_str(), &end);
                    if (t.empty() || end != t.c_str() + t.size()) return fail("bad " + key);
                    if (key == "ORIGIN") origin[a] = value;
                    else spacing[a] = float(value);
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
                if (!in.integer(n) || n < 0 || size_t(n) > kMaxItems) return fail("bad POINT_DATA");
                pointCount = size_t(n);
                inCells = false;
            } else if (key == "CELL_DATA") {
                long long n = 0;
                if (!in.integer(n) || n < 0 || size_t(n) > kMaxItems) return fail("bad CELL_DATA");
                cellDataCount = size_t(n);
                inCells = true;
            } else if (key == "SCALARS") {
                const std::string name = in.token(), type = in.token();
                // An optional component count, then LOOKUP_TABLE name.
                const size_t save = in.pos;
                std::string next = in.token();
                long long comps = 1;
                if (next != "LOOKUP_TABLE") {
                    try { comps = std::stoll(next); } catch (...) { return fail("bad SCALARS component count"); }
                    if (comps > static_cast<long long>(kMaxItems)) return fail("bad SCALARS component count");
                    next = in.token();
                }
                if (next != "LOOKUP_TABLE") { in.pos = save; return fail("expected LOOKUP_TABLE after SCALARS"); }
                in.token();   // the table's name
                const auto values = in.numbers((inCells ? cellDataCount : pointCount) * size_t(std::max<long long>(comps, 1)), type);
                auto& into = inCells ? cellScalars : scalars;
                if (into.empty() && comps == 1) {
                    into = values;
                    (inCells ? cellScalarName : out->scalarName) = name;
                }
            } else if (key == "VECTORS") {
                const std::string name = in.token(), type = in.token();
                const auto values = in.numbers((inCells ? cellDataCount : pointCount) * 3, type);
                auto& into = inCells ? cellVectors : vectors;
                if (into.empty()) {
                    into = values;
                    (inCells ? cellVectorName : out->vectorName) = name;
                }
            } else if (key == "TENSORS" || key == "TENSORS6") {
                // Nine values a point, row by row, or six: XX YY ZZ XY YZ XZ. Kept as the symmetric part.
                const std::string name = in.token(), type = in.token();
                const size_t width = key == "TENSORS" ? 9 : 6;
                const auto values = in.numbers((inCells ? cellDataCount : pointCount) * width, type);
                auto& into = inCells ? cellTensors : tensors;
                if (into.empty()) {
                    into.resize(values.size() / width * 6);
                    for (size_t i = 0; i < values.size() / width; ++i) {
                        const double* m = values.data() + i * width;
                        double* t = into.data() + i * 6;
                        if (width == 9) {
                            const double voigt[6] = {m[0], m[4], m[8], 0.5 * (m[1] + m[3]), 0.5 * (m[2] + m[6]), 0.5 * (m[5] + m[7])};
                            std::copy(voigt, voigt + 6, t);
                        } else {
                            const double voigt[6] = {m[0], m[1], m[2], m[3], m[5], m[4]};
                            std::copy(voigt, voigt + 6, t);
                        }
                    }
                    (inCells ? cellTensorName : out->tensorName) = name;
                }
            } else if (key == "FIELD" || key == "METADATA") {
                break;   // field arrays are not read
            } else if (key == "LOOKUP_TABLE" || key == "NORMALS" || key == "TEXTURE_COORDINATES" || key == "COLOR_SCALARS") {
                if (inCells) break;   // the rest of the cell data is not needed
                return fail(key + " arrays are not read; only SCALARS, VECTORS and TENSORS");
            } else {
                return fail("unexpected keyword " + key);
            }
            if (!in.error.empty()) return fail(in.error);
        }
        // Cell arrays stand in for point arrays the file lacks, averaged to the points below.
        const bool scalarsFromCells = scalars.empty() && !cellScalars.empty();
        const bool vectorsFromCells = vectors.empty() && !cellVectors.empty();
        if (scalarsFromCells) out->scalarName = cellScalarName;
        if (vectorsFromCells) out->vectorName = cellVectorName;
        out->scalarsFromCells = scalarsFromCells;
        out->vectorsFromCells = vectorsFromCells;
        // Tensors are kept on STRUCTURED_POINTS only: the other grids have no tensor type.
        const bool uniform = out->dataset == "STRUCTURED_POINTS";
        if (!uniform) {
            tensors.clear();
            cellTensors.clear();
            out->tensorName.clear();
        }
        const bool tensorsFromCells = tensors.empty() && !cellTensors.empty();
        if (tensorsFromCells) out->tensorName = cellTensorName;
        out->tensorsFromCells = tensorsFromCells;
        if (scalars.empty() && vectors.empty() && tensors.empty() && !scalarsFromCells && !vectorsFromCells && !tensorsFromCells) {
            return fail(uniform ? "no SCALARS, VECTORS or TENSORS" : "no SCALARS or VECTORS");
        }

        const auto structuredCount = product(dims[0], dims[1], dims[2], kMaxItems);
        auto expect = [&](const std::vector<double>& v, const size_t width, const size_t n) { return v.empty() || v.size() == n * width; };
        const Vec3i d{int(dims[0]), int(dims[1]), int(dims[2])};
        if ((scalarsFromCells || vectorsFromCells || tensorsFromCells) && out->dataset != "UNSTRUCTURED_GRID") {
            if (!structuredCount || cellDataCount != structuredCellCount(d)) return fail("the cell data does not match DIMENSIONS");
            if (tensorsFromCells) tensors = structuredCellsToPoints(cellTensors, d, 6);
            if (scalarsFromCells) scalars = structuredCellsToPoints(cellScalars, d, 1);
            if (vectorsFromCells) vectors = structuredCellsToPoints(cellVectors, d, 3);
        }

        if (out->dataset == "STRUCTURED_POINTS") {
            if (!structuredCount || !expect(scalars, 1, *structuredCount) || !expect(vectors, 3, *structuredCount) ||
                !expect(tensors, 6, *structuredCount))
                return fail("the point data does not match DIMENSIONS");
            // Far from zero, the origin is kept in doubles and the box starts at zero.
            const Domain3D domain = gridDomain(origin, {double(spacing[0]), double(spacing[1]), double(spacing[2])}, d);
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
            if (!tensors.empty()) {
                auto t = std::make_shared<TensorField3D>();
                t->dims = d;
                t->domain = domain;
                t->values.resize(*structuredCount);
                for (size_t i = 0; i < t->values.size(); ++i) {
                    for (size_t c = 0; c < 6; ++c) t->values[i][c] = float(tensors[6 * i + c]);
                }
                t->version = 1;
                out->tensorField = t;
            }
        } else if (out->dataset == "RECTILINEAR_GRID") {
            if (!structuredCount || coords[0].size() != size_t(d[0]) || coords[1].size() != size_t(d[1]) || coords[2].size() != size_t(d[2]) ||
                !expect(scalars, 1, *structuredCount) || !expect(vectors, 3, *structuredCount))
                return fail("the coordinates or point data do not match DIMENSIONS");
            auto setAxes = [&](auto& g) {
                std::vector<float>* axes[3] = {&g.xCoords, &g.yCoords, &g.zCoords};
                g.domain.origin = localAxes(coords, axes);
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
                g.domain.origin = localPoints(points, g.positions);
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
                    const auto n = indexUpTo(rawCells[i], rawCells.size() - i - 1);
                    if (!n) return fail("the CELLS list runs past its size");
                    spans.push_back({ids.size(), *n});
                    ids.insert(ids.end(), rawCells.begin() + std::ptrdiff_t(i + 1), rawCells.begin() + std::ptrdiff_t(i + 1 + *n));
                    i += 1 + *n;
                }
            } else {
                ids = rawConnectivity;
                for (size_t i = 0; i + 1 < rawOffsets.size(); ++i) {
                    const auto a = indexUpTo(rawOffsets[i], ids.size()), b = indexUpTo(rawOffsets[i + 1], ids.size());
                    if (!a || !b || *b < *a) return fail("bad OFFSETS");
                    spans.push_back({*a, *b - *a});
                }
            }
            if (spans.size() != cellTypes.size()) return fail("CELLS and CELL_TYPES disagree on the cell count");
            if ((scalarsFromCells || vectorsFromCells) && cellDataCount != spans.size()) return fail("CELL_DATA does not match the cell count");
            auto setCells = [&](auto& g) -> std::string {
                g.domain.origin = localPoints(points, g.positions);
                for (size_t c = 0; c < spans.size(); ++c) {
                    const auto listed = indexUpTo(cellTypes[c], 1u << 20);
                    const int type = listed ? int(*listed) : -1;   // -1: no VTK cell type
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
                        const auto point = indexUpTo(id, np - 1);   // a NaN id fails too
                        if (!point) {
                            return "a cell names point " + (std::abs(id) < 9.0e18 ? std::to_string(static_cast<long long>(id)) : std::to_string(id)) +
                                   " of " + std::to_string(np);
                        }
                        g.connectivity.push_back(uint32_t(*point));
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
            if (!scalars.empty() || scalarsFromCells) {
                auto g = std::make_shared<UnstructuredScalarField3D>();
                if (auto why = setCells(*g); !why.empty()) return fail(why);
                if (scalarsFromCells) scalars = unstructuredCellsToPoints(cellScalars, g->cells, g->connectivity, np, 1);
                fillValues(*g, scalars, 1);
                out->unstructuredScalars = g;
            }
            if (!vectors.empty() || vectorsFromCells) {
                auto g = std::make_shared<UnstructuredVectorField3D>();
                if (auto why = setCells(*g); !why.empty()) return fail(why);
                if (vectorsFromCells) vectors = unstructuredCellsToPoints(cellVectors, g->cells, g->connectivity, np, 3);
                fillValues(*g, vectors, 3);
                out->unstructuredVectors = g;
            }
        } else {
            return fail("dataset " + out->dataset + " is not read");
        }
        return {out, {}};
    }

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

        /// A double block: big-endian binary, or ASCII 17 digits.
        inline void doubles(std::vector<uint8_t>& body, const bool binary, const std::vector<double>& v)
        {
            if (binary) {
                for (const double x : v) {
                    uint64_t bits;
                    std::memcpy(&bits, &x, sizeof bits);
                    for (int shift = 56; shift >= 0; shift -= 8) body.push_back(uint8_t(bits >> shift));
                }
                body.push_back('\n');
            } else {
                std::ostringstream s;
                s.precision(17);
                for (size_t i = 0; i < v.size(); ++i) s << v[i] << ((i + 1) % 9 ? ' ' : '\n');
                s << '\n';
                const std::string t = s.str();
                body.insert(body.end(), t.begin(), t.end());
            }
        }

        inline void line(std::vector<uint8_t>& body, const std::string& s) { body.insert(body.end(), s.begin(), s.end()); }

        std::vector<float> withNaN(const Volume3D& v)
        {
            std::vector<float> out(v.data);
            for (size_t i = 0; i < out.size(); ++i) if (v.isMissing(i)) out[i] = NAN;
            return out;
        }
    }

    namespace detail_vtk
    {
        /// DATASET to SPACING; an origin far from zero is written in full double precision.
        void structuredPoints(std::ostringstream& h, const Vec3i& dims, const Domain3D& domain)
        {
            h << "DATASET STRUCTURED_POINTS\nDIMENSIONS " << dims[0] << ' ' << dims[1] << ' ' << dims[2] << "\nORIGIN ";
            const Vec3d first = domain.globalMin();
            const auto digits = h.precision(domain.origin == Vec3d{0.0, 0.0, 0.0} ? 9 : 17);
            h << first[0] << ' ' << first[1] << ' ' << first[2] << "\nSPACING ";
            h.precision(digits);
            for (int a = 0; a < 3; ++a) h << (domain.max[a] - domain.min[a]) / float(std::max(dims[a] - 1, 1)) << (a < 2 ? ' ' : '\n');
        }
    }

    bool writeVtk(const std::string& path, const Volume3D& v, const bool binary,
        const std::string& name, std::string* error)
    {
        using namespace detail_vtk;
        if (!v.valid()) { if (error) *error = "the volume is not valid"; return false; }
        std::vector<uint8_t> body;
        std::ostringstream h;
        h.precision(9);
        structuredPoints(h, v.dims, v.domain);
        h << "POINT_DATA " << v.data.size() << "\nSCALARS " << arrayName(name, v.quantity, "scalars")
          << " float 1\nLOOKUP_TABLE default\n";
        line(body, h.str());
        std::string unused;
        floats(unused, body, binary, withNaN(v));
        return writeFile(path, header("visutwin-viz volume", binary), body, error);
    }

    bool writeVtk(const std::string& path, const VectorField3D& f, const bool binary,
        const std::string& name, std::string* error)
    {
        using namespace detail_vtk;
        if (!f.valid()) { if (error) *error = "the field is not valid"; return false; }
        std::vector<uint8_t> body;
        std::ostringstream h;
        h.precision(9);
        structuredPoints(h, f.dims, f.domain);
        h << "POINT_DATA " << f.values.size() << "\nVECTORS " << arrayName(name, f.quantity, "vectors") << " float\n";
        line(body, h.str());
        std::vector<float> flat;
        flat.reserve(f.values.size() * 3);
        for (const auto& v : f.values) flat.insert(flat.end(), v.begin(), v.end());
        std::string unused;
        floats(unused, body, binary, flat);
        return writeFile(path, header("visutwin-viz vector field", binary), body, error);
    }

    bool writeVtk(const std::string& path, const TensorField3D& t, const bool binary,
        const std::string& name, std::string* error)
    {
        using namespace detail_vtk;
        if (!t.valid()) { if (error) *error = "the tensor field is not valid"; return false; }
        std::vector<uint8_t> body;
        std::ostringstream h;
        h.precision(9);
        structuredPoints(h, t.dims, t.domain);
        h << "POINT_DATA " << t.values.size() << "\nTENSORS " << arrayName(name, {}, "tensors") << " float\n";
        line(body, h.str());
        std::vector<float> flat;
        flat.reserve(t.values.size() * 9);
        for (const auto& v : t.values) {
            const auto m = tensor::toMatrix(v);
            flat.insert(flat.end(), m.begin(), m.end());
        }
        std::string unused;
        floats(unused, body, binary, flat);
        return writeFile(path, header("visutwin-viz tensor field", binary), body, error);
    }

    bool writeVtk(const std::string& path, const UnstructuredScalarField3D& g, const bool binary,
        const std::string& name, std::string* error)
    {
        using namespace detail_vtk;
        if (!g.valid()) { if (error) *error = "the grid is not valid"; return false; }
        std::vector<uint8_t> body;
        // Doubles only where the grid has an origin, so plain grids are written as before.
        const bool far = g.domain.origin != Vec3d{};
        line(body, "DATASET UNSTRUCTURED_GRID\nPOINTS " + std::to_string(g.positions.size()) + (far ? " double\n" : " float\n"));
        std::string unused;
        if (far) {
            std::vector<double> flat;
            for (const auto& p : g.positions) {
                const Vec3d at = g.domain.toGlobal(p);
                flat.insert(flat.end(), at.begin(), at.end());
            }
            doubles(body, binary, flat);
        } else {
            std::vector<float> flat;
            for (const auto& p : g.positions) flat.insert(flat.end(), p.begin(), p.end());
            floats(unused, body, binary, flat);
        }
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
