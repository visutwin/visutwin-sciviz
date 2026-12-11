// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
#include "volumeFiles.h"
#include "inflate.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <sstream>

#include "../types/gridHelpers3d.h"

namespace vis::io
{
    namespace detail_volumeFiles
    {
        // The largest volume a reader allocates: 2^31 samples (8 GiB of float).
        constexpr size_t kMaxSamples = size_t{1} << 31;

        inline void setGeometry(Volume3D& v, const Vec3i& dims, const Domain3D& domain)
        {
            v.dims = dims;
            v.domain = domain;
            for (int a = 0; a < 3; ++a) {
                v.spacing[a] = (domain.max[a] - domain.min[a]) / float(std::max(dims[a] - 1, 1));
            }
        }

        inline std::optional<SampleType> nrrdType(std::string t)
        {
            for (auto& c : t) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (t == "float") return SampleType::Float32;
            if (t == "double") return SampleType::Float64;
            if (t == "uchar" || t == "unsigned char" || t == "uint8" || t == "uint8_t") return SampleType::UInt8;
            if (t == "signed char" || t == "int8" || t == "int8_t") return SampleType::Int8;
            if (t == "short" || t == "short int" || t == "signed short" || t == "signed short int" || t == "int16" || t == "int16_t")
                return SampleType::Int16;
            if (t == "ushort" || t == "unsigned short" || t == "unsigned short int" || t == "uint16" || t == "uint16_t")
                return SampleType::UInt16;
            if (t == "int" || t == "signed int" || t == "int32" || t == "int32_t") return SampleType::Int32;
            if (t == "uint" || t == "unsigned int" || t == "uint32" || t == "uint32_t") return SampleType::UInt32;
            return std::nullopt;
        }

        /// "(1,0,0)" or "(1, 0, 0)" as three floats.
        inline std::optional<Vec3f> vector(std::string_view s)
        {
            s = trim(s);
            if (s.size() < 2 || s.front() != '(' || s.back() != ')') return std::nullopt;
            std::string inner(s.substr(1, s.size() - 2));
            for (auto& c : inner) if (c == ',') c = ' ';
            std::istringstream in(inner);
            Vec3f v;
            if (!(in >> v[0] >> v[1] >> v[2])) return std::nullopt;
            return v;
        }

        /// The three "(x,y,z)" tuples of a NRRD `space directions` value, spaces inside them or not.
        inline std::optional<std::array<Vec3f, 3>> vectors(std::string_view s)
        {
            std::array<Vec3f, 3> out;
            for (auto& v : out) {
                s = trim(s);
                const size_t close = s.find(')');
                if (close == std::string_view::npos) return std::nullopt;
                const auto one = vector(s.substr(0, close + 1));
                if (!one) return std::nullopt;
                v = *one;
                s.remove_prefix(close + 1);
            }
            if (!trim(s).empty()) return std::nullopt;
            return out;
        }

        /// Where a header's detached data file is: under the header's own folder, or nowhere.
        inline std::optional<std::string> besideHeader(const std::string& headerPath, const std::string& name)
        {
            const std::filesystem::path p = std::filesystem::path(name).lexically_normal();
            // A header is untrusted: it may not name /etc/passwd or ../../anything.
            if (p.empty() || p.is_absolute() || p.has_root_path() || *p.begin() == "..") return std::nullopt;
            return (std::filesystem::path(headerPath).parent_path() / p).string();
        }

        /// Reverses the samples along `axis`.
        inline void flipAxis(Volume3D& v, const int axis)
        {
            const size_t n[3] = {size_t(v.dims[0]), size_t(v.dims[1]), size_t(v.dims[2])};
            const size_t stride[3] = {1, n[0], n[0] * n[1]};
            size_t c[3];
            for (c[2] = 0; c[2] < n[2]; ++c[2]) {
                for (c[1] = 0; c[1] < n[1]; ++c[1]) {
                    for (c[0] = 0; c[0] < n[0]; ++c[0]) {
                        if (c[axis] >= n[axis] / 2) continue;
                        const size_t i = c[0] + c[1] * stride[1] + c[2] * stride[2];
                        std::swap(v.data[i], v.data[i + (n[axis] - 1 - 2 * c[axis]) * stride[axis]]);
                    }
                }
            }
        }

        /// The samples in `bytes` from `offset` into the volume (raw or text).
        inline std::string fill(Volume3D& v, const std::vector<uint8_t>& bytes, const size_t offset, const SampleType type,
            const bool bigEndian, const bool text)
        {
            const size_t count = v.data.size();
            if (text) {
                std::istringstream in(std::string(bytes.begin() + std::ptrdiff_t(std::min(offset, bytes.size())), bytes.end()));
                for (size_t i = 0; i < count; ++i) {
                    double x;
                    if (!(in >> x)) return "the text data holds fewer than " + std::to_string(count) + " samples";
                    v.data[i] = float(x);
                }
                return {};
            }
            const size_t need = count * sampleSize(type);
            if (offset > bytes.size() || bytes.size() - offset < need) {
                return "the data needs " + std::to_string(need) + " bytes; the file has " +
                       std::to_string(offset > bytes.size() ? 0 : bytes.size() - offset);
            }
            for (size_t i = 0; i < count; ++i) {
                v.data[i] = readSample(bytes.data() + offset, i, type, bigEndian);
            }
            return {};
        }

        inline void finish(Volume3D& v)
        {
            v.markMissing([](const float x) { return !std::isfinite(x); });
            v.touch();
        }
    }

    Result<Volume3D> readRawVolume(const std::string& path, const RawVolumeLayout& layout)
    {
        using namespace detail_volumeFiles;
        const auto count = product(layout.dims[0], layout.dims[1], layout.dims[2], kMaxSamples);
        if (!count) return Result<Volume3D>::fail("raw volume dims must be positive (and under 2^31 samples)");
        const auto bytes = readFile(path);
        if (!bytes) return Result<Volume3D>::fail("cannot read " + path);
        // Checked before allocating anything the size of the volume.
        if (bytes->size() < layout.headerBytes || bytes->size() - layout.headerBytes < *count * sampleSize(layout.type)) {
            return Result<Volume3D>::fail(path + " is shorter than the layout's " + std::to_string(*count * sampleSize(layout.type)) +
                                          " bytes of samples");
        }
        auto v = std::make_shared<Volume3D>();
        setGeometry(*v, layout.dims, layout.domain);
        v->data.resize(*count);
        if (auto why = fill(*v, *bytes, layout.headerBytes, layout.type, layout.bigEndian, false); !why.empty()) {
            return Result<Volume3D>::fail(why);
        }
        finish(*v);
        return {v, {}};
    }

    Result<Volume3D> readInviwoDat(const std::string& path)
    {
        using namespace detail_volumeFiles;
        using R = Result<Volume3D>;
        const auto file = readFile(path);
        if (!file) return R::fail("cannot read " + path);
        // A header is a few hundred bytes of text; anything long or binary is some other .dat.
        if (file->size() > (size_t{1} << 20) || std::find(file->begin(), file->end(), uint8_t{0}) != file->end()) {
            return R::fail(path + " is not an Inviwo .dat header");
        }

        std::string rawFile, formatName, valueName, valueUnit;
        std::array<std::string, 3> axisNames, axisUnits;
        long long sizes[3] = {0, 0, 0};
        bool bigEndian = false;
        long long byteOffset = 0;
        std::optional<Vec3f> spacing, offset;
        std::optional<Vec3f> basis[3];
        std::optional<std::pair<double, double>> dataRange, valueRange;

        std::istringstream lines(std::string(file->begin(), file->end()));
        for (std::string line; std::getline(lines, line);) {
            const std::string_view whole = trim(line);
            if (whole.empty() || whole.front() == '#') continue;
            const size_t colon = whole.find(':');
            if (colon == std::string_view::npos) continue;
            std::string key(trim(whole.substr(0, colon)));
            for (auto& c : key) c = char(std::tolower(static_cast<unsigned char>(c)));
            const std::string value(trim(whole.substr(colon + 1)));
            std::istringstream in(value);
            auto three = [&](std::optional<Vec3f>& out) {
                Vec3f v;
                if (in >> v[0] >> v[1] >> v[2]) out = v;
                return out.has_value();
            };
            auto two = [&](std::optional<std::pair<double, double>>& out) {
                double a, b;
                if (in >> a >> b) out = std::pair{a, b};
                return out.has_value();
            };
            bool read = true;
            if (key == "rawfile" || key == "objectfilename") {
                rawFile = value;
            } else if (key == "resolution" || key == "dimensions") {
                read = static_cast<bool>(in >> sizes[0] >> sizes[1] >> sizes[2]);
            } else if (key == "format") {
                formatName = value;
            } else if (key == "byteorder") {
                std::string order = value;
                for (auto& c : order) c = char(std::tolower(static_cast<unsigned char>(c)));
                bigEndian = order == "bigendian";
            } else if (key == "byteoffset") {
                read = static_cast<bool>(in >> byteOffset) && byteOffset >= 0;
            } else if (key == "compression") {
                std::string how = value;
                for (auto& c : how) c = char(std::tolower(static_cast<unsigned char>(c)));
                if (how != "off") return R::fail("compressed Inviwo .dat volumes are not read (Compression: " + value + ")");
            } else if (key == "sequences") {
                int count = 1;
                in >> count;
                if (count > 1) return R::fail("Inviwo .dat volume sequences are not read (" + value + " volumes in one file)");
            } else if (key == "spacing" || key == "slicethickness") {
                read = three(spacing);
            } else if (key == "basisvector1") {
                read = three(basis[0]);
            } else if (key == "basisvector2") {
                read = three(basis[1]);
            } else if (key == "basisvector3") {
                read = three(basis[2]);
            } else if (key == "offset") {
                read = three(offset);
            } else if (key == "datarange") {
                read = two(dataRange);
            } else if (key == "valuerange") {
                read = two(valueRange);
            } else if (key == "valuename") {
                valueName = value;
            } else if (key == "valueunit") {
                valueUnit = value;
            } else if (key == "axisnames") {
                in >> axisNames[0] >> axisNames[1] >> axisNames[2];
            } else if (key == "axisunits") {
                in >> axisUnits[0] >> axisUnits[1] >> axisUnits[2];
            } else if (key.size() == 9 && key.starts_with("axis") && key[4] >= '1' && key[4] <= '3' &&
                       (key.ends_with("name") || key.ends_with("unit"))) {
                (key.ends_with("name") ? axisNames : axisUnits)[size_t(key[4] - '1')] = value;
            }
            if (!read) return R::fail("unreadable Inviwo .dat line: " + line);
        }
        if (rawFile.empty()) return R::fail(path + " names no raw file (Rawfile); not an Inviwo .dat header");

        std::string format = formatName;
        for (auto& c : format) c = char(std::toupper(static_cast<unsigned char>(c)));
        std::optional<SampleType> type;
        if (format == "UINT8" || format == "UCHAR") type = SampleType::UInt8;
        else if (format == "INT8" || format == "CHAR") type = SampleType::Int8;
        else if (format == "UINT16" || format == "USHORT" || format == "USHORT_12") type = SampleType::UInt16;
        else if (format == "INT16" || format == "SHORT") type = SampleType::Int16;
        else if (format == "UINT32" || format == "UINT") type = SampleType::UInt32;
        else if (format == "INT32" || format == "INT") type = SampleType::Int32;
        else if (format == "FLOAT32" || format == "FLOAT") type = SampleType::Float32;
        else if (format == "FLOAT64" || format == "DOUBLE") type = SampleType::Float64;
        if (!type) {
            return R::fail("unsupported Inviwo .dat format '" + formatName + "' (one scalar channel of 8, 16 or 32-bit integers or 32 or 64-bit floats)");
        }
        // The 12-bit samples of older files fill 0 to 4095 of their 16 bits.
        if (format == "USHORT_12" && !dataRange) dataRange = std::pair{0.0, 4095.0};

        const auto count = product(sizes[0], sizes[1], sizes[2], kMaxSamples);
        if (!count) return R::fail("Inviwo .dat resolution must be positive (and under 2^31 samples)");

        // Box from basis vectors, else spacing * resolution, else a unit cube; centred unless offset.
        const Vec3i dims{int(sizes[0]), int(sizes[1]), int(sizes[2])};
        Vec3f extent{1, 1, 1};
        if (basis[0] && basis[1] && basis[2]) {
            for (int a = 0; a < 3; ++a) {
                const Vec3f& b = *basis[a];
                extent[a] = b[a];
                const float off = std::abs(b[(a + 1) % 3]) + std::abs(b[(a + 2) % 3]);
                if (!(extent[a] > 0.0f) || off > 1e-6f * extent[a]) {
                    return R::fail("Inviwo .dat basis vectors are not axis-aligned; a Volume3D's axes are the world's");
                }
            }
        } else if (spacing) {
            for (int a = 0; a < 3; ++a) {
                extent[a] = (*spacing)[a] * float(dims[a]);
                if (!(extent[a] > 0.0f)) return R::fail("Inviwo .dat spacing must be positive");
            }
        }
        Domain3D domain;
        for (int a = 0; a < 3; ++a) {
            domain.min[a] = offset ? (*offset)[a] : -0.5f * extent[a];
            domain.max[a] = domain.min[a] + extent[a];
        }

        const auto beside = besideHeader(path, rawFile);
        if (!beside) return R::fail("the Inviwo .dat raw file must be beside its header, not at " + rawFile);
        const std::string& rawPath = *beside;
        const auto raw = readFile(rawPath);
        if (!raw) return R::fail("cannot read the Inviwo .dat raw file " + rawPath);
        auto v = std::make_shared<Volume3D>();
        setGeometry(*v, dims, domain);
        // fill() checks the raw file's length before anything is read from it.
        const size_t need = *count * sampleSize(*type);
        if (size_t(byteOffset) > raw->size() || raw->size() - size_t(byteOffset) < need) {
            return R::fail(rawPath + " is shorter than the header's " + std::to_string(need) + " bytes of samples");
        }
        v->data.resize(*count);
        if (auto why = fill(*v, *raw, size_t(byteOffset), *type, bigEndian, false); !why.empty()) return R::fail(why);

        // Map the stored data range onto the value range.
        if (dataRange && valueRange && dataRange->second != dataRange->first) {
            const double scale = (valueRange->second - valueRange->first) / (dataRange->second - dataRange->first);
            for (float& x : v->data) {
                x = float(valueRange->first + (double(x) - dataRange->first) * scale);
            }
        }
        v->quantity = valueName;
        v->unit = valueUnit;
        v->axisNames = axisNames;
        v->axisUnits = axisUnits;
        finish(*v);
        return {v, {}};
    }

    Result<Volume3D> readNrrd(const std::string& path)
    {
        using namespace detail_volumeFiles;
        using R = Result<Volume3D>;
        const auto file = readFile(path);
        if (!file) return R::fail("cannot read " + path);
        const std::vector<uint8_t>& bytes = *file;

        // Header ends at the first empty line (or EOF for a detached .nhdr).
        size_t pos = 0;
        auto nextLine = [&](std::string& line) {
            if (pos >= bytes.size()) return false;
            const size_t end = std::min(bytes.size(), size_t(std::find(bytes.begin() + std::ptrdiff_t(pos), bytes.end(), '\n') - bytes.begin()));
            line.assign(bytes.begin() + std::ptrdiff_t(pos), bytes.begin() + std::ptrdiff_t(end));
            pos = std::min(bytes.size(), end + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            return true;
        };
        std::string line;
        if (!nextLine(line) || line.rfind("NRRD000", 0) != 0) return R::fail(path + " is not a NRRD file");

        std::optional<SampleType> type;
        int dimension = 0;
        long long sizes[3] = {0, 0, 0};
        std::string encoding = "raw", dataFile;
        bool bigEndian = false, haveEndian = false;
        Vec3f spacing{1, 1, 1}, origin{0, 0, 0};
        Vec3d originD{0, 0, 0};
        bool flipped[3] = {false, false, false};   // axes whose space direction is negative
        size_t byteSkip = 0;
        std::string content, sampleUnits;
        while (nextLine(line)) {
            if (line.empty()) break;
            if (line[0] == '#') continue;
            const size_t colon = line.find(':');
            if (colon == std::string::npos) return R::fail("malformed NRRD header line: " + line);
            if (colon + 1 < line.size() && line[colon + 1] == '=') continue;   // key/value pair
            std::string field(trim(std::string_view(line).substr(0, colon)));
            for (auto& c : field) c = char(std::tolower(static_cast<unsigned char>(c)));
            const std::string value(trim(std::string_view(line).substr(colon + 1)));
            std::istringstream in(value);
            if (field == "type") {
                type = nrrdType(value);
                if (!type) return R::fail("unsupported NRRD type: " + value);
            } else if (field == "dimension") {
                in >> dimension;
            } else if (field == "sizes") {
                in >> sizes[0] >> sizes[1] >> sizes[2];
            } else if (field == "encoding") {
                encoding = value;
            } else if (field == "endian") {
                bigEndian = value == "big";
                haveEndian = true;
            } else if (field == "spacings") {
                in >> spacing[0] >> spacing[1] >> spacing[2];
            } else if (field == "space directions") {
                const auto directions = vectors(value);
                if (!directions) return R::fail("unreadable NRRD space directions: " + value);
                const Vec3f* da = &(*directions)[0];
                const Vec3f* db = da + 1;
                const Vec3f* dc = da + 2;
                spacing = {vecmath::length(*da), vecmath::length(*db), vecmath::length(*dc)};
                if (!(spacing[0] > 0.0f && spacing[1] > 0.0f && spacing[2] > 0.0f)) return R::fail("a NRRD space direction has no length: " + value);
                // A rotated or sheared grid cannot be a Volume3D, whose axes are the world's.
                const bool aligned = std::abs((*da)[1]) + std::abs((*da)[2]) <= 1e-6f * spacing[0] &&
                                     std::abs((*db)[0]) + std::abs((*db)[2]) <= 1e-6f * spacing[1] &&
                                     std::abs((*dc)[0]) + std::abs((*dc)[1]) <= 1e-6f * spacing[2];
                if (!aligned) return R::fail("NRRD space directions are not axis-aligned; a Volume3D's axes are the world's");
                for (int a = 0; a < 3; ++a) flipped[a] = (*directions)[size_t(a)][a] < 0.0f;
            } else if (field == "space origin") {
                const auto o = vector(value);
                if (!o) return R::fail("unreadable NRRD space origin: " + value);
                origin = *o;
                // Again in doubles: the floats lose a map projection's metres.
                std::string numbers = value;
                std::replace_if(numbers.begin(), numbers.end(), [](const char c) { return c == '(' || c == ')' || c == ','; }, ' ');
                std::istringstream(numbers) >> originD[0] >> originD[1] >> originD[2];
            } else if (field == "data file" || field == "datafile") {
                dataFile = value;
            } else if (field == "byte skip" || field == "byteskip") {
                long long skip = 0;
                in >> skip;
                if (skip < 0) return R::fail("NRRD byte skip -1 (from the end) is not supported");
                byteSkip = size_t(skip);
            } else if (field == "content") {
                content = value;
            } else if (field == "sample units" || field == "sampleunits") {
                sampleUnits = value;
            }
        }
        if (!type) return R::fail("the NRRD header has no type");
        if (dimension != 3) return R::fail("only 3D NRRD volumes are read (dimension " + std::to_string(dimension) + ")");
        const auto count = product(sizes[0], sizes[1], sizes[2], kMaxSamples);
        if (!count) return R::fail("NRRD sizes must be positive (and under 2^31 samples)");
        std::string enc = encoding;
        for (auto& c : enc) c = char(std::tolower(static_cast<unsigned char>(c)));
        const bool text = enc == "txt" || enc == "text" || enc == "ascii";
        const bool gzip = enc == "gzip" || enc == "gz";
        if (enc == "bzip2" || enc == "bz2") {
            return R::fail("NRRD " + encoding + " encoding is not supported; save it raw or gzip");
        }
        if (!text && !gzip && enc != "raw") return R::fail("unsupported NRRD encoding: " + encoding);
        if (!text && sampleSize(*type) > 1 && !haveEndian) return R::fail("the NRRD header has no endian for multi-byte samples");

        std::vector<uint8_t> detached;
        const std::vector<uint8_t>* data = &bytes;
        size_t offset = pos;
        if (!dataFile.empty()) {
            const auto beside = besideHeader(path, dataFile);
            if (!beside) return R::fail("the NRRD data file must be beside its header, not at " + dataFile);
            const std::string& dataPath = *beside;
            auto d = readFile(dataPath);
            if (!d) return R::fail("cannot read the NRRD data file " + dataPath);
            detached = std::move(*d);
            data = &detached;
            offset = 0;
        }
        std::vector<uint8_t> inflated;
        if (gzip) {
            // The header's sizes say how much it holds: allocated only for a stream that could, at
            // deflate's best of about 1032 to 1.
            if (byteSkip != 0) return R::fail("an NRRD byte skip in gzip data is not supported");
            const size_t packed = data->size() - std::min(offset, data->size());
            const size_t need = *count * sampleSize(*type);
            if (packed < 18 || need / 1032 > packed) return R::fail("the NRRD gzip data is too short for its " + std::to_string(need) + " bytes");
            inflated.resize(need);
            if (const std::string why = Inflater(data->data() + offset, packed, inflated.data(), need).runGzip(); !why.empty()) {
                return R::fail("the NRRD data: " + why);
            }
            data = &inflated;
            offset = 0;
        }
        offset += byteSkip;
        if (!text && (offset > data->size() || data->size() - offset < *count * sampleSize(*type))) {
            return R::fail("the NRRD data is shorter than its " + std::to_string(*count * sampleSize(*type)) + " bytes");
        }
        // A text sample takes a digit and a separator: checked before allocating, as above.
        if (text && (data->size() - std::min(offset, data->size()) + 1) / 2 < *count) {
            return R::fail("the NRRD text data is too short for its " + std::to_string(*count) + " samples");
        }

        auto v = std::make_shared<Volume3D>();
        const Vec3i dims{int(sizes[0]), int(sizes[1]), int(sizes[2])};
        Domain3D domain{origin, origin};
        for (int a = 0; a < 3; ++a) {
            // A negative direction counts down from the origin: its last sample is the box's min.
            if (flipped[a]) domain.min[a] = origin[a] - spacing[a] * float(dims[a] - 1);
            domain.max[a] = domain.min[a] + spacing[a] * float(dims[a] - 1);
            if (dims[a] == 1) domain.max[a] = origin[a] + spacing[a];   // a single sample still spans its spacing
        }
        // Far from zero, the box is moved to start there and the place kept in doubles.
        if (const Domain3D far = gridDomain(originD, {double(spacing[0]), double(spacing[1]), double(spacing[2])}, dims);
            far.origin != Vec3d{0.0, 0.0, 0.0}) {
            for (size_t a = 0; a < 3; ++a) {
                domain.min[a] -= origin[a];
                domain.max[a] -= origin[a];
            }
            domain.origin = originD;
        }
        setGeometry(*v, dims, domain);
        v->data.resize(*count);
        if (auto why = fill(*v, *data, offset, *type, bigEndian, text); !why.empty()) return R::fail(why);
        for (int a = 0; a < 3; ++a) if (flipped[a]) flipAxis(*v, a);
        v->quantity = content;
        v->unit = sampleUnits;
        finish(*v);
        return {v, {}};
    }

    bool writeNrrd(const std::string& path, const Volume3D& v, std::string* error)
    {
        if (!v.valid()) {
            if (error) *error = "the volume is not valid";
            return false;
        }
        std::ostringstream head;
        head.precision(9);
        Vec3f spacing;
        for (int a = 0; a < 3; ++a) {
            spacing[a] = (v.domain.max[a] - v.domain.min[a]) / float(std::max(v.dims[a] - 1, 1));
        }
        head << "NRRD0004\n# written by visutwin-viz\ntype: float\ndimension: 3\nspace dimension: 3\n"
             << "sizes: " << v.dims[0] << ' ' << v.dims[1] << ' ' << v.dims[2] << '\n'
             << "space directions: (" << spacing[0] << ",0,0) (0," << spacing[1] << ",0) (0,0," << spacing[2] << ")\n"
             << "space origin: (";
        {
            const Vec3d first = v.domain.globalMin();
            head.precision(v.domain.origin == Vec3d{0.0, 0.0, 0.0} ? 9 : 17);
            head << first[0] << ',' << first[1] << ',' << first[2] << ")\n";
            head.precision(9);
        }
        head << "encoding: raw\nendian: little\n";
        // A header line ends at its newline, so one inside a name cannot be written.
        auto oneLine = [](std::string s) {
            std::replace_if(s.begin(), s.end(), [](const char c) { return c == '\n' || c == '\r'; }, ' ');
            return s;
        };
        if (!v.quantity.empty()) head << "content: " << oneLine(v.quantity) << '\n';
        if (!v.unit.empty()) head << "sample units: " << oneLine(v.unit) << '\n';
        head << '\n';
        std::vector<uint8_t> body;
        body.reserve(v.data.size() * 4);
        for (size_t i = 0; i < v.data.size(); ++i) {
            appendFloat(body, v.isMissing(i) ? std::numeric_limits<float>::quiet_NaN() : v.data[i], false);
        }
        return writeFile(path, head.str(), body, error);
    }
}
