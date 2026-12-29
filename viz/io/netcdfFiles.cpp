// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 26.12.2026
//
#include "netcdfFiles.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <numbers>
#include <optional>
#include <new>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

#include <netcdf.h>

#include "../algorithms/columnVolume.h"
#include "../algorithms/parallel.h"
#include "../algorithms/resampleGrid3d.h"
#include "../algorithms/volumeOverview.h"

namespace vis::io
{
    namespace
    {
        constexpr size_t kMaxSamples = size_t{1} << 31;     // as the other volume readers
        constexpr size_t kMaxStreamedSamples = size_t{1} << 38;   // when read in parts
        constexpr size_t kChunkCacheBytes = size_t{256} << 20;     // at most, of each variable read in parts
        constexpr size_t kMaxSteps = size_t{1} << 24;
        constexpr size_t kMaxVariables = 100'000;
        constexpr size_t kMaxText = size_t{1} << 16;
        constexpr size_t kSlabSamples = size_t{1} << 22;    // read at a time
        constexpr size_t kUnpackAtOnce = size_t{1} << 17;   // samples, at least, for each thread
        constexpr size_t kMaxSlabSamples = size_t{1} << 27;
        constexpr size_t kUnquestionedSamples = size_t{1} << 26;
        constexpr double kMaxCompression = 4096.0;
        constexpr int kMaxGroupDepth = 32;
        constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

        /// Taken in the order it is asked for.
        class FairMutex
        {
        public:
            void lock() { take(true); }

            /// After everyone else, while `patient`: a step read ahead leaves a view its bricks. A turn
            /// every kPatience all the same.
            void lockLast(const std::atomic<bool>& patient)
            {
                std::unique_lock lock(_mutex);
                const auto until = Clock::now() + kPatience;
                while (patient && Clock::now() < until) {
                    const bool idle = _next == _serving;
                    if (idle && Clock::now() >= _left + kQuiet) break;
                    _turn.wait_until(lock, idle ? std::min(until, _left + kQuiet) : until);
                }
                lock.unlock();
                take(false);
            }

            void unlock()
            {
                {
                    const std::lock_guard lock(_mutex);
                    ++_serving;
                    if (_hurried) _left = Clock::now();
                }
                _turn.notify_all();
            }

        private:
            using Clock = std::chrono::steady_clock;
            static constexpr std::chrono::milliseconds kPatience{200}, kQuiet{3};   // between a view's reads

            void take(const bool hurried)
            {
                std::unique_lock lock(_mutex);
                const uint64_t ticket = _next++;
                _turn.wait(lock, [&] { return ticket == _serving; });
                _hurried = hurried;
            }

            std::mutex _mutex;
            std::condition_variable _turn;
            uint64_t _next = 0, _serving = 0;
            bool _hurried = false;
            Clock::time_point _left{};
        };

        // Never destroyed: volumes let go of, and threads still reading, as the program exits use it.
        FairMutex& libraryMutex = *new FairMutex;
        bool libraryEnded = false;      // under the lock

        /// The library shuts down in an exit handler of its own. One registered after it runs before:
        /// it lets a read finish, and no other begins.
        void endBeforeLibrary()
        {
            static const int registered = std::atexit([] {
                const std::lock_guard lock(libraryMutex);
                libraryEnded = true;
            });
            (void)registered;
        }

        struct Failure : std::runtime_error
        {
            using std::runtime_error::runtime_error;
        };

        void need(const int status, const std::string& doing)
        {
            if (status != NC_NOERR) throw Failure(doing + ": " + nc_strerror(status));
        }

        /// Walks a classic file's header: netcdf-c crashes on counts too large to allocate.
        /// Any other file passes.
        class ClassicHeader
        {
        public:
            ClassicHeader(const std::string& path, const uintmax_t bytes) : _in(path, std::ios::binary), _left(bytes) {}

            [[nodiscard]] bool plausible()
            {
                char magic[4] = {};
                if (!_in.read(magic, 4) || magic[0] != 'C' || magic[1] != 'D' || magic[2] != 'F') return true;
                const int version = magic[3];
                if (version != 1 && version != 2 && version != 5) return true;   // refused by the library
                _left -= 4;
                _wide = version == 5;
                number(_wide);   // the record count
                const uint64_t dims = list(10);
                for (uint64_t i = 0; i < dims && _good; ++i) {
                    name();
                    number(_wide);
                }
                attributes();
                const uint64_t vars = list(11);
                for (uint64_t i = 0; i < vars && _good; ++i) {
                    name();
                    const uint64_t rank = count(_wide ? 8 : 4);
                    for (uint64_t d = 0; d < rank && _good; ++d) _good = number(_wide) < dims && _good;
                    attributes();
                    number(false);            // type
                    number(_wide);            // size
                    number(version != 1);     // offset
                }
                return _good;
            }

        private:
            uint64_t number(const bool wide)
            {
                unsigned char b[8] = {};
                const unsigned n = wide ? 8 : 4;
                if (!_good || _left < n || !_in.read(reinterpret_cast<char*>(b), n)) {
                    _good = false;
                    return 0;
                }
                _left -= n;
                uint64_t v = 0;
                for (unsigned i = 0; i < n; ++i) v = v << 8 | b[i];
                return v;
            }

            /// A count of items that take at least `each` bytes, so no more than fit the file.
            uint64_t count(const uint64_t each)
            {
                const uint64_t n = number(_wide);
                if (n > _left / each) _good = false;
                return _good ? n : 0;
            }

            uint64_t list(const uint64_t tag)
            {
                const uint64_t found = number(false), n = count(8);
                if (found != tag && (found != 0 || n != 0)) _good = false;
                return _good ? n : 0;
            }

            void skip(const uint64_t n)
            {
                const uint64_t padded = (n + 3) / 4 * 4;
                if (!_good || padded > _left || !_in.seekg(std::streamoff(padded), std::ios::cur)) {
                    _good = false;
                    return;
                }
                _left -= padded;
            }

            void name() { skip(count(1)); }

            void attributes()
            {
                static constexpr uint64_t sizes[] = {0, 1, 1, 2, 4, 4, 8, 1, 2, 4, 8, 8};   // by nc_type
                const uint64_t n = list(12);
                for (uint64_t i = 0; i < n && _good; ++i) {
                    name();
                    const uint64_t type = number(false);
                    if (type < 1 || type > 11) _good = false;
                    if (_good) skip(count(sizes[type]) * sizes[type]);
                }
            }

            std::ifstream _in;
            uint64_t _left;
            bool _wide = false, _good = true;
        };

        class File
        {
        public:
            explicit File(const std::string& path)
            {
                if (libraryEnded) throw Failure("cannot read " + path + ": the program is exiting");
                std::error_code ec;
                if (!std::filesystem::is_regular_file(path, ec)) throw Failure("cannot read " + path);
                bytes = std::filesystem::file_size(path, ec);
                if (ec) throw Failure("cannot read " + path);
                if (!ClassicHeader(path, bytes).plausible()) throw Failure("cannot open " + path + ": a damaged header");
                // Absolute, so that the library cannot take the name for a URL and go online.
                need(nc_open(std::filesystem::absolute(path).string().c_str(), NC_NOWRITE, &id), "cannot open " + path);
                endBeforeLibrary();
            }
            ~File() { if (!libraryEnded) nc_close(id); }
            File(const File&) = delete;
            File& operator=(const File&) = delete;

            int id = -1;
            uintmax_t bytes = 0;
        };

        struct Variable
        {
            int group = -1, id = -1;
            std::string name;
        };

        std::string text(const int group, const int var, const char* name)
        {
            nc_type type = NC_NAT;
            size_t length = 0;
            if (nc_inq_att(group, var, name, &type, &length) != NC_NOERR || length == 0 || length > kMaxText) return {};
            std::string out;
            if (type == NC_CHAR) {
                out.resize(length);
                if (nc_get_att_text(group, var, name, out.data()) != NC_NOERR) return {};
            } else if (type == NC_STRING) {
                std::vector<char*> strings(length, nullptr);
                if (nc_get_att_string(group, var, name, strings.data()) != NC_NOERR) return {};
                if (strings[0]) out = strings[0];
                nc_free_string(length, strings.data());
            }
            out.resize(std::min(out.size(), out.find('\0')));
            return std::string(trim(out));
        }

        /// Empty when the attribute is missing or no list of numbers.
        std::vector<double> numbers(const int group, const int var, const char* name)
        {
            nc_type type = NC_NAT;
            size_t length = 0;
            if (nc_inq_att(group, var, name, &type, &length) != NC_NOERR || length == 0 || length > 1024 ||
                type == NC_CHAR || type >= NC_STRING) {
                return {};
            }
            std::vector<double> out(length);
            if (nc_get_att_double(group, var, name, out.data()) != NC_NOERR) return {};
            return out;
        }

        std::string lower(std::string s)
        {
            for (auto& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
            return s;
        }

        nc_type typeOf(const Variable& v)
        {
            nc_type type = NC_NAT;
            need(nc_inq_vartype(v.group, v.id, &type), "variable '" + v.name + "'");
            return type;
        }

        bool numeric(const nc_type type) { return type > NC_NAT && type != NC_CHAR && type < NC_STRING; }

        std::vector<int> dimsOf(const Variable& v)
        {
            int count = 0;
            need(nc_inq_varndims(v.group, v.id, &count), "variable '" + v.name + "'");
            std::vector<int> ids(static_cast<size_t>(count));
            if (count > 0) need(nc_inq_vardimid(v.group, v.id, ids.data()), "variable '" + v.name + "'");
            return ids;
        }

        void collect(const int group, const std::string& prefix, const int depth, std::vector<Variable>& out)
        {
            int count = 0;
            need(nc_inq_varids(group, &count, nullptr), "cannot list the variables");
            std::vector<int> ids(static_cast<size_t>(count));
            if (count > 0) need(nc_inq_varids(group, nullptr, ids.data()), "cannot list the variables");
            char name[NC_MAX_NAME + 1] = {};
            for (const int id : ids) {
                need(nc_inq_varname(group, id, name), "cannot list the variables");
                if (out.size() >= kMaxVariables) throw Failure("more than " + std::to_string(kMaxVariables) + " variables");
                out.push_back({group, id, prefix + name});
            }
            need(nc_inq_grps(group, &count, nullptr), "cannot list the groups");
            if (count == 0) return;
            if (depth >= kMaxGroupDepth) throw Failure("groups are nested too deeply");
            ids.assign(static_cast<size_t>(count), 0);
            need(nc_inq_grps(group, nullptr, ids.data()), "cannot list the groups");
            for (const int id : ids) {
                need(nc_inq_grpname(id, name), "cannot list the groups");
                collect(id, prefix + name + "/", depth + 1, out);
            }
        }

        std::vector<Variable> variablesOf(const File& file)
        {
            std::vector<Variable> out;
            collect(file.id, "", 0, out);
            return out;
        }

        // ── Values ──────────────────────────────────────────────────────

        /// From stored to physical values, by the variable's attributes. Missing is NaN.
        class Unpacker
        {
        public:
            Unpacker(const Variable& v, const int fileId) : _float(typeOf(v) == NC_FLOAT)
            {
                const nc_type type = typeOf(v);
                if (lower(text(v.group, v.id, "_Unsigned")) == "true") {
                    _wrap = type == NC_BYTE ? 256.0 : type == NC_SHORT ? 65536.0 : type == NC_INT ? 4294967296.0 : 0.0;
                }
                const auto fill = numbers(v.group, v.id, "_FillValue");
                _missing = numbers(v.group, v.id, "missing_value");
                _missing.insert(_missing.end(), fill.begin(), fill.end());
                if (fill.empty()) {
                    if (const auto value = defaultFill(type, fileId)) _missing.push_back(*value);
                }
                for (double& m : _missing) m = stored(m);

                if (const auto range = numbers(v.group, v.id, "valid_range"); range.size() == 2) {
                    _low = stored(range[0]);
                    _high = stored(range[1]);
                } else {
                    if (const auto low = numbers(v.group, v.id, "valid_min"); low.size() == 1) _low = stored(low[0]);
                    if (const auto high = numbers(v.group, v.id, "valid_max"); high.size() == 1) _high = stored(high[0]);
                }
                if (const auto scale = numbers(v.group, v.id, "scale_factor"); scale.size() == 1) _scale = scale[0];
                if (const auto offset = numbers(v.group, v.id, "add_offset"); offset.size() == 1) _offset = offset[0];
            }

            [[nodiscard]] double operator()(double value) const
            {
                value = stored(value);
                if (!(value >= _low && value <= _high)) return kNaN;
                for (const double m : _missing) if (value == m) return kNaN;
                return value * _scale + _offset;
            }

            /// A row of the file's own numbers, `out` going up or down.
            template <class T>
            void row(const T* in, const size_t count, float* out, const ptrdiff_t step) const
            {
                if constexpr (std::is_same_v<T, float>) {
                    if (step == 1 && _wrap == 0.0 && _scale == 1.0 && _offset == 0.0) {
                        const float low = float(_low), high = float(_high), none = std::numeric_limits<float>::quiet_NaN();
                        for (size_t i = 0; i < count; ++i) out[i] = in[i] >= low && in[i] <= high ? in[i] : none;
                        for (const double m : _missing) {
                            const float missing = float(m);
                            for (size_t i = 0; i < count; ++i) out[i] = in[i] == missing ? none : out[i];
                        }
                        return;
                    }
                }
                for (size_t i = 0; i < count; ++i, out += step) *out = float((*this)(double(in[i])));
            }

        private:
            /// An attribute may be a double beside float data: both as floats, or 1e20 matches nothing.
            [[nodiscard]] double stored(const double value) const
            {
                if (_wrap > 0.0 && value < 0.0) return value + _wrap;
                return _float ? double(float(value)) : value;
            }

            /// What the netCDF library leaves where nothing was written. Not in plain HDF5 files,
            /// where 65535 is a sample like any other.
            static std::optional<double> defaultFill(const nc_type type, const int fileId)
            {
                if (type == NC_FLOAT) return NC_FILL_FLOAT;
                if (type == NC_DOUBLE) return NC_FILL_DOUBLE;
                int format = 0;
                size_t length = 0;
                nc_type attribute = NC_NAT;
                const bool classic = nc_inq_format(fileId, &format) == NC_NOERR &&
                                     format != NC_FORMAT_NETCDF4 && format != NC_FORMAT_NETCDF4_CLASSIC;
                if (!classic && nc_inq_att(fileId, NC_GLOBAL, "_NCProperties", &attribute, &length) != NC_NOERR) return std::nullopt;
                switch (type) {   // bytes have none by convention
                case NC_SHORT: return double(NC_FILL_SHORT);
                case NC_USHORT: return double(NC_FILL_USHORT);
                case NC_INT: return double(NC_FILL_INT);
                case NC_UINT: return double(NC_FILL_UINT);
                case NC_INT64: return double(NC_FILL_INT64);
                case NC_UINT64: return double(NC_FILL_UINT64);
                default: return std::nullopt;
                }
            }

            bool _float;
            double _wrap = 0.0;   // 2^bits for signed integers that hold unsigned ones
            std::vector<double> _missing;
            double _low = -std::numeric_limits<double>::infinity(), _high = std::numeric_limits<double>::infinity();
            double _scale = 1.0, _offset = 0.0;
        };

        // ── Dimensions ──────────────────────────────────────────────────

        enum class Role : uint8_t { None, X, Y, Z, Time };

        struct Dim
        {
            int id = -1;
            std::string name;
            size_t length = 0;
            std::optional<Variable> coordinate;
            Role role = Role::None;
            std::string unit;
        };

        bool oneOf(const std::string& s, const std::initializer_list<const char*> names)
        {
            return std::any_of(names.begin(), names.end(), [&](const char* n) { return s == n; });
        }

        bool isPressure(const std::string& unit)
        {
            return oneOf(lower(unit), {"pa", "hpa", "kpa", "bar", "mbar", "dbar", "decibar", "millibar", "millibars"});
        }

        Role roleOf(const Dim& dim)
        {
            if (dim.coordinate) {
                const auto att = [&](const char* name) { return lower(text(dim.coordinate->group, dim.coordinate->id, name)); };
                const std::string axis = att("axis"), standard = att("standard_name"), unit = lower(dim.unit);
                if (axis == "x") return Role::X;
                if (axis == "y") return Role::Y;
                if (axis == "z") return Role::Z;
                if (axis == "t") return Role::Time;
                if (oneOf(standard, {"longitude", "grid_longitude", "projection_x_coordinate"})) return Role::X;
                if (oneOf(standard, {"latitude", "grid_latitude", "projection_y_coordinate"})) return Role::Y;
                if (standard == "time" || unit.find(" since ") != std::string::npos) return Role::Time;
                if (oneOf(unit, {"degrees_east", "degree_east", "degrees_e", "degree_e"})) return Role::X;
                if (oneOf(unit, {"degrees_north", "degree_north", "degrees_n", "degree_n"})) return Role::Y;
                if (!att("positive").empty() || isPressure(unit)) return Role::Z;
            }
            std::string name = lower(dim.name);
            if (name.ends_with("_stag")) name.resize(name.size() - 5);
            while (name.size() > 1 && (std::isdigit(static_cast<unsigned char>(name.back())) || name.back() == '_')) name.pop_back();
            if (oneOf(name, {"x", "lon", "longitude", "west_east", "nx", "xc", "easting"})) return Role::X;
            if (oneOf(name, {"y", "lat", "latitude", "south_north", "ny", "yc", "northing"})) return Role::Y;
            if (oneOf(name, {"z", "lev", "level", "levels", "plev", "pressure", "depth", "height", "altitude", "bottom_top", "nz", "zc"}))
                return Role::Z;
            if (oneOf(name, {"t", "nt", "date", "year", "month", "day", "hour", "season"}) || name.ends_with("time")) return Role::Time;
            return Role::None;
        }

        /// The one-dimensional variable named as the dimension, from the variable's group upwards.
        std::optional<Variable> coordinateOf(int group, const int dim, const std::string& name)
        {
            for (int depth = 0; depth <= kMaxGroupDepth; ++depth) {
                Variable v{group, -1, name};
                if (nc_inq_varid(group, name.c_str(), &v.id) == NC_NOERR) {
                    const auto ids = dimsOf(v);
                    if (ids.size() == 1 && ids[0] == dim && numeric(typeOf(v))) return v;
                }
                if (nc_inq_grp_parent(group, &group) != NC_NOERR) break;
            }
            return std::nullopt;
        }

        Dim describeDim(const Variable& v, const int id)
        {
            Dim d;
            d.id = id;
            char name[NC_MAX_NAME + 1] = {};
            need(nc_inq_dim(v.group, id, name, &d.length), "a dimension of '" + v.name + "'");
            d.name = name;
            d.coordinate = coordinateOf(v.group, id, d.name);
            if (d.coordinate) d.unit = text(d.coordinate->group, d.coordinate->id, "units");
            d.role = roleOf(d);
            return d;
        }

        std::vector<Dim> describeDims(const Variable& v)
        {
            std::vector<Dim> out;
            for (const int id : dimsOf(v)) out.push_back(describeDim(v, id));
            return out;
        }

        /// "xi_rho" of "xi_u": what ROMS calls the same axis at the cells' centres. Empty when the
        /// name is of no such pattern.
        std::string romsCentre(const std::string& name)
        {
            for (const char* end : {"_u", "_v", "_w", "_psi", "_rho"}) {
                if (name.size() > std::strlen(end) && name.ends_with(end)) return name.substr(0, name.size() - std::strlen(end)) + "_rho";
            }
            return {};
        }

        /// How a variable's dimensions make a field: at most three along axes, the rest at one index.
        struct Plan
        {
            std::vector<Dim> dims;
            std::vector<size_t> index;                   ///< Of the dimensions not along an axis.
            std::array<int, 3> axis{-1, -1, -1};         ///< The dimension along x, y and z.
            int time = -1;
            std::string error;

            [[nodiscard]] int axisOf(const int dim) const
            {
                for (int a = 0; a < 3; ++a) if (axis[size_t(a)] == dim) return a;
                return -1;
            }
        };

        std::string dimList(const std::vector<Dim>& dims)
        {
            std::string out;
            for (const Dim& d : dims) out += (out.empty() ? "" : ", ") + d.name + " = " + std::to_string(d.length);
            return "(" + out + ")";
        }

        /// `component`: a dimension of vector components, and the one to read.
        Plan planOf(const Variable& v, const NetcdfSelection& select, const std::optional<std::pair<int, size_t>>& component = {})
        {
            Plan p;
            p.dims = describeDims(v);
            p.index.assign(p.dims.size(), 0);
            const std::string what = "variable '" + v.name + "' " + dimList(p.dims);

            for (const auto& [name, index] : select.at) {
                if (std::none_of(p.dims.begin(), p.dims.end(), [&](const Dim& d) { return d.name == name; })) {
                    p.error = what + " has no dimension '" + name + "'";
                    return p;
                }
            }
            std::vector<int> spatial;
            for (int i = 0; i < int(p.dims.size()); ++i) {
                const Dim& d = p.dims[size_t(i)];
                if (d.length == 0) {
                    p.error = what + " is empty";
                    return p;
                }
                if (component && component->first == i) {
                    p.index[size_t(i)] = component->second;
                } else if (const auto at = select.at.find(d.name); at != select.at.end()) {
                    p.index[size_t(i)] = at->second;
                    if (at->second >= d.length) {
                        p.error = what + " has no index " + std::to_string(at->second) + " along '" + d.name + "'";
                        return p;
                    }
                } else if (d.role == Role::Time && p.time < 0) {
                    p.time = i;
                    p.index[size_t(i)] = select.step;
                } else {
                    spatial.push_back(i);
                }
            }
            const size_t steps = p.time < 0 ? 1 : p.dims[size_t(p.time)].length;
            if (select.step >= steps) {
                p.error = what + " has " + std::to_string(steps) + " step(s), no step " + std::to_string(select.step);
                return p;
            }
            // More than three: those of one sample say nothing, first the ones with no role.
            for (const bool any : {false, true}) {
                for (auto it = spatial.begin(); it != spatial.end() && spatial.size() > 3;) {
                    const Dim& d = p.dims[size_t(*it)];
                    it = d.length == 1 && (any || d.role == Role::None) ? spatial.erase(it) : it + 1;
                }
            }
            if (spatial.size() < 2) {
                p.error = what + " is not a field of two or three axes";
                return p;
            }
            if (spatial.size() > 3) {
                p.error = what + " has more than three axes: pick an index along the others";
                return p;
            }
            std::vector<int> unplaced;
            for (const int i : spatial) {
                const Role role = p.dims[size_t(i)].role;
                const int a = role == Role::X ? 0 : role == Role::Y ? 1 : role == Role::Z ? 2 : -1;
                if (a >= 0 && p.axis[size_t(a)] < 0) p.axis[size_t(a)] = i;
                else unplaced.push_back(i);
            }
            for (auto it = unplaced.rbegin(); it != unplaced.rend(); ++it) {
                *std::find(p.axis.begin(), p.axis.end(), -1) = *it;
            }
            return p;
        }

        // ── Reading ─────────────────────────────────────────────────────

        /// The chunk sizes, empty when not chunked. Throws when the file cannot hold `samples`:
        /// HDF5 leaves unwritten data out, so a small file can declare any size.
        std::vector<size_t> checkedChunks(const Variable& v, const size_t samples, const File& file)
        {
            int storage = NC_CONTIGUOUS;
            std::vector<size_t> chunks(dimsOf(v).size(), 1);
            if (nc_inq_var_chunking(v.group, v.id, &storage, chunks.data()) != NC_NOERR) storage = NC_CONTIGUOUS;
            size_t sampleBytes = 1;
            need(nc_inq_type(v.group, typeOf(v), nullptr, &sampleBytes), "variable '" + v.name + "'");
            const double most = double(file.bytes) * (storage == NC_CHUNKED ? kMaxCompression : 1.0);
            if (samples > kUnquestionedSamples && (storage == NC_CHUNKED || storage == NC_CONTIGUOUS) &&
                double(samples) * double(sampleBytes) > most) {
                throw Failure("variable '" + v.name + "' declares far more data than the file holds");
            }
            if (storage != NC_CHUNKED) chunks.clear();
            return chunks;
        }

        std::vector<double> readCoordinate(const Dim& dim, const File& file)
        {
            const Variable& v = *dim.coordinate;
            (void)checkedChunks(v, dim.length, file);
            std::vector<double> out(dim.length);
            const size_t start = 0;
            need(nc_get_vara_double(v.group, v.id, &start, &dim.length, out.data()), "coordinates '" + v.name + "'");
            const Unpacker unpack(v, file.id);
            for (double& x : out) x = unpack(x);
            return out;
        }

        struct Grid
        {
            Vec3i dims{1, 1, 1};
            std::vector<double> axes[3];              ///< Ascending.
            std::array<bool, 3> flipped{};
            bool even = true;

            [[nodiscard]] size_t count() const { return size_t(dims[0]) * size_t(dims[1]) * size_t(dims[2]); }
        };

        /// Every step the same to a thousandth, or for `floats` to their rounding.
        bool evenlySpaced(const std::vector<double>& c, const bool floats)
        {
            if (c.size() < 2) return true;
            const double step = (c.back() - c.front()) / double(c.size() - 1);
            const double rounding = floats ? 1.2e-7 * std::max(std::abs(c.front()), std::abs(c.back())) : 0.0;
            for (size_t i = 0; i < c.size(); ++i) {
                if (std::abs(c[i] - (c.front() + step * double(i))) > std::max(1.0e-3 * step, rounding)) return false;
            }
            return true;
        }

        Grid gridOf(const Plan& p, const bool coordinates, const File& file, const size_t maxSamples = kMaxSamples)
        {
            Grid g;
            long long n[3] = {1, 1, 1};
            for (size_t a = 0; a < 3; ++a) {
                if (p.axis[a] < 0) continue;
                const size_t length = p.dims[size_t(p.axis[a])].length;
                if (length > size_t(std::numeric_limits<int>::max())) throw Failure("the variable is over 2^31 samples");
                n[a] = static_cast<long long>(length);
            }
            if (!product(n[0], n[1], n[2], maxSamples)) {
                throw Failure(maxSamples > kMaxSamples ? "the variable is over 2^38 samples"
                                                       : "the variable is over 2^31 samples: set maxSamples to read it in parts");
            }
            for (size_t a = 0; a < 3; ++a) {
                g.dims[a] = int(n[a]);
                auto& c = g.axes[a];
                const Dim* dim = p.axis[a] < 0 ? nullptr : &p.dims[size_t(p.axis[a])];
                if (!dim || !dim->coordinate || !coordinates) {
                    c.resize(size_t(n[a]));
                    for (size_t i = 0; i < c.size(); ++i) c[i] = double(i);
                    continue;
                }
                c = readCoordinate(*dim, file);
                // Longitudes that pass the date line start again from the other side.
                if (dim->role == Role::X && lower(dim->unit).starts_with("degree")) {
                    for (size_t i = 1; i < c.size(); ++i) {
                        if (c[i - 1] - c[i] > 180.0 && c[i] + 360.0 > c[i - 1]) c[i] += 360.0;
                    }
                }
                if (c.size() > 1 && c.front() > c.back()) {
                    std::reverse(c.begin(), c.end());
                    g.flipped[a] = true;
                }
                bool ascending = std::isfinite(c.front());
                for (size_t i = 1; i < c.size(); ++i) ascending = ascending && std::isfinite(c[i]) && c[i] > c[i - 1];
                if (!ascending) {
                    throw Failure("the coordinates '" + dim->name + "' neither rise nor fall throughout: read with coordinates = false");
                }
                g.even = g.even && evenlySpaced(c, typeOf(*dim->coordinate) == NC_FLOAT);
            }
            return g;
        }

        /// A variable over any of a plan's axes: constant along those it does not have.
        struct Term
        {
            std::vector<double> data;
            size_t stride[3] = {0, 0, 0};

            [[nodiscard]] double at(const size_t i, const size_t j, const size_t k) const
            {
                return data[i * stride[0] + j * stride[1] + k * stride[2]];
            }
        };

        /// The variable of a name, from a group upwards.
        std::optional<Variable> nearest(int group, const std::string& name)
        {
            for (int depth = 0; depth <= kMaxGroupDepth; ++depth) {
                Variable v{group, -1, name};
                if (nc_inq_varid(group, name.c_str(), &v.id) == NC_NOERR && numeric(typeOf(v))) return v;
                if (nc_inq_grp_parent(group, &group) != NC_NOERR) break;
            }
            return std::nullopt;
        }

        /// For each axis, whether a plan's samples stand between those of the terms read for it;
        /// nothing while no term varies along it.
        using Between = std::array<std::optional<bool>, 3>;

        /// Nothing when it varies along a dimension the plan does not have. With `between`, one at
        /// ROMS's cell centres will do for samples at its cells' sides, if all terms agree.
        std::optional<Term> readTerm(const Variable& v, const Plan& p, const File& file, Between* between = nullptr)
        {
            const auto ids = dimsOf(v);
            std::vector<size_t> start(ids.size(), 0), count(ids.size(), 1);
            Term out;
            size_t total = 1;
            for (size_t n = ids.size(); n-- > 0;) {
                auto dim = std::find_if(p.dims.begin(), p.dims.end(), [&](const Dim& d) { return d.id == ids[n]; });
                size_t length = 0;
                char name[NC_MAX_NAME + 1] = {};
                need(nc_inq_dim(v.group, ids[n], name, &length), "variable '" + v.name + "'");
                if (dim == p.dims.end() && between) {
                    dim = std::find_if(p.dims.begin(), p.dims.end(), [&](const Dim& d) {
                        const int a = p.axisOf(int(&d - p.dims.data()));
                        return (a == 0 || a == 1) && romsCentre(d.name) == name && (length == d.length || length == d.length + 1);
                    });
                }
                if (dim == p.dims.end()) {
                    if (length != 1) return std::nullopt;
                    continue;
                }
                const int at = int(dim - p.dims.begin()), a = p.axisOf(at);
                if (length == 0) return std::nullopt;
                if (a < 0) {
                    start[n] = p.index[size_t(at)];
                    continue;
                }
                if (out.stride[a] != 0 || length > kMaxSamples / total) return std::nullopt;
                if (between) {
                    auto& agreed = (*between)[size_t(a)];
                    if (agreed.value_or(length != dim->length) != (length != dim->length)) return std::nullopt;
                    agreed = length != dim->length;
                }
                count[n] = length;
                out.stride[a] = total;
                total *= length;
            }
            (void)checkedChunks(v, total, file);
            out.data.resize(total);
            need(nc_get_vara_double(v.group, v.id, start.data(), count.data(), out.data.data()), "variable '" + v.name + "'");
            const Unpacker unpack(v, file.id);
            for (double& x : out.data) x = unpack(x);
            return out;
        }

        std::vector<std::string> words(const std::string& s)
        {
            std::vector<std::string> out;
            std::istringstream in(s);
            for (std::string w; in >> w;) out.push_back(w);
            return out;
        }

        /// Heights or pressures by a CF formula (conventions, appendix D).
        class Levels
        {
        public:
            /// Of the plan's z dimension; nothing without a formula known here and all its terms.
            static std::optional<Levels> of(const Plan& p, const File& file)
            {
                if (p.axis[2] < 0 || !p.dims[size_t(p.axis[2])].coordinate) return std::nullopt;
                const Variable& z = *p.dims[size_t(p.axis[2])].coordinate;
                const std::string standard = lower(text(z.group, z.id, "standard_name"));
                Levels out;
                const char* height = "depth";   // the term with the levels' unit
                if (standard == "ocean_sigma_coordinate") out._formula = Formula::OceanSigma;
                else if (standard == "ocean_s_coordinate_g1") out._formula = Formula::OceanS1;
                else if (standard == "ocean_s_coordinate_g2") out._formula = Formula::OceanS2;
                else if (standard == "atmosphere_hybrid_sigma_pressure_coordinate") {
                    out._formula = Formula::HybridPressure;
                    height = "ps";
                } else return std::nullopt;

                const auto list = words(text(z.group, z.id, "formula_terms"));
                for (size_t i = 0; i + 1 < list.size(); i += 2) {
                    if (!list[i].ends_with(':')) return std::nullopt;
                    const auto v = nearest(z.group, list[i + 1]);
                    auto term = v ? readTerm(*v, p, file, &out._between) : std::nullopt;
                    if (!term) return std::nullopt;
                    const std::string name = list[i].substr(0, list[i].size() - 1);
                    if (name == height) out.unit = text(v->group, v->id, "units");
                    const auto known = std::find(kTerms.begin(), kTerms.end(), name);
                    if (known != kTerms.end()) out._terms[size_t(known - kTerms.begin())] = std::move(*term);
                }
                const auto all = [&](const std::initializer_list<TermId> ids) {
                    return std::all_of(ids.begin(), ids.end(), [&](const TermId id) { return out._terms[id].has_value(); });
                };
                bool complete = false;
                switch (out._formula) {
                case Formula::OceanSigma: complete = all({Sigma, Eta, Depth}); break;
                case Formula::OceanS1:
                case Formula::OceanS2: complete = all({S, C, Eta, Depth, DepthC}); break;
                case Formula::HybridPressure: complete = all({B, Ps}) && (all({Ap}) || all({A, P0})); break;
                }
                if (!complete) return std::nullopt;
                out.pressure = out._formula == Formula::HybridPressure;
                return out;
            }

            [[nodiscard]] double at(const size_t i, const size_t j, const size_t k) const
            {
                const size_t di = _between[0].value_or(false), dj = _between[1].value_or(false);
                if (di + dj == 0) return centre(i, j, k);
                if (di + dj == 1) return 0.5 * (centre(i, j, k) + centre(i + di, j + dj, k));
                return 0.25 * (centre(i, j, k) + centre(i + di, j, k) + centre(i, j + dj, k) + centre(i + di, j + dj, k));
            }

            std::string unit;
            bool pressure = false;

        private:
            [[nodiscard]] double centre(const size_t i, const size_t j, const size_t k) const
            {
                const auto term = [&](const TermId id) { return _terms[id]->at(i, j, k); };
                if (_formula == Formula::HybridPressure) return (_terms[Ap] ? term(Ap) : term(A) * term(P0)) + term(B) * term(Ps);
                const double depth = term(Depth);
                double eta = term(Eta);
                if (std::isnan(eta)) eta = 0.0;   // on land
                if (_formula == Formula::OceanSigma) return eta + term(Sigma) * (depth + eta);
                const double s = term(S), c = term(C), critical = term(DepthC);
                if (_formula == Formula::OceanS1) {
                    const double level = critical * s + (depth - critical) * c;
                    return level + eta * (1.0 + level / depth);
                }
                return eta + (eta + depth) * (critical * s + depth * c) / (critical + depth);
            }

            enum TermId : uint8_t { Sigma, Eta, Depth, S, C, DepthC, A, B, Ap, P0, Ps };
            static constexpr std::array<std::string_view, 11> kTerms{"sigma", "eta", "depth", "s", "C", "depth_c", "a", "b", "ap", "p0", "ps"};
            enum class Formula : uint8_t { OceanSigma, OceanS1, OceanS2, HybridPressure };
            Formula _formula = Formula::OceanSigma;
            std::array<std::optional<Term>, kTerms.size()> _terms;
            Between _between;
        };

        /// Longitudes made continuous where the grid passes the date line. A grid around a pole
        /// cannot be: there the points along the cut lose their position.
        void joinLongitudes(std::vector<double>& x, const size_t nx, const size_t ny)
        {
            std::vector<double> joined = x;
            const auto near = [](const double value, const double to) {
                return std::isfinite(value) && std::isfinite(to) ? value - 360.0 * std::round((value - to) / 360.0) : value;
            };
            double row = kNaN;
            for (size_t j = 0; j < ny; ++j) {
                double last = row;
                bool first = true;
                for (size_t i = 0; i < nx; ++i) {
                    double& value = joined[j * nx + i];
                    if (!std::isfinite(value)) continue;
                    value = near(value, last);
                    last = value;
                    if (first) row = value;
                    first = false;
                }
            }
            const auto torn = [&](const std::vector<double>& v, const size_t a, const size_t b) { return std::abs(v[a] - v[b]) > 180.0; };
            bool whole = true;
            for (size_t i = nx; i < joined.size() && whole; ++i) whole = !torn(joined, i, i - nx);
            if (whole) {
                x = std::move(joined);
                return;
            }
            for (double& value : x) value = near(value, 0.0);
            std::vector<size_t> cut;
            for (size_t j = 0; j < ny; ++j) {
                for (size_t i = 0; i < nx; ++i) {
                    const size_t n = j * nx + i;
                    if ((i > 0 && torn(x, n, n - 1)) || (j > 0 && torn(x, n, n - nx))) cut.push_back(n);
                }
            }
            for (const size_t n : cut) x[n] = kNaN;
        }

        /// Reads boxes of a variable's grid, x fastest; missing samples are NaN.
        class Samples
        {
        public:
            Samples(const Variable& v, const Plan& p, const Grid& g, const File& file)
                : _v(v), _start(p.index), _dims(g.dims), _flipped(g.flipped), _chunks(checkedChunks(v, g.count(), file)), _type(typeOf(v)), _unpack(v, file.id)
            {
                withType([&]<class T>(T) { _bytes = sizeof(T); });
                for (int i = 0; i < int(p.dims.size()); ++i) if (p.axisOf(i) >= 0) _along.push_back({size_t(i), size_t(p.axisOf(i))});
            }

            void read(const Vec3i& first, const Vec3i& count, const std::span<float> out) const
            {
                (void)read(first, count, out.data(), {size_t(count[0]), size_t(count[0]) * size_t(count[1])}, [](const auto& fetch) { fetch(); return true; });
            }

            /// As read(), in boxes of whole chunks and about kSlabSamples, each by itself under `turn`.
            template <class Turn>
            [[nodiscard]] bool readInTurns(const Vec3i& first, const Vec3i& count, const std::span<float> out, const Turn& turn) const
            {
                const size_t row = size_t(count[0]), slice = row * size_t(count[1]);
                const auto pieces = [&](const size_t a, const size_t samples) {   // where each ends, of `samples` a slice
                    std::vector<int> ends;
                    size_t chunk = 1;
                    for (const Along& along : _along) if (along.axis == a) chunk = chunkAlong(along);
                    const int end = first[a] + count[a];
                    for (int at = first[a], last = at; at < end; last = at) {
                        while (at < end && (at == last || size_t(at - last) * samples < kSlabSamples)) {
                            const int in = int(size_t(_flipped[a] ? _dims[a] - at : at) % chunk);   // cut where the file's chunks end
                            at = std::min(end, at + (_flipped[a] ? (in == 0 ? int(chunk) : in) : int(chunk) - in));
                        }
                        ends.push_back(at);
                    }
                    return ends;
                };
                int z = first[2];
                for (const int zEnd : pieces(2, slice)) {
                    int y = first[1];
                    for (const int yEnd : pieces(1, row * size_t(zEnd - z))) {
                        float* const to = out.data() + size_t(z - first[2]) * slice + size_t(y - first[1]) * row;
                        if (!read({first[0], y, z}, {count[0], yEnd - y, zEnd - z}, to, {row, slice}, turn)) return false;
                        y = yEnd;
                    }
                    z = zEnd;
                }
                return true;
            }

            /// So that neighbouring bricks, or layers, do not unpack a chunk they share again. Only the
            /// first handle on a variable has a say in it: later ones, of other steps too, share its cache.
            void keepChunks() const
            {
                if (!_chunks.empty()) (void)nc_set_var_chunk_cache(_v.group, _v.id, kChunkCacheBytes, 4099, 0.75f);
            }

            /// Slices along z in a chunk; 1 when not chunked.
            [[nodiscard]] int slabDepth() const
            {
                for (const Along& along : _along) if (along.axis == 2) return int(chunkAlong(along));
                return 1;
            }

        private:
            struct Along { size_t dim, axis; };   // in the file's order, slowest first

            /// Whole chunks at a time: a compressed one is otherwise inflated again for every layer. Only
            /// the library's part is under `turn`. `apart` are the rows and slices of `out`.
            template <class Turn>
            [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, float* const out, const std::array<size_t, 2>& apart, const Turn& turn) const
            {
                const ptrdiff_t stride[3] = {1, ptrdiff_t(apart[0]), ptrdiff_t(apart[1])};
                std::vector<size_t> start = _start, size(_start.size(), 1);
                for (const auto& [dim, a] : _along) {
                    start[dim] = size_t(_flipped[a] ? _dims[a] - first[a] - count[a] : first[a]);
                    size[dim] = size_t(count[a]);
                }
                const size_t slow = _along[0].dim, begin = start[slow], end = begin + size[slow];
                const size_t layer = size_t(count[0]) * size_t(count[1]) * size_t(count[2]) / size[slow];
                const size_t chunk = chunkAlong(_along[0]);
                const size_t thick = std::min(chunk * std::max<size_t>(1, kSlabSamples / layer / chunk), std::max<size_t>(1, kMaxSlabSamples / layer));
                const auto place = [&](const size_t k, const size_t i) {   // of index i along the k-th axis in the file
                    const size_t a = _along[k].axis;
                    return ptrdiff_t(_flipped[a] ? size_t(count[a]) - 1 - i : i) * stride[a];
                };
                const bool three = _along.size() == 3;
                const size_t rows = three ? size[_along[1].dim] : 1, last = _along.size() - 1, columns = size[_along[last].dim];
                const ptrdiff_t step = _flipped[_along[last].axis] ? -stride[_along[last].axis] : stride[_along[last].axis];
                std::unique_ptr<std::byte[]> slab;
                for (size_t at = begin, room = 0; at < end; at += size[slow]) {
                    start[slow] = at;
                    size[slow] = std::min(thick < chunk ? at + thick : at / chunk * chunk + thick, end) - at;
                    if (size[slow] > room) {
                        room = size[slow];
                        slab = std::make_unique_for_overwrite<std::byte[]>(room * layer * _bytes);
                    }
                    if (!turn([&] { need(nc_get_vara(_v.group, _v.id, start.data(), size.data(), slab.get()), "variable '" + _v.name + "'"); })) return false;
                    withType([&]<class T>(T) {
                        const T* const in = reinterpret_cast<const T*>(slab.get());
                        parallelFor(size[slow] * rows, [&](const size_t n) {
                            const size_t i = n / rows, j = n % rows;
                            _unpack.row(in + n * columns, columns, out + place(0, at - begin + i) + (three ? place(1, j) : 0) + place(last, 0), step);
                        }, std::max<size_t>(1, kUnpackAtOnce / columns));
                    });
                }
                return true;
            }

            /// Calls `body` with a value of the type the file's numbers are read as: their own.
            template <class Body>
            void withType(const Body& body) const
            {
                switch (_type) {
                case NC_BYTE: return body(static_cast<signed char>(0));
                case NC_UBYTE: return body(static_cast<unsigned char>(0));
                case NC_SHORT: return body(short{0});
                case NC_USHORT: return body(static_cast<unsigned short>(0));
                case NC_INT: return body(0);
                case NC_UINT: return body(0u);
                case NC_INT64: return body(0ll);
                case NC_UINT64: return body(0ull);
                case NC_FLOAT: return body(0.0f);
                default: return body(0.0);
                }
            }

            [[nodiscard]] size_t chunkAlong(const Along& along) const
            {
                return _chunks.empty() ? 1 : std::clamp<size_t>(_chunks[along.dim], 1, size_t(_dims[along.axis]));
            }

            Variable _v;
            std::vector<size_t> _start;
            Vec3i _dims;
            std::array<bool, 3> _flipped;
            std::vector<size_t> _chunks;
            nc_type _type;
            size_t _bytes = 0;      // of a number in the file
            Unpacker _unpack;
            std::vector<Along> _along;
        };

        /// WRF's heights: of the geopotential, whose levels stand between the cells' centres.
        struct Geopotential
        {
            Samples change, base;

            /// At the centres from `first` on.
            template <class Turn>
            [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, const std::span<double> out, const Turn& turn) const
            {
                constexpr double gravity = 9.81;   // WRF's own
                const size_t layer = size_t(count[0]) * size_t(count[1]);
                std::vector<float> a(layer * (size_t(count[2]) + 1)), b(a.size());
                const Vec3i levels{count[0], count[1], count[2] + 1};
                if (!change.readInTurns(first, levels, a, turn) || !base.readInTurns(first, levels, b, turn)) return false;
                const auto height = [&](const size_t i) { return (double(a[i]) + b[i]) / gravity; };
                for (size_t i = 0; i < out.size(); ++i) out[i] = 0.5 * (height(i) + height(i + layer));
                return true;
            }
        };

        /// Places a field by two-dimensional coordinates, a formula for its levels, or both.
        struct Columns
        {
            Term x, y;
            std::vector<double> levels;          ///< Without a formula.
            std::optional<Levels> formula;
            std::optional<Geopotential> geopotential;
            std::optional<Term> heights;         ///< The geopotential's, once read.
            bool down = false;                   ///< Levels count downwards; a formula tells itself.
            std::array<bool, 3> staggered{};     ///< Samples stand between these positions.
            std::optional<Term> sine, cosine;    ///< Of the angle from the grid's y to north.
            std::array<std::string, 3> names, units;   ///< Empty where the dimension's own hold.

            [[nodiscard]] double z(const size_t i, const size_t j, const size_t k) const 
            {
                return formula ? formula->at(i, j, k) : heights ? heights->at(i, j, k) : levels[k];
            }
        };

        /// Of the variable of a name, when it varies along just the plan's x, y and z.
        std::optional<Samples> samplesOn(const char* name, const Plan& p, const File& file, const int group)
        {
            const auto v = nearest(group, name);
            if (!v) return std::nullopt;
            Plan own;
            Grid g;
            for (const int id : dimsOf(*v)) {
                const auto dim = std::find_if(p.dims.begin(), p.dims.end(), [&](const Dim& d) { return d.id == id; });
                if (dim == p.dims.end()) return std::nullopt;
                const int at = int(dim - p.dims.begin()), a = p.axisOf(at);
                if (a >= 0) {
                    own.axis[size_t(a)] = int(own.dims.size());
                    g.dims[size_t(a)] = int(dim->length);
                }
                own.index.push_back(p.index[size_t(at)]);
                own.dims.push_back(*dim);
            }
            if (std::find(own.axis.begin(), own.axis.end(), -1) != own.axis.end()) return std::nullopt;
            return Samples(*v, own, g, file);
        }

        /// WRF output, which does not follow the CF conventions: XLONG and XLAT, heights from the
        /// geopotential, soil depths from ZS. All at the cells' centres.
        std::optional<Columns> wrfColumns(const Variable& v, const Plan& p, const File& file)
        {
            Columns out;
            Plan centres = p;
            const auto length = [&](const int a) { return centres.dims[size_t(centres.axis[size_t(a)])].length; };
            /// Turns an axis over `name` or its staggered form into the former.
            const auto centred = [&](const size_t a, const std::string& name) {
                Dim& d = centres.dims[size_t(centres.axis[a])];
                if (d.name == name) return true;
                Dim c;
                c.name = name;
                if (d.name != name + "_stag" || nc_inq_dimid(v.group, name.c_str(), &c.id) != NC_NOERR ||
                    nc_inq_dimlen(v.group, c.id, &c.length) != NC_NOERR || c.length + 1 != d.length) return false;
                d = c;
                out.staggered[a] = true;
                return true;
            };
            if (!centred(0, "west_east") || !centred(1, "south_north") || length(0) < 2 || length(1) < 2) return std::nullopt;
            const auto read = [&](const char* name, const Plan& plan) {
                const auto c = nearest(v.group, name);
                return c ? readTerm(*c, plan, file) : std::nullopt;
            };
            const auto flat = [](const std::optional<Term>& t) { return t && t->stride[0] && t->stride[1] && !t->stride[2]; };
            auto x = read("XLONG", centres), y = read("XLAT", centres);
            if (!flat(x) || !flat(y)) return std::nullopt;
            joinLongitudes(x->data, length(0), length(1));   // rows of x: WRF's order
            out.x = std::move(*x);
            out.y = std::move(*y);
            out.names = {"XLONG", "XLAT", ""};
            out.units = {"degree_east", "degree_north", ""};
            out.sine = read("SINALPHA", centres);
            out.cosine = read("COSALPHA", centres);
            if (!flat(out.sine) || !flat(out.cosine)) out.sine.reset();

            if (centres.axis[2] < 0) {
                out.levels = {0.0};
                return out;
            }
            const std::string vertical = centres.dims[size_t(centres.axis[2])].name;
            if (centred(2, "bottom_top") && length(2) > 1) {
                // The geopotential is that of the levels between the centres.
                Plan full = centres;
                Dim& d = full.dims[size_t(full.axis[2])];
                d.name = "bottom_top_stag";
                if (nc_inq_dimid(v.group, d.name.c_str(), &d.id) == NC_NOERR && nc_inq_dimlen(v.group, d.id, &d.length) == NC_NOERR &&
                    d.length == length(2) + 1) {
                    const auto change = samplesOn("PH", full, file, v.group), base = samplesOn("PHB", full, file, v.group);
                    if (change && base) {
                        out.geopotential.emplace(*change, *base);
                        out.names[2] = "height";
                        out.units[2] = "m";
                        return out;
                    }
                }
            } else if (vertical == "soil_layers_stag") {
                const auto depth = read("ZS", centres);
                if (depth && depth->stride[2] && !depth->stride[0] && !depth->stride[1] && std::is_sorted(depth->data.begin(), depth->data.end()) &&
                    depth->data.front() < depth->data.back()) {
                    out.levels = depth->data;
                    out.names[2] = "depth";
                    out.units[2] = "m";
                    out.down = true;
                    return out;
                }
            }
            for (size_t k = 0; k < length(2); ++k) out.levels.push_back(double(k));
            return out;
        }

        /// Samples between the positions averaged to them: one less along each staggered axis.
        void centre(const std::array<bool, 3>& staggered, Vec3i& dims, std::vector<float>& values)
        {
            const size_t step[3] = {1, size_t(dims[0]), size_t(dims[0]) * size_t(dims[1])};
            size_t beyond[3] = {0, 0, 0};
            for (size_t a = 0; a < 3; ++a) {
                if (!staggered[a]) continue;
                beyond[a] = step[a];
                --dims[a];
            }
            if (staggered == std::array<bool, 3>{}) return;
            size_t n = 0;   // written behind what is read
            for (size_t k = 0; k < size_t(dims[2]); ++k) for (size_t j = 0; j < size_t(dims[1]); ++j) for (size_t i = 0; i < size_t(dims[0]); ++i) {
                const size_t at = i + j * step[1] + k * step[2];
                float sum = 0.0f;
                for (int corner = 0; corner < 8; ++corner) {
                    sum += values[at + (corner & 1 ? beyond[0] : 0) + (corner & 2 ? beyond[1] : 0) + (corner & 4 ? beyond[2] : 0)];
                }
                values[n++] = sum / 8.0f;
            }
            values.resize(n);
        }

        void centre(const Columns& c, Grid& g, std::vector<float>& values)
        {
            centre(c.staggered, g.dims, values);
            for (size_t a = 0; a < 3; ++a) g.axes[a].resize(size_t(g.dims[a]));
        }

        /// Hours from the first of WRF's times, as 2000-01-24_12:00:00; empty when not so.
        std::vector<double> wrfTimes(const Variable& v, const Dim& time, std::string& unit)
        {
            int id = -1;
            if (nc_inq_varid(v.group, "Times", &id) != NC_NOERR) return {};
            const Variable t{v.group, id, "Times"};
            const auto dims = dimsOf(t);
            size_t width = 0;
            if (typeOf(t) != NC_CHAR || dims.size() != 2 || dims[0] != time.id || nc_inq_dimlen(v.group, dims[1], &width) != NC_NOERR ||
                width < 19 || width > 64) return {};
            std::string all(time.length * width, ' ');
            const size_t start[2] = {0, 0}, count[2] = {time.length, width};
            need(nc_get_vara_text(v.group, id, start, count, all.data()), "variable 'Times'");
            std::vector<double> out;
            for (size_t n = 0; n < time.length; ++n) {
                const std::string s = all.substr(n * width, 19);
                int y, mo, d, h, mi, sec;
                if (std::sscanf(s.c_str(), "%4d-%2d-%2d_%2d:%2d:%2d", &y, &mo, &d, &h, &mi, &sec) != 6) return {};
                const std::chrono::year_month_day day{std::chrono::year(y), std::chrono::month(unsigned(mo)), std::chrono::day(unsigned(d))};
                if (!day.ok()) return {};
                out.push_back(double(std::chrono::sys_days(day).time_since_epoch().count()) * 24.0 + h + mi / 60.0 + sec / 3600.0);
                if (n == 0) unit = "hours since " + s.substr(0, 10) + " " + s.substr(11);
            }
            const double first = out.empty() ? 0.0 : out[0];
            for (double& x : out) x -= first;
            return out;
        }

        /// Nothing when the dimensions' own coordinates do. May turn the plan's x, y and z round to
        /// the dimensions of the coordinates.
        std::optional<Columns> columnsOf(const Variable& v, Plan& p, const NetcdfSelection& select, const File& file)
        {
            if (!select.coordinates || p.axis[0] < 0 || p.axis[1] < 0) return std::nullopt;
            if (auto wrf = wrfColumns(v, p, file)) return wrf;
            Columns out;
            const auto own = [&](const size_t a) -> const Dim& { return p.dims[size_t(p.axis[a])]; };

            bool curved = false;
            std::optional<Variable> lon, lat;
            const auto look = [&](const std::string& names) {
                lon.reset();
                lat.reset();
                for (const std::string& name : words(names)) {
                    const auto c = nearest(v.group, name);
                    if (!c) continue;
                    const auto ids = dimsOf(*c);
                    if (ids.size() < 2 || !std::all_of(ids.begin(), ids.end(), [&](const int id) {
                            return std::any_of(p.dims.begin(), p.dims.end(), [&](const Dim& d) { return d.id == id; });
                        })) continue;
                    Dim as;
                    as.name = c->name;
                    as.coordinate = c;
                    as.unit = text(c->group, c->id, "units");
                    Role role = roleOf(as);
                    const std::string plain = lower(name);
                    if (role == Role::None && plain.starts_with("lon_")) role = Role::X;
                    if (role == Role::None && plain.starts_with("lat_")) role = Role::Y;
                    if (role == Role::X && !lon) lon = c;
                    if (role == Role::Y && !lat) lat = c;
                }
                return lon && lat;
            };
            // xarray lists those it could not give to a variable for the whole file.
            if (!look(text(v.group, v.id, "coordinates"))) look(text(file.id, NC_GLOBAL, "coordinates"));
            if (lon && lat) {
                // The two axes they vary along, the later one x.
                std::vector<int> along;
                for (const int id : dimsOf(*lon)) {
                    for (const int axis : p.axis) if (axis >= 0 && p.dims[size_t(axis)].id == id) along.push_back(axis);
                }
                // Coordinates that only number the cells give way, as those of tripolar ocean grids.
                const auto numbered = [&](const int axis) {
                    const Dim& d = p.dims[size_t(axis)];
                    return !d.coordinate || ((d.unit.empty() || d.unit == "1") && text(d.coordinate->group, d.coordinate->id, "standard_name").empty());
                };
                const bool plain = along.size() == 2 && numbered(along[0]) && numbered(along[1]);
                if (plain) {
                    Plan turned = p;
                    const auto [low, high] = std::minmax(along[0], along[1]);
                    int third = -1;
                    for (const int axis : p.axis) if (axis != low && axis != high) third = axis;
                    turned.axis = {high, low, third};
                    auto x = readTerm(*lon, turned, file), y = readTerm(*lat, turned, file);
                    const auto flat = [](const Term& t) { return t.stride[0] && t.stride[1] && !t.stride[2]; };
                    if (x && y && flat(*x) && flat(*y)) {
                        curved = true;
                        p = turned;
                        out.x = std::move(*x);
                        out.y = std::move(*y);
                        out.names = {lon->name, lat->name, ""};
                        out.units = {text(lon->group, lon->id, "units"), text(lat->group, lat->id, "units"), ""};
                    }
                }
            }
            if (own(0).length < 2 || own(1).length < 2) return std::nullopt;
            const bool deep = p.axis[2] >= 0 && own(2).length > 1;
            if (deep) out.formula = Levels::of(p, file);
            if (!curved && !out.formula) return std::nullopt;

            const size_t nx = own(0).length, ny = own(1).length, nz = p.axis[2] < 0 ? 1 : own(2).length;
            if (!curved) {
                const auto axis = [&](const size_t a) {
                    Term t;
                    t.stride[a] = 1;
                    if (own(a).coordinate) t.data = readCoordinate(own(a), file);
                    else for (size_t i = 0; i < own(a).length; ++i) t.data.push_back(double(i));
                    return t;
                };
                out.x = axis(0);
                out.y = axis(1);
            }
            if (lower(curved ? out.units[0] : own(0).unit).starts_with("degree")) {
                if (curved) {
                    // Rows of x, whichever way the file has them.
                    std::vector<double> rows(nx * ny);
                    for (size_t j = 0; j < ny; ++j) for (size_t i = 0; i < nx; ++i) rows[j * nx + i] = out.x.at(i, j, 0);
                    joinLongitudes(rows, nx, ny);
                    out.x.data = std::move(rows);
                    out.x.stride[0] = 1;
                    out.x.stride[1] = nx;
                } else {
                    joinLongitudes(out.x.data, nx, 1);
                }
            }
            if (out.formula) {
                out.names[2] = out.formula->pressure ? "pressure" : "z";
                out.units[2] = out.formula->unit;
            } else if (p.axis[2] >= 0 && own(2).coordinate) {
                out.levels = readCoordinate(own(2), file);
            } else {
                for (size_t k = 0; k < nz; ++k) out.levels.push_back(double(k));
            }
            return out;
        }

        std::vector<float> readSamples(const Variable& v, const Plan& p, const Grid& g, const File& file)
        {
            std::vector<float> out(g.count());
            Samples(v, p, g, file).read({0, 0, 0}, g.dims, out);
            return out;
        }

        // ── Results ─────────────────────────────────────────────────────

        template <class Rectilinear, class Value>
        std::shared_ptr<Rectilinear> makeRectilinear(const Grid& g, std::vector<Value> values)
        {
            auto r = std::make_shared<Rectilinear>();
            std::vector<float>* axes[3] = {&r->xCoords, &r->yCoords, &r->zCoords};
            r->domain.origin = localAxes(g.axes, axes);
            r->values = std::move(values);
            r->updateDomain();
            r->version = Volume3D::nextVersion();
            return r;
        }

        template <class Curvilinear, class Value>
        std::shared_ptr<Curvilinear> makeCurvilinear(Columns& c, const Vec3i dims, std::vector<Value> values)
        {
            if (c.geopotential && !c.heights) {
                Term z;
                z.stride[0] = 1;
                z.stride[1] = size_t(dims[0]);
                z.stride[2] = z.stride[1] * size_t(dims[1]);
                z.data.resize(values.size());
                (void)c.geopotential->read({0, 0, 0}, dims, z.data, [](const auto& read) { read(); return true; });
                c.heights = std::move(z);
            }
            auto r = std::make_shared<Curvilinear>();
            r->dims = dims;
            r->values = std::move(values);
            const auto each = [&](const auto& visit) {
                size_t n = 0;
                for (size_t k = 0; k < size_t(dims[2]); ++k) for (size_t j = 0; j < size_t(dims[1]); ++j) {
                    for (size_t i = 0; i < size_t(dims[0]); ++i) visit(n++, Vec3d{c.x.at(i, j, k), c.y.at(i, j, k), c.z(i, j, k)});
                }
            };
            const auto placed = [](const Vec3d& p) { return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]); };
            constexpr double inf = std::numeric_limits<double>::infinity();
            Vec3d lo{inf, inf, inf}, hi{-inf, -inf, -inf};
            each([&](size_t, const Vec3d& p) {
                if (!placed(p)) return;
                for (size_t a = 0; a < 3; ++a) {
                    lo[a] = std::min(lo[a], p[a]);
                    hi[a] = std::max(hi[a], p[a]);
                }
            });
            if (!(lo[0] < hi[0]) || !(lo[1] < hi[1])) throw Failure("the coordinates place nothing: read with coordinates = false");
            r->domain.origin = pointsOrigin(lo, hi, dims);
            r->positions.resize(r->values.size());
            constexpr float none = std::numeric_limits<float>::quiet_NaN();
            each([&](const size_t n, const Vec3d& p) {
                const Vec3d& o = r->domain.origin;
                r->positions[n] = placed(p) ? Vec3f{float(p[0] - o[0]), float(p[1] - o[1]), float(p[2] - o[2])} : Vec3f{none, none, none};
            });
            r->updateDomain();
            r->version = Volume3D::nextVersion();
            return r;
        }

        /// A map placed by two-dimensional coordinates, resampled evenly as resampleFlat() does.
        template <class Curvilinear, class Value, class Resample>
        std::vector<Value> resampleCurved(Columns c, Grid& g, const std::vector<Value>& values, const Resample& resample)
        {
            const double level = c.levels[0];
            c.levels = {0.0, 1.0};
            std::vector<Value> twice(values);
            twice.insert(twice.end(), values.begin(), values.end());
            const auto field = resample(*makeCurvilinear<Curvilinear>(c, {g.dims[0], g.dims[1], 2}, std::move(twice)));
            if (!field) throw Failure("the curved grid could not be resampled");
            const auto& all = [&]() -> const std::vector<Value>& {
                if constexpr (std::is_same_v<Value, float>) return field->data;
                else return field->values;
            }();
            g.dims = {field->dims[0], field->dims[1], 1};
            for (size_t a = 0; a < 2; ++a) {
                const Domain3D& d = field->domain;
                const double lo = d.origin[a] + double(d.min[a]), hi = d.origin[a] + double(d.max[a]);
                g.axes[a].resize(size_t(g.dims[a]));
                for (size_t i = 0; i < g.axes[a].size(); ++i) g.axes[a][i] = lo + (hi - lo) * double(i) / double(g.dims[a] - 1);
            }
            g.axes[2] = {std::isfinite(level) ? level : 0.0};
            return {all.begin(), all.begin() + std::ptrdiff_t(g.count())};
        }

        /// A map one sample deep is no rectilinear grid: resampled between two copies of itself.
        template <class Rectilinear, class Value, class Resample>
        auto resampleFlat(Grid& g, const std::vector<Value>& values, const Resample& resample)
        {
            std::vector<Value> twice(values);
            size_t flat = 0;
            while (g.dims[flat] != 1) ++flat;
            Grid deep = g;
            deep.axes[flat].push_back(deep.axes[flat][0] + 1.0);
            // Interleaved along x or y, appended along z.
            if (flat == 2) {
                twice.insert(twice.end(), values.begin(), values.end());
            } else {
                const size_t run = flat == 0 ? 1 : size_t(g.dims[0]);
                twice.clear();
                for (size_t i = 0; i < values.size(); i += run) {
                    for (int copy = 0; copy < 2; ++copy) {
                        twice.insert(twice.end(), values.begin() + std::ptrdiff_t(i), values.begin() + std::ptrdiff_t(i + run));
                    }
                }
            }
            const auto r = makeRectilinear<Rectilinear>(deep, std::move(twice));
            Vec3i dims = resampleDims(*r);
            dims[flat] = 2;
            const auto field = resample(*r, dims);
            if (!field) throw Failure("the uneven grid could not be resampled");
            // One layer of the two.
            const Domain3D& d = field->domain;
            std::vector<Value> one;
            const size_t stride = flat == 0 ? 1 : flat == 1 ? size_t(dims[0]) : size_t(dims[0]) * size_t(dims[1]);
            const auto& all = [&]() -> const std::vector<Value>& {
                if constexpr (std::is_same_v<Value, float>) return field->data;
                else return field->values;
            }();
            for (size_t i = 0; i < all.size(); ++i) if ((i / stride) % 2 == 0) one.push_back(all[i]);
            dims[flat] = 1;
            for (size_t a = 0; a < 3; ++a) {
                if (a == flat) continue;
                const double lo = d.origin[a] + double(d.min[a]), hi = d.origin[a] + double(d.max[a]);
                g.axes[a].resize(size_t(dims[a]));
                for (size_t i = 0; i < g.axes[a].size(); ++i) g.axes[a][i] = lo + (hi - lo) * double(i) / double(std::max(dims[a] - 1, 1));
            }
            g.dims = dims;
            return one;
        }

        /// A plan at ROMS's cell centres for samples at the cells' sides, as u, v and w stand.
        std::optional<Plan> centredPlan(const Variable& v, Plan p)
        {
            for (const int axis : p.axis) {
                if (axis < 0) continue;
                Dim& d = p.dims[size_t(axis)];
                const std::string name = romsCentre(d.name);
                if (name.empty()) return std::nullopt;
                if (name == d.name) continue;
                int id = -1;
                if (nc_inq_dimid(v.group, name.c_str(), &id) != NC_NOERR) return std::nullopt;
                Dim centre = describeDim(v, id);
                if (centre.length + 1 < d.length || centre.length > d.length + 1) return std::nullopt;
                d = std::move(centre);
            }
            return p;
        }

        /// Samples at the cells' sides averaged to `to` centres along each axis. Missing ones count
        /// as zero: no water passes the side of a cell on land. The outermost centres, with no side
        /// beyond them, take the one they have.
        std::vector<float> toCentres(std::vector<float> values, Vec3i from, const Vec3i& to)
        {
            for (float& x : values) if (!std::isfinite(x)) x = 0.0f;
            for (size_t a = 0; a < 3; ++a) {
                if (from[a] == to[a]) continue;
                const size_t stride = a == 0 ? 1 : a == 1 ? size_t(from[0]) : size_t(from[0]) * size_t(from[1]);
                const size_t n = size_t(from[a]), m = size_t(to[a]), blocks = values.size() / (stride * n);
                std::vector<float> out(stride * m * blocks);
                for (size_t b = 0; b < blocks; ++b) for (size_t i = 0; i < m; ++i) for (size_t s = 0; s < stride; ++s) {
                    const size_t low = m < n ? i : std::max<size_t>(i, 1) - 1, high = m < n ? i + 1 : std::min(i, n - 1);
                    const float* line = &values[b * stride * n + s];
                    out[(b * m + i) * stride + s] = 0.5f * (line[low * stride] + line[high * stride]);
                }
                values = std::move(out);
                from[a] = to[a];
            }
            return values;
        }

        /// The sine and cosine of ROMS's angle between its x and east.
        void readRomsAngle(const Variable& v, const Plan& p, const File& file, Columns& c)
        {
            const auto angle = nearest(v.group, "angle");
            auto term = angle ? readTerm(*angle, p, file) : std::nullopt;
            if (!term || !term->stride[0] || !term->stride[1] || term->stride[2]) return;
            const double scale = lower(text(angle->group, angle->id, "units")).starts_with("degree") ? std::numbers::pi / 180.0 : 1.0;
            c.sine = c.cosine = std::move(term);
            for (double& x : c.sine->data) x = std::isfinite(x) ? std::sin(x * scale) : 0.0;
            for (double& x : c.cosine->data) x = std::isfinite(x) ? std::cos(x * scale) : 1.0;
        }

        Domain3D evenDomain(const Grid& g)
        {
            Vec3d first{}, step{};
            double sum = 0.0;
            int known = 0;
            for (size_t a = 0; a < 3; ++a) {
                first[a] = g.axes[a].front();
                if (g.dims[a] < 2) continue;
                step[a] = (g.axes[a].back() - first[a]) / double(g.dims[a] - 1);
                sum += step[a];
                ++known;
            }
            // One sample deep: as thick as the others are apart.
            for (size_t a = 0; a < 3; ++a) if (g.dims[a] < 2) step[a] = known ? sum / known : 1.0;
            return gridDomain(first, step, g.dims);
        }

        /// Whether the values name kinds (land use, a mask): averages of them mean nothing.
        bool categoriesOf(const Variable& v)
        {
            for (const char* name : {"flag_values", "flag_meanings", "flag_masks"}) {
                int id = -1;
                if (nc_inq_attid(v.group, v.id, name, &id) == NC_NOERR) return true;
            }
            const std::string says = lower(text(v.group, v.id, "long_name") + " " + text(v.group, v.id, "description"));
            if (says.find("fraction") != std::string::npos) return false;
            const auto all = words(says);
            return std::any_of(all.begin(), all.end(), [](const std::string& w) { return w == "mask" || w == "category" || w == "categories"; });
        }

        Variable selected(const std::vector<Variable>& variables, const NetcdfSelection& select);

        /// A step being read ahead: to be given up, or to be patient about.
        struct Ahead
        {
            std::atomic<bool> stop{false}, patient{true};
        };

        /// Runs what reads a part under the lock, and keeps why one failed.
        class Turns
        {
        public:
            explicit Turns(std::shared_ptr<const Ahead> ahead) : _ahead(std::move(ahead)) {}

            template <class Read>
            [[nodiscard]] bool operator()(const Read& read) const
            {
                if (_ahead && _ahead->patient) libraryMutex.lockLast(_ahead->patient);
                else libraryMutex.lock();
                const std::lock_guard lock(libraryMutex, std::adopt_lock);
                try {
                    if (libraryEnded || (_ahead && _ahead->stop)) throw Failure("given up");
                    read();
                    return true;
                } catch (const std::exception& e) {
                    _error = e.what();
                    return false;
                }
            }

            [[nodiscard]] std::string error() const
            {
                const std::lock_guard lock(libraryMutex);
                return _error;
            }

        private:
            std::shared_ptr<const Ahead> _ahead;
            mutable std::string _error;
        };

        class KeptSamples;

        /// Main memory for samples, shared by the steps of a series.
        struct KeptSteps
        {
            size_t budget = 0;      ///< In bytes.
            size_t each = 0;        ///< Of it, for one step.
            std::mutex mutex;       // over the rest, and what every step keeps
            size_t used = 0;
            std::vector<KeptSamples*> steps;    // in the order they were opened
        };

        std::shared_ptr<KeptSteps> keepFor(const NetcdfSelection& select, const size_t steps)
        {
            auto out = std::make_shared<KeptSteps>();
            out->budget = select.keepBytes;
            out->each = select.keepBytes / steps;
            return out;
        }

        /// What a variable's first reading through brings, whole layers in order, as far as there is
        /// room: views need not read it from the file again.
        class KeptSamples
        {
        public:
            KeptSamples(std::shared_ptr<KeptSteps> all, const Vec3i& dims) : _all(std::move(all)), _dims(dims)
            {
                const std::lock_guard lock(_all->mutex);
                _all->steps.push_back(this);
            }

            ~KeptSamples()
            {
                const std::lock_guard lock(_all->mutex);
                std::erase(_all->steps, this);
                drop();
            }

            KeptSamples(const KeptSamples&) = delete;
            KeptSamples& operator=(const KeptSamples&) = delete;

            /// A box, from memory where it is there and else by `file(first, count, out)`.
            template <class Read>
            [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, const std::span<float> out, const Read& file)
            {
                if (!_complete) {
                    if (!file(first, count, out)) return false;
                    if (count[0] == _dims[0] && count[1] == _dims[1]) add(first[2], count[2], out.data());
                    return true;
                }
                std::vector<Layers> kept;
                const int end = first[2] + count[2];
                {
                    const std::lock_guard lock(_all->mutex);
                    for (const Layers& l : _kept) if (l.first < end && l.first + l.count > first[2]) kept.push_back(l);
                }
                const size_t row = size_t(count[0]), slice = row * size_t(count[1]);
                const auto fromFile = [&](const int z, const int to) {
                    return z >= to || file({first[0], first[1], z}, {count[0], count[1], to - z}, out.subspan(size_t(z - first[2]) * slice, size_t(to - z) * slice));
                };
                int z = first[2];
                for (const Layers& l : kept) {
                    if (!fromFile(z, l.first)) return false;
                    for (z = std::max(z, l.first); z < std::min(end, l.first + l.count); ++z) {
                        const float* from = l.samples.get() + (size_t(z - l.first) * size_t(_dims[1]) + size_t(first[1])) * size_t(_dims[0]) + size_t(first[0]);
                        float* to = out.data() + size_t(z - first[2]) * slice;
                        for (int y = 0; y < count[1]; ++y, from += _dims[0], to += row) std::copy_n(from, row, to);
                    }
                }
                return fromFile(z, end);
            }

            /// The variable has been read through. Before any other thread reads.
            void complete() { _complete = true; }

        private:
            struct Layers
            {
                int first, count;
                std::shared_ptr<const float[]> samples;
            };

            void add(int first, int count, const float* samples)
            {
                const size_t layer = size_t(_dims[0]) * size_t(_dims[1]);
                if (!_kept.empty()) {
                    // Layers may come twice, where neighbours are averaged.
                    const int again = std::max(_kept.back().first + _kept.back().count - first, 0);
                    first += again;
                    count -= again;
                    samples += size_t(again) * layer;
                }
                if (count <= 0) return;
                {
                    const std::lock_guard lock(_all->mutex);
                    if (_dropped) return;
                    count = int(std::min(size_t(count), (_all->each - std::min(_all->each, _bytes)) / (layer * sizeof(float))));
                    if (count == 0) return;
                    const size_t bytes = size_t(count) * layer * sizeof(float);
                    // The step just before is the one views are about to read.
                    for (size_t i = 0; i + 2 < _all->steps.size() && _all->used + bytes > _all->budget; ++i) {
                        if (_all->steps[i] != this) _all->steps[i]->drop();
                    }
                    if (_all->used + bytes > _all->budget) return;
                    _all->used += bytes;
                    _bytes += bytes;
                }
                std::shared_ptr<float[]> copy;
                try {
                    copy.reset(new float[size_t(count) * layer]);
                } catch (const std::bad_alloc&) {
                    return;     // what is counted stays so: there is no more to be had
                }
                parallelFor(size_t(count), [&](const size_t z) { std::copy_n(samples + z * layer, layer, copy.get() + z * layer); },
                    std::max<size_t>(1, kUnpackAtOnce / layer));
                const std::lock_guard lock(_all->mutex);
                if (!_dropped) _kept.push_back({first, count, std::move(copy)});
            }

            void drop()     // under the lock
            {
                _kept.clear();
                _all->used -= std::exchange(_bytes, 0);
                _dropped = true;
            }

            std::shared_ptr<KeptSteps> _all;
            Vec3i _dims;
            std::vector<Layers> _kept;      // upwards
            size_t _bytes = 0;
            bool _dropped = false, _complete = false;
        };

        /// An evenly spaced variable read a box at a time, from a file it keeps open. Made under the
        /// lock, and let go of outside it.
        class Parts final : public VolumeDetail
        {
        public:
            Parts(const std::string& path, const NetcdfSelection& select, const size_t count, std::shared_ptr<const Ahead> ahead,
                std::shared_ptr<KeptSteps> keep)
                : _file(std::make_unique<File>(path)), _turn(std::move(ahead))
            {
                const Variable v = selected(variablesOf(*_file), select);
                const Plan p = planOf(v, select);
                if (!p.error.empty()) throw Failure(p.error);
                const Grid g = gridOf(p, select.coordinates, *_file, kMaxStreamedSamples);
                if (g.count() != count) throw Failure("the file changed while it was read");
                _samples.emplace(v, p, g, *_file);
                _kept.emplace(std::move(keep), g.dims);
                dims = g.dims;
                domain = evenDomain(g);
                slabDepth = _samples->slabDepth();
            }

            ~Parts() override
            {
                const std::lock_guard lock(libraryMutex);
                _file.reset();
            }

            [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, const std::span<float> out) const override
            {
                return _kept->read(first, count, out, [&](const Vec3i& from, const Vec3i& n, const std::span<float> to) {
                    return _samples->readInTurns(from, n, to, _turn);
                });
            }

            [[nodiscard]] std::string error() const { return _turn.error(); }
            void complete() { _kept->complete(); }

        private:
            std::unique_ptr<File> _file;
            std::optional<Samples> _samples;
            mutable std::optional<KeptSamples> _kept;
            Turns _turn;
        };

        /// The same of a variable in columns, or on uneven axes: placed as when it is read whole.
        class ColumnParts final : public ColumnSource
        {
        public:
            ColumnParts(const std::string& path, const NetcdfSelection& select, const size_t count, std::shared_ptr<const Ahead> ahead,
                std::shared_ptr<KeptSteps> keep)
                : _file(std::make_unique<File>(path)), _turn(std::move(ahead))
            {
                const Variable v = selected(variablesOf(*_file), select);
                Plan p = planOf(v, select);
                if (!p.error.empty()) throw Failure(p.error);
                _columns = columnsOf(v, p, select, *_file);
                const Grid g = gridOf(p, select.coordinates && !_columns, *_file, kMaxStreamedSamples);
                if (g.count() != count) throw Failure("the file changed while it was read");
                _samples.emplace(v, p, g, *_file);
                _kept.emplace(std::move(keep), g.dims);
                layerDepth = _samples->slabDepth();
                dims = g.dims;
                if (_columns) for (size_t a = 0; a < 3; ++a) dims[a] -= _columns->staggered[a] ? 1 : 0;
                else _levels = g.axes[2];
                x.reserve(size_t(dims[0]) * size_t(dims[1]));
                y.reserve(x.capacity());
                for (size_t j = 0; j < size_t(dims[1]); ++j) for (size_t i = 0; i < size_t(dims[0]); ++i) {
                    x.push_back(_columns ? _columns->x.at(i, j, 0) : g.axes[0][i]);
                    y.push_back(_columns ? _columns->y.at(i, j, 0) : g.axes[1][j]);
                }
                if (_columns) _columns->x = _columns->y = {};
                else volumeDims = evenDims(g);
            }

            ~ColumnParts() override
            {
                const std::lock_guard lock(libraryMutex);
                _file.reset();
            }

            [[nodiscard]] bool heights(const Vec3i& first, const Vec3i& count, const std::span<double> out) const override
            {
                if (_columns && _columns->geopotential) {
                    return _columns->geopotential->read(first, count, out, _turn);
                }
                const size_t row = size_t(count[0]);
                parallelFor(size_t(count[1]) * size_t(count[2]), [&](const size_t n) {
                    const size_t j = size_t(first[1]) + n % size_t(count[1]), k = size_t(first[2]) + n / size_t(count[1]);
                    for (size_t i = 0; i < row; ++i) out[n * row + i] = _columns ? _columns->z(size_t(first[0]) + i, j, k) : _levels[k];
                }, std::max<size_t>(1, 16384 / row));
                return true;
            }

            [[nodiscard]] bool values(const Vec3i& first, const Vec3i& count, const std::span<float> out) const override
            {
                const std::array<bool, 3> staggered = _columns ? _columns->staggered : std::array<bool, 3>{};
                const auto read = [&](const Vec3i& n, const std::span<float> to) {
                    return _kept->read(first, n, to, [&](const Vec3i& from, const Vec3i& size, const std::span<float> part) {
                        return _samples->readInTurns(from, size, part, _turn);
                    });
                };
                if (staggered == std::array<bool, 3>{}) return read(count, out);
                Vec3i wider = count;
                for (size_t a = 0; a < 3; ++a) wider[a] += staggered[a] ? 1 : 0;
                std::vector<float> samples(size_t(wider[0]) * size_t(wider[1]) * size_t(wider[2]));
                if (!read(wider, samples)) return false;
                centre(staggered, wider, samples);
                std::copy(samples.begin(), samples.end(), out.begin());
                return true;
            }

            [[nodiscard]] std::string error() const { return _turn.error(); }
            void complete() { _kept->complete(); }

            Vec3i volumeDims{0, 0, 0};      ///< For uneven axes.

        private:
            /// Each axis as fine as its finest spacing, within four times its samples or 256: every
            /// sample of the volume is gone through once.
            static Vec3i evenDims(const Grid& g)
            {
                Vec3i out{};
                for (size_t a = 0; a < 3; ++a) {
                    const auto& c = g.axes[a];
                    double finest = c.back() - c.front();
                    for (size_t i = 1; i < c.size(); ++i) finest = std::min(finest, c[i] - c[i - 1]);
                    const double most = std::max(4.0 * double(c.size()), 256.0);
                    out[a] = std::max(g.dims[a], int(std::min(std::round((c.back() - c.front()) / finest) + 1.0, most)));
                }
                return out;
            }

            std::unique_ptr<File> _file;
            std::optional<Samples> _samples;
            mutable std::optional<KeptSamples> _kept;
            std::optional<Columns> _columns;
            std::vector<double> _levels;    ///< Without columns.
            Turns _turn;
        };

        Resampling resamplingOf(const NetcdfData& d) { return d.categories ? Resampling::Nearest : Resampling::Linear; }

        void describe(NetcdfData& out, const Variable& v, const Plan& p, const std::optional<Columns>& columns,
            const NetcdfSelection& select, const File& file)
        {
            out.variable = v.name;
            out.unit = text(v.group, v.id, "units");
            out.categories = categoriesOf(v);
            for (size_t a = 0; a < 3; ++a) {
                if (p.axis[a] < 0) continue;
                const Dim& d = p.dims[size_t(p.axis[a])];
                if (!d.name.starts_with("phony_dim_")) out.axisNames[a] = d.name;
                if (select.coordinates) out.axisUnits[a] = d.unit;
                if (a == 2 && d.coordinate && select.coordinates) {
                    const std::string positive = lower(text(d.coordinate->group, d.coordinate->id, "positive"));
                    out.zDown = positive == "down" || (positive.empty() && isPressure(d.unit));
                }
            }
            if (columns) {
                for (size_t a = 0; a < 3; ++a) {
                    if (columns->names[a].empty()) continue;
                    out.axisNames[a] = columns->names[a];
                    out.axisUnits[a] = columns->units[a];
                }
                out.zDown = columns->formula ? columns->formula->pressure : columns->down || (out.zDown && !columns->geopotential);
            }
            if (p.time < 0) {
                out.times = {0.0};
                return;
            }
            const Dim& time = p.dims[size_t(p.time)];
            if (time.length > kMaxSteps) throw Failure("more than " + std::to_string(kMaxSteps) + " time steps");
            if (time.coordinate) {
                out.times = readCoordinate(time, file);
                out.timeUnit = time.unit;
            } else if (auto times = wrfTimes(v, time, out.timeUnit); !times.empty()) {
                out.times = std::move(times);
            } else {
                out.times.resize(time.length);
                for (size_t i = 0; i < time.length; ++i) out.times[i] = double(i);
            }
        }

        Variable find(const std::vector<Variable>& variables, std::string name)
        {
            if (name.starts_with('/')) name.erase(0, 1);
            const auto it = std::find_if(variables.begin(), variables.end(), [&](const Variable& v) { return v.name == name; });
            if (it == variables.end()) throw Failure("there is no variable '" + name + "'");
            if (!numeric(typeOf(*it))) throw Failure("variable '" + name + "' does not hold numbers");
            return *it;
        }

        NetcdfContents contentsOf(const std::vector<Variable>& variables);

        Variable selected(const std::vector<Variable>& variables, const NetcdfSelection& select)
        {
            const std::string name = select.variable.empty() ? contentsOf(variables).defaultVariable : select.variable;
            if (name.empty()) throw Failure("there is no variable of two or three axes");
            return find(variables, name);
        }

        NetcdfContents contentsOf(const std::vector<Variable>& variables)
        {
            NetcdfContents out;
            std::set<std::string> helpers;   // coordinates and cell bounds
            const auto add = [&](const std::string& names) { for (const std::string& name : words(names)) helpers.insert(name); };
            for (const Variable& v : variables) {
                for (const char* name : {"coordinates", "bounds", "climatology"}) add(text(v.group, v.id, name));
            }
            if (!variables.empty()) {
                int root = variables[0].group;
                while (nc_inq_grp_parent(root, &root) == NC_NOERR) {}
                add(text(root, NC_GLOBAL, "coordinates"));
            }
            size_t most = 0;
            for (const Variable& v : variables) {
                if (!numeric(typeOf(v))) continue;
                const Plan p = planOf(v, {});
                NetcdfVariable item;
                item.name = v.name;
                item.description = text(v.group, v.id, "long_name");
                for (const char* other : {"standard_name", "description"}) {
                    if (item.description.empty()) item.description = text(v.group, v.id, other);
                }
                item.unit = text(v.group, v.id, "units");
                for (const Dim& d : p.dims) {
                    item.dims.push_back(d.name);
                    item.shape.push_back(d.length);
                }
                item.field = p.error.empty();
                item.helper = helpers.contains(v.name.substr(v.name.rfind('/') + 1)) ||
                              ((v.name.starts_with("XLONG") || v.name.starts_with("XLAT")) && item.dims.back().starts_with("west_east"));
                const size_t axes = size_t(3 - std::count(p.axis.begin(), p.axis.end(), -1));
                if (item.field && !item.helper && axes > most) {
                    most = axes;
                    out.defaultVariable = v.name;
                }
                out.variables.push_back(std::move(item));
            }
            return out;
        }

        template <class T, class Read>
        Result<T> guarded(const std::string& path, const Read& read)
        {
            const std::lock_guard lock(libraryMutex);
            try {
                const File file(path);
                auto out = std::make_shared<T>();
                read(file, *out);
                return {out, {}};
            } catch (const Failure& e) {
                const std::string why = e.what();
                return Result<T>::fail(why.find(path) == std::string::npos ? path + ": " + why : why);
            } catch (const std::bad_alloc&) {
                return Result<T>::fail(path + ": not enough memory");
            } catch (const std::exception& e) {
                return Result<T>::fail(path + ": " + e.what());
            }
        }
    }

    std::shared_ptr<Volume3D> asVolume(const NetcdfData& data)
    {
        if (data.volume) return data.volume;
        auto v = data.rectilinearScalars ? resampleToVolume(*data.rectilinearScalars, {0, 0, 0}, resamplingOf(data))
                 : data.curvilinearScalars ? resampleToVolume(*data.curvilinearScalars, {0, 0, 0}, resamplingOf(data)) : nullptr;
        if (v) {
            v->quantity = data.variable;
            v->unit = data.unit;
            v->axisNames = data.axisNames;
            v->axisUnits = data.axisUnits;
        }
        return v;
    }

    std::shared_ptr<VectorField3D> asVectorField(const NetcdfData& data)
    {
        if (data.vectorField) return data.vectorField;
        auto f = data.rectilinearVectors ? resampleToVectorField(*data.rectilinearVectors)
                 : data.curvilinearVectors ? resampleToVectorField(*data.curvilinearVectors) : nullptr;
        if (f) {
            f->quantity = data.variable;
            f->unit = data.unit;
            f->axisNames = data.axisNames;
            f->axisUnits = data.axisUnits;
        }
        return f;
    }

    Result<NetcdfContents> readNetcdfContents(const std::string& path)
    {
        return guarded<NetcdfContents>(path, [](const File& file, NetcdfContents& out) { out = contentsOf(variablesOf(file)); });
    }

    namespace
    {
        /// `layout`: of the grid of a step read before, and then of this one.
        Result<NetcdfData> readStep(const std::string& path, const NetcdfSelection& select, std::shared_ptr<const ColumnLayout>& layout,
            const std::shared_ptr<KeptSteps>& keep, const std::shared_ptr<const Ahead>& ahead = {}, const bool wider = false)
        {
            const std::shared_ptr<const ColumnLayout> given = layout;
            std::shared_ptr<Parts> parts;
            std::shared_ptr<ColumnParts> columnParts;
            auto result = guarded<NetcdfData>(path, [&](const File& file, NetcdfData& out) {
                const Variable v = selected(variablesOf(file), select);
                Plan p = planOf(v, select);
                if (!p.error.empty()) throw Failure(p.error);
                auto columns = columnsOf(v, p, select, file);
                describe(out, v, p, columns, select, file);

                Grid g = gridOf(p, select.coordinates && !columns, file, select.maxSamples > 0 ? kMaxStreamedSamples : kMaxSamples);
                if (select.maxSamples > 0 && g.count() > select.maxSamples) {
                    if (std::find(g.dims.begin(), g.dims.end(), 1) != g.dims.end()) {
                        throw Failure("variable '" + v.name + "' has over maxSamples samples and is flat: it can only be read whole (maxSamples = 0)");
                    }
                    Samples(v, p, g, file).keepChunks();
                    if (columns && columns->geopotential) {
                        columns->geopotential->change.keepChunks();
                        columns->geopotential->base.keepChunks();
                    }
                    if (columns || !g.even) columnParts = std::make_shared<ColumnParts>(path, select, g.count(), ahead, keep);
                    else parts = std::make_shared<Parts>(path, select, g.count(), ahead, keep);
                    return;
                }
                auto samples = readSamples(v, p, g, file);
                if (columns) {
                    centre(*columns, g, samples);
                    if (g.dims[2] > 1) {
                        out.curvilinearScalars = makeCurvilinear<CurvilinearScalarField3D>(*columns, g.dims, std::move(samples));
                        return;
                    }
                    samples = resampleCurved<CurvilinearScalarField3D>(*columns, g, samples,
                        [&](const CurvilinearScalarField3D& r) { return resampleToVolume(r, {0, 0, 0}, resamplingOf(out)); });
                } else if (!g.even) {
                    if (std::find(g.dims.begin(), g.dims.end(), 1) == g.dims.end()) {
                        out.rectilinearScalars = makeRectilinear<RectilinearScalarField3D>(g, std::move(samples));
                        return;
                    }
                    samples = resampleFlat<RectilinearScalarField3D>(g, samples,
                        [&](const RectilinearScalarField3D& r, const Vec3i dims) { return resampleToVolume(r, dims, resamplingOf(out)); });
                }
                auto volume = std::make_shared<Volume3D>();
                volume->dims = g.dims;
                volume->domain = evenDomain(g);
                for (size_t a = 0; a < 3; ++a) {
                    volume->spacing[a] = (volume->domain.max[a] - volume->domain.min[a]) / float(std::max(g.dims[a] - 1, 1));
                }
                volume->data = std::move(samples);
                volume->quantity = v.name;
                volume->unit = out.unit;
                volume->axisNames = out.axisNames;
                volume->axisUnits = out.axisUnits;
                volume->markMissing([](const float x) { return !std::isfinite(x); });
                out.volume = std::move(volume);
            });
            if (!result || (!parts && !columnParts)) {
                return result;
            }
            // Outside the lock, which every read of a part takes for itself.
            NetcdfData& out = *result.value;
            const auto why = [&] { return parts ? parts->error() : columnParts->error(); };
            try {
                std::shared_ptr<VolumeDetail> detail = parts;
                if (columnParts) {
                    std::string error;
                    detail = columnVolume(columnParts, columnParts->volumeDims, resamplingOf(out), error, &layout, wider);
                    if (!detail) {
                        return Result<NetcdfData>::fail(path + ": " + (why().empty() ? error + ": read it whole (maxSamples = 0), or with coordinates = false" : why()));
                    }
                }
                detail->nearest = out.categories;
                out.volume = makeOverview(detail, select.maxSamples);
                if (parts) parts->complete();
                else columnParts->complete();
            } catch (const std::bad_alloc&) {
                return Result<NetcdfData>::fail(path + ": not enough memory");
            }
            if (!out.volume && given && layout == given && why().empty()) {
                // Its heights have left the box of the steps before.
                columnParts.reset();
                return readStep(path, select, layout, keep, ahead, true);
            }
            if (!out.volume) {
                return Result<NetcdfData>::fail(path + ": " + (why().empty() ? "it cannot be read" : why()));
            }
            out.volume->quantity = out.variable;
            out.volume->unit = out.unit;
            out.volume->axisNames = out.axisNames;
            out.volume->axisUnits = out.axisUnits;
            return result;
        }
    }

    Result<NetcdfData> readNetcdf(const std::string& path, const NetcdfSelection& select)
    {
        std::shared_ptr<const ColumnLayout> layout;
        return readStep(path, select, layout, keepFor(select, 1));
    }

    struct NetcdfSteps::State
    {
        std::string path;
        NetcdfSelection select;
        bool readAhead = true;
        std::shared_ptr<const ColumnLayout> layout;
        std::shared_ptr<KeptSteps> keep;
        size_t steps = 0;                       ///< Once one is read.
        std::optional<size_t> last;
        // The step read ahead; its thread has the layout meanwhile.
        size_t coming = 0;
        std::shared_ptr<Ahead> how;
        std::future<Result<NetcdfData>> ahead;

        Result<NetcdfData> readOne(const size_t step, const std::shared_ptr<const Ahead>& given)
        {
            NetcdfSelection one = select;
            one.step = step;
            return readStep(path, one, layout, keep, given);
        }

        void giveUp()
        {
            if (!ahead.valid()) return;
            how->stop = true;
            how->patient = false;
            ahead.wait();
            ahead = {};
        }
    };

    NetcdfSteps::NetcdfSteps(std::string path, NetcdfSelection select, const bool readAhead) : _state(std::make_unique<State>())
    {
        _state->path = std::move(path);
        _state->select = std::move(select);
        _state->keep = keepFor(_state->select, readAhead ? 2 : 1);
        _state->readAhead = readAhead;
    }

    NetcdfSteps::~NetcdfSteps() { _state->giveUp(); }

    Result<NetcdfData> NetcdfSteps::read(const size_t step)
    {
        State& s = *_state;
        Result<NetcdfData> out;
        if (s.ahead.valid() && s.coming == step) {
            s.how->patient = false;
            out = s.ahead.get();
        } else {
            s.giveUp();
        }
        if (!out) out = s.readOne(step, {});
        if (!out) return out;

        s.steps = out.value->times.size();
        if (s.readAhead && s.steps > 1) {
            const bool back = s.last && (step + 1 == *s.last || (*s.last == 0 && step + 1 == s.steps && s.steps > 2));
            s.coming = (back ? step + s.steps - 1 : step + 1) % s.steps;
            s.how = std::make_shared<Ahead>();
            try {
                s.ahead = std::async(std::launch::async, [&s, how = s.how] {
                    auto one = s.readOne(s.coming, how);
                    how->patient = false;   // its bricks are a view's from now on
                    return one;
                });
            } catch (const std::system_error&) {
                s.ahead = {};   // no thread to be had
            }
        }
        s.last = step;
        return out;
    }

    bool NetcdfSteps::ready(const size_t step) const
    {
        const State& s = *_state;
        return s.ahead.valid() && s.coming == step && s.ahead.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }

    Result<NetcdfData> readNetcdfDescription(const std::string& path, const NetcdfSelection& select)
    {
        return guarded<NetcdfData>(path, [&](const File& file, NetcdfData& out) {
            const Variable v = selected(variablesOf(file), select);
            Plan p = planOf(v, select);
            if (!p.error.empty()) throw Failure(p.error);
            const auto columns = columnsOf(v, p, select, file);
            describe(out, v, p, columns, select, file);
        });
    }

    Result<NetcdfData> readNetcdfVectors(const std::string& path, const std::array<std::string, 3>& components,
        const NetcdfSelection& select)
    {
        return guarded<NetcdfData>(path, [&](const File& file, NetcdfData& out) {
            const auto variables = variablesOf(file);
            if (components[0].empty()) throw Failure("no variable is named for the x component");
            const bool one = components[1].empty() && components[2].empty();
            if (!one && components[1].empty()) throw Failure("no variable is named for the y component");
            const Variable first = find(variables, components[0]);

            std::optional<int> componentDim;
            if (one) {
                // Usually the last dimension, else the first that qualifies.
                const auto dims = describeDims(first);
                const auto fits = [&](const size_t i) {
                    return dims[i].length == 3 && dims[i].role == Role::None && !select.at.contains(dims[i].name);
                };
                if (!dims.empty() && fits(dims.size() - 1)) componentDim = int(dims.size()) - 1;
                for (size_t i = 0; i < dims.size() && !componentDim; ++i) if (fits(i)) componentDim = int(i);
                if (!componentDim) throw Failure("variable '" + first.name + "' " + dimList(dims) + " has no dimension of three components");
            }

            Grid g;
            std::optional<Columns> columns;
            std::vector<Vec3f> values;

            // ROMS keeps u, v and w at different sides of its cells: all to the centres.
            const auto idsOf = [](const Plan& p) {
                std::vector<int> ids;
                for (const Dim& d : p.dims) ids.push_back(d.id);
                return ids;
            };
            std::vector<std::pair<Variable, Plan>> sides;   // their own plans, those of the centres below
            std::vector<Plan> centres;
            bool roms = !one, apart = false;
            for (size_t c = 0; c < 3 && roms; ++c) {
                if (components[c].empty()) continue;
                const Variable v = find(variables, components[c]);
                Plan p = planOf(v, select);
                if (!p.error.empty()) throw Failure(p.error);
                auto centre = centredPlan(v, p);
                roms = centre && (centres.empty() || idsOf(*centre) == idsOf(centres[0]));
                if (!roms) break;
                apart = apart || idsOf(*centre) != idsOf(p);
                centres.push_back(std::move(*centre));
                sides.emplace_back(v, std::move(p));
            }
            const bool moved = roms && apart;
            bool turn = false;
            if (moved) {
                Plan& p = centres[0];
                columns = columnsOf(first, p, select, file);
                describe(out, first, p, columns, select, file);
                g = gridOf(p, select.coordinates && !columns, file);
                if (g.flipped[0] || g.flipped[1] || g.flipped[2]) throw Failure("staggered components on falling coordinates: read with coordinates = false");
                values.assign(g.count(), Vec3f{0.0f, 0.0f, 0.0f});
                for (size_t c = 0, n = 0; c < 3; ++c) {
                    if (components[c].empty()) continue;
                    auto& [v, own] = sides[n++];
                    own.axis = p.axis;   // columnsOf() may have turned it; the dimensions are in one order
                    const Grid from = gridOf(own, false, file);
                    const auto samples = toCentres(readSamples(v, own, from, file), from.dims, g.dims);
                    for (size_t i = 0; i < samples.size(); ++i) values[i][c] = samples[i];
                }
                const auto side = [&](const size_t n, const char* end) {
                    const auto& [v, own] = sides[n];
                    return own.axis[0] >= 0 && own.axis[1] >= 0 && (own.dims[size_t(own.axis[0])].name.ends_with(end) || own.dims[size_t(own.axis[1])].name.ends_with(end));
                };
                if (columns && !columns->names[0].empty() && side(0, "_u") && side(1, "_v")) {
                    readRomsAngle(first, p, file, *columns);
                    turn = columns->sine.has_value();
                }
            }
            for (size_t c = 0; c < 3 && !moved; ++c) {
                if (!one && components[c].empty()) continue;
                const Variable v = one ? first : find(variables, components[c]);
                Plan p = planOf(v, select, one ? std::optional(std::pair{*componentDim, c}) : std::nullopt);
                if (!p.error.empty()) throw Failure(p.error);
                auto place = columnsOf(v, p, select, file);
                Grid own = gridOf(p, select.coordinates && !place, file);
                auto samples = readSamples(v, p, own, file);
                if (place) centre(*place, own, samples);
                const bool alike = place.has_value() == columns.has_value() &&
                                   (!place || (place->x.data == columns->x.data && place->y.data == columns->y.data));
                if (c == 0) {
                    describe(out, v, p, place, select, file);
                    g = own;
                    columns = std::move(place);
                    values.assign(g.count(), Vec3f{0.0f, 0.0f, 0.0f});
                } else if (!alike || own.dims != g.dims || !std::equal(own.axes, own.axes + 3, g.axes)) {
                    throw Failure("'" + v.name + "' is not on the grid of '" + first.name + "' (a staggered grid?)");
                }
                for (size_t i = 0; i < samples.size(); ++i) values[i][c] = samples[i];
            }
            const bool wind = (components[0] == "U" && components[1] == "V") || (components[0] == "U10" && components[1] == "V10");
            if ((wind || turn) && columns && columns->sine) {
                size_t n = 0;
                for (size_t k = 0; k < size_t(g.dims[2]); ++k) for (size_t j = 0; j < size_t(g.dims[1]); ++j) for (size_t i = 0; i < size_t(g.dims[0]); ++i) {
                    const float s = float(columns->sine->at(i, j, 0)), c = float(columns->cosine->at(i, j, 0));
                    Vec3f& w = values[n++];
                    w = {w[0] * c - w[1] * s, w[1] * c + w[0] * s, w[2]};
                }
            }
            for (Vec3f& v : values) {
                if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) v = {0.0f, 0.0f, 0.0f};
            }

            if (columns) {
                if (g.dims[2] > 1) {
                    out.curvilinearVectors = makeCurvilinear<CurvilinearVectorField3D>(*columns, g.dims, std::move(values));
                    return;
                }
                values = resampleCurved<CurvilinearVectorField3D>(*columns, g, values,
                    [](const CurvilinearVectorField3D& r) { return resampleToVectorField(r); });
            } else if (!g.even) {
                if (std::find(g.dims.begin(), g.dims.end(), 1) == g.dims.end()) {
                    out.rectilinearVectors = makeRectilinear<RectilinearVectorField3D>(g, std::move(values));
                    return;
                }
                values = resampleFlat<RectilinearVectorField3D>(g, values,
                    [](const RectilinearVectorField3D& r, const Vec3i dims) { return resampleToVectorField(r, dims); });
            }
            auto field = std::make_shared<VectorField3D>();
            field->dims = g.dims;
            field->domain = evenDomain(g);
            field->values = std::move(values);
            field->quantity = one ? first.name : components[0] + "," + components[1] + (components[2].empty() ? "" : "," + components[2]);
            field->unit = out.unit;
            field->axisNames = out.axisNames;
            field->axisUnits = out.axisUnits;
            field->touch();
            out.vectorField = std::move(field);
        });
    }
}
