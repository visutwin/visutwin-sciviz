// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 26.12.2026
//
// The NetCDF and HDF5 reader, on files netcdf-c writes here: axes and time by the CF conventions,
// packed and missing values, uneven and reversed coordinates, and files that must fail cleanly.
// A plain HDF5 file, which netcdf-c does not write, comes from support/plainHdf5Fixture.h.

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <netcdf.h>

#include "support/check.h"
#include "support/plainHdf5Fixture.h"
#include "viz/algorithms/resampleGrid3d.h"
#include "viz/algorithms/volumeOverview.h"
#include "viz/algorithms/volumeBricks.h"
#include "viz/io/netcdfFiles.h"
#include "viz/volumeDetail.h"

using namespace vis;
using namespace vis::io;
using namespace vis::test;

namespace
{
    std::filesystem::path dir;

    std::string file(const std::string& name) { return (dir / name).string(); }

    bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

    void ok(const int status)
    {
        if (status == NC_NOERR) return;
        std::cerr << "netcdf-c: " << nc_strerror(status) << '\n';
        std::exit(2);
    }

    /// A file being written; closed at the end of its scope.
    struct Writer
    {
        int id = -1;

        explicit Writer(const std::string& name, const int mode = NC_NETCDF4) { ok(nc_create(file(name).c_str(), NC_CLOBBER | mode, &id)); }
        ~Writer() { ok(nc_close(id)); }

        int dim(const char* name, const size_t n) const
        {
            int d;
            ok(nc_def_dim(id, name, n, &d));
            return d;
        }
        int var(const char* name, const nc_type type, const std::vector<int>& dims, const int group = -1) const
        {
            int v;
            ok(nc_def_var(group < 0 ? id : group, name, type, int(dims.size()), dims.data(), &v));
            return v;
        }
        void att(const int v, const char* name, const std::string& value) const { ok(nc_put_att_text(id, v, name, value.size(), value.c_str())); }
        void att(const int v, const char* name, const nc_type type, const std::vector<double>& x) const
        {
            ok(nc_put_att_double(id, v, name, type, x.size(), x.data()));
        }
        void end() const { ok(nc_enddef(id)); }
        void put(const int v, const std::vector<double>& x) const { ok(nc_put_var_double(id, v, x.data())); }
    };

    std::vector<double> numbered(const size_t n)
    {
        std::vector<double> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = double(i);
        return out;
    }

    /// time 2, depth 3, lat 4 (falling), lon 5; the value is t*1000 + z*100 + y*10 + x in file order.
    void writeOcean(const std::string& name, const int mode)
    {
        const Writer w(name, mode);
        const int t = w.dim("time", NC_UNLIMITED), z = w.dim("depth", 3), y = w.dim("lat", 4), x = w.dim("lon", 5);
        const int vt = w.var("time", NC_DOUBLE, {t}), vz = w.var("depth", NC_FLOAT, {z}), vy = w.var("lat", NC_FLOAT, {y}),
                  vx = w.var("lon", NC_FLOAT, {x}), v = w.var("temp", NC_FLOAT, {t, z, y, x});
        w.att(vt, "units", "hours since 2026-01-01");
        w.att(vz, "units", "m");
        w.att(vz, "positive", "down");
        w.att(vy, "units", "degrees_north");
        w.att(vx, "units", "degrees_east");
        w.att(v, "units", "K");
        w.att(v, "long_name", "sea water temperature");
        w.end();
        const size_t start[4] = {0, 0, 0, 0}, count[4] = {2, 3, 4, 5};
        const std::vector<double> times{6.0, 12.0};
        ok(nc_put_vara_double(w.id, vt, start, count, times.data()));
        w.put(vz, {0, 10, 20});
        w.put(vy, {60, 58, 56, 54});
        w.put(vx, {20, 21, 22, 23, 24});
        std::vector<double> data;
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 3; ++b) for (int c = 0; c < 4; ++c) for (int d = 0; d < 5; ++d) {
            data.push_back(a * 1000 + b * 100 + c * 10 + d);
        }
        ok(nc_put_vara_double(w.id, v, start, count, data.data()));
    }

    void testOcean(const std::string& name, const int mode)
    {
        std::cout << name << '\n';
        writeOcean(name, mode);
        const auto r = readNetcdf(file(name), {.step = 1});
        if (!check(r && r.value->volume, "the field is found without a name" + (r ? std::string{} : ": " + r.error))) return;
        const NetcdfData& d = *r.value;
        const Volume3D& v = *d.volume;
        check(d.variable == "temp" && v.dims == Vec3i{5, 4, 3}, "x, y, z from the coordinates' units");
        check(v.domain.min == Vec3f{20, 54, 0} && v.domain.max == Vec3f{24, 60, 20}, "the box is the coordinates'");
        check(v.at(1, 0, 2) == 1231.0f && v.at(4, 3, 0) == 1004.0f, "a falling latitude is turned with its samples");
        check(d.times == std::vector<double>{6.0, 12.0} && d.timeUnit == "hours since 2026-01-01", "every step's time");
        check(d.unit == "K" && v.unit == "K" && v.quantity == "temp" && v.axisUnits[2] == "m" && v.axisNames[0] == "lon" && d.zDown,
            "units, names and the depth's direction");
        const auto about = readNetcdfDescription(file(name), {.step = 1});
        check(about && !about.value->volume && about.value->times == d.times && about.value->timeUnit == d.timeUnit && about.value->zDown &&
              about.value->variable == "temp" && about.value->unit == "K" && about.value->axisNames == d.axisNames &&
              !readNetcdfDescription(file(name), {.step = 2}), "the same said without the samples");
        const auto late = readNetcdf(file(name), {.step = 2});
        check(!late && has(late.error, "no step 2"), "a step past the end is refused");
        const auto counted = readNetcdf(file(name), {.coordinates = false});
        check(counted && counted.value->volume->domain.max == Vec3f{4, 3, 2} && counted.value->volume->at(0, 0, 0) == 0.0f,
            "sample numbers in place of coordinates");
        const auto map = readNetcdf(file(name), {.at = {{"depth", 2}}});
        check(map && map.value->volume->dims == Vec3i{5, 4, 1} && map.value->volume->at(0, 3, 0) == 200.0f, "one depth is a map");
    }
}

namespace
{
    std::shared_ptr<Volume3D> kept;     // let go of once the program is exiting

    /// The program ends while threads read: its exit code tells.
    int leaveReading()
    {
        {
            const Writer w("exit.nc");
            const int z = w.dim("z", 64), y = w.dim("y", 128), x = w.dim("x", 128);
            const int v = w.var("temp", NC_FLOAT, {z, y, x});
            const size_t chunks[3] = {8, 32, 32};
            ok(nc_def_var_chunking(w.id, v, NC_CHUNKED, chunks));
            ok(nc_def_var_deflate(w.id, v, 1, 1, 1));
            w.end();
            std::vector<double> data(size_t{64} * 128 * 128);
            for (size_t i = 0; i < data.size(); ++i) data[i] = double(i % 1013);
            w.put(v, data);
        }
        kept = readNetcdf(file("exit.nc"), {.variable = "temp", .maxSamples = 10'000}).value->volume;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        if (!kept || !kept->detail) return 1;
        for (int n = 0; n < 2; ++n) {
            std::thread([detail = kept->detail] {
                std::vector<float> box(size_t{20} * 20 * 20);
                for (int i = 0; detail->read({i * 7 % 100, i * 5 % 100, i % 40}, {20, 20, 20}, box); ++i) {}
                while (true) std::this_thread::sleep_for(std::chrono::seconds(1));
            }).detach();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return 0;
    }
}

int main(int argc, char** argv)
{
    std::cout << std::unitbuf;
    dir = std::filesystem::temp_directory_path() / ("visutwin-viz-netcdf-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    if (argc > 1 && std::string(argv[1]) == "exit") return leaveReading();

    testOcean("classic.nc", 0);
    testOcean("offset64.nc", NC_64BIT_OFFSET);
    testOcean("data64.nc", NC_64BIT_DATA);
    testOcean("netcdf4.nc", NC_NETCDF4);

    std::cout << "contents\n";
    {
        const auto c = readNetcdfContents(file("netcdf4.nc"));
        check(c && c.value->variables.size() == 5 && c.value->defaultVariable == "temp", "every variable is listed");
        const auto& v = c.value->variables.back();
        check(v.name == "temp" && v.description == "sea water temperature" && v.unit == "K" && v.field, "with its description");
        check(v.dims == std::vector<std::string>{"time", "depth", "lat", "lon"} && v.shape == std::vector<size_t>{2, 3, 4, 5}, "and shape");
        check(!c.value->variables.front().field, "a coordinate is no field");
    }

    std::cout << "stored values\n";
    {
        {
            const Writer w("packed.nc");
            const int y = w.dim("y", 2), x = w.dim("x", 4);
            const int s = w.var("packed", NC_SHORT, {y, x});
            w.att(s, "_FillValue", NC_SHORT, {-999});
            w.att(s, "scale_factor", NC_DOUBLE, {0.5});
            w.att(s, "add_offset", NC_DOUBLE, {100});
            w.att(s, "valid_range", NC_SHORT, {-500, 500});
            const int b = w.var("unsigned", NC_BYTE, {y, x});
            w.att(b, "_Unsigned", "true");
            w.att(b, "_FillValue", NC_BYTE, {-1});
            const int f = w.var("sentinel", NC_FLOAT, {y, x});
            w.att(f, "missing_value", NC_DOUBLE, {1e20});
            const int d = w.var("unwritten", NC_FLOAT, {y, x});
            (void)d;
            const int n = w.var("whole", NC_FLOAT, {y, x});
            w.end();
            w.put(s, {0, 2, -999, 400, 600, -4, 1, 500});
            w.put(b, {0, 1, 127, -128, -2, -1, 5, 6});
            const float odd[8] = {1, 2, 1e20f, 4, NAN, 6, 7, INFINITY};
            ok(nc_put_var_float(w.id, f, odd));
            w.put(n, numbered(8));
        }
        const auto read = [](const char* name) { return readNetcdf(file("packed.nc"), {.variable = name}); };
        const auto s = read("packed");
        check(s && s.value->volume->at(0, 0, 0) == 100.0f && s.value->volume->at(3, 0, 0) == 300.0f && s.value->volume->at(1, 1, 0) == 98.0f,
            "scale and offset are applied");
        check(s && s.value->volume->isMissing(2) && s.value->volume->isMissing(4) && !s.value->volume->isMissing(7),
            "fill values and those outside the valid range are missing");
        const auto b = read("unsigned");
        check(b && b.value->volume->at(3, 0, 0) == 128.0f && b.value->volume->at(0, 1, 0) == 254.0f && b.value->volume->isMissing(5),
            "signed bytes that hold unsigned ones");
        const auto f = read("sentinel");
        check(f && f.value->volume->isMissing(2) && f.value->volume->isMissing(4) && f.value->volume->isMissing(7) &&
              !f.value->volume->isMissing(6), "a double 1e20 marks float samples; NaN and infinity are missing");
        const auto d = read("unwritten");
        check(d && d.value->volume->isMissing(0) && d.value->volume->isMissing(7), "what was never written is missing");
        const auto n = read("whole");
        check(n && !n.value->volume->hasMissing(), "and nothing else is");
    }

    std::cout << "axes\n";
    {
        {
            const Writer w("axes.nc");
            const int x = w.dim("x", 4), y = w.dim("y", 3), z = w.dim("z", 2), g = w.dim("gauss", 5), l = w.dim("lon", 4),
                      m = w.dim("member", 2), one = w.dim("one", 1), e = w.dim("easting", 4), n = w.dim("northing", 3), bad = w.dim("bad", 4),
                      far = w.dim("far", 4);
            const int vx = w.var("x", NC_DOUBLE, {x}), vg = w.var("gauss", NC_DOUBLE, {g}), vl = w.var("lon", NC_DOUBLE, {l}),
                      ve = w.var("easting", NC_DOUBLE, {e}), vn = w.var("northing", NC_DOUBLE, {n}), vb = w.var("bad", NC_DOUBLE, {bad}),
                      vf = w.var("far", NC_DOUBLE, {far});
            w.att(vg, "axis", "Y");
            w.att(vl, "units", "degrees_east");
            const int plev = w.dim("plev", 2), vp = w.var("plev", NC_DOUBLE, {plev});
            w.att(vp, "units", "hPa");
            const int air = w.var("air", NC_FLOAT, {plev, y, l});
            const int swapped = w.var("swapped", NC_FLOAT, {x, y, z}), uneven = w.var("uneven", NC_FLOAT, {z, y, x}),
                      gauss = w.var("gaussian", NC_FLOAT, {g, l}), members = w.var("members", NC_FLOAT, {m, one, z, y, l}),
                      map = w.var("map", NC_DOUBLE, {n, e}), badly = w.var("badly", NC_FLOAT, {y, bad}),
                      survey = w.var("survey", NC_FLOAT, {z, y, far});
            w.end();
            w.put(vx, {0, 1, 3, 7});
            w.put(vg, {-4, -1, 0, 1, 4});
            w.put(vl, {179, 180, -179, -178});
            w.put(ve, {500000.0, 500000.5, 500001.0, 500001.5});
            w.put(vn, {6300000.0, 6300000.5, 6300001.0});
            w.put(vb, {0, 2, 1, 3});
            w.put(vp, {1000, 500});
            w.put(air, numbered(24));
            w.put(vf, {6300000.0, 6300000.1, 6300000.7, 6300001.5});
            w.put(survey, numbered(24));
            w.put(swapped, numbered(24));
            w.put(uneven, numbered(24));
            w.put(gauss, {-4, -4, -4, -4, -1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 4, 4, 4, 4});
            w.put(members, numbered(48));
            w.put(map, numbered(12));
            w.put(badly, numbered(12));
        }
        const auto read = [](const NetcdfSelection& s) { return readNetcdf(file("axes.nc"), s); };
        const auto u = read({.variable = "uneven"});
        check(u && !u.value->volume && u.value->rectilinearScalars && u.value->rectilinearScalars->valid() &&
              u.value->rectilinearScalars->xCoords == std::vector<float>{0, 1, 3, 7} && u.value->rectilinearScalars->at(3, 2, 1) == 23.0f,
            "uneven coordinates give a rectilinear grid");
        const auto resampled = u ? resampleToVolume(*u.value->rectilinearScalars) : nullptr;
        check(resampled && near(resampled->sampleTrilinear({5, 0, 0}), 2.5f, 1e-4f), "which the library resamples");
        const auto air = read({.variable = "air"});
        check(air && air.value->zDown && air.value->volume->at(0, 0, 0) == 12.0f && !u.value->zDown, "pressure counts downwards, said or not");
        const auto s = read({.variable = "swapped", .coordinates = false});
        check(s && s.value->volume->dims == Vec3i{4, 3, 2} && s.value->volume->at(1, 0, 0) == 6.0f && s.value->volume->at(0, 0, 1) == 1.0f,
            "dimensions stored in another order are put right");
        const auto g = read({.variable = "gaussian"});
        check(g && g.value->volume && g.value->volume->valid() && g.value->volume->dims[2] == 1 &&
              near(g.value->volume->sampleTrilinear({180, 2.5f, 0}), 2.5f, 1e-4f), "an uneven map is resampled to an even one");
        check(g && g.value->volume->domain.min[0] == 179.0f && g.value->volume->domain.max[0] == 182.0f, "longitudes run on past the date line");
        const auto many = read({.variable = "members"});
        check(!many && has(many.error, "pick an index") && has(many.error, "member = 2"), "a fourth axis has to be picked, and is named");
        const auto second = read({.variable = "members", .at = {{"member", 1}}});
        check(second && second.value->volume->dims == Vec3i{4, 3, 2} && second.value->volume->at(0, 0, 0) == 24.0f, "and then is read");
        check(!read({.variable = "members", .at = {{"member", 2}}}) && !read({.variable = "members", .at = {{"nothing", 0}}}),
            "an index or a dimension that is not there is refused");
        const auto m = read({.variable = "map"});
        check(m && m.value->volume->domain.origin == Vec3d{500000.0, 6300000.0, 0.0} && near(m.value->volume->domain.max[0], 1.5f, 1e-6f),
            "coordinates in the millions keep their precision");
        const auto f = read({.variable = "survey"});
        check(f && f.value->rectilinearScalars && near(f.value->rectilinearScalars->xCoords[2], 0.7f, 1e-6f), "and uneven ones there stay uneven");
        const auto b = read({.variable = "badly"});
        check(!b && has(b.error, "'bad'") && read({.variable = "badly", .coordinates = false}), "disordered coordinates are refused, or left out");
    }

    std::cout << "a climatology\n";
    {
        {
            const Writer w("months.nc");
            const int m = w.dim("month", 2), z = w.dim("level", 3), y = w.dim("latitude", 4), x = w.dim("longitude", 5), n = w.dim("bnds", 2);
            const int vm = w.var("month", NC_INT, {m}), vy = w.var("latitude", NC_FLOAT, {y});
            w.att(vy, "bounds", "lat_bnds");
            w.var("lat_bnds", NC_DOUBLE, {y, n});
            const int u = w.var("u", NC_SHORT, {m, z, y, x});
            w.end();
            w.put(vm, {1, 7});
            w.put(vy, {0, 1, 2, 3});
            w.put(u, numbered(120));
        }
        const auto c = readNetcdfContents(file("months.nc"));
        check(c && c.value->defaultVariable == "u" && c.value->variables[2].name == "lat_bnds" && c.value->variables[2].helper &&
              !c.value->variables[3].helper, "cell bounds are told from fields");
        const auto july = readNetcdf(file("months.nc"), {.step = 1});
        check(july && july.value->volume->dims == Vec3i{5, 4, 3} && july.value->volume->at(0, 0, 0) == 60.0f &&
              july.value->times == std::vector<double>{1, 7}, "months without a unit are steps in time");
    }

    std::cout << "two-dimensional coordinates and levels by formula\n";
    {
        // A grid of 6 x 5 turned by 30 degrees, on five s-levels; the values are linear in place.
        constexpr int nx = 6, ny = 5, nz = 5;
        const auto lon = [](const int i, const int j) { return 10.0 + 0.866 * i - 0.5 * j; };
        const auto lat = [](const int i, const int j) { return 50.0 + 0.5 * i + 0.866 * j; };
        const auto bottom = [](const int i, const int j) { return 100.0 + 10.0 * i + 5.0 * j; };
        const auto eta = [](const int i) { return 0.1 * i; };
        const auto level = [](const int k) { return -1.0 + 0.25 * k; };
        const auto stretch = [&](const int k) { return -level(k) * level(k); };
        const auto write = [&](const std::string& name, const std::string& standard, const std::string& terms, const bool indices) {
            const Writer w(name);
            const int z = w.dim("s", nz), y = w.dim("j", ny), x = w.dim("i", nx);
            const int s = w.var("s", NC_DOUBLE, {z}), cs = w.var("cs", NC_DOUBLE, {z}), hc = w.var("hc", NC_DOUBLE, {}), p0 = w.var("p0", NC_DOUBLE, {}),
                      h = w.var("h", NC_DOUBLE, {y, x}), e = w.var("eta", NC_DOUBLE, {y, x}), vx = w.var("lon", NC_DOUBLE, {y, x}),
                      vy = w.var("lat", NC_DOUBLE, {y, x}), v = w.var("v", NC_DOUBLE, {z, y, x}), m = w.var("m", NC_DOUBLE, {y, x});
            const int i1 = indices ? w.var("i", NC_INT, {x}) : -1, j1 = indices ? w.var("j", NC_INT, {y}) : -1;
            w.att(s, "standard_name", standard);
            w.att(s, "formula_terms", terms);
            w.att(h, "units", "m");
            w.att(e, "units", "Pa");
            w.att(vx, "units", "degrees_east");
            w.att(vy, "units", "degrees_north");
            for (const int field : {v, m}) w.att(field, "coordinates", "lon lat");
            w.end();
            if (indices) {
                w.put(i1, {1, 2, 3, 4, 5, 6});
                w.put(j1, {1, 2, 3, 4, 5});
            }
            std::vector<double> data[8];
            for (int k = 0; k < nz; ++k) {
                data[0].push_back(level(k));
                data[1].push_back(stretch(k));
                for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
                    data[6].push_back(k * 100 + j * 10 + i);
                    if (k > 0) continue;
                    data[2].push_back(bottom(i, j));
                    data[3].push_back(eta(i));
                    data[4].push_back(lon(i, j));
                    data[5].push_back(lat(i, j));
                    data[7].push_back(lon(i, j) + 2.0 * lat(i, j));
                }
            }
            w.put(s, data[0]);
            w.put(cs, data[1]);
            w.put(hc, {20});
            w.put(p0, {1000});
            w.put(h, data[2]);
            w.put(e, data[3]);
            w.put(vx, data[4]);
            w.put(vy, data[5]);
            w.put(v, data[6]);
            w.put(m, data[7]);
        };
        // Sample (2, 3, 1) against the formula worked out by hand.
        const double s = level(1), c = stretch(1), depth = bottom(2, 3), e = eta(2);
        struct Case { const char *file, *standard, *terms; double z; bool down; };
        const std::string s1 = "s: s C: cs eta: eta depth: h depth_c: hc";
        const double g1 = 20 * s + (depth - 20) * c;
        for (const Case& t : {Case{"g2.nc", "ocean_s_coordinate_g2", s1.c_str(), e + (e + depth) * (20 * s + depth * c) / (20 + depth), false},
                              Case{"g1.nc", "ocean_s_coordinate_g1", s1.c_str(), g1 + e * (1 + g1 / depth), false},
                              Case{"sigma.nc", "ocean_sigma_coordinate", "sigma: s eta: eta depth: h", e + s * (depth + e), false},
                              Case{"hybrid.nc", "atmosphere_hybrid_sigma_pressure_coordinate", "a: s b: cs ps: h p0: p0", s * 1000 + c * depth, true}}) {
            write(t.file, t.standard, t.terms, false);
            const auto r = readNetcdf(file(t.file), {.variable = "v"});
            if (!check(r && r.value->curvilinearScalars, std::string(t.standard) + (r ? "" : ": " + r.error))) continue;
            const auto& g = *r.value->curvilinearScalars;
            const Vec3f& p = g.positionAt(2, 3, 1);
            const Vec3d& o = g.domain.origin;
            check(std::abs(p[0] + o[0] - lon(2, 3)) < 1e-4 && std::abs(p[1] + o[1] - lat(2, 3)) < 1e-4 && std::abs(p[2] + o[2] - t.z) < 1e-3 &&
                  g.valueAt(2, 3, 1) == 132.0f, "  a sample stands where the formula puts it");
            check(r.value->axisNames[0] == "lon" && r.value->axisUnits[2] == "m" && r.value->zDown == t.down, "  names, unit and direction");
        }
        write("missing-term.nc", "ocean_s_coordinate_g2", "s: s C: cs eta: gone depth: h depth_c: hc", true);
        const auto partial = readNetcdf(file("missing-term.nc"), {.variable = "v"});
        check(partial && partial.value->curvilinearScalars && partial.value->curvilinearScalars->domain.max[2] == 0.0f,
            "a formula without all its terms leaves the levels as they are; plain cell numbers give way");
        const auto numbers = readNetcdf(file("g2.nc"), {.variable = "v", .coordinates = false});
        check(numbers && numbers.value->volume && numbers.value->volume->domain.max == Vec3f{5, 4, 4}, "sample numbers when asked for");

        const auto map = readNetcdf(file("g2.nc"), {.variable = "m"});
        if (check(map && map.value->volume && map.value->volume->dims[2] == 1, "a curved map becomes an even one")) {
            const Volume3D& v = *map.value->volume;
            int filled = 0, wrong = 0;
            for (int j = 0; j < v.dims[1]; ++j) for (int i = 0; i < v.dims[0]; ++i) {
                const float got = v.at(i, j, 0);
                if (v.isMissing(size_t(j) * size_t(v.dims[0]) + size_t(i))) continue;
                ++filled;
                const double x = v.domain.origin[0] + v.domain.min[0] + i * v.spacing[0], y = v.domain.origin[1] + v.domain.min[1] + j * v.spacing[1];
                wrong += std::abs(got - (x + 2 * y)) > 1e-3;
            }
            check(filled > 5 && filled < v.dims[0] * v.dims[1] && wrong == 0, "  with the values of the places, missing off the grid");
        }
        const auto wind = readNetcdfVectors(file("g2.nc"), {"v", "v", ""});
        check(wind && wind.value->curvilinearVectors && wind.value->curvilinearVectors->valueAt(2, 3, 1) == Vec3f{132, 132, 0} &&
              asVectorField(*wind.value), "vectors on such a grid");
        const auto even = asVolume(*readNetcdf(file("g2.nc"), {.variable = "v"}).value);
        check(even && even->quantity == "v" && even->axisNames[2] == "z", "asVolume keeps the names");

        const auto writeLongitudes = [&](const std::string& name, const std::vector<double>& longitudes, const std::vector<double>& latitudes, const int columns) {
            const Writer w(name);
            const int y = w.dim("j", longitudes.size() / size_t(columns)), x = w.dim("i", size_t(columns));
            const int vx = w.var("lon", NC_DOUBLE, {y, x}), vy = w.var("lat", NC_DOUBLE, {y, x}), v = w.var("v", NC_DOUBLE, {y, x});
            w.att(vx, "units", "degrees_east");
            w.att(vy, "units", "degrees_north");
            w.att(v, "coordinates", "lat lon");
            w.end();
            w.put(vx, longitudes);
            w.put(vy, latitudes);
            w.put(v, numbered(longitudes.size()));
        };
        writeLongitudes("date-line.nc", {178, 179.5, -179, 178.5, -180, -178.5}, {0, 0, 0, 1, 1, 1}, 3);
        const auto across = readNetcdf(file("date-line.nc"), {});
        check(across && std::abs(across.value->volume->domain.extentX() - 3.5f) < 1e-4f, "a curved grid across the date line stays whole");
        std::vector<double> around, ring;
        for (int j = 0; j < 3; ++j) for (int i = 0; i < 36; ++i) {
            around.push_back(std::fmod(i * 10.0 + j, 360.0));
            ring.push_back(80.0 + 3 * j);
        }
        writeLongitudes("ring.nc", around, ring, 36);
        const auto polar = readNetcdf(file("ring.nc"), {});
        check(polar && polar.value->volume->domain.extentX() < 361.0f, "one around a pole is cut, not smeared");
        writeLongitudes("nowhere.nc", std::vector<double>(6, NAN), std::vector<double>(6, 1.0), 3);
        check(!readNetcdf(file("nowhere.nc"), {}), "coordinates that place nothing are refused");
    }

    std::cout << "WRF output\n";
    {
        const auto write = [&](const std::string& name, const bool geopotential) {
            const Writer w(name, 0);
            const int t = w.dim("Time", 2), n = w.dim("DateStrLen", 19), x = w.dim("west_east", 4), y = w.dim("south_north", 3), z = w.dim("bottom_top", 2),
                      xs = w.dim("west_east_stag", 5), ys = w.dim("south_north_stag", 4), zs = w.dim("bottom_top_stag", 3), soil = w.dim("soil_layers_stag", 2);
            const int times = w.var("Times", NC_CHAR, {t, n});
            const int lon = w.var("XLONG", NC_FLOAT, {t, y, x}), lat = w.var("XLAT", NC_FLOAT, {t, y, x}), sine = w.var("SINALPHA", NC_FLOAT, {t, y, x}),
                      cosine = w.var("COSALPHA", NC_FLOAT, {t, y, x}), depth = w.var("ZS", NC_FLOAT, {t, soil});
            const int u = w.var("U", NC_FLOAT, {t, z, y, xs}), v = w.var("V", NC_FLOAT, {t, z, ys, x}), up = w.var("W", NC_FLOAT, {t, zs, y, x}),
                      ground = w.var("TSLB", NC_FLOAT, {t, soil, y, x}), warm = w.var("T2", NC_FLOAT, {t, y, x});
            const int ph = geopotential ? w.var("PH", NC_FLOAT, {t, zs, y, x}) : -1, phb = geopotential ? w.var("PHB", NC_FLOAT, {t, zs, y, x}) : -1;
            w.att(warm, "description", "TEMP at 2 M");
            w.end();
            const std::string stamps = "2000-02-28_23:30:002000-03-01_00:00:00";
            ok(nc_put_var_text(w.id, times, stamps.c_str()));
            std::vector<double> d[10];
            for (int s = 0; s < 2; ++s) {
                d[4].insert(d[4].end(), {0.1, 0.4});
                for (int k = 0; k < 3; ++k) for (int j = 0; j < 4; ++j) for (int i = 0; i < 5; ++i) {
                    if (k < 2 && j < 3) d[5].push_back(i);                   // U: i - 1/2 + 1/2 at the centres
                    if (k < 2 && i < 4) d[6].push_back(10 * j);
                    if (j == 3 || i == 4) continue;
                    d[7].push_back(100 * k + s);
                    d[8].push_back(9.81 * 10 * s);                          // PH and PHB: 1000 m apart over a slope
                    d[9].push_back(9.81 * (1000 * k + 50 * i));
                    if (k > 0) continue;
                    d[0].push_back(-90 + i + 0.1 * j);
                    d[1].push_back(40 + j);
                    d[2].push_back(0.6);
                    d[3].push_back(0.8);
                }
            }
            w.put(lon, d[0]);
            w.put(lat, d[1]);
            w.put(sine, d[2]);
            w.put(cosine, d[3]);
            w.put(depth, d[4]);
            w.put(u, d[5]);
            w.put(v, d[6]);
            w.put(up, d[7]);
            w.put(ground, numbered(48));
            w.put(warm, numbered(24));
            if (geopotential) {
                w.put(ph, d[8]);
                w.put(phb, d[9]);
            }
        };
        write("wrf.nc", true);
        const auto r = readNetcdf(file("wrf.nc"), {.variable = "W", .step = 1});
        if (check(r && r.value->curvilinearScalars && r.value->curvilinearScalars->dims == Vec3i{4, 3, 2}, "at the cells' centres")) {
            const auto& g = *r.value->curvilinearScalars;
            const Vec3f& p = g.positionAt(2, 1, 1);
            const Vec3d& o = g.domain.origin;
            check(std::abs(p[0] + o[0] + 87.9) < 1e-4 && std::abs(p[1] + o[1] - 41) < 1e-4 && std::abs(p[2] + o[2] - 1610) < 1e-2,
                "  longitude, latitude and geopotential height");
            check(g.valueAt(2, 1, 1) == 151.0f, "  staggered samples averaged");
            check(r.value->times == std::vector<double>{0.0, 24.5} && r.value->timeUnit == "hours since 2000-02-28 23:30:00", "  times from text, over a leap day");
        }
        const auto wind = readNetcdfVectors(file("wrf.nc"), {"U", "V", "W"});
        if (check(wind && wind.value->curvilinearVectors, "U, V and W together")) {
            const Vec3f w = wind.value->curvilinearVectors->valueAt(2, 1, 0);   // from (2.5, 15, 50) along the grid
            check(std::abs(w[0] - (2.5f * 0.8f - 15 * 0.6f)) < 1e-5f && std::abs(w[1] - (15 * 0.8f + 2.5f * 0.6f)) < 1e-5f && w[2] == 50.0f,
                "  turned to east and north");
        }
        const auto ground = readNetcdf(file("wrf.nc"), {.variable = "TSLB"});
        check(ground && ground.value->curvilinearScalars && ground.value->zDown && std::abs(ground.value->curvilinearScalars->positionAt(0, 0, 1)[2] - 0.4f) < 1e-6f,
            "soil by its depth, downwards");
        const auto map = readNetcdf(file("wrf.nc"), {.variable = "T2"});
        check(map && map.value->volume && map.value->volume->dims[2] == 1 && map.value->axisNames[1] == "XLAT", "a map by longitude and latitude");
        const auto one = readNetcdf(file("wrf.nc"), {.variable = "U", .at = {{"bottom_top", 1}}});
        check(one && one.value->volume && one.value->volume->dims[2] == 1, "one level of a staggered variable");
        const auto upright = readNetcdf(file("wrf.nc"), {.variable = "W", .at = {{"south_north", 1}}});
        check(upright && upright.value->volume && upright.value->volume->dims == Vec3i{4, 1, 3}, "an upright section stays on sample numbers");
        const auto raw = readNetcdf(file("wrf.nc"), {.variable = "U", .coordinates = false});
        check(raw && raw.value->volume && raw.value->volume->dims == Vec3i{5, 3, 2}, "untouched samples when asked for");
        write("wrf-part.nc", false);
        const auto part = readNetcdf(file("wrf-part.nc"), {.variable = "U"});
        check(part && part.value->curvilinearScalars && part.value->curvilinearScalars->domain.max[2] == 1.0f, "level numbers without the geopotential");
        const auto c = readNetcdfContents(file("wrf.nc"));
        bool helpers = bool(c);
        for (size_t i = 0; helpers && i < c.value->variables.size(); ++i) {
            const auto& v = c.value->variables[i];
            helpers = v.helper == (v.name == "XLONG" || v.name == "XLAT") && (v.name != "T2" || v.description == "TEMP at 2 M");
        }
        check(helpers, "coordinates told from fields, and WRF's descriptions");
    }

    std::cout << "ROMS output\n";
    {
        constexpr int nx = 5, ny = 4, nz = 3;
        const auto bottom = [](const double i, const double j) { return 100.0 + 10 * i + 4 * j; };
        const auto level = [](const double k) { return (k + 0.5) / nz - 1.0; };
        const double turn = 0.5;
        const auto write = [&](const std::string& name, const bool global) {
            const Writer w(name);
            const int t = w.dim("ocean_time", 2), sr = w.dim("s_rho", nz), sw = w.dim("s_w", nz + 1), er = w.dim("eta_rho", ny), xr = w.dim("xi_rho", nx),
                      eu = w.dim("eta_u", ny), xu = w.dim("xi_u", nx - 1), ev = w.dim("eta_v", ny - 1), xv = w.dim("xi_v", nx);
            const int s = w.var("s_rho", NC_DOUBLE, {sr}), cs = w.var("Cs_r", NC_DOUBLE, {sr}), hc = w.var("hc", NC_DOUBLE, {}), h = w.var("h", NC_DOUBLE, {er, xr}),
                      zeta = w.var("zeta", NC_FLOAT, {t, er, xr}), lon = w.var("lon_rho", NC_DOUBLE, {er, xr}), lat = w.var("lat_rho", NC_DOUBLE, {er, xr}),
                      angle = w.var("angle", NC_DOUBLE, {er, xr}), mask = w.var("mask_rho", NC_DOUBLE, {er, xr}), u = w.var("u", NC_FLOAT, {t, sr, eu, xu}),
                      v = w.var("v", NC_FLOAT, {t, sr, ev, xv}), up = w.var("w", NC_FLOAT, {t, sw, er, xr});
            w.att(s, "standard_name", "ocean_s_coordinate_g2");
            w.att(s, "formula_terms", "s: s_rho C: Cs_r eta: zeta depth: h depth_c: hc");
            w.att(s, "positive", "up");
            w.att(h, "units", "meter");
            w.att(angle, "units", "radians");
            w.att(mask, "long_name", "mask on RHO-points");
            w.att(u, "_FillValue", NC_FLOAT, {1e37});
            if (global) w.att(NC_GLOBAL, "coordinates", "lon_rho lat_rho");
            else for (const int each : {u, v, up, mask}) w.att(each, "coordinates", "lon_rho lat_rho s_rho ocean_time");
            w.end();
            std::vector<double> d[8], us, vs, ws;
            for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
                d[0].push_back(bottom(i, j));
                d[1].push_back(-90 + 0.1 * i + 0.02 * j);
                d[2].push_back(28 + 0.1 * j);
                d[3].push_back(turn);
                d[4].push_back(i > 2);
            }
            for (int k = 0; k < nz; ++k) d[5].push_back(level(k));
            for (int step = 0; step < 2; ++step) {
                for (int n = 0; n < nx * ny; ++n) d[6].push_back(step);
                for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i < nx - 1; ++i) {
                    us.push_back(k == 0 && j == 1 && i == 0 ? 1e37 : step * 100 + 10 * k + i);   // one side on land
                }
                for (int k = 0; k < nz; ++k) for (int j = 0; j < ny - 1; ++j) for (int i = 0; i < nx; ++i) vs.push_back(2 * j);
                for (int k = 0; k <= nz; ++k) for (int n = 0; n < nx * ny; ++n) ws.push_back(k);
            }
            w.put(s, d[5]);
            w.put(cs, d[5]);
            w.put(hc, {20});
            w.put(h, d[0]);
            w.put(zeta, d[6]);
            w.put(lon, d[1]);
            w.put(lat, d[2]);
            w.put(angle, d[3]);
            w.put(mask, d[4]);
            w.put(u, us);
            w.put(v, vs);
            w.put(up, ws);
        };
        const auto depth = [&](const double i, const double j, const int k, const double eta) {
            return eta + (eta + bottom(i, j)) * level(k);   // with C = s, whatever hc
        };
        for (const bool global : {false, true}) {
            const std::string name = global ? "roms-global.nc" : "roms.nc";
            write(name, global);
            std::cout << (global ? "  longitudes named for the whole file\n" : "  longitudes named by the variable\n");
            const auto u = readNetcdf(file(name), {.variable = "u", .step = 1});
            if (check(u && u.value->curvilinearScalars && u.value->axisNames[2] == "z", "  u stands at its depths" + (u ? "" : ": " + u.error))) {
                const auto& g = *u.value->curvilinearScalars;
                check(g.dims == Vec3i{nx - 1, ny, nz} && g.valueAt(2, 1, 2) == 122.0f, "  on its own points");
                check(std::abs(g.positionAt(2, 1, 0)[2] + g.domain.origin[2] - depth(2.5, 1, 0, 1)) < 1e-4, "  between the centres' depths");
            }
            const auto flow = readNetcdfVectors(file(name), {"u", "v", "w"}, {.step = 1});
            if (!check(flow && flow.value->curvilinearVectors, "  u, v and w together" + (flow ? "" : ": " + flow.error))) continue;
            const auto& g = *flow.value->curvilinearVectors;
            const auto is = [&](const int i, const int j, const int k, const double x, const double y, const double z) {
                const Vec3f& got = g.valueAt(i, j, k);
                return std::abs(got[0] - (x * std::cos(turn) - y * std::sin(turn))) < 1e-4 && std::abs(got[1] - (x * std::sin(turn) + y * std::cos(turn))) < 1e-4 &&
                       std::abs(got[2] - z) < 1e-5;
            };
            check(g.dims == Vec3i{nx, ny, nz} && flow.value->axisNames[0] == "lon_rho" && flow.value->times.size() == 2, "  at the cells' centres");
            check(is(2, 1, 1, 111.5, 1, 1.5), "  averaged, and turned to east and north");
            check(is(0, 0, 2, 120, 0, 2.5) && is(nx - 1, ny - 1, 2, 123, 4, 2.5), "  the outermost take the side they have");
            check(is(1, 1, 0, 0.5 * 101, 1, 0.5), "  a side on land lets nothing through");
            const Vec3f& p = g.positionAt(3, 2, 1);
            check(std::abs(p[0] + g.domain.origin[0] + 89.66) < 1e-4 && std::abs(p[2] + g.domain.origin[2] - depth(3, 2, 1, 1)) < 1e-4, "  placed there");
            const auto mask = readNetcdf(file(name), {.variable = "mask_rho"});
            bool whole = mask && mask.value->categories && mask.value->volume;
            for (size_t i = 0; whole && i < mask.value->volume->data.size(); ++i) {
                const float x = mask.value->volume->data[i];
                whole = x == 0.0f || x == 1.0f || mask.value->volume->isMissing(i);
            }
            check(whole, "  a mask is not blended");
        }
        const auto raw = readNetcdfVectors(file("roms.nc"), {"u", "v", ""}, {.coordinates = false});
        check(raw && raw.value->vectorField && std::abs(raw.value->vectorField->values[size_t(nx * ny + nx + 2)][0] - 11.5f) < 1e-5f,
            "along the grid's own lines without coordinates");
        const auto c = readNetcdfContents(file("roms-global.nc"));
        bool helper = false;
        for (size_t i = 0; c && i < c.value->variables.size(); ++i) helper = helper || (c.value->variables[i].name == "lon_rho" && c.value->variables[i].helper);
        check(helper, "coordinates of the whole file are helpers");
    }

    std::cout << "groups, chunks and vectors\n";
    {
        {
            const Writer w("groups.nc");
            const int z = w.dim("z", 7), y = w.dim("y", 6), x = w.dim("x", 5), c = w.dim("component", 3), odd = w.dim("x_stag", 6);
            int flow;
            ok(nc_def_grp(w.id, "flow", &flow));
            const int p = w.var("p", NC_DOUBLE, {z, y, x}, flow);
            const size_t chunks[3] = {3, 4, 2};
            ok(nc_def_var_chunking(flow, p, NC_CHUNKED, chunks));
            ok(nc_def_var_deflate(flow, p, 1, 1, 6));
            const int a = w.var("u", NC_FLOAT, {z, y, x}), b = w.var("v", NC_FLOAT, {z, y, x}), k = w.var("w", NC_FLOAT, {z, y, x}),
                      t = w.var("u_stag", NC_FLOAT, {z, y, odd}), all = w.var("velocity", NC_FLOAT, {z, y, x, c});
            w.end();
            const auto n = numbered(210);
            ok(nc_put_var_double(flow, p, n.data()));
            w.put(a, n);
            std::vector<double> twice = n, thrice = n, joined;
            for (size_t i = 0; i < n.size(); ++i) {
                twice[i] *= 2;
                thrice[i] *= 3;
                joined.insert(joined.end(), {n[i], twice[i], thrice[i]});
            }
            twice[9] = NC_FILL_FLOAT;
            w.put(b, twice);
            w.put(k, thrice);
            w.put(t, numbered(252));
            w.put(all, joined);
        }
        const auto p = readNetcdf(file("groups.nc"), {.variable = "/flow/p"});
        bool same = p && p.value->volume && p.value->volume->data.size() == 210;
        for (size_t i = 0; same && i < 210; ++i) same = p.value->volume->data[i] == float(i);
        check(same, "a compressed variable in a group, every sample");
        const auto v = readNetcdfVectors(file("groups.nc"), {"u", "v", "w"});
        check(v && v.value->vectorField && v.value->vectorField->at(1, 2, 3) == Vec3f{101, 202, 303}, "three variables make a vector field");
        check(v && v.value->vectorField->values[9] == Vec3f{0, 0, 0}, "zero where a component is missing");
        const auto flat = readNetcdfVectors(file("groups.nc"), {"u", "v", ""});
        check(flat && flat.value->vectorField->at(1, 2, 3) == Vec3f{101, 202, 0}, "two of them, with no z");
        const auto one = readNetcdfVectors(file("groups.nc"), {"velocity", "", ""});
        check(one && one.value->vectorField->at(1, 2, 3) == Vec3f{101, 202, 303}, "and so does one variable of three components");
        const auto staggered = readNetcdfVectors(file("groups.nc"), {"u", "u_stag", ""});
        check(!staggered && has(staggered.error, "staggered"), "components on different grids are refused");
        check(!readNetcdfVectors(file("groups.nc"), {"u", "", ""}), "a scalar alone is no vector");
    }

    std::cout << "plain HDF5\n";
    {
        std::ofstream(file("plain.h5"), std::ios::binary).write(reinterpret_cast<const char*>(kPlainHdf5), std::streamsize(sizeof kPlainHdf5));
        const auto c = readNetcdfContents(file("plain.h5"));
        check(c && c.value->variables.size() == 2 && c.value->defaultVariable == "scan/ct", "its datasets are listed" + (c ? std::string{} : ": " + c.error));
        const auto v = readNetcdf(file("plain.h5"));
        check(v && v.value->volume->dims == Vec3i{4, 4, 4} && v.value->volume->at(1, 2, 3) == 57.0f && v.value->volume->axisNames[0].empty(),
            "without named dimensions, the last is x");
        check(v && v.value->volume->at(3, 3, 3) == 65535.0f && !v.value->volume->hasMissing(), "65535 is a sample there, not a fill value");
        const auto f = readNetcdfVectors(file("plain.h5"), {"velocity", "", ""});
        check(f && f.value->vectorField->dims == Vec3i{4, 3, 2} && f.value->vectorField->at(1, 0, 0) == Vec3f{3, 4, 5}, "vectors, too");
    }

    std::cout << "hostile and broken files\n";
    {
        {
            const Writer w("sparse.nc");
            const int z = w.dim("z", 1200), y = w.dim("y", 1200), x = w.dim("x", 1200), h = w.dim("h", size_t{1} << 40);
            const int v = w.var("v", NC_FLOAT, {z, y, x});
            const size_t chunks[3] = {64, 64, 64};
            ok(nc_def_var_chunking(w.id, v, NC_CHUNKED, chunks));
            const int e = w.var("endless", NC_FLOAT, {h, y});
            const int l = w.dim("lon", size_t{1} << 30), two = w.dim("two", 2);
            w.var("lon", NC_DOUBLE, {l});
            w.var("wide", NC_BYTE, {two, l});
            const size_t few[2] = {64, 64};
            ok(nc_def_var_chunking(w.id, e, NC_CHUNKED, few));
        }
        const auto v = readNetcdf(file("sparse.nc"), {.variable = "v"});
        check(!v && has(v.error, "far more data"), "a few bytes that claim 1200^3 samples are refused");
        const auto e = readNetcdf(file("sparse.nc"), {.variable = "endless"});
        check(!e && has(e.error, "2^31"), "and so are 2^40 rows");
        const auto l = readNetcdf(file("sparse.nc"), {.variable = "wide"});
        check(!l && has(l.error, "'lon' declares"), "and 2^30 coordinates");

        check(!readNetcdf(file("nothing.nc")) && !readNetcdf("https://127.0.0.1:9/x.nc") && !readNetcdf(dir.string()),
            "no file, an address and a folder are refused");
        std::ofstream(file("text.nc")) << "this is not a NetCDF file";
        check(!readNetcdf(file("text.nc")), "and so is text");
        const auto none = readNetcdf(file("classic.nc"), {.variable = "salt"});
        check(!none && has(none.error, "'salt'") && has(none.error, "classic.nc"), "an error names the variable and the file");
        check(!readNetcdf(file("classic.nc"), {.variable = "lat"}), "one axis is no field");
        {
            const Writer w("words.nc");
            const int a = w.dim("a", 3), b = w.dim("b", 3);
            w.var("names", NC_CHAR, {a, b});
        }
        check(!readNetcdf(file("words.nc")) && !readNetcdf(file("words.nc"), {.variable = "names"}), "nor is text in a variable");

        // A count of 2^31 - 1 dimensions, which netcdf-c takes at its word.
        std::fstream dims(file("offset64.nc"), std::ios::in | std::ios::out | std::ios::binary);
        dims.seekp(12).write("\x7f\xff\xff\xff", 4);
        dims.close();
        const auto many = readNetcdfContents(file("offset64.nc"));
        check(!many && has(many.error, "damaged header"), "a classic header that claims more than the file holds is refused");

        // Cut short and damaged anywhere: an error or some data, no crash.
        std::mt19937 random(7);
        int refused = 0;
        for (const char* name : {"classic.nc", "groups.nc", "packed.nc"}) {
            std::ifstream in(file(name), std::ios::binary);
            const std::string bytes{std::istreambuf_iterator<char>(in), {}};
            for (int i = 0; i < 150; ++i) {
                std::string broken = bytes;
                if (i % 3 == 0) broken.resize(random() % bytes.size());
                else for (int k = 0; k < 8; ++k) broken[random() % std::min<size_t>(broken.size(), i % 3 == 1 ? 4096 : broken.size())] = char(random());
                std::ofstream(file("broken.nc"), std::ios::binary) << broken;
                if (!readNetcdfContents(file("broken.nc"))) ++refused;
                (void)readNetcdf(file("broken.nc"));
            }
        }
        check(refused > 0, "450 damaged files: refused or read, without a crash");
    }

    std::cout << "\nread in parts\n";
    {
        // Over 2048 samples along x, packed, with gaps and falling latitudes: compressed chunks, and not.
        const size_t nx = 2100, ny = 45, nz = 38;
        std::vector<double> x(nx), y(ny), z(nz), data(2 * nx * ny * nz);
        for (size_t i = 0; i < nx; ++i) x[i] = 0.5 * double(i);
        for (size_t i = 0; i < ny; ++i) y[i] = 60.0 - double(i);
        for (size_t i = 0; i < nz; ++i) z[i] = 10.0 * double(i);
        for (size_t i = 0; i < data.size(); ++i) {
            const size_t at = i % nx, row = i / nx;
            data[i] = at > 1000 && at < 1100 && row % 3 ? -32768.0 : std::round(8000.0 * std::sin(0.01 * double(at)) + double(row % 97) * 20.0);
        }
        for (const int mode : {NC_NETCDF4, 0}) {
            const std::string name = mode ? "long-chunked.nc" : "long-classic.nc";
            {
                const Writer w(name, mode);
                const int t = w.dim("time", 2), k = w.dim("depth", nz), j = w.dim("lat", ny), i = w.dim("lon", nx);
                const int vz = w.var("depth", NC_DOUBLE, {k}), vy = w.var("lat", NC_DOUBLE, {j}), vx = w.var("lon", NC_DOUBLE, {i});
                const int v = w.var("temp", NC_SHORT, {t, k, j, i});
                w.att(v, "scale_factor", NC_DOUBLE, {0.01});
                w.att(v, "_FillValue", NC_SHORT, {-32768.0});
                w.att(vy, "units", "degrees_north");
                w.att(v, "units", "degC");
                if (mode) {
                    const size_t chunks[4] = {1, 7, 20, 300};
                    ok(nc_def_var_chunking(w.id, v, NC_CHUNKED, chunks));
                    ok(nc_def_var_deflate(w.id, v, 1, 1, 1));
                }
                w.end();
                w.put(vz, z);
                w.put(vy, y);
                w.put(vx, x);
                w.put(v, data);
            }
            const auto whole = readNetcdf(file(name), {.variable = "temp", .step = 1});
            const auto parts = readNetcdf(file(name), {.variable = "temp", .step = 1, .maxSamples = 200'000});
            if (!check(whole && parts && parts.value->volume && parts.value->volume->detail, name)) continue;
            const Volume3D& all = *whole.value->volume;
            const Volume3D& some = *parts.value->volume;
            const VolumeDetail& detail = *some.detail;
            check(!all.detail && some.data.size() <= 200'000 && detail.coarseLevel == 2 && detail.dims == all.dims && some.unit == "degC" &&
                some.domain.max == all.domain.max && some.domain.min == all.domain.min, "  a coarser volume over the same box");
            const Volume3D coarse = coarseVolume(all, 4);
            bool same = coarse.dims == some.dims;
            for (size_t i = 0; same && i < coarse.data.size(); ++i) {
                same = coarse.isMissing(i) == some.isMissing(i) && (coarse.isMissing(i) || std::abs(coarse.data[i] - some.data[i]) < 1.0e-3f);
            }
            check(same, "  its samples the means of the file's");
            const auto [lo, hi] = all.valueRange();
            check(detail.min == lo && detail.max == hi && detail.gaps, "  the range and gaps of the whole");
            const Vec3i first{980, 11, 5}, count{150, 20, 31};
            std::vector<float> box(150 * 20 * 31);
            bool equal = detail.read(first, count, box);
            for (size_t i = 0; equal && i < box.size(); ++i) {
                const size_t at = all.index(first[0] + int(i % 150), first[1] + int(i / 150 % 20), first[2] + int(i / 3000));
                equal = all.isMissing(at) ? std::isnan(box[i]) : box[i] == all.data[at];
            }
            check(equal, "  a box out of its middle");
            check(!readNetcdf(file(name), {.variable = "temp", .maxSamples = 10'000'000}).value->volume->detail, "  read whole when it is not too large");
        }
    }

    std::cout << "\nsamples kept from the first reading\n";
    {
        constexpr size_t kLayer = size_t{2100} * 45 * sizeof(float);
        const auto whole = readNetcdf(file("long-classic.nc"), {.variable = "temp"});
        const Volume3D& all = *whole.value->volume;
        const auto wrong = [&all](const VolumeDetail& detail, const Vec3i& first, const Vec3i& count) {
            std::vector<float> box(size_t(count[0]) * size_t(count[1]) * size_t(count[2]));
            if (!detail.read(first, count, box)) return box.size();
            size_t out = 0;
            for (size_t i = 0; i < box.size(); ++i) {
                const size_t row = i / size_t(count[0]);
                const size_t at = all.index(first[0] + int(i % size_t(count[0])), first[1] + int(row % size_t(count[1])), first[2] + int(row / size_t(count[1])));
                out += all.isMissing(at) ? !std::isnan(box[i]) : box[i] != all.data[at];
            }
            return out;
        };
        const auto inPieces = [&](const VolumeDetail& d) {
            size_t out = 0;
            for (int z = 0; z < 38; z += 5) for (int x = 0; x < 2100; x += 700) out += wrong(d, {x, 3, z}, {700, 31, std::min(9, 38 - z)});
            return out;
        };
        // Once its samples in the file are gone, only those kept are as they were.
        for (const int kept : {0, 10, 38}) {
            const std::string name = "gone.nc";
            std::filesystem::copy_file(file("long-classic.nc"), file(name), std::filesystem::copy_options::overwrite_existing);
            const auto parts = readNetcdf(file(name), {.variable = "temp", .maxSamples = 200'000, .keepBytes = kLayer * size_t(kept) + 100});
            const VolumeDetail& detail = *parts.value->volume->detail;
            const std::string what = std::to_string(kept) + " layers";
            check(inPieces(detail) == 0 && wrong(detail, {0, 0, 0}, all.dims) == 0, what + ": the file's samples");
            {
                std::fstream f(file(name), std::ios::in | std::ios::out | std::ios::binary);
                const std::vector<char> zeros(std::filesystem::file_size(file(name)) - 65536, 0);
                f.seekp(65536);
                f.write(zeros.data(), std::streamsize(zeros.size()));
            }
            check((kept == 0 || wrong(detail, {0, 0, 0}, {2100, 45, kept}) == 0) && (kept == 38 || wrong(detail, {0, 0, kept + 1}, {2100, 45, 37 - kept}) > 0),
                "  those kept are not read again");
        }

        // Room for a step and a half: the ones before last give theirs up, while they are read.
        NetcdfSteps steps(file("long-chunked.nc"), {.variable = "temp", .maxSamples = 200'000, .keepBytes = kLayer * 57});
        const auto first = steps.read(0);
        std::atomic<bool> stop{false};
        std::atomic<size_t> bad{0}, times{0};
        std::thread reader([&] { while (!stop || times == 0) { bad += inPieces(*first.value->volume->detail); ++times; } });
        std::vector<std::shared_ptr<Volume3D>> held;
        for (const size_t s : {1, 0, 1, 0, 0}) held.push_back(steps.read(s).value->volume);
        stop = true;
        reader.join();
        check(bad == 0 && inPieces(*first.value->volume->detail) == 0 && inPieces(*held[1]->detail) == 0 && inPieces(*held[4]->detail) == 0,
            "steps that share the room read as before");
        check(inPieces(*held[0]->detail) > 0, "  and each its own samples");
    }

    std::cout << "\nevery type of number\n";
    {
        const std::pair<nc_type, const char*> types[] = {{NC_BYTE, "byte"}, {NC_UBYTE, "ubyte"}, {NC_SHORT, "short"}, {NC_USHORT, "ushort"}, {NC_INT, "int"},
            {NC_UINT, "uint"}, {NC_INT64, "int64"}, {NC_UINT64, "uint64"}, {NC_FLOAT, "float"}, {NC_DOUBLE, "double"}};
        std::vector<double> data = numbered(4 * 5 * 6);
        {
            const Writer w("types.nc");
            const int k = w.dim("depth", 4), j = w.dim("lat", 5), i = w.dim("lon", 6);
            const int vx = w.var("lon", NC_DOUBLE, {i});
            std::vector<int> v;
            for (const auto& [type, name] : types) {
                v.push_back(w.var(name, type, {k, j, i}));
                w.att(v.back(), "_FillValue", type, {7});
            }
            w.end();
            w.put(vx, {5, 4, 3, 2, 1, 0});      // so that rows are turned round
            for (const int id : v) w.put(id, data);
        }
        for (const auto& [type, name] : types) {
            for (const bool turned : {true, false}) {
                const auto r = readNetcdf(file("types.nc"), {.variable = name, .coordinates = turned});
                bool same = r && r.value->volume && r.value->volume->data.size() == data.size();
                for (size_t n = 0; same && n < data.size(); ++n) {
                    const size_t at = turned ? n / 6 * 6 + 5 - n % 6 : n;
                    same = r.value->volume->isMissing(n) == (at == 7) && (at == 7 || r.value->volume->data[n] == float(data[at]));
                }
                check(same, std::string(name) + (turned ? "" : ", rows as they are"));
            }
        }
    }

    std::cout << "\ncurved and uneven grids read in parts\n";
    {
        // Against the whole file resampled to the same samples.
        const auto compare = [&](const std::string& name, const NetcdfSelection& select, const char* what, const size_t keep = size_t{1} << 30) {
            const auto whole = readNetcdf(file(name), select);
            NetcdfSelection some = select;
            some.maxSamples = 400;
            some.keepBytes = keep;
            const auto parts = readNetcdf(file(name), some);
            if (!check(whole && parts && parts.value->volume && parts.value->volume->detail, std::string(what) + (parts ? "" : ": " + parts.error))) return;
            const Volume3D& coarse = *parts.value->volume;
            const VolumeDetail& detail = *coarse.detail;
            const Resampling how = whole.value->categories ? Resampling::Nearest : Resampling::Linear;
            const auto all = whole.value->curvilinearScalars ? resampleToVolume(*whole.value->curvilinearScalars, detail.dims, how)
                                                             : resampleToVolume(*whole.value->rectilinearScalars, detail.dims, how);
            if (!check(all != nullptr, "  the whole")) return;
            std::vector<float> box(all->data.size());
            size_t wrong = 0, present = 0;
            const float slack = 1.0e-4f * (all->valueRange().second - all->valueRange().first);
            if (check(detail.read({0, 0, 0}, detail.dims, box), "  read")) {
                for (size_t i = 0; i < box.size(); ++i) {
                    present += std::isfinite(box[i]);
                    wrong += all->isMissing(i) == std::isfinite(box[i]) || (!all->isMissing(i) && std::abs(all->data[i] - box[i]) > slack);
                }
            }
            check(present > 20 && wrong == 0, "  the samples of the whole file resampled (" + std::to_string(wrong) + " of " + std::to_string(box.size()) + " differ)");
            const Volume3D means = nextLevel(*all, detail.nearest);
            bool same = detail.coarseLevel > 1 || means.dims == detail.coarse[0].dims;
            for (size_t i = 0; detail.coarseLevel == 1 && same && i < means.data.size(); ++i) {
                same = means.isMissing(i) == detail.coarse[0].isMissing(i) && (means.isMissing(i) || std::abs(means.data[i] - detail.coarse[0].data[i]) <= slack);
            }
            const auto [lo, hi] = all->valueRange();
            check(same && std::abs(detail.min - lo) <= slack && std::abs(detail.max - hi) <= slack, "  its means and range");
            const auto near = [](const double a, const double b) { return std::abs(a - b) < 1.0e-3 * (1.0 + std::abs(b)); };
            bool placed = coarse.axisNames == whole.value->axisNames && parts.value->zDown == whole.value->zDown;
            for (size_t a = 0; a < 3; ++a) {
                placed = placed && near(coarse.domain.origin[a] + coarse.domain.min[a], all->domain.origin[a] + all->domain.min[a]) &&
                         near(coarse.domain.origin[a] + coarse.domain.max[a], all->domain.origin[a] + all->domain.max[a]);
            }
            check(placed, "  over the same box");
        };
        constexpr int nx = 24, ny = 20, nz = 9;
        {
            const Writer w("sea.nc");
            const int z = w.dim("s_rho", nz), y = w.dim("eta_rho", ny), x = w.dim("xi_rho", nx), yu = w.dim("eta_u", ny), xu = w.dim("xi_u", nx - 1);
            const int s = w.var("s_rho", NC_DOUBLE, {z}), cs = w.var("cs", NC_DOUBLE, {z}), hc = w.var("hc", NC_DOUBLE, {}), h = w.var("h", NC_DOUBLE, {y, x}),
                      e = w.var("zeta", NC_DOUBLE, {y, x}), lon = w.var("lon_rho", NC_DOUBLE, {y, x}), lat = w.var("lat_rho", NC_DOUBLE, {y, x}),
                      lonu = w.var("lon_u", NC_DOUBLE, {yu, xu}), latu = w.var("lat_u", NC_DOUBLE, {yu, xu}), t = w.var("temp", NC_FLOAT, {z, y, x}),
                      u = w.var("u", NC_FLOAT, {z, yu, xu}), kind = w.var("kind", NC_INT, {z, y, x});
            w.att(s, "standard_name", "ocean_s_coordinate_g2");
            w.att(s, "formula_terms", "s: s_rho C: cs eta: zeta depth: h depth_c: hc");
            for (const int c : {lon, lonu}) w.att(c, "units", "degrees_east");
            for (const int c : {lat, latu}) w.att(c, "units", "degrees_north");
            w.att(t, "coordinates", "lon_rho lat_rho");
            w.att(kind, "coordinates", "lon_rho lat_rho");
            w.att(kind, "flag_meanings", "sand rock water");
            w.att(u, "coordinates", "lon_u lat_u");
            w.att(t, "_FillValue", NC_FLOAT, {1.0e30});
            const size_t chunks[3] = {4, 7, 24};
            ok(nc_def_var_chunking(w.id, t, NC_CHUNKED, chunks));
            w.end();
            std::vector<double> d[12];
            const auto place = [](const double i, const double j, std::vector<double>& a, std::vector<double>& b) {
                a.push_back(10.0 + 0.0866 * i - 0.05 * j + 0.002 * j * j);
                b.push_back(50.0 + 0.05 * i + 0.0866 * j);
            };
            for (int k = 0; k < nz; ++k) {
                const double level = (k + 0.5) / nz - 1.0;
                d[0].push_back(level);
                d[1].push_back(-level * level);
                for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
                    d[6].push_back(i > 15 && j < 4 ? 1.0e30 : std::sin(0.4 * i) + 0.2 * j + 0.3 * k);
                    d[7].push_back((i / 5 + j / 4 + k / 3) % 3);
                    if (i + 1 < nx) d[8].push_back(0.1 * i * j - k);
                    if (k > 0) continue;
                    d[2].push_back(40.0 + 30.0 * i + 5.0 * j);
                    d[3].push_back(0.05 * i);
                    place(i, j, d[4], d[5]);
                    if (i + 1 < nx) place(i + 0.5, j, d[9], d[10]);
                }
            }
            w.put(s, d[0]);
            w.put(cs, d[1]);
            w.put(hc, {20});
            w.put(h, d[2]);
            w.put(e, d[3]);
            w.put(lon, d[4]);
            w.put(lat, d[5]);
            w.put(lonu, d[9]);
            w.put(latu, d[10]);
            w.put(t, d[6]);
            w.put(kind, d[7]);
            w.put(u, d[8]);
        }
        compare("sea.nc", {.variable = "temp"}, "ROMS, with gaps");
        compare("sea.nc", {.variable = "u"}, "  at the cells' sides");
        compare("sea.nc", {.variable = "kind"}, "  kinds");
        {
            const Writer w("air.nc");
            const int t = w.dim("Time", 2), z = w.dim("bottom_top", nz), y = w.dim("south_north", ny), x = w.dim("west_east", nx), zs = w.dim("bottom_top_stag", nz + 1),
                      xs = w.dim("west_east_stag", nx + 1);
            const int lon = w.var("XLONG", NC_FLOAT, {t, y, x}), lat = w.var("XLAT", NC_FLOAT, {t, y, x}), ph = w.var("PH", NC_FLOAT, {t, zs, y, x}),
                      phb = w.var("PHB", NC_FLOAT, {t, zs, y, x}), warm = w.var("T", NC_FLOAT, {t, z, y, x}), u = w.var("U", NC_FLOAT, {t, z, y, xs}),
                      up = w.var("W", NC_FLOAT, {t, zs, y, x});
            w.end();
            std::vector<double> d[7];
            for (int s = 0; s < 2; ++s) for (int k = 0; k <= nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i <= nx; ++i) {
                if (k < nz) d[5].push_back(i * 0.3 + std::cos(0.3 * j) + s);
                if (i == nx) continue;
                if (k < nz) d[4].push_back(std::sin(0.3 * i + s) * k + j);
                d[2].push_back(9.81 * (5.0 * s + 2.0 * i));
                d[3].push_back(9.81 * (60.0 * k * (k + 1) + 300.0 * std::exp(-0.02 * ((i - 12) * (i - 12) + (j - 9) * (j - 9)))));
                d[6].push_back(k * 0.5 + 0.1 * i);
                if (k > 0) continue;
                d[0].push_back(-90.0 + 0.1 * i + 0.01 * j);
                d[1].push_back(40.0 + 0.1 * j - 0.01 * i);
            }
            w.put(lon, d[0]);
            w.put(lat, d[1]);
            w.put(ph, d[2]);
            w.put(phb, d[3]);
            w.put(warm, d[4]);
            w.put(u, d[5]);
            w.put(up, d[6]);
        }
        compare("air.nc", {.variable = "T", .step = 1}, "WRF");
        compare("air.nc", {.variable = "U"}, "  staggered along x");
        compare("air.nc", {.variable = "W"}, "  staggered along z");
        compare("air.nc", {.variable = "W"}, "  with some of its layers kept", 8000);
        compare("air.nc", {.variable = "U"}, "  and none", 0);
        check(!readNetcdf(file("air.nc"), {.variable = "T", .maxSamples = 100'000}).value->volume, "  read whole when it is not too large");
        {
            const Writer w("uneven.nc");
            const int k = w.dim("depth", 6), j = w.dim("lat", 20), i = w.dim("lon", 20);
            const int vz = w.var("depth", NC_DOUBLE, {k}), vy = w.var("lat", NC_DOUBLE, {j}), v = w.var("temp", NC_FLOAT, {k, j, i});
            w.var("map", NC_FLOAT, {j, i});
            w.end();
            std::vector<double> y;
            for (int n = 0; n < 20; ++n) y.push_back(50.0 - n - 0.02 * n * n);
            w.put(vz, {0.0, 1.0, 5.0, 12.0, 14.0, 30.0});
            w.put(vy, y);
            w.put(v, numbered(2400));
        }
        compare("uneven.nc", {.variable = "temp"}, "uneven axes, falling latitudes");
        std::cout << "\nsteps read ahead\n";
        {
            const auto wait = [](const NetcdfSteps& steps, const size_t step) {
                for (int i = 0; i < 1000 && !steps.ready(step); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
                return steps.ready(step);
            };
            const auto samplesOf = [](const VolumeDetail& d) {
                std::vector<float> out(size_t(d.dims[0]) * size_t(d.dims[1]) * size_t(d.dims[2]));
                if (!d.read({0, 0, 0}, d.dims, out)) out.clear();
                return out;
            };
            NetcdfSteps steps(file("air.nc"), {.variable = "T", .maxSamples = 400});
            check(!steps.ready(0), "nothing before the first is asked for");
            const auto first = steps.read(0);
            const auto alone = readNetcdf(file("air.nc"), {.variable = "T", .maxSamples = 400});
            if (check(first && first.value->volume, "the first step")) {
                const auto a = samplesOf(*first.value->volume->detail), b = samplesOf(*alone.value->volume->detail);
                check(!a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, "  as it is by itself");
            }
            check(wait(steps, 1), "the next is read meanwhile");
            const auto second = steps.read(1);
            const auto whole = readNetcdf(file("air.nc"), {.variable = "T", .step = 1});
            if (check(second && second.value->volume && second.value->volume->domain.max == first.value->volume->domain.max, "  in the same box")) {
                const VolumeDetail& d = *second.value->volume->detail;
                const auto a = samplesOf(d);
                const auto& grid = *whole.value->curvilinearScalars;
                size_t n = 0, both = 0, wrong = 0;
                for (int k = 0; k < d.dims[2]; ++k) for (int j = 0; j < d.dims[1]; ++j) for (int i = 0; i < d.dims[0]; ++i, ++n) {
                    Vec3f p;
                    for (size_t axis = 0; axis < 3; ++axis) {
                        const int at = axis == 0 ? i : axis == 1 ? j : k;
                        p[axis] = float(d.domain.origin[axis] + d.domain.min[axis] + double(d.domain.max[axis] - d.domain.min[axis]) * at / (d.dims[axis] - 1) -
                                        grid.domain.origin[axis]);
                    }
                    if (std::isnan(a[n]) || !(grid.cellLengthAt(p) > 0.0f)) continue;
                    ++both;
                    wrong += std::abs(a[n] - grid.sampleTrilinear(p)) > 0.02f;
                }
                check(both > a.size() / 3 && wrong == 0, "  its values where they belong");
            }
            check(wait(steps, 0) && steps.read(0) && !steps.read(2), "round to the first, and no step past the last");
            check(steps.read(1) && steps.read(1), "a step again");

            NetcdfSteps even(file("long-chunked.nc"), {.variable = "temp", .maxSamples = 200'000}), all(file("long-chunked.nc"), {.variable = "temp"}),
                alone1(file("long-chunked.nc"), {.variable = "temp"}, false);
            check(even.read(0) && wait(even, 1) && even.read(1).value->volume->detail, "evenly spaced ones too");
            if (check(all.read(0) && wait(all, 1), "and ones read whole")) {
                const auto a = all.read(1), b = readNetcdf(file("long-chunked.nc"), {.variable = "temp", .step = 1});
                const auto &x = a.value->volume->data, &y = b.value->volume->data;
                check(x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0, "  as they are by themselves");
            }
            check(alone1.read(0) && !alone1.ready(1) && alone1.read(1), "not when it is not asked for");
        }

        const auto flat = readNetcdf(file("uneven.nc"), {.variable = "map", .maxSamples = 100});
        check(!flat && has(flat.error, "flat"), "a flat map over the limit is refused");
        check(readNetcdf(file("uneven.nc"), {.variable = "temp", .coordinates = false, .maxSamples = 100}).value->volume != nullptr, "by sample numbers");
    }

    std::filesystem::remove_all(dir);
    return finish("netcdf-files");
}
