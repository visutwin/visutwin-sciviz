// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 26.12.2026
//
// Opens a NetCDF or HDF5 file and shows any of its fields as a volume, a surface of one value, a
// slice or a map, step by step through its time. Steps are read in the background, the next one ahead, and fade into each
// other while playing. A field too large for memory is read in parts, as the view needs them.
//
//   visutwin-netcdf-viewer [file [variable]] [--at dimension=index]... [--max-samples count]
//
// --at picks an index along a dimension that is no axis (an ensemble member). --max-samples is
// the largest step kept whole in memory (64e6; 0 for any). With no file, a small made-up ocean is
// written to the temporary folder and opened.
//
// Controls:
//   LMB/RMB  orbit      Shift/MMB  pan      Wheel/Pinch  zoom      F  focus    R  reset    ESC  quit
//   V  next variable                        Space  play / pause    Left / Right  a step back / on
//   D  volume on / off  S  slice on / off   1 2 3  slice across x, y, z    Down / Up  move it
//   I  surface on / off - =  its value down / up                    P  value under the pointer, on the slice
//   C  next colour map  M  composite / maximum intensity            B  axes on / off
//   X  fade between steps while playing, on / off
//   W  fit the colours to this step (they otherwise stay, so that steps compare)
//

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <netcdf.h>

#include "core/log.h"
#include "exampleApp.h"
#include "../components/colorLegend.h"
#include "../components/isosurface.h"
#include "../components/probe.h"
#include "../components/slice.h"
#include "../components/volumeAxes.h"
#include "../components/volumeRender.h"
#include "../data/transferFunctionPresets.h"
#include "../io/netcdfFiles.h"
#include "../volumeDetail.h"

using namespace visutwin::canvas;

namespace
{
    constexpr float kAcross = 10.0f;        // the longest side drawn
    constexpr float kTall = 0.35f;          // height to width where the units do not say
    constexpr float kLeastSide = 0.15f;     // of the longest, where they do
    constexpr size_t kWhole = 64'000'000;   // samples of a step kept in memory
    constexpr float kEachStep = 0.15f;      // seconds, while playing
    constexpr float kEachLargeStep = 0.6f;  // of a step read in parts
    constexpr float kForBricks = 8.0f;      // seconds at most to wait until the next step is sharp: coarse ones have ragged edges

    /// Time, uneven depths and packed samples with land missing, as ocean models write them.
    std::string writeSampleOcean()
    {
        constexpr size_t nt = 12, nz = 16, ny = 72, nx = 120;
        const std::string path = (std::filesystem::temp_directory_path() / "visutwin-sample-ocean.nc").string();
        int file = -1, status = nc_create(path.c_str(), NC_CLOBBER | NC_NETCDF4, &file);
        if (status != NC_NOERR) {
            spdlog::error("{}: {}", path, nc_strerror(status));
            return {};
        }
        const auto call = [&](const int result) { if (status == NC_NOERR) status = result; };
        const auto text = [&](const int v, const char* name, const std::string& value) {
            call(nc_put_att_text(file, v, name, value.size(), value.c_str()));
        };
        int dims[4], vt, vz, vy, vx, temperature, height;
        call(nc_def_dim(file, "time", nt, &dims[0]));
        call(nc_def_dim(file, "depth", nz, &dims[1]));
        call(nc_def_dim(file, "lat", ny, &dims[2]));
        call(nc_def_dim(file, "lon", nx, &dims[3]));
        call(nc_def_var(file, "time", NC_DOUBLE, 1, &dims[0], &vt));
        call(nc_def_var(file, "depth", NC_DOUBLE, 1, &dims[1], &vz));
        call(nc_def_var(file, "lat", NC_DOUBLE, 1, &dims[2], &vy));
        call(nc_def_var(file, "lon", NC_DOUBLE, 1, &dims[3], &vx));
        call(nc_def_var(file, "temperature", NC_SHORT, 4, dims, &temperature));
        const int flat[3] = {dims[0], dims[2], dims[3]};
        call(nc_def_var(file, "surface_height", NC_FLOAT, 3, flat, &height));
        text(NC_GLOBAL, "title", "A made-up ocean basin, not a model or a measurement");
        text(vt, "units", "days since 2026-01-01");
        text(vz, "units", "m");
        text(vz, "positive", "down");
        text(vy, "units", "degrees_north");
        text(vx, "units", "degrees_east");
        text(temperature, "long_name", "made-up water temperature");
        text(temperature, "units", "degC");
        text(height, "long_name", "made-up sea surface height");
        text(height, "units", "m");
        constexpr short land = -32768;
        constexpr double scale = 0.001, offset = 15.0;
        constexpr float noHeight = 1.0e20f;
        call(nc_put_att_short(file, temperature, "_FillValue", NC_SHORT, 1, &land));
        call(nc_put_att_double(file, temperature, "scale_factor", NC_DOUBLE, 1, &scale));
        call(nc_put_att_double(file, temperature, "add_offset", NC_DOUBLE, 1, &offset));
        call(nc_put_att_float(file, height, "_FillValue", NC_FLOAT, 1, &noHeight));
        call(nc_enddef(file));

        std::vector<double> t(nt), z(nz), y(ny), x(nx);
        for (size_t i = 0; i < nt; ++i) t[i] = 5.0 * double(i);
        for (size_t i = 0; i < nz; ++i) z[i] = 4000.0 * std::pow(double(i) / double(nz - 1), 2.0);
        for (size_t i = 0; i < ny; ++i) y[i] = 20.0 + 0.5 * double(i);
        for (size_t i = 0; i < nx; ++i) x[i] = -75.0 + 0.5 * double(i);
        std::vector<short> warm;
        std::vector<float> high;
        for (const double day : t) {
            // Two eddies drifting west along a front.
            const auto eddies = [&](const double lon, const double lat) {
                const auto one = [&](const double lon0, const double lat0, const double r) {
                    const double a = (lon - lon0 + 0.15 * day) / r, b = (lat - lat0) / r;
                    return std::exp(-(a * a + b * b));
                };
                return one(-38.0, 40.0, 4.0) - one(-50.0, 33.0, 5.0);
            };
            const auto floorAt = [&](const double lon, const double lat) {
                const double a = (lon + 45.0) / 28.0, b = (lat - 38.0) / 17.0;
                return 4400.0 * (1.0 - std::pow(a * a + b * b, 1.5)) + 350.0 * std::sin(lon * 0.5) * std::cos(lat * 0.4);
            };
            for (const double depth : z) for (const double lat : y) for (const double lon : x) {
                const double front = std::tanh((41.0 + 2.0 * std::sin(lon * 0.25 + day * 0.05) - lat) / 5.0);
                const double value = 3.0 + (11.0 + 8.0 * front + 6.0 * eddies(lon, lat)) * std::exp(-depth / 900.0);
                warm.push_back(depth > floorAt(lon, lat) ? land : short(std::lround((value - offset) / scale)));
            }
            for (const double lat : y) for (const double lon : x) {
                high.push_back(floorAt(lon, lat) < 0.0 ? noHeight : float(0.4 * eddies(lon, lat) + 0.02 * (41.0 - lat)));
            }
        }
        call(nc_put_var_double(file, vt, t.data()));
        call(nc_put_var_double(file, vz, z.data()));
        call(nc_put_var_double(file, vy, y.data()));
        call(nc_put_var_double(file, vx, x.data()));
        call(nc_put_var_short(file, temperature, warm.data()));
        call(nc_put_var_float(file, height, high.data()));
        call(nc_close(file));
        if (status != NC_NOERR) {
            spdlog::error("{}: {}", path, nc_strerror(status));
            return {};
        }
        return path;
    }

    /// A step as drawn: its samples in a box of the scene's size, the file's box kept beside it.
    struct Frame
    {
        std::shared_ptr<vis::io::NetcdfData> data;
        std::shared_ptr<vis::Volume3D> volume;
        vis::Domain3D fileBox;
        std::string error;
    };

    /// The sides drawn: in proportion where axes share a unit, else as a flat box.
    Vector3 drawnSides(const vis::Volume3D& v, const std::array<std::string, 3>& units)
    {
        const vis::Domain3D& d = v.domain;
        const float size[3] = {d.extentX(), d.extentY(), d.extentZ()};
        const bool degrees = units[0].starts_with("degree") && units[1].starts_with("degree");
        const float wide = std::max(size[0], v.dims[1] > 1 && (degrees || units[1] == units[0]) ? size[1] : 0.0f);
        float side[3] = {size[0] / wide, size[1] / wide, size[2] / wide};
        if (!degrees && units[1] != units[0]) side[1] = 1.0f;
        if (degrees || units[2] != units[0]) side[2] = v.dims[0] > 1 && v.dims[1] > 1 ? kTall : 0.6f;
        const float longest = std::max({side[0], side[1], side[2]});
        for (int a = 0; a < 3; ++a) {
            side[a] = v.dims[a] > 1 ? std::max(side[a] / longest, kLeastSide) : 0.001f;
        }
        return Vector3(side[0], side[1], side[2]) * kAcross;
    }

    Frame loadFrame(vis::io::NetcdfSteps& steps, const size_t step)
    {
        Frame out;
        auto read = steps.read(step);
        if (!read) {
            out.error = read.error;
            return out;
        }
        out.data = read.value;
        out.volume = vis::io::asVolume(*out.data);
        if (!out.volume) {
            out.error = "'" + out.data->variable + "' could not be resampled to an even grid";
            return out;
        }
        // Drawn in the scene's units: opacity and shading need sides of one kind of length.
        out.fileBox = out.volume->domain;
        const Vector3 half = drawnSides(*out.volume, out.data->axisUnits) * 0.5f;
        out.volume->place({{-half.getX(), -half.getY(), -half.getZ()}, {half.getX(), half.getY(), half.getZ()}});
        return out;
    }

    /// In the file: of a field read in parts the volume has only some.
    const vis::Vec3i& samplesOf(const vis::Volume3D& v) { return v.detail ? v.detail->dims : v.dims; }

    std::pair<float, float> rangeOf(const vis::Volume3D& v)
    {
        return v.detail ? std::pair(v.detail->min, v.detail->max) : v.valueRange();
    }

    std::string number(const double value, const int digits = 6)
    {
        char text[32];
        std::snprintf(text, sizeof(text), "%.*g", digits, value);
        return text;
    }

    /// One axis' coordinate at a fraction of the file's box, as "depth 120 m".
    std::string placeText(const Frame& frame, const size_t axis, const float at)
    {
        const vis::Domain3D& d = frame.fileBox;
        const std::string& name = frame.data->axisNames[axis];
        const std::string& unit = frame.data->axisUnits[axis];
        return (name.empty() ? std::string(1, "xyz"[axis]) : name) + " " +
               number(d.origin[axis] + double(d.min[axis] + at * (d.max[axis] - d.min[axis]))) + (unit.empty() ? "" : " " + unit);
    }

    std::string partsText(const int every)
    {
        return every == 1 ? "every sample" : "one sample in " + std::to_string(every) + " a side";
    }

    std::string timeText(const vis::io::NetcdfData& data, const size_t step)
    {
        const std::string count = "step " + std::to_string(step + 1) + " of " + std::to_string(data.times.size());
        if (data.timeUnit.empty() || step >= data.times.size()) return count;
        // As the file says it: a model's calendar need not be ours.
        const size_t since = data.timeUnit.find(" since ");
        return count + ": " + number(data.times[step], 12) + " " + data.timeUnit.substr(0, since) +
               (since == std::string::npos ? "" : data.timeUnit.substr(since));
    }
}

int main(const int argc, char** argv)
{
    log::init();
    spdlog::info("*** VisuTwin NetCDF Viewer Example Started ***");

    std::string path, wantedVariable;
    std::map<std::string, size_t> at;
    size_t maxSamples = kWhole;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--at" && i + 1 < argc) {
            const std::string pick = argv[++i];
            const size_t equals = pick.rfind('=');
            char* end = nullptr;
            const unsigned long long index = equals == std::string::npos ? 0 : std::strtoull(pick.c_str() + equals + 1, &end, 10);
            if (!end || *end || end == pick.c_str() + equals + 1) {
                spdlog::error("--at takes dimension=index, not '{}'", pick);
                return 2;
            }
            at[pick.substr(0, equals)] = size_t(index);
        } else if (arg == "--max-samples" && i + 1 < argc) {
            char* end = nullptr;
            const double count = std::strtod(argv[++i], &end);
            if (end == argv[i] || *end || !(count >= 0.0 && count < 1.0e15)) {
                spdlog::error("--max-samples takes a count, not '{}'", argv[i]);
                return 2;
            }
            maxSamples = size_t(count);
        } else if (arg.starts_with("--") || !wantedVariable.empty()) {
            spdlog::error("usage: visutwin-netcdf-viewer [file [variable]] [--at dimension=index]... [--max-samples count]");
            return 2;
        } else {
            (path.empty() ? path : wantedVariable) = arg;
        }
    }
    if (path.empty()) {
        path = writeSampleOcean();
        if (path.empty()) return 1;
        spdlog::info("No file given: showing a made-up ocean, {}", path);
    }

    const auto contents = vis::io::readNetcdfContents(path);
    if (!contents) {
        spdlog::error("{}", contents.error);
        return 1;
    }
    std::vector<vis::io::NetcdfVariable> fields;
    size_t variable = 0;
    if (wantedVariable.empty()) wantedVariable = contents.value->defaultVariable;
    for (const auto& v : contents.value->variables) {
        std::string shape;
        for (size_t d = 0; d < v.dims.size(); ++d) shape += (d ? ", " : "") + v.dims[d] + " = " + std::to_string(v.shape[d]);
        spdlog::info("  {} ({}){}{}", v.name, shape, v.unit.empty() ? "" : " [" + v.unit + "]", v.description.empty() ? "" : ": " + v.description);
        const bool picked = std::any_of(v.dims.begin(), v.dims.end(), [&](const std::string& d) { return at.contains(d); });
        if (((!v.field && !picked) || v.helper) && v.name != wantedVariable) continue;
        if (v.name == wantedVariable) variable = fields.size();
        fields.push_back(v);
    }
    if (fields.empty()) {
        spdlog::error("{} has no variable of two or three axes; one with more needs --at dimension=index", path);
        return 1;
    }
    if (!wantedVariable.empty() && fields[variable].name != wantedVariable) {
        spdlog::error("{} has no variable '{}'", path, wantedVariable);
        return 1;
    }

    const auto stepsOf = [&](const size_t which) {
        vis::io::NetcdfSelection select{.variable = fields[which].name, .maxSamples = maxSamples,
            .keepBytes = (size_t(std::max(SDL_GetSystemRAM(), 0)) << 20) / 4};
        for (const auto& [name, index] : at) {
            if (std::find(fields[which].dims.begin(), fields[which].dims.end(), name) != fields[which].dims.end()) select.at[name] = index;
        }
        if (fields[which].dims.size() - select.at.size() < 3) select.maxSamples = 0;    // a map is read whole
        return std::make_unique<vis::io::NetcdfSteps>(path, std::move(select));
    };
    auto steps = stepsOf(variable);     // of the field asked for last
    size_t stepsField = variable;
    Frame frame = loadFrame(*steps, 0);
    if (!frame.volume) {
        spdlog::error("{}", frame.error);
        return 1;
    }

    auto app = vis::example::ExampleApp::create({.title = "VisuTwin — " + std::filesystem::path(path).filename().string(), .ui = true});
    if (!app) {
        return 1;
    }
    app->setLook({.ambient = Color(0.35f, 0.35f, 0.4f, 1.0f), .exposure = 1.0f, .skyboxMip = 3, .skyboxIntensity = 0.08f});

    Entity* volumeEntity = nullptr;
    Entity* sliceEntity = nullptr;
    Entity* boxEntity = nullptr;
    auto* render = vis::example::addScriptEntity<vis::VolumeRender>(app->engine(), "Volume", &volumeEntity);
    auto* slice = vis::example::addScriptEntity<vis::Slice>(app->engine(), "Slice", &sliceEntity);
    Entity* surfaceEntity = nullptr;
    Entity* probeEntity = nullptr;
    auto* surface = vis::example::addScriptEntity<vis::Isosurface>(app->engine(), "Surface", &surfaceEntity);
    auto* probe = vis::example::addScriptEntity<vis::Probe>(app->engine(), "Probe", &probeEntity);
    // The file's own box, for the axes: a surface that is never there, scaled onto the field.
    auto* box = vis::example::addScriptEntity<vis::Isosurface>(app->engine(), "Box", &boxEntity);
    auto* legend = vis::example::addScriptEntity<vis::ColorLegend>(app->engine(), "Legend");
    auto* axes = vis::example::addScriptEntity<vis::VolumeAxes>(app->engine(), "Axes");
    if (!render || !box || !slice || !surface || !probe || !legend || !axes) {
        spdlog::error("A viz script is missing");
        return 1;
    }
    box->setIsovalue(1.0f);
    app->addKeyAndFillLights();     // for the surface; the others draw their colours as they are
    probe->setSize(0.006f);
    probe->setColor(Color(1.0f, 1.0f, 1.0f, 1.0f));
    render->setLighting(false);
    render->setSteps(400);
    render->setDensity(6.0f / kAcross);
    render->setThreshold(0.0f);
    const std::string font = vis::example::canvasAsset("fonts/roboto-regular.json");
    legend->setFontFile(font);
    legend->setFontSize(15);
    legend->setBarLength(180.0f);
    legend->setMargin(30.0f);
    legend->setCorner(vis::ColorLegend::Corner::TopRight);
    axes->setSource(boxEntity->id());
    axes->setFontFile(font);
    axes->setFontSize(14);
    axes->setColor(Color(0.85f, 0.88f, 0.95f, 1.0f));

    const Color muted(0.6f, 0.66f, 0.72f, 1.0f);
    ui::Panel* panel = app->kit()->createPanel(app->uiScreen(), {.offset = Vector2(16.0f, 16.0f), .width = 340.0f, .titleBar = false});
    ui::Label* nameText = panel->label("", {.bold = true});
    ui::Label* aboutText = panel->label("", {.wrap = true, .color = muted});
    ui::Label* timeLabel = panel->label("", {.wrap = true});
    ui::Label* partsLabel = panel->label("", {.wrap = true, .color = muted});
    ui::Label* sliceLabel = panel->label("", {.color = muted});
    ui::Label* surfaceLabel = panel->label("", {.wrap = true, .color = muted});
    ui::Label* probeLabel = panel->label("", {.wrap = true});
    ui::Label* problem = panel->label("", {.wrap = true, .color = Color(1.0f, 0.55f, 0.4f, 1.0f)});

    size_t step = 0, wantedStep = 0, wantedField = variable;
    int sliceAxis = 2, colours = 0;
    float slicePosition = 0.5f;
    bool showVolume = true, showSlice = false, showSurface = false, showProbe = false, playing = false;
    std::optional<Vector2> pointer;     // where it last moved with no button down
    bool fades = true;
    std::future<Frame> pending;
    size_t pendingStep = 0, pendingField = 0;
    bool pendingAhead = false;      // read for playing on, before its turn
    std::optional<Frame> coming;    // read, and on its way to being shown
    size_t comingStep = 0;
    float comingFor = 0.0f, faded = 0.0f, sinceStep = 0.0f;
    int comingFrames = 0;

    const std::vector<std::string> presets = vis::presets::names();
    const auto isMap = [&] { return std::count(frame.volume->dims.begin(), frame.volume->dims.end(), 1) > 0; };
    const auto applyLook = [&] {
        const bool map = isMap();
        int axis = sliceAxis;
        if (map) axis = int(std::find(frame.volume->dims.begin(), frame.volume->dims.end(), 1) - frame.volume->dims.begin());
        const float where = map ? 0.5f : slicePosition;
        slice->setNormal(Vector3(axis == 0 ? 1.0f : 0.0f, axis == 1 ? 1.0f : 0.0f, axis == 2 ? 1.0f : 0.0f));
        slice->setPosition(Vector3(axis == 0 ? where : 0.5f, axis == 1 ? where : 0.5f, axis == 2 ? where : 0.5f));
        sliceEntity->setEnabled(map || showSlice);
        volumeEntity->setEnabled(!map && showVolume);
        surfaceEntity->setEnabled(!map && showSurface);
        probeEntity->setEnabled(showProbe && sliceEntity->enabled());
        // The colour its value has in the volume and the slice.
        const float low = slice->windowMin(), high = slice->windowMax();
        const vis::Vec4f tint = vis::presets::byName(presets[size_t(colours)]).sample((surface->isovalue() - low) / (high - low));
        surface->setColor(Color(tint[0], tint[1], tint[2], 1.0f));
        legend->setSource(volumeEntity->enabled() ? volumeEntity->id() : sliceEntity->id());
        for (int a = 0; a < 3; ++a) axes->setShowAxis(a, frame.volume->dims[a] > 1);

        const std::string text = !map && showSlice ? "Slice at " + placeText(frame, size_t(axis), where) : "";
        sliceLabel->setText(text);
        sliceLabel->setVisible(!text.empty());
    };
    bool flat = false;   // fitted to a step of one value, as WRF's first often is
    const auto fitColours = [&] {
        auto [low, high] = rangeOf(*frame.volume);
        flat = !(high > low);
        if (flat) high = low + 1.0f;
        render->setWindowMin(low);
        render->setWindowMax(high);
        slice->setWindowMin(low);
        slice->setWindowMax(high);
    };
    const auto show = [&](const bool newField) {
        const vis::Domain3D& to = frame.volume->domain;
        const vis::Domain3D& from = frame.fileBox;
        render->setVolume(frame.volume);
        slice->setVolume(frame.volume);
        surface->setVolume(frame.volume);
        probe->setVolume(frame.volume);
        render->setBlend(nullptr, 0.0f);
        slice->setBlend(nullptr, 0.0f);
        surface->setBlend(nullptr, 0.0f);
        probe->setBlend(nullptr, 0.0f);
        // z up, and turned over where the file counts it downwards.
        const float up = frame.data->zDown ? -1.0f : 1.0f;
        for (Entity* e : {volumeEntity, sliceEntity, surfaceEntity, probeEntity}) {
            e->setLocalEulerAngles(-90.0f, 0.0f, 0.0f);
            e->setLocalScale(Vector3(1.0f, 1.0f, up));
        }
        if (newField) {
            auto corners = std::make_shared<vis::Volume3D>();
            corners->dims = {2, 2, 2};
            corners->data.assign(8, 0.0f);
            corners->domain = from;
            corners->axisNames = frame.data->axisNames;
            corners->axisUnits = frame.data->axisUnits;
            corners->touch();
            box->setVolume(corners);
            const float sx = to.extentX() / from.extentX(), sy = to.extentY() / from.extentY(), sz = up * to.extentZ() / from.extentZ();
            boxEntity->setLocalEulerAngles(-90.0f, 0.0f, 0.0f);
            boxEntity->setLocalScale(Vector3(sx, sy, sz));
            // The turn takes (x, y, z) to (x, z, -y).
            const float cx = sx * 0.5f * (from.min[0] + from.max[0]), cy = sy * 0.5f * (from.min[1] + from.max[1]),
                        cz = sz * 0.5f * (from.min[2] + from.max[2]);
            boxEntity->setLocalPosition(-cx, -cz, cy);
        }
        if (newField || flat) {
            fitColours();
            surface->setIsovalue(0.5f * (slice->windowMin() + slice->windowMax()));
        }
        const auto& v = fields[variable];
        nameText->setText(v.name + (v.unit.empty() ? "" : " (" + v.unit + ")"));
        aboutText->setText(v.description);
        aboutText->setVisible(!v.description.empty());
        timeLabel->setText(timeText(*frame.data, step));
        timeLabel->setVisible(frame.data->times.size() > 1);
        problem->setVisible(false);
        applyLook();
        if (newField) {
            const auto [low, high] = rangeOf(*frame.volume);
            const vis::Vec3i& n = samplesOf(*frame.volume);
            spdlog::info("{}: {} x {} x {}, {} to {} {}{}, {} step(s)", v.name, n[0], n[1], n[2], low, high, v.unit,
                frame.volume->detail ? " (read in parts)" : frame.data->volume ? "" : " (resampled)", frame.data->times.size());
        }
    };
    show(true);

    const vis::Domain3D& drawn = frame.volume->domain;
    const Vector3 half(drawn.max[0], drawn.max[2], drawn.max[1]);
    const float distance = half.length() * 2.6f;
    const Vector3 from = isMap() ? Vector3(0.0f, 0.9f, 0.45f) : Vector3(0.22f, 0.53f, 0.82f);
    app->addOrbitCamera(BoundingBox(Vector3(0, 0, 0), half), from * distance, distance, 1.0f).focusDistance = distance;

    // The place on the slice under the pointer, as fractions of the box; none when it is off it.
    const auto pointed = [&]() -> std::optional<Vector3> {
        const auto& camera = app->camera();
        if (!pointer || !camera.camera || !camera.entity) return std::nullopt;
        // Into the volume's own coordinates: the entities' turn and flip undone.
        const float up = frame.data->zDown ? -1.0f : 1.0f;
        const auto toVolume = [&](const Vector3& v) { return Vector3(v.getX(), -v.getZ(), up * v.getY()); };
        const Vector3 at = camera.entity->position();
        const Vector3 eye = toVolume(at), along = toVolume(camera.camera->screenToWorld(pointer->x, pointer->y, 1.0f) - at);
        const Vector3 normal = slice->normal(), where = slice->position();
        const vis::Domain3D& d = frame.volume->domain;
        const float from[3] = {eye.getX(), eye.getY(), eye.getZ()}, to[3] = {along.getX(), along.getY(), along.getZ()};
        const float plane[3] = {where.getX(), where.getY(), where.getZ()};
        const size_t axis = normal.getX() > 0.5f ? 0 : normal.getY() > 0.5f ? 1 : 2;
        const float t = (d.min[axis] + plane[axis] * (d.max[axis] - d.min[axis]) - from[axis]) / to[axis];
        if (!(t > 0.0f) || !std::isfinite(t)) return std::nullopt;
        float out[3];
        for (size_t a = 0; a < 3; ++a) {
            out[a] = a == axis ? plane[a] : (from[a] + t * to[a] - d.min[a]) / (d.max[a] - d.min[a]);
            if (!(out[a] >= 0.0f && out[a] <= 1.0f)) return std::nullopt;
        }
        return Vector3(out[0], out[1], out[2]);
    };

    spdlog::info("Controls: V variable, Space play, Left / Right step, D volume, S slice, 1 2 3 + Up / Down place it, I surface, "
                 "- = its value, P value under the pointer, C colours, W fit them, X fade, M maximum, B axes, ESC quit");

    app->run(
        [&](const SDL_Event& event) {
            if (event.type == SDL_EVENT_MOUSE_MOTION) {
                if (event.motion.state == 0 && !app->engine().pointerOverUi()) pointer = Vector2(event.motion.x, event.motion.y);
                return false;
            }
            if (event.type != SDL_EVENT_KEY_DOWN) {
                return false;
            }
            const size_t steps = frame.data->times.size();
            switch (event.key.key) {
            case SDLK_V:
                wantedField = (wantedField + 1) % fields.size();
                wantedStep = 0;
                playing = false;
                return true;
            case SDLK_SPACE:
                playing = !playing && steps > 1;
                return true;
            case SDLK_LEFT:
            case SDLK_RIGHT:
                playing = false;
                if (wantedField == variable) wantedStep = (wantedStep + (event.key.key == SDLK_RIGHT ? 1 : steps - 1)) % steps;
                return true;
            case SDLK_D:
                showVolume = !showVolume;
                break;
            case SDLK_S:
                showSlice = !showSlice;
                break;
            case SDLK_I:
                showSurface = !showSurface;
                break;
            case SDLK_MINUS:
            case SDLK_EQUALS: {
                const float low = slice->windowMin(), high = slice->windowMax();
                const float by = (event.key.key == SDLK_EQUALS ? 0.02f : -0.02f) * (high - low);
                surface->setIsovalue(std::clamp(surface->isovalue() + by, low, high));
                showSurface = true;
                break;
            }
            case SDLK_P:
                showProbe = !(showProbe && sliceEntity->enabled());
                showSlice = showSlice || (showProbe && !isMap());
                break;
            case SDLK_1:
            case SDLK_2:
            case SDLK_3:
                sliceAxis = event.key.key == SDLK_1 ? 0 : event.key.key == SDLK_2 ? 1 : 2;
                showSlice = true;
                break;
            case SDLK_DOWN:
            case SDLK_UP: {
                // Up is up on the screen, whichever way the file counts.
                const bool down = (event.key.key == SDLK_DOWN) != (sliceAxis == 2 && frame.data->zDown);
                slicePosition = std::clamp(slicePosition + (down ? -0.02f : 0.02f), 0.0f, 1.0f);
                break;
            }
            case SDLK_C:
                colours = (colours + 1) % int(presets.size());
                render->setTransferFunction(colours);
                slice->setTransferFunction(colours);
                spdlog::info("Colours: {}", presets[size_t(colours)]);
                break;
            case SDLK_W:
                fitColours();
                break;
            case SDLK_M:
                render->setMode(render->mode() == vis::VolumeRender::Mode::Composite ? vis::VolumeRender::Mode::Maximum
                                                                                      : vis::VolumeRender::Mode::Composite);
                return true;
            case SDLK_X:
                fades = !fades;
                spdlog::info("Fading between steps: {}", fades ? "on" : "off");
                return true;
            case SDLK_B:
                axes->setEnabled(!axes->enabled());
                return true;
            default:
                return false;
            }
            applyLook();
            return true;
        },
        [&](const float dt) {
            sinceStep += dt;
            const auto blend = [&](const std::shared_ptr<const vis::Volume3D>& next, const float alpha) {
                render->setBlend(next, alpha);
                slice->setBlend(next, alpha);
                probe->setBlend(next, alpha);
                // One read in parts is made once for each step, not for the times between.
                surface->setBlend(next, frame.volume->detail ? 0.0f : alpha);
            };

            if (!coming && pending.valid() && pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                Frame next = pending.get();
                if (pendingAhead && !playing && wantedStep != pendingStep) {
                    // Paused before its turn.
                } else if (!next.volume) {
                    spdlog::error("{}", next.error);
                    problem->setText(next.error);
                    problem->setVisible(true);
                    playing = false;
                    // Stay where it worked, unless something else was asked for meanwhile.
                    if (pendingAhead || (wantedField == pendingField && wantedStep == pendingStep)) {
                        wantedField = variable;
                        wantedStep = step;
                    }
                } else if (pendingField != variable) {
                    frame = std::move(next);
                    variable = pendingField;
                    step = pendingStep;
                    sinceStep = 0.0f;
                    show(true);
                } else {
                    coming = std::move(next);
                    comingStep = pendingStep;
                    if (playing) wantedStep = comingStep;
                    comingFor = faded = 0.0f;
                    comingFrames = 0;
                    blend(coming->volume, 0.0f);    // its bricks are read meanwhile
                }
            }

            if (coming) {
                comingFor += dt;
                ++comingFrames;
                const float each = frame.volume->detail ? kEachLargeStep : kEachStep;
                const bool hurried = wantedField != variable || wantedStep != comingStep;
                const bool computing = (volumeEntity->enabled() && render->computing()) || (sliceEntity->enabled() && slice->computing()) ||
                                       (surfaceEntity->enabled() && surface->computing());
                const bool sharp = !coming->volume->detail || comingFor > kForBricks || (comingFrames > 2 && !computing);
                bool now = hurried;
                if (faded > 0.0f || (sharp && playing && fades && !flat)) {     // once begun, on to a step of the file
                    faded += dt / each;
                    now = now || faded >= 1.0f;
                    if (!now) blend(coming->volume, faded);
                } else if (sharp) {
                    now = now || !playing || sinceStep >= each;
                }
                if (now) {
                    frame = std::move(*coming);
                    coming.reset();
                    step = comingStep;
                    sinceStep = 0.0f;
                    show(false);
                }
            }

            const bool detailed = frame.volume->detail && volumeEntity->enabled();
            if (detailed) {
                partsLabel->setText("Read in parts: " + partsText(1 << render->brickLevel()) + " where nearest" +
                    (!render->computing() ? "" : coming ? "; reading the next step" : "; reading"));
            }
            partsLabel->setVisible(detailed);

            const std::string unit = fields[variable].unit.empty() ? "" : " " + fields[variable].unit;
            surfaceLabel->setVisible(surfaceEntity->enabled());
            if (surfaceEntity->enabled()) {
                surfaceLabel->setText("Surface at " + number(surface->isovalue(), 4) + unit +
                    (surface->triangleCount() > 0 ? ": " + partsText(surface->step()) : surface->computing() ? "" : ": none here") +
                    (surface->computing() && !coming ? "; working" : ""));
            }
            // Its text first: the value is that of where it was in the last frame.
            const auto under = probeEntity->enabled() ? pointed() : std::nullopt;
            probeLabel->setVisible(probeEntity->enabled());
            if (probeEntity->enabled()) {
                std::string text = "Point at the slice for its value";
                if (probe->showMarker()) {
                    const Vector3 at = probe->position();
                    const float place[3] = {at.getX(), at.getY(), at.getZ()};
                    text = probe->valid() ? (probe->computing() && !coming ? "About " : "") + number(probe->value()) + unit : "No data";
                    bool separator = false;
                    for (size_t a = 0; a < 3; ++a) if (frame.volume->dims[a] > 1) {
                        text += (separator ? ", " : " at ") + placeText(frame, a, place[a]);
                        separator = true;
                    }
                }
                probeLabel->setText(text);
            }
            probe->setShowMarker(under.has_value());
            if (under) probe->setPosition(*under);

            if (pending.valid()) return;
            const auto start = [&](const size_t which, const size_t at, const bool ahead) {
                pendingField = which;
                pendingStep = at;
                pendingAhead = ahead;
                pending = std::async(std::launch::async, [&, which, at] {
                    if (stepsField != which) {
                        steps = stepsOf(which);
                        stepsField = which;
                    }
                    return loadFrame(*steps, at);
                });
            };
            if (wantedField != variable || wantedStep != (coming ? comingStep : step)) {
                start(wantedField, wantedStep, false);
            } else if (playing) {
                start(variable, ((coming ? comingStep : step) + 1) % frame.data->times.size(), true);
            }
        });

    spdlog::info("*** VisuTwin NetCDF Viewer Example Finished ***");
    return 0;
}
