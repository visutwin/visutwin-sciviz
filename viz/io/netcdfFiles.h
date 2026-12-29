// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 26.12.2026
//
// NetCDF (classic and netCDF-4) and HDF5 files, read with netcdf-c: one variable at one time step.
// Only in visutwin::viz-netcdf (-DVISUTWIN_VIZ_NETCDF=ON).
//
//   const auto t = readNetcdf("ocean.nc", {.variable = "temperature", .step = 3});
//   if (!t) return report(t.error);
//   auto volume = asVolume(*t.value);
//
// Which dimension is x, y, z or time follows the CF conventions (axis, standard_name, units), then
// common names, then the order in the file (the last is x). Coordinates are the file's own, turned
// to ascend; no map projection is applied. Where a dimension has none, the two-dimensional
// longitudes and latitudes the variable names are used, and levels that follow the ground or the
// sea floor (formula_terms: ocean sigma and s-coordinates, atmosphere hybrid sigma pressure) are
// placed by their formula. WRF output is placed by its XLONG, XLAT and geopotential height, its
// staggered variables averaged to the cells' centres; ROMS output by its own longitudes, latitudes
// and depths, also at the cells' sides. Packed values are unpacked; fill values, values outside the valid range
// and NaN are missing.
//
// A variable too large for memory is read in parts with NetcdfSelection::maxSamples.
//
// Calls are serialized, as netcdf-c is not thread-safe: do not use it elsewhere at the same time.
// An HDF5 file can refer to other files on this machine, which are then read as part of it, and its
// structure is only checked by the libraries: open files from strangers in a separate process. One
// whose groups are linked in more than one place (a loop, say) ends the process inside netcdf-c.
//
#pragma once

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ioCommon.h"
#include "../types/curvilinearGrid3d.h"
#include "../types/rectilinearGrid3d.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace vis::io
{
    struct NetcdfVariable
    {
        std::string name;          ///< With its groups: "flow/pressure".
        std::string description;   ///< long_name, else standard_name
        std::string unit;
        std::vector<std::string> dims;   ///< Slowest first; "phony_dim_0", ... where HDF5 has no names.
        std::vector<size_t> shape;
        bool field = false;        ///< readNetcdf() reads it without NetcdfSelection::at.
        bool helper = false;       ///< Other variables name it as their coordinates or cell bounds.
    };

    struct NetcdfContents
    {
        std::vector<NetcdfVariable> variables;
        std::string defaultVariable;   ///< The first field with the most axes that is no helper; empty when there is none.
    };

    struct NetcdfSelection
    {
        std::string variable;   ///< Empty: NetcdfContents::defaultVariable.
        size_t step = 0;        ///< Along the time dimension.
        /// The index to read along other dimensions, by name (an ensemble member, say).
        std::map<std::string, size_t> at;
        /// False: sample numbers in place of the file's coordinates.
        bool coordinates = true;
        /// readNetcdf() does not keep a variable of more samples in memory: the volume is a coarser
        /// one of at most this many, and VolumeRender reads the rest from the file as the view needs
        /// it (volumeDetail.h). The file is read through once and stays open, and about as much
        /// memory again is used. Curved and uneven grids are resampled as they are read, at about
        /// their own resolution (columnVolume.h); a flat map fails. 0: always read whole.
        size_t maxSamples = 0;
        /// With maxSamples: how much main memory may keep samples of that reading through, four bytes
        /// each. What it holds of a variable, its first layers, is not read from the file again. The
        /// steps of a NetcdfSteps share it, half for each when it reads ahead.
        size_t keepBytes = size_t{1} << 30;
    };

    /// Evenly spaced data is a volume or a vectorField, other data rectilinear or, placed by
    /// two-dimensional coordinates or a formula, curvilinear, with NaN for missing samples. A flat
    /// map is one sample deep; an unevenly spaced one is resampled to a volume.
    struct NetcdfData
    {
        std::string variable;
        std::string unit;
        std::vector<double> times;   ///< Of every step, in timeUnit; step numbers without a time coordinate.
        std::string timeUnit;        ///< As the file has it: "hours since 2020-01-01".
        std::array<std::string, 3> axisNames, axisUnits;
        bool categories = false;     ///< Values name kinds (land use, a mask): resampled to the nearest.
        bool zDown = false;          ///< z grows downwards (depth, pressure).

        std::shared_ptr<Volume3D> volume;
        std::shared_ptr<VectorField3D> vectorField;
        std::shared_ptr<RectilinearScalarField3D> rectilinearScalars;
        std::shared_ptr<RectilinearVectorField3D> rectilinearVectors;
        std::shared_ptr<CurvilinearScalarField3D> curvilinearScalars;
        std::shared_ptr<CurvilinearVectorField3D> curvilinearVectors;
    };

    /// The scalars read, resampled when they are not evenly spaced; null when there are none.
    [[nodiscard]] std::shared_ptr<Volume3D> asVolume(const NetcdfData& data);
    /// The vectors read, likewise.
    [[nodiscard]] std::shared_ptr<VectorField3D> asVectorField(const NetcdfData& data);

    /// The numeric variables of every group.
    [[nodiscard]] Result<NetcdfContents> readNetcdfContents(const std::string& path);

    [[nodiscard]] Result<NetcdfData> readNetcdf(const std::string& path, const NetcdfSelection& select = {});

    /// The steps of a variable one after another, for playing them: the grid is placed once, and the
    /// next step is read on a thread of its own while the last one is looked at.
    ///
    ///   NetcdfSteps steps(path, {.variable = "temp", .maxSamples = 64'000'000});
    ///   if (steps.ready(n)) volume = steps.read(n).value->volume;     // drawn meanwhile: the one before
    ///
    /// With maxSamples, the volumes of a curved grid share one box and size for as long as their
    /// heights keep to it; readNetcdf() fits each step its own.
    class NetcdfSteps
    {
    public:
        /// NetcdfSelection::step is not used. Reading ahead takes the memory of one more step.
        NetcdfSteps(std::string path, NetcdfSelection select, bool readAhead = true);
        /// Gives up a step being read ahead, at once with maxSamples and else when it is read.
        ~NetcdfSteps();
        NetcdfSteps(const NetcdfSteps&) = delete;
        NetcdfSteps& operator=(const NetcdfSteps&) = delete;

        /// As readNetcdf(); waits for the step if it is being read ahead. Then starts on the one that
        /// comes next in the direction taken, from the last on to the first. Not from several threads
        /// at once.
        [[nodiscard]] Result<NetcdfData> read(size_t step);
        /// Whether read() has the step at hand.
        [[nodiscard]] bool ready(size_t step) const;

    private:
        struct State;
        std::unique_ptr<State> _state;
    };

    /// What readNetcdf() says of the variable (unit, times, axes) without reading its samples.
    [[nodiscard]] Result<NetcdfData> readNetcdfDescription(const std::string& path, const NetcdfSelection& select = {});

    /// The x, y and z components from three variables on the same grid (an empty z is zero), or from
    /// the first alone when it has a dimension of three components. NetcdfSelection::variable is
    /// not used. A vector with a missing component is zero. Components are taken as they are: those
    /// along the lines of a curved grid are not turned to east and north, but for WRF's U and V
    /// (U10 and V10) and for ROMS's, by its variable `angle`. ROMS's components, which stand at
    /// different sides of the cells, are averaged to the centres, zero on land.
    [[nodiscard]] Result<NetcdfData> readNetcdfVectors(const std::string& path, const std::array<std::string, 3>& components,
        const NetcdfSelection& select = {});
}
