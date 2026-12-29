/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2025-2026 Arnis Lektauers
 *
 * Created by Arnis Lektauers on 10.11.2026
 *
 * VisuTwin SciViz C API (C99): scientific visualization over the VisuTwin Engine C API.
 * Follows its conventions: functions return vt_status (details in vt_last_error), structs begin
 * with `size`, input arrays are copied during the call, an engine is driven from its creating thread.
 * Viz component types share the engine's property table once vtv_register_types has run:
 *
 *     vtv_register_types();
 *     vt_component_add(engine, entity, "isosurface");
 *     vtv_isosurface_set_volume(engine, entity, volume);
 *     vt_set_float(engine, entity, isovalueProperty, 0.4f);   (from vt_property_find("isosurface.isovalue"))
 *
 * Data handles (volumes, fields, grids, selections) have process-unique ids, live until released
 * and then while a component still uses them; destroying the engine frees them all.
 */
#ifndef VISUTWIN_VIZ_H
#define VISUTWIN_VIZ_H

#include <stddef.h>
#include <stdint.h>

#include "visutwin/visutwin.h"

#if defined(_WIN32)
#  if defined(VTV_BUILDING_LIBRARY)
#    define VTV_API __declspec(dllexport)
#  else
#    define VTV_API __declspec(dllimport)
#  endif
#else
#  define VTV_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define VTV_API_VERSION_MAJOR 0
#define VTV_API_VERSION_MINOR 17

/** The library's API version: (major << 16) | minor, as vt_api_version. */
VTV_API uint32_t vtv_api_version(void);

/** Registers viz's component types with the shared property table. Call once before use; later
 *  calls do nothing. May be called from any thread. */
VTV_API vt_status vtv_register_types(void);

/* Volumes */

typedef uint64_t vtv_volume;

typedef struct vtv_volume_desc
{
    uint32_t size;          /* sizeof(vtv_volume_desc) */
    int32_t dims[3];        /* samples along x, y and z; each at least 1 */
    const float* data;      /* x fastest, then y, then z (C array [z][y][x]) */
    size_t count;           /* how many samples `data` holds: the product of dims */
    vt_vec3 domain_min;     /* box from first to last sample, entity space; both zero = unit box */
    vt_vec3 domain_max;
} vtv_volume_desc;

/** A volume from an array (copied during the call). Non-finite samples are marked missing. */
VTV_API vt_status vtv_volume_create(vt_engine* engine, const vtv_volume_desc* desc, vtv_volume* out);

/** Replaces a volume's samples, and its dims and box if they changed: every isosurface
 *  extracting from it shows the new data once it has extracted that (at the next update, or
 *  isosurface.computing until it has). Waits for a worker reading the volume now. */
VTV_API vt_status vtv_volume_update(vt_engine* engine, vtv_volume volume, const vtv_volume_desc* desc);

/** A volume read from a file by extension: .nrrd/.nhdr, .vtk, .vti, .vtr, .vts, .pvm, or Inviwo
 *  .dat. A rectilinear or curvilinear grid is resampled onto a uniform one over its box, as fine
 *  as its finest spacing (rectilinear) or with as many points (curvilinear), up to 256^3 points;
 *  samples outside a curvilinear grid's cells are missing. Non-finite samples are marked missing.
 *  Of a NetCDF or HDF5 file (.nc, .nc4, .cdf, .h5, .hdf5) the default variable's first step, as
 *  vtv_netcdf_read_volume with a NULL desc. VT_ERROR_NOT_FOUND for an unreadable file,
 *  VT_ERROR_INVALID_ARGUMENT for one it cannot parse, VT_ERROR_UNSUPPORTED for a NetCDF or HDF5
 *  file in a build without that reader. */
VTV_API vt_status vtv_volume_load(vt_engine* engine, const char* path, vtv_volume* out);

typedef struct vtv_volume_info
{
    uint32_t size;          /* sizeof(vtv_volume_info) */
    int32_t dims[3];
    vt_vec3 domain_min;     /* the box from the first sample to the last */
    vt_vec3 domain_max;
    float value_min;        /* the present samples' range (0, 0 when none is) */
    float value_max;
    uint64_t missing_count; /* samples holding no value */
} vtv_volume_info;

/** A volume's dims, box and value range. */
VTV_API vt_status vtv_volume_get_info(vt_engine* engine, vtv_volume volume, vtv_volume_info* out);

/** Gives up the caller's reference; an isosurface still extracting from it keeps it alive. */
VTV_API vt_status vtv_volume_release(vt_engine* engine, vtv_volume volume);

/* Isosurfaces */

/** The volume an entity's isosurface (vt_component_add(..., "isosurface")) extracts from; 0 for
 *  none, which draws nothing. VT_ERROR_NO_TARGET when the entity has no isosurface. */
VTV_API vt_status vtv_isosurface_set_volume(vt_engine* engine, vt_entity entity, vtv_volume volume);

/** The volume used by all of the entity's isosurface, volumeRender, slice and probe components; 0
 *  for none. VT_ERROR_NO_TARGET when it has none of them. */
VTV_API vt_status vtv_entity_set_volume(vt_engine* engine, vt_entity entity, vtv_volume volume);

/** Draws the entity's volumeRender, slice and isosurface `alpha` (0 to 1) of the way from their volume to
 *  `next`, as between two time steps, and its probe reads there; 0 for `next` to stop. Both volumes need
 *  the same dims, and both or neither come from max_samples. With two that do, alpha 0 reads ahead what
 *  `next` needs on the screen: once volumeRender.computing (or slice's, isosurface's, probe's) is false,
 *  vtv_entity_set_volume(next) shows it as sharp at once. To play:
 *
 *     vtv_entity_set_volume(engine, entity, step[i]);  vtv_entity_set_blend(engine, entity, step[i + 1], 0..1);
 *
 *  An isosurface is made anew for every alpha. From max_samples that is a coarse one until alpha has
 *  stood still: on an entity of its own, kept at alpha 0, it goes from step to step at full resolution.
 *
 *  VT_ERROR_NO_TARGET when the entity has none of them. Since 0.15; isosurface and probe since 0.17. */
VTV_API vt_status vtv_entity_set_blend(vt_engine* engine, vt_entity entity, vtv_volume next, float alpha);

/* Vector fields and streamlines */

/* A 3D grid of (x, y, z) vectors; lifetime as for a volume. */
typedef uint64_t vtv_vector_field;

typedef struct vtv_vector_field_desc
{
    uint32_t size;          /* sizeof(vtv_vector_field_desc) */
    int32_t dims[3];        /* samples along x, y and z; each at least 1 */
    const float* data;      /* interleaved xyz, x fastest (C array [z][y][x][3]); non-finite stops a line */
    size_t count;           /* how many floats `data` holds: 3 times the product of dims */
    vt_vec3 domain_min;     /* the world box from the first sample to the last, as for a volume */
    vt_vec3 domain_max;
} vtv_vector_field_desc;

/** A vector field from an array (copied during the call). */
VTV_API vt_status vtv_vector_field_create(vt_engine* engine, const vtv_vector_field_desc* desc,
    vtv_vector_field* out);

/** A vector field read from a file by extension: .vtk, .vti, .vtr or .vts. A rectilinear or
 *  curvilinear grid is resampled onto a uniform one as vtv_volume_load does; vectors outside a
 *  curvilinear grid's cells are zero. VT_ERROR_NOT_FOUND for an unreadable file,
 *  VT_ERROR_INVALID_ARGUMENT for one it cannot parse or that holds no vectors. */
VTV_API vt_status vtv_vector_field_load(vt_engine* engine, const char* path, vtv_vector_field* out);

/** Replaces a field's vectors, and its dims and box if they changed: every streamlines
 *  component tracing through it retraces at its next update. Waits while a worker copies the
 *  field to derive from it, not for the whole computation. */
VTV_API vt_status vtv_vector_field_update(vt_engine* engine, vtv_vector_field field,
    const vtv_vector_field_desc* desc);

/** Gives up the caller's reference; streamlines still tracing through it keep it alive. */
VTV_API vt_status vtv_vector_field_release(vt_engine* engine, vtv_vector_field field);

/** The field an entity's streamlines trace through; 0 for none. VT_ERROR_NO_TARGET when the
 *  entity has no streamlines. */
VTV_API vt_status vtv_streamlines_set_field(vt_engine* engine, vt_entity entity, vtv_vector_field field);

/** Seeds for an entity's streamlines, in the field's own coordinates (copied), used instead of the
 *  seed box; a count of 0 goes back to the box. */
VTV_API vt_status vtv_streamlines_set_seeds(vt_engine* engine, vt_entity entity, const vt_vec3* seeds,
    size_t count);

/* Pathlines, stream surfaces and seeds */

/** The field used by all of the entity's streamlines, streamSurface, glyphs, probe, derivedField,
 *  particles, slice and isosurface (for their surface LIC, licStrength); 0 for none. Particles move through
 *  whatever field is set at each frame, so setting the next snapshot each step carries them
 *  through an unsteady flow. VT_ERROR_NO_TARGET when it has none of them. */
VTV_API vt_status vtv_entity_set_vector_field(vt_engine* engine, vt_entity entity, vtv_vector_field field);

/* Derived scalars: Q criterion, lambda2, FTLE
 *
 * Add a "derivedField" component beside a volumeRender, slice, isosurface or probe, give it a
 * field with vtv_entity_set_vector_field and pick derivedField.quantity ("q", "lambda2",
 * "ftleForward", "ftleBackward"). It computes on a worker thread and hands its result to those
 * components; derivedField.computing, valueMin, valueMax and suggestedIsovalue say where it is. */

/** Computes the entity's derived scalar now if its field or settings changed, waiting for it, and
 *  hands it out. VT_ERROR_NO_TARGET without a derivedField. */
VTV_API vt_status vtv_derived_field_compute(vt_engine* engine, vt_entity entity);

/** Makes the surfaces of the entity's isosurface and unstructuredGrid now if their data or settings
 *  changed, waiting for them. Otherwise those of all but small data are made on a worker thread, the
 *  last ones drawn meanwhile; isosurface.computing and unstructuredGrid.computing say when.
 *  VT_ERROR_NO_TARGET without either. */
VTV_API vt_status vtv_entity_compute_surfaces(vt_engine* engine, vt_entity entity);

/** Computes the entity's isosurface LIC now if its volume, field or settings changed, waiting for
 *  it (otherwise it is made on a worker thread; isosurface.licComputing says when). VT_ERROR_NO_TARGET
 *  without an isosurface. */
VTV_API vt_status vtv_isosurface_compute_lic(vt_engine* engine, vt_entity entity);

/** Removes every particle of the entity's particles component; emission starts again.
 *  VT_ERROR_NO_TARGET without one. */
VTV_API vt_status vtv_particles_reset(vt_engine* engine, vt_entity entity);

/** Moves the entity's particles through `field_time` of their field at once (a frame does this by
 *  itself while playing): for a hand-made clock. VT_ERROR_NO_TARGET without particles. */
VTV_API vt_status vtv_particles_step(vt_engine* engine, vt_entity entity, float field_time);

/** A copy of the entity's derived scalar as a new volume (release it with vtv_volume_release), for
 *  other entities or vtv_volume_get_info. VT_ERROR_NO_TARGET without a derivedField,
 *  VT_ERROR_NOT_FOUND before its first result. */
VTV_API vt_status vtv_derived_field_get_volume(vt_engine* engine, vt_entity entity, vtv_volume* out);

/** What an entity's probe read at its last update, sample by sample along its line (one sample
 *  for a point): the distance from the start and the value (a vector field's is its vectors'
 *  length), NaN where there is none. `count` gets how many samples there are; up to `capacity`
 *  are copied, and either array may be NULL. The least, largest and mean are properties
 *  (probe.valueMin, valueMax, mean). Of a volume from max_samples they are the coarser one's until
 *  probe.computing is false. VT_ERROR_NO_TARGET without a probe. */
VTV_API vt_status vtv_probe_profile(vt_engine* engine, vt_entity entity, float* distances, float* values, size_t capacity,
    size_t* count);

/** The time series of fields (same box, strictly increasing times, linear in time) an entity's
 *  pathlines or streaklines trace through; a count of 0 clears it. VT_ERROR_NO_TARGET without
 *  either. */
VTV_API vt_status vtv_pathlines_set_fields(vt_engine* engine, vt_entity entity, const vtv_vector_field* fields,
    const float* times, size_t count);

/* Time series */

/* NetCDF and HDF5 files */

/* A file's variables, listed on opening; each read opens the file again. For every step of one
 * (desc.read_ahead = 1 reads the next one meanwhile):
 *
 *     vtv_netcdf_open(engine, "ocean.nc", &file);
 *     vtv_netcdf_read_desc desc = {sizeof(desc)};
 *     desc.variable = "temperature";
 *     vtv_netcdf_get_times(engine, file, &desc, NULL, 0, &steps);
 *     for (desc.step = 0; desc.step < steps; ++desc.step)
 *         vtv_netcdf_read_volume(engine, file, &desc, &volume);
 *
 * Axes, time and units follow the CF conventions; WRF and ROMS output is recognized. Only in a library built
 * with VISUTWIN_VIZ_NETCDF: elsewhere vtv_netcdf_open is VT_ERROR_UNSUPPORTED. The HDF5 library
 * checks a file's structure only so far: open files from strangers in a separate process. */
typedef uint64_t vtv_netcdf;

/** VT_ERROR_NOT_FOUND for no such file, VT_ERROR_INVALID_ARGUMENT for one that is not NetCDF or HDF5. */
VTV_API vt_status vtv_netcdf_open(vt_engine* engine, const char* path, vtv_netcdf* out);

/** Forgets the file; what was read from it stays. */
VTV_API vt_status vtv_netcdf_release(vt_engine* engine, vtv_netcdf file);

typedef struct vtv_netcdf_info
{
    uint32_t size;              /* sizeof(vtv_netcdf_info) */
    int32_t default_variable;   /* the one read when none is named; -1 when there is none */
    uint64_t variable_count;    /* the numeric ones, of every group */
} vtv_netcdf_info;

VTV_API vt_status vtv_netcdf_get_info(vt_engine* engine, vtv_netcdf file, vtv_netcdf_info* out);

typedef struct vtv_netcdf_variable_info
{
    uint32_t size;              /* sizeof(vtv_netcdf_variable_info) */
    int32_t dimension_count;
    int32_t is_field;           /* 1: can be read with no index along other dimensions */
    int32_t is_helper;          /* 1: other variables' coordinates or cell bounds */
} vtv_netcdf_variable_info;

/** A variable by its index, from 0. VT_ERROR_NOT_FOUND past the last. */
VTV_API vt_status vtv_netcdf_get_variable_info(vt_engine* engine, vtv_netcdf file, size_t variable,
    vtv_netcdf_variable_info* out);

typedef enum vtv_netcdf_text
{
    VTV_NETCDF_NAME = 0,        /* with its groups: "flow/pressure" */
    VTV_NETCDF_DESCRIPTION = 1,
    VTV_NETCDF_UNIT = 2
} vtv_netcdf_text;

/** A text of a variable, written as by vtv_data_get_quantity; "" where the file has none. */
VTV_API vt_status vtv_netcdf_get_variable_text(vt_engine* engine, vtv_netcdf file, size_t variable, vtv_netcdf_text what,
    char* buffer, size_t capacity, size_t* length);

/** The samples along a variable's dimension (0 is the slowest) in *samples, which may be NULL, and
 *  its name as by vtv_data_get_quantity. */
VTV_API vt_status vtv_netcdf_get_dimension(vt_engine* engine, vtv_netcdf file, size_t variable, size_t dimension,
    uint64_t* samples, char* buffer, size_t capacity, size_t* length);

typedef struct vtv_netcdf_read_desc
{
    uint32_t size;              /* sizeof(vtv_netcdf_read_desc) */
    int32_t sample_numbers;     /* 1: the box counts samples, in place of the file's coordinates */
    const char* variable;       /* by name; NULL or "" for the default */
    uint64_t step;              /* along the time dimension */
    const char* const* index_dimensions;    /* the other dimensions to read one index of, by name */
    const uint64_t* indices;                /* and that index of each (an ensemble member, say) */
    size_t index_count;
    uint64_t max_samples;       /* since 0.13, for vtv_netcdf_read_volume: see there; 0 reads everything */
    int32_t read_ahead;         /* since 0.14, for vtv_netcdf_read_volume: 1 reads the next step meanwhile */
    uint64_t keep_bytes;        /* since 0.16, with max_samples: memory for samples read; 0 for 1 GiB */
} vtv_netcdf_read_desc;

/** One variable at one step as a new volume, with its quantity, unit and axes; NULL desc for the
 *  default variable's first step. Uneven and curved grids are resampled as by vtv_volume_load, and
 *  fill values are missing. VT_ERROR_INVALID_ARGUMENT for no such variable, step or index.
 *
 *  With desc->max_samples, a variable of more samples is not kept in memory: the volume is a coarser
 *  one of at most that many, and a volumeRender reads the rest from the file as the view needs it,
 *  resampling curved and uneven grids on the way. A flat map over the limit is refused. The file is
 *  read through once: samples of that, four bytes each, stay in memory up to desc->keep_bytes and are
 *  not read again. With read_ahead a variable's steps share it, half for each.
 *
 *  With desc->read_ahead, for playing a variable's steps: the next step in the direction taken, from
 *  the last on to the first, is then read on a thread of its own, and reading it waits only for what
 *  is left (vtv_netcdf_step_ready). It takes the memory of one more step until the file is released,
 *  for each variable so read. With max_samples, the steps of a curved grid then keep to one box. */
VTV_API vt_status vtv_netcdf_read_volume(vt_engine* engine, vtv_netcdf file, const vtv_netcdf_read_desc* desc,
    vtv_volume* out);

/** Whether vtv_netcdf_read_volume with this desc, read_ahead set, has the step at hand: 1 or 0 in
 *  *ready. Until then the one before can be drawn on. Since 0.14. */
VTV_API vt_status vtv_netcdf_step_ready(vt_engine* engine, vtv_netcdf file, const vtv_netcdf_read_desc* desc,
    int32_t* ready);

/** The variables x, y and z, on one grid, as a new vector field (z NULL: zero; y and z NULL: x has
 *  a dimension of three components). desc->variable is not used. Vectors with a missing component
 *  are zero. WRF's U and V, and ROMS's u and v, are turned to east and north. Refusals as
 *  vtv_netcdf_read_volume. */
VTV_API vt_status vtv_netcdf_read_vector_field(vt_engine* engine, vtv_netcdf file, const char* x, const char* y,
    const char* z, const vtv_netcdf_read_desc* desc, vtv_vector_field* out);

/** The time of every step of the variable, without reading its samples: *count is always how many
 *  there are; up to `capacity` are written. Step numbers where the file has no times. */
VTV_API vt_status vtv_netcdf_get_times(vt_engine* engine, vtv_netcdf file, const vtv_netcdf_read_desc* desc,
    double* times, size_t capacity, size_t* count);

/** Their unit as the file has it ("hours since 2020-01-01"), as by vtv_data_get_quantity. */
VTV_API vt_status vtv_netcdf_get_time_unit(vt_engine* engine, vtv_netcdf file, const vtv_netcdf_read_desc* desc,
    char* buffer, size_t capacity, size_t* length);

/** 1 when the variable's z grows downwards (depth, pressure), for the caller to turn it. */
VTV_API vt_status vtv_netcdf_get_z_down(vt_engine* engine, vtv_netcdf file, const vtv_netcdf_read_desc* desc, int32_t* out);

/* Volumes or vector fields over time, for the components of an entity with a timeSeries
 * (vt_component_add(..., "timeSeries")): each is given the frame in force at timeSeries.time, or
 * the latest as frames are pushed (timeSeries.followLatest), and pathlines the whole series.
 *
 *     vtv_time_series_create(engine, 32, &series);               the last 32 timesteps
 *     vtv_entity_set_time_series(engine, entity, series);
 *     ...each timestep:  vtv_time_series_push_volume(engine, series, time, &desc);
 */
typedef uint64_t vtv_time_series;

/** An empty series keeping the last `capacity` frames of each kind (0: all of them). */
VTV_API vt_status vtv_time_series_create(vt_engine* engine, size_t capacity, vtv_time_series* out);

/** Appends a volume (copied during the call) at `time`; the same time as the last replaces it.
 *  VT_ERROR_INVALID_ARGUMENT for a time before the last or not a number, or a desc refused as
 *  by vtv_volume_create. */
VTV_API vt_status vtv_time_series_push_volume(vt_engine* engine, vtv_time_series series, double time,
    const vtv_volume_desc* desc);

/** Appends a vector field, as vtv_time_series_push_volume does a volume. A series may hold both. */
VTV_API vt_status vtv_time_series_push_vector_field(vt_engine* engine, vtv_time_series series, double time,
    const vtv_vector_field_desc* desc);

/** Drops every frame, as when a simulation starts again. */
VTV_API vt_status vtv_time_series_clear(vt_engine* engine, vtv_time_series series);

typedef struct vtv_time_series_info
{
    uint32_t size;              /* sizeof(vtv_time_series_info) */
    uint64_t volume_count;      /* frames held now */
    uint64_t vector_field_count;
    double time_min;            /* over every kind; 0 with no frames */
    double time_max;
    uint64_t dataset_count;     /* frames pushed with vtv_time_series_push_dataset */
} vtv_time_series_info;

VTV_API vt_status vtv_time_series_get_info(vt_engine* engine, vtv_time_series series, vtv_time_series_info* out);

/** Gives up the caller's reference; an entity still showing it keeps it alive. */
VTV_API vt_status vtv_time_series_release(vt_engine* engine, vtv_time_series series);

/** The series an entity's timeSeries component hands out; 0 for none (the other components keep
 *  what they last had). VT_ERROR_NO_TARGET without a timeSeries. */
VTV_API vt_status vtv_entity_set_time_series(vt_engine* engine, vt_entity entity, vtv_time_series series);

/* Data sets */

/* The named arrays of one result, for the components of an entity with a dataSet
 * (vt_component_add(..., "dataSet")): what each shows is picked by name through the properties
 * dataSet.scalar, dataSet.vector, dataSet.tensor and dataSet.grid (empty: the first of its kind).
 *
 *     vtv_dataset_create(engine, &set);
 *     vtv_dataset_set_array(engine, set, "pressure", volume);
 *     vtv_dataset_set_array(engine, set, "velocity", field);
 *     vtv_entity_set_dataset(engine, entity, set);
 */
typedef uint64_t vtv_dataset;

VTV_API vt_status vtv_dataset_create(vt_engine* engine, vtv_dataset* out);

/** Adds `data` (a vtv_volume, vtv_vector_field, vtv_tensor_field or vtv_unstructured_grid) under `name`, replacing the
 *  array of that name. The array is shared, not copied: a later vtv_volume_update shows.
 *  VT_ERROR_INVALID_ARGUMENT for an empty name, VT_ERROR_NOT_FOUND for no such data. */
VTV_API vt_status vtv_dataset_set_array(vt_engine* engine, vtv_dataset set, const char* name, uint64_t data);

/** VT_ERROR_NOT_FOUND when the set holds no array of that name. */
VTV_API vt_status vtv_dataset_remove_array(vt_engine* engine, vtv_dataset set, const char* name);

VTV_API vt_status vtv_dataset_array_count(vt_engine* engine, vtv_dataset set, size_t* out);

/** Gives up the caller's reference; an entity still showing it keeps it alive. */
VTV_API vt_status vtv_dataset_release(vt_engine* engine, vtv_dataset set);

/** The set an entity's dataSet component hands out; 0 for none (the other components keep what
 *  they last had). VT_ERROR_NO_TARGET without a dataSet. */
VTV_API vt_status vtv_entity_set_dataset(vt_engine* engine, vt_entity entity, vtv_dataset set);

/** Appends the set as it is now at `time`: its arrays are shared, so give each timestep arrays
 *  of its own. Shown through an entity's timeSeries and dataSet together. Refusals as
 *  vtv_time_series_push_volume. */
VTV_API vt_status vtv_time_series_push_dataset(vt_engine* engine, vtv_time_series series, double time, vtv_dataset set);

typedef enum vtv_seed_space
{
    VTV_SEEDS_FIELD = 0,    /* the field's own coordinates (the entity's local space) */
    VTV_SEEDS_WORLD = 1     /* world coordinates (as vt_pick), mapped by the current transform */
} vtv_seed_space;

/** Seeds for the entity's streamlines, pathlines, streaklines, particles and streamSurface (which
 *  needs at least two), replacing their own seeding until a count of 0. VT_ERROR_NO_TARGET when
 *  it has none. */
VTV_API vt_status vtv_entity_set_seeds(vt_engine* engine, vt_entity entity, const vt_vec3* seeds, size_t count,
    vtv_seed_space space);

/* Quantities and units */

/* Uninterpreted labels ("temperature", "K"); kept across updates, filled from file metadata on load. */

/** Sets the quantity and unit of a volume or vector field. NULL leaves one as it is; "" clears it.
 *  VT_ERROR_NOT_FOUND for no such data. */
VTV_API vt_status vtv_data_set_quantity(vt_engine* engine, uint64_t data, const char* quantity, const char* unit);

/** The quantity, written as the engine writes strings: *length excludes the terminator, a NULL
 *  buffer only reports it, VT_ERROR_BUFFER_TOO_SMALL when truncated. */
VTV_API vt_status vtv_data_get_quantity(vt_engine* engine, uint64_t data, char* buffer, size_t capacity,
    size_t* length);

/** The unit of a volume's samples or a vector field's vectors, as vtv_data_get_quantity. */
VTV_API vt_status vtv_data_get_unit(vt_engine* engine, uint64_t data, char* buffer, size_t capacity,
    size_t* length);

/* Lines coloured by a volume */

/** The scalar volume traced lines are coloured by when colorBy is "volume"; its box is in the
 *  vector field's coordinates. 0 for none. The lines keep it alive. VT_ERROR_NO_TARGET without lines. */
VTV_API vt_status vtv_entity_set_color_volume(vt_engine* engine, vt_entity entity, vtv_volume volume);

/* Colour legends */

/* A colour legend is the "colorLegend" component on its own entity, configured by properties:
 *
 *     vt_entity_create(engine, 0, "Legend", &legend);
 *     vt_component_add(engine, legend, "colorLegend");
 *     vt_set_entity(engine, legend, source, cloud);        (vt_property_find("colorLegend.source"))
 *     vt_set_string(engine, legend, fontFile, "fonts/roboto-regular.json");
 *
 * No font is installed; without one only the bar and ticks are drawn. */

/* Axes on a box of data */

/* Ticked axes around a data box: the "volumeAxes" component on its own entity:
 *
 *     vt_entity_create(engine, 0, "Axes", &axes);
 *     vt_component_add(engine, axes, "volumeAxes");
 *     vt_set_entity(engine, axes, source, cloud);          (vt_property_find("volumeAxes.source"))
 *     vt_set_string(engine, axes, fontFile, "fonts/roboto-regular.json");
 *
 * Ticks are in data coordinates; labels need the font file and a camera. */

/** Where the box of a volume, vector field, tensor field or unstructured grid has its zero, in the
 *  data's own coordinates (a map projection, say), as three doubles: a point of the data is
 *  origin + its place in the box. Keep the box (and a grid's points) near zero and the far part
 *  here, so coordinates in the millions lose nothing. Files read with their origin far from zero
 *  come so. Zero by default. */
VTV_API vt_status vtv_data_set_origin(vt_engine* engine, uint64_t data, const double origin[3]);
VTV_API vt_status vtv_data_get_origin(vt_engine* engine, uint64_t data, double origin[3]);

/** The scene's origin for an entity's "originPlacement" component: the entity is kept at its
 *  data's origin less this one. NULL takes it away. The component's anchor entity, when it has
 *  data, wins over it. */
VTV_API vt_status vtv_entity_set_reference_origin(vt_engine* engine, vt_entity entity, const double origin[3]);

/** Names axis 0-2 of a data box and its unit. NULL leaves one as it is; "" clears it. Carried to
 *  volumes derived from a field. */
VTV_API vt_status vtv_data_set_axis(vt_engine* engine, uint64_t data, int axis, const char* name, const char* unit);

/** An axis name, written as vtv_data_get_quantity. */
VTV_API vt_status vtv_data_get_axis_name(vt_engine* engine, uint64_t data, int axis, char* buffer, size_t capacity,
                                         size_t* length);

/** An axis unit, written as vtv_data_get_quantity. */
VTV_API vt_status vtv_data_get_axis_unit(vt_engine* engine, uint64_t data, int axis, char* buffer, size_t capacity,
                                         size_t* length);

/* Selections */

/* Selected/highlighted/filtered state over numbered items (seed indices for traced lines), shared
 * by every entity given it to link views. Lifetime as for a volume. */
typedef uint64_t vtv_selection;

typedef enum vtv_selection_kind
{
    VTV_SELECTED = 0,
    VTV_HIGHLIGHTED = 1,    /* transient, e.g. under the cursor */
    VTV_FILTERED = 2        /* read only: see vtv_selection_set_filter */
} vtv_selection_kind;

/** A selection with nothing selected, highlighted or filtered. */
VTV_API vt_status vtv_selection_create(vt_engine* engine, vtv_selection* out);

/** Gives up the caller's reference; entities drawing by it keep it alive. */
VTV_API vt_status vtv_selection_release(vt_engine* engine, vtv_selection selection);

/** Replaces the selected or highlighted indices; a count of 0 clears that kind.
 *  VT_ERROR_INVALID_ARGUMENT for VTV_FILTERED. */
VTV_API vt_status vtv_selection_set(vt_engine* engine, vtv_selection selection, vtv_selection_kind kind,
    const uint32_t* indices, size_t count);

/** Replaces what `source` (any caller-chosen id) filters out; a count of 0 withdraws it. An item
 *  is filtered while any source filters it. */
VTV_API vt_status vtv_selection_set_filter(vt_engine* engine, vtv_selection selection, uint64_t source,
    const uint32_t* indices, size_t count);

/** The indices of one kind, in order. *count is the total; VT_ERROR_BUFFER_TOO_SMALL when it
 *  exceeds `capacity`. A NULL buffer only counts. */
VTV_API vt_status vtv_selection_get(vt_engine* engine, vtv_selection selection, vtv_selection_kind kind,
    uint32_t* buffer, size_t capacity, size_t* count);

/** The selection an entity's traced lines are drawn by; 0 for none. VT_ERROR_NO_TARGET without lines. */
VTV_API vt_status vtv_entity_set_selection(vt_engine* engine, vt_entity entity, vtv_selection selection);

/** The seed index of the traced line nearest a world point (e.g. from vt_pick); *found is 0 when
 *  no line is drawn. VT_ERROR_NO_TARGET without lines. */
VTV_API vt_status vtv_entity_line_at(vt_engine* engine, vt_entity entity, vt_vec3 point, int32_t* found,
    uint32_t* index);

/* Why lines end */

/* Why a traced line ended; per-reason counts are "streamlines.ends*" properties. */
typedef enum vtv_line_end
{
    VTV_LINE_END_STEP_LIMIT = 1,
    VTV_LINE_END_LEFT_DOMAIN = 2,
    VTV_LINE_END_SLOW_SAMPLE = 3,   /* field vanishes or holds no data */
    VTV_LINE_END_STALLED = 4,       /* near a stagnation point */
    VTV_LINE_END_CLOSED = 5,        /* returned to its seed */
    VTV_LINE_END_TIME_LIMIT = 6     /* pathline used up its time span */
} vtv_line_end;

/** Seed indices of traced lines with an end for `reason`, written as vtv_selection_get.
 *  VT_ERROR_NO_TARGET without lines. */
VTV_API vt_status vtv_entity_lines_ending(vt_engine* engine, vt_entity entity, vtv_line_end reason,
    uint32_t* buffer, size_t capacity, size_t* count);

/* Transfer functions given by hand */

/* Transfer function stop; linear between stops, clamped outside. */
typedef struct vtv_color_stop
{
    float position;     /* a fraction of the value window, or a data value (vtv_stop_space) */
    vt_color color;     /* a is used when "volumeRender.opacityFrom" is "transferFunction" */
} vtv_color_stop;

typedef enum vtv_stop_space
{
    VTV_STOPS_WINDOW = 0,   /* fractions (0 to 1) of the value window */
    VTV_STOPS_VALUES = 1    /* data values; the window becomes the stops' span */
} vtv_stop_space;

/** A volumeRender transfer function replacing its preset (stops in any order); a count of 0 or
 *  setting "volumeRender.transferFunction" restores the preset. VT_ERROR_NO_TARGET without
 *  volumeRender; VT_ERROR_INVALID_ARGUMENT for non-finite values. */
VTV_API vt_status vtv_volume_render_set_transfer_function(vt_engine* engine, vt_entity entity,
    const vtv_color_stop* stops, size_t count, vtv_stop_space space);

/* Opacity function stop (0 to 1); linear between stops, clamped outside. */
typedef struct vtv_opacity_stop
{
    float position;
    float opacity;
} vtv_opacity_stop;

/** A volumeRender opacity function, scaled by "volumeRender.density"; sets opacityFrom to
 *  "function", or back to "ramp" for a count of 0. Errors as the transfer function. */
VTV_API vt_status vtv_volume_render_set_opacity_function(vt_engine* engine, vt_entity entity,
    const vtv_opacity_stop* stops, size_t count, vtv_stop_space space);

/** Gradient-magnitude opacity factor replacing the gradientLow/High ramp; positions are fractions
 *  of "volumeRender.gradientMax" or magnitudes. A count of 0 restores the ramp. */
VTV_API vt_status vtv_volume_render_set_gradient_opacity_function(vt_engine* engine, vt_entity entity,
    const vtv_opacity_stop* stops, size_t count, vtv_stop_space space);

/* Tensor fields and hyperstreamlines */

/* A 3D grid of symmetric 3x3 tensors; lifetime as for a volume. */
typedef uint64_t vtv_tensor_field;

typedef struct vtv_tensor_field_desc
{
    uint32_t size;          /* sizeof(vtv_tensor_field_desc) */
    int32_t dims[3];        /* samples along x, y and z; each at least 2 */
    const float* data;      /* interleaved xx, yy, zz, xy, xz, yz; x fastest */
    size_t count;           /* how many floats `data` holds: 6 times the product of dims */
    vt_vec3 domain_min;     /* the world box from the first sample to the last, as for a volume */
    vt_vec3 domain_max;
} vtv_tensor_field_desc;

/** A tensor field from an array (copied). VT_ERROR_INVALID_ARGUMENT for non-finite components. */
VTV_API vt_status vtv_tensor_field_create(vt_engine* engine, const vtv_tensor_field_desc* desc,
    vtv_tensor_field* out);

/** Gives up the caller's reference; hyperstreamlines still tracing through it keep it alive. */
VTV_API vt_status vtv_tensor_field_release(vt_engine* engine, vtv_tensor_field field);

/** The field an entity's hyperstreamlines follow; 0 for none. VT_ERROR_NO_TARGET without them. */
VTV_API vt_status vtv_hyperstreamlines_set_field(vt_engine* engine, vt_entity entity, vtv_tensor_field field);

/** Seeds for an entity's hyperstreamlines, in the field's own coordinates (copied), used instead
 *  of the seed box; a count of 0 goes back to the box. */
VTV_API vt_status vtv_hyperstreamlines_set_seeds(vt_engine* engine, vt_entity entity, const vt_vec3* seeds,
    size_t count);

/* Slices, glyphs and unstructured grids */

/** The tensor field for the entity's hyperstreamlines and glyphs; 0 for none. Glyphs draw the
 *  last field given, tensor or vector. VT_ERROR_NO_TARGET when it has neither. */
VTV_API vt_status vtv_entity_set_tensor_field(vt_engine* engine, vt_entity entity, vtv_tensor_field field);

/* Points with a scalar each, and tet/pyramid/wedge/hex cells in VTK point order; lifetime as for a volume. */
typedef uint64_t vtv_unstructured_grid;

typedef struct vtv_unstructured_grid_desc
{
    uint32_t size;              /* sizeof(vtv_unstructured_grid_desc) */
    size_t point_count;
    const float* positions;     /* 3 * point_count floats, xyz interleaved; NULL with positions_f64 */
    const float* values;        /* point_count floats */
    size_t cell_count;
    const uint8_t* cell_types;  /* VTK types: 10 tet, 12 hex, 13 wedge, 14 pyramid */
    const uint32_t* connectivity;   /* 0-based point indices, cell after cell */
    size_t connectivity_count;  /* sum of the cells' point counts */
    /* The points in doubles instead, for coordinates floats cannot hold (a map projection): kept
     * about an origin taken from them, which vtv_data_get_origin reads back. NULL for floats. */
    const double* positions_f64;    /* 3 * point_count doubles, xyz interleaved */
} vtv_unstructured_grid_desc;

/** An unstructured grid from arrays (copied), its points given as floats or as doubles, not both.
 *  A desc that ends before positions_f64 is taken as it was. VT_ERROR_INVALID_ARGUMENT for
 *  non-finite data, an unknown cell type, or inconsistent connectivity. */
VTV_API vt_status vtv_unstructured_grid_create(vt_engine* engine, const vtv_unstructured_grid_desc* desc,
    vtv_unstructured_grid* out);

/** An unstructured grid with point scalars from .vtk or .vtu. VT_ERROR_NOT_FOUND for a missing
 *  file; VT_ERROR_INVALID_ARGUMENT for anything unreadable. */
VTV_API vt_status vtv_unstructured_grid_load(vt_engine* engine, const char* path, vtv_unstructured_grid* out);

typedef struct vtv_unstructured_grid_info
{
    uint32_t size;          /* sizeof(vtv_unstructured_grid_info), set by the caller */
    uint64_t point_count;
    uint64_t cell_count;
    vt_vec3 domain_min;     /* the box about its points */
    vt_vec3 domain_max;
    float value_min;
    float value_max;
} vtv_unstructured_grid_info;

/** A grid's size, box and value range. */
VTV_API vt_status vtv_unstructured_grid_get_info(vt_engine* engine, vtv_unstructured_grid grid,
    vtv_unstructured_grid_info* out);

/** Gives up the caller's reference; a component still drawing the grid keeps it alive. */
VTV_API vt_status vtv_unstructured_grid_release(vt_engine* engine, vtv_unstructured_grid grid);

/** The grid an entity's unstructuredGrid draws; 0 for none. VT_ERROR_NO_TARGET without one. */
VTV_API vt_status vtv_entity_set_unstructured_grid(vt_engine* engine, vt_entity entity, vtv_unstructured_grid grid);

/* Several volumes in one march */

/* Extra volumeRender channels, each stretched over the first volume's box with its own transfer
 * function and window; opacities add, colours mix weighted by opacity. Maximum mode ignores them. */
#define VTV_MAX_CHANNELS 3

/** The volume of a channel (1 to VTV_MAX_CHANNELS) of an entity's volumeRender; 0 takes the
 *  channel away. VT_ERROR_NO_TARGET when the entity has no volumeRender, VT_ERROR_INVALID_ARGUMENT
 *  for a channel out of range, VT_ERROR_NOT_FOUND for no such volume. */
VTV_API vt_status vtv_volume_render_set_channel(vt_engine* engine, vt_entity entity, int channel, vtv_volume volume);

/* Per-channel equivalents of the volumeRender properties of the same names. */
typedef struct vtv_channel_look
{
    uint32_t size;                  /* sizeof(vtv_channel_look) */
    int32_t enabled;                /* 0: not drawn, its volume kept */
    const char* transfer_function;  /* a preset's name ("viridis"); NULL when setting leaves it as it is */
    int32_t opacity_from;           /* 0: ramp above threshold; 1: transfer function alpha */
    float density;
    float threshold;
    int32_t auto_window;            /* 0: use window_min..window_max */
    float window_min;
    float window_max;
    int32_t isosurface;             /* drawn inside the march */
    float isovalue;
    vt_color iso_color;             /* a: opacity */
} vtv_channel_look;

/** A channel's look (set `size` first). The preset name stays valid for the process's life. */
VTV_API vt_status vtv_volume_render_get_channel_look(vt_engine* engine, vt_entity entity, int channel, vtv_channel_look* out);

/** Sets a channel's look. VT_ERROR_INVALID_ARGUMENT for an unknown preset or non-finite number. */
VTV_API vt_status vtv_volume_render_set_channel_look(vt_engine* engine, vt_entity entity, int channel,
    const vtv_channel_look* look);

/** A channel's transfer function, as vtv_volume_render_set_transfer_function. */
VTV_API vt_status vtv_volume_render_set_channel_transfer_function(vt_engine* engine, vt_entity entity, int channel,
    const vtv_color_stop* stops, size_t count, vtv_stop_space space);

/* Line integral convolution through a volume */

/* Line integral convolution: noise smeared along the flow. Typical use as a detail volume:
 *
 *     vtv_vector_field_speed(engine, field, &speed);                 what to colour by
 *     vtv_vector_field_lic(engine, field, NULL, &streaks);           the streaks
 *     vtv_entity_set_volume(engine, entity, speed);           (an entity with a volumeRender)
 *     vtv_volume_render_set_detail(engine, entity, streaks);
 *
 * Both volumes are the caller's to release. */
typedef struct vtv_lic_desc
{
    uint32_t size;      /* sizeof(vtv_lic_desc) */
    int32_t dims[3];    /* 0: the field's dims */
    int32_t steps;      /* each way from a sample; 0 for 24 */
    float step_size;    /* in the smallest sample spacing; 0 for 0.6 */
    uint32_t seed;
    float contrast;     /* std devs mapped to 0..1; 0 for 2 */
} vtv_lic_desc;

/** LIC of a vector field as a new 0..1 volume; NULL desc for defaults. Computed synchronously on
 *  all cores. VT_ERROR_NOT_FOUND for no such field; VT_ERROR_INVALID_ARGUMENT for bad sizes. */
VTV_API vt_status vtv_vector_field_lic(vt_engine* engine, vtv_vector_field field, const vtv_lic_desc* desc, vtv_volume* out);

/** A field's speed as a new volume; non-finite vectors become missing samples. */
VTV_API vt_status vtv_vector_field_speed(vt_engine* engine, vtv_vector_field field, vtv_volume* out);

/** A volume modulating the volumeRender's samples (detailStrength/detailOpacity), over the first
 *  volume's box; 0 for none. */
VTV_API vt_status vtv_volume_render_set_detail(vt_engine* engine, vt_entity entity, vtv_volume volume);

#ifdef __cplusplus
}
#endif

#endif /* VISUTWIN_VIZ_H */
