/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2025-2026 Arnis Lektauers
 *
 * Created by Arnis Lektauers on 28.12.2026
 *
 * NetCDF through the C API, on a file netcdf-c writes here: its variables, times, volumes and
 * vector fields. In a build without NetCDF, that the calls say so.
 */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "visutwin/viz.h"

#ifdef VTV_TEST_NETCDF
#include <netcdf.h>
#endif

static int checks = 0;
static int failures = 0;

static void check(int condition, const char* what)
{
    ++checks;
    if (!condition) {
        ++failures;
    }
    printf("%s %s\n", condition ? "  ok  " : "  FAIL", what);
    if (!condition && vt_last_error()[0]) {
        printf("        last error: %s\n", vt_last_error());
    }
}

#ifdef VTV_TEST_NETCDF
static int text(int id, int var, const char* name, const char* value)
{
    return nc_put_att_text(id, var, name, strlen(value), value);
}

/* time 2, member 2, depth 3, lat 4, lon 5: temp = time * 1000 + depth * 100 + lat * 10 + lon, one
 * sample of the second step filled; ens the same with a member dimension, plus member * 10000;
 * u = 3, v = 4 on temp's grid; uvw with its components last. */
static int writeFile(const char* path)
{
    static float temp[2 * 3 * 4 * 5], ens[2 * 2 * 3 * 4 * 5], u[2 * 3 * 4 * 5], v[2 * 3 * 4 * 5], uvw[3 * 4 * 5 * 3];
    const double times[2] = {6.0, 12.0};
    const float depth[3] = {0, 10, 20}, lat[4] = {50, 51, 52, 53}, lon[5] = {20, 21, 22, 23, 24};
    int id, t, m, z, y, x, c, vt, vz, vy, vx, vtemp, vens, vu, vv, vuvw, dims[5], bad = 0;
    int a, b, i;
    for (a = 0; a < 2; ++a) {
        for (i = 0; i < 60; ++i) {
            const float value = (float)(a * 1000 + i / 20 * 100 + i / 5 % 4 * 10 + i % 5);
            temp[a * 60 + i] = value;
            u[a * 60 + i] = 3.0f;
            v[a * 60 + i] = 4.0f;
            for (b = 0; b < 2; ++b) ens[(a * 2 + b) * 60 + i] = value + 10000.0f * (float)b;
        }
    }
    for (i = 0; i < 60; ++i) {
        uvw[3 * i] = 0.0f;
        uvw[3 * i + 1] = 0.0f;
        uvw[3 * i + 2] = 2.0f;
    }
    temp[60] = NC_FILL_FLOAT;
    if (nc_create(path, NC_CLOBBER, &id) != NC_NOERR) return 0;
    bad |= nc_def_dim(id, "time", 2, &t) | nc_def_dim(id, "member", 2, &m) | nc_def_dim(id, "depth", 3, &z);
    bad |= nc_def_dim(id, "lat", 4, &y) | nc_def_dim(id, "lon", 5, &x) | nc_def_dim(id, "component", 3, &c);
    bad |= nc_def_var(id, "time", NC_DOUBLE, 1, &t, &vt) | nc_def_var(id, "depth", NC_FLOAT, 1, &z, &vz);
    bad |= nc_def_var(id, "lat", NC_FLOAT, 1, &y, &vy) | nc_def_var(id, "lon", NC_FLOAT, 1, &x, &vx);
    dims[0] = t; dims[1] = z; dims[2] = y; dims[3] = x;
    bad |= nc_def_var(id, "temp", NC_FLOAT, 4, dims, &vtemp);
    bad |= nc_def_var(id, "u", NC_FLOAT, 4, dims, &vu) | nc_def_var(id, "v", NC_FLOAT, 4, dims, &vv);
    dims[1] = m; dims[2] = z; dims[3] = y; dims[4] = x;
    bad |= nc_def_var(id, "ens", NC_FLOAT, 5, dims, &vens);
    dims[0] = z; dims[1] = y; dims[2] = x; dims[3] = c;
    bad |= nc_def_var(id, "uvw", NC_FLOAT, 4, dims, &vuvw);
    bad |= text(id, vt, "units", "hours since 2026-01-01") | text(id, vz, "units", "m") | text(id, vz, "positive", "down");
    bad |= text(id, vy, "units", "degrees_north") | text(id, vx, "units", "degrees_east");
    bad |= text(id, vtemp, "units", "K") | text(id, vtemp, "long_name", "sea water temperature") | text(id, vu, "units", "m/s");
    bad |= nc_enddef(id);
    bad |= nc_put_var_double(id, vt, times) | nc_put_var_float(id, vz, depth) | nc_put_var_float(id, vy, lat);
    bad |= nc_put_var_float(id, vx, lon) | nc_put_var_float(id, vtemp, temp) | nc_put_var_float(id, vens, ens);
    bad |= nc_put_var_float(id, vu, u) | nc_put_var_float(id, vv, v) | nc_put_var_float(id, vuvw, uvw);
    bad |= nc_close(id);
    return bad == NC_NOERR;
}

static int find(vt_engine* engine, vtv_netcdf file, size_t count, const char* name)
{
    size_t i, length;
    char buffer[64];
    for (i = 0; i < count; ++i) {
        if (vtv_netcdf_get_variable_text(engine, file, i, VTV_NETCDF_NAME, buffer, sizeof(buffer), &length) == VT_OK &&
            strcmp(buffer, name) == 0) return (int)i;
    }
    return -1;
}

static vtv_volume_info infoOf(vt_engine* engine, vtv_volume volume)
{
    vtv_volume_info info;
    memset(&info, 0, sizeof(info));
    info.size = sizeof(info);
    if (vtv_volume_get_info(engine, volume, &info) != VT_OK) info.dims[0] = -1;
    return info;
}

static void testFile(vt_engine* engine)
{
    const char* path = "viz-capi-test.nc";
    vtv_netcdf file = 0, other = 0;
    vtv_netcdf_info info;
    vtv_netcdf_variable_info vinfo;
    vtv_netcdf_read_desc desc;
    vtv_volume_info box;
    vtv_volume volume = 0, speed = 0;
    vtv_vector_field field = 0;
    double times[2] = {0, 0};
    uint64_t samples = 0;
    size_t count = 0, length = 0;
    int32_t down = 0;
    int temp, ens;
    char buffer[64];
    FILE* f;
    const char* const dimension[1] = {"member"};
    const uint64_t index[1] = {1};

    if (!writeFile(path)) {
        check(0, "the test file is written");
        return;
    }
    memset(&info, 0, sizeof(info));
    info.size = sizeof(info);
    memset(&vinfo, 0, sizeof(vinfo));
    vinfo.size = sizeof(vinfo);
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);

    printf("contents\n");
    check(vtv_netcdf_open(engine, path, &file) == VT_OK && file != 0 && vtv_netcdf_get_info(engine, file, &info) == VT_OK &&
        info.variable_count == 9, "a file is opened and its variables counted");
    temp = find(engine, file, (size_t)info.variable_count, "temp");
    ens = find(engine, file, (size_t)info.variable_count, "ens");
    check(temp >= 0 && info.default_variable == temp, "the default is the first field with the most axes");
    check(vtv_netcdf_get_variable_info(engine, file, (size_t)temp, &vinfo) == VT_OK && vinfo.dimension_count == 4 &&
        vinfo.is_field == 1 && vinfo.is_helper == 0, "it has four dimensions and can be read as it is");
    check(vtv_netcdf_get_variable_info(engine, file, (size_t)ens, &vinfo) == VT_OK && vinfo.dimension_count == 5 &&
        vinfo.is_field == 0, "an ensemble needs a member picked");
    check(vtv_netcdf_get_variable_text(engine, file, (size_t)temp, VTV_NETCDF_DESCRIPTION, buffer, sizeof(buffer), &length) == VT_OK &&
        strcmp(buffer, "sea water temperature") == 0 && length == strlen(buffer) &&
        vtv_netcdf_get_variable_text(engine, file, (size_t)temp, VTV_NETCDF_UNIT, buffer, sizeof(buffer), &length) == VT_OK &&
        strcmp(buffer, "K") == 0, "its description and unit");
    check(vtv_netcdf_get_dimension(engine, file, (size_t)temp, 1, &samples, buffer, sizeof(buffer), &length) == VT_OK &&
        samples == 3 && strcmp(buffer, "depth") == 0 &&
        vtv_netcdf_get_dimension(engine, file, (size_t)temp, 3, NULL, NULL, 0, &length) == VT_OK && length == 3,
        "its dimensions, slowest first");
    check(vtv_netcdf_get_variable_text(engine, file, (size_t)temp, VTV_NETCDF_DESCRIPTION, buffer, 4, &length) ==
        VT_ERROR_BUFFER_TOO_SMALL && strcmp(buffer, "sea") == 0 && length == 21, "a text too long is cut and its length reported");
    check(vtv_netcdf_get_variable_info(engine, file, 9, &vinfo) == VT_ERROR_NOT_FOUND &&
        vtv_netcdf_get_dimension(engine, file, (size_t)temp, 4, &samples, NULL, 0, NULL) == VT_ERROR_NOT_FOUND &&
        vtv_netcdf_get_variable_text(engine, file, 0, (vtv_netcdf_text)7, buffer, sizeof(buffer), NULL) == VT_ERROR_INVALID_ARGUMENT,
        "past the last variable or dimension, and an unknown text");

    printf("\ntimes\n");
    check(vtv_netcdf_get_times(engine, file, NULL, NULL, 0, &count) == VT_OK && count == 2, "the steps are counted first");
    check(vtv_netcdf_get_times(engine, file, NULL, times, 1, &count) == VT_OK && count == 2 && times[0] == 6.0 && times[1] == 0.0 &&
        vtv_netcdf_get_times(engine, file, NULL, times, 2, &count) == VT_OK && times[1] == 12.0, "no more are written than fit");
    check(vtv_netcdf_get_time_unit(engine, file, NULL, buffer, sizeof(buffer), &length) == VT_OK &&
        strcmp(buffer, "hours since 2026-01-01") == 0, "with their unit");
    check(vtv_netcdf_get_z_down(engine, file, NULL, &down) == VT_OK && down == 1, "depth grows downwards");

    printf("\nvolumes\n");
    check(vtv_netcdf_read_volume(engine, file, NULL, &volume) == VT_OK, "the default variable");
    box = infoOf(engine, volume);
    check(box.dims[0] == 5 && box.dims[1] == 4 && box.dims[2] == 3 && box.domain_min.x == 20.0f && box.domain_max.y == 53.0f &&
        box.domain_max.z == 20.0f && box.value_min == 0.0f && box.value_max == 234.0f, "over its coordinates, with its values");
    check(vtv_data_get_quantity(engine, volume, buffer, sizeof(buffer), &length) == VT_OK && strcmp(buffer, "temp") == 0 &&
        vtv_data_get_unit(engine, volume, buffer, sizeof(buffer), &length) == VT_OK && strcmp(buffer, "K") == 0 &&
        vtv_data_get_axis_name(engine, volume, 2, buffer, sizeof(buffer), &length) == VT_OK && strcmp(buffer, "depth") == 0,
        "its quantity, unit and axes");
    vtv_volume_release(engine, volume);
    desc.variable = "temp";
    desc.step = 1;
    desc.sample_numbers = 1;
    check(vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_OK, "a later step");
    box = infoOf(engine, volume);
    check(box.value_max == 1234.0f && box.value_min == 1001.0f && box.missing_count == 1 && box.domain_min.x == 0.0f &&
        box.domain_max.x == 4.0f, "has its values, the filled one missing, over sample numbers");
    vtv_volume_release(engine, volume);
    desc.sample_numbers = 0;
    desc.variable = "ens";
    desc.step = 0;
    check(vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_ERROR_INVALID_ARGUMENT &&
        strstr(vt_last_error(), "axes") != NULL, "five dimensions are refused without an index");
    desc.index_dimensions = dimension;
    desc.indices = index;
    desc.index_count = 1;
    check(vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_OK && infoOf(engine, volume).value_max == 10234.0f,
        "a member picked by its dimension's name");
    vtv_volume_release(engine, volume);
    check(vtv_volume_load(engine, path, &volume) == VT_OK && infoOf(engine, volume).value_max == 234.0f,
        "vtv_volume_load reads the default variable's first step");
    vtv_volume_release(engine, volume);

    printf("\nvector fields\n");
    check(vtv_netcdf_read_vector_field(engine, file, "u", "v", NULL, NULL, &field) == VT_OK &&
        vtv_vector_field_speed(engine, field, &speed) == VT_OK, "from two variables");
    box = infoOf(engine, speed);
    check(box.dims[0] == 5 && box.dims[2] == 3 && fabsf(box.value_min - 5.0f) < 1e-5f && fabsf(box.value_max - 5.0f) < 1e-5f &&
        vtv_data_get_unit(engine, field, buffer, sizeof(buffer), &length) == VT_OK && strcmp(buffer, "m/s") == 0, "(3, 4, 0) in m/s");
    vtv_volume_release(engine, speed);
    vtv_vector_field_release(engine, field);
    check(vtv_netcdf_read_vector_field(engine, file, "uvw", NULL, NULL, NULL, &field) == VT_OK &&
        vtv_vector_field_speed(engine, field, &speed) == VT_OK && fabsf(infoOf(engine, speed).value_max - 2.0f) < 1e-5f,
        "from one variable of three components");
    vtv_volume_release(engine, speed);
    vtv_vector_field_release(engine, field);
    check(vtv_vector_field_load(engine, path, &field) == VT_ERROR_INVALID_ARGUMENT &&
        strstr(vt_last_error(), "vtv_netcdf_read_vector_field") != NULL, "vtv_vector_field_load points there");

    printf("\nin parts\n");
    memset(&desc, 0, sizeof(desc));
    desc.size = (uint32_t)offsetof(vtv_netcdf_read_desc, max_samples);
    desc.variable = "temp";
    desc.max_samples = 20;
    check(vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_OK && infoOf(engine, volume).dims[0] == 5, "a desc from before 0.13 reads everything");
    vtv_volume_release(engine, volume);
    desc.size = sizeof(desc);
    box.dims[0] = 0;
    if (vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_OK) box = infoOf(engine, volume);
    check(box.dims[0] == 3 && box.dims[1] == 3 && box.dims[2] == 2 && fabsf(box.domain_max.x - 24.0f) < 1.0f, "with max_samples, a coarser volume");
    vtv_volume_release(engine, volume);

    desc.size = (uint32_t)offsetof(vtv_netcdf_read_desc, read_ahead);
    box.dims[0] = 0;
    if (vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_OK) box = infoOf(engine, volume);
    check(box.dims[0] == 3, "a desc from 0.13 keeps its max_samples");
    vtv_volume_release(engine, volume);
    desc.size = sizeof(desc);
    desc.keep_bytes = 100;
    box.dims[0] = 0;
    if (vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_OK) box = infoOf(engine, volume);
    check(box.dims[0] == 3, "with little memory for samples read");
    vtv_volume_release(engine, volume);

    printf("\nsteps read ahead\n");
    {
        int32_t ready = 1;
        long tries = 0;
        vtv_volume next = 0;
        memset(&desc, 0, sizeof(desc));
        desc.size = sizeof(desc);
        desc.variable = "temp";
        desc.read_ahead = 1;
        check(vtv_netcdf_step_ready(engine, file, &desc, &ready) == VT_OK && ready == 0, "nothing before the first is read");
        check(vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_OK, "the first");
        desc.step = 1;
        while (vtv_netcdf_step_ready(engine, file, &desc, &ready) == VT_OK && !ready && ++tries < 50000000L) {}
        check(ready == 1 && vtv_netcdf_read_volume(engine, file, &desc, &next) == VT_OK && infoOf(engine, next).dims[0] == 5, "the second, at hand");
        desc.read_ahead = 0;
        check(vtv_netcdf_step_ready(engine, file, &desc, &ready) == VT_OK && ready == 0 &&
            vtv_netcdf_step_ready(engine, file, &desc, NULL) == VT_ERROR_INVALID_ARGUMENT, "only with read_ahead, and an output");
        vtv_volume_release(engine, volume);
        vtv_volume_release(engine, next);
    }

    printf("\nrefusals\n");
    memset(&desc, 0, sizeof(desc));
    check(vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_ERROR_INVALID_ARGUMENT, "a desc without its size");
    desc.size = sizeof(desc);
    desc.step = 2;
    check(vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_ERROR_INVALID_ARGUMENT &&
        strstr(vt_last_error(), "no step 2") != NULL, "a step past the last");
    desc.step = 0;
    desc.variable = "salinity";
    check(vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_ERROR_INVALID_ARGUMENT &&
        vtv_netcdf_get_times(engine, file, &desc, NULL, 0, &count) == VT_ERROR_INVALID_ARGUMENT, "a variable that is not there");
    desc.variable = NULL;
    desc.index_count = 1;
    check(vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_ERROR_INVALID_ARGUMENT, "a count without its arrays");
    check(vtv_netcdf_read_volume(engine, file, NULL, NULL) == VT_ERROR_INVALID_ARGUMENT &&
        vtv_netcdf_read_vector_field(engine, file, NULL, "v", NULL, NULL, &field) == VT_ERROR_INVALID_ARGUMENT &&
        vtv_netcdf_open(engine, NULL, &other) == VT_ERROR_INVALID_ARGUMENT, "no output, x component or path");
    check(vtv_netcdf_open(engine, "no-such-file.nc", &other) == VT_ERROR_NOT_FOUND, "a file that is not there");
    f = fopen("viz-capi-bad.nc", "wb");
    if (f) {
        fputs("not NetCDF\n", f);
        fclose(f);
    }
    check(vtv_netcdf_open(engine, "viz-capi-bad.nc", &other) == VT_ERROR_INVALID_ARGUMENT &&
        vtv_volume_load(engine, "viz-capi-bad.nc", &volume) == VT_ERROR_INVALID_ARGUMENT, "one that is not NetCDF");
    check(vtv_netcdf_release(engine, file) == VT_OK && vtv_netcdf_release(engine, file) == VT_ERROR_NOT_FOUND &&
        vtv_netcdf_get_info(engine, file, &info) == VT_ERROR_NOT_FOUND, "a file released");
    remove("viz-capi-bad.nc");
    remove(path);
}
#else
static void testFile(vt_engine* engine)
{
    vtv_netcdf file = 0;
    vtv_volume volume = 0;
    FILE* f = fopen("viz-capi-none.nc", "wb");
    if (f) {
        fputs("CDF\n", f);
        fclose(f);
    }
    check(vtv_netcdf_open(engine, "viz-capi-none.nc", &file) == VT_ERROR_UNSUPPORTED && file == 0 &&
        strstr(vt_last_error(), "NetCDF") != NULL, "a build without NetCDF says so");
    check(vtv_volume_load(engine, "viz-capi-none.nc", &volume) == VT_ERROR_UNSUPPORTED && volume == 0, "vtv_volume_load too");
    check(vtv_netcdf_get_times(engine, 1, NULL, NULL, 0, NULL) == VT_ERROR_UNSUPPORTED, "and every other call");
    remove("viz-capi-none.nc");
}
#endif

#ifdef VTV_TEST_NETCDF
/* The program ends with the engine and a volume read in parts still there: its exit code tells. */
static int leaveOpen(vt_engine* engine)
{
    const char* path = "viz-capi-exit.nc";
    vtv_netcdf file = 0;
    vtv_netcdf_read_desc desc;
    vtv_volume volume = 0;
    int ok = writeFile(path);
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.variable = "temp";
    desc.max_samples = 20;
    ok = ok && vtv_netcdf_open(engine, path, &file) == VT_OK && vtv_netcdf_read_volume(engine, file, &desc, &volume) == VT_OK;
    remove(path);
    return ok ? 0 : 1;
}
#endif

int main(int argc, char** argv)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.backend = VT_BACKEND_NULL;
    if (vt_engine_create(&desc, &engine) != VT_OK) {
        printf("no engine: %s\n", vt_last_error());
        return 1;
    }
#ifdef VTV_TEST_NETCDF
    if (argc > 1 && strcmp(argv[1], "exit") == 0) return leaveOpen(engine);
#endif
    (void)argc;
    (void)argv;
    testFile(engine);
    vt_engine_destroy(engine);
    printf("viz-capi-netcdf: %d passed, %d failed\n", checks - failures, failures);
    return failures == 0 ? 0 : 1;
}
