/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2025-2026 Arnis Lektauers
 *
 * Created by Arnis Lektauers on 10.11.2026
 *
 * C99 tests of the viz C API with the engine C API on the null backend; the header must stay C.
 * The test volume is |p| over [-1, 1]^3, so the isosurface at r is a sphere of radius r.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "visutwin/visutwin.h"
#include "visutwin/viz.h"

#define N 33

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

static vt_property property(const char* name)
{
    vt_property handle = 0;
    if (vt_property_find(name, &handle) != VT_OK) {
        printf("  FAIL no property %s\n", name);
        ++failures;
    }
    return handle;
}

/* |p| on an N^3 grid over [-1, 1]^3, x fastest, times `scale`. */
static void distance(float* data, const float scale)
{
    int x, y, z;
    for (z = 0; z < N; ++z) {
        for (y = 0; y < N; ++y) {
            for (x = 0; x < N; ++x) {
                const float px = -1.0f + 2.0f * x / (N - 1), py = -1.0f + 2.0f * y / (N - 1),
                            pz = -1.0f + 2.0f * z / (N - 1);
                data[(z * N + y) * N + x] = scale * sqrtf(px * px + py * py + pz * pz);
            }
        }
    }
}

static vtv_volume_desc volumeDesc(const float* data)
{
    vtv_volume_desc desc;
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.dims[0] = desc.dims[1] = desc.dims[2] = N;
    desc.data = data;
    desc.count = (size_t)N * N * N;
    desc.domain_min.x = desc.domain_min.y = desc.domain_min.z = -1.0f;
    desc.domain_max.x = desc.domain_max.y = desc.domain_max.z = 1.0f;
    return desc;
}

/* The entity draws the sphere of radius r: its bounds are centred, r in each half-extent. */
static int isSphere(vt_engine* engine, const vt_entity e, const float r)
{
    vt_vec3 c, h;
    if (vt_entity_bounds(engine, e, &c, &h) != VT_OK) {
        return 0;
    }
    return fabsf(c.x) < 0.02f && fabsf(c.y) < 0.02f && fabsf(c.z) < 0.02f && fabsf(h.x - r) < 0.02f &&
           fabsf(h.y - r) < 0.02f && fabsf(h.z - r) < 0.02f;
}

/* The rotation (-y, x, 0) * scale on an N^3 grid over [-1, 1]^3, three floats per sample, x
 * fastest; its streamlines are circles about the z axis, the speed scale times their radius.
 * Samples with x above `nanBeyond` hold NaN (no data). */
static void rotation(float* data, const float scale, const float nanBeyond)
{
    int x, y, z;
    for (z = 0; z < N; ++z) {
        for (y = 0; y < N; ++y) {
            for (x = 0; x < N; ++x) {
                const float px = -1.0f + 2.0f * x / (N - 1), py = -1.0f + 2.0f * y / (N - 1);
                float* v = data + 3 * ((size_t)(z * N + y) * N + x);
                v[0] = px > nanBeyond ? NAN : -scale * py;
                v[1] = px > nanBeyond ? NAN : scale * px;
                v[2] = 0.0f;
            }
        }
    }
}

static vtv_vector_field_desc fieldDesc(const float* data)
{
    vtv_vector_field_desc desc;
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.dims[0] = desc.dims[1] = desc.dims[2] = N;
    desc.data = data;
    desc.count = (size_t)3 * N * N * N;
    desc.domain_min.x = desc.domain_min.y = desc.domain_min.z = -1.0f;
    desc.domain_max.x = desc.domain_max.y = desc.domain_max.z = 1.0f;
    return desc;
}

/* A uniform field (vx, vy, 0) on an N^3 grid over [-1, 1]^3. */
static void uniform(float* data, const float vx, const float vy)
{
    size_t i;
    for (i = 0; i < (size_t)N * N * N; ++i) {
        data[3 * i] = vx;
        data[3 * i + 1] = vy;
        data[3 * i + 2] = 0.0f;
    }
}

static int intProperty(vt_engine* engine, const vt_entity e, const char* name)
{
    int32_t value = -1;
    vt_get_int(engine, e, property(name), &value);
    return value;
}

static float floatProperty(vt_engine* engine, const vt_entity e, const char* name)
{
    float value = -1.0f;
    vt_get_float(engine, e, property(name), &value);
    return value;
}

static int triangles(vt_engine* engine, const vt_entity e)
{
    int32_t count = -1;
    vt_get_int(engine, e, property("isosurface.triangleCount"), &count);
    return count;
}

int main(void)
{
    vt_engine* engine = NULL;
    vt_engine* other = NULL;
    vt_engine_desc desc;
    vt_entity iso = 0, plain = 0;
    vtv_volume volume = 0, scratch = 0;
    vtv_volume_desc vdesc;
    vt_type type = 0;
    vt_type_info info;
    int32_t flag = 0;
    char text[4096];
    size_t length = 0;
    float* data = (float*)malloc(sizeof(float) * N * N * N);
    const float dt = 1.0f / 60.0f;

    printf("versions and the shared schema\n");
    check((vtv_api_version() >> 16) == VTV_API_VERSION_MAJOR &&
        (vtv_api_version() & 0xffffu) >= VTV_API_VERSION_MINOR, "the library's API version is this header's");
    check(vt_type_find("isosurface", &type) == VT_ERROR_NO_TYPE, "before vtv_register_types the engine has no isosurface");
    check(vtv_register_types() == VT_OK && vtv_register_types() == VT_OK, "vtv_register_types (twice is harmless)");
    info.size = sizeof(info);
    check(vt_type_find("isosurface", &type) == VT_OK && vt_type_get_info(type, &info) == VT_OK &&
        (info.flags & VT_TYPE_COMPONENT) && (info.flags & VT_TYPE_ON_ENTITY),
        "after it, the engine's schema lists isosurface as a component type: one property table");

    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.backend = VT_BACKEND_NULL;
    check(vt_engine_create(&desc, &engine) == VT_OK, "a null-backend engine");

    printf("\nvolumes\n");
    distance(data, 1.0f);
    vdesc = volumeDesc(data);
    check(vtv_volume_create(engine, &vdesc, &volume) == VT_OK && volume != 0, "a volume from a 33^3 array");
    {
        vtv_volume_desc bad = vdesc;
        bad.count = 10;
        check(vtv_volume_create(engine, &bad, &scratch) == VT_ERROR_INVALID_ARGUMENT && vt_last_error()[0],
            "a sample count that is not the dims' product is refused, and said why");
        bad = vdesc;
        bad.data = NULL;
        check(vtv_volume_create(engine, &bad, &scratch) == VT_ERROR_INVALID_ARGUMENT, "so is no data");
        bad = vdesc;
        bad.dims[1] = 0;
        check(vtv_volume_create(engine, &bad, &scratch) == VT_ERROR_INVALID_ARGUMENT, "and a dim of 0");
        bad = vdesc;
        bad.domain_max.z = -1.0f;
        check(vtv_volume_create(engine, &bad, &scratch) == VT_ERROR_INVALID_ARGUMENT, "and an empty box");
        bad = vdesc;
        bad.size = 8;
        check(vtv_volume_create(engine, &bad, &scratch) == VT_ERROR_INVALID_ARGUMENT, "and a struct too small");
        check(vtv_volume_create(NULL, &vdesc, &scratch) == VT_ERROR_INVALID_ARGUMENT, "and no engine");
    }

    printf("\nan isosurface, by the engine calls\n");
    check(vt_entity_create(engine, 0, "Iso", &iso) == VT_OK, "an entity");
    check(vtv_isosurface_set_volume(engine, iso, volume) == VT_ERROR_NO_TARGET,
        "a volume cannot go to an entity with no isosurface");
    check(vt_component_add(engine, iso, "isosurface") == VT_OK &&
        vt_component_has(engine, iso, "isosurface", &flag) == VT_OK && flag == 1,
        "vt_component_add gives it an isosurface by name");
    check(vtv_isosurface_set_volume(engine, iso, volume) == VT_OK, "vtv_isosurface_set_volume attaches the volume");
    check(vtv_isosurface_set_volume(engine, iso, 987654321u) == VT_ERROR_NOT_FOUND, "an unknown volume is refused");
    check(vt_set_float(engine, iso, property("isosurface.isovalue"), 0.5f) == VT_OK, "vt_set_float sets its isovalue");
    check(vt_update(engine, dt) == VT_OK, "an update");
    check(vt_component_has(engine, iso, "render", &flag) == VT_OK && flag == 1,
        "gave the entity a render component");
    check(isSphere(engine, iso, 0.5f), "which draws the sphere of radius 0.5 (its bounds)");
    check(triangles(engine, iso) > 100, "isosurface.triangleCount reads by name");
    check(vt_set_text(engine, iso, property("isosurface.algorithm"), "marchingCubes") == VT_OK &&
        vt_set_text(engine, iso, property("isosurface.color"), "0.2, 0.5, 0.9, 1") == VT_OK,
        "the algorithm and colour are set as text");
    check(vt_entity_describe(engine, iso, text, sizeof(text), &length) == VT_OK &&
        strstr(text, "isosurface.isovalue = 0.5") && strstr(text, "isosurface.algorithm = marchingCubes"),
        "vt_entity_describe lists it like any component");

    printf("\nquantities and units\n");
    {
        char small[4];
        memset(text, 'x', 16);
        check(vtv_data_get_quantity(engine, volume, text, sizeof(text), &length) == VT_OK && length == 0 && text[0] == 0 &&
            vtv_data_get_unit(engine, volume, text, sizeof(text), &length) == VT_OK && length == 0,
            "an uploaded volume starts with no quantity and no unit");
        check(vtv_data_set_quantity(engine, volume, "distance", "m") == VT_OK &&
            vtv_data_get_quantity(engine, volume, text, sizeof(text), &length) == VT_OK && strcmp(text, "distance") == 0 &&
            length == 8 && vtv_data_get_unit(engine, volume, text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "m") == 0 && length == 1, "vtv_data_set_quantity names both, and they read back");
        check(vtv_data_get_quantity(engine, volume, NULL, 0, &length) == VT_OK && length == 8,
            "no buffer only reports the length");
        check(vtv_data_get_quantity(engine, volume, small, sizeof(small), &length) == VT_ERROR_BUFFER_TOO_SMALL &&
            length == 8 && strcmp(small, "dis") == 0, "a buffer too small is said so, with what fits and the length it needs");
        check(vtv_data_set_quantity(engine, volume, NULL, "km") == VT_OK &&
            vtv_data_get_quantity(engine, volume, text, sizeof(text), &length) == VT_OK && strcmp(text, "distance") == 0 &&
            vtv_data_get_unit(engine, volume, text, sizeof(text), &length) == VT_OK && strcmp(text, "km") == 0,
            "NULL leaves the quantity as it is while the unit changes");
        check(vtv_data_set_quantity(engine, volume, "distance", "") == VT_OK &&
            vtv_data_get_unit(engine, volume, text, sizeof(text), &length) == VT_OK && length == 0, "\"\" clears the unit");
        check(vtv_data_set_quantity(engine, 999999, "x", "y") == VT_ERROR_NOT_FOUND &&
            vtv_data_get_unit(engine, 999999, text, sizeof(text), &length) == VT_ERROR_NOT_FOUND,
            "an id that is no volume or field is VT_ERROR_NOT_FOUND");
        check(vtv_data_set_quantity(engine, volume, "distance", "m") == VT_OK, "(named again for what follows)");
    }

    printf("\nnew data, release, removal\n");
    distance(data, 2.0f);
    check(vtv_volume_update(engine, volume, &vdesc) == VT_OK, "vtv_volume_update replaces the samples");
    check(vtv_data_get_quantity(engine, volume, text, sizeof(text), &length) == VT_OK && strcmp(text, "distance") == 0 &&
        vtv_data_get_unit(engine, volume, text, sizeof(text), &length) == VT_OK && strcmp(text, "m") == 0,
        "and leaves its quantity and unit");
    check(vt_update(engine, dt) == VT_OK && isSphere(engine, iso, 0.25f),
        "and the next update draws the new surface (radius 0.25 at the same isovalue)");
    {
        vtv_volume_desc bad = vdesc;
        bad.count = 1;
        check(vtv_volume_update(engine, volume, &bad) == VT_ERROR_INVALID_ARGUMENT &&
            vt_update(engine, dt) == VT_OK && isSphere(engine, iso, 0.25f),
            "a refused update leaves the volume as it was");
    }
    check(vtv_volume_release(engine, volume) == VT_OK, "the volume is released");
    check(vtv_volume_release(engine, volume) == VT_ERROR_NOT_FOUND &&
        vtv_isosurface_set_volume(engine, iso, volume) == VT_ERROR_NOT_FOUND, "its id is gone");
    check(vt_set_float(engine, iso, property("isosurface.isovalue"), 1.0f) == VT_OK &&
        vt_update(engine, dt) == VT_OK && isSphere(engine, iso, 0.5f),
        "but the isosurface keeps extracting from it");
    check(vtv_isosurface_set_volume(engine, iso, 0) == VT_OK && vt_update(engine, dt) == VT_OK &&
        triangles(engine, iso) == 0, "volume 0 detaches it, and nothing is drawn");
    check(vt_component_remove(engine, iso, "isosurface") == VT_OK &&
        vt_component_has(engine, iso, "isosurface", &flag) == VT_OK && flag == 0 &&
        vt_component_has(engine, iso, "render", &flag) == VT_OK && flag == 0,
        "vt_component_remove removes it, and the render component it added");

    printf("\na large volume, extracted on a worker thread\n");
    {
        enum { L = 97 };
        float* large = (float*)malloc(sizeof(float) * L * L * L);
        vtv_volume_desc big = vdesc;
        vtv_volume bigVolume = 0;
        vt_entity ball = 0;
        int x, y, z, pass, computing = 0;
        big.dims[0] = big.dims[1] = big.dims[2] = L;
        big.data = large;
        big.count = (size_t)L * L * L;
        for (z = 0; z < L; ++z) for (y = 0; y < L; ++y) for (x = 0; x < L; ++x) {
            const float px = (float)x / 48.0f - 1.0f, py = (float)y / 48.0f - 1.0f, pz = (float)z / 48.0f - 1.0f;
            large[(z * L + y) * L + x] = sqrtf(px * px + py * py + pz * pz);
        }
        vt_entity_create(engine, 0, "Ball", &ball);
        check(vtv_entity_compute_surfaces(engine, ball) == VT_ERROR_NO_TARGET, "an entity with no surface component has none to make");
        check(vtv_volume_create(engine, &big, &bigVolume) == VT_OK && vt_component_add(engine, ball, "isosurface") == VT_OK &&
            vtv_isosurface_set_volume(engine, ball, bigVolume) == VT_OK &&
            vt_set_float(engine, ball, property("isosurface.isovalue"), 0.5f) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_get_bool(engine, ball, property("isosurface.computing"), &computing) == VT_OK && computing &&
            triangles(engine, ball) == 0, "isosurface.computing says a surface is on its way");
        check(vtv_entity_compute_surfaces(engine, ball) == VT_OK && isSphere(engine, ball, 0.5f),
            "vtv_entity_compute_surfaces waits for it");
        /* The size changes too, so an extraction still reading would read freed memory. */
        for (pass = 0; pass < 20; ++pass) {
            big.dims[2] = pass % 2 ? L : L - 8;
            big.count = (size_t)L * L * (size_t)big.dims[2];
            if (vtv_volume_update(engine, bigVolume, &big) != VT_OK || vt_update(engine, dt) != VT_OK) break;
        }
        check(pass == 20 && vtv_entity_compute_surfaces(engine, ball) == VT_OK && isSphere(engine, ball, 0.5f),
            "a volume updated every frame while it is extracted: the last data is what is drawn");
        vtv_volume_release(engine, bigVolume);
        vt_entity_destroy(engine, ball);
        free(large);
    }

    printf("\ndirect volume rendering\n");
    vt_entity_create(engine, 0, "Plain", &plain);
    {
        vt_entity cloud = 0;
        vtv_volume field = 0;
        float maxValue = 0.0f;
        int32_t preset = -1;
        distance(data, 1.0f);
        vdesc = volumeDesc(data);
        check(vt_type_find("volumeRender", &type) == VT_OK, "the engine's schema lists volumeRender");
        check(vtv_volume_create(engine, &vdesc, &field) == VT_OK && vt_entity_create(engine, 0, "Cloud", &cloud) == VT_OK &&
            vt_component_add(engine, cloud, "volumeRender") == VT_OK && vt_component_add(engine, cloud, "isosurface") == VT_OK,
            "an entity with a volumeRender and an isosurface");
        check(vtv_entity_set_volume(engine, cloud, field) == VT_OK, "vtv_entity_set_volume gives both the volume");
        check(vt_set_text(engine, cloud, property("volumeRender.transferFunction"), "plasma") == VT_OK &&
            vt_get_int(engine, cloud, property("volumeRender.transferFunction"), &preset) == VT_OK && preset >= 0,
            "its transfer function is set by preset name");
        check(vt_get_float(engine, cloud, property("volumeRender.valueMax"), &maxValue) == VT_OK &&
            fabsf(maxValue - sqrtf(3.0f)) < 1e-4f, "and reads the volume's range");
        check(vt_set_float(engine, cloud, property("isosurface.isovalue"), 0.5f) == VT_OK && vt_update(engine, dt) == VT_OK &&
            triangles(engine, cloud) > 100, "the isosurface on the same entity still extracts");
        check(vtv_entity_set_volume(engine, plain, field) == VT_ERROR_NO_TARGET,
            "an entity with neither is told so");
        check(vt_component_remove(engine, cloud, "volumeRender") == VT_OK &&
            vt_component_has(engine, cloud, "volumeRender", &flag) == VT_OK && flag == 0, "volumeRender is removed by name");
    }

    printf("\nfiles\n");
    {
        /* A 4 x 3 x 2 NRRD written here: samples 0..23 (x fastest), the last one NaN, spacings
         * (0.5, 1, 2) from the origin (1, 2, 3); raw little-endian floats after the blank line. */
        const char* path = "viz-capi-test.nrrd";
        vtv_volume loaded = 0, missing = 0;
        vtv_volume_info vinfo;
        float samples[24];
        uint16_t probe = 1;
        int i;
        FILE* f = fopen(path, "wb");
        for (i = 0; i < 24; ++i) {
            samples[i] = (float)i;
        }
        samples[23] = NAN;
        check(f != NULL, "a NRRD file is written");
        if (f) {
            fprintf(f, "NRRD0004\ntype: float\ndimension: 3\nsizes: 4 3 2\nspacings: 0.5 1 2\n"
                       "space origin: (1,2,3)\ncontent: air temperature\nsample units: K\nencoding: raw\nendian: %s\n\n",
                *(const uint8_t*)&probe ? "little" : "big");
            fwrite(samples, sizeof(float), 24, f);
            fclose(f);
        }
        check(vtv_volume_load(engine, path, &loaded) == VT_OK && loaded != 0, "vtv_volume_load reads it");
        memset(&vinfo, 0, sizeof(vinfo));
        vinfo.size = sizeof(vinfo);
        check(vtv_volume_get_info(engine, loaded, &vinfo) == VT_OK, "vtv_volume_get_info");
        check(vinfo.dims[0] == 4 && vinfo.dims[1] == 3 && vinfo.dims[2] == 2, "its dims are the file's");
        check(fabsf(vinfo.domain_min.x - 1.0f) < 1e-6f && fabsf(vinfo.domain_min.y - 2.0f) < 1e-6f &&
            fabsf(vinfo.domain_min.z - 3.0f) < 1e-6f && fabsf(vinfo.domain_max.x - 2.5f) < 1e-6f &&
            fabsf(vinfo.domain_max.y - 4.0f) < 1e-6f && fabsf(vinfo.domain_max.z - 5.0f) < 1e-6f,
            "its box is the origin plus spacing times (dims - 1)");
        check(vinfo.value_min == 0.0f && vinfo.value_max == 22.0f && vinfo.missing_count == 1,
            "the NaN is missing and left out of the range");
        {
            /* From an array, as from a file: non-finite samples are missing. */
            vtv_volume made = 0;
            vtv_volume_desc mdesc;
            vtv_volume_info minfo;
            memset(&mdesc, 0, sizeof(mdesc));
            mdesc.size = sizeof(mdesc);
            mdesc.dims[0] = 4;
            mdesc.dims[1] = 3;
            mdesc.dims[2] = 2;
            mdesc.data = samples;
            mdesc.count = 24;
            memset(&minfo, 0, sizeof(minfo));
            minfo.size = sizeof(minfo);
            check(vtv_volume_create(engine, &mdesc, &made) == VT_OK && vtv_volume_get_info(engine, made, &minfo) == VT_OK &&
                minfo.missing_count == 1 && minfo.value_min == 0.0f && minfo.value_max == 22.0f,
                "vtv_volume_create marks a NaN sample missing too");
            samples[22] = INFINITY;
            check(vtv_volume_update(engine, made, &mdesc) == VT_OK && vtv_volume_get_info(engine, made, &minfo) == VT_OK &&
                minfo.missing_count == 2 && minfo.value_max == 21.0f, "and vtv_volume_update an infinite one");
            samples[22] = 22.0f;
            samples[23] = 23.0f;
            check(vtv_volume_update(engine, made, &mdesc) == VT_OK && vtv_volume_get_info(engine, made, &minfo) == VT_OK &&
                minfo.missing_count == 0 && minfo.value_max == 23.0f, "finite again, none is missing");
            samples[23] = NAN;
            vtv_volume_release(engine, made);
        }
        check(vtv_data_get_quantity(engine, loaded, text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "air temperature") == 0 && vtv_data_get_unit(engine, loaded, text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "K") == 0, "its quantity and unit are the file's content and sample units");
        check(vt_component_add(engine, plain, "isosurface") == VT_OK &&
            vtv_isosurface_set_volume(engine, plain, loaded) == VT_OK && vtv_volume_release(engine, loaded) == VT_OK,
            "a loaded volume is attached and released like an uploaded one");
        check(vt_component_remove(engine, plain, "isosurface") == VT_OK, "(and detached again)");
        check(vtv_volume_load(engine, "no-such-volume.nrrd", &missing) == VT_ERROR_NOT_FOUND,
            "a file that is not there is VT_ERROR_NOT_FOUND");
        check(vtv_volume_load(engine, path, NULL) == VT_ERROR_INVALID_ARGUMENT, "no output is refused");
        f = fopen("viz-capi-test.xyz", "wb");
        if (f) {
            fputs("not a volume\n", f);
            fclose(f);
        }
        check(vtv_volume_load(engine, "viz-capi-test.xyz", &missing) == VT_ERROR_INVALID_ARGUMENT,
            "an unknown extension is VT_ERROR_INVALID_ARGUMENT");
        {
            /* 2 x 2 x 2 vectors on a structured grid; the .xyz above has an extension no reader takes. */
            vtv_vector_field wind = 0;
            vtv_volume speed = 0;
            vtv_volume_info winfo;
            memset(&winfo, 0, sizeof(winfo));
            winfo.size = sizeof(winfo);
            f = fopen("viz-capi-wind.vtk", "wb");
            if (f) {
                fputs("# vtk DataFile Version 3.0\nwind\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 2\n"
                      "ORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 8\nVECTORS wind float\n"
                      "3 4 0 3 4 0 3 4 0 3 4 0 3 4 0 3 4 0 3 4 0 3 4 0\n", f);
                fclose(f);
            }
            check(vtv_vector_field_load(engine, "viz-capi-wind.vtk", &wind) == VT_OK && wind != 0 &&
                vtv_vector_field_speed(engine, wind, &speed) == VT_OK && vtv_volume_get_info(engine, speed, &winfo) == VT_OK &&
                winfo.dims[0] == 2 && winfo.dims[2] == 2 && winfo.value_min == 5.0f && winfo.value_max == 5.0f,
                "vtv_vector_field_load reads a file's vectors");
            check(vtv_vector_field_load(engine, "no-such-field.vtk", &wind) == VT_ERROR_NOT_FOUND &&
                vtv_vector_field_load(engine, "viz-capi-test.xyz", &wind) == VT_ERROR_INVALID_ARGUMENT &&
                vtv_vector_field_load(engine, "viz-capi-wind.vtk", NULL) == VT_ERROR_INVALID_ARGUMENT,
                "no file, an unknown extension and no output are refused");
            vtv_volume_release(engine, speed);
            vtv_vector_field_release(engine, wind);
            remove("viz-capi-wind.vtk");
        }
        f = fopen("viz-capi-bad.nrrd", "wb");
        if (f) {
            fputs("NRRD0004\ntype: float\ndimension: 3\nsizes: 100 100 100\nencoding: raw\nendian: little\n\n", f);
            fclose(f);
        }
        check(vtv_volume_load(engine, "viz-capi-bad.nrrd", &missing) == VT_ERROR_INVALID_ARGUMENT &&
            strstr(vt_last_error(), "shorter") != NULL, "a truncated NRRD is refused, and vt_last_error says why");
        f = fopen("viz-capi-test.vti", "wb");
        if (f) {
            fputs("<VTKFile type=\"ImageData\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
                  "<ImageData WholeExtent=\"0 1 0 1 0 1\" Origin=\"1 2 3\" Spacing=\"2 2 2\"><Piece Extent=\"0 1 0 1 0 1\">\n"
                  "<PointData Scalars=\"pressure\"><DataArray type=\"Float32\" Name=\"pressure\" format=\"ascii\">\n"
                  "<InformationKey name=\"UNITS_LABEL\" location=\"vtkDataArray\">Pa</InformationKey>\n"
                  "0 1 2 3 4 5 6 7</DataArray></PointData></Piece></ImageData></VTKFile>\n", f);
            fclose(f);
        }
        loaded = 0;
        memset(&vinfo, 0, sizeof(vinfo));
        vinfo.size = sizeof(vinfo);
        check(vtv_volume_load(engine, "viz-capi-test.vti", &loaded) == VT_OK && vtv_volume_get_info(engine, loaded, &vinfo) == VT_OK &&
            vinfo.dims[0] == 2 && vinfo.value_max == 7.0f && fabsf(vinfo.domain_max.z - 5.0f) < 1e-6f,
            "vtv_volume_load reads VTK XML image data (.vti)");
        check(vtv_data_get_quantity(engine, loaded, text, sizeof(text), &length) == VT_OK && strcmp(text, "pressure") == 0 &&
            vtv_data_get_unit(engine, loaded, text, sizeof(text), &length) == VT_OK && strcmp(text, "Pa") == 0,
            "its quantity is the array's name and its unit the array's UNITS_LABEL");
        vtv_volume_release(engine, loaded);
        f = fopen("viz-capi-test.vtr", "wb");
        if (f) {
            /* x steps 1 then 2: resampled at the finer one, 4 points along x. */
            fputs("<VTKFile type=\"RectilinearGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
                  "<RectilinearGrid WholeExtent=\"0 2 0 1 0 1\"><Piece Extent=\"0 2 0 1 0 1\">\n"
                  "<PointData><DataArray type=\"Float32\" Name=\"temp\" format=\"ascii\">0 1 3 0 1 3 0 1 3 0 1 3</DataArray></PointData>\n"
                  "<Coordinates><DataArray type=\"Float32\" format=\"ascii\">0 1 3</DataArray>\n"
                  "<DataArray type=\"Float32\" format=\"ascii\">0 1</DataArray>\n"
                  "<DataArray type=\"Float32\" format=\"ascii\">0 1</DataArray></Coordinates>\n"
                  "</Piece></RectilinearGrid></VTKFile>\n", f);
            fclose(f);
        }
        loaded = 0;
        memset(&vinfo, 0, sizeof(vinfo));
        vinfo.size = sizeof(vinfo);
        check(vtv_volume_load(engine, "viz-capi-test.vtr", &loaded) == VT_OK && vtv_volume_get_info(engine, loaded, &vinfo) == VT_OK &&
            vinfo.dims[0] == 4 && vinfo.dims[1] == 2 && vinfo.value_max == 3.0f && fabsf(vinfo.domain_max.x - 3.0f) < 1e-6f &&
            vtv_data_get_quantity(engine, loaded, text, sizeof(text), &length) == VT_OK && strcmp(text, "temp") == 0,
            "a rectilinear grid (.vtr) is resampled onto a uniform volume");
        vtv_volume_release(engine, loaded);
        f = fopen("viz-capi-test.vts", "wb");
        if (f) {
            fputs("<VTKFile type=\"StructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
                  "<StructuredGrid WholeExtent=\"0 1 0 1 0 1\"><Piece Extent=\"0 1 0 1 0 1\">\n"
                  "<PointData><DataArray type=\"Float32\" Name=\"s\" format=\"ascii\">0 1 0 1 0 1 0 1</DataArray></PointData>\n"
                  "<Points><DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n"
                  "0 0 0 1 0 0 0 1 0 1 1 0 0 0 1 1 0 1 0 1 1 1 1 1</DataArray></Points>\n"
                  "</Piece></StructuredGrid></VTKFile>\n", f);
            fclose(f);
        }
        loaded = 0;
        memset(&vinfo, 0, sizeof(vinfo));
        vinfo.size = sizeof(vinfo);
        check(vtv_volume_load(engine, "viz-capi-test.vts", &loaded) == VT_OK && vtv_volume_get_info(engine, loaded, &vinfo) == VT_OK &&
            vinfo.dims[0] == 3 && vinfo.missing_count == 0 && vinfo.value_max == 1.0f,
            "and so is a curvilinear one (.vts)");
        vtv_volume_release(engine, loaded);
        remove("viz-capi-test.vtr");
        remove("viz-capi-test.vts");
        check(vtv_volume_get_info(engine, 999999, &vinfo) == VT_ERROR_NOT_FOUND, "no info for an unknown volume");
        remove(path);
        remove("viz-capi-test.vti");
        remove("viz-capi-test.xyz");
        remove("viz-capi-bad.nrrd");
    }

    printf("\na colour legend\n");
    {
        /* On the null backend nothing is drawn; what the legend works out is still there to read. */
        vt_entity haze = 0, key = 0;
        vtv_volume pressure = 0;
        vtv_volume_desc pdesc;
        vt_type legendType = 0;
        int32_t shown = -1, ticks = -1, has = -1;
        float lo = -1.0f, hi = -1.0f;
        distance(data, 1.0f);
        pdesc = volumeDesc(data);
        check(vt_type_find("colorLegend", &legendType) == VT_OK, "the engine's schema lists colorLegend");
        check(vtv_volume_create(engine, &pdesc, &pressure) == VT_OK &&
            vtv_data_set_quantity(engine, pressure, "pressure", "Pa") == VT_OK &&
            vt_entity_create(engine, 0, "Haze", &haze) == VT_OK && vt_component_add(engine, haze, "volumeRender") == VT_OK &&
            vtv_entity_set_volume(engine, haze, pressure) == VT_OK &&
            vt_set_bool(engine, haze, property("volumeRender.autoWindow"), 0) == VT_OK &&
            vt_set_float(engine, haze, property("volumeRender.windowMin"), 0.0f) == VT_OK &&
            vt_set_float(engine, haze, property("volumeRender.windowMax"), 250000.0f) == VT_OK,
            "a volume of pressure in Pa, rendered over the window 0 to 250000");
        check(vt_entity_create(engine, 0, "Legend", &key) == VT_OK && vt_component_add(engine, key, "colorLegend") == VT_OK &&
            vt_update(engine, dt) == VT_OK && vt_get_bool(engine, key, property("colorLegend.shown"), &shown) == VT_OK &&
            shown == 0, "a legend with no source shows nothing");
        check(vt_set_entity(engine, key, property("colorLegend.source"), haze) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_update(engine, dt) == VT_OK && vt_get_bool(engine, key, property("colorLegend.shown"), &shown) == VT_OK &&
            shown == 1, "pointed at the volume's entity, it is shown");
        check(vt_get_float(engine, key, property("colorLegend.rangeMin"), &lo) == VT_OK &&
            vt_get_float(engine, key, property("colorLegend.rangeMax"), &hi) == VT_OK && lo == 0.0f && hi == 250000.0f,
            "its range is the volume's window");
        check(vt_get_string(engine, key, property("colorLegend.caption"), text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "pressure (x10^3 Pa)") == 0, "its title is the quantity, the labels' common exponent and the unit");
        check(vt_get_string(engine, key, property("colorLegend.tickLabels"), text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "0 50 100 150 200 250") == 0 && vt_get_int(engine, key, property("colorLegend.ticks"), &ticks) == VT_OK &&
            ticks == 6, "its ticks are round numbers, in thousands");
        check(vt_get_bool(engine, key, property("colorLegend.hasText"), &has) == VT_OK && has == 0, "with no font it has no text");
        check(vt_set_string(engine, key, property("colorLegend.title"), "p") == VT_OK &&
            vt_set_float(engine, haze, property("volumeRender.windowMax"), 2.0f) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_update(engine, dt) == VT_OK &&
            vt_get_string(engine, key, property("colorLegend.caption"), text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "p (Pa)") == 0 &&
            vt_get_string(engine, key, property("colorLegend.tickLabels"), text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "0.0 0.5 1.0 1.5 2.0") == 0, "a title of its own and a new window: it follows its source");
        check(vt_set_entity(engine, key, property("colorLegend.source"), plain) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_get_bool(engine, key, property("colorLegend.shown"), &shown) == VT_OK && shown == 0,
            "pointed at an entity that colours nothing, it is hidden");
        check(vt_component_has(engine, key, "screen", &has) == VT_OK && has == 1 &&
            vt_component_remove(engine, key, "colorLegend") == VT_OK &&
            vt_component_has(engine, key, "screen", &has) == VT_OK && has == 0,
            "it made its entity a screen, and its removal takes the screen component with it");
        vt_component_remove(engine, haze, "volumeRender");
        vtv_volume_release(engine, pressure);
    }

    printf("\nseveral volumes in one march\n");
    {
        vt_entity storm = 0, key = 0;
        vtv_volume cloud = 0, rain = 0;
        vtv_volume_desc cdesc;
        vtv_channel_look look;
        int32_t count = -1;
        distance(data, 1.0f);
        cdesc = volumeDesc(data);
        memset(&look, 0, sizeof(look));
        look.size = sizeof(look);
        check(vtv_volume_create(engine, &cdesc, &cloud) == VT_OK && vtv_volume_create(engine, &cdesc, &rain) == VT_OK &&
            vtv_data_set_quantity(engine, rain, "rain", "g/kg") == VT_OK &&
            vt_entity_create(engine, 0, "Storm", &storm) == VT_OK && vt_component_add(engine, storm, "volumeRender") == VT_OK &&
            vtv_entity_set_volume(engine, storm, cloud) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_get_int(engine, storm, property("volumeRender.channelCount"), &count) == VT_OK && count == 0,
            "a volumeRender of one volume has no channels");
        check(vtv_volume_render_set_channel(engine, storm, 2, rain) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_get_int(engine, storm, property("volumeRender.channelCount"), &count) == VT_OK && count == 1,
            "a second volume as channel 2 is mixed in");
        check(vtv_volume_render_get_channel_look(engine, storm, 2, &look) == VT_OK && look.enabled == 1 &&
            look.transfer_function != NULL && look.auto_window == 1 && look.density == 4.0f, "its look as it starts");
        look.transfer_function = "plasma";
        look.isosurface = 1;
        look.isovalue = 0.75f;
        look.iso_color = (vt_color){0.1f, 0.2f, 0.3f, 2.0f};
        look.opacity_from = 1;
        look.density = 9.0f;
        look.auto_window = 0;
        look.window_min = 0.0f;
        look.window_max = 250000.0f;
        check(vtv_volume_render_set_channel_look(engine, storm, 2, &look) == VT_OK &&
            vtv_volume_render_get_channel_look(engine, storm, 2, &look) == VT_OK && strcmp(look.transfer_function, "plasma") == 0 &&
            look.opacity_from == 1 && look.density == 9.0f && look.window_max == 250000.0f && look.isosurface == 1 &&
            look.isovalue == 0.75f && look.iso_color.g == 0.2f && look.iso_color.a == 1.0f,
            "a look set is the look read (its isosurface's opacity kept to 0 to 1)");
        check(vt_entity_create(engine, 0, "Key", &key) == VT_OK && vt_component_add(engine, key, "colorLegend") == VT_OK &&
            vt_set_entity(engine, key, property("colorLegend.source"), storm) == VT_OK &&
            vt_set_int(engine, key, property("colorLegend.channel"), 2) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_get_string(engine, key, property("colorLegend.caption"), text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "rain (x10^3 g/kg)") == 0, "a legend for the channel: its quantity, unit and window");
        look.enabled = 0;
        check(vtv_volume_render_set_channel_look(engine, storm, 2, &look) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_get_int(engine, storm, property("volumeRender.channelCount"), &count) == VT_OK && count == 0,
            "a channel not enabled is not mixed in");
        look.enabled = 1;
        check(vtv_volume_render_set_channel_look(engine, storm, 2, &look) == VT_OK &&
            vt_set_text(engine, storm, property("volumeRender.mode"), "maximum") == VT_OK &&
            vt_get_int(engine, storm, property("volumeRender.channelCount"), &count) == VT_OK && count == 0 &&
            vt_set_text(engine, storm, property("volumeRender.mode"), "composite") == VT_OK &&
            vt_get_int(engine, storm, property("volumeRender.channelCount"), &count) == VT_OK && count == 1,
            "the maximum mode draws the first volume alone");
        look.transfer_function = "no such preset";
        check(vtv_volume_render_set_channel_look(engine, storm, 2, &look) == VT_ERROR_INVALID_ARGUMENT &&
            vtv_volume_render_set_channel(engine, storm, 0, rain) == VT_ERROR_INVALID_ARGUMENT &&
            vtv_volume_render_set_channel(engine, storm, VTV_MAX_CHANNELS + 1, rain) == VT_ERROR_INVALID_ARGUMENT &&
            vtv_volume_render_set_channel(engine, storm, 1, 987654321u) == VT_ERROR_NOT_FOUND &&
            vtv_volume_render_set_channel(engine, key, 1, rain) == VT_ERROR_NO_TARGET,
            "an unknown preset, a channel out of range, no such volume and no volumeRender are refused");
        check(vtv_volume_render_set_channel(engine, storm, 2, 0) == VT_OK &&
            vt_get_int(engine, storm, property("volumeRender.channelCount"), &count) == VT_OK && count == 0,
            "volume 0 takes the channel away");
        vt_entity_destroy(engine, key);
        vt_component_remove(engine, storm, "volumeRender");
        vtv_volume_release(engine, cloud);
        vtv_volume_release(engine, rain);
    }

    printf("\naxes on a volume's box\n");
    {
        /* On the null backend nothing is drawn; what the axes work out is still there to read. */
        vt_entity cloud = 0, frame = 0;
        vtv_volume density = 0;
        vtv_volume_desc ddesc;
        vt_type axesType = 0;
        int32_t shown = -1, has = -1, edge = 0;
        distance(data, 1.0f);
        ddesc = volumeDesc(data);
        check(vt_type_find("volumeAxes", &axesType) == VT_OK, "the engine's schema lists volumeAxes");
        check(vtv_volume_create(engine, &ddesc, &density) == VT_OK &&
            vtv_data_set_axis(engine, density, 0, "x", "Angstrom") == VT_OK &&
            vtv_data_set_axis(engine, density, 2, NULL, "nm") == VT_OK &&
            vtv_data_get_axis_unit(engine, density, 0, text, sizeof(text), &length) == VT_OK && strcmp(text, "Angstrom") == 0 &&
            vtv_data_get_axis_name(engine, density, 2, text, sizeof(text), &length) == VT_OK && length == 0,
            "a volume's axes are named and given units, each alone or both");
        {
            const double place[3] = {536800.0804, 6295798.1206, 12.5};
            const double bad[3] = {0.0, NAN, 0.0};
            double got[3] = {1.0, 1.0, 1.0};
            check(vtv_data_get_origin(engine, density, got) == VT_OK && got[0] == 0.0 && got[1] == 0.0 && got[2] == 0.0 &&
                vtv_data_set_origin(engine, density, place) == VT_OK && vtv_data_get_origin(engine, density, got) == VT_OK &&
                got[0] == place[0] && got[1] == place[1] && got[2] == place[2],
                "a volume's origin is zero until set, then read back in doubles to the last digit");
            check(vtv_data_set_origin(engine, density, bad) == VT_ERROR_INVALID_ARGUMENT &&
                vtv_data_set_origin(engine, density, NULL) == VT_ERROR_INVALID_ARGUMENT &&
                vtv_data_set_origin(engine, 987654321u, place) == VT_ERROR_NOT_FOUND &&
                vtv_data_get_origin(engine, density, got) == VT_OK && got[1] == place[1],
                "an origin that is not a number, or no such data, is refused and nothing changes");
            check(vtv_volume_update(engine, density, &ddesc) == VT_OK && vtv_data_get_origin(engine, density, got) == VT_OK &&
                got[0] == place[0] && got[1] == place[1] && got[2] == place[2],
                "new samples leave the origin where it was set");
            got[0] = got[1] = got[2] = 0.0;
            vtv_data_set_origin(engine, density, got);
        }
        check(vtv_data_set_axis(engine, density, 3, "w", "") == VT_ERROR_INVALID_ARGUMENT &&
            vtv_data_set_axis(engine, 987654321u, 0, "x", "") == VT_ERROR_NOT_FOUND, "a fourth axis, or no such volume, is refused");
        check(vt_entity_create(engine, 0, "Cloud", &cloud) == VT_OK && vt_component_add(engine, cloud, "volumeRender") == VT_OK &&
            vtv_entity_set_volume(engine, cloud, density) == VT_OK &&
            vt_entity_create(engine, 0, "Axes", &frame) == VT_OK && vt_component_add(engine, frame, "volumeAxes") == VT_OK &&
            vt_update(engine, dt) == VT_OK && vt_get_bool(engine, frame, property("volumeAxes.shown"), &shown) == VT_OK &&
            shown == 0, "axes with no source show nothing");
        check(vt_set_entity(engine, frame, property("volumeAxes.source"), cloud) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_get_bool(engine, frame, property("volumeAxes.shown"), &shown) == VT_OK && shown == 1, "pointed at the volume's entity, they are shown");
        check(vt_get_string(engine, frame, property("volumeAxes.captionX"), text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "x (Angstrom)") == 0 &&
            vt_get_string(engine, frame, property("volumeAxes.captionY"), text, sizeof(text), &length) == VT_OK && strcmp(text, "y") == 0 &&
            vt_get_string(engine, frame, property("volumeAxes.captionZ"), text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "z (nm)") == 0, "titled with the volume's names and units, or x, y, z");
        check(vt_get_string(engine, frame, property("volumeAxes.tickLabelsX"), text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "-1.0 -0.5 0.0 0.5 1.0") == 0, "ticked at round numbers of the volume's box");
        check(vt_set_string(engine, frame, property("volumeAxes.titleY"), "depth") == VT_OK &&
            vt_set_int(engine, frame, property("volumeAxes.tickCount"), 3) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_get_string(engine, frame, property("volumeAxes.captionY"), text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "depth") == 0 &&
            vt_get_string(engine, frame, property("volumeAxes.tickLabelsY"), text, sizeof(text), &length) == VT_OK &&
            strcmp(text, "-1 0 1") == 0, "a title of its own and fewer ticks");
        {
            /* The box stays -1 to 1; its place in the data's coordinates moves the labels. */
            const double place[3] = {1000.0, 0.0, 2500000.0};
            const double zero[3] = {0.0, 0.0, 0.0};
            check(vtv_data_set_origin(engine, density, place) == VT_OK && vt_update(engine, dt) == VT_OK &&
                vt_get_string(engine, frame, property("volumeAxes.tickLabelsX"), text, sizeof(text), &length) == VT_OK &&
                strcmp(text, "999 1000 1001") == 0 &&
                vt_get_string(engine, frame, property("volumeAxes.tickLabelsY"), text, sizeof(text), &length) == VT_OK &&
                strcmp(text, "-1 0 1") == 0,
                "a volume with an origin: the ticks are labelled in the data's own coordinates");
            check(vt_get_string(engine, frame, property("volumeAxes.tickLabelsZ"), text, sizeof(text), &length) == VT_OK &&
                strcmp(text, "2.499999 2.500000 2.500001") == 0 &&
                vt_get_string(engine, frame, property("volumeAxes.captionZ"), text, sizeof(text), &length) == VT_OK &&
                strstr(text, "10^6") != NULL,
                "far off, a power of a thousand goes to the caption and the labels keep the digits that differ");
            check(vtv_data_set_origin(engine, density, zero) == VT_OK && vt_update(engine, dt) == VT_OK &&
                vt_get_string(engine, frame, property("volumeAxes.tickLabelsX"), text, sizeof(text), &length) == VT_OK &&
                strcmp(text, "-1 0 1") == 0, "and back at zero they are the box's again");
        }
        check(vt_set_bool(engine, frame, property("volumeAxes.showY"), 0) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_get_int(engine, frame, property("volumeAxes.edgeY"), &edge) == VT_OK && edge == -1 &&
            vt_get_int(engine, frame, property("volumeAxes.edgeX"), &edge) == VT_OK && edge == 0 &&
            vt_set_bool(engine, frame, property("volumeAxes.showY"), 1) == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_get_int(engine, frame, property("volumeAxes.edgeY"), &edge) == VT_OK && edge == 0,
            "an axis switched off is not drawn and the others stay");
        check(vt_get_int(engine, frame, property("volumeAxes.edgeX"), &edge) == VT_OK && edge == 0 &&
            vt_get_bool(engine, frame, property("volumeAxes.hasText"), &has) == VT_OK && has == 0,
            "with no camera the axes are at the box's low corner; with no font there is no text");
        check(vt_component_remove(engine, cloud, "volumeRender") == VT_OK && vt_update(engine, dt) == VT_OK &&
            vt_get_bool(engine, frame, property("volumeAxes.shown"), &shown) == VT_OK && shown == 0 &&
            vt_component_remove(engine, frame, "volumeAxes") == VT_OK, "a source that lost its data has no axes");
        vtv_volume_release(engine, density);
    }

    printf("\nvector fields and streamlines\n");
    {
        float* vectors = (float*)malloc(sizeof(float) * 3 * N * N * N);
        vt_entity lines = 0;
        vtv_vector_field swirl = 0, gappy = 0, unused = 0;
        vtv_vector_field_desc fdesc;
        const vt_vec3 seed = {0.5f, 0.0f, 0.0f};
        vt_vec3 c, h;
        int all = 0;

        rotation(vectors, 1.0f, 2.0f);
        fdesc = fieldDesc(vectors);
        check(vt_type_find("streamlines", &type) == VT_OK, "the engine's schema lists streamlines");
        check(vtv_vector_field_create(engine, &fdesc, &swirl) == VT_OK && swirl != 0, "a rotation field is uploaded");
        check(vt_entity_create(engine, 0, "Lines", &lines) == VT_OK &&
            vt_component_add(engine, lines, "streamlines") == VT_OK &&
            vtv_streamlines_set_field(engine, lines, swirl) == VT_OK, "an entity's streamlines trace through it");
        check(vtv_streamlines_set_seeds(engine, lines, &seed, 1) == VT_OK && vt_update(engine, dt) == VT_OK &&
            intProperty(engine, lines, "streamlines.lineCount") == 1 &&
            intProperty(engine, lines, "streamlines.vertexCount") > 300, "one given seed traces one line");
        check(vt_entity_bounds(engine, lines, &c, &h) == VT_OK && fabsf(c.x) < 0.02f && fabsf(c.y) < 0.02f &&
            fabsf(h.x - 0.5f) < 0.02f && fabsf(h.y - 0.5f) < 0.02f && h.z < 0.02f,
            "it is the circle of radius 0.5 about the z axis, drawn as a thin tube");
        check(fabsf(floatProperty(engine, lines, "streamlines.lineSpeedMin") - 0.5f) < 0.01f &&
            fabsf(floatProperty(engine, lines, "streamlines.lineSpeedMax") - 0.5f) < 0.01f,
            "along it the speed is the radius");

        rotation(vectors, 2.0f, 2.0f);
        check(vtv_data_set_quantity(engine, swirl, "velocity", "m/s") == VT_OK, "a vector field is named as a volume is");
        check(vtv_vector_field_update(engine, swirl, &fdesc) == VT_OK && vt_update(engine, dt) == VT_OK &&
            fabsf(floatProperty(engine, lines, "streamlines.lineSpeedMax") - 1.0f) < 0.02f,
            "vtv_vector_field_update retraces: twice the speed");
        check(vtv_data_get_quantity(engine, swirl, text, sizeof(text), &length) == VT_OK && strcmp(text, "velocity") == 0 &&
            vtv_data_get_unit(engine, swirl, text, sizeof(text), &length) == VT_OK && strcmp(text, "m/s") == 0,
            "and keeps its quantity and unit through the update");
        {
            vt_entity key = 0;
            int32_t shown = -1;
            float hi = -1.0f;
            check(vt_entity_create(engine, 0, "LineLegend", &key) == VT_OK &&
                vt_component_add(engine, key, "colorLegend") == VT_OK &&
                vt_set_entity(engine, key, property("colorLegend.source"), lines) == VT_OK && vt_update(engine, dt) == VT_OK &&
                vt_update(engine, dt) == VT_OK &&
                vt_get_string(engine, key, property("colorLegend.caption"), text, sizeof(text), &length) == VT_OK &&
                strcmp(text, "speed (m/s)") == 0 &&
                vt_get_float(engine, key, property("colorLegend.rangeMax"), &hi) == VT_OK && fabsf(hi - 1.0f) < 0.02f,
                "a legend for the streamlines: speed, in the field's unit, up to the lines' fastest");
            check(vt_set_text(engine, lines, property("streamlines.colorBy"), "time") == VT_OK && vt_update(engine, dt) == VT_OK &&
                vt_update(engine, dt) == VT_OK &&
                vt_get_string(engine, key, property("colorLegend.caption"), text, sizeof(text), &length) == VT_OK &&
                strcmp(text, "time") == 0, "coloured by time, it says time");
            check(vt_set_text(engine, lines, property("streamlines.colorBy"), "solid") == VT_OK && vt_update(engine, dt) == VT_OK &&
                vt_update(engine, dt) == VT_OK && vt_get_bool(engine, key, property("colorLegend.shown"), &shown) == VT_OK &&
                shown == 0, "and lines in one colour need no legend");
            check(vt_set_text(engine, lines, property("streamlines.colorBy"), "speed") == VT_OK &&
                vt_entity_destroy(engine, key) == VT_OK && vt_update(engine, dt) == VT_OK,
                "(the legend's entity destroyed, with what it drew)");
        }
        check(vt_set_float(engine, lines, property("streamlines.radius"), 0.02f) == VT_OK &&
            vt_set_text(engine, lines, property("streamlines.colorBy"), "solid") == VT_OK &&
            vt_set_text(engine, lines, property("streamlines.transferFunction"), "plasma") == VT_OK &&
            vt_update(engine, dt) == VT_OK && vt_entity_bounds(engine, lines, &c, &h) == VT_OK &&
            fabsf(h.z - 0.04f) < 0.01f, "the look is set by property: the radius widens the tube");

        {
            /* The x coordinate over the field's box, as a volume: the circle of radius 0.5 meets
             * every x from -0.5 to 0.5. */
            float* xs = (float*)malloc(sizeof(float) * N * N * N);
            vtv_volume_desc xdesc;
            vtv_volume tint = 0;
            int x, y, z;
            for (z = 0; z < N; ++z) {
                for (y = 0; y < N; ++y) {
                    for (x = 0; x < N; ++x) {
                        xs[((size_t)z * N + y) * N + x] = -1.0f + 2.0f * (float)x / (float)(N - 1);
                    }
                }
            }
            memset(&xdesc, 0, sizeof(xdesc));
            xdesc.size = sizeof(xdesc);
            xdesc.dims[0] = xdesc.dims[1] = xdesc.dims[2] = N;
            xdesc.data = xs;
            xdesc.count = (size_t)N * N * N;
            xdesc.domain_min.x = xdesc.domain_min.y = xdesc.domain_min.z = -1.0f;
            xdesc.domain_max.x = xdesc.domain_max.y = xdesc.domain_max.z = 1.0f;
            check(vtv_volume_create(engine, &xdesc, &tint) == VT_OK &&
                vtv_entity_set_color_volume(engine, lines, tint) == VT_OK &&
                vt_set_text(engine, lines, property("streamlines.colorBy"), "volume") == VT_OK &&
                vt_update(engine, dt) == VT_OK, "vtv_entity_set_color_volume and colorBy volume colour the lines by a volume");
            check(fabsf(floatProperty(engine, lines, "streamlines.lineValueMin") + 0.5f) < 0.02f &&
                fabsf(floatProperty(engine, lines, "streamlines.lineValueMax") - 0.5f) < 0.02f,
                "lineValueMin and lineValueMax are the volume's range along them (x from -0.5 to 0.5)");
            check(vtv_volume_release(engine, tint) == VT_OK && vt_update(engine, dt) == VT_OK &&
                vtv_entity_set_color_volume(engine, lines, tint) == VT_ERROR_NOT_FOUND,
                "released, the lines keep it; it cannot be given again");
            check(vtv_entity_set_color_volume(engine, plain, 0) == VT_ERROR_NO_TARGET,
                "an entity with no traced lines is VT_ERROR_NO_TARGET");
            check(vtv_entity_set_color_volume(engine, lines, 0) == VT_OK &&
                vt_set_text(engine, lines, property("streamlines.colorBy"), "solid") == VT_OK, "0 takes it away");
            free(xs);
        }

        printf("\nselections\n");
        {
            /* Two circles about the z axis, radius 0.25 (seed 0) and 0.75 (seed 1), as tubes of
             * radius 0.04 (0.02 of the box's longest side, 2). A tube is six-sided, and across z
             * it is measured flat to flat: 0.866 of its radius, so 0.035 here. */
            const vt_vec3 two[2] = {{0.25f, 0.0f, 0.0f}, {0.75f, 0.0f, 0.0f}};
            const uint32_t zero = 0, one = 1;
            const uint32_t both[2] = {1, 0};
            vtv_selection picked = 0, unused = 0;
            uint32_t got[4] = {9, 9, 9, 9};
            uint32_t index = 9;
            size_t count = 99;
            int32_t found = -1;
            check(vtv_streamlines_set_seeds(engine, lines, two, 2) == VT_OK && vt_update(engine, dt) == VT_OK &&
                intProperty(engine, lines, "streamlines.lineCount") == 2 &&
                intProperty(engine, lines, "streamlines.drawnLineCount") == 2 &&
                vt_entity_bounds(engine, lines, &c, &h) == VT_OK && fabsf(h.x - 0.79f) < 0.02f && fabsf(h.z - 0.035f) < 0.005f,
                "two circles, both drawn: the larger sets the bounds");
            check(intProperty(engine, lines, "streamlines.endsClosed") == 1 &&
                intProperty(engine, lines, "streamlines.endsStepLimit") == 2 &&
                intProperty(engine, lines, "streamlines.endsLeftDomain") == 0,
                "why they end: the small circle closes, the large one runs out of steps both ways");
            check(vtv_entity_lines_ending(engine, lines, VTV_LINE_END_CLOSED, got, 4, &count) == VT_OK && count == 1 && got[0] == 0 &&
                vtv_entity_lines_ending(engine, lines, VTV_LINE_END_STEP_LIMIT, got, 4, &count) == VT_OK && count == 1 &&
                got[0] == 1 && vtv_entity_lines_ending(engine, lines, VTV_LINE_END_LEFT_DOMAIN, NULL, 0, &count) == VT_OK &&
                count == 0, "vtv_entity_lines_ending says which lines, by seed index");
            check(vtv_entity_lines_ending(engine, lines, (vtv_line_end)0, got, 4, &count) == VT_ERROR_INVALID_ARGUMENT &&
                vtv_entity_lines_ending(engine, plain, VTV_LINE_END_CLOSED, got, 4, &count) == VT_ERROR_NO_TARGET,
                "an unknown reason is refused, and an entity with no traced lines is VT_ERROR_NO_TARGET");
            check(vtv_selection_create(engine, &picked) == VT_OK && picked != 0 &&
                vtv_selection_get(engine, picked, VTV_SELECTED, NULL, 0, &count) == VT_OK && count == 0,
                "a selection starts empty");
            check(vtv_entity_set_selection(engine, lines, picked) == VT_OK && vt_update(engine, dt) == VT_OK &&
                intProperty(engine, lines, "streamlines.drawnLineCount") == 2, "given to the lines, an empty one changes nothing");

            check(vtv_selection_set_filter(engine, picked, 7, &one, 1) == VT_OK && vt_update(engine, dt) == VT_OK &&
                intProperty(engine, lines, "streamlines.drawnLineCount") == 1 &&
                intProperty(engine, lines, "streamlines.lineCount") == 2 &&
                vt_entity_bounds(engine, lines, &c, &h) == VT_OK && fabsf(h.x - 0.29f) < 0.02f,
                "a source filters line 1 out: it is traced still, and not drawn (the bounds are the small circle's)");
            check(vtv_selection_set_filter(engine, picked, 8, both, 2) == VT_OK &&
                vtv_selection_set_filter(engine, picked, 8, &zero, 1) == VT_OK &&
                vtv_selection_set_filter(engine, picked, 8, NULL, 0) == VT_OK &&
                vtv_selection_get(engine, picked, VTV_FILTERED, got, 4, &count) == VT_OK && count == 1 && got[0] == 1,
                "another source filters, changes and withdraws its own filter; the first one's stays");
            check(vtv_entity_line_at(engine, lines, (vt_vec3){0.74f, 0.0f, 0.0f}, &found, &index) == VT_OK && found == 1 &&
                index == 0, "the line nearest a point on the filtered circle is the other one: what is not drawn is not picked");
            check(vtv_selection_set_filter(engine, picked, 7, NULL, 0) == VT_OK && vt_update(engine, dt) == VT_OK &&
                intProperty(engine, lines, "streamlines.drawnLineCount") == 2 &&
                vt_entity_bounds(engine, lines, &c, &h) == VT_OK && fabsf(h.x - 0.79f) < 0.02f, "its filter withdrawn, both are drawn");
            check(vtv_entity_line_at(engine, lines, (vt_vec3){0.74f, 0.0f, 0.0f}, &found, &index) == VT_OK && found == 1 &&
                index == 1 && vtv_entity_line_at(engine, lines, (vt_vec3){0.0f, 0.27f, 0.3f}, &found, &index) == VT_OK &&
                index == 0, "vtv_entity_line_at: the line passing nearest a point, by its seed's index");

            check(vtv_selection_set(engine, picked, VTV_HIGHLIGHTED, &zero, 1) == VT_OK && vt_update(engine, dt) == VT_OK &&
                vt_entity_bounds(engine, lines, &c, &h) == VT_OK && fabsf(h.z - 1.8f * 0.035f) < 0.005f,
                "a highlighted line is drawn thicker (1.8 times, by default)");
            check(vt_set_float(engine, lines, property("streamlines.highlightScale"), 3.0f) == VT_OK &&
                vt_update(engine, dt) == VT_OK && vt_entity_bounds(engine, lines, &c, &h) == VT_OK && fabsf(h.z - 3.0f * 0.035f) < 0.005f,
                "by highlightScale");
            check(vtv_selection_set(engine, picked, VTV_HIGHLIGHTED, NULL, 0) == VT_OK && vt_update(engine, dt) == VT_OK &&
                vt_entity_bounds(engine, lines, &c, &h) == VT_OK && fabsf(h.z - 0.035f) < 0.005f, "and as it was once the highlight goes");
            check(vtv_selection_set(engine, picked, VTV_SELECTED, both, 2) == VT_OK &&
                vtv_selection_get(engine, picked, VTV_SELECTED, got, 4, &count) == VT_OK && count == 2 && got[0] == 0 && got[1] == 1 &&
                vtv_selection_get(engine, picked, VTV_SELECTED, got, 1, &count) == VT_ERROR_BUFFER_TOO_SMALL && count == 2,
                "selected indices read back in order; a buffer too small is said so, with the count");
            check(vtv_selection_set(engine, picked, VTV_SELECTED, &one, 1) == VT_OK && vt_update(engine, dt) == VT_OK &&
                intProperty(engine, lines, "streamlines.drawnLineCount") == 2,
                "with one line selected the other is still drawn (muted, which the null backend cannot show)");

            check(vtv_selection_set(engine, picked, VTV_FILTERED, &one, 1) == VT_ERROR_INVALID_ARGUMENT &&
                vtv_selection_set(engine, picked, VTV_SELECTED, NULL, 2) == VT_ERROR_INVALID_ARGUMENT &&
                vtv_selection_set(engine, 999999, VTV_SELECTED, &one, 1) == VT_ERROR_NOT_FOUND,
                "filtered is not set whole, a count needs indices, and an unknown selection is not found");
            check(vtv_entity_set_selection(engine, plain, picked) == VT_ERROR_NO_TARGET &&
                vtv_entity_line_at(engine, plain, (vt_vec3){0, 0, 0}, &found, &index) == VT_ERROR_NO_TARGET,
                "an entity with no traced lines is VT_ERROR_NO_TARGET");
            check(vtv_selection_release(engine, picked) == VT_OK && vt_update(engine, dt) == VT_OK &&
                vtv_selection_get(engine, picked, VTV_SELECTED, NULL, 0, &count) == VT_ERROR_NOT_FOUND &&
                intProperty(engine, lines, "streamlines.drawnLineCount") == 2, "released, it is gone for the caller; the lines keep it");
            check(vtv_entity_set_selection(engine, lines, 0) == VT_OK && vt_update(engine, dt) == VT_OK, "0 takes it from the lines");
            (void)unused;
        }

        check(vtv_streamlines_set_seeds(engine, lines, NULL, 0) == VT_OK &&
            vt_set_int(engine, lines, property("streamlines.seedCount"), 50) == VT_OK && vt_update(engine, dt) == VT_OK,
            "with no seeds given, seedCount seeds the box");
        all = intProperty(engine, lines, "streamlines.lineCount");
        check(all >= 45 && all <= 50, "one line per seed, but for seeds where the field vanishes");
        check(vt_set_vec3(engine, lines, property("streamlines.seedMin"), (vt_vec3){0.5f, 0.5f, 0.5f}) == VT_OK &&
            vt_set_vec3(engine, lines, property("streamlines.seedMax"), (vt_vec3){1.0f, 1.0f, 0.5f}) == VT_OK &&
            vt_update(engine, dt) == VT_OK && vt_entity_bounds(engine, lines, &c, &h) == VT_OK && fabsf(c.z) < 0.03f &&
            h.z < 0.05f, "a seed box flat in z seeds the plane z = 0, and the lines stay in it");

        rotation(vectors, 1.0f, 0.0f);
        check(vtv_vector_field_create(engine, &fdesc, &gappy) == VT_OK && vtv_streamlines_set_field(engine, lines, gappy) == VT_OK &&
            vtv_streamlines_set_seeds(engine, lines, &seed, 1) == VT_OK && vt_update(engine, dt) == VT_OK &&
            intProperty(engine, lines, "streamlines.lineCount") == 0, "a seed where the field holds no number traces nothing");
        {
            const vt_vec3 west = {-0.5f, 0.0f, 0.0f};
            check(vtv_streamlines_set_seeds(engine, lines, &west, 1) == VT_OK && vt_update(engine, dt) == VT_OK &&
                intProperty(engine, lines, "streamlines.lineCount") == 1 && vt_entity_bounds(engine, lines, &c, &h) == VT_OK &&
                c.x + h.x < 0.1f, "a line stops where the data does: it never crosses into x > 0");
        }

        check(vtv_vector_field_release(engine, gappy) == VT_OK && vt_update(engine, dt) == VT_OK &&
            intProperty(engine, lines, "streamlines.lineCount") == 1, "a released field still traces while in use");
        fdesc.count -= 1;
        check(vtv_vector_field_create(engine, &fdesc, &unused) == VT_ERROR_INVALID_ARGUMENT,
            "a desc whose count is not three per sample is refused");
        fdesc.count += 1;
        check(vtv_vector_field_update(engine, gappy, &fdesc) == VT_ERROR_NOT_FOUND, "a released field is gone");
        check(vtv_streamlines_set_field(engine, plain, swirl) == VT_ERROR_NO_TARGET &&
            vtv_streamlines_set_seeds(engine, plain, &seed, 1) == VT_ERROR_NO_TARGET, "an entity without streamlines is told so");
        check(vtv_streamlines_set_seeds(engine, lines, NULL, 3) == VT_ERROR_INVALID_ARGUMENT, "seeds without points are refused");
        check(vtv_streamlines_set_field(engine, lines, 0) == VT_OK && vt_update(engine, dt) == VT_OK &&
            intProperty(engine, lines, "streamlines.lineCount") == 0, "no field draws nothing");
        check(vt_component_remove(engine, lines, "streamlines") == VT_OK, "streamlines are removed by name");
        {
            /* A line integral convolution of the field, and its speed, as volumes of their own. */
            vtv_volume streaks = 0, speed = 0, fine = 0;
            vtv_volume_info info;
            vtv_lic_desc lic;
            vt_entity cloud = 0;
            int32_t has = -1;
            memset(&info, 0, sizeof(info));
            info.size = sizeof(info);
            memset(&lic, 0, sizeof(lic));
            lic.size = sizeof(lic);
            check(vtv_vector_field_lic(engine, swirl, NULL, &streaks) == VT_OK && streaks != 0 &&
                vtv_volume_get_info(engine, streaks, &info) == VT_OK && info.dims[0] == N && info.dims[2] == N &&
                info.value_min >= 0.0f && info.value_max <= 1.0f && info.value_max - info.value_min > 0.5f &&
                info.domain_min.x == -1.0f && info.domain_max.z == 1.0f,
                "a field's line integral convolution: a volume of 0 to 1 over the field's box");
            check(vtv_vector_field_speed(engine, swirl, &speed) == VT_OK &&
                vtv_data_get_quantity(engine, speed, text, sizeof(text), &length) == VT_OK && strcmp(text, "speed") == 0 &&
                vtv_volume_get_info(engine, speed, &info) == VT_OK && info.dims[1] == N && info.value_min >= 0.0f &&
                info.value_max > info.value_min, "and its speed, named so");
            check(vtv_data_set_axis(engine, swirl, 0, "east", "km") == VT_OK && vtv_data_set_axis(engine, swirl, 2, "", "hPa") == VT_OK &&
                vtv_data_get_axis_name(engine, swirl, 0, text, sizeof(text), &length) == VT_OK && strcmp(text, "east") == 0 &&
                vtv_data_get_axis_unit(engine, swirl, 2, text, sizeof(text), &length) == VT_OK && strcmp(text, "hPa") == 0 &&
                vtv_data_set_axis(engine, swirl, 3, "w", "") == VT_ERROR_INVALID_ARGUMENT,
                "a vector field's axes are named and given units as a volume's are");
            {
                vt_entity frame = 0, traced = 0;
                check(vt_entity_create(engine, 0, "Traced", &traced) == VT_OK &&
                    vt_component_add(engine, traced, "streamlines") == VT_OK &&
                    vtv_streamlines_set_field(engine, traced, swirl) == VT_OK &&
                    vt_entity_create(engine, 0, "Axes", &frame) == VT_OK && vt_component_add(engine, frame, "volumeAxes") == VT_OK &&
                    vt_set_entity(engine, frame, property("volumeAxes.source"), traced) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vt_get_string(engine, frame, property("volumeAxes.captionX"), text, sizeof(text), &length) == VT_OK &&
                    strcmp(text, "east (km)") == 0 &&
                    vt_get_string(engine, frame, property("volumeAxes.captionZ"), text, sizeof(text), &length) == VT_OK &&
                    strcmp(text, "z (hPa)") == 0, "axes on the streamlines are titled with the field's");
                vt_entity_destroy(engine, frame);
                vt_entity_destroy(engine, traced);
            }
            lic.dims[0] = 20;
            lic.dims[1] = 16;
            lic.dims[2] = 12;
            lic.steps = 6;
            lic.seed = 3;
            check(vtv_vector_field_lic(engine, swirl, &lic, &fine) == VT_OK && vtv_volume_get_info(engine, fine, &info) == VT_OK &&
                info.dims[0] == 20 && info.dims[1] == 16 && info.dims[2] == 12, "with a sample count of its own");
            check(vtv_data_get_axis_name(engine, fine, 0, text, sizeof(text), &length) == VT_OK && strcmp(text, "east") == 0 &&
                vtv_data_get_axis_unit(engine, fine, 0, text, sizeof(text), &length) == VT_OK && strcmp(text, "km") == 0,
                "a volume made from the field has the field's axes");
            lic.dims[0] = 1;
            check(vtv_vector_field_lic(engine, swirl, &lic, &fine) == VT_ERROR_INVALID_ARGUMENT &&
                vtv_vector_field_lic(engine, 987654321u, NULL, &fine) == VT_ERROR_NOT_FOUND &&
                vtv_vector_field_speed(engine, streaks, &fine) == VT_ERROR_NOT_FOUND,
                "a result one sample thick, no such field, or a volume for a field, is refused");
            check(vt_entity_create(engine, 0, "Flow", &cloud) == VT_OK && vt_component_add(engine, cloud, "volumeRender") == VT_OK &&
                vtv_entity_set_volume(engine, cloud, speed) == VT_OK &&
                vt_get_bool(engine, cloud, property("volumeRender.hasDetail"), &has) == VT_OK && has == 0 &&
                vtv_volume_render_set_detail(engine, cloud, streaks) == VT_OK &&
                vt_get_bool(engine, cloud, property("volumeRender.hasDetail"), &has) == VT_OK && has == 1,
                "the speed rendered with the streaks as its detail");
            check(vtv_volume_render_set_detail(engine, lines, streaks) == VT_ERROR_NO_TARGET &&
                vtv_volume_render_set_detail(engine, cloud, 987654321u) == VT_ERROR_NOT_FOUND &&
                vtv_volume_render_set_detail(engine, cloud, 0) == VT_OK &&
                vt_get_bool(engine, cloud, property("volumeRender.hasDetail"), &has) == VT_OK && has == 0,
                "no volumeRender or no such volume is refused; volume 0 takes the detail away");
            vt_entity_destroy(engine, cloud);
            vtv_volume_release(engine, streaks);
            vtv_volume_release(engine, speed);
            vtv_volume_release(engine, fine);
        }
        check(vtv_vector_field_release(engine, swirl) == VT_OK, "and the field released");
        free(vectors);
    }

    printf("\ndata updated while workers derive from it\n");
    {
        enum { L = 65 };
        const size_t most = (size_t)L * L * L;
        float* vectors = (float*)malloc(sizeof(float) * 3 * most);
        float* scalars = (float*)malloc(sizeof(float) * most);
        vtv_vector_field_desc fdesc;
        vtv_volume_desc sdesc = vdesc;
        vtv_vector_field flow = 0;
        vtv_volume level = 0;
        vt_entity cores = 0, surface = 0;
        const double origin[3] = {10.0, 0.0, 0.0};
        size_t i;
        int pass;
        for (i = 0; i < most; ++i) {
            const float px = (float)(i % L) / 32.0f - 1.0f, py = (float)(i / L % L) / 32.0f - 1.0f;
            vectors[3 * i] = -2.0f * py;
            vectors[3 * i + 1] = 2.0f * px;
            vectors[3 * i + 2] = 0.0f;
            scalars[i] = px;
        }
        fdesc = fieldDesc(vectors);
        fdesc.dims[0] = fdesc.dims[1] = fdesc.dims[2] = L;
        fdesc.count = 3 * most;
        sdesc.dims[0] = sdesc.dims[1] = sdesc.dims[2] = L;
        sdesc.data = scalars;
        sdesc.count = most;
        check(vtv_vector_field_create(engine, &fdesc, &flow) == VT_OK && vtv_volume_create(engine, &sdesc, &level) == VT_OK &&
            vt_entity_create(engine, 0, "LiveCores", &cores) == VT_OK && vt_component_add(engine, cores, "derivedField") == VT_OK &&
            vt_set_text(engine, cores, property("derivedField.quantity"), "ftleForward") == VT_OK &&
            vtv_entity_set_vector_field(engine, cores, flow) == VT_OK &&
            vt_entity_create(engine, 0, "LiveLic", &surface) == VT_OK && vt_component_add(engine, surface, "isosurface") == VT_OK &&
            vtv_isosurface_set_volume(engine, surface, level) == VT_OK && vtv_entity_set_vector_field(engine, surface, flow) == VT_OK &&
            vt_set_float(engine, surface, property("isosurface.licStrength"), 0.5f) == VT_OK &&
            vt_set_int(engine, surface, property("isosurface.licResolution"), 64) == VT_OK, "an FTLE and a surface LIC of live data");
        /* The size changes too, so a worker still reading would read freed memory. */
        for (pass = 0; pass < 20; ++pass) {
            if (vt_update(engine, dt) != VT_OK) break;
            fdesc.dims[2] = sdesc.dims[2] = pass % 2 ? L : L - 8;
            sdesc.count = (size_t)L * L * (size_t)sdesc.dims[2];
            fdesc.count = 3 * sdesc.count;
            if (vtv_vector_field_update(engine, flow, &fdesc) != VT_OK || vtv_volume_update(engine, level, &sdesc) != VT_OK ||
                vtv_data_set_origin(engine, flow, origin) != VT_OK) break;
        }
        check(pass == 20, "both updated every frame while the workers run");
        for (i = 0; i < most; ++i) {
            vectors[3 * i] *= 2.0f;
            vectors[3 * i + 1] *= 2.0f;
        }
        check(vt_set_text(engine, cores, property("derivedField.quantity"), "q") == VT_OK &&
            vtv_vector_field_update(engine, flow, &fdesc) == VT_OK && vtv_derived_field_compute(engine, cores) == VT_OK &&
            fabsf(floatProperty(engine, cores, "derivedField.valueMax") - 16.0f) < 1e-2f &&
            vtv_isosurface_compute_lic(engine, surface) == VT_OK, "the last data is what is derived from");
        vt_entity_destroy(engine, cores);
        vt_entity_destroy(engine, surface);
        vtv_vector_field_release(engine, flow);
        vtv_volume_release(engine, level);
        free(vectors);
        free(scalars);
    }

    printf("\na scalar derived from a vector field\n");
    {
        /* Rigid rotation at 2: Q = 4 and lambda2 = -4 everywhere. */
        float* vectors = (float*)malloc(sizeof(float) * 3 * N * N * N);
        vt_entity cores = 0, bare = 0;
        vtv_vector_field spin = 0;
        vtv_volume copy = 0;
        vtv_volume_info qinfo;
        vtv_vector_field_desc fdesc;
        rotation(vectors, 2.0f, 2.0f);
        fdesc = fieldDesc(vectors);
        check(vtv_vector_field_create(engine, &fdesc, &spin) == VT_OK && vt_entity_create(engine, 0, "Cores", &cores) == VT_OK &&
            vt_component_add(engine, cores, "derivedField") == VT_OK && vt_component_add(engine, cores, "isosurface") == VT_OK &&
            vtv_entity_set_vector_field(engine, cores, spin) == VT_OK, "a derivedField takes a vector field beside an isosurface");
        check(vtv_derived_field_get_volume(engine, cores, &copy) == VT_ERROR_NOT_FOUND, "no volume before the first result");
        check(vt_set_text(engine, cores, property("derivedField.quantity"), "q") == VT_OK &&
            vtv_derived_field_compute(engine, cores) == VT_OK && fabsf(floatProperty(engine, cores, "derivedField.valueMax") - 4.0f) < 1e-3f &&
            fabsf(floatProperty(engine, cores, "isosurface.isovalue") - 0.4f) < 1e-4f,
            "Q computed on demand: 4 everywhere, and the isosurface set to its suggestion");
        memset(&qinfo, 0, sizeof(qinfo));
        qinfo.size = sizeof(qinfo);
        check(vtv_derived_field_get_volume(engine, cores, &copy) == VT_OK && vtv_volume_get_info(engine, copy, &qinfo) == VT_OK &&
            qinfo.dims[0] == N && fabsf(qinfo.value_min - 4.0f) < 1e-3f && vtv_volume_release(engine, copy) == VT_OK,
            "a copy of it as a volume of its own");
        check(vt_set_text(engine, cores, property("derivedField.quantity"), "lambda2") == VT_OK &&
            vtv_derived_field_compute(engine, cores) == VT_OK && fabsf(floatProperty(engine, cores, "derivedField.valueMin") + 4.0f) < 1e-3f,
            "lambda2 by name: -4");
        check(vt_entity_create(engine, 0, "Bare", &bare) == VT_OK && vtv_derived_field_compute(engine, bare) == VT_ERROR_NO_TARGET,
            "an entity without one is VT_ERROR_NO_TARGET");
        vt_entity_destroy(engine, cores);
        vt_entity_destroy(engine, bare);
        vtv_vector_field_release(engine, spin);
        free(vectors);
    }

    printf("\nparticles and streaklines\n");
    {
        float* vectors = (float*)malloc(sizeof(float) * 3 * N * N * N);
        vt_entity cloud = 0, streak = 0;
        vtv_vector_field spin = 0;
        vtv_vector_field_desc fdesc;
        vtv_vector_field series[2];
        const float times[2] = {0.0f, 1.0f};
        const vt_vec3 seed = {0.5f, 0.0f, 0.0f};
        int i;
        rotation(vectors, 1.0f, 2.0f);
        fdesc = fieldDesc(vectors);
        check(vtv_vector_field_create(engine, &fdesc, &spin) == VT_OK && vt_entity_create(engine, 0, "Cloud", &cloud) == VT_OK &&
            vt_component_add(engine, cloud, "particles") == VT_OK && vtv_entity_set_vector_field(engine, cloud, spin) == VT_OK,
            "particles take a vector field");
        for (i = 0; i < 30; ++i) vt_update(engine, dt);
        check(intProperty(engine, cloud, "particles.particleCount") > 0 && floatProperty(engine, cloud, "particles.time") > 0.0f,
            "and move through it as frames go by");
        {
            const float before = floatProperty(engine, cloud, "particles.time");
            check(vtv_particles_step(engine, cloud, 0.25f) == VT_OK &&
                fabsf(floatProperty(engine, cloud, "particles.time") - before - 0.25f) < 1.0e-4f,
                "vtv_particles_step moves them by a time of the caller's");
            check(vtv_particles_step(engine, cloud, NAN) == VT_ERROR_INVALID_ARGUMENT &&
                vtv_particles_step(engine, cloud, -1.0f) == VT_ERROR_INVALID_ARGUMENT &&
                fabsf(floatProperty(engine, cloud, "particles.time") - before - 0.25f) < 1.0e-4f,
                "a step that is no time, or goes back, is refused");
            check(vtv_entity_set_seeds(engine, cloud, &seed, 1, VTV_SEEDS_FIELD) == VT_OK, "particles take seeds");
            check(vtv_particles_reset(engine, cloud) == VT_OK && intProperty(engine, cloud, "particles.particleCount") == 0,
                "vtv_particles_reset removes them all");
            check(vtv_particles_reset(engine, 987654321u) != VT_OK && vtv_isosurface_compute_lic(engine, cloud) == VT_ERROR_NO_TARGET,
                "no such entity, or one without the component, is refused");
        }
        series[0] = series[1] = spin;
        check(vt_entity_create(engine, 0, "Streak", &streak) == VT_OK && vt_component_add(engine, streak, "streaklines") == VT_OK &&
            vtv_pathlines_set_fields(engine, streak, series, times, 2) == VT_OK &&
            vtv_entity_set_seeds(engine, streak, &seed, 1, VTV_SEEDS_FIELD) == VT_OK &&
            vt_set_float(engine, streak, property("streaklines.time"), 1.0f) == VT_OK && vt_update(engine, dt) == VT_OK &&
            intProperty(engine, streak, "streaklines.lineCount") == 1 && intProperty(engine, streak, "streaklines.vertexCount") == 64,
            "streaklines take a series as pathlines do: one line of 64 particles");
        vt_entity_destroy(engine, cloud);
        vt_entity_destroy(engine, streak);
        vtv_vector_field_release(engine, spin);
        free(vectors);
    }

    printf("\npathlines, stream surfaces and seeds\n");
    {
        float* vectors = (float*)malloc(sizeof(float) * 3 * N * N * N);
        vt_entity paths = 0, sheet = 0, moved = 0;
        vtv_vector_field east = 0, north = 0, swirl = 0, series[2];
        vtv_vector_field_desc fdesc = fieldDesc(vectors);
        const float times[2] = {0.0f, 1.0f};
        const float badTimes[2] = {1.0f, 0.0f};
        const vt_vec3 start = {-0.5f, -0.5f, 0.0f};
        vt_vec3 c, h;
        float lo, hi;

        /* The field turns from +x at t = 0 to +y at t = 1: v(t) = (1 - t, t, 0). From (-0.5, -0.5)
         * the particle is at (-0.5 + t - t^2/2, -0.5 + t^2/2): at the origin at t = 1. */
        uniform(vectors, 1.0f, 0.0f);
        check(vtv_vector_field_create(engine, &fdesc, &east) == VT_OK, "a field blowing east (t = 0)");
        uniform(vectors, 0.0f, 1.0f);
        check(vtv_vector_field_create(engine, &fdesc, &north) == VT_OK, "and one blowing north (t = 1)");
        series[0] = east;
        series[1] = north;
        check(vt_type_find("pathlines", &type) == VT_OK && vt_type_find("streamSurface", &type) == VT_OK,
            "the engine's schema lists pathlines and streamSurface");
        check(vt_entity_create(engine, 0, "Paths", &paths) == VT_OK && vt_component_add(engine, paths, "pathlines") == VT_OK &&
            vtv_pathlines_set_fields(engine, paths, series, times, 2) == VT_OK, "pathlines get the two as a series");
        check(vtv_entity_set_seeds(engine, paths, &start, 1, VTV_SEEDS_FIELD) == VT_OK && vt_update(engine, dt) == VT_OK &&
            intProperty(engine, paths, "pathlines.lineCount") == 1, "one seed traces one pathline");
        check(vt_entity_bounds(engine, paths, &c, &h) == VT_OK && fabsf((c.x + h.x) - 0.0f) < 0.02f &&
            fabsf((c.y + h.y) - 0.0f) < 0.02f && fabsf((c.x - h.x) + 0.5f) < 0.02f && fabsf((c.y - h.y) + 0.5f) < 0.02f,
            "it curves from (-0.5, -0.5) to the origin, as the field turns under it");
        lo = floatProperty(engine, paths, "pathlines.lineTimeMin");
        hi = floatProperty(engine, paths, "pathlines.lineTimeMax");
        check(fabsf(lo) < 1e-5f && fabsf(hi - 1.0f) < 1e-4f, "over the series' whole time, 0 to 1, and no further");
        check(fabsf(floatProperty(engine, paths, "pathlines.lineSpeedMin") - sqrtf(0.5f)) < 0.01f &&
            fabsf(floatProperty(engine, paths, "pathlines.lineSpeedMax") - 1.0f) < 0.01f,
            "its speed the interpolated field's: 1 at the ends, 1/sqrt(2) halfway");
        check(vt_set_float(engine, paths, property("pathlines.duration"), 0.5f) == VT_OK && vt_update(engine, dt) == VT_OK &&
            fabsf(floatProperty(engine, paths, "pathlines.lineTimeMax") - 0.5f) < 1e-4f &&
            vt_entity_bounds(engine, paths, &c, &h) == VT_OK && fabsf((c.x + h.x) + 0.125f) < 0.02f &&
            fabsf((c.y + h.y) + 0.375f) < 0.02f, "a duration of 0.5 stops it at (-0.125, -0.375)");
        check(vt_set_text(engine, paths, property("pathlines.colorBy"), "time") == VT_OK && vt_update(engine, dt) == VT_OK,
            "and it is coloured by time");
        check(vtv_pathlines_set_fields(engine, paths, series, badTimes, 2) == VT_ERROR_INVALID_ARGUMENT,
            "times that do not increase are refused");
        check(vtv_entity_set_vector_field(engine, paths, swirl) == VT_ERROR_NO_TARGET,
            "pathlines take a series, not one field");

        /* The rotation (-y, x, 0): a segment along x at z = 0 sweeps a flat annulus about z. */
        rotation(vectors, 1.0f, 2.0f);
        check(vtv_vector_field_create(engine, &fdesc, &swirl) == VT_OK && vt_entity_create(engine, 0, "Sheet", &sheet) == VT_OK &&
            vt_component_add(engine, sheet, "streamSurface") == VT_OK &&
            vtv_entity_set_vector_field(engine, sheet, swirl) == VT_OK, "a stream surface in the rotation");
        check(vt_set_vec3(engine, sheet, property("streamSurface.seedStart"), (vt_vec3){0.6f, 0.5f, 0.5f}) == VT_OK &&
            vt_set_vec3(engine, sheet, property("streamSurface.seedEnd"), (vt_vec3){0.8f, 0.5f, 0.5f}) == VT_OK &&
            vt_set_int(engine, sheet, property("streamSurface.steps"), 400) == VT_OK && vt_update(engine, dt) == VT_OK &&
            intProperty(engine, sheet, "streamSurface.triangleCount") > 100, "seeded on a segment from x = 0.2 to 0.6");
        check(vt_entity_bounds(engine, sheet, &c, &h) == VT_OK && fabsf(h.x - 0.6f) < 0.03f && fabsf(h.y - 0.6f) < 0.03f &&
            h.z < 0.01f, "sweeps the annulus out to radius 0.6, flat in z");

        /* Hyperstreamlines of a uniform tensor, eigenvalues 3, 2, 1 along x, y, z: the major
         * line through a seed runs along x from face to face, twice as wide in y as in z. */
        {
            enum { TN = 5 };
            static float tensors[6 * TN * TN * TN];
            vtv_tensor_field_desc tdesc;
            vtv_tensor_field stress = 0;
            vt_entity hyper = 0;
            const vt_vec3 at = {0.0f, 0.25f, -0.5f};
            int t;
            for (t = 0; t < TN * TN * TN; ++t) {
                tensors[6 * t] = 3.0f;
                tensors[6 * t + 1] = 2.0f;
                tensors[6 * t + 2] = 1.0f;
                tensors[6 * t + 3] = tensors[6 * t + 4] = tensors[6 * t + 5] = 0.0f;
            }
            memset(&tdesc, 0, sizeof(tdesc));
            tdesc.size = sizeof(tdesc);
            tdesc.dims[0] = tdesc.dims[1] = tdesc.dims[2] = TN;
            tdesc.data = tensors;
            tdesc.count = 6 * TN * TN * TN;
            tdesc.domain_min = (vt_vec3){-1, -1, -1};
            tdesc.domain_max = (vt_vec3){1, 1, 1};
            check(vt_type_find("hyperstreamlines", &type) == VT_OK && vtv_tensor_field_create(engine, &tdesc, &stress) == VT_OK &&
                stress != 0, "a tensor field, and the engine's schema lists hyperstreamlines");
            check(vt_entity_create(engine, 0, "Stress", &hyper) == VT_OK && vt_component_add(engine, hyper, "hyperstreamlines") == VT_OK &&
                vtv_hyperstreamlines_set_field(engine, hyper, stress) == VT_OK &&
                vtv_hyperstreamlines_set_seeds(engine, hyper, &at, 1) == VT_OK &&
                vt_set_float(engine, hyper, property("hyperstreamlines.radius"), 0.05f) == VT_OK && vt_update(engine, dt) == VT_OK &&
                intProperty(engine, hyper, "hyperstreamlines.lineCount") == 1, "hyperstreamlines through it from one seed: one line");
            check(vt_entity_bounds(engine, hyper, &c, &h) == VT_OK && fabsf(c.y - 0.25f) < 0.01f && fabsf(c.z + 0.5f) < 0.01f &&
                fabsf(h.x - 1.0f) < 0.03f && fabsf(h.y - 0.1f) < 0.005f && fabsf(h.z - 0.05f) < 0.005f,
                "along x from face to face, an ellipse 2 : 1 across");
            check(fabsf(floatProperty(engine, hyper, "hyperstreamlines.valueMax") - 3.0f) < 1e-4f &&
                vt_set_text(engine, hyper, property("hyperstreamlines.along"), "minor") == VT_OK && vt_update(engine, dt) == VT_OK &&
                fabsf(floatProperty(engine, hyper, "hyperstreamlines.valueMax") - 1.0f) < 1e-4f &&
                vt_entity_bounds(engine, hyper, &c, &h) == VT_OK && fabsf(h.z - 1.0f) < 0.03f,
                "it follows the eigenvalue 3; set to minor, the eigenvalue 1 along z");
            {
                const double place[3] = {536800.0804, 6295798.1206, 12.5};
                double got[3] = {1.0, 1.0, 1.0};
                check(vtv_data_get_origin(engine, stress, got) == VT_OK && got[0] == 0.0 &&
                    vtv_data_set_origin(engine, stress, place) == VT_OK && vtv_data_get_origin(engine, stress, got) == VT_OK &&
                    got[0] == place[0] && got[1] == place[1] && got[2] == place[2],
                    "a tensor field has an origin too");
            }
            check(vtv_hyperstreamlines_set_field(engine, sheet, stress) == VT_ERROR_NO_TARGET &&
                vtv_hyperstreamlines_set_field(engine, hyper, 987654) == VT_ERROR_NOT_FOUND,
                "an entity without hyperstreamlines and an unknown field are refused");
            tdesc.count = 5;
            check(vtv_tensor_field_create(engine, &tdesc, &stress) == VT_ERROR_INVALID_ARGUMENT, "and so is a desc whose count is not six per sample");
            tdesc.count = 6 * TN * TN * TN;
            check(vtv_hyperstreamlines_set_field(engine, hyper, 0) == VT_OK && vt_update(engine, dt) == VT_OK &&
                intProperty(engine, hyper, "hyperstreamlines.lineCount") == 0, "field 0: nothing drawn");
            check(vtv_tensor_field_release(engine, stress) == VT_OK && vtv_tensor_field_release(engine, stress) == VT_ERROR_NOT_FOUND,
                "released once");
        }

        /* A slice, glyphs and an unstructured grid, each given its data and read back by its box. */
        {
            enum { SN = 9 };
            static float ramp[SN * SN * SN];
            static float tensors[6 * SN * SN * SN];
            vtv_volume_desc sdesc;
            vtv_tensor_field_desc tdesc;
            vtv_volume field = 0;
            vtv_tensor_field stress = 0;
            vtv_unstructured_grid mesh = 0, loaded = 0;
            vtv_unstructured_grid_desc gdesc;
            vtv_unstructured_grid_info info;
            vt_entity plane = 0, arrows = 0, cells = 0;
            /* Two hexahedra side by side along x (0 to 2), the field x at their twelve points. */
            const float points[36] = {0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 1, 0, 1, 1, 0, 2, 1, 0,
                                      0, 0, 1, 1, 0, 1, 2, 0, 1, 0, 1, 1, 1, 1, 1, 2, 1, 1};
            const float values[12] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
            const uint8_t types[2] = {12, 12};
            const uint32_t connectivity[16] = {0, 1, 4, 3, 6, 7, 10, 9, 1, 2, 5, 4, 7, 8, 11, 10};
            uint8_t badTypes[2] = {12, 5};
            FILE* file;
            int i, x, y, z;

            for (z = 0; z < SN; ++z) {
                for (y = 0; y < SN; ++y) {
                    for (x = 0; x < SN; ++x) {
                        const size_t at = ((size_t)z * SN + y) * SN + x;
                        ramp[at] = (float)x / (SN - 1);
                        tensors[6 * at] = 3.0f;
                        tensors[6 * at + 1] = 2.0f;
                        tensors[6 * at + 2] = 1.0f;
                        tensors[6 * at + 3] = tensors[6 * at + 4] = tensors[6 * at + 5] = 0.0f;
                    }
                }
            }
            memset(&sdesc, 0, sizeof(sdesc));
            sdesc.size = sizeof(sdesc);
            sdesc.dims[0] = sdesc.dims[1] = sdesc.dims[2] = SN;
            sdesc.data = ramp;
            sdesc.count = SN * SN * SN;
            sdesc.domain_min = (vt_vec3){-1, -1, -1};
            sdesc.domain_max = (vt_vec3){1, 1, 1};
            check(vt_type_find("slice", &type) == VT_OK && vt_type_find("glyphs", &type) == VT_OK &&
                vt_type_find("unstructuredGrid", &type) == VT_OK, "the engine's schema lists slice, glyphs and unstructuredGrid");
            check(vtv_volume_create(engine, &sdesc, &field) == VT_OK && vt_entity_create(engine, 0, "Plane", &plane) == VT_OK &&
                vt_component_add(engine, plane, "slice") == VT_OK && vtv_entity_set_volume(engine, plane, field) == VT_OK &&
                vt_set_vec3(engine, plane, property("slice.normal"), (vt_vec3){1, 0, 0}) == VT_OK &&
                vt_set_vec3(engine, plane, property("slice.position"), (vt_vec3){0.75f, 0.5f, 0.5f}) == VT_OK &&
                vt_update(engine, dt) == VT_OK, "a slice of a volume, across x at three quarters of its box");
            check(vt_entity_bounds(engine, plane, &c, &h) == VT_OK && fabsf(c.x - 0.5f) < 0.01f && h.x < 0.01f &&
                fabsf(h.y - 1.0f) < 0.01f && fabsf(h.z - 1.0f) < 0.01f &&
                fabsf(floatProperty(engine, plane, "slice.valueMax") - 0.75f) < 1e-3f,
                "is the plane x = 0.5 cut to the box, where the ramp is 0.75");
            check(vt_set_int(engine, plane, property("slice.contours"), 3) == VT_OK && vt_update(engine, dt) == VT_OK &&
                intProperty(engine, plane, "slice.contourLineCount") == 0 &&
                vt_set_vec3(engine, plane, property("slice.normal"), (vt_vec3){0, 0, 1}) == VT_OK && vt_update(engine, dt) == VT_OK &&
                intProperty(engine, plane, "slice.contourLineCount") == 3,
                "contours: none where the value is even, three across the ramp");

            check(vt_entity_create(engine, 0, "Arrows", &arrows) == VT_OK && vt_component_add(engine, arrows, "glyphs") == VT_OK &&
                vtv_entity_set_vector_field(engine, arrows, swirl) == VT_OK && vt_set_int(engine, arrows, property("glyphs.stride"), 8) == VT_OK &&
                vt_update(engine, dt) == VT_OK && intProperty(engine, arrows, "glyphs.glyphCount") > 0,
                "glyphs of a vector field: arrows");
            i = intProperty(engine, arrows, "glyphs.glyphCount");
            memset(&tdesc, 0, sizeof(tdesc));
            tdesc.size = sizeof(tdesc);
            tdesc.dims[0] = tdesc.dims[1] = tdesc.dims[2] = SN;
            tdesc.data = tensors;
            tdesc.count = 6 * SN * SN * SN;
            tdesc.domain_min = (vt_vec3){-1, -1, -1};
            tdesc.domain_max = (vt_vec3){1, 1, 1};
            check(vtv_tensor_field_create(engine, &tdesc, &stress) == VT_OK && vtv_entity_set_tensor_field(engine, arrows, stress) == VT_OK &&
                vt_update(engine, dt) == VT_OK && intProperty(engine, arrows, "glyphs.glyphCount") == 8 &&
                fabsf(floatProperty(engine, arrows, "glyphs.valueMax") - 3.0f) < 1e-4f,
                "given a tensor field instead: ellipsoids, up to the largest eigenvalue");
            check(i > 0 && vtv_entity_set_tensor_field(engine, plane, stress) == VT_ERROR_NO_TARGET &&
                vtv_entity_set_tensor_field(engine, arrows, 987654) == VT_ERROR_NOT_FOUND,
                "an entity with neither hyperstreamlines nor glyphs, and an unknown field, are refused");

            /* A probe along x through the ramp (0 to 1 across the box), then of the swirl. */
            {
                vt_entity reader = 0;
                float distances[8], read[8];
                size_t n = 0;
                check(vt_type_find("probe", &type) == VT_OK && vt_entity_create(engine, 0, "Probe", &reader) == VT_OK &&
                    vt_component_add(engine, reader, "probe") == VT_OK && vtv_entity_set_volume(engine, reader, field) == VT_OK &&
                    vt_set_vec3(engine, reader, property("probe.position"), (vt_vec3){0.25f, 0.5f, 0.5f}) == VT_OK &&
                    vt_update(engine, dt) == VT_OK && fabsf(floatProperty(engine, reader, "probe.value") - 0.25f) < 1e-5f,
                    "a probe of a volume reads the value at its point");
                check(vtv_probe_profile(engine, reader, distances, read, 8, &n) == VT_OK && n == 1 && fabsf(read[0] - 0.25f) < 1e-5f,
                    "its profile is that one sample");
                /* Between the ramp and twice the ramp. */
                {
                    static float twice[SN * SN * SN];
                    vtv_volume next = 0;
                    vt_entity shell = 0;
                    vtv_volume_desc ndesc = sdesc;
                    int32_t shells[3] = {-1, -1, -1};
                    static const float alphas[3] = {0.0f, 0.5f, 0.0f};
                    int k;
                    for (i = 0; i < SN * SN * SN; ++i) twice[i] = 2.0f * ramp[i];
                    ndesc.data = twice;
                    check(vtv_volume_create(engine, &ndesc, &next) == VT_OK && vtv_entity_set_blend(engine, reader, next, 0.5f) == VT_OK &&
                        vt_update(engine, dt) == VT_OK && fabsf(floatProperty(engine, reader, "probe.value") - 0.375f) < 1e-5f,
                        "blended, it reads between two volumes");
                    check(vtv_entity_set_blend(engine, reader, 0, 0.0f) == VT_OK && vt_update(engine, dt) == VT_OK &&
                        fabsf(floatProperty(engine, reader, "probe.value") - 0.25f) < 1e-5f, "and no longer");
                    check(vt_entity_create(engine, 0, "Shell", &shell) == VT_OK && vt_component_add(engine, shell, "isosurface") == VT_OK &&
                        vtv_entity_set_volume(engine, shell, field) == VT_OK && vt_set_float(engine, shell, property("isosurface.isovalue"), 1.2f) == VT_OK,
                        "a surface past the ramp's end");
                    for (k = 0; k < 3; ++k) {
                        vtv_entity_set_blend(engine, shell, k == 1 ? next : 0, alphas[k]);
                        vt_update(engine, dt);
                        shells[k] = intProperty(engine, shell, "isosurface.triangleCount");
                    }
                    check(shells[0] == 0 && shells[1] > 0 && shells[2] == 0, "is there only between the two");
                    vt_entity_destroy(engine, shell);
                    vtv_volume_release(engine, next);
                }
                check(vt_set_text(engine, reader, property("probe.shape"), "line") == VT_OK &&
                    vt_set_vec3(engine, reader, property("probe.position"), (vt_vec3){0, 0.5f, 0.5f}) == VT_OK &&
                    vt_set_vec3(engine, reader, property("probe.end"), (vt_vec3){1, 0.5f, 0.5f}) == VT_OK &&
                    vt_set_int(engine, reader, property("probe.samples"), 5) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vtv_probe_profile(engine, reader, distances, read, 8, &n) == VT_OK && n == 5 && fabsf(distances[4] - 2.0f) < 1e-5f &&
                    fabsf(read[2] - 0.5f) < 1e-5f && fabsf(floatProperty(engine, reader, "probe.valueMax") - 1.0f) < 1e-5f &&
                    fabsf(floatProperty(engine, reader, "probe.mean") - 0.5f) < 1e-5f,
                    "a line across x: five samples, the ramp along it");
                n = 0;
                check(vtv_probe_profile(engine, reader, NULL, read, 2, &n) == VT_OK && n == 5 &&
                    vtv_probe_profile(engine, reader, NULL, NULL, 0, &n) == VT_OK && n == 5 &&
                    vtv_probe_profile(engine, reader, distances, read, 8, NULL) == VT_ERROR_INVALID_ARGUMENT &&
                    vtv_probe_profile(engine, plane, distances, read, 8, &n) == VT_ERROR_NO_TARGET,
                    "a short or absent buffer still gets the count; no count, or no probe, is refused");
                check(vtv_entity_set_vector_field(engine, reader, swirl) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vtv_probe_profile(engine, reader, distances, read, 8, &n) == VT_OK && n == 5 && read[0] >= 0.0f &&
                    floatProperty(engine, reader, "probe.valueMax") >= floatProperty(engine, reader, "probe.valueMin"),
                    "given a vector field instead, it reads its speeds");
            }

            /* A time series: the ramp, then twice the ramp, read by a probe beside it. */
            {
                static float doubled[SN * SN * SN];
                vt_entity live = 0;
                vtv_time_series series = 0;
                vtv_time_series_info sinfo;
                vtv_volume_desc later = sdesc;
                for (i = 0; i < SN * SN * SN; ++i) {
                    doubled[i] = 2.0f * ramp[i];
                }
                later.data = doubled;
                memset(&sinfo, 0, sizeof(sinfo));
                sinfo.size = sizeof(sinfo);
                check(vt_type_find("timeSeries", &type) == VT_OK && vtv_time_series_create(engine, 0, &series) == VT_OK && series != 0 &&
                    vt_entity_create(engine, 0, "Live", &live) == VT_OK && vt_component_add(engine, live, "probe") == VT_OK &&
                    vt_component_add(engine, live, "slice") == VT_OK && vt_component_add(engine, live, "timeSeries") == VT_OK &&
                    vtv_entity_set_time_series(engine, live, series) == VT_OK &&
                    vt_set_vec3(engine, live, property("probe.position"), (vt_vec3){1, 0.5f, 0.5f}) == VT_OK,
                    "a time series is made and given to an entity with a timeSeries, a slice and a probe");
                check(vtv_time_series_push_volume(engine, series, 0.0, &sdesc) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vt_update(engine, dt) == VT_OK && fabsf(floatProperty(engine, live, "probe.value") - 1.0f) < 1e-5f &&
                    fabsf(floatProperty(engine, live, "slice.valueMax") - 1.0f) < 1e-3f,
                    "a first volume pushed: the probe and the slice read it");
                check(vtv_time_series_push_volume(engine, series, 1.0, &later) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vt_update(engine, dt) == VT_OK && fabsf(floatProperty(engine, live, "probe.value") - 2.0f) < 1e-5f &&
                    intProperty(engine, live, "timeSeries.frameIndex") == 1,
                    "a later one pushed: they follow it");
                check(vt_set_float(engine, live, property("timeSeries.time"), 0.5f) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vt_update(engine, dt) == VT_OK && fabsf(floatProperty(engine, live, "probe.value") - 1.0f) < 1e-5f,
                    "the time set back: the earlier frame again");
                check(vtv_time_series_get_info(engine, series, &sinfo) == VT_OK && sinfo.volume_count == 2 && sinfo.vector_field_count == 0 &&
                    sinfo.time_min == 0.0 && sinfo.time_max == 1.0, "its info: two volumes from 0 to 1");
                check(vtv_time_series_push_volume(engine, series, 0.5, &sdesc) == VT_ERROR_INVALID_ARGUMENT &&
                    vtv_time_series_push_volume(engine, series, 2.0, NULL) != VT_OK &&
                    vtv_time_series_push_volume(engine, 987654, 2.0, &sdesc) == VT_ERROR_NOT_FOUND &&
                    vtv_entity_set_time_series(engine, plane, series) == VT_ERROR_NO_TARGET &&
                    vtv_entity_set_time_series(engine, live, 987654) == VT_ERROR_NOT_FOUND &&
                    vtv_time_series_get_info(engine, series, &sinfo) == VT_OK && sinfo.volume_count == 2,
                    "an earlier time, no desc, an unknown series and an entity without a timeSeries are refused");
                check(vtv_time_series_clear(engine, series) == VT_OK && vtv_time_series_get_info(engine, series, &sinfo) == VT_OK &&
                    sinfo.volume_count == 0 && sinfo.time_max == 0.0 && vtv_time_series_push_volume(engine, series, 0.25, &later) == VT_OK,
                    "cleared, it starts anew at any time");
                check(vtv_time_series_release(engine, series) == VT_OK && vtv_time_series_release(engine, series) == VT_ERROR_NOT_FOUND &&
                    vt_set_bool(engine, live, property("timeSeries.followLatest"), 1) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vt_update(engine, dt) == VT_OK && fabsf(floatProperty(engine, live, "probe.value") - 2.0f) < 1e-5f &&
                    vtv_entity_set_time_series(engine, live, 0) == VT_OK,
                    "released, the entity still shows it; then it is taken away");
            }

            /* A data set: the ramp as "pressure" and twice it as "temperature", picked by name. */
            {
                static float twice[SN * SN * SN];
                char picked[64];
                size_t length = 0, count = 0;
                vt_entity result = 0;
                vtv_dataset set = 0;
                vtv_volume pressure = 0, temperature = 0;
                vtv_time_series steps = 0;
                vtv_volume_desc warm = sdesc;
                for (i = 0; i < SN * SN * SN; ++i) {
                    twice[i] = 2.0f * ramp[i];
                }
                warm.data = twice;
                check(vt_type_find("dataSet", &type) == VT_OK && vtv_dataset_create(engine, &set) == VT_OK && set != 0 &&
                    vtv_volume_create(engine, &sdesc, &pressure) == VT_OK && vtv_volume_create(engine, &warm, &temperature) == VT_OK &&
                    vtv_dataset_set_array(engine, set, "pressure", pressure) == VT_OK &&
                    vtv_dataset_set_array(engine, set, "temperature", temperature) == VT_OK &&
                    vtv_dataset_array_count(engine, set, &count) == VT_OK && count == 2,
                    "a data set is made of two volumes by name");
                check(vt_entity_create(engine, 0, "Result", &result) == VT_OK && vt_component_add(engine, result, "timeSeries") == VT_OK &&
                    vt_component_add(engine, result, "dataSet") == VT_OK && vt_component_add(engine, result, "probe") == VT_OK &&
                    vtv_entity_set_dataset(engine, result, set) == VT_OK &&
                    vt_set_vec3(engine, result, property("probe.position"), (vt_vec3){1, 0.5f, 0.5f}) == VT_OK &&
                    vt_update(engine, dt) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    fabsf(floatProperty(engine, result, "probe.value") - 1.0f) < 1e-5f &&
                    vt_get_string(engine, result, property("dataSet.scalarNames"), picked, sizeof(picked), &length) == VT_OK &&
                    strcmp(picked, "pressure temperature") == 0,
                    "given to an entity with a dataSet and a probe: the first scalar is read, the names listed");
                check(vt_set_string(engine, result, property("dataSet.scalar"), "temperature") == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vt_update(engine, dt) == VT_OK && fabsf(floatProperty(engine, result, "probe.value") - 2.0f) < 1e-5f &&
                    vt_get_string(engine, result, property("dataSet.activeScalar"), picked, sizeof(picked), &length) == VT_OK &&
                    strcmp(picked, "temperature") == 0,
                    "another picked by name");
                check(vtv_dataset_set_array(engine, set, "", pressure) == VT_ERROR_INVALID_ARGUMENT &&
                    vtv_dataset_set_array(engine, set, "x", 987654) == VT_ERROR_NOT_FOUND &&
                    vtv_dataset_set_array(engine, 987654, "x", pressure) == VT_ERROR_NOT_FOUND &&
                    vtv_dataset_remove_array(engine, set, "nothing") == VT_ERROR_NOT_FOUND &&
                    vtv_entity_set_dataset(engine, plane, set) == VT_ERROR_NO_TARGET &&
                    vtv_entity_set_dataset(engine, result, 987654) == VT_ERROR_NOT_FOUND &&
                    vtv_dataset_array_count(engine, set, &count) == VT_OK && count == 2,
                    "no name, unknown data, an unknown set and an entity without a dataSet are refused");

                /* Two timesteps of the set: "pressure" is the ramp, then twice it. */
                check(vt_set_string(engine, result, property("dataSet.scalar"), "pressure") == VT_OK &&
                    vtv_time_series_create(engine, 0, &steps) == VT_OK && vtv_time_series_push_dataset(engine, steps, 0.0, set) == VT_OK &&
                    vtv_dataset_set_array(engine, set, "pressure", temperature) == VT_OK &&
                    vtv_time_series_push_dataset(engine, steps, 1.0, set) == VT_OK &&
                    vtv_time_series_push_dataset(engine, steps, 0.5, set) == VT_ERROR_INVALID_ARGUMENT &&
                    vtv_time_series_push_dataset(engine, steps, 2.0, 987654) == VT_ERROR_NOT_FOUND &&
                    vtv_entity_set_time_series(engine, result, steps) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vt_update(engine, dt) == VT_OK && fabsf(floatProperty(engine, result, "probe.value") - 2.0f) < 1e-5f,
                    "pushed into a time series as it stands at each step: the latest is shown");
                {
                    vtv_time_series_info held;
                    struct { uint32_t size; uint64_t volume_count, vector_field_count; double time_min, time_max; } older;
                    memset(&held, 0, sizeof(held));
                    held.size = sizeof(held);
                    older.size = sizeof(older);
                    older.volume_count = 7;
                    check(vtv_time_series_get_info(engine, steps, &held) == VT_OK && held.dataset_count == 2 && held.volume_count == 0 &&
                        held.time_min == 0.0 && held.time_max == 1.0,
                        "the series' info counts its data sets and spans their times");
                    check(vtv_time_series_get_info(engine, steps, (vtv_time_series_info*)&older) == VT_OK && older.volume_count == 0 &&
                        older.time_max == 1.0, "a caller with the struct as it was before the count is still answered");
                }
                check(vt_set_float(engine, result, property("timeSeries.time"), 0.0f) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vt_update(engine, dt) == VT_OK && fabsf(floatProperty(engine, result, "probe.value") - 1.0f) < 1e-5f,
                    "and the earlier step at its time, unchanged by what the set became");
                check(vtv_dataset_remove_array(engine, set, "temperature") == VT_OK && vtv_dataset_array_count(engine, set, &count) == VT_OK &&
                    count == 1 && vtv_time_series_release(engine, steps) == VT_OK && vtv_dataset_release(engine, set) == VT_OK &&
                    vtv_dataset_release(engine, set) == VT_ERROR_NOT_FOUND && vtv_entity_set_time_series(engine, result, 0) == VT_OK &&
                    vtv_entity_set_dataset(engine, result, 0) == VT_OK && vtv_volume_release(engine, pressure) == VT_OK &&
                    vtv_volume_release(engine, temperature) == VT_OK,
                    "an array is removed, and the set released once");
            }

            memset(&gdesc, 0, sizeof(gdesc));
            gdesc.size = sizeof(gdesc);
            gdesc.point_count = 12;
            gdesc.positions = points;
            gdesc.values = values;
            gdesc.cell_count = 2;
            gdesc.cell_types = types;
            gdesc.connectivity = connectivity;
            gdesc.connectivity_count = 16;
            memset(&info, 0, sizeof(info));
            info.size = sizeof(info);
            check(vtv_unstructured_grid_create(engine, &gdesc, &mesh) == VT_OK && mesh != 0 &&
                vtv_unstructured_grid_get_info(engine, mesh, &info) == VT_OK && info.point_count == 12 && info.cell_count == 2 &&
                info.domain_max.x == 2.0f && info.value_min == 0.0f && info.value_max == 2.0f,
                "an unstructured grid from arrays: two hexahedra, its box and range read back");
            {
                const double place[3] = {536800.0804, 6295798.1206, 12.5};
                const double scene[3] = {536700.0804, 6295798.1206, 10.0};
                double got[3] = {1.0, 1.0, 1.0};
                vt_entity placed = 0;
                vt_vec3 where;
                int32_t is = 0;
                check(vtv_data_set_origin(engine, mesh, place) == VT_OK && vtv_data_get_origin(engine, mesh, got) == VT_OK &&
                    got[0] == place[0] && got[1] == place[1] && got[2] == place[2], "and so has an unstructured grid");
                check(vt_entity_create(engine, 0, "Placed", &placed) == VT_OK &&
                    vtv_entity_set_reference_origin(engine, placed, scene) == VT_ERROR_NO_TARGET &&
                    vt_component_add(engine, placed, "unstructuredGrid") == VT_OK &&
                    vt_component_add(engine, placed, "originPlacement") == VT_OK &&
                    vtv_entity_set_unstructured_grid(engine, placed, mesh) == VT_OK &&
                    vtv_entity_set_reference_origin(engine, placed, scene) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vt_get_bool(engine, placed, property("originPlacement.placed"), &is) == VT_OK && is == 1 &&
                    vt_get_vec3(engine, placed, property("originPlacement.offset"), &where) == VT_OK &&
                    where.x == 100.0f && where.y == 0.0f && where.z == 2.5f,
                    "an entity with an originPlacement sits at its data's origin less the scene's");
                check(vtv_entity_set_reference_origin(engine, placed, NULL) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    vt_get_bool(engine, placed, property("originPlacement.placed"), &is) == VT_OK && is == 0,
                    "with the reference taken away it is left alone");
                vt_entity_destroy(engine, placed);
                vtv_data_set_origin(engine, mesh, (const double[3]){0.0, 0.0, 0.0});
            }
            check(vt_entity_create(engine, 0, "Cells", &cells) == VT_OK && vt_component_add(engine, cells, "unstructuredGrid") == VT_OK &&
                vtv_entity_set_unstructured_grid(engine, cells, mesh) == VT_OK && vt_update(engine, dt) == VT_OK &&
                vt_entity_bounds(engine, cells, &c, &h) == VT_OK && fabsf(c.x - 1.0f) < 1e-4f && fabsf(h.x - 1.0f) < 1e-4f &&
                fabsf(h.y - 0.5f) < 1e-4f && intProperty(engine, cells, "unstructuredGrid.cellCount") == 2,
                "drawn by an unstructuredGrid: its surface, the box 2 x 1 x 1");
            check(vt_set_bool(engine, cells, property("unstructuredGrid.clip"), 1) == VT_OK &&
                vt_set_vec3(engine, cells, property("unstructuredGrid.clipPosition"), (vt_vec3){0.75f, 0.5f, 0.5f}) == VT_OK &&
                vt_update(engine, dt) == VT_OK && vt_entity_bounds(engine, cells, &c, &h) == VT_OK &&
                fabsf(c.x - 1.75f) < 1e-4f && fabsf(h.x - 0.25f) < 1e-4f,
                "clipped at three quarters of its box: the part from x = 1.5");
            check(vt_set_bool(engine, cells, property("unstructuredGrid.clip"), 0) == VT_OK &&
                vt_set_text(engine, cells, property("unstructuredGrid.show"), "isosurface") == VT_OK &&
                vt_set_float(engine, cells, property("unstructuredGrid.isovalue"), 0.5f) == VT_OK && vt_update(engine, dt) == VT_OK &&
                vt_entity_bounds(engine, cells, &c, &h) == VT_OK && fabsf(c.x - 0.5f) < 1e-4f && h.x < 1e-4f,
                "its isosurface at 0.5: the plane x = 0.5");

            /* The same grid from a file. */
            file = fopen("viz-capi-grid.vtk", "wb");
            fputs("# vtk DataFile Version 3.0\ntwo cells\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 12 float\n", file);
            for (i = 0; i < 12; ++i) fprintf(file, "%g %g %g\n", points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            fputs("CELLS 2 18\n8 0 1 4 3 6 7 10 9\n8 1 2 5 4 7 8 11 10\nCELL_TYPES 2\n12\n12\nPOINT_DATA 12\n"
                  "SCALARS x float 1\nLOOKUP_TABLE default\n0 1 2 0 1 2 0 1 2 0 1 2\n", file);
            fclose(file);
            memset(&info, 0, sizeof(info));
            info.size = sizeof(info);
            check(vtv_unstructured_grid_load(engine, "viz-capi-grid.vtk", &loaded) == VT_OK &&
                vtv_unstructured_grid_get_info(engine, loaded, &info) == VT_OK && info.cell_count == 2 && info.value_max == 2.0f &&
                vtv_entity_set_unstructured_grid(engine, cells, loaded) == VT_OK && vt_update(engine, dt) == VT_OK,
                "the same grid read from a legacy VTK file, and drawn");
            remove("viz-capi-grid.vtk");
            check(vtv_unstructured_grid_load(engine, "viz-capi-none.vtu", &loaded) == VT_ERROR_NOT_FOUND,
                "a file that is not there is VT_ERROR_NOT_FOUND");
            {
                /* The same hexahedra in a map projection: only doubles hold the points. */
                double far[36];
                double origin[3] = {0.0, 0.0, 0.0};
                vtv_unstructured_grid placedGrid = 0, older = 0;
                size_t p;
                for (p = 0; p < 12; ++p) {
                    far[3 * p] = 536800.25 + 0.001 * points[3 * p];
                    far[3 * p + 1] = 6295800.5 + 0.001 * points[3 * p + 1];
                    far[3 * p + 2] = 0.001 * points[3 * p + 2];
                }
                gdesc.positions = NULL;
                gdesc.positions_f64 = far;
                memset(&info, 0, sizeof(info));
                info.size = sizeof(info);
                check(vtv_unstructured_grid_create(engine, &gdesc, &placedGrid) == VT_OK &&
                    vtv_data_get_origin(engine, placedGrid, origin) == VT_OK && origin[0] == 536800.25 && origin[1] == 6295800.5 &&
                    vtv_unstructured_grid_get_info(engine, placedGrid, &info) == VT_OK && info.domain_min.x == 0.0f &&
                    fabsf(info.domain_max.x - 0.002f) < 1e-7f && fabsf(info.domain_max.y - 0.001f) < 1e-7f,
                    "points in doubles: kept about an origin taken from them, a millimetre apart at millions of metres");
                gdesc.positions = points;
                check(vtv_unstructured_grid_create(engine, &gdesc, &older) == VT_ERROR_INVALID_ARGUMENT,
                    "points as floats and as doubles at once are refused");
                gdesc.size = (uint32_t)offsetof(vtv_unstructured_grid_desc, positions_f64);
                check(vtv_unstructured_grid_create(engine, &gdesc, &older) == VT_OK &&
                    vtv_data_get_origin(engine, older, origin) == VT_OK && origin[0] == 0.0,
                    "a desc from before the doubles is taken as it was");
                gdesc.size = sizeof(gdesc);
                gdesc.positions_f64 = NULL;
                vtv_unstructured_grid_release(engine, placedGrid);
                vtv_unstructured_grid_release(engine, older);
            }
            gdesc.cell_types = badTypes;
            check(vtv_unstructured_grid_create(engine, &gdesc, &loaded) == VT_ERROR_INVALID_ARGUMENT, "a cell type that is none of the four is refused");
            gdesc.cell_types = types;
            gdesc.connectivity_count = 15;
            check(vtv_unstructured_grid_create(engine, &gdesc, &loaded) == VT_ERROR_INVALID_ARGUMENT,
                "and so is a connectivity that is not the cells' point counts added up");
            {
                vtv_dataset parts = 0;
                vt_entity holder = 0;
                char text[64];
                size_t length = 0;
                check(vtv_dataset_create(engine, &parts) == VT_OK && vtv_dataset_set_array(engine, parts, "height", mesh) == VT_OK &&
                    vt_entity_create(engine, 0, "Holder", &holder) == VT_OK && vt_component_add(engine, holder, "dataSet") == VT_OK &&
                    vt_component_add(engine, holder, "unstructuredGrid") == VT_OK &&
                    vtv_entity_set_dataset(engine, holder, parts) == VT_OK && vt_update(engine, dt) == VT_OK &&
                    intProperty(engine, holder, "unstructuredGrid.cellCount") == 2 &&
                    vt_get_string(engine, holder, property("dataSet.activeGrid"), text, sizeof(text), &length) == VT_OK &&
                    strcmp(text, "height") == 0,
                    "an unstructured grid in a data set is drawn by the entity's unstructuredGrid");
                vt_entity_destroy(engine, holder);
                vtv_dataset_release(engine, parts);
            }
            check(vtv_entity_set_unstructured_grid(engine, plane, mesh) == VT_ERROR_NO_TARGET &&
                vtv_entity_set_unstructured_grid(engine, cells, 0) == VT_OK && vt_update(engine, dt) == VT_OK &&
                intProperty(engine, cells, "unstructuredGrid.cellCount") == 0,
                "an entity without the component is refused; grid 0 draws nothing");
            check(vtv_unstructured_grid_release(engine, mesh) == VT_OK && vtv_unstructured_grid_release(engine, mesh) == VT_ERROR_NOT_FOUND &&
                vtv_tensor_field_release(engine, stress) == VT_OK && vtv_volume_release(engine, field) == VT_OK, "released once");
        }

        /* World seeds on a moved entity land through its transform. */
        check(vt_entity_create(engine, 0, "Moved", &moved) == VT_OK && vt_component_add(engine, moved, "streamlines") == VT_OK &&
            vtv_entity_set_vector_field(engine, moved, swirl) == VT_OK &&
            vt_set_vec3(engine, moved, property("node.position"), (vt_vec3){10.0f, 0.0f, 0.0f}) == VT_OK,
            "streamlines on an entity moved to x = 10");
        {
            const vt_vec3 world = {10.5f, 0.0f, 0.0f};
            check(vt_update(engine, dt) == VT_OK && vtv_entity_set_seeds(engine, moved, &world, 1, VTV_SEEDS_WORLD) == VT_OK &&
                vt_update(engine, dt) == VT_OK && vt_entity_bounds(engine, moved, &c, &h) == VT_OK &&
                fabsf(c.x - 10.0f) < 0.02f && fabsf(h.x - 0.5f) < 0.02f,
                "a world seed at x = 10.5 is the field's (0.5, 0, 0): the circle of radius 0.5 about the moved axis");
        }
        check(vtv_entity_set_seeds(engine, sheet, &start, 1, VTV_SEEDS_FIELD) == VT_ERROR_INVALID_ARGUMENT,
            "a stream surface's seed curve of one point is refused");
        check(vtv_entity_set_seeds(engine, plain, &start, 1, VTV_SEEDS_FIELD) == VT_ERROR_NO_TARGET,
            "an entity with nothing seeded is told so");
        check(vtv_vector_field_release(engine, east) == VT_OK && vtv_vector_field_release(engine, north) == VT_OK &&
            vtv_vector_field_release(engine, swirl) == VT_OK, "the fields are released (the components keep theirs)");
        free(vectors);
    }

    printf("\nengines\n");
    check(vtv_isosurface_set_volume(engine, plain, 0) == VT_ERROR_NO_TARGET, "an entity without one is told so");
    check(vt_component_add(engine, plain, "isosurface") == VT_OK &&
        vt_component_add(engine, iso, "isosurface") == VT_OK,
        "two more entities of the same engine are given isosurfaces (its script type registered once)");
    check(vtv_volume_create(engine, &vdesc, &scratch) == VT_OK, "another volume");
    check(vt_engine_create(&desc, &other) == VT_OK, "a second engine");
    check(vtv_volume_release(other, scratch) == VT_ERROR_NOT_FOUND, "does not see the first engine's volumes");
    check(vt_engine_destroy(other) == VT_OK, "and is destroyed");
    check(vt_engine_destroy(engine) == VT_OK, "the first engine is destroyed with a volume still held");

    free(data);
    printf("viz-capi: %d passed, %d failed\n", checks - failures, failures);
    return failures == 0 ? 0 : 1;
}
