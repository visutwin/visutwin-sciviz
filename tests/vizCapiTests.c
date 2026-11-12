/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2025-2026 Arnis Lektauers
 *
 * Created by Arnis Lektauers on 10.11.2026
 *
 * The viz C API with the canvas C API, from C99 on the null backend (no window, no GPU), as a
 * frontend in another language drives them: the header must stay C.
 *
 * The point of two libraries over one shared engine is that the types viz registers are the
 * canvas calls' types too, so the canvas schema, component and property calls are what reach the
 * isosurface here; vtv_* only uploads volumes and attaches them. The volume is the distance from
 * the origin over [-1, 1]^3, so the isosurface at r is the sphere of radius r and the entity's
 * bounds (vt_entity_bounds) say what was extracted without reading the mesh.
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
    check(vt_type_find("isosurface", &type) == VT_ERROR_NO_TYPE, "before vtv_register_types canvas has no isosurface");
    check(vtv_register_types() == VT_OK && vtv_register_types() == VT_OK, "vtv_register_types (twice is harmless)");
    info.size = sizeof(info);
    check(vt_type_find("isosurface", &type) == VT_OK && vt_type_get_info(type, &info) == VT_OK &&
        (info.flags & VT_TYPE_COMPONENT) && (info.flags & VT_TYPE_ON_ENTITY),
        "after it, canvas's schema lists isosurface as a component type: one property table");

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

    printf("\nan isosurface, by the canvas calls\n");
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

    printf("\nnew data, release, removal\n");
    distance(data, 2.0f);
    check(vtv_volume_update(engine, volume, &vdesc) == VT_OK, "vtv_volume_update replaces the samples");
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

    printf("\ndirect volume rendering\n");
    vt_entity_create(engine, 0, "Plain", &plain);
    {
        vt_entity cloud = 0;
        vtv_volume field = 0;
        float maxValue = 0.0f;
        int32_t preset = -1;
        distance(data, 1.0f);
        vdesc = volumeDesc(data);
        check(vt_type_find("volumeRender", &type) == VT_OK, "canvas's schema lists volumeRender");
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
                       "space origin: (1,2,3)\nencoding: raw\nendian: %s\n\n",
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
        f = fopen("viz-capi-bad.nrrd", "wb");
        if (f) {
            fputs("NRRD0004\ntype: float\ndimension: 3\nsizes: 100 100 100\nencoding: raw\nendian: little\n\n", f);
            fclose(f);
        }
        check(vtv_volume_load(engine, "viz-capi-bad.nrrd", &missing) == VT_ERROR_INVALID_ARGUMENT &&
            strstr(vt_last_error(), "shorter") != NULL, "a truncated NRRD is refused, and vt_last_error says why");
        check(vtv_volume_get_info(engine, 999999, &vinfo) == VT_ERROR_NOT_FOUND, "no info for an unknown volume");
        remove(path);
        remove("viz-capi-test.xyz");
        remove("viz-capi-bad.nrrd");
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
