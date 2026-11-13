/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2025-2026 Arnis Lektauers
 *
 * Created by Arnis Lektauers on 12.11.2026
 *
 * Volume rendering read back from an offscreen camera on this machine's GPU, through the C APIs
 * (label gpu: needs a device and a window system). The raymarch stops at the scene's depth, which
 * the camera copies from its own target after the opaque layers. That copy once took the hidden
 * window's back-buffer depth instead (another image, another size), and the volume vanished from
 * every capture. A dense volume over [-1, 1]^3 with an opaque box in front of its left half: the
 * box must cover the left, the volume show on the right, the clear colour beyond it. Run with
 * and without multisampling, the offscreen image a different size from the window.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "visutwin/visutwin.h"
#include "visutwin/viz.h"

#define DIM 8
#define WIDTH 200
#define HEIGHT 150

static int checks = 0;
static int failures = 0;

static void check(int condition, const char* what)
{
    ++checks;
    if (!condition) {
        ++failures;
        printf("  FAIL %s (%s)\n", what, vt_last_error());
    } else {
        printf("  ok   %s\n", what);
    }
}

static vt_property property(const char* name)
{
    vt_property p = 0;
    if (vt_property_find(name, &p) != VT_OK) {
        printf("  no property %s\n", name);
    }
    return p;
}

static const uint8_t* pixel(const uint8_t* image, const double fx, const double fy)
{
    const int x = (int)(fx * (WIDTH - 1)), y = (int)(fy * (HEIGHT - 1));
    return image + ((size_t)y * WIDTH + (size_t)x) * 4;
}

static void run(const uint32_t flags, const char* label)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity cloud = 0, blocker = 0, sun = 0, camera = 0;
    vtv_volume field = 0;
    vtv_volume_desc vdesc;
    float* data = (float*)malloc(sizeof(float) * DIM * DIM * DIM);
    uint8_t* image = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint32_t w = 0, h = 0;
    int32_t quit = 0;
    int i;
    const uint8_t *box, *vol, *clear;

    printf("\n%s\n", label);
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.title = "viz gpu test";
    desc.width = 320;
    desc.height = 240;
    desc.flags = flags | VT_ENGINE_HIDDEN;
    if (vt_engine_create(&desc, &engine) != VT_OK) {
        printf("  skipped: no GPU engine (%s)\n", vt_last_error());
        free(data);
        free(image);
        return;
    }
    for (i = 0; i < DIM * DIM * DIM; ++i) {
        data[i] = 1.0f;
    }
    memset(&vdesc, 0, sizeof(vdesc));
    vdesc.size = sizeof(vdesc);
    vdesc.dims[0] = vdesc.dims[1] = vdesc.dims[2] = DIM;
    vdesc.data = data;
    vdesc.count = DIM * DIM * DIM;
    vdesc.domain_min = (vt_vec3){-1, -1, -1};
    vdesc.domain_max = (vt_vec3){1, 1, 1};

    check(vtv_volume_create(engine, &vdesc, &field) == VT_OK &&
        vt_entity_create(engine, 0, "Cloud", &cloud) == VT_OK &&
        vt_component_add(engine, cloud, "volumeRender") == VT_OK && vtv_entity_set_volume(engine, cloud, field) == VT_OK,
        "a uniform volume rendered directly");
    vt_set_bool(engine, cloud, property("volumeRender.autoWindow"), 0);
    vt_set_float(engine, cloud, property("volumeRender.windowMin"), 0.0f);
    vt_set_float(engine, cloud, property("volumeRender.windowMax"), 1.0f);
    vt_set_text(engine, cloud, property("volumeRender.transferFunction"), "grayscale");
    vt_set_float(engine, cloud, property("volumeRender.density"), 50.0f);
    vt_set_float(engine, cloud, property("volumeRender.threshold"), 0.0f);

    check(vt_entity_create(engine, 0, "Blocker", &blocker) == VT_OK &&
        vt_component_add(engine, blocker, "render") == VT_OK &&
        vt_set_text(engine, blocker, property("render.type"), "box") == VT_OK &&
        vt_set_vec3(engine, blocker, property("node.position"), (vt_vec3){-0.75f, 0, 1.6f}) == VT_OK &&
        vt_set_vec3(engine, blocker, property("node.scale"), (vt_vec3){1.5f, 3, 0.2f}) == VT_OK,
        "an opaque box in front of its left half");
    vt_entity_create(engine, 0, "Sun", &sun);
    vt_component_add(engine, sun, "light");
    vt_set_vec3(engine, sun, property("node.rotation"), (vt_vec3){40, 20, 0});

    check(vt_entity_create(engine, 0, "Camera", &camera) == VT_OK && vt_component_add(engine, camera, "camera") == VT_OK &&
        vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0, 0.5f, 1}) == VT_OK &&
        vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0, 0, 4}) == VT_OK,
        "a camera looking down -z");
    check(vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT) == VT_OK, "rendering offscreen, smaller than the window");
    for (i = 0; i < 6; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    check(vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h) == VT_OK &&
        w == WIDTH && h == HEIGHT, "its frame is read back");

    box = pixel(image, 0.25, 0.5);
    vol = pixel(image, 0.65, 0.5);
    clear = pixel(image, 0.95, 0.5);
    printf("  box (%d %d %d), volume (%d %d %d), clear (%d %d %d)\n", box[0], box[1], box[2], vol[0], vol[1], vol[2],
        clear[0], clear[1], clear[2]);
    check(box[2] < box[0] + 40 && box[0] > 60 && box[0] < 240, "the box covers the left: lit grey, not blue, not the volume");
    check(vol[0] > 200 && vol[1] > 200 && vol[2] > 200, "the volume shows on the right: its rays reach past the box's depth");
    check(clear[2] > 100 && clear[0] < 40, "beyond the volume, the clear colour");

    vt_engine_destroy(engine);
    free(data);
    free(image);
}

/* A uniform volume whose left half (x < 0) is missing, drawn with a transfer function given by
 * hand at data values: red at 0, green at 1 and 2 (the volume holds 2), all opaque. A missing
 * sample drawn at all would be red, the bottom of the window, so the gap showing the clear colour
 * says it was skipped. */
static void missingAndStops(void)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity cloud = 0, camera = 0;
    vtv_volume field = 0;
    vtv_volume_info info;
    const char* path = "viz-capi-gpu-missing.nrrd";
    float* data = (float*)malloc(sizeof(float) * DIM * DIM * DIM);
    uint8_t* image = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint32_t w = 0, h = 0;
    uint16_t probe = 1;
    int32_t quit = 0;
    int i, x, y, z;
    const uint8_t *gap, *vol;
    const vtv_color_stop stops[3] = {{2.0f, {0, 1, 0, 1}}, {0.0f, {1, 0, 0, 1}}, {1.0f, {0, 1, 0, 1}}};
    const vtv_color_stop clearStops[2] = {{0.0f, {1, 1, 1, 0}}, {2.0f, {1, 1, 1, 0}}};
    FILE* f;

    printf("\nmissing samples and a transfer function given by hand\n");
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.title = "viz gpu test";
    desc.width = 320;
    desc.height = 240;
    desc.flags = VT_ENGINE_NO_ANTIALIAS | VT_ENGINE_HIDDEN;
    if (vt_engine_create(&desc, &engine) != VT_OK) {
        printf("  skipped: no GPU engine (%s)\n", vt_last_error());
        free(data);
        free(image);
        return;
    }
    /* Through a file: a NaN sample is read as missing. */
    for (z = 0; z < DIM; ++z) {
        for (y = 0; y < DIM; ++y) {
            for (x = 0; x < DIM; ++x) {
                data[((size_t)z * DIM + y) * DIM + x] = x < DIM / 2 ? NAN : 2.0f;
            }
        }
    }
    f = fopen(path, "wb");
    if (f) {
        fprintf(f, "NRRD0004\ntype: float\ndimension: 3\nsizes: %d %d %d\nspacings: %.9g %.9g %.9g\n"
                   "space origin: (-1,-1,-1)\nencoding: raw\nendian: %s\n\n",
            DIM, DIM, DIM, 2.0 / (DIM - 1), 2.0 / (DIM - 1), 2.0 / (DIM - 1), *(const uint8_t*)&probe ? "little" : "big");
        fwrite(data, sizeof(float), (size_t)DIM * DIM * DIM, f);
        fclose(f);
    }
    memset(&info, 0, sizeof(info));
    info.size = sizeof(info);
    check(f != NULL && vtv_volume_load(engine, path, &field) == VT_OK && vtv_volume_get_info(engine, field, &info) == VT_OK &&
        info.missing_count == (uint64_t)DIM * DIM * (DIM / 2) && info.value_min == 2.0f && info.value_max == 2.0f,
        "a volume whose left half is missing");
    remove(path);
    check(vt_entity_create(engine, 0, "Cloud", &cloud) == VT_OK && vt_component_add(engine, cloud, "volumeRender") == VT_OK &&
        vtv_entity_set_volume(engine, cloud, field) == VT_OK, "rendered directly");
    vt_set_float(engine, cloud, property("volumeRender.density"), 50.0f);
    vt_set_float(engine, cloud, property("volumeRender.threshold"), 0.0f);
    vt_set_float(engine, cloud, property("volumeRender.brightness"), 1.0f);
    check(vtv_volume_render_set_transfer_function(engine, cloud, stops, 3, VTV_STOPS_VALUES) == VT_OK &&
        vt_set_text(engine, cloud, property("volumeRender.opacityFrom"), "transferFunction") == VT_OK,
        "with stops at data values (given out of order), opacity from their alpha");
    check(vt_entity_create(engine, 0, "Camera", &camera) == VT_OK && vt_component_add(engine, camera, "camera") == VT_OK &&
        vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0, 0.5f, 1}) == VT_OK &&
        vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0, 0, 4}) == VT_OK &&
        vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT) == VT_OK, "a camera looking down -z, offscreen");
    for (i = 0; i < 6; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    check(vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h) == VT_OK, "its frame is read back");
    gap = pixel(image, 0.40, 0.5);
    vol = pixel(image, 0.60, 0.5);
    printf("  gap (%d %d %d), volume (%d %d %d)\n", gap[0], gap[1], gap[2], vol[0], vol[1], vol[2]);
    check(gap[2] > 100 && gap[0] < 40 && gap[1] < 40, "the missing half is transparent: the clear colour shows through");
    check(vol[1] > 200 && vol[0] < 60 && vol[2] < 60,
        "the present half is the colour the stops give its value (green at 2, not the red at 0)");

    check(vtv_volume_render_set_transfer_function(engine, cloud, clearStops, 2, VTV_STOPS_VALUES) == VT_OK, "stops of alpha 0");
    for (i = 0; i < 3; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    vol = pixel(image, 0.60, 0.5);
    check(vol[2] > 100 && vol[0] < 40 && vol[1] < 40, "make the volume transparent: the alpha is the stops'");

    check(vtv_volume_render_set_transfer_function(engine, cloud, NULL, 0, VTV_STOPS_WINDOW) == VT_OK &&
        vt_set_text(engine, cloud, property("volumeRender.transferFunction"), "grayscale") == VT_OK &&
        vt_set_text(engine, cloud, property("volumeRender.opacityFrom"), "ramp") == VT_OK &&
        vt_set_bool(engine, cloud, property("volumeRender.autoWindow"), 0) == VT_OK &&
        vt_set_float(engine, cloud, property("volumeRender.windowMin"), 0.0f) == VT_OK &&
        vt_set_float(engine, cloud, property("volumeRender.windowMax"), 2.0f) == VT_OK, "no stops: back to a preset and the ramp");
    for (i = 0; i < 3; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    gap = pixel(image, 0.40, 0.5);
    vol = pixel(image, 0.60, 0.5);
    printf("  gap (%d %d %d), volume (%d %d %d)\n", gap[0], gap[1], gap[2], vol[0], vol[1], vol[2]);
    check(vol[0] > 200 && vol[1] > 200 && vol[2] > 200 && gap[2] > 100 && gap[0] < 40,
        "the present half white at the window's top, the gap still clear");

    check(vtv_volume_render_set_transfer_function(engine, camera, stops, 3, VTV_STOPS_VALUES) == VT_ERROR_NO_TARGET,
        "an entity with no volumeRender is VT_ERROR_NO_TARGET");
    check(vtv_volume_render_set_transfer_function(engine, cloud, NULL, 2, VTV_STOPS_VALUES) == VT_ERROR_INVALID_ARGUMENT &&
        vtv_volume_render_set_transfer_function(engine, cloud, stops, 3, (vtv_stop_space)7) == VT_ERROR_INVALID_ARGUMENT,
        "a count with no stops, or an unknown space, is refused");

    vt_engine_destroy(engine);
    free(data);
    free(image);
}

/* A volume rising from 0 at its back (z = -1) to 1 at its front (z = 1), seen from the front:
 * every ray through it crosses the value 0.5 at the plane z = 0 and meets its largest value, 1,
 * on the front face. One frame for each way a ray can treat its samples. */
static void modes(void)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity cloud = 0, camera = 0;
    vtv_volume field = 0;
    vtv_volume_desc vdesc;
    float* data = (float*)malloc(sizeof(float) * DIM * DIM * DIM);
    uint8_t* image = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint32_t w = 0, h = 0;
    int32_t quit = 0;
    int i, x, y, z;
    const uint8_t *mid, *clear;
    uint8_t unlit[3];

    printf("\nmodes: composite, an isosurface in it, lighting, maximum\n");
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.title = "viz gpu test";
    desc.width = 320;
    desc.height = 240;
    desc.flags = VT_ENGINE_NO_ANTIALIAS | VT_ENGINE_HIDDEN;
    if (vt_engine_create(&desc, &engine) != VT_OK) {
        printf("  skipped: no GPU engine (%s)\n", vt_last_error());
        free(data);
        free(image);
        return;
    }
    for (z = 0; z < DIM; ++z) {
        for (y = 0; y < DIM; ++y) {
            for (x = 0; x < DIM; ++x) {
                data[((size_t)z * DIM + y) * DIM + x] = (float)z / (float)(DIM - 1);
            }
        }
    }
    memset(&vdesc, 0, sizeof(vdesc));
    vdesc.size = sizeof(vdesc);
    vdesc.dims[0] = vdesc.dims[1] = vdesc.dims[2] = DIM;
    vdesc.data = data;
    vdesc.count = DIM * DIM * DIM;
    vdesc.domain_min = (vt_vec3){-1, -1, -1};
    vdesc.domain_max = (vt_vec3){1, 1, 1};
    check(vtv_volume_create(engine, &vdesc, &field) == VT_OK && vt_entity_create(engine, 0, "Cloud", &cloud) == VT_OK &&
        vt_component_add(engine, cloud, "volumeRender") == VT_OK && vtv_entity_set_volume(engine, cloud, field) == VT_OK,
        "a volume rising toward the viewer");
    vt_set_text(engine, cloud, property("volumeRender.transferFunction"), "grayscale");
    vt_set_float(engine, cloud, property("volumeRender.threshold"), 0.0f);
    vt_set_float(engine, cloud, property("volumeRender.density"), 0.0f);
    check(vt_entity_create(engine, 0, "Camera", &camera) == VT_OK && vt_component_add(engine, camera, "camera") == VT_OK &&
        vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0, 0.5f, 1}) == VT_OK &&
        vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0, 0, 4}) == VT_OK &&
        vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT) == VT_OK, "a camera looking down -z, offscreen");

#define SHOOT()                                                                                    \
    for (i = 0; i < 4; ++i) {                                                                      \
        vt_frame(engine, 1.0f / 60.0f, &quit);                                                     \
    }                                                                                              \
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);              \
    mid = pixel(image, 0.5, 0.5);                                                                  \
    clear = pixel(image, 0.95, 0.5);                                                               \
    printf("  middle (%d %d %d), beside (%d %d %d)\n", mid[0], mid[1], mid[2], clear[0], clear[1], clear[2])

    SHOOT();
    check(mid[2] > 100 && mid[0] < 40 && mid[1] < 40, "composite at density 0: nothing, the clear colour");

    check(vt_set_bool(engine, cloud, property("volumeRender.isosurface"), 1) == VT_OK &&
        vt_set_float(engine, cloud, property("volumeRender.isovalue"), 0.5f) == VT_OK &&
        vt_set_color(engine, cloud, property("volumeRender.isoColor"), (vt_color){1, 0, 0, 1}) == VT_OK &&
        vt_set_float(engine, cloud, property("volumeRender.specular"), 0.0f) == VT_OK,
        "an isosurface at 0.5, red, with no highlight");
    SHOOT();
    check(mid[0] > 200 && mid[1] < 40 && mid[2] < 40, "the surface is drawn where rays cross it: red, facing the eye");
    check(clear[2] > 100 && clear[0] < 40, "and not beside the volume");
    check(vt_set_float(engine, cloud, property("volumeRender.isovalue"), 5.0f) == VT_OK, "an isovalue the volume never reaches");
    SHOOT();
    check(mid[2] > 100 && mid[0] < 40, "draws no surface");
    check(vt_set_float(engine, cloud, property("volumeRender.isovalue"), 0.5f) == VT_OK &&
        vt_set_color(engine, cloud, property("volumeRender.isoColor"), (vt_color){1, 0, 0, 0.5f}) == VT_OK, "at half opacity");
    SHOOT();
    check(mid[0] > 100 && mid[0] < 230 && mid[2] > 40, "the surface lets half the clear colour through");
    vt_set_bool(engine, cloud, property("volumeRender.isosurface"), 0);

    /* Lighting: thick enough to be opaque, so the middle is the front samples' colour, and a
     * window twice the data's so that colour is a mid grey with room above it. The field's
     * gradient runs along the view there: a surface facing the headlight. So lit with little
     * ambient the grey stays as bright (the facing term makes up what the ambient alone would
     * lose), and a full highlight on top of it takes it to white. */
    vt_set_float(engine, cloud, property("volumeRender.density"), 50.0f);
    vt_set_bool(engine, cloud, property("volumeRender.autoWindow"), 0);
    vt_set_float(engine, cloud, property("volumeRender.windowMin"), 0.0f);
    vt_set_float(engine, cloud, property("volumeRender.windowMax"), 2.0f);
    SHOOT();
    check(mid[0] > 150 && mid[0] < 215 && mid[1] == mid[0], "composite, thick: the front samples, a mid grey");
    unlit[0] = mid[0];
    check(vt_set_bool(engine, cloud, property("volumeRender.lighting"), 1) == VT_OK &&
        vt_set_float(engine, cloud, property("volumeRender.ambient"), 0.2f) == VT_OK &&
        vt_set_float(engine, cloud, property("volumeRender.specular"), 0.0f) == VT_OK, "lit, with little ambient and no highlight");
    SHOOT();
    check(abs((int)mid[0] - (int)unlit[0]) < 12, "samples facing the eye stay as bright: the facing term, not the ambient alone");
    check(clear[2] > 100 && clear[0] < 40, "(the lit variant draws nothing beside the volume)");
    check(vt_set_float(engine, cloud, property("volumeRender.specular"), 1.0f) == VT_OK, "with a full highlight");
    SHOOT();
    check(mid[0] > 245 && mid[1] > 245 && mid[2] > 245, "they go to white: the samples are lit, by the light's numbers");
    vt_set_bool(engine, cloud, property("volumeRender.autoWindow"), 1);
    vt_set_bool(engine, cloud, property("volumeRender.lighting"), 0);

    check(vt_set_text(engine, cloud, property("volumeRender.mode"), "maximum") == VT_OK &&
        vt_set_float(engine, cloud, property("volumeRender.density"), 0.0f) == VT_OK, "maximum, whatever the density");
    SHOOT();
    check(mid[0] > 240 && mid[1] > 240 && mid[2] > 240, "each ray shows its largest value: white, the front face's 1");
    check(clear[2] > 100 && clear[0] < 40, "and nothing beside the volume");
    check(vt_set_float(engine, cloud, property("volumeRender.threshold"), 0.99f) == VT_OK, "(a threshold just under the top)");
    SHOOT();
    check(mid[0] > 240, "a largest value above the threshold is still drawn");
#undef SHOOT

    vt_engine_destroy(engine);
    free(data);
    free(image);
}

int main(void)
{
    vtv_register_types();
    modes();
    missingAndStops();
    run(0, "multisampled (the window's 4x)");
    run(VT_ENGINE_NO_ANTIALIAS, "single-sampled");
    printf("viz-capi-gpu: %d passed, %d failed\n", checks - failures, failures);
    return failures == 0 ? 0 : 1;
}
