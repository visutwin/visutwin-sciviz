/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2025-2026 Arnis Lektauers
 *
 * Created by Arnis Lektauers on 12.11.2026
 *
 * GPU readback of volume rendering through the C APIs (label gpu). The raymarch must stop at the
 * scene depth copied from the camera's own target, not the window's back buffer, so an opaque box
 * covers the left of a dense volume. Run with and without MSAA, at a size unlike the window's.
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

/* A volume missing its left half; missing samples would draw red, so seeing the clear colour
 * there proves they are skipped. */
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
    /* A NaN sample in a file is read as missing. */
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

/* Three volumes in one march: channel 1 red on the left, channel 2 blue at the bottom, so the
 * quarters are red, red+blue, blue and the green clear colour. */
static void channels(void)
{
    enum { SMALL = 6 };
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity cloud = 0, camera = 0;
    vtv_volume empty = 0, left = 0, low = 0;
    vtv_volume_desc vdesc;
    vtv_channel_look look;
    float* data = (float*)malloc(sizeof(float) * DIM * DIM * DIM);
    float small[SMALL * SMALL * SMALL];
    uint8_t* image = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint32_t w = 0, h = 0;
    int32_t quit = 0, count = -1;
    int i, x, y, z;
    const uint8_t *tl, *bl, *br, *tr;
    const vtv_color_stop redStops[2] = {{0.0f, {1, 0, 0, 0}}, {1.0f, {1, 0, 0, 1}}};
    const vtv_color_stop blueStops[2] = {{0.0f, {0, 0, 1, 0}}, {1.0f, {0, 0, 1, 1}}};

    printf("\nseveral volumes in one march\n");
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
    memset(&vdesc, 0, sizeof(vdesc));
    vdesc.size = sizeof(vdesc);
    vdesc.dims[0] = vdesc.dims[1] = vdesc.dims[2] = DIM;
    vdesc.count = (size_t)DIM * DIM * DIM;
    vdesc.domain_min.x = vdesc.domain_min.y = vdesc.domain_min.z = -1.0f;
    vdesc.domain_max.x = vdesc.domain_max.y = vdesc.domain_max.z = 1.0f;
    vdesc.data = data;
    for (i = 0; i < DIM * DIM * DIM; ++i) data[i] = 0.0f;
    check(vtv_volume_create(engine, &vdesc, &empty) == VT_OK, "a first volume of zeros");
    for (z = 0; z < DIM; ++z) {
        for (y = 0; y < DIM; ++y) {
            for (x = 0; x < DIM; ++x) {
                data[((size_t)z * DIM + y) * DIM + x] = x < DIM / 2 ? 1.0f : 0.0f;
            }
        }
    }
    check(vtv_volume_create(engine, &vdesc, &left) == VT_OK, "a volume of 1 in its left half");
    for (z = 0; z < SMALL; ++z) {
        for (y = 0; y < SMALL; ++y) {
            for (x = 0; x < SMALL; ++x) {
                small[(z * SMALL + y) * SMALL + x] = y < SMALL / 2 ? 1.0f : 0.0f;
            }
        }
    }
    vdesc.dims[0] = vdesc.dims[1] = vdesc.dims[2] = SMALL;
    vdesc.count = (size_t)SMALL * SMALL * SMALL;
    vdesc.data = small;
    /* A channel is drawn over the first volume's box, whatever its own box. */
    vdesc.domain_min.x = vdesc.domain_min.y = vdesc.domain_min.z = 10.0f;
    vdesc.domain_max.x = vdesc.domain_max.y = vdesc.domain_max.z = 11.0f;
    check(vtv_volume_create(engine, &vdesc, &low) == VT_OK, "a coarser volume of 1 in its lower half");

    check(vt_entity_create(engine, 0, "Cloud", &cloud) == VT_OK && vt_component_add(engine, cloud, "volumeRender") == VT_OK &&
        vtv_entity_set_volume(engine, cloud, empty) == VT_OK &&
        vt_set_bool(engine, cloud, property("volumeRender.autoWindow"), 0) == VT_OK &&
        vt_set_float(engine, cloud, property("volumeRender.windowMin"), 0.0f) == VT_OK &&
        vt_set_float(engine, cloud, property("volumeRender.windowMax"), 1.0f) == VT_OK, "the first rendered: nothing to see");
    memset(&look, 0, sizeof(look));
    look.size = sizeof(look);
    look.enabled = 1;
    look.opacity_from = 1;
    look.density = 50.0f;
    look.threshold = 0.0f;
    look.auto_window = 0;
    look.window_min = 0.0f;
    look.window_max = 1.0f;
    check(vtv_volume_render_set_channel(engine, cloud, 1, left) == VT_OK &&
        vtv_volume_render_set_channel_look(engine, cloud, 1, &look) == VT_OK &&
        vtv_volume_render_set_channel_transfer_function(engine, cloud, 1, redStops, 2, VTV_STOPS_WINDOW) == VT_OK &&
        vtv_volume_render_set_channel(engine, cloud, 3, low) == VT_OK &&
        vtv_volume_render_set_channel_look(engine, cloud, 3, &look) == VT_OK &&
        vtv_volume_render_set_channel_transfer_function(engine, cloud, 3, blueStops, 2, VTV_STOPS_WINDOW) == VT_OK,
        "the other two as channels 1 and 3, red and blue, opaque where they are 1");
    check(vt_entity_create(engine, 0, "Camera", &camera) == VT_OK && vt_component_add(engine, camera, "camera") == VT_OK &&
        vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0.5f, 0, 1}) == VT_OK &&
        vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0, 0, 4}) == VT_OK &&
        vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT) == VT_OK, "a camera looking down -z, offscreen");
    for (i = 0; i < 6; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    check(vt_get_int(engine, cloud, property("volumeRender.channelCount"), &count) == VT_OK && count == 2 &&
        vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h) == VT_OK,
        "two channels mixed in; the frame is read back");
    tl = pixel(image, 0.42, 0.40);
    bl = pixel(image, 0.42, 0.60);
    br = pixel(image, 0.58, 0.60);
    tr = pixel(image, 0.58, 0.40);
    printf("  top left (%d %d %d), bottom left (%d %d %d), bottom right (%d %d %d), top right (%d %d %d)\n", tl[0], tl[1], tl[2],
        bl[0], bl[1], bl[2], br[0], br[1], br[2], tr[0], tr[1], tr[2]);
    check(tl[0] > 200 && tl[1] < 40 && tl[2] < 40, "where only channel 1 is, its red");
    check(br[2] > 200 && br[0] < 40 && br[1] < 40, "where only channel 3 is, its blue, over the first volume's box");
    check(bl[0] > 80 && bl[2] > 80 && bl[1] < 40, "where both are, the two mixed");
    check(tr[1] > 100 && tr[0] < 40 && tr[2] < 40, "where neither is, the clear colour");

    look.enabled = 0;
    check(vtv_volume_render_set_channel_look(engine, cloud, 1, &look) == VT_OK, "channel 1 not enabled");
    for (i = 0; i < 4; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    tl = pixel(image, 0.42, 0.40);
    bl = pixel(image, 0.42, 0.60);
    printf("  top left (%d %d %d), bottom left (%d %d %d)\n", tl[0], tl[1], tl[2], bl[0], bl[1], bl[2]);
    check(vt_get_int(engine, cloud, property("volumeRender.channelCount"), &count) == VT_OK && count == 1 &&
        tl[1] > 100 && tl[0] < 40 && bl[2] > 200 && bl[0] < 40, "leaves channel 3's blue alone, in the one row left");

    check(vtv_volume_render_set_channel(engine, cloud, 3, 0) == VT_OK, "channel 3 taken away");
    for (i = 0; i < 4; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    bl = pixel(image, 0.42, 0.60);
    check(bl[1] > 100 && bl[0] < 40 && bl[2] < 40, "and nothing is left to see");

    /* A channel's own isosurface at z = 0, drawn yellow; its transfer function shows nothing. */
    {
        const vtv_color_stop nothing[2] = {{0.0f, {1, 1, 1, 0}}, {1.0f, {1, 1, 1, 0}}};
        vtv_volume rising = 0;
        const uint8_t* mid;
        vdesc.dims[0] = vdesc.dims[1] = vdesc.dims[2] = DIM;
        vdesc.count = (size_t)DIM * DIM * DIM;
        vdesc.data = data;
        for (z = 0; z < DIM; ++z) {
            for (y = 0; y < DIM; ++y) {
                for (x = 0; x < DIM; ++x) {
                    data[((size_t)z * DIM + y) * DIM + x] = (float)z / (float)(DIM - 1);
                }
            }
        }
        look.enabled = 1;
        look.isosurface = 1;
        look.isovalue = 0.5f;
        look.iso_color = (vt_color){1, 1, 0, 1};
        check(vtv_volume_create(engine, &vdesc, &rising) == VT_OK && vtv_volume_render_set_channel(engine, cloud, 2, rising) == VT_OK &&
            vtv_volume_render_set_channel_look(engine, cloud, 2, &look) == VT_OK &&
            vtv_volume_render_set_channel_transfer_function(engine, cloud, 2, nothing, 2, VTV_STOPS_WINDOW) == VT_OK,
            "channel 2: a volume rising toward the camera, its own isosurface at 0.5 in yellow");
        for (i = 0; i < 4; ++i) {
            vt_frame(engine, 1.0f / 60.0f, &quit);
        }
        vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
        mid = pixel(image, 0.5, 0.5);
        printf("  middle (%d %d %d)\n", mid[0], mid[1], mid[2]);
        check(mid[0] > 200 && mid[1] > 200 && mid[2] < mid[0] - 60,
            "the channel's surface is drawn: yellow, with the highlight of a surface facing the eye");

        look.isosurface = 0;
        check(vtv_volume_render_set_channel_look(engine, cloud, 2, &look) == VT_OK, "its isosurface off");
        for (i = 0; i < 4; ++i) {
            vt_frame(engine, 1.0f / 60.0f, &quit);
        }
        vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
        mid = pixel(image, 0.5, 0.5);
        check(mid[1] > 100 && mid[0] < 40 && mid[2] < 40, "and the surface is gone");

        /* Channel 1 is uniform inside, so lighting leaves it unchanged. */
        look.enabled = 1;
        check(vtv_volume_render_set_channel_look(engine, cloud, 1, &look) == VT_OK &&
            vtv_volume_render_set_channel_transfer_function(engine, cloud, 1, redStops, 2, VTV_STOPS_WINDOW) == VT_OK &&
            vt_set_bool(engine, cloud, property("volumeRender.lighting"), 1) == VT_OK, "channel 1 back, and lighting on");
        for (i = 0; i < 4; ++i) {
            vt_frame(engine, 1.0f / 60.0f, &quit);
        }
        vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
        tl = pixel(image, 0.42, 0.40);
        tr = pixel(image, 0.58, 0.40);
        printf("  top left (%d %d %d), top right (%d %d %d)\n", tl[0], tl[1], tl[2], tr[0], tr[1], tr[2]);
        check(tl[0] > 150 && tl[1] < 60 && tl[2] < 60 && tr[1] > 100 && tr[0] < 40,
            "each field lit by its own gradient: the red half still red, the rest still clear");
    }

    vt_engine_destroy(engine);
    free(data);
    free(image);
}

/* A volume ramping 0 (back) to 1 (front): each ray crosses 0.5 at z = 0. One frame per ray mode. */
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

    /* Lighting on an opaque front face facing the headlight: low ambient keeps the grey, a full
     * highlight takes it to white. */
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

/* A legend in screen pixels (320x240) read back at 200x150, so 5 frame pixels per 8 screen pixels.
 * The 17px inset places the 1px tick at 0.4 over a frame pixel centre (row 99). */
static int red(const uint8_t* image, const int x, const int y)
{
    return image[((size_t)y * WIDTH + (size_t)x) * 4];
}

static int anyAbove(const uint8_t* image, const int level, const int x0, const int x1, const int y0, const int y1)
{
    int x, y;
    for (y = y0; y <= y1; ++y) {
        for (x = x0; x <= x1; ++x) {
            if (red(image, x, y) > level) {
                return 1;
            }
        }
    }
    return 0;
}

static void legend(void)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity cloud = 0, camera = 0, key = 0;
    vtv_volume field = 0;
    vtv_volume_desc vdesc;
    float* data = (float*)malloc(sizeof(float) * DIM * DIM * DIM);
    uint8_t* image = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    char text[256];
    size_t length = 0;
    uint32_t w = 0, h = 0;
    int32_t quit = 0, flag = 0;
    int i;

    printf("\na colour legend\n");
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
    vtv_volume_create(engine, &vdesc, &field);
    vt_entity_create(engine, 0, "Cloud", &cloud);
    vt_component_add(engine, cloud, "volumeRender");
    vtv_entity_set_volume(engine, cloud, field);
    vt_set_text(engine, cloud, property("volumeRender.transferFunction"), "grayscale");
    vt_set_float(engine, cloud, property("volumeRender.density"), 0.0f);   /* the volume itself unseen */
    vt_set_bool(engine, cloud, property("volumeRender.autoWindow"), 0);
    vt_set_float(engine, cloud, property("volumeRender.windowMin"), 0.0f);
    vt_set_float(engine, cloud, property("volumeRender.windowMax"), 1.0f);
    vt_entity_create(engine, 0, "Camera", &camera);
    vt_component_add(engine, camera, "camera");
    vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0, 0.5f, 1});
    vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0, 0, 4});
    vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT);

    check(vt_entity_create(engine, 0, "Legend", &key) == VT_OK && vt_component_add(engine, key, "colorLegend") == VT_OK &&
        vt_set_entity(engine, key, property("colorLegend.source"), cloud) == VT_OK &&
        vt_set_text(engine, key, property("colorLegend.corner"), "bottomLeft") == VT_OK &&
        vt_set_float(engine, key, property("colorLegend.barWidth"), 48.0f) == VT_OK &&
        vt_set_float(engine, key, property("colorLegend.barLength"), 160.0f) == VT_OK &&
        vt_set_float(engine, key, property("colorLegend.margin"), 17.0f) == VT_OK &&
        vt_set_int(engine, key, property("colorLegend.fontSize"), 24) == VT_OK, "a legend for the volume, bottom left");
    for (i = 0; i < 6; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    check(vt_get_bool(engine, key, property("colorLegend.shown"), &flag) == VT_OK && flag == 1 &&
        vt_get_bool(engine, key, property("colorLegend.hasText"), &flag) == VT_OK && flag == 0,
        "it is shown, without text: no font was given");
    check(vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h) == VT_OK, "the frame is read back");
    printf("  bar, bottom to top: %d %d %d; beside it %d\n", red(image, 25, 135), red(image, 25, 90), red(image, 25, 45),
        red(image, 60, 90));
    check(red(image, 25, 135) < 40 && red(image, 25, 45) > 215 && red(image, 25, 90) > 100 && red(image, 25, 90) < 160,
        "the bar is the transfer function, its start at the bottom: dark, mid grey, light");
    check(red(image, 5, 90) < 40 && red(image, 25, 147) < 40 && red(image, 25, 30) < 40,
        "it sits a margin in from the corner, and is as long as asked");
    check(anyAbove(image, 40, 42, 43, 98, 100) && !anyAbove(image, 40, 42, 43, 86, 94) && !anyAbove(image, 40, 42, 43, 104, 112),
        "a tick mark stands beside it at 0.4, and none between the ticks");
    check(!anyAbove(image, 40, 48, 150, 30, 148), "and nothing else is drawn: no labels");

#ifdef VTV_TEST_FONT
    check(vt_set_string(engine, key, property("colorLegend.fontFile"), VTV_TEST_FONT) == VT_OK, "given a font file");
    for (i = 0; i < 4; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    check(vt_get_bool(engine, key, property("colorLegend.hasText"), &flag) == VT_OK && flag == 1, "it has text");
    check(anyAbove(image, 150, 48, 90, 95, 105), "a label is drawn beside the tick at 0.4");
    check(anyAbove(image, 150, 48, 90, 35, 45) && anyAbove(image, 150, 48, 90, 135, 145), "and beside the ticks at the bar's two ends");
    check(red(image, 25, 135) < 40 && red(image, 25, 45) > 215, "the bar stays where it was");
    check(vt_set_string(engine, key, property("colorLegend.fontFile"), "no-such-font.json") == VT_OK, "a font file that is not there");
    for (i = 0; i < 4; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    check(vt_get_bool(engine, key, property("colorLegend.hasText"), &flag) == VT_OK && flag == 0 &&
        !anyAbove(image, 40, 48, 150, 30, 148) && red(image, 25, 45) > 215, "leaves the bar and ticks, without text");
#else
    printf("  (no font file found beside this checkout: the labels are not drawn)\n");
#endif

    check(vt_get_string(engine, key, property("colorLegend.tickLabels"), text, sizeof(text), &length) == VT_OK &&
        strcmp(text, "0.0 0.2 0.4 0.6 0.8 1.0") == 0, "its ticks are the round numbers of the window");
    check(vt_set_text(engine, key, property("colorLegend.corner"), "topRight") == VT_OK, "moved to the top right");
    for (i = 0; i < 4; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    check(red(image, 25, 90) < 40 && anyAbove(image, 150, 150, 190, 10, 30),
        "the bottom left is clear and the bar is at the top right");
    check(vt_component_remove(engine, key, "colorLegend") == VT_OK, "removed");
    for (i = 0; i < 3; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    check(!anyAbove(image, 40, 0, WIDTH - 1, 0, HEIGHT - 1), "nothing of it is left on screen");

    vt_engine_destroy(engine);
    free(data);
    free(image);
}

/* Two streamlines along x at y = 0.4 (seed 0) and -0.4 (seed 1): a click maps to a seed index,
 * and a shared selection mutes, hides and thickens them. */

/* Runs of non-clear rows down the middle column (rows from the top); returns how many.
 * Unlit tube rims are black but count as drawn. */
static int runsDownTheMiddle(const uint8_t* image, int* first, int* last, const int capacity)
{
    int y, count = 0, inside = 0;
    for (y = 0; y < HEIGHT; ++y) {
        const uint8_t* p = image + ((size_t)y * WIDTH + (size_t)(WIDTH / 2)) * 4;
        const int drawn = p[0] > 40 || p[1] > 40 || p[2] < 100;
        if (drawn && !inside && count < capacity) {
            first[count] = y;
        }
        if (!drawn && inside && count < capacity) {
            last[count++] = y - 1;
        }
        inside = drawn;
    }
    return count;
}

static const uint8_t* middleOf(const uint8_t* image, const int first, const int last)
{
    return image + ((size_t)((first + last) / 2) * WIDTH + (size_t)(WIDTH / 2)) * 4;
}

static void selection(void)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity lines = 0, camera = 0, sun = 0, hitEntity = 0;
    vtv_vector_field wind = 0;
    vtv_vector_field_desc fdesc;
    vtv_selection picked = 0;
    const vt_vec3 seeds[2] = {{0.0f, 0.4f, 0.0f}, {0.0f, -0.4f, 0.0f}};
    const uint32_t one = 1;
    float* data = (float*)malloc(sizeof(float) * 3 * DIM * DIM * DIM);
    uint8_t* image = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint32_t w = 0, h = 0, index = 99, topIndex = 99;
    int32_t quit = 0, hit = -1, found = -1;
    vt_vec3 point = {0, 0, 0};
    int first[4], last[4], runs, i, thickness;
    const uint8_t *top, *bottom;

    printf("\na selection: a line clicked, the other muted\n");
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
    for (i = 0; i < DIM * DIM * DIM; ++i) {
        data[3 * i] = 1.0f;
        data[3 * i + 1] = 0.0f;
        data[3 * i + 2] = 0.0f;
    }
    memset(&fdesc, 0, sizeof(fdesc));
    fdesc.size = sizeof(fdesc);
    fdesc.dims[0] = fdesc.dims[1] = fdesc.dims[2] = DIM;
    fdesc.data = data;
    fdesc.count = (size_t)3 * DIM * DIM * DIM;
    fdesc.domain_min = (vt_vec3){-1, -1, -1};
    fdesc.domain_max = (vt_vec3){1, 1, 1};
    check(vtv_vector_field_create(engine, &fdesc, &wind) == VT_OK && vt_entity_create(engine, 0, "Lines", &lines) == VT_OK &&
        vt_component_add(engine, lines, "streamlines") == VT_OK && vtv_streamlines_set_field(engine, lines, wind) == VT_OK &&
        vtv_streamlines_set_seeds(engine, lines, seeds, 2) == VT_OK &&
        vt_set_text(engine, lines, property("streamlines.colorBy"), "solid") == VT_OK &&
        vt_set_color(engine, lines, property("streamlines.color"), (vt_color){1, 0, 0, 1}) == VT_OK &&
        vt_set_color(engine, lines, property("streamlines.mutedColor"), (vt_color){0, 1, 0, 1}) == VT_OK &&
        vt_set_float(engine, lines, property("streamlines.radius"), 0.03f) == VT_OK,
        "two streamlines of a wind along x, red; what is muted will be green");
    vt_entity_create(engine, 0, "Sun", &sun);
    vt_component_add(engine, sun, "light");
    vt_set_vec3(engine, sun, property("node.rotation"), (vt_vec3){-90, 0, 0});
    check(vt_entity_create(engine, 0, "Camera", &camera) == VT_OK && vt_component_add(engine, camera, "camera") == VT_OK &&
        vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0, 0.5f, 1}) == VT_OK &&
        vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0, 0, 4}) == VT_OK &&
        vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT) == VT_OK, "a camera looking down -z, offscreen");

#define SHOOT()                                                                                    \
    for (i = 0; i < 4; ++i) {                                                                      \
        vt_frame(engine, 1.0f / 60.0f, &quit);                                                     \
    }                                                                                              \
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);              \
    runs = runsDownTheMiddle(image, first, last, 4)

    SHOOT();
    check(runs == 2, "both are drawn: two bars down the frame's middle column");
    if (runs != 2) {
        printf("  (%d bars; the rest of this test needs two)\n", runs);
        vt_engine_destroy(engine);
        free(data);
        free(image);
        return;
    }
    top = middleOf(image, first[0], last[0]);
    bottom = middleOf(image, first[1], last[1]);
    thickness = last[1] - first[1] + 1;
    printf("  rows %d-%d (%d %d %d) and %d-%d (%d %d %d)\n", first[0], last[0], top[0], top[1], top[2], first[1], last[1],
        bottom[0], bottom[1], bottom[2]);
    check(top[0] > top[1] + 60 && bottom[0] > bottom[1] + 60, "both red");

    /* Window points from the top left; the window is 320 by 240. */
    check(vt_pick(engine, camera, 160.0f, ((float)(first[0] + last[0]) * 0.5f + 0.5f) * 240.0f / (float)HEIGHT, &hit, &hitEntity,
              &point) == VT_OK && hit == 1 && hitEntity == lines, "vt_pick on the upper bar hits the lines' entity");
    printf("  picked point (%.2f %.2f %.2f)\n", point.x, point.y, point.z);
    check(vtv_entity_line_at(engine, lines, point, &found, &topIndex) == VT_OK && found == 1 && topIndex == 0,
        "vtv_entity_line_at turns the point hit into the line: seed 0, the one at y = 0.4");
    check(vt_pick(engine, camera, 160.0f, ((float)(first[1] + last[1]) * 0.5f + 0.5f) * 240.0f / (float)HEIGHT, &hit, &hitEntity,
              &point) == VT_OK && hit == 1 && vtv_entity_line_at(engine, lines, point, &found, &index) == VT_OK && found == 1 &&
        index == 1, "and a click on the lower bar gives seed 1");
    check(vt_pick(engine, camera, 160.0f, 120.0f, &hit, &hitEntity, &point) == VT_OK && hit == 0,
        "between the two, nothing is hit");

    check(vtv_selection_create(engine, &picked) == VT_OK && vtv_entity_set_selection(engine, lines, picked) == VT_OK &&
        vtv_selection_set(engine, picked, VTV_SELECTED, &topIndex, 1) == VT_OK, "the clicked line is selected");
    SHOOT();
    check(runs == 2, "both are still drawn");
    if (runs == 2) {
        top = middleOf(image, first[0], last[0]);
        bottom = middleOf(image, first[1], last[1]);
        printf("  upper (%d %d %d), lower (%d %d %d)\n", top[0], top[1], top[2], bottom[0], bottom[1], bottom[2]);
        check(top[0] > top[1] + 60, "the selected line keeps its colour");
        check(bottom[1] > bottom[0] + 60, "the other takes the muted colour");
    }

    check(vtv_selection_set(engine, picked, VTV_HIGHLIGHTED, &one, 1) == VT_OK &&
        vt_set_float(engine, lines, property("streamlines.highlightScale"), 3.0f) == VT_OK, "the lower line highlighted, three times as thick");
    SHOOT();
    check(runs == 2 && last[1] - first[1] + 1 > 2 * thickness && last[0] - first[0] + 1 < 2 * thickness,
        "it is drawn thicker, the upper one as it was");
    if (runs == 2) {
        bottom = middleOf(image, first[1], last[1]);
        check(bottom[1] > bottom[0] + 60, "and muted still: highlighting is apart from selecting");
    }

    check(vtv_selection_set_filter(engine, picked, 1, &topIndex, 1) == VT_OK, "the upper line filtered out");
    SHOOT();
    check(runs == 1 && first[0] > HEIGHT / 2, "only the lower one is drawn");
    check(vt_pick(engine, camera, 160.0f, 240.0f * 0.38f, &hit, &hitEntity, &point) == VT_OK && hit == 0,
        "and where the upper one was, a click hits nothing");

    check(vtv_selection_set(engine, picked, VTV_SELECTED, NULL, 0) == VT_OK &&
        vtv_selection_set(engine, picked, VTV_HIGHLIGHTED, NULL, 0) == VT_OK &&
        vtv_selection_set_filter(engine, picked, 1, NULL, 0) == VT_OK, "nothing selected, highlighted or filtered");
    SHOOT();
    check(runs == 2, "both are drawn again");
    if (runs == 2) {
        top = middleOf(image, first[0], last[0]);
        bottom = middleOf(image, first[1], last[1]);
        check(top[0] > top[1] + 60 && bottom[0] > bottom[1] + 60 && last[1] - first[1] + 1 < 2 * thickness,
            "both red, at their own thickness: with nothing selected nothing is muted");
    }
#undef SHOOT

    vt_engine_destroy(engine);
    free(data);
    free(image);
}

/* Empty-space skipping must not change the frame; then fewer samples while the view moves. */
#define SPARSE 48
static int framesDiffer(const uint8_t* a, const uint8_t* b)
{
    int worst = 0;
    size_t i;
    for (i = 0; i < (size_t)WIDTH * HEIGHT * 4; ++i) {
        const int d = abs((int)a[i] - (int)b[i]);
        if (d > worst) worst = d;
    }
    return worst;
}

static void skipping(void)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity cloud = 0, camera = 0;
    vtv_volume field = 0;
    vtv_volume_desc vdesc;
    float* data = (float*)malloc(sizeof(float) * SPARSE * SPARSE * SPARSE);
    uint8_t* skipped = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint8_t* marched = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint32_t w = 0, h = 0;
    int32_t quit = 0, steps = 0;
    float empty = 0.0f;
    int i, x, y, z, lit = 0;
    const vtv_color_stop stops[4] = {{0.0f, {0, 0, 1, 0}}, {0.3f, {0, 0, 1, 0}}, {0.5f, {1, 1, 0, 0.6f}}, {1.0f, {1, 0, 0, 1}}};

    printf("\nempty-space skipping and fewer samples while the view moves\n");
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.title = "viz gpu test";
    desc.width = 320;
    desc.height = 240;
    desc.flags = VT_ENGINE_NO_ANTIALIAS | VT_ENGINE_HIDDEN;
    if (vt_engine_create(&desc, &engine) != VT_OK) {
        printf("  skipped: no GPU engine (%s)\n", vt_last_error());
        free(data);
        free(skipped);
        free(marched);
        return;
    }
    for (z = 0; z < SPARSE; ++z) {
        for (y = 0; y < SPARSE; ++y) {
            for (x = 0; x < SPARSE; ++x) {
                const float px = (float)x / (SPARSE - 1) - 0.62f, py = (float)y / (SPARSE - 1) - 0.45f, pz = (float)z / (SPARSE - 1) - 0.4f;
                const float v = 1.0f - sqrtf(px * px + py * py + pz * pz) / 0.3f;
                data[((size_t)z * SPARSE + y) * SPARSE + x] = v > 0.0f ? v : 0.0f;
            }
        }
    }
    memset(&vdesc, 0, sizeof(vdesc));
    vdesc.size = sizeof(vdesc);
    vdesc.dims[0] = vdesc.dims[1] = vdesc.dims[2] = SPARSE;
    vdesc.data = data;
    vdesc.count = (size_t)SPARSE * SPARSE * SPARSE;
    vdesc.domain_min = (vt_vec3){-1, -1, -1};
    vdesc.domain_max = (vt_vec3){1, 1, 1};
    check(vtv_volume_create(engine, &vdesc, &field) == VT_OK && vt_entity_create(engine, 0, "Cloud", &cloud) == VT_OK &&
        vt_component_add(engine, cloud, "volumeRender") == VT_OK && vtv_entity_set_volume(engine, cloud, field) == VT_OK,
        "a ball in a box that is mostly empty");
    vt_set_bool(engine, cloud, property("volumeRender.autoWindow"), 0);
    vt_set_float(engine, cloud, property("volumeRender.windowMin"), 0.0f);
    vt_set_float(engine, cloud, property("volumeRender.windowMax"), 1.0f);
    vt_set_float(engine, cloud, property("volumeRender.density"), 3.0f);
    vt_set_float(engine, cloud, property("volumeRender.threshold"), 0.2f);
    vt_set_int(engine, cloud, property("volumeRender.steps"), 160);
    check(vt_entity_create(engine, 0, "Camera", &camera) == VT_OK && vt_component_add(engine, camera, "camera") == VT_OK &&
        vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0, 0.5f, 1}) == VT_OK &&
        vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0.9f, 0.6f, 3.2f}) == VT_OK &&
        vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT) == VT_OK, "a camera off the box's axis, offscreen");

#define BOTH(what)                                                                                 \
    vt_set_bool(engine, cloud, property("volumeRender.emptySpaceSkipping"), 1);                    \
    for (i = 0; i < 6; ++i) vt_frame(engine, 1.0f / 60.0f, &quit);                                 \
    vt_camera_read_pixels(engine, camera, skipped, (size_t)WIDTH * HEIGHT * 4, &w, &h);            \
    vt_get_float(engine, cloud, property("volumeRender.emptySpace"), &empty);                      \
    vt_set_bool(engine, cloud, property("volumeRender.emptySpaceSkipping"), 0);                    \
    for (i = 0; i < 6; ++i) vt_frame(engine, 1.0f / 60.0f, &quit);                                 \
    vt_camera_read_pixels(engine, camera, marched, (size_t)WIDTH * HEIGHT * 4, &w, &h);            \
    lit = 0;                                                                                       \
    for (i = 0; i < WIDTH * HEIGHT; ++i) lit += marched[i * 4] > 40 || marched[i * 4 + 1] > 40;    \
    printf("  %s: %.0f%% of the box passed over, %d pixels of the ball, frames differ by %d\n", what, \
        100.0 * empty, lit, framesDiffer(skipped, marched));

    BOTH("ramp")
    check(empty > 0.6f && lit > 500 && framesDiffer(skipped, marched) <= 1, "the ramp's haze: most of the box passed over, the same frame");
    vt_set_bool(engine, cloud, property("volumeRender.lighting"), 1);
    vt_set_bool(engine, cloud, property("volumeRender.isosurface"), 1);
    vt_set_float(engine, cloud, property("volumeRender.isovalue"), 0.55f);
    vt_set_float(engine, cloud, property("volumeRender.threshold"), 0.9f);
    BOTH("isosurface")
    check(empty > 0.6f && lit > 300 && framesDiffer(skipped, marched) <= 1,
        "a lit isosurface below the ramp's threshold: its cells are kept, the same frame");
    vt_set_bool(engine, cloud, property("volumeRender.isosurface"), 0);
    vt_set_bool(engine, cloud, property("volumeRender.lighting"), 0);
    vtv_volume_render_set_transfer_function(engine, cloud, stops, 4, VTV_STOPS_WINDOW);
    vt_set_text(engine, cloud, property("volumeRender.opacityFrom"), "transferFunction");
    BOTH("transfer function")
    check(empty > 0.6f && lit > 300 && framesDiffer(skipped, marched) <= 1,
        "opacity from a transfer function clear below 0.3: the same frame");
    vt_set_float(engine, cloud, property("volumeRender.density"), 0.0f);
    BOTH("density 0")
    check(empty == 1.0f && lit == 0 && framesDiffer(skipped, marched) == 0, "at density 0 the whole box is passed over");
    vt_set_float(engine, cloud, property("volumeRender.density"), 3.0f);
    vt_set_text(engine, cloud, property("volumeRender.mode"), "maximum");
    vt_set_bool(engine, cloud, property("volumeRender.emptySpaceSkipping"), 1);
    for (i = 0; i < 3; ++i) vt_frame(engine, 1.0f / 60.0f, &quit);
    check(vt_get_float(engine, cloud, property("volumeRender.emptySpace"), &empty) == VT_OK && empty == 0.0f,
        "the maximum mode looks at every sample");
    vt_set_text(engine, cloud, property("volumeRender.mode"), "composite");

    vt_set_float(engine, cloud, property("volumeRender.interactiveQuality"), 0.5f);
    for (i = 0; i < 12; ++i) vt_frame(engine, 1.0f / 60.0f, &quit);
    check(vt_get_int(engine, cloud, property("volumeRender.stepsInUse"), &steps) == VT_OK && steps == 160, "standing still: all 160 samples");
    vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){1.0f, 0.6f, 3.2f});
    vt_frame(engine, 1.0f / 60.0f, &quit);
    check(vt_get_int(engine, cloud, property("volumeRender.stepsInUse"), &steps) == VT_OK && steps == 80, "the camera moved: half of them");
    vt_frame(engine, 1.0f / 60.0f, &quit);
    check(vt_get_int(engine, cloud, property("volumeRender.stepsInUse"), &steps) == VT_OK && steps == 80, "a frame later: still half");
    for (i = 0; i < 12; ++i) vt_frame(engine, 1.0f / 60.0f, &quit);
    check(vt_get_int(engine, cloud, property("volumeRender.stepsInUse"), &steps) == VT_OK && steps == 160,
        "a fifth of a second later: all of them again");
#undef BOTH

    vt_engine_destroy(engine);
    free(data);
    free(skipped);
    free(marched);
}

/* A solid ball with a soft edge: plain it is brightest in the middle; with gradient opacity only
 * the edge shows, so the rim is brightest. */
#define SHELL 48

static void opacityFunctions(void)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity cloud = 0, camera = 0;
    vtv_volume field = 0;
    vtv_volume_desc vdesc;
    float* data = (float*)malloc(sizeof(float) * SHELL * SHELL * SHELL);
    uint8_t* plain = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint8_t* image = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint8_t* other = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint32_t w = 0, h = 0;
    int32_t quit = 0, from = -1;
    float steepest = 0.0f;
    int i, x, y, z, lit, brightest, brightestAt;
    const int cx = WIDTH / 2, cy = HEIGHT / 2;
    const vtv_opacity_stop all[2] = {{0.0f, 1.0f}, {1.0f, 1.0f}};
    const vtv_opacity_stop none[2] = {{0.0f, 0.0f}, {100.0f, 0.0f}};
    const vtv_opacity_stop bad[1] = {{NAN, 1.0f}};
    const vtv_color_stop withAlpha[3] = {{0.0f, {0, 0, 1, 0}}, {0.5f, {0, 1, 0, 0.2f}}, {1.0f, {1, 0, 0, 0.9f}}};
    const vtv_color_stop opaque[3] = {{0.0f, {0, 0, 1, 1}}, {0.5f, {0, 1, 0, 1}}, {1.0f, {1, 0, 0, 1}}};
    const vtv_opacity_stop apart[3] = {{0.0f, 0.0f}, {0.5f, 0.2f}, {1.0f, 0.9f}};
    /* The window is 0 to 2, so as data values the stops sit at 0, 1 and 2. */
    const vtv_opacity_stop atValues[3] = {{0.0f, 0.0f}, {1.0f, 0.2f}, {2.0f, 0.9f}};

    printf("\nopacity functions: apart from the colours, and by the gradient\n");
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.title = "viz gpu test";
    desc.width = 320;
    desc.height = 240;
    desc.flags = VT_ENGINE_NO_ANTIALIAS | VT_ENGINE_HIDDEN;
    if (vt_engine_create(&desc, &engine) != VT_OK) {
        printf("  skipped: no GPU engine (%s)\n", vt_last_error());
        free(data);
        free(plain);
        free(image);
        free(other);
        return;
    }
    for (z = 0; z < SHELL; ++z) {
        for (y = 0; y < SHELL; ++y) {
            for (x = 0; x < SHELL; ++x) {
                const float px = 2.0f * x / (SHELL - 1) - 1.0f, py = 2.0f * y / (SHELL - 1) - 1.0f, pz = 2.0f * z / (SHELL - 1) - 1.0f;
                const float v = (0.6f - sqrtf(px * px + py * py + pz * pz)) / 0.15f;
                data[((size_t)z * SHELL + y) * SHELL + x] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            }
        }
    }
    memset(&vdesc, 0, sizeof(vdesc));
    vdesc.size = sizeof(vdesc);
    vdesc.dims[0] = vdesc.dims[1] = vdesc.dims[2] = SHELL;
    vdesc.data = data;
    vdesc.count = (size_t)SHELL * SHELL * SHELL;
    vdesc.domain_min = (vt_vec3){-1, -1, -1};
    vdesc.domain_max = (vt_vec3){1, 1, 1};
    check(vtv_volume_create(engine, &vdesc, &field) == VT_OK && vt_entity_create(engine, 0, "Cloud", &cloud) == VT_OK &&
        vt_component_add(engine, cloud, "volumeRender") == VT_OK && vtv_entity_set_volume(engine, cloud, field) == VT_OK,
        "a ball, even inside, with an edge");
    vt_set_float(engine, cloud, property("volumeRender.density"), 3.0f);
    vt_set_float(engine, cloud, property("volumeRender.threshold"), 0.1f);
    vt_set_int(engine, cloud, property("volumeRender.steps"), 256);
    check(vt_entity_create(engine, 0, "Camera", &camera) == VT_OK && vt_component_add(engine, camera, "camera") == VT_OK &&
        vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0, 0, 1}) == VT_OK &&
        vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0.0f, 0.0f, 3.2f}) == VT_OK &&
        vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT) == VT_OK, "a camera straight in front of it, offscreen");

#define SHOT(into)                                                                                 \
    for (i = 0; i < 6; ++i) vt_frame(engine, 1.0f / 60.0f, &quit);                                 \
    vt_camera_read_pixels(engine, camera, into, (size_t)WIDTH * HEIGHT * 4, &w, &h);
#define ALONG_THE_MIDDLE(of)                                                                       \
    brightest = 0;                                                                                 \
    brightestAt = cx;                                                                              \
    for (x = 0; x < WIDTH; ++x) {                                                                  \
        if (red(of, x, cy) > brightest) {                                                          \
            brightest = red(of, x, cy);                                                            \
            brightestAt = x;                                                                       \
        }                                                                                          \
    }

    /* viridis tops out yellow, so red measures how much of the ball a ray met. */
    SHOT(plain)
    ALONG_THE_MIDDLE(plain)
    printf("  as it is: middle %d, brightest %d at %d px from the middle\n", red(plain, cx, cy), brightest, abs(brightestAt - cx));
    check(red(plain, cx, cy) > 150 && red(plain, cx, cy) >= brightest - 12, "as it is, the middle of the ball is the brightest");

    check(vt_set_bool(engine, cloud, property("volumeRender.gradientOpacity"), 1) == VT_OK &&
        vt_set_float(engine, cloud, property("volumeRender.gradientLow"), 0.1f) == VT_OK &&
        vt_set_float(engine, cloud, property("volumeRender.gradientHigh"), 0.5f) == VT_OK, "gradient opacity is set by name");
    SHOT(image)
    ALONG_THE_MIDDLE(image)
    printf("  gradient opacity: middle %d, brightest %d at %d px from the middle\n", red(image, cx, cy), brightest,
        abs(brightestAt - cx));
    check(vt_get_float(engine, cloud, property("volumeRender.gradientMax"), &steepest) == VT_OK && steepest > 5.5f && steepest < 6.8f,
        "gradientMax is the edge's slope, 1 / 0.15");
    check(red(image, cx, cy) < red(plain, cx, cy) - 60 && red(image, cx, cy) > 8,
        "with it the even inside is clear: the middle goes dim, the edge in front and behind still showing");
    check(abs(brightestAt - cx) > 12 && brightest > red(image, cx, cy) + 30, "and the rim is the brightest: a shell");

    vt_set_bool(engine, cloud, property("volumeRender.emptySpaceSkipping"), 0);
    SHOT(other)
    check(framesDiffer(image, other) <= 1, "the same frame with empty-space skipping off");
    vt_set_bool(engine, cloud, property("volumeRender.emptySpaceSkipping"), 1);

    check(vtv_volume_render_set_gradient_opacity_function(engine, cloud, all, 2, VTV_STOPS_WINDOW) == VT_OK, "a function of 1 everywhere");
    SHOT(other)
    check(framesDiffer(plain, other) <= 1, "scales nothing: the frame without gradient opacity");
    check(vtv_volume_render_set_gradient_opacity_function(engine, cloud, none, 2, VTV_STOPS_VALUES) == VT_OK,
        "a function of 0 at every magnitude");
    SHOT(other)
    lit = 0;
    for (i = 0; i < WIDTH * HEIGHT; ++i) lit += other[i * 4] > 4 || other[i * 4 + 1] > 4;
    check(lit == 0, "clears everything");
    check(vtv_volume_render_set_gradient_opacity_function(engine, cloud, NULL, 0, VTV_STOPS_WINDOW) == VT_OK, "no stops");
    SHOT(other)
    check(framesDiffer(image, other) <= 1, "goes back to the ramp");
    vt_set_bool(engine, cloud, property("volumeRender.lighting"), 1);
    SHOT(other)
    lit = 0;
    for (i = 0; i < WIDTH * HEIGHT; ++i) lit += other[i * 4] > 40 || other[i * 4 + 1] > 40;
    check(lit > 300, "lit as well, the shell still draws");
    vt_set_bool(engine, cloud, property("volumeRender.lighting"), 0);
    vt_set_text(engine, cloud, property("volumeRender.mode"), "maximum");
    SHOT(other)
    check(red(other, cx, cy) > 200, "the maximum mode takes no notice of it");
    vt_set_text(engine, cloud, property("volumeRender.mode"), "composite");
    vt_set_bool(engine, cloud, property("volumeRender.gradientOpacity"), 0);
    SHOT(other)
    check(framesDiffer(plain, other) <= 1, "switched off: the frame as it was");

    /* An opacity function apart from the colours matches the colours' own alpha. */
    vtv_volume_render_set_transfer_function(engine, cloud, withAlpha, 3, VTV_STOPS_WINDOW);
    vt_set_text(engine, cloud, property("volumeRender.opacityFrom"), "transferFunction");
    SHOT(image)
    vtv_volume_render_set_transfer_function(engine, cloud, opaque, 3, VTV_STOPS_WINDOW);
    check(vtv_volume_render_set_opacity_function(engine, cloud, apart, 3, VTV_STOPS_WINDOW) == VT_OK &&
        vt_get_int(engine, cloud, property("volumeRender.opacityFrom"), &from) == VT_OK && from == 2,
        "an opacity function sets opacityFrom to function");
    SHOT(other)
    lit = 0;
    for (i = 0; i < WIDTH * HEIGHT; ++i) lit += image[i * 4] > 40;
    check(lit > 300 && framesDiffer(image, other) <= 1, "the frame the same opacities give as the colours' alpha");
    vt_set_bool(engine, cloud, property("volumeRender.autoWindow"), 0);
    vt_set_float(engine, cloud, property("volumeRender.windowMin"), 0.0f);
    vt_set_float(engine, cloud, property("volumeRender.windowMax"), 2.0f);
    SHOT(image)
    check(vtv_volume_render_set_opacity_function(engine, cloud, atValues, 3, VTV_STOPS_VALUES) == VT_OK, "the function at data values");
    SHOT(other)
    check(framesDiffer(image, other) <= 1, "is the same function across the window, wherever the window is");
    vt_set_float(engine, cloud, property("volumeRender.windowMax"), 1.0f);
    SHOT(other)
    check(framesDiffer(image, other) > 1, "and stays on its values when the window moves: the frame changes");
    vt_set_bool(engine, cloud, property("volumeRender.autoWindow"), 1);
    check(vtv_volume_render_set_opacity_function(engine, cloud, NULL, 0, VTV_STOPS_WINDOW) == VT_OK &&
        vtv_volume_render_set_transfer_function(engine, cloud, NULL, 0, VTV_STOPS_WINDOW) == VT_OK &&
        vt_get_int(engine, cloud, property("volumeRender.opacityFrom"), &from) == VT_OK && from == 0,
        "no stops: opacityFrom is the ramp again");
    SHOT(other)
    check(framesDiffer(plain, other) <= 1, "and the frame what it was at the start");

    check(vtv_volume_render_set_opacity_function(engine, camera, apart, 3, VTV_STOPS_WINDOW) == VT_ERROR_NO_TARGET &&
        vtv_volume_render_set_gradient_opacity_function(engine, camera, apart, 3, VTV_STOPS_WINDOW) == VT_ERROR_NO_TARGET,
        "an entity with no volumeRender is refused");
    check(vtv_volume_render_set_opacity_function(engine, cloud, bad, 1, VTV_STOPS_WINDOW) == VT_ERROR_INVALID_ARGUMENT &&
        vtv_volume_render_set_opacity_function(engine, cloud, NULL, 2, VTV_STOPS_WINDOW) == VT_ERROR_INVALID_ARGUMENT &&
        vtv_volume_render_set_gradient_opacity_function(engine, cloud, apart, 3, (vtv_stop_space)7) == VT_ERROR_INVALID_ARGUMENT,
        "and so are a stop that is no number, a count without stops, an unknown space");
#undef SHOT
#undef ALONG_THE_MIDDLE

    vt_engine_destroy(engine);
    free(data);
    free(plain);
    free(image);
    free(other);
}

/* The slice drawn by its shader: a ramp along x in grey, cut to the box, its missing rows left
   out, the window and a contour line applied per pixel. */
static void slice(void)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity plane = 0, camera = 0;
    vtv_volume field = 0;
    vtv_volume_desc vdesc;
    float* data = (float*)malloc(sizeof(float) * DIM * DIM * DIM);
    uint8_t* image = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint32_t w = 0, h = 0;
    int32_t quit = 0, triangles = 0;
    int i, x, y, z, upperClear, lowerClear;
    const uint8_t *left, *right, *middle, *outside, *upper, *lower;

    printf("\na slice drawn on the GPU\n");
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
                data[((size_t)z * DIM + y) * DIM + x] = y >= DIM - 2 ? NAN : -1.0f + 2.0f * (float)x / (DIM - 1);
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
    check(vtv_volume_create(engine, &vdesc, &field) == VT_OK && vt_entity_create(engine, 0, "Plane", &plane) == VT_OK &&
        vt_component_add(engine, plane, "slice") == VT_OK && vtv_entity_set_volume(engine, plane, field) == VT_OK &&
        vt_set_text(engine, plane, property("slice.transferFunction"), "grayscale") == VT_OK,
        "a ramp along x, its two top rows missing, sliced across z in grey");
    check(vt_entity_create(engine, 0, "Camera", &camera) == VT_OK && vt_component_add(engine, camera, "camera") == VT_OK &&
        vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0, 0.5f, 1}) == VT_OK &&
        vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0, 0, 4}) == VT_OK &&
        vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT) == VT_OK, "a camera looking down -z, offscreen");
    for (i = 0; i < 6; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
#define IS_CLEAR(p) ((p)[2] > 100 && (p)[0] < 40 && (p)[1] < 40)
    check(vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h) == VT_OK &&
        vt_get_int(engine, plane, property("slice.triangleCount"), &triangles) == VT_OK && triangles == 2,
        "its frame is read back; it is one quad");
    left = pixel(image, 0.42, 0.5);
    right = pixel(image, 0.58, 0.5);
    outside = pixel(image, 0.95, 0.5);
    upper = pixel(image, 0.5, 0.36);
    lower = pixel(image, 0.5, 0.64);
    printf("  left (%d %d %d), right (%d %d %d), outside (%d %d %d), upper (%d %d %d), lower (%d %d %d)\n",
        left[0], left[1], left[2], right[0], right[1], right[2], outside[0], outside[1], outside[2],
        upper[0], upper[1], upper[2], lower[0], lower[1], lower[2]);
    check(!IS_CLEAR(left) && !IS_CLEAR(right) && abs(left[0] - left[2]) < 12 && abs(right[0] - right[2]) < 12 &&
        right[0] > left[0] + 30, "grey, brighter where the value is higher");
    check(IS_CLEAR(outside), "the quad reaches past the box, and is not drawn there");
    upperClear = IS_CLEAR(upper);
    lowerClear = IS_CLEAR(lower);
    check(upperClear != lowerClear, "the missing rows are left out, the others drawn");

    vt_set_float(engine, plane, property("slice.windowMin"), 0.0f);
    vt_set_float(engine, plane, property("slice.windowMax"), 1.0f);
    vt_set_int(engine, plane, property("slice.contours"), 1);
    vt_set_color(engine, plane, property("slice.contourColor"), (vt_color){1, 0, 0, 1});
    vt_set_float(engine, plane, property("slice.contourWidth"), 0.02f);
    for (i = 0; i < 3; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    left = pixel(image, 0.42, 0.5);
    /* The window is 0 to 1 and the one level 0.5: the line at x = 0.5, a quarter of the box right of centre. */
    middle = pixel(image, 0.5 + (0.58 - 0.42) * 0.5 * 0.5 / 0.34, 0.5);
    printf("  window 0 to 1: left (%d %d %d), on the contour (%d %d %d)\n", left[0], left[1], left[2], middle[0], middle[1], middle[2]);
    check(left[0] < 12 && left[1] < 12 && left[2] < 12, "below the window, the first colour");
    check(middle[0] > 180 && middle[1] < 80 && middle[2] < 80, "the contour line at the window's middle, in its colour");

    /* Surface LIC of a flow along x: streaks along x, so neighbours differ far more across rows than along them. */
    {
        float* vectors = (float*)malloc(sizeof(float) * 3 * DIM * DIM * DIM);
        vtv_vector_field wind = 0;
        vtv_vector_field_desc fdesc;
        long along = 0, across = 0;
        for (i = 0; i < DIM * DIM * DIM; ++i) {
            vectors[3 * i] = 1.0f;
            vectors[3 * i + 1] = vectors[3 * i + 2] = 0.0f;
        }
        memset(&fdesc, 0, sizeof(fdesc));
        fdesc.size = sizeof(fdesc);
        fdesc.dims[0] = fdesc.dims[1] = fdesc.dims[2] = DIM;
        fdesc.data = vectors;
        fdesc.count = 3 * DIM * DIM * DIM;
        fdesc.domain_min = (vt_vec3){-1, -1, -1};
        fdesc.domain_max = (vt_vec3){1, 1, 1};
        vt_set_int(engine, plane, property("slice.contours"), 0);
        vt_set_float(engine, plane, property("slice.windowMin"), -3.0f);
        vt_set_float(engine, plane, property("slice.windowMax"), 3.0f);
        check(vtv_vector_field_create(engine, &fdesc, &wind) == VT_OK && vtv_entity_set_vector_field(engine, plane, wind) == VT_OK &&
            vt_set_float(engine, plane, property("slice.licStrength"), 1.0f) == VT_OK &&
            vt_set_int(engine, plane, property("slice.licResolution"), 96) == VT_OK, "a flow along x for the slice's LIC");
        for (i = 0; i < 3; ++i) {
            vt_frame(engine, 1.0f / 60.0f, &quit);
        }
        vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
        for (y = (int)(0.46 * HEIGHT); y < (int)(0.54 * HEIGHT); ++y) {
            for (x = (int)(0.42 * WIDTH); x < (int)(0.58 * WIDTH); ++x) {
                const uint8_t* p = image + ((size_t)y * WIDTH + (size_t)x) * 4;
                along += abs((int)p[0] - (int)p[4]);
                across += abs((int)p[0] - (int)p[WIDTH * 4]);
            }
        }
        printf("  LIC: differences along the flow %ld, across it %ld\n", along, across);
        check(across > 3 * along && across > 0, "streaks along the flow");
        vtv_vector_field_release(engine, wind);
        free(vectors);
    }
#undef IS_CLEAR

    vt_engine_destroy(engine);
    free(data);
    free(image);
}

/* Neighbour differences of the red channel in the middle of the frame, along x and along y. */
static void roughness(const uint8_t* image, long* alongX, long* alongY)
{
    int x, y;
    *alongX = *alongY = 0;
    for (y = (int)(0.4 * HEIGHT); y < (int)(0.6 * HEIGHT); ++y) {
        for (x = (int)(0.4 * WIDTH); x < (int)(0.6 * WIDTH); ++x) {
            const uint8_t* p = image + ((size_t)y * WIDTH + (size_t)x) * 4;
            *alongX += abs((int)p[0] - (int)p[4]);
            *alongY += abs((int)p[0] - (int)p[WIDTH * 4]);
        }
    }
}

/* Surface LIC on an isosurface: the plane z = 0 facing the camera, in a flow rising through it at
   45 degrees; only the part along x runs in the surface, so the streaks run along x. */
static void isosurfaceLic(void)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity plane = 0, camera = 0, sun = 0;
    vtv_volume field = 0;
    vtv_vector_field wind = 0;
    vtv_volume_desc vdesc;
    vtv_vector_field_desc fdesc;
    float* data = (float*)malloc(sizeof(float) * DIM * DIM * DIM);
    float* vectors = (float*)malloc(sizeof(float) * 3 * DIM * DIM * DIM);
    uint8_t* image = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint32_t w = 0, h = 0;
    int32_t quit = 0, computing = 1;
    int i, x, y, z;
    long plainX = 0, plainY = 0, licX = 0, licY = 0;
    const uint8_t* centre;

    printf("\nsurface LIC on an isosurface\n");
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.title = "viz gpu test";
    desc.width = 320;
    desc.height = 240;
    desc.flags = VT_ENGINE_NO_ANTIALIAS | VT_ENGINE_HIDDEN;
    if (vt_engine_create(&desc, &engine) != VT_OK) {
        printf("  skipped: no GPU engine (%s)\n", vt_last_error());
        free(data);
        free(vectors);
        free(image);
        return;
    }
    for (z = 0; z < DIM; ++z) {
        for (y = 0; y < DIM; ++y) {
            for (x = 0; x < DIM; ++x) {
                const size_t k = ((size_t)z * DIM + y) * DIM + x;
                data[k] = -1.0f + 2.0f * (float)z / (DIM - 1);
                vectors[3 * k] = 1.0f;
                vectors[3 * k + 1] = 0.0f;
                vectors[3 * k + 2] = 1.0f;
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
    memset(&fdesc, 0, sizeof(fdesc));
    fdesc.size = sizeof(fdesc);
    fdesc.dims[0] = fdesc.dims[1] = fdesc.dims[2] = DIM;
    fdesc.data = vectors;
    fdesc.count = 3 * DIM * DIM * DIM;
    fdesc.domain_min = vdesc.domain_min;
    fdesc.domain_max = vdesc.domain_max;
    check(vtv_volume_create(engine, &vdesc, &field) == VT_OK && vtv_vector_field_create(engine, &fdesc, &wind) == VT_OK &&
        vt_entity_create(engine, 0, "Plane", &plane) == VT_OK && vt_component_add(engine, plane, "isosurface") == VT_OK &&
        vtv_entity_set_volume(engine, plane, field) == VT_OK && vtv_entity_set_vector_field(engine, plane, wind) == VT_OK &&
        vt_set_float(engine, plane, property("isosurface.isovalue"), 0.0f) == VT_OK &&
        vt_set_bool(engine, plane, property("isosurface.flipNormals"), 1) == VT_OK &&
        vt_set_color(engine, plane, property("isosurface.color"), (vt_color){0.25f, 0.25f, 0.25f, 1}) == VT_OK,
        "the level set z = 0 of a ramp along z, facing +z, in a flow rising through it");
    vt_entity_create(engine, 0, "Sun", &sun);
    vt_component_add(engine, sun, "light");
    vt_set_vec3(engine, sun, property("node.rotation"), (vt_vec3){50, 0, 0});
    check(vt_entity_create(engine, 0, "Camera", &camera) == VT_OK && vt_component_add(engine, camera, "camera") == VT_OK &&
        vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0, 0.5f, 1}) == VT_OK &&
        vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0, 0, 4}) == VT_OK &&
        vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT) == VT_OK, "a camera looking down -z, offscreen");
    for (i = 0; i < 4; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    centre = pixel(image, 0.5, 0.5);
    roughness(image, &plainX, &plainY);
    printf("  plain: centre (%d %d %d), differences along x %ld, along y %ld\n", centre[0], centre[1], centre[2], plainX, plainY);
    check(centre[0] > 30 && centre[0] < 200 && centre[0] == centre[1], "a grey plane fills the middle, short of white");

    check(vt_set_float(engine, plane, property("isosurface.licStrength"), 1.0f) == VT_OK &&
        vt_set_int(engine, plane, property("isosurface.licResolution"), 96) == VT_OK, "LIC asked for");
    for (i = 0; i < 600 && computing; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
        vt_get_bool(engine, plane, property("isosurface.licComputing"), &computing);
    }
    /* A new shader variant may come in a few frames late on a cold device: wait for it, within reason. */
    for (i = 0; i < 300; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
        vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
        roughness(image, &licX, &licY);
        if (i >= 2 && licY > plainY + 1000) {
            break;
        }
    }
    printf("  LIC: differences along x %ld, along y %ld (frame %d)\n", licX, licY, i);
    check(!computing && licY > plainY + 1000, "streaks appear on the surface");
    check(licY > 3 * licX, "running along x, the flow's part in the surface");

    vt_engine_destroy(engine);
    free(data);
    free(vectors);
    free(image);
}

/* Two arrows along +y, the left slow (blue) and the right fast (red): as instances, then as one mesh. */
static void glyphs(void)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity arrows = 0, camera = 0, sun = 0;
    vtv_vector_field field = 0;
    vtv_vector_field_desc fdesc;
    const float vectors[6] = {0, 1, 0, 0, 2, 0};
    uint8_t* instanced = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint8_t* merged = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint32_t w = 0, h = 0;
    int32_t quit = 0, count = 0;
    int i, x, y, drawn[2] = {0, 0}, differing = 0;
    long red[2] = {0, 0}, blue[2] = {0, 0};

    printf("\nglyphs drawn as instances\n");
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.title = "viz gpu test";
    desc.width = 320;
    desc.height = 240;
    desc.flags = VT_ENGINE_NO_ANTIALIAS | VT_ENGINE_HIDDEN;
    if (vt_engine_create(&desc, &engine) != VT_OK) {
        printf("  skipped: no GPU engine (%s)\n", vt_last_error());
        free(instanced);
        free(merged);
        return;
    }
    memset(&fdesc, 0, sizeof(fdesc));
    fdesc.size = sizeof(fdesc);
    fdesc.dims[0] = 2;
    fdesc.dims[1] = fdesc.dims[2] = 1;
    fdesc.data = vectors;
    fdesc.count = 6;
    fdesc.domain_min = (vt_vec3){-1, -1, -0.5f};
    fdesc.domain_max = (vt_vec3){1, 1, 0.5f};
    check(vtv_vector_field_create(engine, &fdesc, &field) == VT_OK && vt_entity_create(engine, 0, "Arrows", &arrows) == VT_OK &&
        vt_component_add(engine, arrows, "glyphs") == VT_OK && vtv_entity_set_vector_field(engine, arrows, field) == VT_OK &&
        vt_set_int(engine, arrows, property("glyphs.stride"), 1) == VT_OK &&
        vt_set_float(engine, arrows, property("glyphs.scale"), 0.5f) == VT_OK &&
        vt_set_bool(engine, arrows, property("glyphs.scaleByMagnitude"), 0) == VT_OK &&
        vt_set_text(engine, arrows, property("glyphs.transferFunction"), "coolwarm") == VT_OK,
        "two vectors along y, the right one twice as fast");
    vt_entity_create(engine, 0, "Sun", &sun);
    vt_component_add(engine, sun, "light");
    vt_set_vec3(engine, sun, property("node.rotation"), (vt_vec3){60, 0, 0});
    check(vt_entity_create(engine, 0, "Camera", &camera) == VT_OK && vt_component_add(engine, camera, "camera") == VT_OK &&
        vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0.5f, 0, 1}) == VT_OK &&
        vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0, 0, 4}) == VT_OK &&
        vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT) == VT_OK, "a camera looking down -z, offscreen");
    for (i = 0; i < 6; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    check(vt_camera_read_pixels(engine, camera, instanced, (size_t)WIDTH * HEIGHT * 4, &w, &h) == VT_OK &&
        vt_get_int(engine, arrows, property("glyphs.glyphCount"), &count) == VT_OK && count == 2, "two arrows, read back");
#define IS_CLEAR(p) ((p)[1] > 100 && (p)[0] < 40 && (p)[2] < 40)
    for (y = 0; y < HEIGHT; ++y) {
        for (x = 0; x < WIDTH; ++x) {
            const uint8_t* p = instanced + ((size_t)y * WIDTH + x) * 4;
            const int side = x >= WIDTH / 2;
            if (!IS_CLEAR(p)) {
                ++drawn[side];
                red[side] += p[0];
                blue[side] += p[2];
            }
        }
    }
    printf("  left %d pixels (red %ld, blue %ld), right %d pixels (red %ld, blue %ld)\n", drawn[0], red[0], blue[0], drawn[1], red[1],
        blue[1]);
    check(drawn[0] > 40 && drawn[1] > 40 && abs(drawn[0] - drawn[1]) < (drawn[0] + drawn[1]) / 8, "both are drawn, of one size");
    check(blue[0] > red[0] && red[1] > blue[1], "each in its own colour: the slow one blue, the fast one red");

    check(vt_set_text(engine, arrows, property("glyphs.mode"), "mesh") == VT_OK, "mesh mode is set by name");
    for (i = 0; i < 3; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
    }
    vt_camera_read_pixels(engine, camera, merged, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    for (i = 0; i < WIDTH * HEIGHT; ++i) {
        const uint8_t *a = instanced + (size_t)i * 4, *b = merged + (size_t)i * 4;
        if (abs(a[0] - b[0]) > 16 || abs(a[1] - b[1]) > 16 || abs(a[2] - b[2]) > 16) {
            ++differing;
        }
    }
    printf("  %d pixels differ between instanced and mesh\n", differing);
    check(differing <= (drawn[0] + drawn[1]) / 50, "the merged mesh draws the same picture");
#undef IS_CLEAR

    vt_engine_destroy(engine);
    free(instanced);
    free(merged);
}

/* Particles are drawn anew every frame, into instance buffers they keep: more of them each frame,
   past the buffers' first size, then none, then some again. */
static void particles(void)
{
    vt_engine* engine = NULL;
    vt_engine_desc desc;
    vt_entity cloud = 0, camera = 0, sun = 0;
    vtv_vector_field field = 0;
    vtv_vector_field_desc fdesc;
    float vectors[3 * 8];
    uint8_t* image = (uint8_t*)malloc((size_t)WIDTH * HEIGHT * 4);
    uint32_t w = 0, h = 0;
    int32_t quit = 0, count = 0, earlier = 0;
    int i, drawn = 0, grew = 1;

    printf("\nparticles drawn every frame\n");
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.title = "viz gpu test";
    desc.width = 320;
    desc.height = 240;
    desc.flags = VT_ENGINE_NO_ANTIALIAS | VT_ENGINE_HIDDEN;
    if (vt_engine_create(&desc, &engine) != VT_OK) {
        printf("  skipped: no GPU engine (%s)\n", vt_last_error());
        free(image);
        return;
    }
    for (i = 0; i < 8; ++i) {
        vectors[3 * i] = 0.05f;
        vectors[3 * i + 1] = vectors[3 * i + 2] = 0.0f;
    }
    memset(&fdesc, 0, sizeof(fdesc));
    fdesc.size = sizeof(fdesc);
    fdesc.dims[0] = fdesc.dims[1] = fdesc.dims[2] = 2;
    fdesc.data = vectors;
    fdesc.count = 24;
    fdesc.domain_min = (vt_vec3){-1, -1, -0.5f};
    fdesc.domain_max = (vt_vec3){1, 1, 0.5f};
    check(vtv_vector_field_create(engine, &fdesc, &field) == VT_OK && vt_entity_create(engine, 0, "Cloud", &cloud) == VT_OK &&
        vt_component_add(engine, cloud, "particles") == VT_OK && vtv_entity_set_vector_field(engine, cloud, field) == VT_OK &&
        vt_set_float(engine, cloud, property("particles.emitRate"), 3000.0f) == VT_OK &&
        vt_set_float(engine, cloud, property("particles.timeScale"), 1.0f) == VT_OK &&
        vt_set_int(engine, cloud, property("particles.maxParticles"), 2000) == VT_OK, "particles in a slow field, many a second");
    vt_entity_create(engine, 0, "Sun", &sun);
    vt_component_add(engine, sun, "light");
    vt_set_vec3(engine, sun, property("node.rotation"), (vt_vec3){60, 0, 0});
    check(vt_entity_create(engine, 0, "Camera", &camera) == VT_OK && vt_component_add(engine, camera, "camera") == VT_OK &&
        vt_set_color(engine, camera, property("camera.clearColor"), (vt_color){0, 0.5f, 0, 1}) == VT_OK &&
        vt_set_vec3(engine, camera, property("node.position"), (vt_vec3){0, 0, 4}) == VT_OK &&
        vt_camera_set_offscreen(engine, camera, WIDTH, HEIGHT) == VT_OK, "a camera looking down -z, offscreen");
    for (i = 0; i < 20; ++i) {
        vt_frame(engine, 1.0f / 60.0f, &quit);
        vt_get_int(engine, cloud, property("particles.particleCount"), &count);
        grew = grew && count >= earlier;
        earlier = count;
    }
#define IS_CLEAR(p) ((p)[1] > 100 && (p)[0] < 40 && (p)[2] < 40)
    check(vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h) == VT_OK && grew && count > 256,
        "their number grows frame by frame, past the first buffer's size");
    for (i = 0; i < WIDTH * HEIGHT; ++i) drawn += !IS_CLEAR(image + (size_t)i * 4);
    printf("  %d particles, %d pixels\n", (int)count, drawn);
    check(drawn > count / 4, "and they are all over the picture");

    check(vtv_particles_reset(engine, cloud) == VT_OK && vt_set_bool(engine, cloud, property("particles.playing"), 0) == VT_OK,
        "reset and paused");
    for (i = 0; i < 4; ++i) vt_frame(engine, 1.0f / 60.0f, &quit);
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    for (drawn = 0, i = 0; i < WIDTH * HEIGHT; ++i) drawn += !IS_CLEAR(image + (size_t)i * 4);
    check(drawn == 0, "nothing is left drawn");

    check(vt_set_bool(engine, cloud, property("particles.playing"), 1) == VT_OK, "playing again");
    for (i = 0; i < 6; ++i) vt_frame(engine, 1.0f / 60.0f, &quit);
    vt_camera_read_pixels(engine, camera, image, (size_t)WIDTH * HEIGHT * 4, &w, &h);
    for (drawn = 0, i = 0; i < WIDTH * HEIGHT; ++i) drawn += !IS_CLEAR(image + (size_t)i * 4);
    vt_get_int(engine, cloud, property("particles.particleCount"), &count);
    printf("  %d particles, %d pixels\n", (int)count, drawn);
    check(count > 0 && drawn > 0, "they are drawn again, in the buffers kept");
#undef IS_CLEAR

    vt_engine_destroy(engine);
    free(image);
}

int main(void)
{
    vtv_register_types();
    particles();
    glyphs();
    slice();
    isosurfaceLic();
    opacityFunctions();
    skipping();
    channels();
    selection();
    legend();
    modes();
    missingAndStops();
    run(0, "multisampled (the window's 4x)");
    run(VT_ENGINE_NO_ANTIALIAS, "single-sampled");
    printf("viz-capi-gpu: %d passed, %d failed\n", checks - failures, failures);
    return failures == 0 ? 0 : 1;
}
