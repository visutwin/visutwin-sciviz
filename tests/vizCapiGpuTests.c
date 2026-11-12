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

int main(void)
{
    vtv_register_types();
    run(0, "multisampled (the window's 4x)");
    run(VT_ENGINE_NO_ANTIALIAS, "single-sampled");
    printf("viz-capi-gpu: %d passed, %d failed\n", checks - failures, failures);
    return failures == 0 ? 0 : 1;
}
