/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2025-2026 Arnis Lektauers
 *
 * Created by Arnis Lektauers on 28.12.2026
 *
 * GPU readback of volumes drawn from smaller texels and from bricks, and lit by the scene's lights
 * with shadows, through the C APIs (label gpu). VISUTWIN_VIZ_TEST_IMAGES=<folder> keeps the pictures.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "visutwin/visutwin.h"
#include "visutwin/viz.h"

#ifdef VTV_TEST_NETCDF
#include <netcdf.h>
#endif

#define WIDTH 240
#define HEIGHT 180
#define BYTES ((size_t)WIDTH * HEIGHT * 4)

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
    if (vt_property_find(name, &p) != VT_OK) printf("  no property %s\n", name);
    return p;
}

typedef struct {
    vt_engine* engine;
    vt_entity camera;
    vt_entity cloud;    /* waited for, when there is one */
    uint8_t* image;
} scene;

/* Draws a few frames and copies the last to `out`. */
static void draw(scene* s, uint8_t* out, const char* name)
{
    int32_t quit = 0;
    uint32_t w = 0, h = 0;
    int i;
    const char* folder = getenv("VISUTWIN_VIZ_TEST_IMAGES");
    for (i = 0; i < 4; ++i) vt_frame(s->engine, 1.0f / 60.0f, &quit);
    if (s->cloud) {
        int32_t computing = 1;
        for (i = 0; i < 5000 && computing; ++i) {
            vt_frame(s->engine, 1.0f / 60.0f, &quit);
            if (vt_get_bool(s->engine, s->cloud, property("volumeRender.computing"), &computing) != VT_OK) computing = 0;
        }
        vt_frame(s->engine, 1.0f / 60.0f, &quit);
        vt_frame(s->engine, 1.0f / 60.0f, &quit);
    }
    if (vt_camera_read_pixels(s->engine, s->camera, out, BYTES, &w, &h) != VT_OK || w != WIDTH || h != HEIGHT) {
        check(0, "a frame is read back");
        return;
    }
    if (folder) {
        char path[1024];
        FILE* f;
        snprintf(path, sizeof(path), "%s/%s.ppm", folder, name);
        f = fopen(path, "wb");
        if (f) {
            fprintf(f, "P6 %d %d 255\n", WIDTH, HEIGHT);
            for (i = 0; i < WIDTH * HEIGHT; ++i) fwrite(out + (size_t)i * 4, 1, 3, f);
            fclose(f);
        }
    }
}

/* Mean difference of a channel, over the pixels where either picture is not the clear colour. */
static double difference(const uint8_t* a, const uint8_t* b, int* most)
{
    double sum = 0.0;
    int i, c, count = 0;
    *most = 0;
    for (i = 0; i < WIDTH * HEIGHT; ++i) {
        const uint8_t *p = a + (size_t)i * 4, *q = b + (size_t)i * 4;
        if (memcmp(p, a, 3) == 0 && memcmp(q, a, 3) == 0) continue;
        ++count;
        for (c = 0; c < 3; ++c) {
            const int d = abs(p[c] - q[c]);
            sum += d;
            if (d > *most) *most = d;
        }
    }
    return count ? sum / (3.0 * count) : 0.0;
}

/* Mean brightness (0-255) of a rectangle, in fractions of the picture. */
static double brightness(const uint8_t* image, double x0, double y0, double x1, double y1)
{
    double sum = 0.0;
    int x, y, n = 0;
    for (y = (int)(y0 * HEIGHT); y < (int)(y1 * HEIGHT); ++y) {
        for (x = (int)(x0 * WIDTH); x < (int)(x1 * WIDTH); ++x, ++n) {
            const uint8_t* p = image + ((size_t)y * WIDTH + (size_t)x) * 4;
            sum += p[0] + p[1] + p[2];
        }
    }
    return n ? sum / (3.0 * n) : 0.0;
}

static int start(scene* s, vt_vec3 eye)
{
    vt_engine_desc desc;
    memset(s, 0, sizeof(*s));
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.title = "viz volume gpu test";
    desc.width = 320;
    desc.height = 240;
    desc.flags = VT_ENGINE_NO_ANTIALIAS | VT_ENGINE_HIDDEN;
    if (vt_engine_create(&desc, &s->engine) != VT_OK) {
        printf("  skipped: no GPU engine (%s)\n", vt_last_error());
        return 0;
    }
    vt_entity_create(s->engine, 0, "Camera", &s->camera);
    vt_component_add(s->engine, s->camera, "camera");
    vt_set_color(s->engine, s->camera, property("camera.clearColor"), (vt_color){0, 0, 0.3f, 1});
    vt_set_vec3(s->engine, s->camera, property("node.position"), eye);
    check(vt_camera_set_offscreen(s->engine, s->camera, WIDTH, HEIGHT) == VT_OK, "a camera, offscreen");
    return 1;
}

/* max(0, 1 - distance / radius) from each of `count` centres, over a box from -1 to 1. */
static vtv_volume balls(vt_engine* engine, int dim, const float (*centres)[4], int count, const uint8_t* missing)
{
    vtv_volume_desc desc;
    vtv_volume volume = 0;
    float* data = (float*)malloc(sizeof(float) * (size_t)dim * dim * dim);
    int x, y, z, b;
    size_t i = 0;
    for (z = 0; z < dim; ++z) {
        for (y = 0; y < dim; ++y) {
            for (x = 0; x < dim; ++x, ++i) {
                float most = 0.0f;
                for (b = 0; b < count; ++b) {
                    const float dx = 2.0f * x / (dim - 1) - 1.0f - centres[b][0], dy = 2.0f * y / (dim - 1) - 1.0f - centres[b][1],
                                dz = 2.0f * z / (dim - 1) - 1.0f - centres[b][2];
                    most = fmaxf(most, 1.0f - sqrtf(dx * dx + dy * dy + dz * dz) / centres[b][3]);
                }
                data[i] = missing && missing[i] ? NAN : most;
            }
        }
    }
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.dims[0] = desc.dims[1] = desc.dims[2] = dim;
    desc.data = data;
    desc.count = i;
    desc.domain_min = (vt_vec3){-1, -1, -1};
    desc.domain_max = (vt_vec3){1, 1, 1};
    check(vtv_volume_create(engine, &desc, &volume) == VT_OK, "a volume");
    free(data);
    return volume;
}

static vt_entity cloudOf(scene* s, vtv_volume volume)
{
    vt_entity cloud = 0;
    check(vt_entity_create(s->engine, 0, "Cloud", &cloud) == VT_OK && vt_component_add(s->engine, cloud, "volumeRender") == VT_OK &&
        vtv_entity_set_volume(s->engine, cloud, volume) == VT_OK, "drawn directly");
    s->cloud = cloud;
    vt_set_bool(s->engine, cloud, property("volumeRender.autoWindow"), 0);
    vt_set_float(s->engine, cloud, property("volumeRender.windowMin"), 0.0f);
    vt_set_float(s->engine, cloud, property("volumeRender.windowMax"), 1.0f);
    vt_set_text(s->engine, cloud, property("volumeRender.transferFunction"), "viridis");
    vt_set_float(s->engine, cloud, property("volumeRender.density"), 8.0f);
    vt_set_float(s->engine, cloud, property("volumeRender.threshold"), 0.05f);
    return cloud;
}

static int textIs(scene* s, vt_entity e, const char* name, const char* want)
{
    char text[64] = "";
    size_t length = 0;
    return vt_get_text(s->engine, e, property(name), text, sizeof(text), &length) == VT_OK && strcmp(text, want) == 0;
}

static void formatsAndBricks(void)
{
    static const float centres[2][4] = {{-0.35f, -0.3f, -0.2f, 0.45f}, {-0.1f, 0.05f, 0.2f, 0.3f}};
    static const char* const formats[3] = {"half", "normalized16", "normalized8"};
    static const char* const looks[4] = {"composited", "lit", "surface", "maximum"};
    const int dim = 104;
    scene s;
    vtv_volume volume, holed;
    vt_entity cloud;
    uint8_t *full = (uint8_t*)malloc(BYTES), *other = (uint8_t*)malloc(BYTES), *missing;
    float memory = 0.0f, less = 0.0f;
    int32_t bricks = 0, level = 0;
    int i, look, most = 0;
    char name[64];

    printf("\nsmaller texels and bricks\n");
    if (!start(&s, (vt_vec3){0, 0, 3.2f})) {
        free(full);
        free(other);
        return;
    }
    volume = balls(s.engine, dim, centres, 2, NULL);
    cloud = cloudOf(&s, volume);
    for (look = 0; look < 4; ++look) {
        printf(" %s\n", looks[look]);
        vt_set_bool(s.engine, cloud, property("volumeRender.lighting"), look == 1);
        vt_set_bool(s.engine, cloud, property("volumeRender.isosurface"), look == 2);
        vt_set_float(s.engine, cloud, property("volumeRender.isovalue"), 0.4f);
        vt_set_text(s.engine, cloud, property("volumeRender.mode"), look == 3 ? "maximum" : "composite");
        draw(&s, full, looks[look]);
        vt_get_float(s.engine, cloud, property("volumeRender.textureMemory"), &memory);
        for (i = 0; i < 3; ++i) {
            double mean;
            check(vt_set_text(s.engine, cloud, property("volumeRender.precision"), formats[i]) == VT_OK, formats[i]);
            snprintf(name, sizeof(name), "%s-%s", looks[look], formats[i]);
            draw(&s, other, name);
            mean = difference(full, other, &most);
            vt_get_float(s.engine, cloud, property("volumeRender.textureMemory"), &less);
            printf("  differs by %.2f on average, %d at most; %.2f of %.2f MiB\n", mean, most, less, memory);
            check(mean < 1.5, "the picture is the full floats'");
            check(less < memory * 0.6f || textIs(&s, cloud, "volumeRender.precisionInUse", "full"), "in less memory");
        }
        vt_set_text(s.engine, cloud, property("volumeRender.precision"), "full");

        /* 27 to 64 bricks in all, of 0.14 MiB. */
        vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 3.9f);
        snprintf(name, sizeof(name), "%s-bricks", looks[look]);
        draw(&s, other, name);
        vt_get_int(s.engine, cloud, property("volumeRender.brickCount"), &bricks);
        vt_get_int(s.engine, cloud, property("volumeRender.brickLevel"), &level);
        vt_get_float(s.engine, cloud, property("volumeRender.textureMemory"), &less);
        {
            const double mean = difference(full, other, &most);
            printf("  %d bricks, level %d, %.2f MiB: differs by %.2f on average, %d at most\n", (int)bricks, (int)level, less, mean, most);
            check(bricks > 1 && bricks < 64 && less <= 3.9f && level == 0, "a small budget keeps the bricks that show");
            check(mean < 0.5 && most < 40, "and the picture");
        }
        vt_set_text(s.engine, cloud, property("volumeRender.precision"), "normalized8");
        vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 0.2f);
        snprintf(name, sizeof(name), "%s-coarse", looks[look]);
        draw(&s, other, name);
        vt_get_int(s.engine, cloud, property("volumeRender.brickLevel"), &level);
        {
            const double mean = difference(full, other, &most);
            printf("  level %d: differs by %.2f on average\n", (int)level, mean);
            check(level > 0 && mean < 12.0, "a smaller one draws a coarser volume, much alike");
        }
        vt_set_text(s.engine, cloud, property("volumeRender.precision"), "full");
        vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 2048.0f);
        draw(&s, other, "back");
        check(difference(full, other, &most) == 0.0, "with room again, one texture draws what it did");
    }

    /* A look that shows more needs bricks that were not kept. */
    vt_set_text(s.engine, cloud, property("volumeRender.mode"), "composite");
    vt_set_bool(s.engine, cloud, property("volumeRender.lighting"), 0);
    vt_set_float(s.engine, cloud, property("volumeRender.threshold"), 0.7f);
    vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 3.9f);
    draw(&s, other, "few");
    vt_get_int(s.engine, cloud, property("volumeRender.brickCount"), &level);
    vt_set_float(s.engine, cloud, property("volumeRender.threshold"), 0.05f);
    draw(&s, other, "more");
    vt_get_int(s.engine, cloud, property("volumeRender.brickCount"), &bricks);
    vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 2048.0f);
    draw(&s, full, "all");
    printf("  %d bricks, then %d\n", (int)level, (int)bricks);
    check(level < bricks && difference(full, other, &most) < 0.5, "a look that shows more brings its bricks");

    /* Gaps. */
    missing = (uint8_t*)calloc((size_t)dim * dim * dim, 1);
    for (i = 0; i < dim * dim * dim; ++i) missing[i] = (i % dim) < dim * 3 / 10;
    holed = balls(s.engine, dim, centres, 2, missing);
    free(missing);
    vtv_entity_set_volume(s.engine, cloud, holed);
    draw(&s, full, "gaps");
    vt_set_text(s.engine, cloud, property("volumeRender.precision"), "normalized8");
    draw(&s, other, "gaps-compact");
    check(!textIs(&s, cloud, "volumeRender.precisionInUse", "normalized8") && difference(full, other, &most) < 1.5,
        "a volume with gaps is drawn from floats, its gaps where they were");
    vt_get_float(s.engine, cloud, property("volumeRender.textureMemory"), &memory);
    vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), memory * 0.9f);
    draw(&s, other, "gaps-bricks");
    vt_get_int(s.engine, cloud, property("volumeRender.brickCount"), &bricks);
    check(bricks > 0 && difference(full, other, &most) < 1.5, "in bricks too");

    vt_engine_destroy(s.engine);
    free(full);
    free(other);
}

static void slices(void)
{
    static const float centres[1][4] = {{0.1f, -0.1f, 0, 0.8f}};
    static const char* const formats[3] = {"half", "normalized16", "normalized8"};
    scene s;
    vt_entity slice = 0;
    uint8_t *full = (uint8_t*)malloc(BYTES), *other = (uint8_t*)malloc(BYTES);
    int i, most = 0;

    printf("\na slice from smaller texels\n");
    if (!start(&s, (vt_vec3){0, 0, 3.2f})) {
        free(full);
        free(other);
        return;
    }
    draw(&s, other, "no-slice");
    check(vt_entity_create(s.engine, 0, "Slice", &slice) == VT_OK && vt_component_add(s.engine, slice, "slice") == VT_OK &&
        vtv_entity_set_volume(s.engine, slice, balls(s.engine, 48, centres, 1, NULL)) == VT_OK, "a slice");
    draw(&s, full, "slice");
    check(difference(full, other, &most) > 20.0, "it is drawn");
    for (i = 0; i < 3; ++i) {
        double mean;
        check(vt_set_text(s.engine, slice, property("slice.precision"), formats[i]) == VT_OK, formats[i]);
        draw(&s, other, formats[i]);
        mean = difference(full, other, &most);
        printf("  differs by %.2f on average, %d at most\n", mean, most);
        check(mean < 1.0 && most <= 6, "the picture is the full floats'");
    }
    vt_engine_destroy(s.engine);
    free(full);
    free(other);
}

static vt_entity lightOf(scene* s, const char* type, vt_vec3 rotation)
{
    vt_entity light = 0;
    check(vt_entity_create(s->engine, 0, "Light", &light) == VT_OK && vt_component_add(s->engine, light, "light") == VT_OK &&
        vt_set_text(s->engine, light, property("light.type"), type) == VT_OK, "a light");
    vt_set_vec3(s->engine, light, property("node.rotation"), rotation);
    return light;
}

static vt_entity boxOf(scene* s, vt_vec3 place, vt_vec3 size)
{
    vt_entity box = 0;
    vt_entity_create(s->engine, 0, "Box", &box);
    vt_component_add(s->engine, box, "render");
    vt_set_text(s->engine, box, property("render.type"), "box");
    vt_set_vec3(s->engine, box, property("node.position"), place);
    vt_set_vec3(s->engine, box, property("node.scale"), size);
    return box;
}

static void lights(void)
{
    /* Two balls side by side. */
    static const float centres[2][4] = {{-0.5f, 0, 0, 0.45f}, {0.45f, 0, 0, 0.45f}};
    scene s;
    vt_entity cloud, sun, wall, lamp;
    uint8_t *a = (uint8_t*)malloc(BYTES), *b = (uint8_t*)malloc(BYTES);
    int32_t count = 0;
    double left, right, open, shaded;

    printf("\nthe scene's lights\n");
    if (!start(&s, (vt_vec3){0, 0, 3.2f})) {
        free(a);
        free(b);
        return;
    }
    cloud = cloudOf(&s, balls(s.engine, 48, centres, 2, NULL));
    vt_set_float(s.engine, cloud, property("volumeRender.density"), 0.0f);
    vt_set_bool(s.engine, cloud, property("volumeRender.isosurface"), 1);
    vt_set_float(s.engine, cloud, property("volumeRender.isovalue"), 0.3f);
    vt_set_color(s.engine, cloud, property("volumeRender.isoColor"), (vt_color){0.8f, 0.8f, 0.8f, 1});
    vt_set_float(s.engine, cloud, property("volumeRender.ambient"), 0.05f);
    vt_set_float(s.engine, cloud, property("volumeRender.specular"), 0.0f);
    check(vt_set_text(s.engine, cloud, property("volumeRender.lightFrom"), "scene") == VT_OK, "lit by the scene");
    draw(&s, a, "dark");
    vt_get_int(s.engine, cloud, property("volumeRender.lightCount"), &count);
    open = brightness(a, 0.30, 0.45, 0.40, 0.55);
    check(count == 0 && open < 90.0, "with no light, ambient alone");

    sun = lightOf(&s, "directional", (vt_vec3){0, 0, 90});     /* shining along +x */
    draw(&s, a, "sun-from-left");
    vt_get_int(s.engine, cloud, property("volumeRender.lightCount"), &count);
    left = brightness(a, 0.24, 0.45, 0.29, 0.55);
    right = brightness(a, 0.38, 0.45, 0.43, 0.55);
    printf("  from the left: %.0f on the left of a ball, %.0f on its right\n", left, right);
    check(count == 1 && left > right * 1.5, "the side towards the light is lit");
    vt_set_vec3(s.engine, sun, property("node.rotation"), (vt_vec3){0, 0, -90});
    draw(&s, a, "sun-from-right");
    left = brightness(a, 0.24, 0.45, 0.29, 0.55);
    right = brightness(a, 0.38, 0.45, 0.43, 0.55);
    printf("  from the right: %.0f, %.0f\n", left, right);
    check(right > left * 1.5, "and it moves with it");

    /* The left ball shadows the right one. */
    vt_set_vec3(s.engine, sun, property("node.rotation"), (vt_vec3){0, 0, 90});
    draw(&s, a, "unshadowed");
    vt_set_bool(s.engine, sun, property("light.castShadows"), 1);
    draw(&s, b, "self-shadowed");
    open = brightness(a, 0.56, 0.47, 0.61, 0.53);
    shaded = brightness(b, 0.56, 0.47, 0.61, 0.53);
    left = fabs(brightness(a, 0.24, 0.45, 0.29, 0.55) - brightness(b, 0.24, 0.45, 0.29, 0.55));
    printf("  second ball %.0f, in the first one's shadow %.0f; the first changes by %.1f\n", open, shaded, left);
    check(shaded < open * 0.7, "a light that casts shadows is held back by the volume itself");
    check(left < 12.0, "what faces it does not shadow itself");
    vt_set_bool(s.engine, cloud, property("volumeRender.castShadows"), 1);
    draw(&s, a, "self-casting");
    draw(&s, a, "self-casting");
    {
        int most = 0;
        const double by = difference(a, b, &most);
        printf("  casting too: differs by %.2f, %d at most\n", by, most);
        check(by < 0.5, "the shadow it throws does not fall on itself");
    }
    vt_set_bool(s.engine, cloud, property("volumeRender.castShadows"), 0);
    vt_set_bool(s.engine, cloud, property("volumeRender.shadows"), 0);
    draw(&s, b, "shadows-off");
    check(fabs(brightness(b, 0.56, 0.47, 0.61, 0.53) - open) < 3.0, "unless shadows are off");
    vt_set_bool(s.engine, cloud, property("volumeRender.shadows"), 1);

    /* Something opaque between the light and the first ball, out of the picture. */
    draw(&s, a, "before-wall");
    wall = boxOf(&s, (vt_vec3){-2.6f, 0, 0}, (vt_vec3){0.1f, 2, 2});
    draw(&s, b, "behind-wall");
    draw(&s, b, "behind-wall");
    open = brightness(a, 0.24, 0.45, 0.29, 0.55);
    shaded = brightness(b, 0.24, 0.45, 0.29, 0.55);
    printf("  first ball %.0f, behind a wall %.0f\n", open, shaded);
    check(shaded < open * 0.6, "the scene's geometry shadows the volume");
    vt_set_vec3(s.engine, wall, property("node.position"), (vt_vec3){-2.6f, 1.0f, 0});
    draw(&s, b, "half-wall");
    {
        const double top = brightness(b, 0.27, 0.38, 0.31, 0.45), bottom = brightness(b, 0.27, 0.55, 0.31, 0.62);
        printf("  behind a wall up from the middle: %.0f above, %.0f below\n", top, bottom);
        check(top < bottom * 0.7, "just where it stands");
    }
    vt_entity_destroy(s.engine, wall);

    /* A lamp, near one ball. */
    vt_entity_destroy(s.engine, sun);
    lamp = lightOf(&s, "point", (vt_vec3){0, 0, 0});
    vt_set_vec3(s.engine, lamp, property("node.position"), (vt_vec3){-0.5f, 0, 1.2f});
    vt_set_float(s.engine, lamp, property("light.range"), 1.6f);
    draw(&s, a, "lamp");
    left = brightness(a, 0.30, 0.45, 0.38, 0.55);
    right = brightness(a, 0.62, 0.45, 0.70, 0.55);
    printf("  a lamp before the left ball: %.0f, the right one %.0f\n", left, right);
    check(left > right * 1.5, "a point light falls off");

    /* A lit cloud rather than a surface. */
    vt_set_bool(s.engine, cloud, property("volumeRender.isosurface"), 0);
    vt_set_bool(s.engine, cloud, property("volumeRender.lighting"), 1);
    vt_set_float(s.engine, cloud, property("volumeRender.density"), 8.0f);
    draw(&s, b, "lamp-cloud");
    check(brightness(b, 0.30, 0.45, 0.38, 0.55) > brightness(b, 0.62, 0.45, 0.70, 0.55) * 1.3, "composited samples are lit so too");

    vt_engine_destroy(s.engine);
    free(a);
    free(b);
}

/* Something before a point or spot light at the front, up and to the left: the shadow is there alone. */
static void lamps(void)
{
    static const float centres[2][4] = {{-0.5f, 0, 0, 0.45f}, {0.45f, 0, 0, 0.45f}};
    static const char* const types[3] = {"spot", "spot", "omni"};
    static const char* const names[3] = {"a spot", "a rolled spot", "a point light"};
    uint8_t *a = (uint8_t*)malloc(BYTES), *b = (uint8_t*)malloc(BYTES);
    scene s;
    vt_entity cloud;
    int i;

    printf("\nshadows from lamps\n");
    if (!start(&s, (vt_vec3){0, 0, 3.2f})) {
        free(a);
        free(b);
        return;
    }
    cloud = cloudOf(&s, balls(s.engine, 48, centres, 2, NULL));
    vt_set_float(s.engine, cloud, property("volumeRender.density"), 0.0f);
    vt_set_bool(s.engine, cloud, property("volumeRender.isosurface"), 1);
    vt_set_float(s.engine, cloud, property("volumeRender.isovalue"), 0.3f);
    vt_set_color(s.engine, cloud, property("volumeRender.isoColor"), (vt_color){0.8f, 0.8f, 0.8f, 1});
    vt_set_float(s.engine, cloud, property("volumeRender.ambient"), 0.05f);
    vt_set_float(s.engine, cloud, property("volumeRender.specular"), 0.0f);
    vt_set_text(s.engine, cloud, property("volumeRender.lightFrom"), "scene");
    for (i = 0; i < 3; ++i) {
        const vt_entity lamp = lightOf(&s, types[i], (vt_vec3){90, 0, i == 1 ? 40.0f : 0.0f});    /* along -z */
        vt_entity wall;
        double open[4], shut[4];
        int k;
        char name[32];
        vt_set_vec3(s.engine, lamp, property("node.position"), (vt_vec3){0, 0, 6});
        vt_set_float(s.engine, lamp, property("light.range"), 14.0f);
        vt_set_float(s.engine, lamp, property("light.outerConeAngle"), 30.0f);
        vt_set_float(s.engine, lamp, property("light.innerConeAngle"), 28.0f);
        vt_set_bool(s.engine, lamp, property("light.castShadows"), 1);
        draw(&s, a, "lamp-open");
        vt_set_bool(s.engine, cloud, property("volumeRender.castShadows"), 1);
        draw(&s, b, "lamp-own");
        draw(&s, b, "lamp-own");
        open[0] = difference(a, b, &k);
        printf("  %s, the volume casting too: differs by %.2f, %d at most\n", names[i], open[0], k);
        check(open[0] < 0.5, "the shadow it throws does not fall on itself");
        vt_set_bool(s.engine, cloud, property("volumeRender.castShadows"), 0);
        wall = boxOf(&s, (vt_vec3){-1, 1, 4.5f}, (vt_vec3){2, 2, 0.1f});
        draw(&s, b, "lamp-wall");
        snprintf(name, sizeof(name), "lamp-wall-%d", i);
        draw(&s, b, name);
        for (k = 0; k < 4; ++k) {    /* top left, bottom left, top right, bottom right */
            const double x = k < 2 ? 0.32 : 0.63, y = k % 2 ? 0.54 : 0.40;
            open[k] = brightness(a, x, y, x + 0.05, y + 0.06);
            shut[k] = brightness(b, x, y, x + 0.05, y + 0.06);
        }
        printf("  %s: %.0f %.0f %.0f %.0f, behind a wall up and left %.0f %.0f %.0f %.0f\n", names[i], open[0], open[1], open[2], open[3],
            shut[0], shut[1], shut[2], shut[3]);
        check(open[0] > 60.0 && shut[0] < open[0] * 0.6, "geometry shadows the volume from a lamp");
        check(fabs(shut[1] - open[1]) < 3.0 && fabs(shut[2] - open[2]) < 3.0 && fabs(shut[3] - open[3]) < 3.0, "just where it stands");
        vt_entity_destroy(s.engine, wall);

        /* From the side: another face of a point light's shadow. */
        vt_set_vec3(s.engine, lamp, property("node.position"), (vt_vec3){-5, 0, 0});
        vt_set_vec3(s.engine, lamp, property("node.rotation"), (vt_vec3){0, 0, 90});
        wall = boxOf(&s, (vt_vec3){-2.6f, 1.0f, 0}, (vt_vec3){0.1f, 2, 4});
        draw(&s, b, "lamp-side");
        snprintf(name, sizeof(name), "lamp-side-%d", i);
        draw(&s, b, name);
        shut[0] = brightness(b, 0.27, 0.38, 0.31, 0.45);
        shut[1] = brightness(b, 0.27, 0.55, 0.31, 0.62);
        printf("  from the left, a wall up from the middle: %.0f above, %.0f below\n", shut[0], shut[1]);
        check(shut[0] < shut[1] * 0.7, "from the side too");
        vt_entity_destroy(s.engine, wall);
        vt_entity_destroy(s.engine, lamp);
    }
    vt_engine_destroy(s.engine);
    free(a);
    free(b);
}

static void casting(void)
{
    static const float centre[1][4] = {{0, 0, 0, 0.8f}};
    scene s;
    vt_entity cloud, sun, second;
    int i;
    uint8_t *a = (uint8_t*)malloc(BYTES), *b = (uint8_t*)malloc(BYTES);
    double open, dense, thin, beside;
    int32_t casts = 0;

    printf("\na shadow on the floor\n");
    if (!start(&s, (vt_vec3){0, 5.0f, 5.0f})) {
        free(a);
        free(b);
        return;
    }
    vt_set_vec3(s.engine, s.camera, property("node.rotation"), (vt_vec3){-45, 0, 0});
    boxOf(&s, (vt_vec3){0, -1.6f, 0}, (vt_vec3){12, 0.2f, 12});
    cloud = cloudOf(&s, balls(s.engine, 48, centre, 1, NULL));
    vt_set_float(s.engine, cloud, property("volumeRender.density"), 20.0f);
    sun = lightOf(&s, "directional", (vt_vec3){0, 0, 45});     /* down and to +x: the shadow falls to the right */
    vt_set_bool(s.engine, sun, property("light.castShadows"), 1);
    draw(&s, a, "floor");
    check(vt_set_bool(s.engine, cloud, property("volumeRender.castShadows"), 1) == VT_OK, "castShadows");
    draw(&s, b, "floor-shadow");
    draw(&s, b, "floor-shadow");
    vt_get_bool(s.engine, cloud, property("volumeRender.castingShadow"), &casts);
    /* The floor under the shadow's middle, (1.5, -1.5, 0). */
    open = brightness(a, 0.66, 0.60, 0.70, 0.66);
    dense = brightness(b, 0.66, 0.60, 0.70, 0.66);
    beside = fabs(brightness(a, 0.05, 0.60, 0.20, 0.70) - brightness(b, 0.05, 0.60, 0.20, 0.70));
    printf("  floor %.0f, shadowed %.0f, beside it a change of %.1f\n", open, dense, beside);
    check(casts && dense < open * 0.75, "the floor under it is darker");
    check(beside < 2.0, "and lit beside it");
    vt_set_float(s.engine, cloud, property("volumeRender.density"), 1.0f);
    draw(&s, b, "floor-thin");
    draw(&s, b, "floor-thin");
    thin = brightness(b, 0.66, 0.60, 0.70, 0.66);
    printf("  of a thin cloud %.0f\n", thin);
    check(thin > dense + 5.0 && thin < open - 2.0, "a thin cloud throws a thin shadow");

    /* A second one from the other side: a shadow each, where the other light still falls. */
    vt_set_float(s.engine, cloud, property("volumeRender.density"), 20.0f);
    vt_set_float(s.engine, sun, property("light.intensity"), 0.4f);
    second = lightOf(&s, "directional", (vt_vec3){0, 0, -45});
    vt_set_float(s.engine, second, property("light.intensity"), 0.4f);
    vt_set_bool(s.engine, second, property("light.castShadows"), 1);
    vt_set_bool(s.engine, cloud, property("volumeRender.castShadows"), 0);
    draw(&s, a, "floor-two-open");
    vt_set_bool(s.engine, cloud, property("volumeRender.castShadows"), 1);
    draw(&s, b, "floor-two");
    draw(&s, b, "floor-two");
    vt_get_bool(s.engine, cloud, property("volumeRender.castingShadow"), &casts);
    if (!casts) {
        printf("  skipped: this engine has no casters for one light\n");
    } else {
        const double openR = brightness(a, 0.66, 0.60, 0.70, 0.66), openL = brightness(a, 0.30, 0.60, 0.34, 0.66);
        const double right = brightness(b, 0.66, 0.60, 0.70, 0.66), left = brightness(b, 0.30, 0.60, 0.34, 0.66);
        printf("  from two: %.0f and %.0f, shadowed %.0f and %.0f\n", openL, openR, left, right);
        check(right < openR * 0.9 && left < openL * 0.9 && fabs(left - right) < 6.0, "two lights throw a shadow each");
        check(left > dense + 10.0, "in which the other one still shines");
    }
    vt_entity_destroy(s.engine, second);

    /* From lamps above, straight down. */
    vt_set_bool(s.engine, sun, property("light.castShadows"), 0);
    vt_set_float(s.engine, sun, property("light.intensity"), 0.0f);
    for (i = 0; i < 2; ++i) {
        double lit, off;
        second = lightOf(&s, i ? "omni" : "spot", (vt_vec3){0, 0, 0});
        vt_set_vec3(s.engine, second, property("node.position"), (vt_vec3){0, 4, 0});
        vt_set_float(s.engine, second, property("light.range"), 16.0f);
        vt_set_float(s.engine, second, property("light.outerConeAngle"), 60.0f);
        vt_set_float(s.engine, second, property("light.innerConeAngle"), 58.0f);
        vt_set_float(s.engine, second, property("light.shadowBias"), 0.2f);     /* or the floor shadows itself */
        vt_set_bool(s.engine, second, property("light.castShadows"), 1);
        vt_set_bool(s.engine, cloud, property("volumeRender.castShadows"), 0);
        draw(&s, a, i ? "floor-point-open" : "floor-spot-open");
        vt_set_bool(s.engine, cloud, property("volumeRender.castShadows"), 1);
        draw(&s, b, i ? "floor-point" : "floor-spot");
        draw(&s, b, i ? "floor-point" : "floor-spot");
        lit = brightness(a, 0.47, 0.63, 0.53, 0.69);
        off = brightness(b, 0.47, 0.63, 0.53, 0.69);
        beside = fabs(brightness(a, 0.12, 0.60, 0.22, 0.70) - brightness(b, 0.12, 0.60, 0.22, 0.70));
        printf("  from a %s above: %.0f, shadowed %.0f, beside it a change of %.1f\n", i ? "point light" : "spot", lit, off, beside);
        check(lit > 30.0 && off < lit * 0.6 && beside < 2.0, "a lamp's light is held back too");
        vt_entity_destroy(s.engine, second);
    }
    vt_set_bool(s.engine, sun, property("light.castShadows"), 1);
    vt_set_float(s.engine, sun, property("light.intensity"), 1.0f);
    draw(&s, b, "floor-one");
    vt_get_bool(s.engine, cloud, property("volumeRender.castingShadow"), &casts);
    check(casts, "one again: thrown again");
    vt_component_remove(s.engine, cloud, "volumeRender");
    s.cloud = 0;
    draw(&s, b, "floor-gone");
    draw(&s, b, "floor-gone");
    dense = brightness(b, 0.66, 0.60, 0.70, 0.66);
    printf("  removed: %.0f\n", dense);
    check(fabs(dense - open) < 2.0, "removed, the volume takes its shadow with it");

    vt_engine_destroy(s.engine);
    free(a);
    free(b);
}

#ifdef VTV_TEST_NETCDF
/* A braid of three strands along x, longer than a texture can be. */
static int writeBraid(const char* path, size_t nx, size_t ny, size_t nz)
{
    int id, var, dims[3], bad;
    size_t x, y, z, i = 0;
    int s;
    float* data = (float*)malloc(sizeof(float) * nx * ny * nz);
    for (z = 0; z < nz; ++z) {
        for (y = 0; y < ny; ++y) {
            for (x = 0; x < nx; ++x, ++i) {
                float most = 0.0f;
                for (s = 0; s < 3; ++s) {
                    const float turn = 0.02f * (float)x + 2.0944f * (float)s;
                    const float dy = (float)y / (float)(ny - 1) - 0.5f - 0.28f * cosf(turn);
                    const float dz = (float)z / (float)(nz - 1) - 0.5f - 0.28f * sinf(turn);
                    most = fmaxf(most, (1.0f - sqrtf(dy * dy + dz * dz) / 0.2f) * (0.75f + 0.25f * sinf(0.4f * (float)x)));
                }
                data[i] = most;
            }
        }
    }
    if (nc_create(path, NC_CLOBBER | NC_NETCDF4, &id) != NC_NOERR) return 0;
    bad = nc_def_dim(id, "z", nz, &dims[0]) | nc_def_dim(id, "y", ny, &dims[1]) | nc_def_dim(id, "x", nx, &dims[2]);
    bad |= nc_def_var(id, "braid", NC_FLOAT, 3, dims, &var) | nc_enddef(id) | nc_put_var_float(id, var, data) | nc_close(id);
    free(data);
    return bad == NC_NOERR;
}

/* A sea over a turned grid, on levels that follow its floor. */
static int writeSea(const char* path)
{
    enum { NX = 160, NY = 120, NZ = 14 };
    static double lon[NY][NX], lat[NY][NX], h[NY][NX], eta[NY][NX], s[NZ], c[NZ];
    static float t[NZ][NY][NX];
    const double hc = 5.0;
    const char* const standard = "ocean_s_coordinate_g2";
    const char* const terms = "s: s C: cs eta: eta depth: h depth_c: hc";
    int id, dims[3], v[8], i, j, k, status = 0;
    for (k = 0; k < NZ; ++k) {
        s[k] = (k + 0.5) / NZ - 1.0;
        c[k] = -s[k] * s[k];
        for (j = 0; j < NY; ++j) {
            for (i = 0; i < NX; ++i) {
                lon[j][i] = 0.5 * i - 0.2 * j + 0.0005 * i * j;
                lat[j][i] = 0.2 * i + 0.5 * j;
                h[j][i] = 25.0 + 30.0 * i / NX + 5.0 * sin(0.1 * j);
                t[k][j][i] = (float)(1.0 + sin(0.12 * i + 0.3 * k) * cos(0.1 * j) + 0.05 * k);
            }
        }
    }
    if (nc_create(path, NC_CLOBBER | NC_64BIT_OFFSET, &id) != NC_NOERR) return 0;
    status |= nc_def_dim(id, "s", NZ, &dims[0]) | nc_def_dim(id, "j", NY, &dims[1]) | nc_def_dim(id, "i", NX, &dims[2]);
    status |= nc_def_var(id, "lon", NC_DOUBLE, 2, dims + 1, &v[0]) | nc_def_var(id, "lat", NC_DOUBLE, 2, dims + 1, &v[1]);
    status |= nc_def_var(id, "h", NC_DOUBLE, 2, dims + 1, &v[2]) | nc_def_var(id, "eta", NC_DOUBLE, 2, dims + 1, &v[3]);
    status |= nc_def_var(id, "s", NC_DOUBLE, 1, dims, &v[4]) | nc_def_var(id, "cs", NC_DOUBLE, 1, dims, &v[5]);
    status |= nc_def_var(id, "hc", NC_DOUBLE, 0, NULL, &v[6]) | nc_def_var(id, "temp", NC_FLOAT, 3, dims, &v[7]);
    status |= nc_put_att_text(id, v[0], "units", 12, "degrees_east") | nc_put_att_text(id, v[1], "units", 13, "degrees_north");
    status |= nc_put_att_text(id, v[4], "standard_name", strlen(standard), standard) | nc_put_att_text(id, v[4], "formula_terms", strlen(terms), terms);
    status |= nc_put_att_text(id, v[7], "coordinates", 7, "lon lat") | nc_enddef(id);
    status |= nc_put_var_double(id, v[0], &lon[0][0]) | nc_put_var_double(id, v[1], &lat[0][0]) | nc_put_var_double(id, v[2], &h[0][0]);
    status |= nc_put_var_double(id, v[3], &eta[0][0]) | nc_put_var_double(id, v[4], s) | nc_put_var_double(id, v[5], c);
    status |= nc_put_var_double(id, v[6], &hc) | nc_put_var_float(id, v[7], &t[0][0][0]);
    return (nc_close(id) | status) == NC_NOERR;
}

/* Three steps of a braid that moves and fades. */
static int writeSteps(const char* path, size_t nx, size_t ny, size_t nz)
{
    int id, var, dims[4], bad;
    size_t t, x, y, z, i = 0;
    int s;
    float* data = (float*)malloc(sizeof(float) * 3 * nx * ny * nz);
    for (t = 0; t < 3; ++t) for (z = 0; z < nz; ++z) for (y = 0; y < ny; ++y) for (x = 0; x < nx; ++x, ++i) {
        float most = 0.0f;
        for (s = 0; s < 3; ++s) {
            const float turn = 0.03f * (float)x + 2.0944f * (float)s + 0.5f * (float)t;
            const float dy = (float)y / (float)(ny - 1) - 0.5f - 0.28f * cosf(turn);
            const float dz = (float)z / (float)(nz - 1) - 0.5f - 0.28f * sinf(turn);
            most = fmaxf(most, (1.0f - sqrtf(dy * dy + dz * dz) / 0.2f) * (0.75f + 0.25f * sinf(0.4f * (float)x)));
        }
        data[i] = most * (1.0f - 0.25f * (float)t);
    }
    if (nc_create(path, NC_CLOBBER | NC_NETCDF4, &id) != NC_NOERR) return 0;
    bad = nc_def_dim(id, "time", 3, &dims[0]) | nc_def_dim(id, "z", nz, &dims[1]) | nc_def_dim(id, "y", ny, &dims[2]) |
        nc_def_dim(id, "x", nx, &dims[3]);
    bad |= nc_def_var(id, "braid", NC_FLOAT, 4, dims, &var) | nc_enddef(id) | nc_put_var_float(id, var, data) | nc_close(id);
    free(data);
    return bad == NC_NOERR;
}

static void blendedSteps(void)
{
    const char* path = getenv("VISUTWIN_VIZ_FLOAT_FILTER") ? "viz-capi-steps-blend.nc" : "viz-capi-steps.nc";
    static const char* const precisions[] = {"full", "half", "normalized8"};
    scene s;
    vtv_netcdf file = 0;
    vtv_netcdf_read_desc desc;
    vtv_volume whole[3] = {0, 0, 0}, parts[3] = {0, 0, 0};
    vt_entity cloud;
    uint8_t *full = (uint8_t*)malloc(BYTES), *other = (uint8_t*)malloc(BYTES);
    int32_t computing = 1, level = 0, quit = 0;
    uint32_t w, h;
    int i, k, most, ok = 1;
    double apart, alone;

    printf("\nbetween two steps read as they are drawn\n");
    if (!writeSteps(path, 700, 70, 70)) {
        check(0, "the test file is written");
        return;
    }
    if (!start(&s, (vt_vec3){150, 35, 130})) return;
    vt_set_float(s.engine, s.camera, property("camera.farClip"), 5000.0f);
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    ok = vtv_netcdf_open(s.engine, path, &file) == VT_OK;
    for (i = 0; i < 3 && ok; ++i) {
        desc.step = i;
        desc.max_samples = 0;
        ok = vtv_netcdf_read_volume(s.engine, file, &desc, &whole[i]) == VT_OK;
        desc.max_samples = 100000;
        ok = ok && vtv_netcdf_read_volume(s.engine, file, &desc, &parts[i]) == VT_OK;
    }
    check(ok, "three steps, whole and in parts");
    if (!ok) return;
    cloud = cloudOf(&s, whole[0]);
    vt_set_float(s.engine, cloud, property("volumeRender.density"), 0.3f);
    vt_set_int(s.engine, cloud, property("volumeRender.steps"), 1500);
    for (k = 0; k < 3; ++k) {
        vt_set_text(s.engine, cloud, property("volumeRender.precision"), precisions[k]);
        vtv_entity_set_volume(s.engine, cloud, whole[0]);
        check(vtv_entity_set_blend(s.engine, cloud, whole[1], 0.5f) == VT_OK, "halfway to the next");
        draw(&s, full, "steps-whole");
        vtv_entity_set_volume(s.engine, cloud, parts[0]);
        vtv_entity_set_blend(s.engine, cloud, 0, 0.0f);
        draw(&s, other, "steps-alone");
        alone = difference(full, other, &most);
        vtv_entity_set_blend(s.engine, cloud, parts[1], 0.5f);
        draw(&s, other, "steps-parts");
        vt_get_int(s.engine, cloud, property("volumeRender.brickLevel"), &level);
        apart = difference(full, other, &most);
        printf("  %s: differs by %.2f on average, %d at most; the first step alone by %.2f\n", precisions[k], apart, most, alone);
        check(level == 0 && apart < 1.5 && alone > 3.0 * apart, "mixed as the volumes in memory are");
    }
    vt_set_text(s.engine, cloud, property("volumeRender.precision"), "full");

    /* A larger atlas, for two steps, is filled over some frames: the one before is drawn meanwhile. */
    vtv_entity_set_volume(s.engine, cloud, parts[0]);
    vtv_entity_set_blend(s.engine, cloud, 0, 0.0f);
    vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 512.0f);
    draw(&s, full, "steps-one");
    {
        float before = 0.0f, after = 0.0f;
        double worst = 0.0;
        vt_get_float(s.engine, cloud, property("volumeRender.textureMemory"), &before);
        vtv_entity_set_blend(s.engine, cloud, parts[1], 0.0f);
        computing = 1;
        for (i = 0; i < 5000 && computing; ++i) {
            vt_frame(s.engine, 1.0f / 60.0f, &quit);
            vt_get_bool(s.engine, cloud, property("volumeRender.computing"), &computing);
            vt_camera_read_pixels(s.engine, s.camera, other, BYTES, &w, &h);
            apart = difference(full, other, &most);
            if (apart > worst) worst = apart;
        }
        vt_get_float(s.engine, cloud, property("volumeRender.textureMemory"), &after);
        printf("  from %.0f to %.0f MiB in %d frames: differs by %.3f at most\n", before, after, i, worst);
        check(!computing && after > before && worst < 0.1, "the next step read ahead, no frame of this one changes");
    }

    /* On to the next step, its bricks read before. */
    for (i = 0; i < 2; ++i) {
        const int from = i == 0 ? 1 : 0, to = i == 0 ? 2 : 1;   /* ahead, then a step back and on again */
        vtv_entity_set_volume(s.engine, cloud, whole[to]);
        vtv_entity_set_blend(s.engine, cloud, 0, 0.0f);
        draw(&s, full, "steps-next-whole");
        vtv_entity_set_volume(s.engine, cloud, parts[from]);
        vtv_entity_set_blend(s.engine, cloud, parts[to], 0.0f);
        draw(&s, other, "steps-before");
        alone = difference(full, other, &most);
        vtv_entity_set_volume(s.engine, cloud, parts[to]);
        vtv_entity_set_blend(s.engine, cloud, 0, 0.0f);
        vt_frame(s.engine, 1.0f / 60.0f, &quit);
        vt_get_bool(s.engine, cloud, property("volumeRender.computing"), &computing);
        vt_camera_read_pixels(s.engine, s.camera, other, BYTES, &w, &h);
        apart = difference(full, other, &most);
        printf("  the next step's first frame: differs by %.2f, the step before by %.2f\n", apart, alone);
        check(!computing && apart < 1.5 && alone > 3.0 * apart, "the next step is sharp from its first frame");
    }

    /* Little room: both share it. */
    vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 4.0f);
    vtv_entity_set_volume(s.engine, cloud, whole[0]);
    vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 1024.0f);
    vtv_entity_set_blend(s.engine, cloud, whole[1], 0.5f);
    draw(&s, full, "steps-whole");
    vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 4.0f);
    vtv_entity_set_volume(s.engine, cloud, parts[0]);
    vtv_entity_set_blend(s.engine, cloud, parts[1], 0.5f);
    draw(&s, other, "steps-small");
    {
        float memory = 0.0f;
        vt_get_float(s.engine, cloud, property("volumeRender.textureMemory"), &memory);
        apart = difference(full, other, &most);
        printf("  in %.1f MiB: differs by %.2f\n", memory, apart);
        check(memory <= 4.0f && apart < 6.0, "within the budget, coarser");
    }

    /* One in parts and one in memory do not mix; nor does a step to a volume let go. */
    vtv_entity_set_blend(s.engine, cloud, whole[1], 0.5f);
    draw(&s, other, "steps-unlike");
    vtv_entity_set_blend(s.engine, cloud, 0, 0.0f);
    draw(&s, full, "steps-first");
    check(difference(full, other, &most) < 0.5, "one in parts and one in memory: the first alone");
    vtv_entity_set_blend(s.engine, cloud, parts[1], 0.5f);
    vt_frame(s.engine, 1.0f / 60.0f, &quit);
    vtv_volume_release(s.engine, parts[1]);
    vtv_netcdf_release(s.engine, file);
    vtv_entity_set_volume(s.engine, cloud, 0);
    vt_frame(s.engine, 1.0f / 60.0f, &quit);
    check(vtv_entity_set_blend(s.engine, cloud, 999999, 0.5f) == VT_ERROR_NOT_FOUND &&
        vtv_entity_set_blend(s.engine, s.camera, 0, 0.0f) == VT_ERROR_NO_TARGET &&
        vtv_entity_set_blend(s.engine, cloud, 0, NAN) == VT_ERROR_INVALID_ARGUMENT, "refusals");
    vt_engine_destroy(s.engine);
    remove(path);
    free(full);
    free(other);
}

static void fromCurvedFile(void)
{
    const char* path = getenv("VISUTWIN_VIZ_FLOAT_FILTER") ? "viz-capi-sea-blend.nc" : "viz-capi-sea.nc";
    scene s;
    vtv_netcdf file = 0;
    vtv_netcdf_read_desc desc;
    vtv_volume whole = 0, parts = 0;
    vt_entity cloud;
    uint8_t *full = (uint8_t*)malloc(BYTES), *other = (uint8_t*)malloc(BYTES);
    int32_t bricks = 0, level = 0;
    int most;
    double apart;

    printf("\na curved grid read as it is drawn\n");
    if (!writeSea(path)) {
        check(0, "the test file is written");
        return;
    }
    if (!start(&s, (vt_vec3){30, 45, 70})) return;
    vt_set_float(s.engine, s.camera, property("camera.farClip"), 5000.0f);
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    desc.variable = "temp";
    check(vtv_netcdf_open(s.engine, path, &file) == VT_OK && vtv_netcdf_read_volume(s.engine, file, &desc, &whole) == VT_OK, "read whole");
    desc.max_samples = 100000;
    check(vtv_netcdf_read_volume(s.engine, file, &desc, &parts) == VT_OK, "and in parts");
    cloud = cloudOf(&s, whole);
    vt_set_float(s.engine, cloud, property("volumeRender.density"), 0.3f);
    vt_set_int(s.engine, cloud, property("volumeRender.steps"), 1500);
    draw(&s, full, "sea-whole");
    vtv_entity_set_volume(s.engine, cloud, parts);
    draw(&s, other, "sea-parts");
    vt_get_int(s.engine, cloud, property("volumeRender.brickCount"), &bricks);
    vt_get_int(s.engine, cloud, property("volumeRender.brickLevel"), &level);
    apart = difference(full, other, &most);
    printf("  %d bricks, level %d: differs by %.2f on average, %d at most\n", (int)bricks, (int)level, apart, most);
    check(brightness(full, 0, 0, 1, 1) > 10.0 && bricks > 20 && level == 0 && apart < 1.5, "drawn as the volume in memory is");
    vtv_netcdf_release(s.engine, file);
    vt_engine_destroy(s.engine);
    remove(path);
    free(full);
    free(other);
}

/* Until the slice is as sharp as it gets. */
static void drawSlice(scene* s, vt_entity slice, uint8_t* out, const char* name)
{
    int32_t quit = 0, computing = 1;
    int i;
    vt_frame(s->engine, 1.0f / 60.0f, &quit);
    for (i = 0; i < 5000 && computing; ++i) {
        vt_frame(s->engine, 1.0f / 60.0f, &quit);
        if (vt_get_bool(s->engine, slice, property("slice.computing"), &computing) != VT_OK) computing = 0;
    }
    check(!computing, "read");
    draw(s, out, name);
}

static void slicesFromFile(void)
{
    const char* path = getenv("VISUTWIN_VIZ_FLOAT_FILTER") ? "viz-capi-cut-blend.nc" : "viz-capi-cut.nc";
    static const vt_vec3 normals[] = {{0, 0, 1}, {0, 1, 0}, {0.2f, 1, 0.7f}};
    scene s;
    vtv_netcdf file = 0;
    vtv_netcdf_read_desc desc;
    vtv_volume whole[2] = {0, 0}, parts[2] = {0, 0};
    vt_entity slice = 0;
    uint8_t *full = (uint8_t*)malloc(BYTES), *other = (uint8_t*)malloc(BYTES), *first = (uint8_t*)malloc(BYTES);
    int32_t computing = 0, quit = 0;
    uint32_t w, h;
    int i, most, ok;
    float low = 0, high = 0, wholeLow = 0, wholeHigh = 0;
    double apart, coarse;

    printf("\na slice read from its file as it is drawn\n");
    if (!writeSteps(path, 700, 70, 70)) {
        check(0, "the test file is written");
        return;
    }
    if (!start(&s, (vt_vec3){150, 75, 130})) return;
    vt_set_float(s.engine, s.camera, property("camera.farClip"), 5000.0f);
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    ok = vtv_netcdf_open(s.engine, path, &file) == VT_OK;
    for (i = 0; i < 2 && ok; ++i) {
        desc.step = i;
        desc.max_samples = 0;
        ok = vtv_netcdf_read_volume(s.engine, file, &desc, &whole[i]) == VT_OK;
        desc.max_samples = 100000;
        ok = ok && vtv_netcdf_read_volume(s.engine, file, &desc, &parts[i]) == VT_OK;
    }
    check(ok && vt_entity_create(s.engine, 0, "Slice", &slice) == VT_OK && vt_component_add(s.engine, slice, "slice") == VT_OK, "two steps and a slice");
    if (!ok) return;
    for (i = 0; i < 3; ++i) {
        vt_set_vec3(s.engine, slice, property("slice.normal"), normals[i]);
        vtv_entity_set_volume(s.engine, slice, whole[0]);
        drawSlice(&s, slice, full, "cut-whole");
        vt_get_float(s.engine, slice, property("slice.valueMin"), &wholeLow);
        vt_get_float(s.engine, slice, property("slice.valueMax"), &wholeHigh);
        vtv_entity_set_volume(s.engine, slice, parts[0]);
        vt_frame(s.engine, 1.0f / 60.0f, &quit);
        vt_get_bool(s.engine, slice, property("slice.computing"), &computing);
        vt_camera_read_pixels(s.engine, s.camera, first, BYTES, &w, &h);
        drawSlice(&s, slice, other, "cut-parts");
        vt_get_float(s.engine, slice, property("slice.valueMin"), &low);
        vt_get_float(s.engine, slice, property("slice.valueMax"), &high);
        coarse = difference(full, first, &most);
        apart = difference(full, other, &most);
        printf("  plane %d: differs by %.2f on average, %d at most; %.2f at first; %.3f to %.3f, whole %.3f to %.3f\n", i, apart, most, coarse,
            low, high, wholeLow, wholeHigh);
        check(computing && brightness(first, 0, 0, 1, 1) > 5.0 && coarse > 3.0 * apart, "coarse at once");
        check(brightness(full, 0, 0, 1, 1) > 5.0 && apart < 0.6, "then as the volume in memory is");
        /* In memory it is measured at 64 places a side. */
        check(low <= wholeLow + 0.01f && high >= wholeHigh - 0.01f && low >= -0.001f && high <= 1.001f, "its range, of every sample");
    }
    /* A probe's numbers. */
    {
        vt_entity probe = 0;
        float values[4][50], worst = 0, between = 0;    /* one step, whole and in parts; then between two */
        size_t counted[4] = {0, 0, 0, 0};
        int k;
        ok = vt_entity_create(s.engine, 0, "Probe", &probe) == VT_OK && vt_component_add(s.engine, probe, "probe") == VT_OK;
        vt_set_text(s.engine, probe, property("probe.shape"), "line");
        vt_set_int(s.engine, probe, property("probe.samples"), 50);
        vt_set_bool(s.engine, probe, property("probe.showMarker"), 0);
        vt_set_vec3(s.engine, probe, property("probe.position"), (vt_vec3){0.03f, 0.2f, 0.4f});
        vt_set_vec3(s.engine, probe, property("probe.end"), (vt_vec3){0.93f, 0.7f, 0.6f});
        for (i = 0; i < 4 && ok; ++i) {
            const vtv_volume* from = i % 2 ? parts : whole;
            ok = vtv_entity_set_volume(s.engine, probe, from[0]) == VT_OK &&
                vtv_entity_set_blend(s.engine, probe, i > 1 ? from[1] : 0, i > 1 ? 0.4f : 0.0f) == VT_OK;
            for (k = 0, computing = 1; k < 5000 && computing; ++k) {
                vt_frame(s.engine, 1.0f / 60.0f, &quit);
                if (vt_get_bool(s.engine, probe, property("probe.computing"), &computing) != VT_OK) break;
            }
            ok = ok && !computing && vtv_probe_profile(s.engine, probe, NULL, values[i], 50, &counted[i]) == VT_OK;
        }
        for (i = 0; i < 50 && ok; ++i) {
            worst = fmaxf(worst, fmaxf(fabsf(values[0][i] - values[1][i]), fabsf(values[2][i] - values[3][i])));
            between = fmaxf(between, fabsf(values[2][i] - values[0][i]));
        }
        printf("  a probe's values differ by %.5f at most; between two steps by %.3f from the first\n", worst, between);
        check(ok && counted[1] == 50 && counted[3] == 50 && worst < 1.0e-3f, "a probe reads what it does of the volumes in memory");
        check(between > 0.01f, "and between two steps, not the first alone");
        vt_entity_destroy(s.engine, probe);
    }
    /* A surface's picture. */
    {
        vt_entity surface = 0;
        const vt_entity lamp = lightOf(&s, "directional", (vt_vec3){50, 30, 0});
        int32_t triangles[2] = {0, 0}, step = 0;
        int k;
        vt_set_bool(s.engine, slice, property("slice.enabled"), 0);
        vtv_entity_set_volume(s.engine, slice, 0);
        ok = lamp && vt_entity_create(s.engine, 0, "Surface", &surface) == VT_OK && vt_component_add(s.engine, surface, "isosurface") == VT_OK;
        vt_set_float(s.engine, surface, property("isosurface.isovalue"), 0.45f);
        for (i = 0; i < 2 && ok; ++i) {
            ok = vtv_entity_set_volume(s.engine, surface, i ? parts[0] : whole[0]) == VT_OK;
            for (k = 0, computing = 1; k < 5000 && computing; ++k) {
                vt_frame(s.engine, 1.0f / 60.0f, &quit);
                if (vt_get_bool(s.engine, surface, property("isosurface.computing"), &computing) != VT_OK) break;
                if (i && k == 0) vt_camera_read_pixels(s.engine, s.camera, first, BYTES, &w, &h);
            }
            draw(&s, i ? other : full, i ? "surface-parts" : "surface-whole");
            ok = ok && !computing && vt_get_int(s.engine, surface, property("isosurface.triangleCount"), &triangles[i]) == VT_OK;
        }
        vt_get_int(s.engine, surface, property("isosurface.step"), &step);
        coarse = difference(full, first, &most);
        apart = difference(full, other, &most);
        printf("  a surface of %d and %d triangles: differs by %.3f on average, %d at most; %.2f at first\n", triangles[0], triangles[1], apart, most, coarse);
        check(ok && step == 1 && triangles[0] > 10000 && triangles[1] == triangles[0], "an isosurface at full resolution");
        check(brightness(full, 0, 0, 1, 1) > 5.0 && apart < 0.05 && coarse > 10.0 * apart, "drawn as that of the volume in memory");

        /* Between two steps, then on to the second, made before. */
        for (i = 0; i < 4 && ok; ++i) {
            const vtv_volume* from = i % 2 ? parts : whole;
            const int to = i == 2;      /* 2: the second step alone, whole; 3: the first, the second ahead */
            ok = vtv_entity_set_volume(s.engine, surface, from[to]) == VT_OK &&
                vtv_entity_set_blend(s.engine, surface, i == 2 ? 0 : from[1], i < 2 ? 0.4f : 0.0f) == VT_OK;
            for (k = 0, computing = 1; k < 5000 && computing; ++k) {
                vt_frame(s.engine, 1.0f / 60.0f, &quit);
                if (vt_get_bool(s.engine, surface, property("isosurface.computing"), &computing) != VT_OK) break;
            }
            ok = ok && !computing;
            if (i < 2) vt_get_int(s.engine, surface, property("isosurface.triangleCount"), &triangles[i]);
            if (i == 0) memcpy(first, full, BYTES);     /* the first step alone */
            draw(&s, i % 2 ? other : full, i % 2 ? "surface-mixed" : "surface-mixed-whole");
            if (i != 1) continue;
            apart = difference(full, other, &most);
            coarse = difference(full, first, &most);
            printf("  between two, of %d and %d triangles: differs by %.3f, from the first step by %.3f\n", triangles[0], triangles[1], apart, coarse);
            check(triangles[0] > 10000 && triangles[0] == triangles[1] && apart < 0.05 && coarse > 10.0 * apart, "blended as in memory");
        }
        vtv_entity_set_volume(s.engine, surface, parts[1]);
        vtv_entity_set_blend(s.engine, surface, 0, 0.0f);
        vt_frame(s.engine, 1.0f / 60.0f, &quit);
        vt_get_bool(s.engine, surface, property("isosurface.computing"), &computing);
        vt_camera_read_pixels(s.engine, s.camera, first, BYTES, &w, &h);
        apart = difference(full, first, &most);
        coarse = difference(full, other, &most);
        printf("  the next step's first frame: differs by %.3f, the step before by %.3f\n", apart, coarse);
        check(ok && !computing && apart < 0.05 && coarse > 10.0 * apart, "the next step's is sharp from its first frame");
        vt_entity_destroy(s.engine, surface);
        vt_entity_destroy(s.engine, lamp);
        vt_set_bool(s.engine, slice, property("slice.enabled"), 1);
    }
    vtv_entity_set_volume(s.engine, slice, whole[0]);
    vtv_entity_set_blend(s.engine, slice, whole[1], 0.5f);
    drawSlice(&s, slice, full, "cut-mixed-whole");
    vtv_entity_set_volume(s.engine, slice, parts[0]);
    vtv_entity_set_blend(s.engine, slice, parts[1], 0.5f);
    drawSlice(&s, slice, other, "cut-mixed");
    apart = difference(full, other, &most);
    printf("  between two: differs by %.2f\n", apart);
    check(apart < 0.6, "mixed as in memory");

    /* On to the next, read before. */
    vtv_entity_set_volume(s.engine, slice, whole[1]);
    vtv_entity_set_blend(s.engine, slice, 0, 0.0f);
    drawSlice(&s, slice, full, "cut-next-whole");
    vtv_entity_set_volume(s.engine, slice, parts[0]);
    vtv_entity_set_blend(s.engine, slice, parts[1], 0.0f);
    drawSlice(&s, slice, other, "cut-before");
    vtv_entity_set_volume(s.engine, slice, parts[1]);
    vtv_entity_set_blend(s.engine, slice, 0, 0.0f);
    vt_frame(s.engine, 1.0f / 60.0f, &quit);
    vt_get_bool(s.engine, slice, property("slice.computing"), &computing);
    vt_camera_read_pixels(s.engine, s.camera, first, BYTES, &w, &h);
    apart = difference(full, first, &most);
    printf("  the next step's first frame: differs by %.2f, the step before by %.2f\n", apart, difference(full, other, &most));
    check(!computing && apart < 0.6, "the next step is sharp from its first frame");

    /* Moved and let go of while it is read. */
    for (i = 0; i < 20; ++i) {
        vt_set_vec3(s.engine, slice, property("slice.position"), (vt_vec3){0.5f, 0.02f * (float)i, 0.5f});
        vt_frame(s.engine, 1.0f / 60.0f, &quit);
    }
    check(vtv_netcdf_release(s.engine, file) == VT_OK && vtv_volume_release(s.engine, parts[1]) == VT_OK, "released");
    vt_entity_destroy(s.engine, slice);
    vt_frame(s.engine, 1.0f / 60.0f, &quit);
    vt_engine_destroy(s.engine);
    remove(path);
    free(full);
    free(other);
    free(first);
}

static void fromFile(void)
{
    /* CTest runs this program twice, perhaps at once. */
    const char* path = getenv("VISUTWIN_VIZ_FLOAT_FILTER") ? "viz-capi-braid-blend.nc" : "viz-capi-braid.nc";
    scene s;
    vtv_netcdf file = 0;
    vtv_netcdf_read_desc desc;
    vtv_volume whole = 0, parts = 0;
    vtv_volume_info info;
    vt_entity cloud;
    uint8_t *full = (uint8_t*)malloc(BYTES), *other = (uint8_t*)malloc(BYTES), *first = (uint8_t*)malloc(BYTES);
    int32_t bricks = 0, level = 0, computing = 0, quit = 0;
    uint32_t w, h;
    int i, k, most;
    float memory = 0.0f;
    double apart, coarse;
    static const char* const precisions[] = {"full", "half", "normalized8"};

    printf("\nread from its file as it is drawn\n");
    if (!writeBraid(path, 2100, 70, 70)) {
        check(0, "the test file is written");
        return;
    }
    if (!start(&s, (vt_vec3){100, 35, 90})) return;
    vt_set_float(s.engine, s.camera, property("camera.farClip"), 5000.0f);
    memset(&desc, 0, sizeof(desc));
    desc.size = sizeof(desc);
    check(vtv_netcdf_open(s.engine, path, &file) == VT_OK && vtv_netcdf_read_volume(s.engine, file, &desc, &whole) == VT_OK, "read whole");
    desc.max_samples = 200000;
    desc.keep_bytes = 1;    /* the bricks from the file */
    memset(&info, 0, sizeof(info));
    info.size = sizeof(info);
    check(vtv_netcdf_read_volume(s.engine, file, &desc, &parts) == VT_OK && vtv_volume_get_info(s.engine, parts, &info) == VT_OK &&
        info.dims[0] == 526, "and in parts, with every fourth sample in memory");
    cloud = cloudOf(&s, whole);
    vt_set_float(s.engine, cloud, property("volumeRender.density"), 0.3f);
    vt_set_int(s.engine, cloud, property("volumeRender.steps"), 1500);
    for (k = 0; k < 3; ++k) {
        vt_set_text(s.engine, cloud, property("volumeRender.precision"), precisions[k]);
        vtv_entity_set_volume(s.engine, cloud, whole);
        draw(&s, full, "braid-whole");
        vtv_entity_set_volume(s.engine, cloud, parts);
        vt_frame(s.engine, 1.0f / 60.0f, &quit);
        vt_get_bool(s.engine, cloud, property("volumeRender.computing"), &computing);
        vt_camera_read_pixels(s.engine, s.camera, first, BYTES, &w, &h);
        draw(&s, other, "braid-parts");
        vt_get_int(s.engine, cloud, property("volumeRender.brickCount"), &bricks);
        vt_get_int(s.engine, cloud, property("volumeRender.brickLevel"), &level);
        coarse = difference(full, first, &most);
        apart = difference(full, other, &most);
        printf("  %s: %d bricks, level %d: differs by %.2f on average, %d at most; %.2f at first\n", precisions[k], (int)bricks, (int)level,
            apart, most, coarse);
        /* On a slow machine the bricks may be there within the first frame. */
        check(brightness(first, 0, 0, 1, 1) > 15.0 && (computing ? coarse >= apart : coarse < 1.5), "drawn at once, coarse while the bricks are read");
        check(bricks > 20 && level == 0 && apart < 1.5, "then as the volume in memory is");
    }
    vt_set_text(s.engine, cloud, property("volumeRender.precision"), "full");

    /* Far away, the coarser bricks do. */
    draw(&s, other, "braid-near");
    vt_set_vec3(s.engine, s.camera, property("node.position"), (vt_vec3){1050, 35, 1500});
    draw(&s, other, "braid-far-parts");
    vt_get_int(s.engine, cloud, property("volumeRender.brickLevel"), &level);
    vtv_entity_set_volume(s.engine, cloud, whole);
    draw(&s, full, "braid-far");
    apart = difference(full, other, &most);
    printf("  from afar: level %d, differs by %.2f on average\n", (int)level, apart);
    check(level > 0 && apart < 6.0, "from afar, coarser bricks");

    /* Little room on the GPU and none in main memory, along the whole length and back. */
    vtv_entity_set_volume(s.engine, cloud, parts);
    vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 6.0f);
    vt_set_float(s.engine, cloud, property("volumeRender.brickMemory"), 0.0f);
    for (i = 0; i <= 120; ++i) {
        const float x = 100.0f + 1900.0f * (i <= 60 ? (float)i / 60.0f : (float)(120 - i) / 60.0f);
        vt_set_vec3(s.engine, s.camera, property("node.position"), (vt_vec3){x, 35, 90});
        vt_frame(s.engine, 1.0f / 60.0f, &quit);
    }
    draw(&s, other, "braid-small");
    vtv_entity_set_volume(s.engine, cloud, whole);
    vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 2048.0f);
    draw(&s, full, "braid-whole");
    vtv_entity_set_volume(s.engine, cloud, parts);
    vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 6.0f);
    draw(&s, first, "braid-small-again");
    vt_get_float(s.engine, cloud, property("volumeRender.textureMemory"), &memory);
    vt_get_int(s.engine, cloud, property("volumeRender.brickCount"), &bricks);
    apart = difference(full, other, &most);
    printf("  after a flight, in %.1f MiB: %d bricks, differs by %.2f on average\n", memory, (int)bricks, apart);
    check(memory <= 6.0f && apart < 6.0 && difference(first, other, &most) < 0.5, "a flight within a small budget ends where it began");

    /* Let go of while its bricks are read. */
    vt_set_float(s.engine, cloud, property("volumeRender.textureBudget"), 512.0f);
    vt_frame(s.engine, 1.0f / 60.0f, &quit);
    check(vtv_netcdf_release(s.engine, file) == VT_OK && vtv_volume_release(s.engine, parts) == VT_OK, "the file and the volume released");
    vt_entity_destroy(s.engine, cloud);
    vt_frame(s.engine, 1.0f / 60.0f, &quit);
    vt_engine_destroy(s.engine);
    remove(path);
    free(full);
    free(other);
    free(first);
}
#endif

int main(void)
{
    vtv_register_types();
#ifdef VTV_TEST_NETCDF
    slicesFromFile();
    fromFile();
    fromCurvedFile();
    blendedSteps();
#endif
    formatsAndBricks();
    slices();
    lights();
    lamps();
    casting();
    printf("viz-capi-volume-gpu: %d passed, %d failed\n", checks - failures, failures);
    return failures == 0 ? 0 : 1;
}
