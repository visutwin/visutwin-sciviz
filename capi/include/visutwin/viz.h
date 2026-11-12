/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2025-2026 Arnis Lektauers
 *
 * Created by Arnis Lektauers on 10.11.2026
 *
 * The VisuTwin Viz C API: scientific visualization over the VisuTwin Canvas C API
 * (<visutwin/visutwin.h>), for C and any language that calls C. C99, no C++ across the boundary.
 *
 * It extends that API and follows its conventions: every function returns a vt_status, and a
 * failure is described by the canvas library's vt_last_error; structs begin with their `size`;
 * arrays handed in are copied during the call; an engine is driven from the thread that created
 * it.
 *
 * Both libraries run over the same SHARED canvas engine, so they share one property table: once
 * vtv_register_types has run, viz's component types are added, listed, described and edited with
 * the canvas calls, by name, like the engine's own:
 *
 *     vtv_register_types();
 *     vt_component_add(engine, entity, "isosurface");
 *     vtv_isosurface_set_volume(engine, entity, volume);
 *     vt_set_float(engine, entity, isovalueProperty, 0.4f);   (from vt_property_find("isosurface.isovalue"))
 *
 * What this API adds is what the property table cannot carry: the data. A volume is a 3D grid
 * of float samples uploaded from an array, named by a vtv_volume id that is unique in the
 * process and never reused. It lives until vtv_volume_release and, after that, for as long as
 * an isosurface still extracts from it; destroying the engine frees them all.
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
#define VTV_API_VERSION_MINOR 3

/** The library's API version: (major << 16) | minor, as vt_api_version. */
VTV_API uint32_t vtv_api_version(void);

/** Registers viz's component types with the shared property table: "isosurface" and
 *  "volumeRender" (direct volume rendering). Call it once
 *  before giving an entity one; later calls do nothing. May be called from any thread. */
VTV_API vt_status vtv_register_types(void);

/* ---- Volumes ---------------------------------------------------------------------------- */

typedef uint64_t vtv_volume;

typedef struct vtv_volume_desc
{
    uint32_t size;          /* sizeof(vtv_volume_desc) */
    int32_t dims[3];        /* samples along x, y and z; each at least 1 */
    const float* data;      /* dims[0] * dims[1] * dims[2] samples, x fastest, then y, then z: a
                               Julia or Fortran array as it is, a C array indexed [z][y][x] */
    size_t count;           /* how many samples `data` holds: the product of dims */
    vt_vec3 domain_min;     /* the world box from the first sample to the last, in the entity's
                               own space; both (0, 0, 0) for the unit box (0, 0, 0)-(1, 1, 1) */
    vt_vec3 domain_max;
} vtv_volume_desc;

/** A volume from an array (copied during the call). */
VTV_API vt_status vtv_volume_create(vt_engine* engine, const vtv_volume_desc* desc, vtv_volume* out);

/** Replaces a volume's samples, and its dims and box if they changed: every isosurface
 *  extracting from it shows the new data from its next update. */
VTV_API vt_status vtv_volume_update(vt_engine* engine, vtv_volume volume, const vtv_volume_desc* desc);

/** (0.3) A volume read from a file, by its extension: NRRD (.nrrd, .nhdr), legacy VTK structured
 *  points with point scalars (.vtk), or PVM (.pvm, DDS-compressed or not). Non-finite samples
 *  (and PVM files' none) are marked missing. VT_ERROR_NOT_FOUND for a file that cannot be read,
 *  VT_ERROR_INVALID_ARGUMENT for one it cannot make sense of; vt_last_error says why. */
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

/** (0.3) A volume's dims, box and value range. */
VTV_API vt_status vtv_volume_get_info(vt_engine* engine, vtv_volume volume, vtv_volume_info* out);

/** Gives up the caller's reference; an isosurface still extracting from it keeps it alive. */
VTV_API vt_status vtv_volume_release(vt_engine* engine, vtv_volume volume);

/* ---- Isosurfaces ------------------------------------------------------------------------ */

/** The volume an entity's isosurface (vt_component_add(..., "isosurface")) extracts from; 0 for
 *  none, which draws nothing. VT_ERROR_NO_TARGET when the entity has no isosurface. */
VTV_API vt_status vtv_isosurface_set_volume(vt_engine* engine, vt_entity entity, vtv_volume volume);

/** (0.2) The volume every viz component of the entity that draws one extracts or renders from:
 *  its isosurface, its volumeRender, or both; 0 for none. VT_ERROR_NO_TARGET when it has neither. */
VTV_API vt_status vtv_entity_set_volume(vt_engine* engine, vt_entity entity, vtv_volume volume);

#ifdef __cplusplus
}
#endif

#endif /* VISUTWIN_VIZ_H */
