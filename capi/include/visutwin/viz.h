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
 * What this API adds is what the property table cannot carry: the data (volumes, vector fields
 * and series of them) and seeds placed by hand. A volume is a 3D grid
 * of float samples uploaded from an array, named by a vtv_volume id that is unique in the
 * process and never reused. It lives until vtv_volume_release and, after that, for as long as
 * an isosurface still extracts from it; destroying the engine frees them all. (0.6) A volume
 * or a field can say what it measures and in which unit (vtv_data_set_quantity).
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
#define VTV_API_VERSION_MINOR 9

/** The library's API version: (major << 16) | minor, as vt_api_version. */
VTV_API uint32_t vtv_api_version(void);

/** Registers viz's component types with the shared property table: "isosurface",
 *  "volumeRender" (direct volume rendering), (0.4) "streamlines", (0.5) "pathlines" and
 *  "streamSurface", (0.6) "colorLegend", (0.7) "volumeAxes", (0.8) "hyperstreamlines" and (0.9) "slice", "glyphs" and
 *  "unstructuredGrid". Call it once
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
 *  points with point scalars (.vtk), VTK XML image data with point scalars (.vti: the file's
 *  active scalar array, zlib-compressed or not; its UNITS_LABEL is the volume's unit), PVM
 *  (.pvm, DDS-compressed or not), or an Inviwo
 *  header beside its raw file (.dat; its ValueName and ValueUnit are the volume's quantity and
 *  unit, and its samples are scaled to the header's ValueRange). Non-finite samples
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
 *  its isosurface, its volumeRender, (0.9) its slice, or several of them; 0 for none.
 *  VT_ERROR_NO_TARGET when it has none of them. */
VTV_API vt_status vtv_entity_set_volume(vt_engine* engine, vt_entity entity, vtv_volume volume);

/* ---- Vector fields and streamlines (0.4) -------------------------------------------------- */

/* A vector field is a 3D grid of (x, y, z) vectors, named by an id unique in the process among
 * volumes and fields alike; it lives as a volume does: until vtv_vector_field_release and, after
 * that, for as long as a streamlines component still traces through it. */
typedef uint64_t vtv_vector_field;

typedef struct vtv_vector_field_desc
{
    uint32_t size;          /* sizeof(vtv_vector_field_desc) */
    int32_t dims[3];        /* samples along x, y and z; each at least 1 */
    const float* data;      /* 3 * dims[0] * dims[1] * dims[2] floats: each sample's x, y and z
                               together, the samples x fastest, then y, then z: a Julia array of
                               size (3, nx, ny, nz) as it is, a C array indexed [z][y][x][3].
                               A component that is not a finite number stops a line there. */
    size_t count;           /* how many floats `data` holds: 3 times the product of dims */
    vt_vec3 domain_min;     /* the world box from the first sample to the last, as for a volume */
    vt_vec3 domain_max;
} vtv_vector_field_desc;

/** A vector field from an array (copied during the call). */
VTV_API vt_status vtv_vector_field_create(vt_engine* engine, const vtv_vector_field_desc* desc,
    vtv_vector_field* out);

/** Replaces a field's vectors, and its dims and box if they changed: every streamlines
 *  component tracing through it retraces at its next update. */
VTV_API vt_status vtv_vector_field_update(vt_engine* engine, vtv_vector_field field,
    const vtv_vector_field_desc* desc);

/** Gives up the caller's reference; streamlines still tracing through it keep it alive. */
VTV_API vt_status vtv_vector_field_release(vt_engine* engine, vtv_vector_field field);

/** The field an entity's streamlines (vt_component_add(..., "streamlines")) trace through; 0 for
 *  none, which draws nothing. VT_ERROR_NO_TARGET when the entity has no streamlines. Seeding,
 *  tracing and look are its properties ("streamlines.seedCount", "streamlines.radius", ...). */
VTV_API vt_status vtv_streamlines_set_field(vt_engine* engine, vt_entity entity, vtv_vector_field field);

/** Seeds for an entity's streamlines, in the field's own coordinates (copied), used instead of the
 *  seed box; a count of 0 goes back to the box. */
VTV_API vt_status vtv_streamlines_set_seeds(vt_engine* engine, vt_entity entity, const vt_vec3* seeds,
    size_t count);

/* ---- Pathlines, stream surfaces and seeds (0.5) -------------------------------------------- */

/** The field every viz component of the entity that draws one uses: its streamlines, its
 *  streamSurface, (0.9) its glyphs, or several of them; 0 for none. VT_ERROR_NO_TARGET when it
 *  has none of them. */
VTV_API vt_status vtv_entity_set_vector_field(vt_engine* engine, vt_entity entity, vtv_vector_field field);

/** The series of fields an entity's pathlines (vt_component_add(..., "pathlines")) trace
 *  through: `count` fields (uploaded with vtv_vector_field_create, all over the same box) and the
 *  time each holds, strictly increasing. Between two the field is interpolated linearly in time;
 *  a line ends where the series does. A count of 0 clears it. VT_ERROR_NO_TARGET when the entity
 *  has no pathlines. */
VTV_API vt_status vtv_pathlines_set_fields(vt_engine* engine, vt_entity entity, const vtv_vector_field* fields,
    const float* times, size_t count);

typedef enum vtv_seed_space
{
    VTV_SEEDS_FIELD = 0,    /* the field's own coordinates (the entity's local space) */
    VTV_SEEDS_WORLD = 1     /* world coordinates, as vt_pick reports a point: carried into the
                               entity's space through its current transform */
} vtv_seed_space;

/** Seeds for every seeded viz component of the entity (copied): its streamlines and pathlines
 *  start a line at each point, its streamSurface sweeps the polyline through them (two at
 *  least). They replace the components' own seeding (the seed box, the seed line) until a call
 *  with a count of 0. VT_ERROR_NO_TARGET when the entity has none of the three. */
VTV_API vt_status vtv_entity_set_seeds(vt_engine* engine, vt_entity entity, const vt_vec3* seeds, size_t count,
    vtv_seed_space space);

/* ---- Quantities and units (0.6) ------------------------------------------------------------ */

/* What a volume's samples or a field's vectors measure ("temperature", "velocity") and the unit
 * they are in ("K", "m/s"). Both are text the library carries and never interprets; either may
 * be empty. A volume read from a file has what the file says: a NRRD's `content` and
 * `sample units`, a VTK file's scalars name (and no unit). They stay with the volume or field
 * through vtv_volume_update and vtv_vector_field_update. */

/** Names what a volume or a vector field (`data`: a vtv_volume or a vtv_vector_field) measures,
 *  and its unit (both copied). NULL leaves that one as it is; "" clears it.
 *  VT_ERROR_NOT_FOUND when the engine has no such volume or field. */
VTV_API vt_status vtv_data_set_quantity(vt_engine* engine, uint64_t data, const char* quantity, const char* unit);

/** What a volume or a vector field measures, written into the caller's buffer as the canvas
 *  library writes a string: *length is its length (without the terminator), a NULL buffer only
 *  reports it, and VT_ERROR_BUFFER_TOO_SMALL says it was cut short. "" when it has none. */
VTV_API vt_status vtv_data_get_quantity(vt_engine* engine, uint64_t data, char* buffer, size_t capacity,
    size_t* length);

/** The unit of a volume's samples or a vector field's vectors, as vtv_data_get_quantity. */
VTV_API vt_status vtv_data_get_unit(vt_engine* engine, uint64_t data, char* buffer, size_t capacity,
    size_t* length);

/* ---- Lines coloured by a volume (0.6) ------------------------------------------------------- */

/** The scalar volume an entity's traced lines (its streamlines, its pathlines, or both) are
 *  coloured by when their colorBy is "volume" ("streamlines.colorBy"): its value at each point of
 *  a line, through the transfer function, over the value window: the range the lines meet
 *  ("streamlines.lineValueMin" / "lineValueMax") unless "streamlines.valueMin" / "valueMax" set
 *  one that holds from one time step to the next. The volume is sampled where the lines are, so
 *  its box is in the vector field's coordinates. 0 for none, which draws the solid colour. The
 *  lines keep the volume alive after vtv_volume_release. VT_ERROR_NO_TARGET when the entity has
 *  neither. */
VTV_API vt_status vtv_entity_set_color_volume(vt_engine* engine, vt_entity entity, vtv_volume volume);

/* ---- Colour legends (0.6) -------------------------------------------------------------------- */

/* A colour legend needs no call of its own: it is the component "colorLegend" on an entity of its
 * own, pointed at the entity whose colours it explains, and everything about it is a property:
 *
 *     vt_entity_create(engine, 0, "Legend", &legend);
 *     vt_component_add(engine, legend, "colorLegend");
 *     vt_set_entity(engine, legend, source, cloud);        (vt_property_find("colorLegend.source"))
 *     vt_set_string(engine, legend, fontFile, "fonts/roboto-regular.json");
 *
 * Its title is the quantity and unit of what the source shows (vtv_data_set_quantity). The font
 * file is in the canvas library's JSON font format; neither library installs one, and without it
 * the legend is its bar and ticks alone. */

/* ---- Axes on a box of data (0.7) ------------------------------------------------------------- */

/* Ticked axes along the edges of a volume's or a field's box are the component "volumeAxes" on an
 * entity of its own, pointed at the entity that shows the data; everything about it is a property:
 *
 *     vt_entity_create(engine, 0, "Axes", &axes);
 *     vt_component_add(engine, axes, "volumeAxes");
 *     vt_set_entity(engine, axes, source, cloud);          (vt_property_find("volumeAxes.source"))
 *     vt_set_string(engine, axes, fontFile, "fonts/roboto-regular.json");
 *
 * The ticks are in the data's own coordinates. An axis is titled with its name and unit, which a
 * volume or a vector field carries (vtv_data_set_axis; a .dat header's AxisNames and AxisUnits),
 * else x, y or z. The labels need the font file and a camera to be placed for (the first enabled
 * one, or the property camera); without them the lines are drawn alone. */

/** Names an axis of a volume's or a vector field's box (0, 1, 2 for x, y, z) and the unit of
 *  distance along it (both copied). NULL leaves that one as it is; "" clears it. They stay with
 *  the data when its samples are replaced, and a field's go to the volumes made from it
 *  (vtv_vector_field_speed, vtv_vector_field_lic). */
VTV_API vt_status vtv_data_set_axis(vt_engine* engine, uint64_t data, int axis, const char* name, const char* unit);

/** The name of an axis of a volume's or a vector field's box, as vtv_data_get_quantity writes a
 *  string. */
VTV_API vt_status vtv_data_get_axis_name(vt_engine* engine, uint64_t data, int axis, char* buffer, size_t capacity,
                                         size_t* length);

/** The unit along an axis of a volume's or a vector field's box. */
VTV_API vt_status vtv_data_get_axis_unit(vt_engine* engine, uint64_t data, int axis, char* buffer, size_t capacity,
                                         size_t* length);

/* ---- Selections (0.6) ------------------------------------------------------------------------ */

/* A selection says which of a set of numbered things are selected, highlighted, or filtered out.
 * Every entity given the same selection shows the same state: that is how views are linked. For
 * an entity's traced lines the numbers are the seeds' (the order of vtv_entity_set_seeds, or of
 * the seed box): filtered lines are not drawn, highlighted ones are drawn thicker
 * ("streamlines.highlightScale"), and while any line is selected the others take one muted colour
 * ("streamlines.mutedColor"). A selection lives as a volume does: until vtv_selection_release
 * and, after that, for as long as an entity still draws by it. */
typedef uint64_t vtv_selection;

typedef enum vtv_selection_kind
{
    VTV_SELECTED = 0,       /* chosen, and staying so */
    VTV_HIGHLIGHTED = 1,    /* pointed at for the moment (under the cursor) */
    VTV_FILTERED = 2        /* taken out, by any source (read only: see vtv_selection_set_filter) */
} vtv_selection_kind;

/** A selection with nothing selected, highlighted or filtered. */
VTV_API vt_status vtv_selection_create(vt_engine* engine, vtv_selection* out);

/** Gives up the caller's reference; entities drawing by it keep it alive. */
VTV_API vt_status vtv_selection_release(vt_engine* engine, vtv_selection selection);

/** Selects (VTV_SELECTED) or highlights (VTV_HIGHLIGHTED) these indices and no others (copied); a
 *  count of 0 clears that kind. VT_ERROR_INVALID_ARGUMENT for VTV_FILTERED, which is set a source
 *  at a time. */
VTV_API vt_status vtv_selection_set(vt_engine* engine, vtv_selection selection, vtv_selection_kind kind,
    const uint32_t* indices, size_t count);

/** What `source` filters out, in place of what it filtered before (copied); a count of 0
 *  withdraws its filter. `source` is any number the caller keeps for one thing that filters (a
 *  view, a slider, a query): a thing is filtered while any source filters it, so each changes its
 *  own filter without undoing the others'. */
VTV_API vt_status vtv_selection_set_filter(vt_engine* engine, vtv_selection selection, uint64_t source,
    const uint32_t* indices, size_t count);

/** The indices of one kind, in order: *count is always how many there are; up to `capacity` are
 *  written, and VT_ERROR_BUFFER_TOO_SMALL says some were left out. A NULL buffer only counts. */
VTV_API vt_status vtv_selection_get(vt_engine* engine, vtv_selection selection, vtv_selection_kind kind,
    uint32_t* buffer, size_t capacity, size_t* count);

/** The selection an entity's traced lines (its streamlines, its pathlines, or both) are drawn by;
 *  0 for none. VT_ERROR_NO_TARGET when the entity has neither. */
VTV_API vt_status vtv_entity_set_selection(vt_engine* engine, vt_entity entity, vtv_selection selection);

/** Which of an entity's traced lines passes nearest a world-space point, as vt_pick reports the
 *  point it hit: *found is 1 and *index the line's seed index, or *found 0 when the entity draws
 *  no line. From a click: vt_pick gives the entity and the point, this the line, and
 *  vtv_selection_set selects it. VT_ERROR_NO_TARGET when the entity has no streamlines or
 *  pathlines. */
VTV_API vt_status vtv_entity_line_at(vt_engine* engine, vt_entity entity, vt_vec3 point, int32_t* found,
    uint32_t* index);

/* ---- Why lines end (0.6) --------------------------------------------------------------------- */

/* Each way a line was traced from its seed ends for a reason. How many ends ended for each is a
 * property of the lines ("streamlines.endsLeftDomain", "endsStepLimit", "endsSlowSample",
 * "endsStalled", "endsClosed", "endsTimeLimit"); which lines they are is asked here, to be handed
 * to a selection: the lines that left the box filtered out, those that stalled picked out. */
typedef enum vtv_line_end
{
    VTV_LINE_END_STEP_LIMIT = 1,    /* every step allowed was taken; the line could have gone on */
    VTV_LINE_END_LEFT_DOMAIN = 2,   /* the next point was outside the field's box */
    VTV_LINE_END_SLOW_SAMPLE = 3,   /* the field there vanishes, or holds no data */
    VTV_LINE_END_STALLED = 4,       /* the steps stopped advancing (near a stagnation point) */
    VTV_LINE_END_CLOSED = 5,        /* the line came back to its seed and was closed there */
    VTV_LINE_END_TIME_LIMIT = 6     /* a pathline used up the time it may span */
} vtv_line_end;

/** The seed indices of an entity's traced lines (its streamlines and its pathlines) that have an
 *  end which ended for `reason`, in order, as vtv_selection_get writes indices: *count is always
 *  how many there are, up to `capacity` are written, VT_ERROR_BUFFER_TOO_SMALL says some were left
 *  out, and a NULL buffer only counts. VT_ERROR_NO_TARGET when the entity has neither. */
VTV_API vt_status vtv_entity_lines_ending(vt_engine* engine, vt_entity entity, vtv_line_end reason,
    uint32_t* buffer, size_t capacity, size_t* count);

/* ---- Transfer functions given by hand (0.6) ------------------------------------------------- */

/* One stop of a transfer function: the colour, and the alpha, at a position. Between two stops
 * both are linear; before the first and after the last they hold. The colours are taken as the
 * presets' are. */
typedef struct vtv_color_stop
{
    float position;     /* a fraction of the value window, or a data value (vtv_stop_space) */
    vt_color color;     /* a: the opacity there when "volumeRender.opacityFrom" is "transferFunction" */
} vtv_color_stop;

typedef enum vtv_stop_space
{
    VTV_STOPS_WINDOW = 0,   /* positions are fractions (0 to 1) of the value window */
    VTV_STOPS_VALUES = 1    /* positions are data values: the window becomes the stops' own span,
                               so a colour stays on its value whatever volume is shown */
} vtv_stop_space;

/** A transfer function for an entity's volumeRender, used in place of its preset (copied; in any
 *  order). A count of 0, or setting "volumeRender.transferFunction", goes back to the preset.
 *  VT_ERROR_NO_TARGET when the entity has no volumeRender; VT_ERROR_INVALID_ARGUMENT for a
 *  position or a colour that is not a finite number. */
VTV_API vt_status vtv_volume_render_set_transfer_function(vt_engine* engine, vt_entity entity,
    const vtv_color_stop* stops, size_t count, vtv_stop_space space);

/* One stop of an opacity function: the opacity (0 to 1) at a position. Between two stops it is
 * linear; before the first and after the last it holds. */
typedef struct vtv_opacity_stop
{
    float position;
    float opacity;
} vtv_opacity_stop;

/** An opacity function for an entity's volumeRender, apart from its colours (copied; in any
 *  order): the opacity, times "volumeRender.density", at each position, which is a fraction of the
 *  value window or a data value (VTV_STOPS_VALUES; the window stays as it is). Sets
 *  "volumeRender.opacityFrom" to "function"; a count of 0 takes the function away and sets it back
 *  to "ramp". VT_ERROR_NO_TARGET when the entity has no volumeRender; VT_ERROR_INVALID_ARGUMENT for
 *  a stop that is not finite numbers. */
VTV_API vt_status vtv_volume_render_set_opacity_function(vt_engine* engine, vt_entity entity,
    const vtv_opacity_stop* stops, size_t count, vtv_stop_space space);

/** The function "volumeRender.gradientOpacity" scales a sample's opacity by, in place of the ramp
 *  between "volumeRender.gradientLow" and "volumeRender.gradientHigh": the factor (0 to 1) at each
 *  gradient magnitude, given as a fraction of "volumeRender.gradientMax", or as a magnitude itself
 *  (VTV_STOPS_VALUES: the volume's values for each unit of distance in the entity's space). A count
 *  of 0 goes back to the ramp. Errors as vtv_volume_render_set_opacity_function. */
VTV_API vt_status vtv_volume_render_set_gradient_opacity_function(vt_engine* engine, vt_entity entity,
    const vtv_opacity_stop* stops, size_t count, vtv_stop_space space);

/* ---- Tensor fields and hyperstreamlines (0.8) ----------------------------------------------- */

/* A tensor field is a 3D grid of symmetric 3 x 3 tensors (a stress, a strain, a diffusion tensor),
 * named by an id unique in the process among volumes and fields alike; it lives as a volume does:
 * until vtv_tensor_field_release and, after that, for as long as a hyperstreamlines component
 * still traces through it. */
typedef uint64_t vtv_tensor_field;

typedef struct vtv_tensor_field_desc
{
    uint32_t size;          /* sizeof(vtv_tensor_field_desc) */
    int32_t dims[3];        /* samples along x, y and z; each at least 2 */
    const float* data;      /* 6 * dims[0] * dims[1] * dims[2] floats: each sample's xx, yy, zz, xy,
                               xz and yz together, the samples x fastest, then y, then z: a Julia
                               array of size (6, nx, ny, nz) as it is */
    size_t count;           /* how many floats `data` holds: 6 times the product of dims */
    vt_vec3 domain_min;     /* the world box from the first sample to the last, as for a volume */
    vt_vec3 domain_max;
} vtv_tensor_field_desc;

/** A tensor field from an array (copied during the call). VT_ERROR_INVALID_ARGUMENT for a
 *  component that is not a finite number. */
VTV_API vt_status vtv_tensor_field_create(vt_engine* engine, const vtv_tensor_field_desc* desc,
    vtv_tensor_field* out);

/** Gives up the caller's reference; hyperstreamlines still tracing through it keep it alive. */
VTV_API vt_status vtv_tensor_field_release(vt_engine* engine, vtv_tensor_field field);

/** The field an entity's hyperstreamlines (vt_component_add(..., "hyperstreamlines")) follow; 0 for
 *  none, which draws nothing. VT_ERROR_NO_TARGET when the entity has no hyperstreamlines. Which
 *  eigenvector they follow, seeding and look are its properties ("hyperstreamlines.along",
 *  "hyperstreamlines.seedCount", "hyperstreamlines.radius", ...). */
VTV_API vt_status vtv_hyperstreamlines_set_field(vt_engine* engine, vt_entity entity, vtv_tensor_field field);

/** Seeds for an entity's hyperstreamlines, in the field's own coordinates (copied), used instead
 *  of the seed box; a count of 0 goes back to the box. */
VTV_API vt_status vtv_hyperstreamlines_set_seeds(vt_engine* engine, vt_entity entity, const vt_vec3* seeds,
    size_t count);

/* ---- Slices, glyphs and unstructured grids (0.9) --------------------------------------------- */

/* Three more components, each added by name and edited through its properties:
 *
 *   "slice"             a plane through a volume (vtv_entity_set_volume), coloured by its value,
 *                       with contour lines: "slice.position", "slice.normal", "slice.contours", ...
 *   "glyphs"            arrows of a vector field (vtv_entity_set_vector_field) or ellipsoids of a
 *                       tensor field (vtv_entity_set_tensor_field): "glyphs.stride", "glyphs.scale"
 *   "unstructuredGrid"  an unstructured scalar field (vtv_entity_set_unstructured_grid): its
 *                       surface or an isosurface, after a threshold and a clip:
 *                       "unstructuredGrid.show", ".threshold", ".clip", ".clipNormal", ... */

/** The tensor field every viz component of the entity that draws one uses: its hyperstreamlines,
 *  its glyphs, or both; 0 for none. VT_ERROR_NO_TARGET when it has neither. Glyphs draw the field
 *  given last, a tensor field or a vector field. */
VTV_API vt_status vtv_entity_set_tensor_field(vt_engine* engine, vt_entity entity, vtv_tensor_field field);

/* An unstructured grid is points, a value at each, and cells over them: tetrahedra, pyramids,
 * wedges and hexahedra, their points in VTK's order. Named by an id unique in the process among
 * volumes and fields alike; it lives as a volume does: until vtv_unstructured_grid_release and,
 * after that, for as long as an unstructuredGrid component still draws it. */
typedef uint64_t vtv_unstructured_grid;

typedef struct vtv_unstructured_grid_desc
{
    uint32_t size;              /* sizeof(vtv_unstructured_grid_desc) */
    size_t point_count;
    const float* positions;     /* 3 * point_count floats: each point's x, y and z together */
    const float* values;        /* point_count floats: the field at each point */
    size_t cell_count;
    const uint8_t* cell_types;  /* cell_count of VTK's cell numbers: 10 tetrahedron (4 points),
                                   12 hexahedron (8), 13 wedge (6), 14 pyramid (5) */
    const uint32_t* connectivity;   /* the cells' points one cell after another, as indices
                                       (from 0) into the points */
    size_t connectivity_count;  /* how many indices `connectivity` holds: the cells' point counts
                                   added up */
} vtv_unstructured_grid_desc;

/** An unstructured grid from arrays (copied during the call). VT_ERROR_INVALID_ARGUMENT for a
 *  position or value that is not a finite number, a cell type that is none of the four, a
 *  connectivity that is not the cells' point counts added up, or an index past the points. */
VTV_API vt_status vtv_unstructured_grid_create(vt_engine* engine, const vtv_unstructured_grid_desc* desc,
    vtv_unstructured_grid* out);

/** An unstructured grid read from a file, by its extension: legacy VTK (.vtk, an
 *  UNSTRUCTURED_GRID) or VTK XML (.vtu), with its point scalars. VT_ERROR_NOT_FOUND when there is
 *  no such file; VT_ERROR_INVALID_ARGUMENT for another extension, a file that cannot be read (the
 *  reason is vt_last_error) or one that holds no unstructured grid with point scalars. */
VTV_API vt_status vtv_unstructured_grid_load(vt_engine* engine, const char* path, vtv_unstructured_grid* out);

typedef struct vtv_unstructured_grid_info
{
    uint32_t size;          /* sizeof(vtv_unstructured_grid_info), set by the caller */
    uint64_t point_count;
    uint64_t cell_count;
    vt_vec3 domain_min;     /* the box about its points */
    vt_vec3 domain_max;
    float value_min;        /* the field's smallest and largest value */
    float value_max;
} vtv_unstructured_grid_info;

/** A grid's size, box and value range. */
VTV_API vt_status vtv_unstructured_grid_get_info(vt_engine* engine, vtv_unstructured_grid grid,
    vtv_unstructured_grid_info* out);

/** Gives up the caller's reference; a component still drawing the grid keeps it alive. */
VTV_API vt_status vtv_unstructured_grid_release(vt_engine* engine, vtv_unstructured_grid grid);

/** The grid an entity's unstructuredGrid component draws; 0 for none, which draws nothing.
 *  VT_ERROR_NO_TARGET when the entity has no unstructuredGrid. */
VTV_API vt_status vtv_entity_set_unstructured_grid(vt_engine* engine, vt_entity entity, vtv_unstructured_grid grid);

/* ---- Several volumes in one march (0.7) ----------------------------------------------------- */

/* A volumeRender can mix further volumes into its march: channels 1 to VTV_MAX_CHANNELS, each a
 * volume over the first volume's box (whatever its own box says, and with any sample count),
 * drawn through a transfer function, window and opacity of its own. Where several volumes put
 * something, their opacities add and the colour is theirs weighted by opacity. With
 * "volumeRender.lighting" each is shaded by its own gradient, and each channel can draw an
 * isosurface of its own (its look). Missing samples stay the first volume's;
 * "volumeRender.mode" maximum draws it alone. "volumeRender.channelCount" says how many are mixed in now, and a legend explains one
 * with "colorLegend.channel". */
#define VTV_MAX_CHANNELS 3

/** The volume of a channel (1 to VTV_MAX_CHANNELS) of an entity's volumeRender; 0 takes the
 *  channel away. VT_ERROR_NO_TARGET when the entity has no volumeRender, VT_ERROR_INVALID_ARGUMENT
 *  for a channel out of range, VT_ERROR_NOT_FOUND for no such volume. */
VTV_API vt_status vtv_volume_render_set_channel(vt_engine* engine, vt_entity entity, int channel, vtv_volume volume);

/* How a channel is drawn; each field is the volumeRender property of the same name, for the
 * channel. */
typedef struct vtv_channel_look
{
    uint32_t size;                  /* sizeof(vtv_channel_look) */
    int32_t enabled;                /* 0: not drawn, its volume kept */
    const char* transfer_function;  /* a preset's name ("viridis"); NULL when setting leaves it as it is */
    int32_t opacity_from;           /* 0: a ramp over the window above threshold; 1: the transfer function's alpha */
    float density;
    float threshold;
    int32_t auto_window;            /* the window is the channel volume's range; 0: window_min to window_max */
    float window_min;
    float window_max;
    int32_t isosurface;             /* an isosurface of the channel's own, drawn inside the march */
    float isovalue;                 /* where: a data value of the channel's volume */
    vt_color iso_color;             /* its colour; a: its opacity */
} vtv_channel_look;

/** A channel's look now (set `size` first). The preset's name stays valid for the process's life. */
VTV_API vt_status vtv_volume_render_get_channel_look(vt_engine* engine, vt_entity entity, int channel, vtv_channel_look* out);

/** Sets a channel's look, with or without a volume in it. VT_ERROR_INVALID_ARGUMENT for an unknown
 *  preset, or a number that is not finite. */
VTV_API vt_status vtv_volume_render_set_channel_look(vt_engine* engine, vt_entity entity, int channel,
    const vtv_channel_look* look);

/** A channel's transfer function given by hand, as vtv_volume_render_set_transfer_function; a
 *  count of 0, or naming a different preset in its look, goes back to the preset. */
VTV_API vt_status vtv_volume_render_set_channel_transfer_function(vt_engine* engine, vt_entity entity, int channel,
    const vtv_color_stop* stops, size_t count, vtv_stop_space space);

/* ---- Line integral convolution through a volume (0.7) ---------------------------------------- */

/* The direction of a vector field everywhere at once: noise smeared along the field's lines, a
 * volume that is alike along the flow and unlike across it. Rendered as the detail of the field's
 * speed, it gives streaks along the flow in the speed's colours:
 *
 *     vtv_vector_field_speed(engine, field, &speed);                 what to colour by
 *     vtv_vector_field_lic(engine, field, NULL, &streaks);           the streaks
 *     vtv_entity_set_volume(engine, entity, speed);           (an entity with a volumeRender)
 *     vtv_volume_render_set_detail(engine, entity, streaks);
 *
 * Both volumes are over the field's box and are the caller's to release. */
typedef struct vtv_lic_desc
{
    uint32_t size;      /* sizeof(vtv_lic_desc) */
    int32_t dims[3];    /* samples of the result on each axis; 0 for as many as the field has */
    int32_t steps;      /* steps followed each way from a sample: the streaks' length; 0 for 24 */
    float step_size;    /* a step's length, in the result's smallest sample spacing; 0 for 0.6 */
    uint32_t seed;      /* another seed gives other streaks along the same lines */
    float contrast;     /* standard deviations either side of the mean that fill 0 to 1; 0 for 2 */
} vtv_lic_desc;

/** The line integral convolution of a vector field, as a new volume of values 0 to 1. NULL for
 *  the desc takes every default. It is computed here, on all cores: a second or so for a hundred
 *  samples a side. VT_ERROR_NOT_FOUND for no such field; VT_ERROR_INVALID_ARGUMENT for a
 *  dimension of 1, or sizes that are not finite or are negative. */
VTV_API vt_status vtv_vector_field_lic(vt_engine* engine, vtv_vector_field field, const vtv_lic_desc* desc, vtv_volume* out);

/** The speed of a vector field at each of its samples, as a new volume: quantity "speed", the
 *  field's unit, a vector that is no number a missing sample. */
VTV_API vt_status vtv_vector_field_speed(vt_engine* engine, vtv_vector_field field, vtv_volume* out);

/** The detail volume of an entity's volumeRender: every composited sample is scaled by it, across
 *  its own value range, as far as "volumeRender.detailStrength" (colour) and
 *  "volumeRender.detailOpacity" say; 0 for none. It is drawn over the first volume's box. */
VTV_API vt_status vtv_volume_render_set_detail(vt_engine* engine, vt_entity entity, vtv_volume volume);

#ifdef __cplusplus
}
#endif

#endif /* VISUTWIN_VIZ_H */
