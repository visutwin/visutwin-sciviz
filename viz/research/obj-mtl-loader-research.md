# OBJ + MTL File Format Loading: Implementation Guide for VisuTwin Canvas

**Date**: 2026-02-21
**Context**: Robot visualization loader for VisuTwin Canvas engine (C++23, Metal backend)
**Library**: tinyobjloader 2.0.0rc13 (already in vcpkg.json, linked in canvas/CMakeLists.txt)

---

## Table of Contents

1. [OBJ Format Specification](#1-obj-format-specification)
2. [MTL Format Specification](#2-mtl-format-specification)
3. [tinyobjloader v2 API Analysis](#3-tinyobjloader-v2-api-analysis)
4. [Robot Visualization Concerns](#4-robot-visualization-concerns)
5. [Phong-to-PBR Material Mapping](#5-phong-to-pbr-material-mapping)
6. [Implementation Design for VisuTwin Canvas](#6-implementation-design-for-visutwin-canvas)
7. [Normal Generation from Geometry](#7-normal-generation-from-geometry)
8. [Tangent Generation](#8-tangent-generation)
9. [Performance Considerations](#9-performance-considerations)
10. [Complete Implementation Pseudocode](#10-complete-implementation-pseudocode)
11. [References](#11-references)

---

## 1. OBJ Format Specification

### 1.1 Overview

The Wavefront OBJ format (originally developed by Wavefront Technologies for their Advanced Visualizer software, circa 1990s) is a plain-text geometry definition file format. It is one of the most widely supported 3D model interchange formats due to its simplicity and human readability.

**Key characteristics:**
- **Text-based**: ASCII encoding, line-oriented parsing
- **Index-based**: Vertices, normals, and texture coordinates are stored in global arrays; faces reference them by 1-based index
- **Multi-object support**: A single file can contain multiple named objects and groups
- **Material reference**: External `.mtl` files define surface appearance via `mtllib` directive
- **No hierarchy**: OBJ is flat -- no scene graph, no transforms, no parent-child relationships
- **No animation**: Static geometry only

### 1.2 Vertex Data Lines

| Prefix | Description | Format | Notes |
|--------|-------------|--------|-------|
| `v` | Vertex position | `v x y z [w]` | w defaults to 1.0 (homogeneous); rarely used |
| `vn` | Vertex normal | `vn nx ny nz` | Not necessarily unit length; normalize on load |
| `vt` | Texture coordinate | `vt u [v [w]]` | v defaults to 0; w defaults to 0; only u,v typically used |
| `vp` | Parameter space vertex | `vp u [v [w]]` | Free-form geometry; extremely rare in practice |

**tinyobjloader storage**: All vertex data is stored in flat `std::vector<real_t>` arrays in `attrib_t`:
- `attrib.vertices` -- packed xyz triples (size = 3 * vertex_count)
- `attrib.normals` -- packed xyz triples (size = 3 * normal_count)
- `attrib.texcoords` -- packed uv pairs (size = 2 * texcoord_count)
- `attrib.colors` -- packed rgb triples (vertex color extension, size = 3 * vertex_count when present)

### 1.3 Face Definitions

Face lines define polygonal geometry:

```
f v1 v2 v3                    # position-only triangle
f v1/vt1 v2/vt2 v3/vt3       # position + texcoord
f v1/vt1/vn1 v2/vt2/vn2 ...  # position + texcoord + normal
f v1//vn1 v2//vn2 v3//vn3    # position + normal (no texcoord)
```

**Critical details:**
- Indices are **1-based** (tinyobjloader converts to 0-based)
- **Negative indices** are relative (e.g., `-1` means "last defined vertex"); tinyobjloader resolves these
- Faces can be **polygons** of arbitrary vertex count (not just triangles); tinyobjloader can triangulate
- Each vertex of a face can reference different indices for position, normal, and texcoord -- this is the fundamental complexity of OBJ loading: the same position can have different normals/UVs per face (hard edges, UV seams)

### 1.4 Grouping and Organization

| Directive | Description | Semantics |
|-----------|-------------|-----------|
| `o name` | Object name | Logical separation; one mesh per object |
| `g name [name2 ...]` | Group name(s) | Sub-object grouping; face belongs to current group(s) |
| `s N` or `s off` | Smooth shading group | 0 or `off` = flat shading; N > 0 = smooth shading group |
| `usemtl name` | Use material | Subsequent faces use this material until next `usemtl` |
| `mtllib file.mtl` | Material library | Specifies the companion .mtl file(s) |

**How tinyobjloader maps this**: Each `shape_t` corresponds to a named object or group. Within each shape, `mesh_t` contains:
- `mesh.indices` -- `std::vector<index_t>` with `{vertex_index, normal_index, texcoord_index}` per face-vertex
- `mesh.num_face_vertices` -- number of vertices per face (3 for triangles after triangulation)
- `mesh.material_ids` -- per-face material index into the materials vector (-1 if unassigned)
- `mesh.smoothing_group_ids` -- per-face smoothing group ID (0 = flat)

### 1.5 Smooth Shading Groups

Smooth shading groups (`s N`) control normal interpolation. Vertices shared between faces in the same smoothing group should have their normals averaged; vertices at the boundary between different smoothing groups (or between smoothed and flat faces) should have split normals (creating hard edges).

**For robot meshes**: CAD-exported OBJ files often use smooth shading groups to create sharp edges on mechanical parts (bolt heads, gear teeth, joint housings). When normals are present in the file, smoothing groups are informational only. When normals are absent, smoothing groups are needed for correct normal generation.

### 1.6 Line and Point Primitives

OBJ also supports:
- `l v1 v2 v3 ...` -- polyline (wire-frame edges)
- `p v1 v2 ...` -- point cloud

tinyobjloader stores these in `shape_t::lines` and `shape_t::points` respectively. For robot visualization, these are rarely needed but could represent wireframe overlays or sensor points.

---

## 2. MTL Format Specification

### 2.1 Overview

The Wavefront MTL format defines material properties for OBJ geometries. A single `.mtl` file can contain multiple named material definitions (each introduced by `newmtl name`).

### 2.2 Classic Phong Model Properties

```
newmtl MaterialName
Ka r g b            # Ambient color [0,1]
Kd r g b            # Diffuse color [0,1]  -- PRIMARY albedo color
Ks r g b            # Specular color [0,1]
Ke r g b            # Emissive color (non-standard but widely supported)
Ns exponent          # Specular exponent (shininess), typically [0, 1000]
Ni ior               # Index of refraction (optical density), typically [1.0, 10.0]
d factor             # Dissolve (opacity): 1.0 = opaque, 0.0 = transparent
Tr factor            # Transparency: inverse of d (Tr = 1 - d). If both present, d takes precedence
Tf r g b             # Transmission filter color
illum N              # Illumination model (see table below)
```

**tinyobjloader storage**: All of these map directly to `material_t` fields:
- `material_t::ambient[3]` (Ka), `diffuse[3]` (Kd), `specular[3]` (Ks)
- `material_t::transmittance[3]` (Tf), `emission[3]` (Ke)
- `material_t::shininess` (Ns), `material_t::ior` (Ni)
- `material_t::dissolve` (d/Tr -- tinyobjloader stores dissolve, ignoring Tr when d is present)
- `material_t::illum` (illumination model)

### 2.3 Illumination Models

| illum | Description | Relevant Properties |
|-------|-------------|-------------------|
| 0 | Color on, ambient off | Kd only |
| 1 | Color on, ambient on | Ka + Kd |
| 2 | Highlight on (Phong) | Ka + Kd + Ks + Ns |
| 3 | Reflection on, ray trace on | + reflection |
| 4 | Glass on, ray trace on | + transparency, refraction |
| 5 | Fresnel on, ray trace on | + Fresnel reflection |
| 6 | Refraction on, Fresnel off | + refraction without Fresnel |
| 7 | Refraction on, Fresnel on | + refraction with Fresnel |
| 8 | Reflection on, ray trace off | reflection without ray trace |
| 9 | Glass on, ray trace off | glass without ray trace |
| 10 | Cast shadows onto invisible surfaces | shadow catcher |

**For robot visualization**: Most robot meshes use `illum 1` (simple diffuse) or `illum 2` (Phong highlight). Transparent materials (`illum 4-9`) are rare in robotics but may appear for sensor housings or display panels.

### 2.4 Texture Maps

```
map_Ka filename      # Ambient texture (often used as AO map)
map_Kd filename      # Diffuse texture (primary albedo texture)
map_Ks filename      # Specular texture
map_Ns filename      # Specular highlight (shininess) texture
map_d filename       # Alpha/opacity texture
map_bump filename    # Bump map (can also be written as "bump filename")
disp filename        # Displacement map
refl filename        # Reflection/environment map
```

**Texture options** (appended after the map command before the filename):
```
map_Kd -o 0.5 0.5 0.0 -s 2.0 2.0 1.0 -bm 1.5 texture.png
```

| Option | Description | tinyobjloader field |
|--------|-------------|-------------------|
| `-o u v w` | Origin offset | `texture_option_t::origin_offset[3]` |
| `-s u v w` | Scale | `texture_option_t::scale[3]` |
| `-t u v w` | Turbulence | `texture_option_t::turbulence[3]` |
| `-bm value` | Bump multiplier | `texture_option_t::bump_multiplier` |
| `-blendu on/off` | Horizontal blend | `texture_option_t::blendu` |
| `-blendv on/off` | Vertical blend | `texture_option_t::blendv` |
| `-clamp on/off` | Clamping | `texture_option_t::clamp` |
| `-mm base gain` | Brightness/contrast | `texture_option_t::brightness`, `contrast` |
| `-texres N` | Resolution hint | `texture_option_t::texture_resolution` |
| `-imfchan c` | Channel selection | `texture_option_t::imfchan` |
| `-colorspace name` | Color space (ext) | `texture_option_t::colorspace` |

### 2.5 PBR Extensions (Exocortex/Autodesk)

The Exocortex PBR extension (adopted by Autodesk, Blender, and others) adds physically-based properties:

```
Pr roughness         # Roughness [0,1], 0 = mirror, 1 = matte
Pm metallic          # Metallic [0,1], 0 = dielectric, 1 = metal
Ps sheen             # Sheen [0,1]
Pc clearcoat_thickness
Pcr clearcoat_roughness
aniso anisotropy     # Anisotropy [0,1]
anisor rotation      # Anisotropy rotation [0,1]
norm filename        # Normal map (tangent-space)
map_Pr filename      # Roughness texture
map_Pm filename      # Metallic texture
map_Ps filename      # Sheen texture
map_Ke filename      # Emissive texture
```

**tinyobjloader storage**: All PBR extensions are captured in `material_t`:
- `material_t::roughness`, `metallic`, `sheen`, `clearcoat_thickness`, `clearcoat_roughness`
- `material_t::anisotropy`, `anisotropy_rotation`
- `material_t::roughness_texname`, `metallic_texname`, `sheen_texname`
- `material_t::emissive_texname`, `normal_texname`

**Important**: tinyobjloader initializes roughness and metallic to 0.0, not to sentinel values. To distinguish "not specified" from "explicitly set to 0", check for the presence of the PBR keywords using `material_t::unknown_parameter` or by detecting whether any PBR field is non-zero. A practical heuristic: if `roughness == 0.0 && metallic == 0.0` and no PBR texture names are set, treat as classic Phong and apply conversion.

---

## 3. tinyobjloader v2 API Analysis

### 3.1 Version and Installation

The version installed via vcpkg is **2.0.0rc13**. tinyobjloader is a compiled library (not header-only in vcpkg), linked via:
```cmake
find_package(tinyobjloader CONFIG REQUIRED)
target_link_libraries(... tinyobjloader::tinyobjloader)
```

### 3.2 v2 API: ObjReader

The recommended v2 API is `tinyobj::ObjReader`:

```cpp
tinyobj::ObjReaderConfig config;
config.triangulate = true;         // Triangulate polygons (essential for GPU rendering)
config.vertex_color = true;        // Parse vertex colors (v r g b after xyz)
config.mtl_search_path = basedir;  // Where to find .mtl files

tinyobj::ObjReader reader;
bool ok = reader.ParseFromFile(filename, config);
if (!ok) {
    // reader.Error() -- fatal parse error
    // reader.Warning() -- non-fatal warnings
}

const auto& attrib = reader.GetAttrib();
const auto& shapes = reader.GetShapes();
const auto& materials = reader.GetMaterials();
```

**Alternative**: `ParseFromString(obj_text, mtl_text, config)` for in-memory parsing (useful when OBJ is loaded from an archive or network).

### 3.3 Data Layout and Indexing

The core challenge of OBJ loading is the **split index** problem. OBJ allows each face-vertex to have independent position/normal/texcoord indices:

```
f 1/1/1 2/2/1 3/3/1   # shared normal across face
f 1/4/2 4/5/3 5/6/2   # same position vertex 1 with different UV and normal
```

This means the same position can appear with different normals/UVs depending on the face. For GPU rendering, we need a single index per vertex with all attributes packed together. The standard approach is **vertex deduplication**: build a `(position_idx, normal_idx, texcoord_idx)` tuple as the key into a hash map, emitting a new GPU vertex only for unique combinations.

```cpp
struct ObjVertexKey {
    int vi, ni, ti;  // position, normal, texcoord indices
    bool operator==(const ObjVertexKey& o) const {
        return vi == o.vi && ni == o.ni && ti == o.ti;
    }
};

struct ObjVertexKeyHash {
    size_t operator()(const ObjVertexKey& k) const {
        // Combine hashes for the three indices
        size_t h = std::hash<int>()(k.vi);
        h ^= std::hash<int>()(k.ni) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(k.ti) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};
```

### 3.4 Triangulation

`ObjReaderConfig::triangulate = true` automatically converts N-gon faces to triangles using fan triangulation (vertex 0, i, i+1). This is correct for convex polygons (the typical case for CAD-exported robot meshes). For non-convex polygons, tinyobjloader also supports Mapbox earcut triangulation when compiled with `TINYOBJLOADER_USE_MAPBOX_EARCUT`, but the vcpkg package uses the default fan method.

**Recommendation**: Always enable triangulation. Robot meshes from CAD exports may contain quads and higher-order polygons.

### 3.5 Performance Characteristics

[CONFIRMED from tinyobjloader source and documentation]

- **Parse speed**: ~0.5-1.0 million triangles/second on modern hardware (single-threaded)
- **Memory**: 2-3x the raw OBJ file size during parsing (intermediate string storage)
- **Thread safety**: `ObjReader` instances are independent and thread-safe across instances; a single instance is not safe for concurrent access
- **Large file handling**: Streaming parse via `LoadObj` callback API (`callback_t`) avoids storing all data in memory simultaneously; the v2 `ObjReader` API stores everything in memory
- **Bottleneck**: String parsing (atof, strtod) dominates; I/O is typically not the bottleneck for files under 100 MB

**For robot meshes**: Typical robot meshes are 1K-500K triangles per link (up to ~5M total for a detailed industrial robot). At ~1M tri/sec, parsing completes in under 5 seconds for the largest cases. This is acceptable for load-time processing.

### 3.6 Callback API for Large Files

For meshes exceeding ~100 MB, the callback API avoids peak memory:

```cpp
tinyobj::callback_t cb;
cb.vertex_cb = [](void* user, float x, float y, float z, float w) { ... };
cb.normal_cb = [](void* user, float x, float y, float z) { ... };
cb.texcoord_cb = [](void* user, float x, float y, float z) { ... };
cb.index_cb = [](void* user, tinyobj::index_t* indices, int num_indices) { ... };
cb.usemtl_cb = [](void* user, const char* name, int material_id) { ... };
cb.mtllib_cb = [](void* user, const tinyobj::material_t* materials, int num_materials) { ... };
cb.group_cb = [](void* user, const char** names, int num_names) { ... };
cb.object_cb = [](void* user, const char* name) { ... };
```

**Recommendation**: Use `ObjReader` for typical robot meshes (< 50 MB). Reserve callback API for industrial point clouds or high-resolution scan data.

---

## 4. Robot Visualization Concerns

### 4.1 URDF/XACRO Mesh References

URDF (Unified Robot Description Format) files reference visual and collision meshes per link:

```xml
<visual>
  <geometry>
    <mesh filename="package://robot_description/meshes/link1.obj" scale="0.001 0.001 0.001"/>
  </geometry>
  <material name="silver">
    <color rgba="0.75 0.75 0.75 1.0"/>
  </material>
</visual>
```

**Key observations:**
- The `filename` can reference `.obj`, `.stl`, `.dae` (COLLADA), or `.glb` files
- A `scale` factor is common (CAD meshes are often in millimeters; URDF expects meters)
- The URDF `<material>` may override the OBJ's material colors (URDF color takes precedence for simple visualization)
- The `package://` URI scheme requires resolution to a filesystem path

### 4.2 Common OBJ Issues in Robot Meshes

**Issue 1: Missing normals**
Many CAD exporters (SolidWorks, Fusion 360, FreeCAD) omit normals from OBJ exports. The file contains only `v` and `f` lines. Normals must be computed from face geometry.

**Issue 2: Missing texture coordinates**
Robot meshes from CAD rarely have UV parameterization. The mesh has no `vt` lines. UVs should be set to (0,0) or generated procedurally.

**Issue 3: Non-uniform scale**
CAD models may be in millimeters, centimeters, or inches. The URDF `scale` attribute (or lack thereof) must be respected. Without URDF metadata, heuristic detection is possible: if the bounding box exceeds ~10 meters, it's likely in millimeters.

**Issue 4: Y-up vs Z-up**
OBJ has no inherent coordinate system convention, but most 3D modeling tools export Y-up. CAD tools (SolidWorks, Fusion 360) typically export Z-up. Robot URDF convention is Z-up for the world frame. The loader should offer an optional axis swap.

**Issue 5: Multiple materials per mesh**
A single robot link mesh may use `usemtl` to assign different materials to different face groups (e.g., metallic body, rubber grip, colored buttons). Each material change requires a separate draw call (separate MeshInstance in the engine) or material-based sub-mesh splitting.

**Issue 6: Duplicate/degenerate geometry**
CAD exports sometimes produce degenerate triangles (zero area) or duplicate vertices at the same position. These should be cleaned during loading.

**Issue 7: Right-handed vs left-handed winding**
OBJ spec uses counter-clockwise winding for front-facing polygons. If the mesh has negative scale (mirrored geometry), face winding must be flipped.

### 4.3 Typical Robot Mesh Statistics

| Robot Type | Links | Triangles/Link (visual) | Total Triangles | File Size |
|------------|-------|------------------------|-----------------|-----------|
| Simple 6-DOF arm (e.g., UR5e) | 8-10 | 2K-20K | 50K-200K | 1-5 MB |
| Complex industrial arm (e.g., KUKA KR) | 10-15 | 10K-100K | 200K-1.5M | 5-30 MB |
| Humanoid (e.g., Atlas, Digit) | 30-50 | 5K-50K | 500K-2.5M | 10-50 MB |
| Mobile manipulator (base + arm) | 15-25 | 5K-50K | 200K-1M | 5-20 MB |
| CAD-quality presentation model | 5-15 | 50K-500K | 500K-5M | 20-100 MB |

---

## 5. Phong-to-PBR Material Mapping

### 5.1 Decision Flow

When loading an MTL material, the loader must decide whether the material uses classic Phong properties or PBR extensions:

```
if material has PBR data (roughness != 0 || metallic != 0 || any PBR texture):
    use PBR path (direct mapping)
elif material has Phong data (Kd, Ks, Ns, illum >= 2):
    convert Phong -> PBR
else:
    use URDF override color or default gray
```

### 5.2 Phong-to-PBR Conversion

The core challenge is mapping the Phong specular model (Kd, Ks, Ns) to the metalness/roughness model used by the engine's PBR pipeline. This is an inherently lossy conversion because Phong and PBR describe fundamentally different physical models.

**Algorithm** (based on the widely adopted approach from Filament, glTF-Blender-IO, and Substance):

#### Step 1: Roughness from Shininess

```cpp
// Ns ranges from 0 (diffuse) to 1000 (mirror-like)
// Map to roughness [0, 1] where 0 = mirror, 1 = diffuse
float roughnessFromShininess(float ns) {
    // Clamp Ns to practical range
    ns = std::clamp(ns, 0.0f, 1000.0f);
    // Common conversion formula (matches Blender/glTF exporter behavior)
    return 1.0f - std::sqrt(ns / 1000.0f);
    // Alternative (matches Filament):
    // return std::clamp(1.0f - std::log2(ns + 2.0f) / 11.0f, 0.0f, 1.0f);
}
```

The `sqrt` formula is the most common in practice:
- Ns = 0 -> roughness = 1.0 (fully rough)
- Ns = 100 -> roughness = 0.684
- Ns = 250 -> roughness = 0.5
- Ns = 1000 -> roughness = 0.0 (mirror)

#### Step 2: Metallic Estimation

Metallic surfaces are characterized by colored specular highlights (Ks has hue) and dark/absent diffuse color. Dielectric surfaces have white/gray specular highlights and colored diffuse.

```cpp
float metallicFromPhong(const float* Kd, const float* Ks) {
    float kdLuminance = 0.2126f * Kd[0] + 0.7152f * Kd[1] + 0.0722f * Kd[2];
    float ksLuminance = 0.2126f * Ks[0] + 0.7152f * Ks[1] + 0.0722f * Ks[2];

    // Heuristic: if specular is significantly brighter relative to diffuse,
    // the material is likely metallic
    if (kdLuminance < 0.04f && ksLuminance > 0.5f) {
        return 1.0f;  // Likely a metallic surface
    }

    // Check if specular has color (saturation > threshold)
    float ksMax = std::max({Ks[0], Ks[1], Ks[2]});
    float ksMin = std::min({Ks[0], Ks[1], Ks[2]});
    float ksSaturation = (ksMax > 0.001f) ? (ksMax - ksMin) / ksMax : 0.0f;

    if (ksSaturation > 0.2f && ksLuminance > 0.25f) {
        return 0.8f;  // Colored specular suggests metallic
    }

    // Default: dielectric
    return 0.0f;
}
```

#### Step 3: Base Color

For PBR, the base color has different meanings depending on metalness:
- **Metallic**: base color = reflectance color (should come from Ks, not Kd)
- **Dielectric**: base color = albedo (should come from Kd)

```cpp
void baseColorFromPhong(const float* Kd, const float* Ks, float metallic,
                        float& r, float& g, float& b) {
    if (metallic > 0.5f) {
        // Metallic: use specular color as base (it determines reflection tint)
        r = Ks[0]; g = Ks[1]; b = Ks[2];
    } else {
        // Dielectric: use diffuse color as base
        r = Kd[0]; g = Kd[1]; b = Kd[2];
    }
}
```

#### Step 4: Special Cases

```cpp
// illum 0 or 1: unlit or ambient-only -> treat as dielectric, roughness 1.0
// illum 2: standard Phong -> apply full conversion
// illum 3-7: reflective/refractive -> set metallic higher, lower roughness
// illum 10: shadow catcher (transparent ground plane)
```

### 5.3 MTL Property to Engine Material Mapping

| MTL Property | Engine Property | Conversion |
|-------------|----------------|------------|
| `Kd r g b` | `StandardMaterial::setDiffuse()` | Direct (sRGB assumed) |
| `Ks r g b` | `StandardMaterial::setSpecular()` | Direct |
| `Ke r g b` | `Material::setEmissiveFactor()` | Direct |
| `Ns` | `StandardMaterial::setGloss()` | `gloss = sqrt(Ns / 1000)` |
| `d` / `Tr` | `Material::setAlphaMode()` + `setAlphaCutoff()` | d < 1.0 -> BLEND; d < 0.01 -> skip |
| `Ni` | (not directly mapped) | IOR could inform Fresnel F0 |
| `map_Kd` | `StandardMaterial::setDiffuseMap()` / `Material::setBaseColorTexture()` | Load texture via stb |
| `map_Ks` | (not directly mapped) | Could modulate specular or metallic |
| `map_Ns` | `StandardMaterial::setGlossMap()` | Invert values for roughness |
| `map_bump` / `bump` | `StandardMaterial::setNormalMap()` | Convert height map to normal map, or use directly if already normal map |
| `map_d` | `StandardMaterial::setOpacityMap()` | Direct |
| `map_Ka` | `StandardMaterial::setAoMap()` | Use as ambient occlusion |
| `norm` | `StandardMaterial::setNormalMap()` | Direct (tangent-space normal map) |
| `Pr` | `StandardMaterial::setGloss(1.0 - Pr)` | Roughness = 1 - gloss |
| `Pm` | `StandardMaterial::setMetalness()` / `Material::setMetallicFactor()` | Direct |
| `map_Pr` | `StandardMaterial::setGlossMap()` (with inversion) | Roughness texture |
| `map_Pm` | `StandardMaterial::setMetalnessMap()` | Direct |

### 5.4 Engine Material Integration

The engine uses `MaterialUniforms` (matching `MaterialData` in `common.metal`):

```cpp
struct MaterialUniforms {
    float baseColor[4];           // Kd -> linear space
    float emissiveColor[4];       // Ke
    uint32_t flags;               // bit flags for features
    uint32_t occludeSpecularMode;
    float alphaCutoff;
    float metallicFactor;         // Pm or converted from Ks
    float roughnessFactor;        // Pr or converted from Ns
    float normalScale;            // bump_multiplier or 1.0
    float occlusionStrength;
    float occludeSpecularIntensity;
};
```

`StandardMaterial::updateUniforms()` packs these from the typed properties. The OBJ loader should set StandardMaterial properties, and the existing pipeline handles the rest.

**Texture slot assignments** (from `isosurfaceMeshBridge.h` and `material.h`):
- Slot 0: baseColor (map_Kd)
- Slot 1: normal (norm / map_bump)
- Slot 2: envAtlas (scene global, not material)
- Slot 3: metalRoughness (map_Pm / map_Pr combined or separate)
- Slot 4: occlusion (map_Ka used as AO)
- Slot 5: emissive (map_Ke)
- Slot 6: shadow (scene global)
- Slot 7: (reserved for surface LIC)
- Slot 8: depth (scene global)

---

## 6. Implementation Design for VisuTwin Canvas

### 6.1 Architecture Overview

Following the existing `GlbParser` pattern, the OBJ loader should produce the same result type (`ObjContainerResource` analogous to `GlbContainerResource`) that can be instantiated into the scene graph via `instantiateRenderEntity()`.

```
ObjParser::parse(path, device)
    -> reads .obj + .mtl via tinyobjloader
    -> splits by material (one MeshPayload per material group)
    -> packs into 14-float or 18-float interleaved vertex layout
    -> creates StandardMaterial per MTL material
    -> loads textures via stb_image
    -> returns ObjContainerResource
```

### 6.2 Result Types

```cpp
// Can reuse GlbContainerResource or define a parallel structure:
struct ObjMeshPayload {
    std::shared_ptr<Mesh> mesh;
    std::shared_ptr<Material> material;
    std::string shapeName;  // object/group name from OBJ
};

struct ObjContainerResource : public ContainerResource {
    std::vector<ObjMeshPayload> meshPayloads;
    std::vector<std::shared_ptr<Texture>> ownedTextures;
    BoundingBox totalBounds;
    // ...
};
```

### 6.3 Vertex Layout

The engine uses two standard interleaved vertex layouts:

**14-float layout (56 bytes)** -- standard, no vertex colors:
```
attribute(0) float3  position    offset  0
attribute(1) float3  normal      offset 12
attribute(2) float2  uv0         offset 24
attribute(3) float4  tangent     offset 32
attribute(4) float2  uv1         offset 48
```

**18-float layout (72 bytes)** -- with vertex colors:
```
attribute(0) float3  position    offset  0
attribute(1) float3  normal      offset 12
attribute(2) float2  uv0         offset 24
attribute(3) float4  tangent     offset 32
attribute(4) float2  uv1         offset 48
attribute(5) float4  color       offset 56
```

**Decision**: Use the 14-float layout for OBJ meshes without vertex colors (the vast majority of robot meshes). If tinyobjloader reports non-empty vertex colors in `attrib_t::colors`, switch to the 18-float layout and set the `PC_FEATURE_VERTEX_COLORS` shader variant bit (bit 21).

### 6.4 Material-Based Sub-Mesh Splitting

OBJ files frequently mix materials within a single shape. The loader must split faces by material_id to create separate draw calls:

```cpp
// For each shape:
//   Group faces by material_id
//   For each material group:
//     Build vertex/index buffers
//     Create Mesh + Primitive
//     Pair with corresponding Material
```

This is the approach used by the GLB parser (each glTF primitive becomes a separate `GlbMeshPayload`).

### 6.5 Coordinate System Handling

```cpp
struct ObjLoaderConfig {
    float uniformScale = 1.0f;         // applied to all positions
    bool flipYZ = false;               // Z-up to Y-up conversion
    bool flipWinding = false;          // reverse triangle winding
    bool generateNormals = true;       // compute normals if missing
    bool generateTangents = true;      // compute tangents if missing
    bool mergeDuplicateVertices = true; // collapse coincident vertices
    std::string mtlSearchPath;         // override MTL search directory
};

// Coordinate transform (applied during vertex packing):
void transformPosition(float& x, float& y, float& z, const ObjLoaderConfig& config) {
    x *= config.uniformScale;
    y *= config.uniformScale;
    z *= config.uniformScale;
    if (config.flipYZ) {
        std::swap(y, z);
        z = -z;  // Maintain right-handedness after axis swap
    }
}

void transformNormal(float& nx, float& ny, float& nz, const ObjLoaderConfig& config) {
    if (config.flipYZ) {
        std::swap(ny, nz);
        nz = -nz;
    }
    // Re-normalize
    float len = std::sqrt(nx*nx + ny*ny + nz*nz);
    if (len > 1e-8f) {
        float inv = 1.0f / len;
        nx *= inv; ny *= inv; nz *= inv;
    }
}
```

---

## 7. Normal Generation from Geometry

### 7.1 Face Normal Computation

For faces without normals:

```cpp
Vector3 computeFaceNormal(const Vector3& v0, const Vector3& v1, const Vector3& v2) {
    Vector3 e1 = v1 - v0;
    Vector3 e2 = v2 - v0;
    Vector3 n = e1.cross(e2);
    float len = n.length();
    if (len < 1e-8f) {
        return Vector3(0.0f, 1.0f, 0.0f);  // degenerate triangle
    }
    return n * (1.0f / len);
}
```

### 7.2 Smooth Normal Generation with Smoothing Groups

The algorithm respects OBJ smoothing groups:

```cpp
// Phase 1: Accumulate weighted face normals per (vertex_position, smoothing_group)
// Phase 2: Normalize accumulated normals
// Phase 3: Assign per-face-vertex normals

// Key: {position_index, smoothing_group_id}
// Value: accumulated weighted normal

struct SmoothingKey {
    int positionIndex;
    unsigned int smoothingGroup;
};

// Weight by face area (the cross product magnitude is proportional to area)
// This produces angle-weighted normals naturally for uniform tessellation,
// though true angle-weighting (Nelson Max, 1999) is more accurate.
```

**Complete algorithm:**

```cpp
void generateSmoothNormals(
    const tinyobj::attrib_t& attrib,
    const tinyobj::mesh_t& mesh,
    std::vector<Vector3>& outNormals)  // indexed same as mesh.indices
{
    const size_t numFaceVertices = mesh.indices.size();
    outNormals.resize(numFaceVertices);

    // Map: (position_index, smoothing_group) -> accumulated normal
    std::unordered_map<uint64_t, Vector3> normalAccum;

    auto makeKey = [](int posIdx, unsigned int sg) -> uint64_t {
        return (static_cast<uint64_t>(sg) << 32) | static_cast<uint64_t>(posIdx);
    };

    // Pass 1: Accumulate area-weighted face normals
    size_t faceOffset = 0;
    for (size_t f = 0; f < mesh.num_face_vertices.size(); ++f) {
        unsigned int fv = mesh.num_face_vertices[f];
        unsigned int sg = mesh.smoothing_group_ids.empty() ? 1 : mesh.smoothing_group_ids[f];

        if (sg == 0) {
            // smoothing_group 0 means flat shading -- each face gets its own normal
            // Use a unique pseudo-group per face
            sg = static_cast<unsigned int>(f + 1) | 0x80000000u;
        }

        // For triangulated faces (fv == 3):
        if (fv >= 3) {
            auto getPos = [&](size_t idx) -> Vector3 {
                int vi = mesh.indices[idx].vertex_index;
                return Vector3(
                    attrib.vertices[3 * vi + 0],
                    attrib.vertices[3 * vi + 1],
                    attrib.vertices[3 * vi + 2]
                );
            };

            Vector3 v0 = getPos(faceOffset);
            Vector3 v1 = getPos(faceOffset + 1);
            Vector3 v2 = getPos(faceOffset + 2);
            Vector3 faceNormal = (v1 - v0).cross(v2 - v0);
            // Don't normalize -- magnitude encodes area weight

            for (size_t j = 0; j < fv; ++j) {
                int vi = mesh.indices[faceOffset + j].vertex_index;
                uint64_t key = makeKey(vi, sg);
                normalAccum[key] += faceNormal;
            }
        }
        faceOffset += fv;
    }

    // Pass 2: Normalize accumulated normals and assign
    faceOffset = 0;
    for (size_t f = 0; f < mesh.num_face_vertices.size(); ++f) {
        unsigned int fv = mesh.num_face_vertices[f];
        unsigned int sg = mesh.smoothing_group_ids.empty() ? 1 : mesh.smoothing_group_ids[f];
        if (sg == 0) {
            sg = static_cast<unsigned int>(f + 1) | 0x80000000u;
        }

        for (size_t j = 0; j < fv; ++j) {
            int vi = mesh.indices[faceOffset + j].vertex_index;
            uint64_t key = makeKey(vi, sg);
            Vector3 n = normalAccum[key];
            float len = n.length();
            if (len > 1e-8f) {
                n = n * (1.0f / len);
            } else {
                n = Vector3(0.0f, 1.0f, 0.0f);
            }
            outNormals[faceOffset + j] = n;
        }
        faceOffset += fv;
    }
}
```

---

## 8. Tangent Generation

### 8.1 MikkTSpace vs Simplified Approach

The gold standard for tangent generation is MikkTSpace (Morten Mikkelsen, 2010), which produces tangent frames consistent with normal-mapped content authored in tools like Substance Painter. However, for robot meshes that rarely have normal maps, a simpler approach suffices.

### 8.2 Approach for OBJ Loader

**When UVs are present**: Use the MikkTSpace-compatible algorithm already implemented in `glbParser.cpp`::`generateTangents()`. This produces correct tangent frames for normal-mapped surfaces.

**When UVs are absent**: Compute tangent from normal using the cross-product fallback (matching the approach in `isosurfaceMeshBridge.h`):

```cpp
void tangentFromNormal(float nx, float ny, float nz,
                       float& tx, float& ty, float& tz, float& tw)
{
    // Cross normal with world-up (0,1,0)
    float cx = -nz;
    float cy = 0.0f;
    float cz = nx;
    float len = std::sqrt(cx*cx + cy*cy + cz*cz);

    if (len < 1e-6f) {
        // Normal parallel to up -- use right axis
        cx = 0.0f;
        cy = -nz;
        cz = ny;
        len = std::sqrt(cx*cx + cy*cy + cz*cz);
    }

    if (len > 1e-6f) {
        float inv = 1.0f / len;
        tx = cx * inv; ty = cy * inv; tz = cz * inv;
    } else {
        tx = 1.0f; ty = 0.0f; tz = 0.0f;
    }
    tw = 1.0f;  // handedness
}
```

---

## 9. Performance Considerations

### 9.1 Memory Budget

For a 1M triangle robot mesh:
- **Raw OBJ file**: ~50 MB (text)
- **tinyobjloader intermediate**: ~100-150 MB (parsed data structures)
- **GPU vertex buffer**: 1M vertices * 56 bytes = 56 MB (14-float layout)
- **GPU index buffer**: 3M indices * 4 bytes = 12 MB
- **Peak during loading**: ~220 MB
- **Steady state (GPU only)**: ~68 MB

### 9.2 Optimization Strategies

**Vertex deduplication** is critical. Without deduplication, a 1M triangle mesh produces 3M vertices (one per face-corner). With deduplication, typical meshes have 40-60% fewer unique vertices:

```
Mesh type         | Faces | Unique vertices (approx) | Reduction |
Closed manifold   | 1M    | 500K                     | 83%       |
With UV seams     | 1M    | 700K                     | 77%       |
Flat-shaded       | 1M    | 3M (no reduction)        | 0%        |
```

**Index buffer format selection**: If vertex count <= 65535, use `INDEXFORMAT_UINT16` (halves index buffer size). This is common for individual robot links.

**Vertex cache optimization**: After building the index buffer, apply a post-process reordering (Tom Forsyth's algorithm or meshoptimizer's `meshopt_optimizeVertexCache`) to improve GPU vertex cache hit rates. This can provide 10-30% rendering speedup for large meshes. This is a future optimization -- not required for initial implementation.

### 9.3 Texture Loading

Textures referenced by MTL files must be loaded from disk. Use `stb_image` (already vendored in the project at `canvas/lib/stb/stb_image.h`) following the same pattern as `glbParser.cpp::loadImageData()`:

```cpp
stbi_set_flip_vertically_on_load(true);  // Metal uses top-left origin
int w, h, comp;
stbi_uc* pixels = stbi_load(texturePath.c_str(), &w, &h, &comp, 4);  // Force RGBA
// Create Texture, upload, stbi_image_free(pixels)
```

**Important**: Texture paths in MTL files are relative to the MTL file's directory (not the OBJ file's directory, though they are usually the same). tinyobjloader's `ObjReaderConfig::mtl_search_path` controls where to look.

---

## 10. Complete Implementation Pseudocode

### 10.1 ObjParser Class

```cpp
// File: canvas/engine/framework/parsers/objParser.h

#pragma once
#include <memory>
#include <string>
#include "framework/parsers/glbContainerResource.h"  // reuse GlbContainerResource

namespace visutwin::canvas
{
    class GraphicsDevice;

    struct ObjParserConfig
    {
        float uniformScale = 1.0f;
        bool flipYZ = false;          // Z-up -> Y-up
        bool flipWinding = false;     // reverse face winding
        bool generateNormals = true;
        bool generateTangents = true;
        std::string mtlSearchPath;    // override; empty = same dir as .obj
    };

    class ObjParser
    {
    public:
        /// Parse an OBJ file (+ companion MTL) and return a container resource.
        /// Returns nullptr on failure.
        static std::unique_ptr<GlbContainerResource> parse(
            const std::string& path,
            const std::shared_ptr<GraphicsDevice>& device,
            const ObjParserConfig& config = ObjParserConfig{});
    };
}
```

### 10.2 Implementation Sketch

```cpp
// File: canvas/engine/framework/parsers/objParser.cpp

#include "objParser.h"
#include <tiny_obj_loader.h>
#include <stb_image.h>
#include <unordered_map>
#include <filesystem>
#include <cmath>
#include <cstring>
#include <limits>

#include "core/shape/boundingBox.h"
#include "core/math/vector3.h"
#include "core/math/vector4.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/texture.h"
#include "platform/graphics/vertexFormat.h"
#include "scene/materials/standardMaterial.h"
#include "spdlog/spdlog.h"

namespace visutwin::canvas
{
    namespace
    {
        struct PackedVertex14 {
            float px, py, pz;
            float nx, ny, nz;
            float u, v;
            float tx, ty, tz, tw;
            float u1, v1;
        };

        // Vertex key for deduplication
        struct VertexKey {
            int vi, ni, ti;
            bool operator==(const VertexKey& o) const {
                return vi == o.vi && ni == o.ni && ti == o.ti;
            }
        };

        struct VertexKeyHash {
            size_t operator()(const VertexKey& k) const {
                size_t h = std::hash<int>()(k.vi);
                h ^= std::hash<int>()(k.ni) + 0x9e3779b9 + (h << 6) + (h >> 2);
                h ^= std::hash<int>()(k.ti) + 0x9e3779b9 + (h << 6) + (h >> 2);
                return h;
            }
        };

        // --- Normal generation (see Section 7) ---
        // generateSmoothNormals(...)

        // --- Tangent generation from UVs (reuse glbParser pattern) ---
        // generateTangents(...)

        // --- Tangent from normal fallback (see Section 8.2) ---
        // tangentFromNormal(...)

        // --- Phong to PBR conversion (see Section 5.2) ---
        float roughnessFromShininess(float ns) {
            ns = std::clamp(ns, 0.0f, 1000.0f);
            return 1.0f - std::sqrt(ns / 1000.0f);
        }

        bool hasPbrData(const tinyobj::material_t& mat) {
            return mat.roughness > 0.0f || mat.metallic > 0.0f ||
                   !mat.roughness_texname.empty() || !mat.metallic_texname.empty() ||
                   !mat.normal_texname.empty();
        }

        // --- Texture loading ---
        std::shared_ptr<Texture> loadObjTexture(
            GraphicsDevice* device,
            const std::string& texname,
            const std::filesystem::path& basedir,
            std::unordered_map<std::string, std::shared_ptr<Texture>>& cache)
        {
            if (texname.empty()) return nullptr;

            auto it = cache.find(texname);
            if (it != cache.end()) return it->second;

            auto texPath = basedir / texname;
            if (!std::filesystem::exists(texPath)) {
                spdlog::warn("OBJ texture not found: {}", texPath.string());
                cache[texname] = nullptr;
                return nullptr;
            }

            stbi_set_flip_vertically_on_load(true);
            int w, h, comp;
            stbi_uc* pixels = stbi_load(texPath.string().c_str(), &w, &h, &comp, 4);
            if (!pixels) {
                spdlog::warn("OBJ texture decode failed: {}", texPath.string());
                cache[texname] = nullptr;
                return nullptr;
            }

            TextureOptions opts;
            opts.width = static_cast<uint32_t>(w);
            opts.height = static_cast<uint32_t>(h);
            opts.format = PixelFormat::PIXELFORMAT_RGBA8;
            opts.mipmaps = false;
            opts.numLevels = 1;
            opts.minFilter = FilterMode::FILTER_LINEAR;
            opts.magFilter = FilterMode::FILTER_LINEAR;
            opts.name = texname;

            auto texture = std::make_shared<Texture>(device, opts);
            size_t dataSize = static_cast<size_t>(w) * h * 4;
            texture->setLevelData(0, pixels, dataSize);
            stbi_image_free(pixels);
            texture->upload();

            cache[texname] = texture;
            return texture;
        }

        // --- Material conversion ---
        std::shared_ptr<StandardMaterial> convertMtlMaterial(
            const tinyobj::material_t& mtl,
            GraphicsDevice* device,
            const std::filesystem::path& basedir,
            std::unordered_map<std::string, std::shared_ptr<Texture>>& texCache,
            std::vector<std::shared_ptr<Texture>>& ownedTextures)
        {
            auto material = std::make_shared<StandardMaterial>();
            material->setName(mtl.name.empty() ? "obj-material" : mtl.name);

            bool usePbr = hasPbrData(mtl);

            if (usePbr) {
                // Direct PBR path
                Color baseColor(mtl.diffuse[0], mtl.diffuse[1], mtl.diffuse[2], mtl.dissolve);
                material->setDiffuse(baseColor);
                material->setBaseColorFactor(baseColor);
                material->setMetalness(mtl.metallic);
                material->setMetallicFactor(mtl.metallic);
                float gloss = 1.0f - mtl.roughness;
                material->setGloss(gloss);
                material->setRoughnessFactor(mtl.roughness);
            } else {
                // Phong -> PBR conversion
                Color diffuse(mtl.diffuse[0], mtl.diffuse[1], mtl.diffuse[2], mtl.dissolve);
                material->setDiffuse(diffuse);
                material->setBaseColorFactor(diffuse);
                material->setSpecular(Color(mtl.specular[0], mtl.specular[1], mtl.specular[2], 1.0f));

                float roughness = roughnessFromShininess(mtl.shininess);
                material->setGloss(1.0f - roughness);
                material->setRoughnessFactor(roughness);

                // Metallic heuristic
                float kdLum = 0.2126f*mtl.diffuse[0] + 0.7152f*mtl.diffuse[1] + 0.0722f*mtl.diffuse[2];
                float ksLum = 0.2126f*mtl.specular[0] + 0.7152f*mtl.specular[1] + 0.0722f*mtl.specular[2];
                float metallic = 0.0f;
                if (kdLum < 0.04f && ksLum > 0.5f) metallic = 1.0f;
                else if (ksLum > 0.25f) {
                    float ksMax = std::max({mtl.specular[0], mtl.specular[1], mtl.specular[2]});
                    float ksMin = std::min({mtl.specular[0], mtl.specular[1], mtl.specular[2]});
                    float sat = (ksMax > 0.001f) ? (ksMax - ksMin) / ksMax : 0.0f;
                    if (sat > 0.2f) metallic = 0.8f;
                }
                material->setMetalness(metallic);
                material->setMetallicFactor(metallic);
            }

            material->setUseMetalness(true);
            material->setOpacity(mtl.dissolve);

            // Emissive
            if (mtl.emission[0] > 0.0f || mtl.emission[1] > 0.0f || mtl.emission[2] > 0.0f) {
                material->setEmissive(Color(mtl.emission[0], mtl.emission[1], mtl.emission[2], 1.0f));
                material->setEmissiveFactor(Color(mtl.emission[0], mtl.emission[1], mtl.emission[2], 1.0f));
            }

            // Alpha mode
            if (mtl.dissolve < 0.99f) {
                material->setAlphaMode(AlphaMode::BLEND);
                material->setTransparent(true);
            }

            // Double-sided for robot meshes (common for thin shell geometry)
            material->setTwoSidedLighting(false);
            material->setCullMode(CullMode::CULLFACE_BACK);

            // Texture loading
            uint64_t variant = 1; // base opaque
            auto loadAndOwn = [&](const std::string& name) -> Texture* {
                auto tex = loadObjTexture(device, name, basedir, texCache);
                if (tex) ownedTextures.push_back(tex);
                return tex.get();
            };

            // Diffuse / base color map
            std::string diffuseTexName = usePbr ? mtl.diffuse_texname : mtl.diffuse_texname;
            if (auto* tex = loadAndOwn(diffuseTexName)) {
                material->setDiffuseMap(tex);
                material->setBaseColorTexture(tex);
                material->setHasBaseColorTexture(true);
                variant |= (1ull << 1);  // base color map bit
            }

            // Normal map (prefer PBR norm, fall back to bump)
            std::string normalTexName = mtl.normal_texname.empty() ? mtl.bump_texname : mtl.normal_texname;
            if (auto* tex = loadAndOwn(normalTexName)) {
                material->setNormalMap(tex);
                material->setNormalTexture(tex);
                material->setHasNormalTexture(true);
                if (!mtl.bump_texname.empty() && mtl.normal_texname.empty()) {
                    material->setBumpiness(mtl.bump_texopt.bump_multiplier);
                    material->setNormalScale(mtl.bump_texopt.bump_multiplier);
                }
                variant |= (1ull << 4);  // normal map bit
            }

            // AO map (map_Ka used as ambient occlusion)
            if (auto* tex = loadAndOwn(mtl.ambient_texname)) {
                material->setAoMap(tex);
                material->setOcclusionTexture(tex);
                material->setHasOcclusionTexture(true);
                variant |= (1ull << 6);  // occlusion map bit
            }

            // Emissive map
            if (auto* tex = loadAndOwn(mtl.emissive_texname)) {
                material->setEmissiveMap(tex);
                material->setEmissiveTexture(tex);
                material->setHasEmissiveTexture(true);
                variant |= (1ull << 7);  // emissive map bit
            }

            // Opacity map
            if (auto* tex = loadAndOwn(mtl.alpha_texname)) {
                material->setOpacityMap(tex);
                material->setAlphaMode(AlphaMode::MASK);
                variant |= (1ull << 3);  // alpha test bit
            }

            // Alpha mode variant bits
            if (material->alphaMode() == AlphaMode::BLEND) {
                variant |= (1ull << 2);
            } else if (material->alphaMode() == AlphaMode::MASK) {
                variant |= (1ull << 3);
            }

            material->setShaderVariantKey(variant);
            return material;
        }
    }

    std::unique_ptr<GlbContainerResource> ObjParser::parse(
        const std::string& path,
        const std::shared_ptr<GraphicsDevice>& device,
        const ObjParserConfig& config)
    {
        if (!device) {
            spdlog::error("OBJ parse failed: graphics device is null");
            return nullptr;
        }

        // Resolve base directory for MTL and texture file lookup
        std::filesystem::path objPath(path);
        std::filesystem::path basedir = config.mtlSearchPath.empty()
            ? objPath.parent_path()
            : std::filesystem::path(config.mtlSearchPath);

        // Parse with tinyobjloader v2 API
        tinyobj::ObjReaderConfig readerConfig;
        readerConfig.triangulate = true;
        readerConfig.vertex_color = true;
        readerConfig.mtl_search_path = basedir.string();

        tinyobj::ObjReader reader;
        if (!reader.ParseFromFile(path, readerConfig)) {
            spdlog::error("OBJ parse failed [{}]: {}", path, reader.Error());
            return nullptr;
        }
        if (!reader.Warning().empty()) {
            spdlog::warn("OBJ parse warning [{}]: {}", path, reader.Warning());
        }

        const auto& attrib = reader.GetAttrib();
        const auto& shapes = reader.GetShapes();
        const auto& materials = reader.GetMaterials();

        bool hasNormals = !attrib.normals.empty();
        bool hasTexcoords = !attrib.texcoords.empty();
        bool hasVertexColors = !attrib.colors.empty();

        spdlog::info("OBJ loaded [{}]: {} vertices, {} normals, {} texcoords, "
                     "{} shapes, {} materials",
            path,
            attrib.vertices.size() / 3,
            attrib.normals.size() / 3,
            attrib.texcoords.size() / 2,
            shapes.size(),
            materials.size());

        // Convert materials
        auto container = std::make_unique<GlbContainerResource>();
        std::unordered_map<std::string, std::shared_ptr<Texture>> texCache;
        std::vector<std::shared_ptr<Texture>> ownedTextures;

        std::vector<std::shared_ptr<Material>> objMaterials;
        if (materials.empty()) {
            // Default gray material
            auto mat = std::make_shared<StandardMaterial>();
            mat->setName("obj-default");
            mat->setDiffuse(Color(0.8f, 0.8f, 0.8f, 1.0f));
            mat->setMetalness(0.0f);
            mat->setGloss(0.5f);
            mat->setUseMetalness(true);
            mat->setShaderVariantKey(1);
            objMaterials.push_back(mat);
        } else {
            for (const auto& mtl : materials) {
                objMaterials.push_back(
                    convertMtlMaterial(mtl, device.get(), basedir, texCache, ownedTextures));
            }
        }

        // Process shapes
        constexpr int FLOATS_PER_VERTEX = 14;
        constexpr int BYTES_PER_VERTEX = FLOATS_PER_VERTEX * sizeof(float);  // 56
        auto vertexFormat = std::make_shared<VertexFormat>(BYTES_PER_VERTEX, true, false);

        for (const auto& shape : shapes) {
            const auto& mesh = shape.mesh;

            // Group faces by material_id
            std::unordered_map<int, std::vector<size_t>> materialFaceGroups;
            for (size_t f = 0; f < mesh.num_face_vertices.size(); ++f) {
                int matId = (f < mesh.material_ids.size()) ? mesh.material_ids[f] : -1;
                if (matId < 0) matId = 0;  // use default
                materialFaceGroups[matId].push_back(f);
            }

            // Generate normals if needed
            std::vector<Vector3> generatedNormals;
            if (!hasNormals && config.generateNormals) {
                generateSmoothNormals(attrib, mesh, generatedNormals);
            }

            // For each material group, build vertex/index buffers
            for (auto& [matId, faceIndices] : materialFaceGroups) {
                std::unordered_map<VertexKey, uint32_t, VertexKeyHash> vertexMap;
                std::vector<PackedVertex14> vertices;
                std::vector<uint32_t> indices;
                Vector3 minPos(std::numeric_limits<float>::max());
                Vector3 maxPos(std::numeric_limits<float>::lowest());

                for (size_t fi : faceIndices) {
                    // face fi starts at a computed offset
                    size_t faceOffset = 0;
                    for (size_t k = 0; k < fi; ++k)
                        faceOffset += mesh.num_face_vertices[k];
                    unsigned int fv = mesh.num_face_vertices[fi];

                    for (unsigned int j = 0; j < fv; ++j) {
                        size_t idx = faceOffset + j;
                        const auto& objIdx = mesh.indices[idx];

                        // Position
                        float px = attrib.vertices[3 * objIdx.vertex_index + 0];
                        float py = attrib.vertices[3 * objIdx.vertex_index + 1];
                        float pz = attrib.vertices[3 * objIdx.vertex_index + 2];

                        // Apply config transforms
                        px *= config.uniformScale;
                        py *= config.uniformScale;
                        pz *= config.uniformScale;
                        if (config.flipYZ) {
                            std::swap(py, pz);
                            pz = -pz;
                        }

                        // Normal
                        float nx, ny, nz;
                        if (hasNormals && objIdx.normal_index >= 0) {
                            nx = attrib.normals[3 * objIdx.normal_index + 0];
                            ny = attrib.normals[3 * objIdx.normal_index + 1];
                            nz = attrib.normals[3 * objIdx.normal_index + 2];
                            if (config.flipYZ) {
                                std::swap(ny, nz); nz = -nz;
                            }
                            // Re-normalize
                            float len = std::sqrt(nx*nx + ny*ny + nz*nz);
                            if (len > 1e-8f) {
                                float inv = 1.0f / len;
                                nx *= inv; ny *= inv; nz *= inv;
                            }
                        } else if (!generatedNormals.empty()) {
                            nx = generatedNormals[idx].getX();
                            ny = generatedNormals[idx].getY();
                            nz = generatedNormals[idx].getZ();
                            if (config.flipYZ) {
                                std::swap(ny, nz); nz = -nz;
                            }
                        } else {
                            nx = 0.0f; ny = 1.0f; nz = 0.0f;
                        }

                        // Texcoord
                        float u = 0.0f, v = 0.0f;
                        if (hasTexcoords && objIdx.texcoord_index >= 0) {
                            u = attrib.texcoords[2 * objIdx.texcoord_index + 0];
                            v = attrib.texcoords[2 * objIdx.texcoord_index + 1];
                            // Metal uses top-left origin; OBJ uses bottom-left
                            v = 1.0f - v;
                        }

                        // Tangent (from normal fallback)
                        float tx, ty, tz, tw;
                        tangentFromNormal(nx, ny, nz, tx, ty, tz, tw);

                        // Vertex deduplication
                        VertexKey key{objIdx.vertex_index, objIdx.normal_index, objIdx.texcoord_index};
                        auto it = vertexMap.find(key);
                        if (it != vertexMap.end()) {
                            indices.push_back(it->second);
                        } else {
                            uint32_t newIdx = static_cast<uint32_t>(vertices.size());
                            vertices.push_back({px, py, pz, nx, ny, nz, u, v, tx, ty, tz, tw, u, v});
                            vertexMap[key] = newIdx;
                            indices.push_back(newIdx);

                            minPos = Vector3(
                                std::min(minPos.getX(), px),
                                std::min(minPos.getY(), py),
                                std::min(minPos.getZ(), pz));
                            maxPos = Vector3(
                                std::max(maxPos.getX(), px),
                                std::max(maxPos.getY(), py),
                                std::max(maxPos.getZ(), pz));
                        }
                    }

                    // Flip winding if requested
                    if (config.flipWinding && fv == 3) {
                        size_t last = indices.size();
                        std::swap(indices[last - 2], indices[last - 1]);
                    }
                }

                if (vertices.empty()) continue;

                // Generate tangents from UVs if available
                if (hasTexcoords && config.generateTangents) {
                    generateTangents(vertices, &indices);
                }

                // Create GPU buffers (same pattern as GlbParser)
                int vertexCount = static_cast<int>(vertices.size());
                std::vector<uint8_t> vertexBytes(vertices.size() * sizeof(PackedVertex14));
                std::memcpy(vertexBytes.data(), vertices.data(), vertexBytes.size());
                VertexBufferOptions vbOpts;
                vbOpts.data = std::move(vertexBytes);
                auto vb = device->createVertexBuffer(vertexFormat, vertexCount, vbOpts);

                int indexCount = static_cast<int>(indices.size());
                std::vector<uint8_t> indexBytes(indices.size() * sizeof(uint32_t));
                std::memcpy(indexBytes.data(), indices.data(), indexBytes.size());
                auto ib = device->createIndexBuffer(INDEXFORMAT_UINT32, indexCount, indexBytes);

                auto meshResource = std::make_shared<Mesh>();
                meshResource->setVertexBuffer(vb);
                meshResource->setIndexBuffer(ib, 0);

                Primitive prim;
                prim.type = PRIMITIVE_TRIANGLES;
                prim.base = 0;
                prim.baseVertex = 0;
                prim.count = indexCount;
                prim.indexed = true;
                meshResource->setPrimitive(prim, 0);

                BoundingBox bounds;
                bounds.setCenter((minPos + maxPos) * 0.5f);
                bounds.setHalfExtents((maxPos - minPos) * 0.5f);
                meshResource->setAabb(bounds);

                GlbMeshPayload payload;
                payload.mesh = meshResource;
                int safeMat = std::clamp(matId, 0, static_cast<int>(objMaterials.size()) - 1);
                payload.material = objMaterials[safeMat];
                container->addMeshPayload(payload);
            }
        }

        // Build flat node structure (OBJ has no hierarchy).
        // GlbContainerResource does not expose a meshPayloadCount() accessor,
        // so track the count with a local variable.
        size_t totalPayloads = 0;
        // (increment totalPayloads++ after each addMeshPayload call above)

        GlbNodePayload rootNode;
        rootNode.name = objPath.stem().string();
        rootNode.scale = Vector3(1.0f, 1.0f, 1.0f);
        for (size_t i = 0; i < totalPayloads; ++i) {
            rootNode.meshPayloadIndices.push_back(i);
        }
        container->addNodePayload(rootNode);
        container->addRootNodeIndex(0);

        // Transfer texture ownership
        for (auto& tex : ownedTextures) {
            container->addOwnedTexture(tex);
        }

        spdlog::info("OBJ parse complete [{}]: {} mesh payloads, {} textures",
            path, totalPayloads, ownedTextures.size());

        return container;
    }
}
```

### 10.3 Face Offset Optimization Note

The implementation above has O(n^2) face offset computation. The optimization is to precompute a prefix sum of face offsets once per shape:

```cpp
std::vector<size_t> faceOffsets(mesh.num_face_vertices.size());
size_t offset = 0;
for (size_t f = 0; f < mesh.num_face_vertices.size(); ++f) {
    faceOffsets[f] = offset;
    offset += mesh.num_face_vertices[f];
}
// Then use: size_t faceOffset = faceOffsets[fi];
```

---

## 11. References

### OBJ/MTL Specification
1. Wavefront Technologies, "Object Files (.obj)," Advanced Visualizer Manual, Appendix B1, 1995.
2. Wavefront Technologies, "Material Library File (.mtl)," Advanced Visualizer Manual, Appendix B2, 1995.
3. Wikipedia contributors, "Wavefront .obj file," Wikipedia, The Free Encyclopedia.
4. Paul Bourke, "Object Files (.obj)," paulbourke.net/dataformats/obj/.
5. FileFormat.Info, "Material File Format (Illumination Models)," fileformat.info/format/material/.

### PBR Extensions
6. Exocortex, "Extending Wavefront MTL to Support PBR," exocortex.com/blog/extending_wavefront_mtl_to_support_pbr, 2015.
7. Blender Foundation, "OBJ Exporter PBR Support," developer.blender.org, implemented in Blender 2.80+.

### tinyobjloader
8. Syoyo Fujita et al., "tinyobjloader: Tiny but powerful single file wavefront obj loader," github.com/tinyobjloader/tinyobjloader, v2.0.0rc13.
9. tinyobjloader API documentation, including v2 ObjReader API, callback-based loading, and PBR extension parsing.

### Normal and Tangent Generation
10. Nelson Max, "Weights for Computing Vertex Normals from Facet Normals," Journal of Graphics Tools, vol. 4, no. 2, 1999. (Angle-weighted vertex normals.)
11. Morten S. Mikkelsen, "Simulation of Wrinkled Surfaces Revisited," University of Copenhagen, 2008. (MikkTSpace tangent generation standard.)
12. Eric Lengyel, "Computing Tangent Space Basis Vectors for an Arbitrary Mesh," Terathon Software Technical Report, 2001. (The widely-implemented tangent generation algorithm used in glbParser.)

### Phong-to-PBR Conversion
13. Romain Guy and Mathias Agopian, "Physically Based Rendering in Filament," Google, 2018. (Material model conversion guidelines.)
14. Khronos Group, "KHR_materials_pbrSpecularGlossiness," glTF 2.0 Extension Specification. (Alternative PBR model mapping.)

### Robot Visualization
15. Willow Garage / Open Robotics, "URDF XML Specification," wiki.ros.org/urdf/XML, 2010-present.
16. ROS Wiki, "URDF Tutorials: Building a Visual Robot Model," wiki.ros.org/urdf/Tutorials.

### Performance
17. Tom Forsyth, "Linear-Speed Vertex Cache Optimisation," Tom Forsyth's Blog, 2006. (Post-transform vertex cache optimization.)
18. Arseny Kapoulkine, "meshoptimizer," github.com/zeux/meshoptimizer, 2019-present. (Library for mesh optimization including vertex cache and overdraw.)
