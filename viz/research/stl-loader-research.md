# STL File Loader — Implementation Research

**Date:** 2026-02-21
**Purpose:** STL (Stereolithography) file loading for robot visualization in VisuTwin Engine
**Status:** Research complete, ready for implementation

---

## 1. STL Format Overview

STL represents geometry as an unstructured "triangle soup" — no hierarchy, no materials, no UVs, no per-vertex normals. Each STL file is a single flat mesh of triangles.

### Binary Format (preferred, ~90% of real-world files)

| Offset | Size | Field |
|--------|------|-------|
| 0 | 80 bytes | Header (free-form text, no semantic meaning) |
| 80 | 4 bytes | Triangle count (uint32, little-endian) |
| 84+ | 50 bytes each | Per-triangle records |

Per-triangle record (50 bytes):
| Offset | Type | Field |
|--------|------|-------|
| 0 | 3 × float32 | Face normal (nx, ny, nz) |
| 12 | 3 × float32 | Vertex 1 (x, y, z) |
| 24 | 3 × float32 | Vertex 2 (x, y, z) |
| 36 | 3 × float32 | Vertex 3 (x, y, z) |
| 48 | uint16 | Attribute byte count (usually 0, ignored) |

File size formula: `80 + 4 + triangleCount × 50` bytes.

All values are little-endian (native on x86/ARM/Apple Silicon — no byte swapping needed).

### ASCII Format

```
solid <name>
  facet normal <nx> <ny> <nz>
    outer loop
      vertex <x1> <y1> <z1>
      vertex <x2> <y2> <z2>
      vertex <x3> <y3> <z3>
    endloop
  endfacet
  ...
endsolid <name>
```

ASCII files are 5–10× larger and slower to parse. Support for completeness, but binary is the primary path.

### Binary vs ASCII Detection

1. Try binary first: read uint32 at offset 80 as triangle count, check if `fileSize == 80 + 4 + count × 50`.
2. If size check fails AND file starts with "solid" → treat as ASCII.
3. Some exporters write "solid" in the binary header — the size check is the reliable discriminator.

---

## 2. What STL Lacks (vs OBJ/GLB)

| Feature | OBJ | GLB | STL |
|---------|-----|-----|-----|
| Per-vertex normals | Yes | Yes | **No** (face normals only) |
| Texture coordinates | Yes | Yes | **No** |
| Materials | Yes (MTL) | Yes (PBR) | **No** |
| Hierarchy | Shapes | Node tree | **No** (single mesh) |
| Polygon types | N-gons | Triangles | Triangles only |

For robot visualization, the URDF/SDF XML files provide the hierarchy and material assignments externally. Each STL file is one rigid link.

---

## 3. Normal Handling Strategy

### Default: Flat Shading (face normals)

STL stores one normal per triangle. Assign that normal to all 3 vertices — simple, zero extra computation. Appropriate for:
- Collision mesh visualization
- Low-polygon models where faceting is intentional
- Debug/wireframe rendering

### Optional: Crease-Angle Smooth Normals

For curved surfaces (cylinders, fillets common in robot parts), smooth normals dramatically improve visual quality.

**Algorithm:**
1. Weld vertex positions (spatial hash, epsilon-based).
2. For each welded vertex, collect all incident triangles.
3. Compare face normals between triangle pairs sharing a vertex.
4. If angle < crease threshold → same smooth group (average normals).
5. If angle ≥ crease threshold → sharp edge (split vertex, separate normals).

**Crease angle 30–45°** works well for machined robot parts: smooth on fillets/cylinders, sharp on intentional edges.

### Degenerate Normal Handling

Many CAD exporters (FreeCAD, OpenSCAD) write `(0, 0, 0)` normals. Always recompute geometric normal from vertex winding: `normalize(cross(v1 - v0, v2 - v0))`. Use stored normal only as fallback if geometric normal is degenerate.

---

## 4. Vertex Welding / Deduplication

STL stores 3 independent vertices per triangle even when shared → 3:1 vertex duplication ratio.

**Approach: Quantized spatial hash**
- Snap positions to grid: `int(px / epsilon)`, hash the integer triple.
- Epsilon: 1e-5 for models in meters, 1e-3 for models in millimeters.
- O(N) expected time with a good hash.
- For a 100K-triangle part (300K raw vertices → ~100K unique), welding takes <10 ms.

**When not welding (flat shading mode):**
- Keep all 3×N vertices with face normals. No index sharing.
- Still use indexed rendering (sequential indices 0, 1, 2, 3, 4, 5, ...) for API consistency.

---

## 5. Robot-Specific Considerations

### URDF Integration Pattern

```xml
<visual>
  <geometry>
    <mesh filename="meshes/base_link.stl" scale="0.001 0.001 0.001"/>
  </geometry>
  <material name="grey">
    <color rgba="0.7 0.7 0.7 1.0"/>
  </material>
</visual>
```

- Each STL = one rigid link. No hierarchy within the STL file.
- Colors/materials assigned by URDF XML, not STL data.
- Scale converts CAD units (mm) → engine units (m).
- Robot hierarchy assembled by URDF parser, not STL parser.

### Typical Robot STL Sizes

| Robot | Part | Triangles (Visual) |
|-------|------|-------------------|
| Franka Panda | Base link | ~8,000 |
| UR5 | Forearm | ~12,000 |
| KUKA iiwa | Upper arm | ~15,000 |
| Robotiq gripper | Finger | ~6,000 |
| Full 6-DOF arm | All links | 50,000–200,000 |

At 50 bytes/triangle, a 100K-triangle part = ~5 MB — trivially fast to load.

### Coordinate Systems

- CAD tools (SolidWorks, CATIA): typically Z-up, millimeters.
- ROS/URDF: Z-up, meters (REP 103).
- PlayCanvas/VisuTwin Engine: Y-up, meters.
- The `flipYZ` config flag handles Z-up → Y-up conversion.

---

## 6. Color Extensions (Non-Standard)

### VisCAM/SolidView Attribute Byte Color
The uint16 attribute field can encode 15-bit RGB (5-5-5 format, bit 15 = validity flag). Non-standard, rarely used for robot meshes.

**Recommendation:** Ignore for robot visualization. URDF assigns colors externally. The parser config can expose an optional flag for future use.

---

## 7. Library Options

### Option A: Custom Parser (Recommended)

Binary STL parsing is ~50 lines of C++. ASCII adds ~100 lines. Combined with welding + normals: ~250-350 lines total.

**Advantages:**
- No dependency to add to vcpkg.json
- Direct population of engine's PackedVertex layout (no intermediate conversion)
- Inline coordinate transforms and crease-angle normals
- Matches the engine's pattern (OBJ parser is also built on a lightweight library)

### Option B: stl_reader (Header-Only)

GitHub: `https://github.com/sreiter/stl_reader` — MIT licensed, ~400 lines, handles both ASCII and binary, basic vertex welding. Would need to be vendored or added to vcpkg.

**Not recommended** because the format is simple enough that a custom parser is more direct and avoids an intermediate data representation.

### Option C: Assimp

Overkill — 1.5 MB library for a 50-line problem. Only justified if already a dependency (it isn't).

---

## 8. Implementation Plan

### Files to Create

| File | Description |
|------|-------------|
| `canvas/engine/framework/parsers/stlParser.h` | Header: `StlParserConfig` struct + `StlParser::parse()` |
| `canvas/engine/framework/parsers/stlParser.cpp` | Implementation: binary+ASCII parsing, welding, normals |

### Files to Modify

| File | Change |
|------|--------|
| `canvas/engine/framework/assets/asset.cpp` | Add `#include` + `.stl`/`.STL` extension routing |

### No Changes Needed

- `canvas/CMakeLists.txt` — GLOB_RECURSE auto-picks up new .cpp files
- `vcpkg.json` — no new dependency (pure C++ I/O)

### StlParserConfig Design

```cpp
struct StlParserConfig {
    float uniformScale = 1.0f;          // Scale factor (e.g., 0.001 for mm→m)
    bool flipYZ = false;                // Z-up → Y-up conversion
    bool flipWinding = false;           // Reverse triangle winding
    bool generateSmoothNormals = false; // false = flat shading, true = crease-angle
    float creaseAngle = 40.0f;          // Degrees; only used if generateSmoothNormals
    bool generateTangents = true;       // Tangent-from-normal fallback (no UVs)
    // Default material properties (STL has no materials)
    float diffuseR = 0.8f, diffuseG = 0.8f, diffuseB = 0.8f;
    float metalness = 0.0f;
    float roughness = 0.5f;
};
```

### Parser Structure (Binary Path)

1. Read file into memory buffer (`std::ifstream`, binary mode).
2. Validate: check file size against `80 + 4 + count × 50`.
3. If validation fails and starts with "solid", parse as ASCII.
4. Extract triangles: iterate `buffer + 84 + i * 50`, reinterpret_cast floats.
5. Per-triangle: validate normal (recompute if degenerate), apply scale + flipYZ.
6. If `generateSmoothNormals`: weld vertices (spatial hash on quantized position), accumulate normals per welded vertex with crease-angle check, split vertices at sharp edges.
7. If flat shading: 3 vertices per triangle with face normal, sequential indices.
8. Generate tangents from normals (Gram-Schmidt fallback, no UVs).
9. Build PackedVertex array (56 bytes/vertex, matching GlbParser/ObjParser).
10. Create GPU buffers (VertexBuffer + IndexBuffer via GraphicsDevice).
11. Assemble Mesh + Primitive + BoundingBox.
12. Create default StandardMaterial from config colors.
13. Package into GlbContainerResource with single root node.

### Asset Routing

```cpp
// In asset.cpp, CONTAINER branch:
const bool isStl = _file.size() >= 4 &&
    (_file.compare(_file.size() - 4, 4, ".stl") == 0 ||
     _file.compare(_file.size() - 4, 4, ".STL") == 0);

if (isObj) {
    container = ObjParser::parse(_file, graphicsDevice);
} else if (isStl) {
    container = StlParser::parse(_file, graphicsDevice);
} else {
    container = GlbParser::parse(_file, graphicsDevice);
}
```

---

## 9. Key Design Decisions

1. **No external library.** STL binary parsing is trivial (~50 lines). Custom parser avoids dependencies and enables direct engine integration.

2. **Flat shading by default.** Matches the STL data model. Smooth normals are opt-in via `generateSmoothNormals` config flag.

3. **Same PackedVertex layout** (56 bytes) as GLB and OBJ parsers. UVs set to 0.0, tangents derived from normals.

4. **Same GlbContainerResource output** for unified `instantiateRenderEntity()` path.

5. **Single default material.** STL has no material data. Config provides color/metalness/roughness for the default PBR material. URDF integration will override materials externally.

6. **Recompute normals from geometry.** Don't trust stored STL normals (too many exporters write zeros or non-unit values). Use `cross(v1-v0, v2-v0)` as ground truth.

7. **Vertex welding only when smooth normals are requested.** Flat shading keeps the raw 3-vertices-per-triangle layout.
