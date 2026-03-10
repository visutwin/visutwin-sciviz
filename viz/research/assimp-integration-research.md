# Assimp (Open Asset Import Library) Integration Research for VisuTwin Canvas

**Date**: 2026-03-04
**Context**: Multi-format 3D model loading for VisuTwin Canvas engine (C++23, Metal backend)
**Current loaders**: GlbParser (glTF 2.0/GLB), tinyobjloader (OBJ/MTL -- researched but not yet integrated via Assimp)
**Assimp version in vcpkg**: 6.0.4 (latest as of March 2026)

---

## Table of Contents

1. [vcpkg Integration](#1-vcpkg-integration)
2. [Post-Processing Flags](#2-post-processing-flags)
3. [Collada (.dae) Specifics](#3-collada-dae-specifics)
4. [OBJ Specifics](#4-obj-specifics)
5. [STL Specifics](#5-stl-specifics)
6. [Scene Hierarchy Traversal](#6-scene-hierarchy-traversal)
7. [Material Conversion to PBR](#7-material-conversion-to-pbr)
8. [Performance Considerations](#8-performance-considerations)
9. [Common Pitfalls](#9-common-pitfalls)
10. [Integration Architecture for VisuTwin Canvas](#10-integration-architecture-for-visutwin-canvas)
11. [References](#11-references)

---

## 1. vcpkg Integration

### 1.1 Adding Assimp to the Manifest

Add to `/Users/arnis/dev/visutwin/visutwin-canvas/vcpkg.json`:

```json
{ "name": "assimp" }
```

The current vcpkg port (6.0.4) has **no optional features** -- all importers and dependencies are included by default. Dependencies pulled in automatically: draco, jhasse-poly2tri, kubazip, minizip, polyclipping, pugixml, rapidjson, stb, utfcpp, zlib.

**Important**: The project already has `draco` as a direct dependency (for GLB mesh decompression in GlbParser). Assimp also depends on draco. vcpkg handles this correctly -- both will link against the same draco build. No conflict.

### 1.2 CMakeLists.txt Integration

```cmake
find_package(assimp CONFIG REQUIRED)
target_link_libraries(visutwin-canvas PRIVATE assimp::assimp)
```

### 1.3 Known vcpkg Quirks

1. **No feature toggles**: Unlike the raw CMake build which offers `ASSIMP_BUILD_ALL_IMPORTERS_BY_DEFAULT`, `ASSIMP_NO_EXPORT`, etc., the vcpkg port compiles everything. This means all ~40 importers are linked even if you only need OBJ/DAE/STL/FBX. Binary size impact: ~2-5 MB additional for the static library.

2. **Build failure on Windows x64 (August 2025)**: Issue #47105 reported build failures with assimp 6.0.2 on x64-windows. This was fixed in 6.0.3+. macOS/ARM64 has been stable. [CONFIRMED via vcpkg issue tracker]

3. **stb collision**: Both Assimp and VisuTwin vendor stb headers. The vcpkg assimp port links its own stb. Since VisuTwin vendors stb in `canvas/lib/stb/`, ensure no ODR violations -- the vcpkg stb port's symbols should not conflict because Assimp uses them internally and links statically. However, if both define `stbi_load` in the same translation unit, you will get duplicate symbol errors. **Mitigation**: Keep `#define STB_IMAGE_IMPLEMENTATION` in exactly one .cpp file (currently in glbParser.cpp). Assimp uses its own internal stb copy, so no action needed unless linking issues arise.

4. **spdlog fmt ABI**: The project already uses `"default-features": false` for spdlog to avoid fmt ABI mismatch. Assimp does not depend on spdlog or fmt, so no interaction.

### 1.4 Disabling Unused Importers at Compile Time

If binary size or compilation time is a concern, you cannot selectively disable importers via vcpkg features (none exist). The alternatives are:

- **Custom vcpkg overlay port**: Copy the assimp portfile, add CMake options like `-DASSIMP_BUILD_ALL_IMPORTERS_BY_DEFAULT=OFF -DASSIMP_BUILD_OBJ_IMPORTER=ON -DASSIMP_BUILD_COLLADA_IMPORTER=ON -DASSIMP_BUILD_STL_IMPORTER=ON -DASSIMP_BUILD_FBX_IMPORTER=ON` to the portfile.cmake.
- **Accept the default**: For most projects, the ~2-5 MB overhead of unused importers is negligible.

### 1.5 Header Includes

```cpp
#include <assimp/Importer.hpp>      // C++ API
#include <assimp/scene.h>           // aiScene, aiNode, aiMesh
#include <assimp/postprocess.h>     // aiProcess_* flags
#include <assimp/material.h>        // aiMaterial, AI_MATKEY_*
#include <assimp/config.h>          // AI_CONFIG_* settings
```

---

## 2. Post-Processing Flags

### 2.1 Recommended Flag Set for PBR Real-Time Rendering (Metal Backend)

```cpp
unsigned int processFlags =
    aiProcess_Triangulate           |  // Convert polygons to triangles
    aiProcess_GenSmoothNormals      |  // Smooth normals if missing (not flat)
    aiProcess_CalcTangentSpace      |  // Tangents/bitangents for normal mapping
    aiProcess_JoinIdenticalVertices |  // Enable indexed rendering
    aiProcess_ImproveCacheLocality  |  // Reorder for GPU vertex cache
    aiProcess_RemoveRedundantMaterials | // Deduplicate materials
    aiProcess_FindDegenerates       |  // Detect degenerate triangles
    aiProcess_FindInvalidData       |  // Remove invalid normals/UVs
    aiProcess_GenUVCoords           |  // Convert procedural UV mappings
    aiProcess_SortByPType           |  // Separate points/lines/triangles
    aiProcess_OptimizeMeshes        |  // Reduce draw call count
    aiProcess_GenBoundingBoxes      |  // Pre-compute AABB per mesh
    aiProcess_FlipUVs;              |  // Metal uses top-left UV origin
    aiProcess_GlobalScale;             // Apply unit conversion
```

### 2.2 Flag-by-Flag Analysis

#### aiProcess_Triangulate (ALWAYS USE)
Essential. Assimp imports may contain quads, n-gons, or mixed primitives. Metal (and all real-time renderers) require triangle lists. This flag converts all face types to triangles. Points and lines are preserved.

#### aiProcess_GenSmoothNormals vs aiProcess_GenNormals
- `aiProcess_GenNormals`: Generates **flat** (face) normals. Use only for CAD/engineering visualization where faceted appearance is desired.
- `aiProcess_GenSmoothNormals`: Generates **smooth** vertex normals using a configurable smoothing angle. **Preferred for PBR rendering.**
- **Mutual exclusion**: These two flags are incompatible. Use one or the other.
- If the mesh already has normals, neither flag does anything (normals are preserved).
- Smoothing angle configuration:

```cpp
importer.SetPropertyFloat(AI_CONFIG_PP_GSN_MAX_SMOOTHING_ANGLE, 80.0f);
// Default: 175 degrees (nearly everything smoothed)
// Recommended: 60-80 degrees for organic models
// Recommended: 30-45 degrees for hard-surface/mechanical models
```

#### aiProcess_CalcTangentSpace (USE FOR NORMAL MAPPING)
Required for any material with normal maps. Computes tangent and bitangent vectors from normals and UV coordinates. Requires at least one UV channel (channel 0 by default). Configuration:

```cpp
importer.SetPropertyFloat(AI_CONFIG_PP_CT_MAX_SMOOTHING_ANGLE, 45.0f);
// Default: 45 degrees
importer.SetPropertyInteger(AI_CONFIG_PP_CT_TEXTURE_CHANNEL_INDEX, 0);
// Default: 0 (first UV channel)
```

#### aiProcess_FlipUVs (USE FOR METAL / DIRECTX)
**Critical for Metal.** UV coordinate origin conventions:
- **OpenGL**: Bottom-left origin (V=0 at bottom)
- **Metal / DirectX**: Top-left origin (V=0 at top)
- **Assimp default**: Imports UVs as-is from the file format

Most 3D file formats (OBJ, FBX, glTF, Collada) store UVs with bottom-left origin (OpenGL convention). Metal expects top-left. This flag flips V coordinates: `v = 1.0 - v`.

**When NOT to use**: If importing from a format that already uses top-left origin, or if the source assets were authored with Metal/DirectX in mind. In practice, always enable this for Metal unless textures appear vertically flipped.

**Note**: This is part of the `aiProcess_ConvertToLeftHanded` combo macro, which also includes `aiProcess_MakeLeftHanded` and `aiProcess_FlipWindingOrder`. For Metal, use `aiProcess_FlipUVs` alone -- Metal uses a left-handed coordinate system but the winding order and handedness handling is better managed explicitly.

#### aiProcess_JoinIdenticalVertices (ALWAYS USE)
Reduces vertex count by identifying duplicate vertices (same position + normal + UV + tangent) and creating shared indices. Without this, every face has its own vertices, wasting GPU memory and bandwidth. Typically reduces vertex count by 50-70%.

#### aiProcess_OptimizeMeshes (RECOMMENDED)
Merges small meshes that share the same material into larger batches, reducing draw call count. Critical for scenes with many small objects. Does not affect material assignments.

Configuration works with `aiProcess_SortByPType` to ensure only same-primitive-type meshes are merged.

#### aiProcess_OptimizeGraph (USE WITH CAUTION)
Collapses unnecessary intermediate nodes in the scene hierarchy. Preserves nodes that have: animations, bones, lights, cameras, or meshes attached.

**Pitfall with Collada**: Coordinate system transform nodes (e.g., Z-up to Y-up rotation) may be collapsed incorrectly when using `aiProcess_OptimizeGraph`. The rotation gets baked into the identity matrix incorrectly for some Collada files. This was reported in issue #1463.

**Recommendation**: Use `aiProcess_OptimizeGraph` but protect important nodes:
```cpp
importer.SetPropertyString(AI_CONFIG_PP_OG_EXCLUDE_LIST,
    "RootNode ArmatureRoot");
```

#### aiProcess_PreTransformVertices (SITUATIONAL)
Flattens the entire scene hierarchy by baking all node transforms into vertex positions. The result is a single flat list of meshes with no hierarchy. **Removes all animations.**

**Use when**:
- Loading static props/decorations with no animation
- Scene has deeply nested transforms that cause many small draw calls
- Performance is critical and hierarchy is not needed

**Never use when**:
- Model has skeletal animation (bones require hierarchy)
- You need the node hierarchy for programmatic manipulation
- Using `aiProcess_OptimizeGraph` (they are **incompatible**)

**Configuration**:
```cpp
// Keep hierarchy but still transform vertices to world space
importer.SetPropertyBool(AI_CONFIG_PP_PTV_KEEP_HIERARCHY, true);
// Normalize model to [-1,1] range
importer.SetPropertyBool(AI_CONFIG_PP_PTV_NORMALIZE, true);
```

#### aiProcess_ImproveCacheLocality (RECOMMENDED)
Reorders triangles to improve post-transform vertex cache hit rate on GPUs. Uses the tipsify algorithm. Meaningful performance improvement (10-30% vertex processing) for complex meshes with many triangles.

#### aiProcess_SortByPType (RECOMMENDED)
Splits meshes that contain mixed primitive types (points + lines + triangles) into separate homogeneous meshes. Ensures each mesh can be rendered with a single `MTLPrimitiveType`.

After splitting, you can ignore non-triangle meshes:
```cpp
for (unsigned int i = 0; i < scene->mNumMeshes; ++i) {
    if (scene->mMeshes[i]->mPrimitiveTypes != aiPrimitiveType_TRIANGLE)
        continue;
    // Process triangulated mesh...
}
```

#### aiProcess_GlobalScale (USE FOR UNIT CONVERSION)
Applies a global scale factor to the entire scene. Useful when importing models with different unit systems (cm, inches, etc.) into a meters-based engine.

```cpp
importer.SetPropertyFloat(AI_CONFIG_GLOBAL_SCALE_FACTOR_KEY, 0.01f);
// Converts cm to meters
```

#### aiProcess_SplitLargeMeshes (OPTIONAL)
Splits meshes exceeding vertex/triangle limits. Metal has a maximum index buffer value of 2^32 (uint32), so the default 1M vertex limit is rarely hit. Useful for 16-bit index buffers (65535 vertex limit):
```cpp
importer.SetPropertyInteger(AI_CONFIG_PP_SLM_VERTEX_LIMIT, 65535);
importer.SetPropertyInteger(AI_CONFIG_PP_SLM_TRIANGLE_LIMIT, 65535);
```

#### aiProcess_LimitBoneWeights (USE FOR ANIMATION)
Limits bone influences per vertex for hardware skinning. Most engines support 4 bones per vertex:
```cpp
importer.SetPropertyInteger(AI_CONFIG_PP_LBW_MAX_WEIGHTS, 4);
```

#### aiProcess_GenBoundingBoxes (RECOMMENDED)
Pre-computes axis-aligned bounding boxes for each mesh. Saves doing it manually and ensures correct bounds even for post-processed geometry. Accessible via `aiMesh::mAABB`.

### 2.3 Preset Comparison

| Preset | Flags | Use Case |
|--------|-------|----------|
| `aiProcessPreset_TargetRealtime_Fast` | Triangulate, GenNormals, JoinIdenticalVertices, GenUVCoords, SortByPType | Quick preview, level editors |
| `aiProcessPreset_TargetRealtime_Quality` | Fast + GenSmoothNormals, ImproveCacheLocality, LimitBoneWeights, RemoveRedundantMaterials, SplitLargeMeshes, FindDegenerates, FindInvalidData | Production rendering |
| `aiProcessPreset_TargetRealtime_MaxQuality` | Quality + FindInstances, ValidateDataStructure, OptimizeMeshes | Offline asset pipeline |

**Recommendation**: Do NOT use presets directly. Build your own flag combination as shown in Section 2.1, because:
- Presets use `aiProcess_GenNormals` (flat), not `aiProcess_GenSmoothNormals`
- Presets don't include `aiProcess_FlipUVs` (essential for Metal)
- Presets don't include `aiProcess_CalcTangentSpace` (essential for normal mapping)
- Presets don't include `aiProcess_OptimizeGraph`

---

## 3. Collada (.dae) Specifics

### 3.1 Coordinate System Handling

Collada files specify an `<up_axis>` element: `X_UP`, `Y_UP`, or `Z_UP`. Assimp's standard coordinate system is **right-handed Y-up** (X right, Y up, Z towards viewer).

**Automatic conversion**: Assimp's Collada importer reads `<up_axis>` and applies a rotation to the root node to convert to Y-up. For a Z-up Collada file, this adds a -90-degree rotation around X to the root node's transformation matrix.

**Pitfalls**:

1. **aiProcess_OptimizeGraph may break the conversion**: When `Z_UP` is specified and `aiProcess_OptimizeGraph` is used, the coordinate system rotation node may be collapsed incorrectly, resulting in untransformed geometry. **Workaround**: Either skip `aiProcess_OptimizeGraph` for Collada files, or protect the root node via `AI_CONFIG_PP_OG_EXCLUDE_LIST`.

2. **Identity matrix anomaly**: If a Collada file has `Z_UP` but no explicit `<matrix>` or `<translate>`/`<rotate>` elements in its nodes, Assimp correctly rotates the geometry but may return identity matrices for node transforms. This can confuse code that relies on non-identity transforms to detect coordinate system changes.

3. **Translation components**: The coordinate system rotation applied by Assimp affects both rotation and translation components. If a model has a large offset in the original Z-up space, the offset will be rotated along with the geometry.

**Configuration**:
```cpp
// Ignore the up direction (use file's native coordinate system)
importer.SetPropertyBool(AI_CONFIG_IMPORT_COLLADA_IGNORE_UP_DIRECTION, false);
// Default: false (Assimp converts to Y-up)

// Use Collada element names instead of IDs
importer.SetPropertyBool(AI_CONFIG_IMPORT_COLLADA_USE_COLLADA_NAMES, true);
// Recommended: true -- produces more human-readable node names
```

### 3.2 Material Handling (Phong/Lambert to PBR)

Collada defines materials using the `<phong>` or `<lambert>` shading model with these properties:

| Collada Property | aiMaterial Key | PBR Equivalent |
|-----------------|----------------|----------------|
| `<diffuse>` | `AI_MATKEY_COLOR_DIFFUSE` | Base color |
| `<specular>` | `AI_MATKEY_COLOR_SPECULAR` | Used for metalness heuristic |
| `<ambient>` | `AI_MATKEY_COLOR_AMBIENT` | Typically ignored in PBR |
| `<emission>` | `AI_MATKEY_COLOR_EMISSIVE` | Emissive color |
| `<shininess>` | `AI_MATKEY_SHININESS` | Converted to roughness |
| `<transparency>` | `AI_MATKEY_OPACITY` | 1.0 - transparency |
| `<reflective>` | `AI_MATKEY_COLOR_REFLECTIVE` | Environment reflectivity |
| `<index_of_refraction>` | `AI_MATKEY_REFRACTI` | IOR (for transmission) |

Assimp's Collada importer does **not** automatically produce PBR properties (AI_MATKEY_METALLIC_FACTOR, etc.) from Phong/Lambert materials. The shading model will be `aiShadingMode_Phong` or `aiShadingMode_Blinn`, not `aiShadingMode_PBR_BRDF`. You must perform the Phong-to-PBR conversion manually (see Section 7).

### 3.3 Collada Animation Data

Collada supports:
- **Skeletal animation**: `<animation>` elements with `<source>`, `<sampler>`, `<channel>` targeting joint transforms
- **Morph targets**: `<morph>` element with blend shapes
- **Camera/light animation**: `<animation>` targeting camera or light properties

Assimp maps these to:
- `aiAnimation::mChannels[]` -- array of `aiNodeAnim` (bone/node keyframes)
- `aiNodeAnim::mPositionKeys`, `mRotationKeys`, `mScalingKeys` -- separate key arrays
- `aiAnimation::mDuration` and `mTicksPerSecond`

**Pitfalls**:
1. **Joint name mismatch**: When Assimp converts from Z-up to Y-up, animation channel names may be prepended with the root node name. This can cause a disconnect between skeleton bone names and animation channel names. Check `aiNodeAnim::mNodeName` against `aiNode::mName` carefully.

2. **Pre/post rotation pivots**: Some Collada exporters (e.g., Blender) add pre-rotation and post-rotation nodes around joints. `aiProcess_OptimizeGraph` may collapse these, altering animation behavior.

### 3.4 Common Collada Quirks

1. **Blender exports**: Blender's Collada exporter is known for inconsistencies -- missing smoothing groups, incorrect tangent export, non-standard material naming. Consider using glTF export from Blender instead.

2. **Multiple `<visual_scene>` elements**: Collada allows multiple scenes. Assimp imports only the default (first) scene.

3. **Unit scale**: Collada specifies units via `<unit meter="0.01" name="centimeter"/>`. Assimp respects this unless `AI_CONFIG_IMPORT_COLLADA_IGNORE_UNIT_SIZE` is set. Combined with `aiProcess_GlobalScale`, this can lead to double-scaling.

4. **Effect/material indirection**: Collada's material system has a profile_COMMON -> technique -> phong/lambert chain. Assimp flattens this correctly, but texture paths may be relative to the .dae file and require path resolution.

---

## 4. OBJ Specifics

### 4.1 MTL File Handling

Assimp automatically locates and parses the `.mtl` file referenced by the `mtllib` directive in the OBJ file. The MTL file must be in the same directory as the OBJ file or a relative path from it.

**Material property mapping from MTL to Assimp**:

| MTL Keyword | aiMaterial Key | aiTextureType |
|-------------|----------------|---------------|
| `Ka` | `AI_MATKEY_COLOR_AMBIENT` | -- |
| `Kd` | `AI_MATKEY_COLOR_DIFFUSE` | -- |
| `Ks` | `AI_MATKEY_COLOR_SPECULAR` | -- |
| `Ke` | `AI_MATKEY_COLOR_EMISSIVE` | -- |
| `Ns` | `AI_MATKEY_SHININESS` | -- |
| `Ni` | `AI_MATKEY_REFRACTI` | -- |
| `d` / `Tr` | `AI_MATKEY_OPACITY` | -- |
| `illum` | `AI_MATKEY_SHADING_MODEL` | -- |
| `map_Kd` | -- | `aiTextureType_DIFFUSE` |
| `map_Ks` | -- | `aiTextureType_SPECULAR` |
| `map_Ka` | -- | `aiTextureType_AMBIENT` |
| `map_Ke` | -- | `aiTextureType_EMISSIVE` |
| `map_Ns` | -- | `aiTextureType_SHININESS` |
| `map_d` | -- | `aiTextureType_OPACITY` |
| `bump` / `map_bump` | -- | `aiTextureType_HEIGHT` |
| `map_Kn` | -- | `aiTextureType_NORMALS` |
| `disp` | -- | `aiTextureType_DISPLACEMENT` |
| `refl` | -- | `aiTextureType_REFLECTION` |

### 4.2 PBR MTL Extensions (Exocortex/Industry Standard)

Since Assimp 5.1+, the OBJ importer recognizes PBR MTL extensions (after PR #4440):

| MTL Keyword | aiMaterial Key | Notes |
|-------------|----------------|-------|
| `Pr` | `AI_MATKEY_ROUGHNESS_FACTOR` | Roughness factor [0, 1] |
| `Pm` | `AI_MATKEY_METALLIC_FACTOR` | Metallic factor [0, 1] |
| `Ps` | `AI_MATKEY_SHEEN_COLOR_FACTOR` | Sheen [VERIFY] |
| `Pc` | `AI_MATKEY_CLEARCOAT_FACTOR` | Clearcoat [VERIFY] |
| `Pcr` | `AI_MATKEY_CLEARCOAT_ROUGHNESS_FACTOR` | Clearcoat roughness [VERIFY] |
| `map_Pr` | -- | `aiTextureType_DIFFUSE_ROUGHNESS` or `aiTextureType_UNKNOWN` |
| `map_Pm` | -- | `aiTextureType_METALNESS` or `aiTextureType_UNKNOWN` |
| `norm` | -- | `aiTextureType_NORMALS` |

**Pitfall**: Prior to PR #4440, the OBJ importer added default PBR properties (metallic=0, roughness=0) to ALL materials, making it impossible to distinguish PBR from non-PBR OBJ files. Post-fix (Assimp >= 5.2), PBR keys are only present when actually found in the MTL file.

**Detection strategy**:
```cpp
int shadingModel;
if (AI_SUCCESS == aiGetMaterialInteger(mat, AI_MATKEY_SHADING_MODEL, &shadingModel)) {
    if (shadingModel == aiShadingMode_PBR_BRDF) {
        // Native PBR material -- read AI_MATKEY_METALLIC_FACTOR etc.
    } else {
        // Legacy Phong/Lambert -- convert to PBR manually
    }
}
```

### 4.3 UV Coordinate Conventions

OBJ stores UV coordinates with the origin at the **bottom-left** (OpenGL convention). For Metal (top-left origin), use `aiProcess_FlipUVs`.

**Known issue**: Assimp does NOT read UV transform parameters from MTL files (scale, offset). Issue #4095 documents this. If your MTL files use `-s` or `-o` texture options, they will be silently ignored.

### 4.4 OBJ-Specific Configuration

```cpp
// No OBJ-specific AI_CONFIG settings exist in Assimp.
// The OBJ importer is relatively simple and has no tuning knobs.
```

---

## 5. STL Specifics

### 5.1 Binary vs ASCII STL

Assimp handles both formats transparently:

- **ASCII STL**: Text-based, starts with `solid name`. Larger files, slower parsing.
- **Binary STL**: 80-byte header + 4-byte triangle count + 50 bytes/triangle. Compact, fast parsing.

**Known quirk (issue #2064)**: In older Assimp versions, ASCII and binary STL produced different scene structures:
- Binary: `mRootNode` has no children, contains one mesh directly
- ASCII: `mRootNode` has one child node, mesh attached to child

This was fixed in recent versions (5.x+), but verify with your Assimp version.

### 5.2 No UV / No Material

STL files contain **only** geometry data: vertex positions and (optionally) face normals. They have:
- No texture coordinates
- No material definitions
- No color data (except in some non-standard binary STL variants with per-face color in the 2-byte attribute field)

**Handling strategy for VisuTwin Canvas**:

```cpp
// After loading an STL file:
if (mesh->mTextureCoords[0] == nullptr) {
    // No UVs -- assign a default solid-color material
    auto material = std::make_shared<StandardMaterial>();
    material->setDiffuse(Color(0.7f, 0.7f, 0.7f, 1.0f));  // Medium gray
    material->setMetalness(0.0f);
    material->setGloss(0.4f);
    material->setUseMetalness(true);
    // Skip normal map, metalness map, etc.
}
```

### 5.3 Normal Handling

Binary STL includes face normals, but they are often zero-vectors (many exporters don't compute them correctly). Always use `aiProcess_GenSmoothNormals` or `aiProcess_GenNormals` when importing STL to ensure valid normals.

### 5.4 STL-Specific Configuration

```cpp
// No STL-specific AI_CONFIG settings exist in Assimp.
```

---

## 6. Scene Hierarchy Traversal

### 6.1 aiNode Structure

```
aiScene
  +-- mRootNode (aiNode*)
        +-- mName: "RootNode"
        +-- mTransformation: aiMatrix4x4 (local transform relative to parent)
        +-- mParent: nullptr (root has no parent)
        +-- mMeshes[]: indices into aiScene::mMeshes[]
        +-- mChildren[]:
              +-- aiNode "Body"
              |     +-- mTransformation: translation + rotation
              |     +-- mMeshes[0]: index 3 -> aiScene::mMeshes[3]
              |     +-- mChildren[]:
              |           +-- aiNode "Wheel_FL" ...
              +-- aiNode "Interior" ...
```

Key relationships:
- `aiNode::mMeshes[]` contains **indices** into `aiScene::mMeshes[]`, not mesh pointers
- A single `aiMesh` can be referenced by multiple `aiNode`s (instancing)
- `aiMesh::mMaterialIndex` indexes into `aiScene::mMaterials[]`
- `aiNode::mTransformation` is the **local** transform (relative to parent)
- Global transform = parent's global transform * node's local transform

### 6.2 Recursive Traversal Pattern for VisuTwin Canvas

The traversal should produce `GlbNodePayload` and `GlbMeshPayload` objects compatible with the existing `GlbContainerResource`:

```cpp
void processNode(const aiNode* node, const aiScene* scene,
                 GlbContainerResource& container,
                 std::vector<std::shared_ptr<Material>>& materials,
                 int parentIndex)
{
    GlbNodePayload nodePayload;
    nodePayload.name = node->mName.C_Str();

    // Decompose aiMatrix4x4 -> translation, rotation, scale
    aiVector3D scaling, position;
    aiQuaternion rotation;
    node->mTransformation.Decompose(scaling, rotation, position);

    nodePayload.translation = Vector3(position.x, position.y, position.z);
    nodePayload.rotation = Quaternion(rotation.x, rotation.y, rotation.z, rotation.w);
    nodePayload.scale = Vector3(scaling.x, scaling.y, scaling.z);

    // Process meshes attached to this node
    for (unsigned int i = 0; i < node->mNumMeshes; ++i) {
        unsigned int meshIndex = node->mMeshes[i];
        const aiMesh* mesh = scene->mMeshes[meshIndex];

        GlbMeshPayload meshPayload;
        meshPayload.mesh = convertMesh(mesh, device);
        meshPayload.material = materials[mesh->mMaterialIndex];

        size_t payloadIndex = container.meshPayloadCount();  // Track externally
        container.addMeshPayload(meshPayload);
        nodePayload.meshPayloadIndices.push_back(payloadIndex);
    }

    int currentIndex = /* track node index */;
    container.addNodePayload(nodePayload);

    if (parentIndex < 0) {
        container.addRootNodeIndex(currentIndex);
    }

    // Recurse into children
    for (unsigned int i = 0; i < node->mNumChildren; ++i) {
        processNode(node->mChildren[i], scene, container, materials, currentIndex);
    }
}
```

### 6.3 Transform Decomposition Caveats

`aiMatrix4x4::Decompose()` extracts translation, rotation (as quaternion), and scaling. However:

1. **Non-uniform scaling + rotation**: The decomposition may produce unexpected results for matrices with non-uniform scale combined with rotation (shear). This is inherent to TRS decomposition and not specific to Assimp.

2. **Negative scale (mirroring)**: A negative scale on one axis indicates a mirror transform. `Decompose()` handles this, but the extracted quaternion may have a flipped sign. Verify winding order if meshes appear inside-out.

3. **Matrix storage order**: Assimp uses **row-major** matrix storage. VisuTwin Canvas uses **column-major** (OpenGL convention). Convert when copying:

```cpp
Matrix4 convertMatrix(const aiMatrix4x4& m) {
    // aiMatrix4x4 is row-major, Matrix4 is column-major
    return Matrix4(
        m.a1, m.b1, m.c1, m.d1,  // column 0
        m.a2, m.b2, m.c2, m.d2,  // column 1
        m.a3, m.b3, m.c3, m.d3,  // column 2
        m.a4, m.b4, m.c4, m.d4   // column 3
    );
}
```

---

## 7. Material Conversion to PBR

### 7.1 PBR Material Detection Strategy

Assimp materials come from diverse sources. The conversion strategy depends on the source format:

```cpp
std::shared_ptr<StandardMaterial> convertMaterial(const aiMaterial* aiMat,
                                                   const aiScene* scene,
                                                   const std::string& basePath,
                                                   GraphicsDevice& device)
{
    auto material = std::make_shared<StandardMaterial>();

    // Step 1: Check if material is natively PBR
    int shadingModel = 0;
    aiGetMaterialInteger(aiMat, AI_MATKEY_SHADING_MODEL, &shadingModel);

    if (shadingModel == aiShadingMode_PBR_BRDF) {
        convertPbrMaterial(aiMat, scene, basePath, device, *material);
    } else {
        convertLegacyMaterial(aiMat, scene, basePath, device, *material);
    }

    return material;
}
```

### 7.2 Native PBR Material Extraction (glTF, FBX with PBR)

When `aiShadingMode_PBR_BRDF` is detected:

```cpp
void convertPbrMaterial(const aiMaterial* aiMat, const aiScene* scene,
                         const std::string& basePath, GraphicsDevice& device,
                         StandardMaterial& material)
{
    // Base color
    aiColor4D baseColor(1.0f, 1.0f, 1.0f, 1.0f);
    aiGetMaterialColor(aiMat, AI_MATKEY_BASE_COLOR, &baseColor);
    material.setDiffuse(Color(baseColor.r, baseColor.g, baseColor.b, baseColor.a));

    // Base color texture (aiTextureType_BASE_COLOR or aiTextureType_DIFFUSE)
    loadTexture(aiMat, aiTextureType_BASE_COLOR, scene, basePath, device,
                [&](Texture* tex) { material.setDiffuseMap(tex); });

    // Metallic factor
    float metallic = 0.0f;
    aiGetMaterialFloat(aiMat, AI_MATKEY_METALLIC_FACTOR, &metallic);
    material.setMetalness(metallic);
    material.setUseMetalness(true);

    // Roughness factor
    float roughness = 1.0f;
    aiGetMaterialFloat(aiMat, AI_MATKEY_ROUGHNESS_FACTOR, &roughness);
    // StandardMaterial uses gloss = 1.0 - roughness
    material.setGloss(1.0f - roughness);
    material.setGlossInvert(false);  // gloss is already inverted from roughness

    // Metallic-roughness texture (glTF packs metallic in B, roughness in G)
    // This texture type is format-specific
    loadTexture(aiMat, aiTextureType_UNKNOWN, scene, basePath, device,
                [&](Texture* tex) {
                    material.setMetalnessMap(tex);  // Engine needs to handle channel split
                    material.setGlossMap(tex);
                });

    // Normal map
    loadTexture(aiMat, aiTextureType_NORMALS, scene, basePath, device,
                [&](Texture* tex) { material.setNormalMap(tex); });

    // Emissive
    aiColor3D emissive(0.0f, 0.0f, 0.0f);
    aiGetMaterialColor(aiMat, AI_MATKEY_COLOR_EMISSIVE, &emissive);
    material.setEmissive(Color(emissive.r, emissive.g, emissive.b, 1.0f));

    float emissiveIntensity = 1.0f;
    aiGetMaterialFloat(aiMat, AI_MATKEY_EMISSIVE_INTENSITY, &emissiveIntensity);
    material.setEmissiveIntensity(emissiveIntensity);

    loadTexture(aiMat, aiTextureType_EMISSIVE, scene, basePath, device,
                [&](Texture* tex) { material.setEmissiveMap(tex); });

    // Ambient occlusion
    loadTexture(aiMat, aiTextureType_LIGHTMAP, scene, basePath, device,
                [&](Texture* tex) { material.setAoMap(tex); });
    // Note: glTF stores AO in aiTextureType_LIGHTMAP

    // Opacity
    float opacity = 1.0f;
    aiGetMaterialFloat(aiMat, AI_MATKEY_OPACITY, &opacity);
    material.setOpacity(opacity);

    loadTexture(aiMat, aiTextureType_OPACITY, scene, basePath, device,
                [&](Texture* tex) { material.setOpacityMap(tex); });
}
```

### 7.3 Legacy Material Conversion (Phong/Lambert/Blinn to PBR)

When the shading model is NOT PBR, convert manually using established heuristics:

```cpp
void convertLegacyMaterial(const aiMaterial* aiMat, const aiScene* scene,
                            const std::string& basePath, GraphicsDevice& device,
                            StandardMaterial& material)
{
    // Diffuse -> Base Color
    aiColor4D diffuse(0.8f, 0.8f, 0.8f, 1.0f);
    aiGetMaterialColor(aiMat, AI_MATKEY_COLOR_DIFFUSE, &diffuse);
    material.setDiffuse(Color(diffuse.r, diffuse.g, diffuse.b, diffuse.a));

    loadTexture(aiMat, aiTextureType_DIFFUSE, scene, basePath, device,
                [&](Texture* tex) { material.setDiffuseMap(tex); });

    // Shininess -> Roughness
    // Phong shininess (Ns) range: [0, 1000+]
    // PBR roughness: [0, 1], where 0 = perfectly smooth, 1 = fully rough
    float shininess = 0.0f;
    aiGetMaterialFloat(aiMat, AI_MATKEY_SHININESS, &shininess);
    float roughness = 1.0f;
    if (shininess > 0.0f) {
        // Common conversion formula: roughness = sqrt(2 / (shininess + 2))
        // Alternative simpler formula from tinyobjloader research:
        //   roughness = sqrt(shininess / 1000.0)  (then invert)
        // Using the physically-motivated formula:
        roughness = std::sqrt(2.0f / (shininess + 2.0f));
    }
    material.setGloss(1.0f - roughness);
    material.setGlossInvert(false);

    // Specular -> Metalness heuristic
    // A rough heuristic: high specular luminance + low diffuse luminance = metallic
    aiColor3D specular(0.0f, 0.0f, 0.0f);
    aiGetMaterialColor(aiMat, AI_MATKEY_COLOR_SPECULAR, &specular);

    float specLum = 0.2126f * specular.r + 0.7152f * specular.g + 0.0722f * specular.b;
    float diffLum = 0.2126f * diffuse.r + 0.7152f * diffuse.g + 0.0722f * diffuse.b;

    float metalness = 0.0f;
    if (specLum > 0.5f && diffLum < 0.3f) {
        metalness = std::clamp(specLum, 0.0f, 1.0f);
        // For metallic materials, base color should come from specular
        material.setDiffuse(Color(specular.r, specular.g, specular.b, diffuse.a));
    }
    material.setMetalness(metalness);
    material.setUseMetalness(true);

    // Emissive
    aiColor3D emissive(0.0f, 0.0f, 0.0f);
    aiGetMaterialColor(aiMat, AI_MATKEY_COLOR_EMISSIVE, &emissive);
    material.setEmissive(Color(emissive.r, emissive.g, emissive.b, 1.0f));
    loadTexture(aiMat, aiTextureType_EMISSIVE, scene, basePath, device,
                [&](Texture* tex) { material.setEmissiveMap(tex); });

    // Normal map: check both NORMALS and HEIGHT types
    // OBJ bump maps come as aiTextureType_HEIGHT, actual normal maps as NORMALS
    if (!loadTexture(aiMat, aiTextureType_NORMALS, scene, basePath, device,
                     [&](Texture* tex) { material.setNormalMap(tex); })) {
        loadTexture(aiMat, aiTextureType_HEIGHT, scene, basePath, device,
                    [&](Texture* tex) { material.setNormalMap(tex); });
        // Note: HEIGHT maps are height/bump maps, not normal maps.
        // Ideally convert to normal map, or use parallax mapping.
        // For simplicity, treat as normal map with reduced bumpiness.
        material.setBumpiness(0.5f);
    }

    // Opacity
    float opacity = 1.0f;
    aiGetMaterialFloat(aiMat, AI_MATKEY_OPACITY, &opacity);
    material.setOpacity(opacity);
    loadTexture(aiMat, aiTextureType_OPACITY, scene, basePath, device,
                [&](Texture* tex) { material.setOpacityMap(tex); });

    // Ambient Occlusion
    loadTexture(aiMat, aiTextureType_AMBIENT, scene, basePath, device,
                [&](Texture* tex) { material.setAoMap(tex); });
    // Note: Many formats store AO as ambient texture
}
```

### 7.4 Complete aiTextureType Mapping Reference

| aiTextureType | PBR Property | Notes |
|---------------|-------------|-------|
| `aiTextureType_DIFFUSE` | Base color map | Most common |
| `aiTextureType_BASE_COLOR` | Base color map | PBR-specific (glTF) |
| `aiTextureType_SPECULAR` | (use for roughness heuristic) | Legacy Phong |
| `aiTextureType_NORMALS` | Normal map | Actual tangent-space normal map |
| `aiTextureType_NORMAL_CAMERA` | Normal map | Alternative key (some formats) |
| `aiTextureType_HEIGHT` | Normal/bump map | OBJ bump maps land here |
| `aiTextureType_EMISSIVE` | Emissive map | Standard |
| `aiTextureType_EMISSION_COLOR` | Emissive map | PBR alternative |
| `aiTextureType_SHININESS` | Roughness (inverted) | Legacy Phong map_Ns |
| `aiTextureType_OPACITY` | Opacity/alpha map | Standard |
| `aiTextureType_LIGHTMAP` | AO map | glTF stores AO here |
| `aiTextureType_AMBIENT` | AO map | OBJ ambient map |
| `aiTextureType_AMBIENT_OCCLUSION` | AO map | PBR-specific |
| `aiTextureType_METALNESS` | Metallic map | PBR-specific |
| `aiTextureType_DIFFUSE_ROUGHNESS` | Roughness map | PBR-specific |
| `aiTextureType_REFLECTION` | Environment map | Cubemap reflection |
| `aiTextureType_DISPLACEMENT` | Displacement map | Tessellation |
| `aiTextureType_UNKNOWN` | Metallic-roughness (packed) | glTF combined MR texture |
| `aiTextureType_SHEEN` | Sheen map | PBR extension |
| `aiTextureType_CLEARCOAT` | Clearcoat map | PBR extension |
| `aiTextureType_TRANSMISSION` | Transmission map | PBR extension |

### 7.5 Texture Loading from Assimp

Assimp textures can be either external file references or embedded (inline) textures:

```cpp
bool loadTexture(const aiMaterial* mat, aiTextureType type,
                  const aiScene* scene, const std::string& basePath,
                  GraphicsDevice& device,
                  std::function<void(Texture*)> setter)
{
    aiString texPath;
    if (aiGetMaterialTexture(mat, type, 0, &texPath) != AI_SUCCESS)
        return false;

    std::string path = texPath.C_Str();
    if (path.empty())
        return false;

    // Check for embedded texture (path starts with '*')
    if (path[0] == '*') {
        int texIndex = std::atoi(path.c_str() + 1);
        if (texIndex >= 0 && texIndex < static_cast<int>(scene->mNumTextures)) {
            const aiTexture* aiTex = scene->mTextures[texIndex];
            if (aiTex->mHeight == 0) {
                // Compressed format (PNG, JPEG, etc.) -- decode with stb_image
                int w, h, channels;
                auto* data = stbi_load_from_memory(
                    reinterpret_cast<const unsigned char*>(aiTex->pcData),
                    aiTex->mWidth,  // mWidth = byte size when mHeight == 0
                    &w, &h, &channels, 4);
                if (data) {
                    // Create texture from decoded RGBA data
                    // ... (use existing Texture creation API)
                    stbi_image_free(data);
                }
            } else {
                // Uncompressed RGBA texture (mWidth x mHeight)
                // aiTex->pcData is aiTexel* (ARGB8888)
                // Convert to RGBA and create texture
            }
        }
        return true;
    }

    // External texture file
    std::string fullPath = basePath + "/" + path;
    // Load using stb_image or existing texture loading pipeline
    // ... (reuse GlbParser's texture loading approach)

    return true;
}
```

---

## 8. Performance Considerations

### 8.1 Memory Management

**Assimp::Importer owns the aiScene**: The `Assimp::Importer` object owns the `aiScene` and all data within it. When the `Importer` is destroyed, all scene data is freed. You must copy all needed data (vertices, indices, materials, textures) before the Importer goes out of scope.

```cpp
// CORRECT: Copy data, then let Importer die
std::unique_ptr<GlbContainerResource> loadModel(const std::string& path, ...) {
    Assimp::Importer importer;
    const aiScene* scene = importer.ReadFile(path, flags);
    if (!scene) return nullptr;

    auto container = std::make_unique<GlbContainerResource>();
    // Copy all mesh data, materials, textures into container
    processNode(scene->mRootNode, scene, *container, ...);

    return container;
    // importer destructor frees aiScene here -- safe because we copied everything
}
```

**Peak memory**: For a 380 MB OBJ file (8M vertices), Assimp peak memory was reported at ~29 GB before optimizations (issue #944). Post-optimization patches reduced this to ~1.7 GB. Assimp 6.x has improved memory allocation, but large files (>1M triangles) still consume significant memory during import.

**Recommendation for large files**:
```cpp
importer.SetPropertyBool(AI_CONFIG_FAVOUR_SPEED, true);
// Skip non-essential data
importer.SetPropertyInteger(AI_CONFIG_PP_RVC_FLAGS,
    aiComponent_COLORS |        // Skip vertex colors if unused
    aiComponent_CAMERAS |       // Skip cameras
    aiComponent_LIGHTS);        // Skip lights
// ... then add aiProcess_RemoveComponent to flags
```

### 8.2 Threading

**Thread safety rules**:
1. Each thread must use its own `Assimp::Importer` instance. The C++ API is NOT thread-safe for shared instances.
2. `Assimp::Importer` construction is expensive (~1ms). Reuse instances per thread via thread-local storage.
3. Custom IO handlers (`Assimp::IOSystem`) must be thread-safe if shared across threads.
4. Custom log streams must be thread-safe.
5. Reading from the imported `aiScene` is safe from multiple threads (read-only access).

```cpp
// Thread-safe pattern for background loading
std::future<std::unique_ptr<GlbContainerResource>> loadModelAsync(
    const std::string& path, unsigned int flags,
    std::shared_ptr<GraphicsDevice> device)
{
    return std::async(std::launch::async, [path, flags, device]() {
        // Thread-local Importer (each thread gets its own)
        thread_local Assimp::Importer importer;

        const aiScene* scene = importer.ReadFile(path, flags);
        if (!scene || scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE) {
            spdlog::error("Assimp: {}", importer.GetErrorString());
            return std::unique_ptr<GlbContainerResource>(nullptr);
        }

        auto container = std::make_unique<GlbContainerResource>();
        // ... process scene (no GPU calls here!)
        return container;
    });
}
```

**Critical**: Do NOT create GPU resources (Metal buffers, textures) on the background thread. Extract CPU-side data (vertex arrays, index arrays, image bytes) on the background thread, then create GPU resources on the main/render thread.

### 8.3 Import Performance

Typical import times (M1 MacBook Pro, Assimp 6.0.x):

| Model Size | Format | Time (no post-process) | Time (full post-process) |
|-----------|--------|----------------------|-------------------------|
| 10K tris | OBJ | <10ms | ~20ms |
| 100K tris | OBJ | ~50ms | ~150ms |
| 1M tris | OBJ | ~500ms | ~2s |
| 100K tris | FBX | ~100ms | ~250ms |
| 100K tris | glTF | ~30ms | ~100ms |
| 100K tris | Collada | ~80ms | ~200ms |

[ESTIMATE -- actual times vary significantly by model complexity, material count, and system load]

### 8.4 Avoiding Redundant Processing

If the same model is loaded multiple times, consider:
1. **Export to a binary cache format** after first Assimp import
2. **Assimp's native binary format** (.assbin): `Assimp::Exporter::Export(scene, "assbin", cachePath)` -- fast reload (~5x faster than re-importing)
3. **Custom binary serialization** of your engine's `GlbContainerResource` -- best performance since no format conversion needed

---

## 9. Common Pitfalls

### 9.1 Coordinate System Mismatches

Assimp normalizes to a **right-handed Y-up** system (OpenGL convention). However:

- **Metal uses left-handed** clip space (Z goes from 0 to 1, not -1 to 1)
- **Metal NDC**: X right, Y up, Z into screen [0,1]
- **Assimp default**: X right, Y up, Z towards viewer (right-handed)

In practice, the Y-up convention matches between Assimp and VisuTwin Canvas. The handedness difference affects only the depth range, which is handled by the projection matrix (already using `perspectiveFovLHReverseZ` in VisuTwin). No additional coordinate conversion is typically needed beyond `aiProcess_FlipUVs`.

If you need explicit left-handed conversion:
```cpp
// NOT recommended -- handle handedness in projection matrix instead
// aiProcess_MakeLeftHanded | aiProcess_FlipUVs | aiProcess_FlipWindingOrder
// Equivalent to: aiProcess_ConvertToLeftHanded
```

### 9.2 Normal Map vs Bump Map Confusion

Different formats store normal information under different texture types:

- OBJ `bump` -> `aiTextureType_HEIGHT` (this is a height/bump map, NOT a normal map)
- OBJ `map_Kn` -> `aiTextureType_NORMALS` (actual normal map)
- Collada `<bump>` -> `aiTextureType_HEIGHT`
- glTF `normalTexture` -> `aiTextureType_NORMALS`

**Always check both `aiTextureType_NORMALS` and `aiTextureType_HEIGHT`**. If only HEIGHT is present, it's likely a normal map mislabeled by the exporter (common in OBJ workflow). Inspect the texture data: if it has the characteristic blue-purple appearance of a normal map (B channel dominant), treat it as a normal map.

### 9.3 Embedded Textures

Some formats (FBX, glTF/GLB) embed textures inline. Assimp stores these in `aiScene::mTextures[]`. Texture paths starting with `*` followed by an index (e.g., `*0`, `*1`) reference embedded textures. The `aiTexture::mWidth` field has dual meaning:
- If `mHeight == 0`: `mWidth` is the **byte size** of compressed data (PNG/JPEG)
- If `mHeight > 0`: `mWidth x mHeight` is the uncompressed ARGB8888 resolution

### 9.4 Mesh Splitting Surprises

Post-processing flags like `aiProcess_SortByPType` and `aiProcess_SplitLargeMeshes` can increase the mesh count. Code that assumes a 1:1 mapping between source file objects and `aiMesh` instances will break. Always iterate `aiScene::mNumMeshes` and handle variable counts.

### 9.5 FBX Pre-Rotation/Post-Rotation Nodes

FBX files often have extra nodes for pivot points (`_$AssimpFbx$_PreRotation`, `_$AssimpFbx$_Rotation`, etc.). These are needed for correct animation but clutter the hierarchy. Options:
- `AI_CONFIG_IMPORT_FBX_PRESERVE_PIVOTS = false`: Removes pivot nodes (may break animation)
- `aiProcess_OptimizeGraph`: Collapses unnecessary pivot nodes that have no animation

### 9.6 Material Index 0 Fallback

If a mesh has no material assignment, Assimp sets `mMaterialIndex = 0` and creates a default white material at index 0. Always check if `scene->mNumMaterials > 0` before accessing materials.

### 9.7 Winding Order

Assimp uses **counter-clockwise** (CCW) winding order by default. Metal's default front-face winding is CCW (`MTLWindingCounterClockwise`). No change needed for VisuTwin Canvas, which uses CCW front faces. If models appear inside-out, the source file may have CW winding -- `aiProcess_FlipWindingOrder` can fix this, but only apply it selectively.

### 9.8 Assimp vs Existing Loaders: Overlap Consideration

VisuTwin Canvas already has:
- **GlbParser**: Full GLB/glTF 2.0 support with Draco decompression, PBR materials, embedded textures, node hierarchy. This is the primary production loader.
- **tinyobjloader**: Research completed for OBJ+MTL loading (see obj-mtl-loader-research.md).

**Recommendation**: Use Assimp **only** for formats not covered by dedicated loaders:
- **Collada (.dae)**: No existing loader. Assimp is the best option.
- **FBX (.fbx)**: No existing loader. Assimp is the only practical C++ option (Autodesk SDK is heavy).
- **STL (.stl)**: No existing loader. Simple enough for a custom parser, but Assimp handles it trivially.
- **OBJ (.obj)**: Consider keeping tinyobjloader for OBJ (lighter, faster, PBR MTL extensions better supported) and using Assimp as fallback for complex OBJ features (curves, free-form geometry).
- **glTF/GLB**: Keep GlbParser as the primary loader. It has Draco support, embedded texture handling, and direct mapping to VisuTwin's data structures.

### 9.9 Version-Specific Issues

- **Assimp 6.0.x**: Vertex counts may differ from 5.4.x for the same model (issue #6367). Post-processing optimizations were revised in 6.0. If migrating from 5.x, verify visual output.
- **FBX animation timing**: FBX time calculation was fixed in 6.0 for some cases, but may still produce different animation speeds compared to 5.x.
- **Security**: Multiple CVEs were fixed in 2025 releases (heap buffer overflows in various importers). Always use the latest patched version.

---

## 10. Integration Architecture for VisuTwin Canvas

### 10.1 Proposed Class Design

Create `AssimpParser` following the same pattern as `GlbParser`:

```
canvas/engine/framework/parsers/
  +-- glbParser.h/cpp              (existing)
  +-- glbContainerResource.h/cpp   (existing, reuse for Assimp output)
  +-- assimpParser.h               (new)
  +-- assimpParser.cpp             (new)
```

### 10.2 Header Design

```cpp
// assimpParser.h
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include "framework/parsers/glbContainerResource.h"

namespace visutwin::canvas
{
    class GraphicsDevice;

    class AssimpParser
    {
    public:
        struct Options {
            bool flipUVs = true;           // Metal needs top-left UV origin
            bool generateSmoothNormals = true;
            float smoothingAngle = 80.0f;  // Degrees
            bool calcTangents = true;
            bool optimizeMeshes = true;
            bool optimizeGraph = false;    // Off by default (Collada issues)
            bool preTransformVertices = false;
            float globalScale = 1.0f;      // 1.0 = no scaling
            bool preserveHierarchy = true;
            bool flipYZ = false;           // Manual Z-up to Y-up if needed
        };

        /// Parse a 3D model file (OBJ, DAE, FBX, STL, etc.)
        static std::unique_ptr<GlbContainerResource> parse(
            const std::string& path,
            const std::shared_ptr<GraphicsDevice>& device,
            const Options& options = {});

        /// Parse from an in-memory buffer
        static std::unique_ptr<GlbContainerResource> parseFromMemory(
            const std::uint8_t* data, std::size_t length,
            const std::shared_ptr<GraphicsDevice>& device,
            const std::string& formatHint = "",    // e.g., "obj", "dae", "stl"
            const Options& options = {});

        /// Query supported file extensions
        static std::vector<std::string> supportedExtensions();
    };
}
```

### 10.3 Implementation Skeleton

```cpp
// assimpParser.cpp
#include "assimpParser.h"

#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>

#include "core/shape/boundingBox.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/texture.h"
#include "platform/graphics/vertexFormat.h"
#include "scene/materials/standardMaterial.h"
#include "spdlog/spdlog.h"
#include "stb_image.h"

namespace visutwin::canvas
{
namespace
{
    unsigned int buildProcessFlags(const AssimpParser::Options& opts) {
        unsigned int flags =
            aiProcess_Triangulate |
            aiProcess_JoinIdenticalVertices |
            aiProcess_ImproveCacheLocality |
            aiProcess_RemoveRedundantMaterials |
            aiProcess_FindDegenerates |
            aiProcess_FindInvalidData |
            aiProcess_GenUVCoords |
            aiProcess_SortByPType |
            aiProcess_GenBoundingBoxes;

        if (opts.flipUVs)
            flags |= aiProcess_FlipUVs;
        if (opts.generateSmoothNormals)
            flags |= aiProcess_GenSmoothNormals;
        else
            flags |= aiProcess_GenNormals;
        if (opts.calcTangents)
            flags |= aiProcess_CalcTangentSpace;
        if (opts.optimizeMeshes)
            flags |= aiProcess_OptimizeMeshes;
        if (opts.optimizeGraph)
            flags |= aiProcess_OptimizeGraph;
        if (opts.preTransformVertices)
            flags |= aiProcess_PreTransformVertices;
        if (opts.globalScale != 1.0f)
            flags |= aiProcess_GlobalScale;

        return flags;
    }

    void configureImporter(Assimp::Importer& importer,
                           const AssimpParser::Options& opts) {
        importer.SetPropertyFloat(AI_CONFIG_PP_GSN_MAX_SMOOTHING_ANGLE,
                                  opts.smoothingAngle);
        importer.SetPropertyFloat(AI_CONFIG_PP_CT_MAX_SMOOTHING_ANGLE, 45.0f);

        if (opts.globalScale != 1.0f)
            importer.SetPropertyFloat(AI_CONFIG_GLOBAL_SCALE_FACTOR_KEY,
                                      opts.globalScale);
        if (opts.preTransformVertices && opts.preserveHierarchy)
            importer.SetPropertyBool(AI_CONFIG_PP_PTV_KEEP_HIERARCHY, true);
    }

    // Vertex layout: 14 floats matching isosurfaceMeshBridge / GlbParser
    // [px, py, pz, nx, ny, nz, u, v, tx, ty, tz, tw, u1, v1]
    struct PackedVertex {
        float px, py, pz;
        float nx, ny, nz;
        float u, v;
        float tx, ty, tz, tw;
        float u1, v1;
    };

    std::shared_ptr<Mesh> convertMesh(const aiMesh* aiMesh,
                                       const std::shared_ptr<GraphicsDevice>& device) {
        if (aiMesh->mPrimitiveTypes != aiPrimitiveType_TRIANGLE)
            return nullptr;

        const unsigned int vertexCount = aiMesh->mNumVertices;
        std::vector<PackedVertex> vertices(vertexCount);

        for (unsigned int i = 0; i < vertexCount; ++i) {
            auto& v = vertices[i];

            // Position (always present)
            v.px = aiMesh->mVertices[i].x;
            v.py = aiMesh->mVertices[i].y;
            v.pz = aiMesh->mVertices[i].z;

            // Normal
            if (aiMesh->mNormals) {
                v.nx = aiMesh->mNormals[i].x;
                v.ny = aiMesh->mNormals[i].y;
                v.nz = aiMesh->mNormals[i].z;
            }

            // UV channel 0
            if (aiMesh->mTextureCoords[0]) {
                v.u = aiMesh->mTextureCoords[0][i].x;
                v.v = aiMesh->mTextureCoords[0][i].y;
            }

            // Tangent
            if (aiMesh->mTangents) {
                v.tx = aiMesh->mTangents[i].x;
                v.ty = aiMesh->mTangents[i].y;
                v.tz = aiMesh->mTangents[i].z;
                // Compute handedness from bitangent
                if (aiMesh->mBitangents) {
                    aiVector3D cross = aiMesh->mNormals[i] ^ aiMesh->mTangents[i];
                    float dot = cross * aiMesh->mBitangents[i];
                    v.tw = (dot < 0.0f) ? -1.0f : 1.0f;
                } else {
                    v.tw = 1.0f;
                }
            }

            // UV channel 1
            if (aiMesh->mTextureCoords[1]) {
                v.u1 = aiMesh->mTextureCoords[1][i].x;
                v.v1 = aiMesh->mTextureCoords[1][i].y;
            }
        }

        // Build index buffer
        std::vector<uint32_t> indices;
        indices.reserve(aiMesh->mNumFaces * 3);
        for (unsigned int f = 0; f < aiMesh->mNumFaces; ++f) {
            const aiFace& face = aiMesh->mFaces[f];
            if (face.mNumIndices == 3) {
                indices.push_back(face.mIndices[0]);
                indices.push_back(face.mIndices[1]);
                indices.push_back(face.mIndices[2]);
            }
        }

        // Create Mesh using engine API
        // ... (same pattern as GlbParser)

        return mesh;
    }

} // anonymous namespace

// ... rest of implementation
} // namespace visutwin::canvas
```

### 10.4 GlbContainerResource Compatibility

The existing `GlbContainerResource` has no `meshPayloadCount()` accessor (noted in OBJ loader research). To track payload indices, use a local counter variable:

```cpp
size_t meshPayloadCounter = 0;
// In traversal:
container.addMeshPayload(payload);
nodePayload.meshPayloadIndices.push_back(meshPayloadCounter++);
```

Alternatively, add the accessor to `GlbContainerResource`:
```cpp
size_t meshPayloadCount() const { return _meshPayloads.size(); }
```

### 10.5 Format-Specific Option Presets

```cpp
// For CAD models (STEP exported as DAE/STL)
AssimpParser::Options cadOptions{
    .flipUVs = true,
    .generateSmoothNormals = true,
    .smoothingAngle = 30.0f,     // Preserve hard edges
    .calcTangents = false,       // No textures typically
    .optimizeMeshes = true,
    .globalScale = 0.001f,       // mm to meters
};

// For animated characters (FBX/DAE)
AssimpParser::Options characterOptions{
    .flipUVs = true,
    .generateSmoothNormals = true,
    .smoothingAngle = 80.0f,
    .calcTangents = true,
    .optimizeMeshes = false,     // Don't merge skinned meshes
    .optimizeGraph = false,      // Preserve skeleton
    .preTransformVertices = false, // Preserve hierarchy for animation
};

// For static environment props
AssimpParser::Options propOptions{
    .flipUVs = true,
    .generateSmoothNormals = true,
    .smoothingAngle = 60.0f,
    .calcTangents = true,
    .optimizeMeshes = true,
    .optimizeGraph = true,       // Simplify hierarchy
    .preTransformVertices = true, // Flatten for batching
};
```

---

## 11. References

### Official Documentation & Source
1. [Assimp GitHub Repository](https://github.com/assimp/assimp) -- Source code, issues, releases
2. [Assimp postprocess.h Reference](https://assimp.sourceforge.net/lib_html/postprocess_8h.html) -- All post-processing flag documentation
3. [Assimp material.h Source](https://github.com/assimp/assimp/blob/master/include/assimp/material.h) -- Material system API, all AI_MATKEY_* definitions
4. [Assimp Data Structures Documentation](https://documentation.help/assimp/data.html) -- aiScene, aiNode, aiMesh reference
5. [Assimp config.h.in Source](https://github.com/assimp/assimp/blob/master/include/assimp/config.h.in) -- All AI_CONFIG_* configuration properties
6. [Assimp scene.h Source](https://github.com/assimp/assimp/blob/master/include/assimp/scene.h) -- Scene graph structure

### vcpkg Integration
7. [vcpkg Assimp Package](https://vcpkg.io/en/package/assimp.html) -- Version, dependencies, installation
8. [vcpkg Assimp Port Explorer](https://vcpkg.link/ports/assimp) -- Port details, dependencies
9. [vcpkg Manifest Mode Documentation](https://learn.microsoft.com/en-us/vcpkg/concepts/manifest-mode)
10. [Assimp vcpkg Build Failure Issue #47105](https://github.com/microsoft/vcpkg/issues/47105) -- x64-windows build failure (fixed in 6.0.3+)

### PBR Material Handling
11. [Generic PBR Materials Handling Issue #3949](https://github.com/assimp/assimp/issues/3949) -- PBR property standardization discussion
12. [How to Detect if PBR is Enabled Issue #4424](https://github.com/assimp/assimp/issues/4424) -- PBR detection strategy, PR #4440
13. [Coercing Assimp into Reading OBJ PBR Materials](https://scylardor.fr/2021/05/21/coercing-assimp-into-reading-obj-pbr-materials/) -- Workarounds for OBJ PBR loading
14. [OBJ+MTL PBR Support Issue #5254](https://github.com/assimp/assimp/issues/5254) -- PBR MTL extension support status
15. [Assimp PBR Texture Types (Khronos Forum)](https://community.khronos.org/t/in-assimp-what-are-the-roughness-and-metallic-maps-called/108653)

### Coordinate Systems & Hierarchy
16. [Collada Coordinate Transform Issue #1463](https://github.com/assimp/assimp/issues/1463) -- OptimizeGraph breaks Collada Z_UP conversion
17. [Assimp DAE Axis Swap Discussion (SourceForge)](https://sourceforge.net/p/assimp/discussion/817653/thread/2f13d038/) -- Z-up vs Y-up handling
18. [PreTransformVertices Performance Discussion](https://assimp-discussions.narkive.com/NBWJsN4o/why-aiprocess-pretransformvertices-is-giving-me-a-huge-boost-in-performance)
19. [Mesh Name Lost with PreTransformVertices Issue #1185](https://github.com/assimp/assimp/issues/1185)

### Performance & Memory
20. [Large Model Memory Issues #944](https://github.com/assimp/assimp/issues/944) -- 29GB peak for 8M vertex OBJ
21. [Assimp Threading Documentation](https://documentation.help/assimp/threading.html) -- Thread safety rules
22. [Memory Leak in MemoryIOSystem Issue #5933](https://github.com/assimp/assimp/issues/5933)
23. [Pthreads in Assimp 5.3.0 with vcpkg Issue #5533](https://github.com/assimp/assimp/issues/5533)

### STL Format
24. [STL ASCII vs Binary Import Difference Issue #2064](https://github.com/assimp/assimp/issues/2064)

### Tutorials & Integration Guides
25. [LearnOpenGL: Assimp](https://learnopengl.com/Model-Loading/Assimp) -- Beginner-friendly introduction
26. [LearnOpenGL: Model Loading](https://learnopengl.com/Model) -- Complete model loading pipeline
27. [LWJGL 3D Game Development: Assimp Chapter](https://lwjglgamedev.gitbooks.io/3d-game-development-with-lwjgl/content/chapter27/chapter27.html) -- Scene hierarchy traversal
28. [OGLdev Tutorial 38: Skeletal Animation with Assimp](https://www.ogldev.org/www/tutorial38/tutorial38.html)

### Cross-References (VisuTwin Canvas Research)
29. `viz/research/obj-mtl-loader-research.md` -- tinyobjloader integration, Phong-to-PBR conversion formulas, 14-float vertex layout
30. `canvas/engine/framework/parsers/glbParser.cpp` -- Reference implementation for GlbContainerResource population
31. `canvas/engine/scene/materials/standardMaterial.h` -- Target PBR material interface

### Assimp Versions & Security
32. [Assimp Releases](https://github.com/assimp/assimp/releases) -- All release notes and changelogs
33. [Vertex Count Difference v5.4 vs v6.0 Issue #6367](https://github.com/assimp/assimp/issues/6367)
