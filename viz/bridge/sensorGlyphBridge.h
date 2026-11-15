//
// Bridge: vis::SensorDataSet -> positioned engine glyphs (sphere, arrow, cylinder).
//
// Converts sensor readings into color-coded meshes via the same engine bridge
// pattern as tubeMeshBridge.h and isosurfaceMeshBridge.h.
//
// Three glyph types:
//   Sphere   — icosphere for scalar data (temperature, pressure)
//   Arrow    — oriented shaft+cone for vector data (wind, current)
//   Cylinder — vertical pin marker for location-based scalars
//
// Vertex layout: 14-float standard (56 bytes), same as isosurfaceMeshBridge.
// Color is set per-material (one StandardMaterial per sensor), not per-vertex,
// because each sensor may change color independently during temporal animation.
//
// Positions are in field-local coordinates.  For globe rendering, the caller
// transforms positions to camera-relative via geoFieldBridge before placing
// entities in the scene graph.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <vector>

#include "../nodes/sensorDataNode.h"
#include "../data/transferFunction.h"

#include "core/math/color.h"
#include "core/math/matrix4.h"
#include "core/math/vector3.h"
#include "core/shape/boundingBox.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/indexBuffer.h"
#include "platform/graphics/vertexBuffer.h"
#include "platform/graphics/vertexFormat.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "scene/materials/standardMaterial.h"

namespace vis
{
    /// Glyph shape for sensor visualization.
    enum class SensorGlyphType : uint8_t
    {
        Sphere,      ///< Icosphere for scalar data.
        Arrow,       ///< Oriented arrow for vector data.
        Cylinder     ///< Vertical pin marker.
    };

    /// Parameters for sensor glyph rendering.
    struct SensorGlyphParams
    {
        SensorGlyphType glyphType = SensorGlyphType::Sphere;
        float glyphScale = 1.0f;                ///< Base size in field-local units.
        TransferFunction1D transferFn;           ///< Value -> RGBA color mapping.
        float valueMin = 0.0f;                   ///< Maps to t=0 in transfer function.
        float valueMax = 1.0f;                   ///< Maps to t=1 in transfer function.
        float arrowLengthScale = 1.0f;           ///< Length multiplier for vector glyphs.
        int sphereSubdivisions = 2;              ///< Icosphere detail (0=20 tris, 1=80, 2=320).
        int arrowSegments = 8;                   ///< Circumferential resolution of arrow shaft.
        bool scaleByMagnitude = true;            ///< Vector glyphs: scale arrow by |value|.
        float metalness = 0.0f;
        float gloss = 0.5f;
    };

    /// Result of creating sensor glyphs (non-instanced, one draw call per sensor).
    struct SensorGlyphResult
    {
        /// One mesh per sensor (geometry may be shared, but GPU buffers are per-sensor).
        std::vector<std::shared_ptr<visutwin::canvas::Mesh>> meshes;
        std::vector<std::shared_ptr<visutwin::canvas::StandardMaterial>> materials;
        std::vector<std::shared_ptr<visutwin::canvas::VertexBuffer>> vertexBuffers;
        std::vector<std::shared_ptr<visutwin::canvas::IndexBuffer>> indexBuffers;
    };

    /// Result of creating instanced sensor glyphs (single draw call for all sensors).
    ///
    /// All sensors share one mesh and one material. Per-instance transform and color
    /// are packed into an instance buffer bound at Metal buffer slot 5 and indexed
    /// by [[instance_id]] in the vertex shader (PC_FEATURE_INSTANCING).
    struct InstancedSensorGlyphResult
    {
        std::shared_ptr<visutwin::canvas::Mesh> mesh;                ///< Shared template geometry.
        std::shared_ptr<visutwin::canvas::StandardMaterial> material; ///< Shared material (instancing flag set).
        std::shared_ptr<visutwin::canvas::VertexBuffer> sharedVB;    ///< Template geometry vertex buffer.
        std::shared_ptr<visutwin::canvas::IndexBuffer> sharedIB;     ///< Template geometry index buffer.
        std::shared_ptr<visutwin::canvas::VertexBuffer> instanceBuffer; ///< Per-instance data (slot 5).
        int instanceCount = 0;
    };

    // ── Public API ───────────────────────────────────────────────────

    /// Compute the scalar magnitude for a sensor value based on its type.
    float sensorMagnitude(const Vec4f& value, SensorType type);

    /// Map a sensor value to a transfer function parameter t in [0,1].
    float sensorNormalize(float magnitude, float valueMin, float valueMax);

    /// Create engine meshes for all sensors in the dataset at the given time.
    ///
    /// Returns one Mesh + Material per sensor.  All sensors share the same glyph
    /// shape but each gets its own material (for independent color coding).
    ///
    /// Mesh positions are centered at origin.  The caller places each mesh in the
    /// scene by setting the entity's local transform to the sensor position.
    SensorGlyphResult createSensorGlyphs(
        const SensorDataSet& data,
        const double queryTime,
        const SensorGlyphParams& params,
        visutwin::canvas::GraphicsDevice* device);

    /// Update glyph colors for a new time step without recreating geometry.
    ///
    /// This is the fast path for temporal animation: samples all sensors at
    /// the new time, updates material colors via the transfer function, and
    /// returns the raw sampled values (for optional text display or logging).
    ///
    /// For vector sensors, the caller can use the returned values to update
    /// entity rotations (orient arrow along value direction).
    std::vector<Vec4f> updateSensorGlyphs(
        SensorGlyphResult& result,
        const SensorDataSet& data,
        const double queryTime,
        const SensorGlyphParams& params);

    /// Create instanced sensor glyphs — single draw call for all sensors.
    ///
    /// \param data          Sensor dataset with positions and values.
    /// \param queryTime     Time at which to sample sensor values.
    /// \param params        Glyph shape, size, transfer function, etc.
    /// \param device        Graphics device for GPU buffer creation.
    /// \param positionScale Scale factor applied to sensor positions (e.g., 10.0f).
    /// \param glyphEntityScale Uniform scale for each glyph entity (applied via model matrix).
    ///
    /// Returns a result with shared geometry + instance buffer.  The caller
    /// creates ONE MeshInstance and ONE entity (not one per sensor).
    InstancedSensorGlyphResult createInstancedSensorGlyphs(
        const SensorDataSet& data,
        const double queryTime,
        const SensorGlyphParams& params,
        visutwin::canvas::GraphicsDevice* device,
        const float positionScale = 1.0f,
        const float glyphEntityScale = 1.0f);

    /// Update instanced glyph colors for a new time step (fast path for temporal animation).
    ///
    /// Re-samples sensor values, recomputes transfer function colors, and updates
    /// only the color portion of each instance in the buffer.  Model matrices are
    /// preserved (positions don't change between time steps).
    std::vector<Vec4f> updateInstancedSensorGlyphs(
        InstancedSensorGlyphResult& result,
        const SensorDataSet& data,
        const double queryTime,
        const SensorGlyphParams& params);

    /// Create a MeshInstance for one sensor glyph, attached to a graph node.
    /// Caller owns the returned MeshInstance pointer.
    visutwin::canvas::MeshInstance* createSensorGlyphInstance(
        const SensorGlyphResult& glyphs,
        const size_t sensorIndex,
        visutwin::canvas::GraphNode* node = nullptr);

    /// Create a MeshInstance for instanced sensor glyphs.
    ///
    /// Returns a single MeshInstance with instancing data wired up (instance buffer
    /// at slot 5, instanceCount set).  The caller attaches this to one entity —
    /// the GPU draws all sensors in a single draw call.
    visutwin::canvas::MeshInstance* createInstancedSensorGlyphInstance(
        const InstancedSensorGlyphResult& glyphs,
        visutwin::canvas::GraphNode* node = nullptr);
}
