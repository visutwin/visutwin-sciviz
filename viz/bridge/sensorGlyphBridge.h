// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Bridge: vis::SensorDataSet -> engine glyph meshes (sphere, arrow, cylinder).
// Colour is per material, not per vertex, so each sensor can recolour independently over time.
// Positions are field-local; globe callers transform them via geoFieldBridge.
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
    enum class SensorGlyphType : uint8_t
    {
        Sphere,      ///< For scalar data.
        Arrow,       ///< For vector data.
        Cylinder     ///< Vertical pin marker.
    };

    struct SensorGlyphParams
    {
        SensorGlyphType glyphType = SensorGlyphType::Sphere;
        float glyphScale = 1.0f;                ///< Base size in field-local units.
        TransferFunction1D transferFn;
        float valueMin = 0.0f;                   ///< Maps to t=0 in transfer function.
        float valueMax = 1.0f;                   ///< Maps to t=1 in transfer function.
        float arrowLengthScale = 1.0f;
        int sphereSubdivisions = 2;              ///< Icosphere detail (0=20 tris, 1=80, 2=320).
        int arrowSegments = 8;
        bool scaleByMagnitude = true;            ///< Vector glyphs: scale arrow by |value|.
        float metalness = 0.0f;
        float gloss = 0.5f;
    };

    /// One draw call per sensor.
    struct SensorGlyphResult
    {
        std::vector<std::shared_ptr<visutwin::canvas::Mesh>> meshes;
        std::vector<std::shared_ptr<visutwin::canvas::StandardMaterial>> materials;
        std::vector<std::shared_ptr<visutwin::canvas::VertexBuffer>> vertexBuffers;
        std::vector<std::shared_ptr<visutwin::canvas::IndexBuffer>> indexBuffers;
    };

    /// One draw call for all sensors: shared mesh and material, with per-instance transform
    /// and colour in an instance buffer at Metal slot 5 (PC_FEATURE_INSTANCING).
    struct InstancedSensorGlyphResult
    {
        std::shared_ptr<visutwin::canvas::Mesh> mesh;
        std::shared_ptr<visutwin::canvas::StandardMaterial> material;
        std::shared_ptr<visutwin::canvas::VertexBuffer> sharedVB;
        std::shared_ptr<visutwin::canvas::IndexBuffer> sharedIB;
        std::shared_ptr<visutwin::canvas::VertexBuffer> instanceBuffer; ///< Slot 5.
        int instanceCount = 0;
    };

    /// Scalar magnitude of a sensor value according to its type.
    float sensorMagnitude(const Vec4f& value, SensorType type);

    /// Maps a magnitude to transfer-function t in [0, 1].
    float sensorNormalize(float magnitude, float valueMin, float valueMax);

    /// One mesh + material per sensor, centred at the origin; the caller positions each
    /// entity at its sensor.
    SensorGlyphResult createSensorGlyphs(
        const SensorDataSet& data,
        const double queryTime,
        const SensorGlyphParams& params,
        visutwin::canvas::GraphicsDevice* device);

    /// Recolours glyphs for a new time without rebuilding geometry; returns the sampled values
    /// (e.g. to re-orient arrows).
    std::vector<Vec4f> updateSensorGlyphs(
        SensorGlyphResult& result,
        const SensorDataSet& data,
        const double queryTime,
        const SensorGlyphParams& params);

    /// Instanced variant: the caller creates ONE MeshInstance and entity for all sensors.
    /// `positionScale` scales sensor positions; `glyphEntityScale` scales each glyph.
    InstancedSensorGlyphResult createInstancedSensorGlyphs(
        const SensorDataSet& data,
        const double queryTime,
        const SensorGlyphParams& params,
        visutwin::canvas::GraphicsDevice* device,
        const float positionScale = 1.0f,
        const float glyphEntityScale = 1.0f);

    /// Re-uploads only the instance colours; the model matrices are kept. The colours stay as
    /// they were if the instance buffer has no CPU copy.
    std::vector<Vec4f> updateInstancedSensorGlyphs(
        InstancedSensorGlyphResult& result,
        const SensorDataSet& data,
        const double queryTime,
        const SensorGlyphParams& params);

    /// Caller owns the returned MeshInstance.
    visutwin::canvas::MeshInstance* createSensorGlyphInstance(
        const SensorGlyphResult& glyphs,
        const size_t sensorIndex,
        visutwin::canvas::GraphNode* node = nullptr);

    /// Single MeshInstance with the instance buffer (slot 5) and count wired up.
    visutwin::canvas::MeshInstance* createInstancedSensorGlyphInstance(
        const InstancedSensorGlyphResult& glyphs,
        visutwin::canvas::GraphNode* node = nullptr);
}
