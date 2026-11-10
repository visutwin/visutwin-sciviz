//
// Bridge: vis::ParticleSystem3D → VisuTwin Canvas engine Mesh for rendering.
//
// Two rendering modes:
//
//   1. Standard pipeline (CPU path)
//      Packs RenderParticle data into the engine's 18-float interleaved
//      vertex layout with vertex colors and renders as PRIMITIVE_POINTS
//      through the forward renderer.  Suitable for up to ~500K particles.
//
//   2. GPU compute path
//      The MetalParticleComputePass provides a raw MTL::Buffer of
//      GPUParticle structs.  A future custom particle shader can read
//      from this buffer directly.  This bridge provides the CPU-path
//      fallback.
//
// Vertex layout (18 floats = 72 bytes, same as TubeMeshBridge):
//   attribute(0) float3  position    offset  0   ← particle world position
//   attribute(1) float3  normal      offset 12   ← (0, 1, 0) placeholder
//   attribute(2) float2  uv0         offset 24   ← (age/lifetime, speed)
//   attribute(3) float4  tangent     offset 32   ← velocity direction xyz + 1.0
//   attribute(4) float2  uv1         offset 48   ← (0, 0) unused
//   attribute(5) float4  color       offset 56   ← RGBA from transfer function
//   stride = 72
//
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "../algorithms/particleSystem3d.h"

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "core/shape/boundingBox.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/indexBuffer.h"
#include "platform/graphics/vertexBuffer.h"
#include "platform/graphics/vertexFormat.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "scene/materials/material.h"
#include "scene/materials/standardMaterial.h"

namespace vis
{
    /// Material parameters for particle rendering.
    struct ParticleMaterialParams
    {
        visutwin::canvas::Color baseColor{1.0f, 1.0f, 1.0f, 1.0f};
        float metalness = 0.0f;
        float gloss     = 0.1f;    // particles look better with low glossiness
        bool  twoSidedLighting = true;
    };

    /// Result of bridging particles to the engine.
    struct ParticleBridgeResult
    {
        std::shared_ptr<visutwin::canvas::Mesh> mesh;
        std::shared_ptr<visutwin::canvas::StandardMaterial> material;
        std::shared_ptr<visutwin::canvas::VertexBuffer> vertexBuffer;
        // No index buffer — point primitives are non-indexed.
        /// Particles drawn (the first particleCount vertices of the buffer).
        uint32_t particleCount = 0;
        /// Vertices the buffer holds; updateParticleMesh refills it in place up to this many.
        uint32_t capacity = 0;
    };

    /// Create an engine Mesh from alive particles for point-primitive rendering.
    ///
    /// The mesh uses PRIMITIVE_POINTS — each alive particle is one vertex.
    /// Per-particle color (from transfer function) is encoded in attribute(5)
    /// with PC_FEATURE_VERTEX_COLORS enabled via shader variant bit 21.
    ///
    /// @param device         Graphics device for buffer allocation.
    /// @param renderData     Alive-particle array from ParticleSystem3D::generateRenderData().
    /// @param particles      Full particle array (for velocity/age metadata).
    /// @param maxParticles   Total particle capacity.
    /// @param matParams      Material parameters.
    /// @return               Bridge result with Mesh + Material ready for rendering.
    inline ParticleBridgeResult createParticleMesh(
        visutwin::canvas::GraphicsDevice* device,
        const std::vector<RenderParticle>& renderData,
        const std::vector<GPUParticle>& particles,
        uint32_t maxParticles,
        const ParticleMaterialParams& matParams = ParticleMaterialParams{})
    {
        using namespace visutwin::canvas;

        ParticleBridgeResult result;

        if (!device || renderData.empty()) {
            return result;
        }

        const auto particleCount = static_cast<int>(renderData.size());
        constexpr int floatsPerVertex = 18;
        constexpr int bytesPerVertex = floatsPerVertex * static_cast<int>(sizeof(float)); // 72

        // ── Pack interleaved vertex data ──────────────────────────────
        std::vector<float> interleaved;
        interleaved.reserve(static_cast<size_t>(particleCount) * floatsPerVertex);

        float bboxMinX =  std::numeric_limits<float>::max();
        float bboxMinY =  std::numeric_limits<float>::max();
        float bboxMinZ =  std::numeric_limits<float>::max();
        float bboxMaxX = -std::numeric_limits<float>::max();
        float bboxMaxY = -std::numeric_limits<float>::max();
        float bboxMaxZ = -std::numeric_limits<float>::max();

        // Index into full particle array for metadata
        uint32_t aliveIdx = 0;
        const auto scanCount = static_cast<uint32_t>(std::min<size_t>(maxParticles, particles.size()));
        for (uint32_t pi = 0; pi < scanCount && aliveIdx < static_cast<uint32_t>(particleCount); ++pi) {
            if ((particles[pi].flags & 1u) == 0) continue;

            const auto& rp = renderData[aliveIdx];
            const auto& p = particles[pi];
            ++aliveIdx;

            // AABB tracking
            bboxMinX = std::min(bboxMinX, rp.px);
            bboxMinY = std::min(bboxMinY, rp.py);
            bboxMinZ = std::min(bboxMinZ, rp.pz);
            bboxMaxX = std::max(bboxMaxX, rp.px);
            bboxMaxY = std::max(bboxMaxY, rp.py);
            bboxMaxZ = std::max(bboxMaxZ, rp.pz);

            // attribute(0) position
            interleaved.push_back(rp.px);
            interleaved.push_back(rp.py);
            interleaved.push_back(rp.pz);

            // attribute(1) normal — up vector placeholder
            interleaved.push_back(0.0f);
            interleaved.push_back(1.0f);
            interleaved.push_back(0.0f);

            // attribute(2) uv0 — (age/lifetime, speed)
            const float ageRatio = (p.lifetime > 0.0f) ? p.age / p.lifetime : 0.0f;
            const float speed = std::sqrt(
                p.velocity[0]*p.velocity[0] +
                p.velocity[1]*p.velocity[1] +
                p.velocity[2]*p.velocity[2]);
            interleaved.push_back(ageRatio);
            interleaved.push_back(speed);

            // attribute(3) tangent — velocity direction xyz + 1.0 handedness
            const float velLen = speed > 1.0e-6f ? speed : 1.0f;
            interleaved.push_back(p.velocity[0] / velLen);
            interleaved.push_back(p.velocity[1] / velLen);
            interleaved.push_back(p.velocity[2] / velLen);
            interleaved.push_back(1.0f);

            // attribute(4) uv1 — unused
            interleaved.push_back(0.0f);
            interleaved.push_back(0.0f);

            // attribute(5) color — RGBA from transfer function
            interleaved.push_back(rp.cr);
            interleaved.push_back(rp.cg);
            interleaved.push_back(rp.cb);
            interleaved.push_back(rp.ca);
        }

        if (interleaved.empty()) return result;

        // Fewer particles may be alive than renderData lists; the buffer holds what was packed.
        const auto packedCount = static_cast<int>(aliveIdx);

        // ── Create vertex buffer ──────────────────────────────────────
        std::vector<uint8_t> vertexBytes(interleaved.size() * sizeof(float));
        std::memcpy(vertexBytes.data(), interleaved.data(), vertexBytes.size());

        VertexBufferOptions vbOptions;
        vbOptions.data = std::move(vertexBytes);

        auto vertexFormat = std::make_shared<VertexFormat>(bytesPerVertex, true, false);
        result.vertexBuffer = device->createVertexBuffer(
            vertexFormat, packedCount, vbOptions);

        if (!result.vertexBuffer) return result;

        // ── Create mesh with point primitives ─────────────────────────
        result.mesh = std::make_shared<Mesh>();
        result.mesh->setVertexBuffer(result.vertexBuffer);

        Primitive primitive;
        primitive.type = PRIMITIVE_POINTS;
        primitive.base = 0;
        primitive.baseVertex = 0;
        primitive.count = packedCount;
        primitive.indexed = false;
        result.mesh->setPrimitive(primitive, 0);

        // AABB for frustum culling
        BoundingBox bounds;
        bounds.setCenter(Vector3(
            (bboxMinX + bboxMaxX) * 0.5f,
            (bboxMinY + bboxMaxY) * 0.5f,
            (bboxMinZ + bboxMaxZ) * 0.5f));
        bounds.setHalfExtents(Vector3(
            (bboxMaxX - bboxMinX) * 0.5f + 0.01f,
            (bboxMaxY - bboxMinY) * 0.5f + 0.01f,
            (bboxMaxZ - bboxMinZ) * 0.5f + 0.01f));
        result.mesh->setAabb(bounds);

        // ── Create material ───────────────────────────────────────────
        result.material = std::make_shared<StandardMaterial>();
        result.material->setName("particleMaterial");
        result.material->setDiffuse(matParams.baseColor);
        result.material->setMetalness(matParams.metalness);
        result.material->setUseMetalness(true);
        result.material->setGloss(matParams.gloss);
        result.material->setTwoSidedLighting(matParams.twoSidedLighting);

        // Enable vertex colors (PC_FEATURE_VERTEX_COLORS)
        constexpr uint64_t VERTEX_COLORS_BIT = 1ull << 21;
        result.material->setShaderVariantKey(
            result.material->shaderVariantKey() | VERTEX_COLORS_BIT);
        // Its colours are authored in gamma space (sRGB colormaps), so the vertex stage decodes them.
        result.material->setVertexColorGamma(true);

        result.particleCount = static_cast<uint32_t>(packedCount);
        result.capacity = static_cast<uint32_t>(packedCount);

        return result;
    }

    /// Update an existing particle mesh in-place by re-uploading vertex data.
    /// Avoids re-allocating GPU buffers when particle count hasn't changed.
    ///
    /// @return true if the update was successful, false if a full rebuild is needed.
    inline bool updateParticleMesh(
        ParticleBridgeResult& result,
        const std::vector<RenderParticle>& renderData,
        const std::vector<GPUParticle>& particles,
        uint32_t maxParticles)
    {
        if (!result.vertexBuffer || renderData.empty()) return false;

        const auto newCount = static_cast<int>(renderData.size());

        // The buffer cannot grow in place, and one much larger than needed is rebuilt smaller.
        if (newCount > static_cast<int>(result.capacity) ||
            newCount < static_cast<int>(result.capacity) / 4) {
            return false;
        }

        constexpr int floatsPerVertex = 18;

        // Pack into interleaved format
        std::vector<float> interleaved;
        interleaved.reserve(static_cast<size_t>(newCount) * floatsPerVertex);

        float bboxMinX =  std::numeric_limits<float>::max();
        float bboxMinY =  std::numeric_limits<float>::max();
        float bboxMinZ =  std::numeric_limits<float>::max();
        float bboxMaxX = -std::numeric_limits<float>::max();
        float bboxMaxY = -std::numeric_limits<float>::max();
        float bboxMaxZ = -std::numeric_limits<float>::max();

        uint32_t aliveIdx = 0;
        const auto scanCount = static_cast<uint32_t>(std::min<size_t>(maxParticles, particles.size()));
        for (uint32_t pi = 0; pi < scanCount && aliveIdx < static_cast<uint32_t>(newCount); ++pi) {
            if ((particles[pi].flags & 1u) == 0) continue;

            const auto& rp = renderData[aliveIdx];
            const auto& p = particles[pi];
            ++aliveIdx;

            bboxMinX = std::min(bboxMinX, rp.px);
            bboxMinY = std::min(bboxMinY, rp.py);
            bboxMinZ = std::min(bboxMinZ, rp.pz);
            bboxMaxX = std::max(bboxMaxX, rp.px);
            bboxMaxY = std::max(bboxMaxY, rp.py);
            bboxMaxZ = std::max(bboxMaxZ, rp.pz);

            // position
            interleaved.push_back(rp.px);
            interleaved.push_back(rp.py);
            interleaved.push_back(rp.pz);
            // normal
            interleaved.push_back(0.0f);
            interleaved.push_back(1.0f);
            interleaved.push_back(0.0f);
            // uv0
            const float ageRatio = (p.lifetime > 0.0f) ? p.age / p.lifetime : 0.0f;
            const float speed = std::sqrt(
                p.velocity[0]*p.velocity[0] +
                p.velocity[1]*p.velocity[1] +
                p.velocity[2]*p.velocity[2]);
            interleaved.push_back(ageRatio);
            interleaved.push_back(speed);
            // tangent
            const float velLen = speed > 1.0e-6f ? speed : 1.0f;
            interleaved.push_back(p.velocity[0] / velLen);
            interleaved.push_back(p.velocity[1] / velLen);
            interleaved.push_back(p.velocity[2] / velLen);
            interleaved.push_back(1.0f);
            // uv1
            interleaved.push_back(0.0f);
            interleaved.push_back(0.0f);
            // color
            interleaved.push_back(rp.cr);
            interleaved.push_back(rp.cg);
            interleaved.push_back(rp.cb);
            interleaved.push_back(rp.ca);
        }

        // Fewer particles may be alive than renderData lists; draw what was packed.
        const auto packedCount = static_cast<int>(aliveIdx);
        if (packedCount == 0) return false;

        // The engine only takes a whole buffer's worth, so the unused tail is zero-filled and
        // left out of the draw.
        interleaved.resize(static_cast<size_t>(result.capacity) * floatsPerVertex, 0.0f);
        std::vector<uint8_t> vertexBytes(interleaved.size() * sizeof(float));
        std::memcpy(vertexBytes.data(), interleaved.data(), vertexBytes.size());
        if (!result.vertexBuffer->setData(vertexBytes)) return false;

        // Update primitive count
        if (result.mesh) {
            visutwin::canvas::Primitive primitive;
            primitive.type = visutwin::canvas::PRIMITIVE_POINTS;
            primitive.base = 0;
            primitive.baseVertex = 0;
            primitive.count = packedCount;
            primitive.indexed = false;
            result.mesh->setPrimitive(primitive, 0);

            // Update AABB
            visutwin::canvas::BoundingBox bounds;
            bounds.setCenter(visutwin::canvas::Vector3(
                (bboxMinX + bboxMaxX) * 0.5f,
                (bboxMinY + bboxMaxY) * 0.5f,
                (bboxMinZ + bboxMaxZ) * 0.5f));
            bounds.setHalfExtents(visutwin::canvas::Vector3(
                (bboxMaxX - bboxMinX) * 0.5f + 0.01f,
                (bboxMaxY - bboxMinY) * 0.5f + 0.01f,
                (bboxMaxZ - bboxMinZ) * 0.5f + 0.01f));
            result.mesh->setAabb(bounds);
        }

        result.particleCount = static_cast<uint32_t>(packedCount);
        return true;
    }

    /// Create a MeshInstance from a particle bridge result for entity attachment.
    inline visutwin::canvas::MeshInstance* createParticleMeshInstance(
        const ParticleBridgeResult& result,
        visutwin::canvas::Entity* node = nullptr)
    {
        if (!result.mesh || !result.material) return nullptr;
        auto* mi = new visutwin::canvas::MeshInstance(
            result.mesh.get(), result.material.get(), node);
        mi->setCastShadows(false); // particles don't cast shadows
        return mi;
    }

} // namespace vis
