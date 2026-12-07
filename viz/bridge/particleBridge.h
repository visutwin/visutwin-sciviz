//
// Bridges ParticleSystem3D to an engine point mesh (PRIMITIVE_POINTS, CPU-packed).
// Vertex layout is the engine's 18-float one: position, normal (0,1,0), uv0 (age/lifetime, speed),
// tangent (velocity dir, 1), uv1 (unused), color (RGBA from the transfer function).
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
    struct ParticleMaterialParams
    {
        visutwin::canvas::Color baseColor{1.0f, 1.0f, 1.0f, 1.0f};
        float metalness = 0.0f;
        float gloss     = 0.1f;
        bool  twoSidedLighting = true;
    };

    struct ParticleBridgeResult
    {
        std::shared_ptr<visutwin::canvas::Mesh> mesh;
        std::shared_ptr<visutwin::canvas::StandardMaterial> material;
        std::shared_ptr<visutwin::canvas::VertexBuffer> vertexBuffer;
        /// Particles drawn (the first particleCount vertices of the buffer).
        uint32_t particleCount = 0;
        /// Vertices the buffer holds; updateParticleMesh refills it in place up to this many.
        uint32_t capacity = 0;
    };

    /// A point mesh with one vertex per alive particle, coloured per vertex.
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

        std::vector<float> interleaved;
        interleaved.reserve(static_cast<size_t>(particleCount) * floatsPerVertex);

        float bboxMinX =  std::numeric_limits<float>::max();
        float bboxMinY =  std::numeric_limits<float>::max();
        float bboxMinZ =  std::numeric_limits<float>::max();
        float bboxMaxX = -std::numeric_limits<float>::max();
        float bboxMaxY = -std::numeric_limits<float>::max();
        float bboxMaxZ = -std::numeric_limits<float>::max();

        uint32_t aliveIdx = 0;
        const auto scanCount = static_cast<uint32_t>(std::min<size_t>(maxParticles, particles.size()));
        for (uint32_t pi = 0; pi < scanCount && aliveIdx < static_cast<uint32_t>(particleCount); ++pi) {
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

        const auto packedCount = static_cast<int>(aliveIdx);

        std::vector<uint8_t> vertexBytes(interleaved.size() * sizeof(float));
        std::memcpy(vertexBytes.data(), interleaved.data(), vertexBytes.size());

        VertexBufferOptions vbOptions;
        vbOptions.data = std::move(vertexBytes);

        auto vertexFormat = std::make_shared<VertexFormat>(bytesPerVertex, true, false);
        result.vertexBuffer = device->createVertexBuffer(
            vertexFormat, packedCount, vbOptions);

        if (!result.vertexBuffer) return result;

        result.mesh = std::make_shared<Mesh>();
        result.mesh->setVertexBuffer(result.vertexBuffer);

        Primitive primitive;
        primitive.type = PRIMITIVE_POINTS;
        primitive.base = 0;
        primitive.baseVertex = 0;
        primitive.count = packedCount;
        primitive.indexed = false;
        result.mesh->setPrimitive(primitive, 0);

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

        result.material = std::make_shared<StandardMaterial>();
        result.material->setName("particleMaterial");
        result.material->setDiffuse(matParams.baseColor);
        result.material->setMetalness(matParams.metalness);
        result.material->setUseMetalness(true);
        result.material->setGloss(matParams.gloss);
        result.material->setTwoSidedLighting(matParams.twoSidedLighting);

        constexpr uint64_t VERTEX_COLORS_BIT = 1ull << 21;
        result.material->setShaderVariantKey(
            result.material->shaderVariantKey() | VERTEX_COLORS_BIT);
        // Colours are authored sRGB, so the vertex stage decodes them.
        result.material->setVertexColorGamma(true);

        result.particleCount = static_cast<uint32_t>(packedCount);
        result.capacity = static_cast<uint32_t>(packedCount);

        return result;
    }

    /// Re-uploads vertex data in place; false when a full rebuild is needed.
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

        // The engine uploads whole buffers, so the unused tail is zero-filled and not drawn.
        interleaved.resize(static_cast<size_t>(result.capacity) * floatsPerVertex, 0.0f);
        std::vector<uint8_t> vertexBytes(interleaved.size() * sizeof(float));
        std::memcpy(vertexBytes.data(), interleaved.data(), vertexBytes.size());
        if (!result.vertexBuffer->setData(vertexBytes)) return false;

        if (result.mesh) {
            visutwin::canvas::Primitive primitive;
            primitive.type = visutwin::canvas::PRIMITIVE_POINTS;
            primitive.base = 0;
            primitive.baseVertex = 0;
            primitive.count = packedCount;
            primitive.indexed = false;
            result.mesh->setPrimitive(primitive, 0);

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

    inline visutwin::canvas::MeshInstance* createParticleMeshInstance(
        const ParticleBridgeResult& result,
        visutwin::canvas::Entity* node = nullptr)
    {
        if (!result.mesh || !result.material) return nullptr;
        auto* mi = new visutwin::canvas::MeshInstance(
            result.mesh.get(), result.material.get(), node);
        mi->setCastShadows(false);
        return mi;
    }

} // namespace vis
