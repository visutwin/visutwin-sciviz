// GPU marching cubes: uploads a Volume3D to a 3D texture (cached by version), runs the Metal
// compute pass and wraps the output in engine objects, like isosurfaceMeshBridge.
//
//   GpuMarchingCubes gpuMC(device);
//   auto result = gpuMC.extract(volume, params, matParams);
//   auto results = gpuMC.extractBatch(volume, paramsList, matParamsList);   // shared texture

#pragma once

// Metal only; without it, extract on the CPU (marchingCubes.h, flyingEdges3d.h).
#if !defined(VISUTWIN_HAS_METAL)
#error "viz/algorithms/gpuMarchingCubes.h needs a visutwin-engine built with the Metal backend"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "marchingCubes.h"
#include "../volume.h"
#include "../bridge/isosurfaceMeshBridge.h"
#include "../bridge/volumeTexture3d.h"

#include "platform/graphics/metal/metalMarchingCubesPass.h"
#include "platform/graphics/metal/metalGraphicsDevice.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/vertexBuffer.h"
#include "platform/graphics/vertexFormat.h"
#include "platform/graphics/constants.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "scene/materials/standardMaterial.h"
#include "core/shape/boundingBox.h"
#include "core/math/vector3.h"

#include "spdlog/spdlog.h"

namespace vis
{
    /// GPU marching-cubes extraction with a cached volume texture. Main rendering thread only.
    class GpuMarchingCubes
    {
    public:
        explicit GpuMarchingCubes(visutwin::canvas::GraphicsDevice* device)
            : device_(device)
        {
            metalDevice_ = dynamic_cast<visutwin::canvas::MetalGraphicsDevice*>(device);
            if (metalDevice_) {
                mcPass_ = std::make_unique<visutwin::canvas::MetalMarchingCubesPass>(metalDevice_);
            } else {
                spdlog::warn("[GpuMarchingCubes] Device is not MetalGraphicsDevice — GPU MC unavailable");
            }
        }

        /// Extracts an isosurface as engine mesh + material; empty result on GPU failure.
        IsosurfaceBridgeResult extract(
            const Volume3D& volume,
            const MarchingCubesParams& params,
            const IsosurfaceMaterialParams& matParams = IsosurfaceMaterialParams{})
        {
            using namespace visutwin::canvas;
            IsosurfaceBridgeResult result;

            if (!mcPass_ || !metalDevice_) return result;
            if (!volume.valid()) return result;

            auto t0 = std::chrono::high_resolution_clock::now();

            ensureVolumeTexture(volume);
            if (!volumeTexture_ || !volumeTexture_->texture) return result;

            auto t1 = std::chrono::high_resolution_clock::now();

            auto mcParams = buildComputeParams(volume, params);

            auto mcResult = mcPass_->extract(volumeTexture_->texture.get(), mcParams);
            // The pass hands over its buffer at +1; the vertex buffer retains its own, so ours is dropped on every path.
            const ReleaseBuffers owned{{mcResult.vertexBuffer}};

            auto t2 = std::chrono::high_resolution_clock::now();

            if (!mcResult.success || mcResult.vertexCount == 0) {
                auto gpuMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
                spdlog::info("[GpuMarchingCubes] GPU extraction: 0 vertices ({:.2f} ms)", gpuMs);
                return result;
            }

            result = wrapGpuOutput(mcResult, volume, matParams);

            auto t3 = std::chrono::high_resolution_clock::now();

            auto uploadMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            auto gpuMs    = std::chrono::duration<double, std::milli>(t2 - t1).count();
            auto wrapMs   = std::chrono::duration<double, std::milli>(t3 - t2).count();
            auto totalMs  = std::chrono::duration<double, std::milli>(t3 - t0).count();

            spdlog::info("[GpuMarchingCubes] iso={:.4f}: {} verts ({} tris) | "
                         "upload={:.1f}ms gpu={:.2f}ms wrap={:.1f}ms total={:.1f}ms",
                params.isovalue,
                mcResult.vertexCount, mcResult.vertexCount / 3,
                uploadMs, gpuMs, wrapMs, totalMs);

            return result;
        }

        /// Extracts several isosurfaces sharing one volume upload and command buffer.
        std::vector<IsosurfaceBridgeResult> extractBatch(
            const Volume3D& volume,
            const std::vector<MarchingCubesParams>& paramsList,
            const std::vector<IsosurfaceMaterialParams>& matParamsList)
        {
            using namespace visutwin::canvas;
            std::vector<IsosurfaceBridgeResult> results(paramsList.size());

            if (!mcPass_ || !metalDevice_) return results;
            if (!volume.valid() || paramsList.empty()) return results;

            auto t0 = std::chrono::high_resolution_clock::now();

            ensureVolumeTexture(volume);
            if (!volumeTexture_ || !volumeTexture_->texture) return results;

            auto t1 = std::chrono::high_resolution_clock::now();

            MCComputeParams baseParams = buildComputeParams(volume, paramsList[0]);

            std::vector<float> isovalues(paramsList.size());
            std::vector<bool> flipNormals(paramsList.size());
            for (size_t i = 0; i < paramsList.size(); ++i) {
                isovalues[i] = paramsList[i].isovalue;
                flipNormals[i] = paramsList[i].flipNormals;
            }

            auto batchResult = mcPass_->extractBatch(
                volumeTexture_->texture.get(), baseParams, isovalues, flipNormals);
            ReleaseBuffers owned;
            for (const auto& layer : batchResult.layers) {
                owned.buffers.push_back(layer.vertexBuffer);
            }

            auto t2 = std::chrono::high_resolution_clock::now();

            if (!batchResult.success) {
                spdlog::warn("[GpuMarchingCubes] Batch extraction failed");
                return results;
            }

            uint32_t totalVerts = 0;
            for (size_t i = 0; i < batchResult.layers.size(); ++i) {
                const auto& layer = batchResult.layers[i];
                if (layer.vertexCount > 0 && layer.vertexBuffer) {
                    MCExtractResult layerResult;
                    layerResult.vertexBuffer = layer.vertexBuffer;
                    layerResult.vertexCount = layer.vertexCount;
                    layerResult.success = true;

                    const auto& matParams = (i < matParamsList.size())
                        ? matParamsList[i] : IsosurfaceMaterialParams{};

                    results[i] = wrapGpuOutput(layerResult, volume, matParams);
                    totalVerts += layer.vertexCount;
                }
            }

            auto t3 = std::chrono::high_resolution_clock::now();

            auto uploadMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            auto gpuMs    = std::chrono::duration<double, std::milli>(t2 - t1).count();
            auto wrapMs   = std::chrono::duration<double, std::milli>(t3 - t2).count();
            auto totalMs  = std::chrono::duration<double, std::milli>(t3 - t0).count();

            spdlog::info("[GpuMarchingCubes] Batch: {} layers, {} total verts ({} tris) | "
                         "upload={:.1f}ms gpu={:.2f}ms wrap={:.1f}ms total={:.1f}ms",
                paramsList.size(), totalVerts, totalVerts / 3,
                uploadMs, gpuMs, wrapMs, totalMs);

            return results;
        }

        [[nodiscard]] bool isAvailable() const { return mcPass_ != nullptr; }

    private:
        /// Drops the references the marching-cubes pass hands over with its output buffers.
        struct ReleaseBuffers
        {
            std::vector<MTL::Buffer*> buffers;
            ~ReleaseBuffers()
            {
                for (auto* buffer : buffers) {
                    if (buffer) buffer->release();
                }
            }
        };

        void ensureVolumeTexture(const Volume3D& volume)
        {
            // Versions are process-unique (Volume3D::touch); 0 means unstamped and is re-uploaded every time.
            if (volumeTexture_ && volume.version != 0 && cachedVersion_ == volume.version) return;

            volumeTexture_ = VolumeTexture3D::createFrom(volume, device_);
            cachedVersion_ = volume.version;

            if (volumeTexture_) {
                spdlog::info("[GpuMarchingCubes] Volume texture uploaded: {}x{}x{} ({:.1f} MB)",
                    volume.dims[0], volume.dims[1], volume.dims[2],
                    static_cast<double>(volume.data.size() * sizeof(float)) / (1024.0 * 1024.0));
            }
        }

        visutwin::canvas::MCComputeParams buildComputeParams(
            const Volume3D& volume,
            const MarchingCubesParams& params)
        {
            visutwin::canvas::MCComputeParams mcParams{};
            mcParams.dimsX = static_cast<uint32_t>(volume.dims[0]);
            mcParams.dimsY = static_cast<uint32_t>(volume.dims[1]);
            mcParams.dimsZ = static_cast<uint32_t>(volume.dims[2]);
            mcParams.isovalue = params.isovalue;

            mcParams.domainMinX = volume.domain.min[0];
            mcParams.domainMinY = volume.domain.min[1];
            mcParams.domainMinZ = volume.domain.min[2];
            mcParams.domainMaxX = volume.domain.max[0];
            mcParams.domainMaxY = volume.domain.max[1];
            mcParams.domainMaxZ = volume.domain.max[2];

            // A one-voxel-thick axis has no cells; keep the texel size finite.
            mcParams.texelSizeX = 1.0f / static_cast<float>(std::max(volume.dims[0] - 1, 1));
            mcParams.texelSizeY = 1.0f / static_cast<float>(std::max(volume.dims[1] - 1, 1));
            mcParams.texelSizeZ = 1.0f / static_cast<float>(std::max(volume.dims[2] - 1, 1));

            // maxVertices is set by the Metal pass after Pass 1 counts exact vertices.
            mcParams.maxVertices = 0;
            mcParams.flipNormals = params.flipNormals ? 1 : 0;

            return mcParams;
        }

        IsosurfaceBridgeResult wrapGpuOutput(
            const visutwin::canvas::MCExtractResult& mcResult,
            const Volume3D& volume,
            const IsosurfaceMaterialParams& matParams)
        {
            using namespace visutwin::canvas;
            IsosurfaceBridgeResult result;

            if (!mcResult.vertexBuffer || mcResult.vertexCount == 0) return result;

            const int vertexCount = static_cast<int>(mcResult.vertexCount);
            constexpr int bytesPerVertex = 56; // 14 floats

            // Zero-copy: adopt the GPU's MTL::Buffer directly.
            auto vertexFormat = std::make_shared<VertexFormat>(bytesPerVertex, true, false);
            auto vertexBuffer = metalDevice_->createVertexBufferFromMTLBuffer(
                vertexFormat, vertexCount, mcResult.vertexBuffer);

            auto mesh = std::make_shared<Mesh>();
            mesh->setVertexBuffer(vertexBuffer);

            Primitive primitive;
            primitive.type = PRIMITIVE_TRIANGLES;
            primitive.base = 0;
            primitive.baseVertex = 0;
            primitive.count = vertexCount;
            primitive.indexed = false;
            mesh->setPrimitive(primitive, 0);

            // The domain bounds the isosurface; avoids an O(n) scan for the AABB.
            const Vector3 minBounds(
                volume.domain.min[0], volume.domain.min[1], volume.domain.min[2]);
            const Vector3 maxBounds(
                volume.domain.max[0], volume.domain.max[1], volume.domain.max[2]);
            const auto center = (minBounds + maxBounds) * 0.5f;
            const auto halfExtents = (maxBounds - minBounds) * 0.5f;
            BoundingBox bounds;
            bounds.setCenter(center);
            bounds.setHalfExtents(halfExtents);
            mesh->setAabb(bounds);

            auto material = std::make_shared<StandardMaterial>();
            material->setName("gpuIsosurfaceMaterial");
            material->setDiffuse(matParams.baseColor);
            material->setMetalness(matParams.metalness);
            material->setUseMetalness(true);
            material->setGloss(matParams.gloss);
            material->setTwoSidedLighting(matParams.twoSidedLighting);
            // As the CPU path (createIsosurfaceMesh): translucent surfaces blend.
            if (matParams.opacity < 1.0f) {
                material->setOpacity(matParams.opacity);
                material->setAlphaMode(AlphaMode::BLEND);
            }

            result.mesh = std::move(mesh);
            result.material = std::move(material);
            result.vertexBuffer = std::move(vertexBuffer);

            return result;
        }

        visutwin::canvas::GraphicsDevice* device_ = nullptr;
        visutwin::canvas::MetalGraphicsDevice* metalDevice_ = nullptr;
        std::unique_ptr<visutwin::canvas::MetalMarchingCubesPass> mcPass_;
        std::shared_ptr<VolumeTexture3D> volumeTexture_;
        uint64_t cachedVersion_ = 0;
    };
}  // namespace vis
