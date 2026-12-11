// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// GPU marching cubes: uploads a Volume3D to a 3D texture (cached by version), runs a Slang compute
// kernel through the engine's Compute (any backend with compute) and wraps the output in engine
// objects, like isosurfaceMeshBridge.
//
//   GpuMarchingCubes gpuMC(device);
//   auto result = gpuMC.extract(volume, params, matParams);
//   auto results = gpuMC.extractBatch(volume, paramsList, matParamsList);   // shared texture

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "../bridge/vertexFormats.h"
#include "marchingCubes.h"
#include "marchingCubesTables.h"
#include "../volume.h"
#include "../bridge/isosurfaceMeshBridge.h"
#include "../bridge/volumeTexture3d.h"

#include "platform/graphics/compute.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/shader.h"
#include "platform/graphics/vertexBuffer.h"
#include "platform/graphics/vertexFormat.h"
#include "platform/graphics/constants.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "scene/materials/standardMaterial.h"
#include "scene/shader-lib/slangShaders.h"
#include "core/shape/boundingBox.h"
#include "core/math/vector3.h"

#include "spdlog/spdlog.h"

namespace vis
{
    namespace detail
    {
        // One kernel for both passes: with no capacity it only counts, else it takes its slots
        // from the same counter and writes. Bindings follow compute.h's name-ordered table.
        inline constexpr const char* kMarchingCubesSlang = R"slang(
struct McParams
{
    uint4 dims;       // xyz: samples, w: vertices the output holds (0: count only)
    float4 origin;    // xyz: domain min, w: isovalue
    float4 spacing;   // xyz: sample spacing, w: != 0 flips the facing
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> counter : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<int> triTable : register(u1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> vertices : register(u2);
[[vk::binding(3, 0)]] Texture3D<float> volume : register(t0);
[[vk::binding(4, 0)]] ConstantBuffer<McParams> params : register(b3);

static const int3 kCorner[8] = {
    int3(0, 0, 0), int3(1, 0, 0), int3(1, 1, 0), int3(0, 1, 0),
    int3(0, 0, 1), int3(1, 0, 1), int3(1, 1, 1), int3(0, 1, 1)
};
static const int2 kEdge[12] = {
    int2(0, 1), int2(1, 2), int2(2, 3), int2(3, 0), int2(4, 5), int2(5, 6),
    int2(6, 7), int2(7, 4), int2(0, 4), int2(1, 5), int2(2, 6), int2(3, 7)
};

float value(int3 p)
{
    return volume.Load(int4(clamp(p, int3(0, 0, 0), int3(params.dims.xyz) - 1), 0));
}

// Missing samples are uploaded far below any data.
static const float kMissingBelow = -1.0e30;

// A central difference along one axis in world units, one-sided at a wall or beside a missing sample.
float slope(int3 p, int3 axis, float spacing)
{
    int3 lo = max(p - axis, int3(0, 0, 0));
    int3 hi = min(p + axis, int3(params.dims.xyz) - 1);
    float a = value(lo);
    float b = value(hi);
    if (a < kMissingBelow) {
        lo = p;
        a = value(p);
    }
    if (b < kMissingBelow) {
        hi = p;
        b = value(p);
    }
    const int3 d = hi - lo;
    return (b - a) / (max(float(d.x + d.y + d.z), 1.0) * spacing);
}

float3 gradient(int3 p)
{
    return float3(slope(p, int3(1, 0, 0), params.spacing.x), slope(p, int3(0, 1, 0), params.spacing.y),
        slope(p, int3(0, 0, 1), params.spacing.z));
}

[shader("compute")]
[numthreads(4, 4, 4)]
void marchingCubesMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id + 1u >= params.dims.xyz)) {
        return;
    }
    const int3 cell = int3(id);
    const float iso = params.origin.w;

    float v[8];
    uint cubeIndex = 0u;
    bool gap = false;
    for (int c = 0; c < 8; ++c) {
        v[c] = value(cell + kCorner[c]);
        gap = gap || v[c] < kMissingBelow;
        if (v[c] >= iso) {
            cubeIndex |= 1u << uint(c);
        }
    }
    if (gap) {
        return;     // as on the CPU: a cell touching a missing sample has no surface in it
    }
    const uint row = cubeIndex * 16u;

    uint count = 0u;
    while (count < 15u && triTable[row + count] >= 0) {
        count += 3u;
    }
    if (count == 0u) {
        return;
    }

    uint base;
    InterlockedAdd(counter[0], count, base);
    if (base + count > params.dims.w) {
        return;
    }

    const bool flip = params.spacing.w != 0.0;
    for (uint i = 0u; i < count; ++i) {
        // The table winds toward higher values; the normals point toward lower ones unless
        // flipped. Reversed to agree, so a triangle's front is the side it is lit on.
        const uint corner = i % 3u;
        const uint source = flip || corner == 0u ? i : i + 3u - 2u * corner;
        const int2 ends = kEdge[triTable[row + source]];
        const float denom = v[ends.y] - v[ends.x];
        const float t = abs(denom) < 1.0e-10 ? 0.5 : clamp((iso - v[ends.x]) / denom, 0.0, 1.0);

        const int3 a = cell + kCorner[ends.x];
        const int3 b = cell + kCorner[ends.y];
        const float3 position = params.origin.xyz + lerp(float3(a), float3(b), t) * params.spacing.xyz;

        float3 normal = lerp(gradient(a), gradient(b), t) * (flip ? 1.0 : -1.0);
        const float length2 = dot(normal, normal);
        normal = length2 > 1.0e-16 ? normal * rsqrt(length2) : float3(0.0, 1.0, 0.0);

        float3 tangent = cross(normal, float3(0.0, 1.0, 0.0));
        if (dot(tangent, tangent) < 1.0e-12) {
            tangent = cross(normal, float3(1.0, 0.0, 0.0));
        }
        tangent = normalize(tangent);

        // The engine's 56-byte vertex: position, normal, uv0, tangent (xyz, handedness), uv1.
        const uint o = (base + i) * 14u;
        vertices[o] = position.x;
        vertices[o + 1u] = position.y;
        vertices[o + 2u] = position.z;
        vertices[o + 3u] = normal.x;
        vertices[o + 4u] = normal.y;
        vertices[o + 5u] = normal.z;
        vertices[o + 6u] = 0.0;
        vertices[o + 7u] = 0.0;
        vertices[o + 8u] = tangent.x;
        vertices[o + 9u] = tangent.y;
        vertices[o + 10u] = tangent.z;
        vertices[o + 11u] = 1.0;
        vertices[o + 12u] = 0.0;
        vertices[o + 13u] = 0.0;
    }
}
)slang";

        struct McParams
        {
            uint32_t dims[4];
            float origin[4];
            float spacing[4];
        };
        static_assert(sizeof(McParams) == 48, "McParams must match the kernel's block");
    }

    /// GPU marching-cubes extraction with a cached volume texture. Main rendering thread only,
    /// outside a render pass.
    class GpuMarchingCubes
    {
    public:
        explicit GpuMarchingCubes(visutwin::canvas::GraphicsDevice* device)
            : device_(device)
        {
            using namespace visutwin::canvas;
            if (!device_ || !device_->supportsCompute()) {
                spdlog::warn("[GpuMarchingCubes] The device has no compute: GPU marching cubes unavailable");
                return;
            }
            shader_ = getOrCreateSlangShaderFromSource(device_, "viz-marching-cubes", detail::kMarchingCubesSlang);

            word_ = std::make_shared<VertexFormat>(4, true, false);
            VertexBufferOptions tableOptions;
            tableOptions.data.resize(256 * 16 * sizeof(int32_t));
            auto* table = reinterpret_cast<int32_t*>(tableOptions.data.data());
            for (int i = 0; i < 256; ++i) {
                for (int j = 0; j < 16; ++j) {
                    table[i * 16 + j] = mcTables::kTriTable[i][j];
                }
            }
            triTable_ = device_->createVertexBuffer(word_, 256 * 16, tableOptions);

            // Bound while counting, when nothing is written.
            VertexBufferOptions placeholder;
            placeholder.data.assign(kBytesPerVertex, 0);
            placeholder_ = device_->createVertexBuffer(vertexFormat(), 1, placeholder);

            if (!shader_ || !triTable_ || !placeholder_) {
                spdlog::warn("[GpuMarchingCubes] The kernel or its buffers could not be created");
                shader_.reset();
                return;
            }
            compute_ = std::make_unique<Compute>(device_, shader_, "MarchingCubes");
            compute_->setParameter("triTable", triTable_);
        }

        /// Extracts an isosurface as engine mesh + material; empty result on GPU failure.
        IsosurfaceBridgeResult extract(
            const Volume3D& volume,
            const MarchingCubesParams& params,
            const IsosurfaceMaterialParams& matParams = IsosurfaceMaterialParams{})
        {
            auto results = extractBatch(volume, {params}, {matParams});
            return results.empty() ? IsosurfaceBridgeResult{} : std::move(results.front());
        }

        /// Extracts several isosurfaces sharing one volume upload.
        std::vector<IsosurfaceBridgeResult> extractBatch(
            const Volume3D& volume,
            const std::vector<MarchingCubesParams>& paramsList,
            const std::vector<IsosurfaceMaterialParams>& matParamsList)
        {
            std::vector<IsosurfaceBridgeResult> results(paramsList.size());
            if (!compute_ || !volume.valid() || paramsList.empty()) return results;
            // A one-voxel-thick axis has no cells.
            if (std::min({volume.dims[0], volume.dims[1], volume.dims[2]}) < 2) return results;

            const auto t0 = std::chrono::high_resolution_clock::now();
            ensureVolumeTexture(volume);
            if (!volumeTexture_ || !volumeTexture_->texture) return results;
            const auto t1 = std::chrono::high_resolution_clock::now();

            compute_->setParameter("volume", volumeTexture_->texture.get());
            compute_->setupDispatchThreads(static_cast<uint32_t>(volume.dims[0] - 1),
                static_cast<uint32_t>(volume.dims[1] - 1), static_cast<uint32_t>(volume.dims[2] - 1));

            uint64_t totalVerts = 0;
            for (size_t i = 0; i < paramsList.size(); ++i) {
                const auto vertexBuffer = run(volume, paramsList[i]);
                if (!vertexBuffer) continue;
                totalVerts += static_cast<uint64_t>(vertexBuffer->numVertices());
                results[i] = wrapGpuOutput(vertexBuffer, volume,
                    i < matParamsList.size() ? matParamsList[i] : IsosurfaceMaterialParams{});
            }
            // The count pass leaves a large buffer bound otherwise.
            compute_->setParameter("vertices", placeholder_);

            const auto t2 = std::chrono::high_resolution_clock::now();
            spdlog::info("[GpuMarchingCubes] {} surface(s), {} verts ({} tris) | upload={:.1f}ms gpu={:.1f}ms",
                paramsList.size(), totalVerts, totalVerts / 3,
                std::chrono::duration<double, std::milli>(t1 - t0).count(),
                std::chrono::duration<double, std::milli>(t2 - t1).count());
            return results;
        }

        [[nodiscard]] bool isAvailable() const { return compute_ != nullptr; }

    private:
        static constexpr int kBytesPerVertex = 56;   // 14 floats
        static constexpr float kMissingAs = -3.0e38f;   // below the kernel's kMissingBelow

        static std::shared_ptr<visutwin::canvas::VertexFormat> vertexFormat()
        {
            return standardVertexFormat();
        }

        void ensureVolumeTexture(const Volume3D& volume)
        {
            // Versions are process-unique (Volume3D::touch); 0 means unstamped and is re-uploaded every time.
            if (volumeTexture_ && volume.version != 0 && cachedVersion_ == volume.version) return;

            volumeTexture_ = VolumeTexture3D::createFrom(volume, device_, kMissingAs);
            cachedVersion_ = volume.version;
        }

        bool dispatch(const detail::McParams& block, const std::shared_ptr<visutwin::canvas::VertexBuffer>& vertices)
        {
            // A counter of its own: an earlier dispatch may still be queued with the last one.
            visutwin::canvas::VertexBufferOptions zero;
            zero.data.assign(sizeof(uint32_t), 0);
            counter_ = device_->createVertexBuffer(word_, 1, zero);
            if (!counter_) return false;
            compute_->setParameter("counter", counter_);
            compute_->setParameter("vertices", vertices);
            compute_->setUniformBlock(&block, sizeof(block));
            device_->computeDispatch({compute_.get()}, "marching-cubes");
            return true;
        }

        /// Counts, then generates into a buffer of exactly that size. Null when the surface is empty.
        std::shared_ptr<visutwin::canvas::VertexBuffer> run(const Volume3D& volume, const MarchingCubesParams& params)
        {
            using namespace visutwin::canvas;
            detail::McParams block{};
            for (int a = 0; a < 3; ++a) {
                block.dims[a] = static_cast<uint32_t>(volume.dims[a]);
                block.origin[a] = volume.domain.min[a];
                block.spacing[a] = (volume.domain.max[a] - volume.domain.min[a]) / static_cast<float>(volume.dims[a] - 1);
            }
            block.origin[3] = params.isovalue;
            block.spacing[3] = params.flipNormals ? 1.0f : 0.0f;

            uint32_t count = 0;
            if (!dispatch(block, placeholder_) || !counter_->read(0, sizeof(count), &count) || count == 0) {
                return nullptr;
            }

            VertexBufferOptions options;
            options.data.assign(static_cast<size_t>(count) * kBytesPerVertex, 0);
            auto vertices = device_->createVertexBuffer(vertexFormat(), static_cast<int>(count), options);
            block.dims[3] = count;
            if (!vertices || !dispatch(block, vertices)) {
                return nullptr;
            }
            return vertices;
        }

        IsosurfaceBridgeResult wrapGpuOutput(
            const std::shared_ptr<visutwin::canvas::VertexBuffer>& vertexBuffer,
            const Volume3D& volume,
            const IsosurfaceMaterialParams& matParams)
        {
            using namespace visutwin::canvas;
            IsosurfaceBridgeResult result;
            const int vertexCount = vertexBuffer->numVertices();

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
            // Lit on both sides only if both are drawn.
            material->setCullMode(matParams.twoSidedLighting ? visutwin::canvas::CullMode::CULLFACE_NONE : visutwin::canvas::CullMode::CULLFACE_BACK);
            // As the CPU path (createIsosurfaceMesh): translucent surfaces blend.
            if (matParams.opacity < 1.0f) {
                material->setOpacity(matParams.opacity);
                material->setAlphaMode(AlphaMode::BLEND);
            }

            result.mesh = std::move(mesh);
            result.material = std::move(material);
            result.vertexBuffer = vertexBuffer;

            return result;
        }

        visutwin::canvas::GraphicsDevice* device_ = nullptr;
        std::shared_ptr<visutwin::canvas::Shader> shader_;
        std::shared_ptr<visutwin::canvas::VertexFormat> word_;
        std::shared_ptr<visutwin::canvas::VertexBuffer> triTable_;
        std::shared_ptr<visutwin::canvas::VertexBuffer> counter_;
        std::shared_ptr<visutwin::canvas::VertexBuffer> placeholder_;
        std::unique_ptr<visutwin::canvas::Compute> compute_;
        std::shared_ptr<VolumeTexture3D> volumeTexture_;
        uint64_t cachedVersion_ = 0;
    };
}  // namespace vis
