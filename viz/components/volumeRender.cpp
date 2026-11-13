// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
#include "volumeRender.h"

#include <algorithm>
#include <cmath>
#include <tuple>

#include "framework/components/camera/cameraComponent.h"
#include "framework/components/componentSystem.h"
#include "framework/components/render/primitiveGeometry.h"
#include "framework/components/render/renderComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "platform/graphics/blendState.h"
#include "platform/graphics/depthState.h"
#include "platform/graphics/texture.h"
#include "scene/camera.h"
#include "scene/materials/shaderMaterial.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "scene/shader-lib/slangShaders.h"
#include "spdlog/spdlog.h"

#include "../bridge/volumeTexture3d.h"
#include "../data/transferFunctionPresets.h"
#include "../data/transferFunctionTexture.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        // The raymarch: each pixel's ray through the volume's box (in the entity's space), in
        // front of the scene, sampled front to back. Adapted from canvas's volume-texture example.
        const char* const kVolumeRenderSlang = R"slang(
#include "bindings.slang"
import vtsrgb;

struct VolumeData
{
    float4x4 invViewProjection;
    float4x4 worldToLocal;
    float4 boxMin;          // xyz: the volume's box in the entity's space, w: density
    float4 boxMax;          // xyz, w: brightness
    float4 viewPosition;    // xyz: the camera, w: steps
    float4 cameraForward;   // xyz, w: threshold
    float4 cameraParams;    // x: near clip, y: far clip, z: window min, w: 1 / window width
    float4 volumeDims;      // xyz: samples along each axis
    float4 clipMin;         // xyz: the part of the box rays march through, in the entity's space
    float4 clipMax;
};
VT_DECLARE_MATERIAL_UNIFORMS(VolumeData, volumeData)
// base colour lane: the volume (one float per voxel); emissive lane: the transfer function
VT_DECLARE_BINDLESS_TABLE
VT_DECLARE_MAP_LANES
VT_DECLARE_sceneDepthGrab
[[vk::binding(13, 3)]] SamplerState nearestClampSampler : register(s8);

struct VertexIn
{
    [[vk::location(0)]] float3 position : POSITION;
};

struct Varyings
{
    float4 position : SV_Position;
    float3 farPosition : TEXCOORD0;
    float2 ndc : TEXCOORD1;
};

[shader("vertex")]
Varyings volumeRenderVertex(VertexIn input)
{
    Varyings output;
    const float2 ndc = input.position.xy * 2.0;
    const float4 far = mul(float4(ndc, 1.0, 1.0), volumeData.invViewProjection);
    output.farPosition = far.xyz / far.w;
    output.ndc = ndc;
    output.position = float4(ndc, 0.5, 1.0);
    return output;
}

[shader("fragment")]
float4 volumeRenderFragment(Varyings input) : SV_Target0
{
    const float3 eye = volumeData.viewPosition.xyz;
    const float3 rayDir = normalize(input.farPosition - eye);

    // the distance to the scene's geometry along the ray
    const float2 screenUv = input.ndc * float2(0.5, -0.5) + 0.5;
    const float rawDepth = sceneDepthGrab.SampleLevel(nearestClampSampler, screenUv, 0.0).r;
    const float near = volumeData.cameraParams.x;
    const float far = volumeData.cameraParams.y;
    const float linearDepth = (near * far) / (far + rawDepth * (near - far));
    const float sceneDistance = linearDepth / dot(rayDir, volumeData.cameraForward.xyz);

    // the ray in the entity's space: the same parameter t, an affine map keeps it
    const float3 origin = mul(float4(eye, 1.0), volumeData.worldToLocal).xyz;
    const float3 dir = mul(float4(rayDir, 0.0), volumeData.worldToLocal).xyz;
    const float3 invDir = 1.0 / dir;
    const float3 t0 = (volumeData.clipMin.xyz - origin) * invDir;
    const float3 t1 = (volumeData.clipMax.xyz - origin) * invDir;
    const float3 tMin = min(t0, t1);
    const float3 tMax = max(t0, t1);
    const float tEnter = max(max(max(tMin.x, tMin.y), tMin.z), 0.0);
    const float tExit = min(min(min(tMax.x, tMax.y), tMax.z), sceneDistance);
    if (tExit <= tEnter) {
        discard;
    }

    const int steps = max(int(volumeData.viewPosition.w), 1);
    const float stepLength = (tExit - tEnter) / float(steps);
    const float jitter = frac(52.9829189 * frac(dot(input.position.xy, float2(0.06711056, 0.00583715))));
    const float3 boxSize = volumeData.boxMax.xyz - volumeData.boxMin.xyz;
    const float density = volumeData.boxMin.w;
    const float brightness = volumeData.boxMax.w;
    const float threshold = volumeData.cameraForward.w;
    float3 color = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;
    for (int i = 0; i < steps; i++) {
        const float t = tEnter + (float(i) + jitter) * stepLength;
        // The box runs from the first sample's centre to the last's; texture coordinates 0 and
        // 1 are the outer faces of the first and last voxels, half a voxel further out.
        const float3 f = (origin + dir * t - volumeData.boxMin.xyz) / boxSize;
        const float3 uvw = (f * (volumeData.volumeDims.xyz - 1.0) + 0.5) / volumeData.volumeDims.xyz;
        const float value = VT_MAP_VOLUME_SAMPLE_LEVEL(VT_MAP_LANE_baseColorMap, uvw, 0.0).r;
        const float s = saturate((value - volumeData.cameraParams.z) * volumeData.cameraParams.w);
        const float opacity = density * max(s - threshold, 0.0) / (1.0 - threshold);
        if (opacity <= 0.0) {
            continue;
        }
        const float3 tf = VT_MAP_SAMPLE_LEVEL(VT_MAP_LANE_emissiveMap, float2(s, 0.5), 0.0).rgb;
        const float alpha = 1.0 - exp(-opacity * stepLength);
        color += transmittance * alpha * tf;
        transmittance *= 1.0 - alpha;
        if (transmittance < 0.005) {
            break;
        }
    }

    // premultiplied alpha, gamma encoded
    return float4(linearToSrgb(color * brightness), 1.0 - transmittance);
}
)slang";
    }

    /// The raymarch material: its uniform block is VolumeData above.
    class VolumeRenderMaterial final : public ShaderMaterial
    {
    public:
        using ShaderMaterial::ShaderMaterial;

        struct alignas(16) Data
        {
            float invViewProjection[16] = {};
            float worldToLocal[16] = {};
            float boxMin[4] = {0, 0, 0, 1};
            float boxMax[4] = {1, 1, 1, 1};
            float viewPosition[4] = {0, 0, 0, 128};
            float cameraForward[4] = {0, 0, -1, 0};
            float cameraParams[4] = {0.1f, 1000.0f, 0.0f, 1.0f};
            float volumeDims[4] = {2, 2, 2, 0};
            float clipMin[4] = {0, 0, 0, 0};
            float clipMax[4] = {1, 1, 1, 0};
        };

        Data& data()
        {
            markUniformsDirty();
            return _data;
        }

        const void* customUniformData(size_t& outSize) const override
        {
            outSize = sizeof(_data);
            return &_data;
        }

    private:
        Data _data;
    };

    VolumeRender::VolumeRender()
    {
        // viridis
        const auto names = presets::names();
        _transferFunction = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == "viridis") _transferFunction = static_cast<int>(i);
        }
    }

    VolumeRender::~VolumeRender()
    {
        releaseDepthRequest();
    }

    void VolumeRender::setVolume(std::shared_ptr<const Volume3D> volume)
    {
        _volume = std::move(volume);
        _uploadedVolume = nullptr;
        if (_volume) {
            std::tie(_valueMin, _valueMax) = _volume->valueRange();
        } else {
            _valueMin = _valueMax = 0.0f;
        }
    }

    void VolumeRender::setTransferFunction(const int index)
    {
        const int count = static_cast<int>(presets::names().size());
        _transferFunction = std::clamp(index, 0, count - 1);
    }

    void VolumeRender::setAutoWindow(const bool value)
    {
        _autoWindow = value;
    }

    void VolumeRender::setClipMin(const Vector3& value)
    {
        _clipMin[0] = std::clamp(value.getX(), 0.0f, 1.0f);
        _clipMin[1] = std::clamp(value.getY(), 0.0f, 1.0f);
        _clipMin[2] = std::clamp(value.getZ(), 0.0f, 1.0f);
    }

    void VolumeRender::setClipMax(const Vector3& value)
    {
        _clipMax[0] = std::clamp(value.getX(), 0.0f, 1.0f);
        _clipMax[1] = std::clamp(value.getY(), 0.0f, 1.0f);
        _clipMax[2] = std::clamp(value.getZ(), 0.0f, 1.0f);
    }

    void VolumeRender::initialize()
    {
        ensureDrawn();
    }

    void VolumeRender::ensureDrawn()
    {
        Entity* e = entity();
        Engine* engine = e ? e->findEngine() : nullptr;
        if (_drawn || !engine || !engine->graphicsDevice()) {
            return;
        }
        auto shader = getOrCreateSlangShaderFromSource(engine->graphicsDevice().get(), "viz-volume-render", kVolumeRenderSlang);
        if (!shader) {
            spdlog::warn("[volumeRender] the raymarch shader did not compile on this device; nothing drawn");
            _drawn = true;   // do not try every frame
            return;
        }
        _material = std::make_shared<VolumeRenderMaterial>("vizVolumeRender", shader);
        _material->setCullMode(CullMode::CULLFACE_NONE);
        auto depth = std::make_shared<DepthState>(DepthState::noWrite());
        depth->setDepthTest(false);
        _material->setDepthState(depth);
        auto blend = std::make_shared<BlendState>();   // premultiplied alpha
        blend->setColorOp(BLENDEQUATION_ADD);
        blend->setColorSrcFactor(BLENDMODE_ONE);
        blend->setColorDstFactor(BLENDMODE_ONE_MINUS_SRC_ALPHA);
        blend->setAlphaOp(BLENDEQUATION_ADD);
        blend->setAlphaSrcFactor(BLENDMODE_ONE);
        blend->setAlphaDstFactor(BLENDMODE_ONE_MINUS_SRC_ALPHA);
        blend->setEnabled(true);
        _material->setBlendState(blend);
        _material->setTransparent(true);

        PrimitiveGeometry quad;
        quad.positions = {-0.5f, -0.5f, 0.0f, 0.5f, -0.5f, 0.0f, 0.5f, 0.5f, 0.0f, -0.5f, 0.5f, 0.0f};
        quad.normals = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
        quad.uvs = {0, 1, 1, 1, 1, 0, 0, 0};
        quad.indices = {0, 1, 2, 0, 2, 3};
        _quad = createMeshFromGeometry(engine->graphicsDevice(), quad);

        auto* render = e->findComponent<RenderComponent>();
        if (!render) {
            render = static_cast<RenderComponent*>(e->addComponent<RenderComponent>());
            if (!render) {
                spdlog::warn("[volumeRender] entity '{}' cannot have a render component; nothing drawn", e->name());
                _drawn = true;
                return;
            }
            _ownsRenderComponent = true;
        }
        render->setType("asset");
        render->clearMeshInstances();
        auto instance = std::make_unique<MeshInstance>(_quad, _material, e);
        instance->setCull(false);   // it covers the screen; the shader finds the box
        instance->setCastShadows(false);
        instance->setReceiveShadows(false);
        render->addMeshInstance(std::move(instance));
        render->setCastShadows(false);
        _drawn = true;
    }

    void VolumeRender::syncTextures()
    {
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        if (!engine || !engine->graphicsDevice() || !_material) {
            return;
        }
        GraphicsDevice* device = engine->graphicsDevice().get();
        if (_volume && _volume->valid() && (_uploadedVolume != _volume.get() || _uploadedVersion != _volume->version)) {
            _volumeTexture = VolumeTexture3D::createFrom(*_volume, device);
            if (_volumeTexture && _volumeTexture->texture) {
                _volumeTexture->texture->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
                _volumeTexture->texture->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
                _volumeTexture->texture->setAddressW(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            }
            _material->setBaseColorTexture(_volumeTexture ? _volumeTexture->texture.get() : nullptr);
            _uploadedVolume = _volume.get();
            _uploadedVersion = _volume->version;
            std::tie(_valueMin, _valueMax) = _volume->valueRange();
        }
        if (_uploadedTransfer != _transferFunction) {
            const auto names = presets::names();
            auto tf = TransferFunctionTexture::create(presets::byName(names[static_cast<size_t>(_transferFunction)]), device, 256);
            _transferTexture = tf ? tf->texture : nullptr;
            if (_transferTexture) {
                _transferTexture->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
                _transferTexture->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            }
            _material->setEmissiveTexture(_transferTexture.get());
            _uploadedTransfer = _transferFunction;
        }
    }

    Entity* VolumeRender::findCamera() const
    {
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        if (!engine) {
            return nullptr;
        }
        if (_cameraChoice) {
            Entity* chosen = engine->entityById(_cameraChoice);
            return chosen && chosen->findComponent<CameraComponent>() ? chosen : nullptr;
        }
        for (auto* camera : engine->root()->findComponents<CameraComponent>()) {
            if (camera && camera->entity() && camera->enabled()) {
                return camera->entity();
            }
        }
        return nullptr;
    }

    void VolumeRender::releaseDepthRequest()
    {
        if (!_depthCamera) {
            return;
        }
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        if (Entity* previous = engine ? engine->entityById(_depthCamera) : nullptr) {
            if (auto* component = previous->findComponent<CameraComponent>()) {
                component->requestSceneDepthMap(false);
            }
        }
        _depthCamera = {};
    }

    void VolumeRender::postUpdate(float /*dt*/)
    {
        ensureDrawn();
        if (!_material) {
            return;
        }
        syncTextures();

        Entity* cameraEntity = findCamera();
        auto* cameraComponent = cameraEntity ? cameraEntity->findComponent<CameraComponent>() : nullptr;
        if (!cameraComponent || !cameraComponent->camera()) {
            return;
        }
        // The raymarch stops at the scene's depth: the camera renders a depth map for it.
        if (cameraEntity->id() != _depthCamera) {
            releaseDepthRequest();
            cameraComponent->requestSceneDepthMap(true);
            _depthCamera = cameraEntity->id();
        }

        Camera* camera = cameraComponent->camera();
        const Matrix4& world = cameraEntity->worldTransform();
        const Matrix4 invViewProjection = (camera->projectionMatrix() * world.inverse()).inverse();
        const Vector4 back = world.getColumn(2);
        const Vector3 forward = Vector3(-back.getX(), -back.getY(), -back.getZ()).normalized();

        auto& d = _material->data();
        invViewProjection.store(d.invViewProjection);
        entity()->worldTransform().inverse().store(d.worldToLocal);
        const Domain3D box = _volume ? _volume->domain : Domain3D{{0, 0, 0}, {1, 1, 1}};
        Domain3D clipped = box;
        for (int a = 0; a < 3; ++a) {
            d.boxMin[a] = box.min[a];
            d.boxMax[a] = box.max[a];
            const float size = box.max[a] - box.min[a];
            clipped.min[a] = box.min[a] + size * std::min(_clipMin[a], _clipMax[a]);
            clipped.max[a] = box.min[a] + size * std::max(_clipMin[a], _clipMax[a]);
            d.clipMin[a] = clipped.min[a];
            d.clipMax[a] = clipped.max[a];
        }
        // The quad covers the screen, so its own bounds say nothing: it reports the volume's box
        // (in the entity's space, carried to the world every frame as the entity moves), which is
        // what framing and the C API's bounds should see.
        if (auto* render = entity()->findComponent<RenderComponent>()) {
            BoundingBox local;
            local.setCenter(Vector3((clipped.min[0] + clipped.max[0]) * 0.5f, (clipped.min[1] + clipped.max[1]) * 0.5f,
                (clipped.min[2] + clipped.max[2]) * 0.5f));
            local.setHalfExtents((clipped.max[0] - clipped.min[0]) * 0.5f, (clipped.max[1] - clipped.min[1]) * 0.5f,
                (clipped.max[2] - clipped.min[2]) * 0.5f);
            BoundingBox worldBox;
            worldBox.setFromTransformedAabb(local, entity()->worldTransform());
            for (MeshInstance* instance : render->meshInstances()) {
                if (instance && instance->material() == _material.get()) {
                    instance->setCustomAabb(worldBox);
                }
            }
        }
        for (int a = 0; a < 3; ++a) {
            d.volumeDims[a] = _volume && _volume->valid() ? static_cast<float>(std::max(_volume->dims[a], 2)) : 2.0f;
        }
        d.boxMin[3] = _volume && _volume->valid() ? _density : 0.0f;   // no volume: nothing visible
        d.boxMax[3] = _brightness;
        cameraEntity->position().store(d.viewPosition);
        d.viewPosition[3] = static_cast<float>(_steps);
        forward.store(d.cameraForward);
        d.cameraForward[3] = _threshold;
        const float lo = _autoWindow ? _valueMin : _windowMin;
        const float hi = _autoWindow ? _valueMax : _windowMax;
        d.cameraParams[0] = camera->nearClip();
        d.cameraParams[1] = camera->farClip();
        d.cameraParams[2] = lo;
        d.cameraParams[3] = 1.0f / std::max(hi - lo, 1e-20f);
    }
}
