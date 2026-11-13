// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
#include "volumeRender.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <tuple>
#include <vector>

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
#include "../rendering/volumeShaderComponents.h"
#include "../rendering/volumeShaderComposer.h"

namespace vis
{
    using namespace visutwin::canvas;

    /// The raymarch material: its uniform block is the template's VolumeData (Data below), then
    /// the float4s the shader's components added.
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

        /// The components' uniforms: `count` floats after Data, to be written every frame.
        std::span<float> componentUniforms(const size_t count)
        {
            markUniformsDirty();
            _components.resize(count);
            return _components;
        }

        const void* customUniformData(size_t& outSize) const override
        {
            if (_components.empty()) {
                outSize = sizeof(_data);
                return &_data;
            }
            _block.resize(sizeof(_data) / sizeof(float) + _components.size());
            std::memcpy(_block.data(), &_data, sizeof(_data));
            std::memcpy(_block.data() + sizeof(_data) / sizeof(float), _components.data(), _components.size() * sizeof(float));
            outSize = _block.size() * sizeof(float);
            return _block.data();
        }

    private:
        Data _data;
        std::vector<float> _components;
        mutable std::vector<float> _block;
    };

    VolumeRender::Mode VolumeRender::mode() const { return _mode; }
    void VolumeRender::setMode(const Mode value) { _mode = value; }
    void VolumeRender::setAmbient(const float value) { _ambient = std::clamp(value, 0.0f, 1.0f); }
    void VolumeRender::setSpecular(const float value) { _specular = std::clamp(value, 0.0f, 4.0f); }
    void VolumeRender::setShininess(const float value) { _shininess = std::clamp(value, 1.0f, 1024.0f); }
    Color VolumeRender::isoColor() const { return Color(_isoColor[0], _isoColor[1], _isoColor[2], _isoColor[3]); }
    void VolumeRender::setIsoColor(const Color& value)
    {
        _isoColor[0] = value.r;
        _isoColor[1] = value.g;
        _isoColor[2] = value.b;
        _isoColor[3] = std::clamp(value.a, 0.0f, 1.0f);
    }

    std::string VolumeRender::wantedVariant() const
    {
        if (_mode == Mode::Maximum) {
            return "maximum";   // the largest value alone: nothing to light, no surface in it
        }
        std::string key = _isosurface ? "isosurface+composite" : "composite";
        if (_lighting) key += "+lit";
        if (_lighting || _isosurface) key += "+shading";
        return key;
    }

    VolumeRender::VolumeRender()
        : _shadingComponent(std::make_shared<VolumeShadingComponent>())
        , _isoComponent(std::make_shared<VolumeIsosurfaceComponent>())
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
        _stops.clear();   // a preset chosen: the stops given by hand go
        ++_transferVersion;
    }

    void VolumeRender::setTransferStops(std::vector<TFStop> stops, const StopSpace space)
    {
        std::erase_if(stops, [](const TFStop& stop) { return !std::isfinite(stop.position); });
        std::stable_sort(stops.begin(), stops.end(),
            [](const TFStop& a, const TFStop& b) { return a.position < b.position; });
        _stops = std::move(stops);
        _stopSpace = space;
        ++_transferVersion;
    }

    TransferFunction1D VolumeRender::transferFunctionInUse() const
    {
        if (_stops.empty()) {
            const auto names = presets::names();
            return presets::byName(names[static_cast<size_t>(_transferFunction)]);
        }
        // The table runs from 0 to 1: stops across the window as they are, stops at data values
        // over their own span (which is then the window).
        std::vector<TFStop> placed = _stops;
        const float lo = _stops.front().position;
        const float span = _stops.back().position - lo;
        for (auto& stop : placed) {
            stop.position = _stopSpace == StopSpace::Values ? (span > 0.0f ? (stop.position - lo) / span : 0.0f)
                                                             : std::clamp(stop.position, 0.0f, 1.0f);
        }
        return TransferFunction1D(std::move(placed), "custom");
    }

    ColorScale VolumeRender::colorScale() const
    {
        ColorScale scale;
        if (!_volume || !_volume->valid()) {
            return scale;
        }
        scale.colors = transferFunctionInUse();
        scale.min = effectiveWindowMin();
        scale.max = effectiveWindowMax();
        scale.quantity = _volume->quantity;
        scale.unit = _volume->unit;
        scale.valid = true;
        return scale;
    }

    float VolumeRender::effectiveWindowMin() const
    {
        if (!_stops.empty() && _stopSpace == StopSpace::Values) return _stops.front().position;
        return _autoWindow ? _valueMin : _windowMin;
    }

    float VolumeRender::effectiveWindowMax() const
    {
        if (!_stops.empty() && _stopSpace == StopSpace::Values) return _stops.back().position;
        return _autoWindow ? _valueMax : _windowMax;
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
        if (!engine || !engine->graphicsDevice()) {
            return;
        }
        // Drawn already, with the shader what is asked for needs: nothing to do. Else (the first
        // time, or the mode, the lighting or the isosurface changed) the shader is composed for
        // it and the material made over.
        const std::string wanted = wantedVariant();
        if (_drawn && wanted == _shaderKey) {
            return;
        }
        _shaderKey = wanted;
        _material.reset();
        if (auto* existing = e->findComponent<RenderComponent>(); existing && _drawn) {
            existing->clearMeshInstances();
        }

        std::vector<std::shared_ptr<VolumeShaderComponent>> components;
        if (_mode == Mode::Maximum) {
            components.push_back(std::make_shared<VolumeMaximumComponent>());
        } else {
            if (_isosurface) components.push_back(_isoComponent);
            components.push_back(std::make_shared<VolumeCompositeComponent>());
            if (_lighting) components.push_back(std::make_shared<VolumeLitComponent>());
            if (_lighting || _isosurface) components.push_back(_shadingComponent);
        }
        _composed = std::make_shared<ComposedVolumeShader>(composeVolumeShader(components));
        _components = std::move(components);   // the composed shader points at them

        auto shader = getOrCreateSlangShaderFromSource(engine->graphicsDevice().get(), "viz-volume-render", _composed->source);
        if (!shader) {
            spdlog::warn("[volumeRender] the raymarch shader ({}) did not compile on this device; nothing drawn", _shaderKey);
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

        // A material made over takes the textures already uploaded.
        if (_volumeTexture && _volumeTexture->texture) _material->setBaseColorTexture(_volumeTexture->texture.get());
        if (_transferTexture) _material->setEmissiveTexture(_transferTexture.get());

        if (!_quad) {
            PrimitiveGeometry quad;
            quad.positions = {-0.5f, -0.5f, 0.0f, 0.5f, -0.5f, 0.0f, 0.5f, 0.5f, 0.0f, -0.5f, 0.5f, 0.0f};
            quad.normals = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
            quad.uvs = {0, 1, 1, 1, 1, 0, 0, 0};
            quad.indices = {0, 1, 2, 0, 2, 3};
            _quad = createMeshFromGeometry(engine->graphicsDevice(), quad);
        }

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
            _volumeTexture = VolumeTexture3D::createFrom(*_volume, device, kMissingValue);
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
        if (_uploadedTransfer != _transferVersion) {
            auto tf = TransferFunctionTexture::create(transferFunctionInUse(), device, 256);
            _transferTexture = tf ? tf->texture : nullptr;
            if (_transferTexture) {
                _transferTexture->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
                _transferTexture->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            }
            _material->setEmissiveTexture(_transferTexture.get());
            _uploadedTransfer = _transferVersion;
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
        d.volumeDims[3] = _opacityFrom == OpacityFrom::TransferFunction ? 1.0f : 0.0f;
        // The components' own numbers, as they are now.
        _shadingComponent->ambient = _ambient;
        _shadingComponent->specular = _specular;
        _shadingComponent->shininess = _shininess;
        _isoComponent->isovalue = _isovalue;
        _isoComponent->color = {_isoColor[0], _isoColor[1], _isoColor[2], _isoColor[3]};
        if (_composed && _composed->uniformFloatCount > 0) {
            _composed->writeUniforms(_material->componentUniforms(_composed->uniformFloatCount));
        }
        const float lo = effectiveWindowMin();
        const float hi = effectiveWindowMax();
        d.cameraParams[0] = camera->nearClip();
        d.cameraParams[1] = camera->farClip();
        d.cameraParams[2] = lo;
        d.cameraParams[3] = 1.0f / std::max(hi - lo, 1e-20f);
    }
}
