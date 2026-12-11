// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
#include "volumeRender.h"
#include "coloredMesh.h"
#include "finite.h"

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

#include "../bridge/sharedVolumeTexture.h"
#include "../bridge/volumeTexture3d.h"
#include "../data/transferFunctionPresets.h"
#include "../rendering/volumeOpacity.h"
#include "../rendering/volumeShaderComponents.h"
#include "../rendering/volumeShaderComposer.h"

namespace vis
{
    static_assert(VolumeRender::kMissingValue == kVolumeMissingValue);

    using namespace visutwin::canvas;

    /// Uniform block = the template's VolumeData (Data below), then the components' float4s.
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

        /// Binds under the slot the composed shader gave it; null unbinds.
        void setComponentTexture(const int slot, Texture* texture)
        {
            const auto it = std::find_if(_textures.begin(), _textures.end(), [slot](const TextureSlot& t) { return t.slot == slot; });
            if (it != _textures.end()) {
                if (it->texture == texture) return;
                if (texture) {
                    it->texture = texture;
                } else {
                    _textures.erase(it);
                }
            } else if (texture) {
                _textures.push_back({slot, texture});
            } else {
                return;
            }
            markUniformsDirty();
        }

        void clearComponentTextures()
        {
            if (!_textures.empty()) {
                _textures.clear();
                markUniformsDirty();
            }
        }

        void getTextureSlots(std::vector<TextureSlot>& slots) const override
        {
            ShaderMaterial::getTextureSlots(slots);
            slots.insert(slots.end(), _textures.begin(), _textures.end());
        }

        /// What the pass drawn into is asked of, and the exposure its compose applies.
        void setOutput(const GraphicsDevice* device, const float exposure)
        {
            _device = device;
            _exposure = exposure > 0.0f ? exposure : 1.0f;
        }

        const void* customUniformData(size_t& outSize) const override
        {
            _data.clipMin[3] = _device && _device->hdrPass() ? 1.0f / _exposure : 0.0f;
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
        mutable Data _data;     // clipMin.w is set as it is drawn
        const GraphicsDevice* _device = nullptr;
        float _exposure = 1.0f;
        std::vector<float> _components;
        std::vector<TextureSlot> _textures;
        mutable std::vector<float> _block;
    };

    namespace
    {
        /// Preset or hand-given stops as a 0..1 table.
        TransferFunction1D transferOf(const int preset, const std::vector<TFStop>& stops, const VolumeRender::StopSpace space)
        {
            if (stops.empty()) {
                const auto names = presets::names();
                return presets::byName(names[static_cast<size_t>(std::clamp(preset, 0, static_cast<int>(names.size()) - 1))]);
            }
            // Window-space stops are used as-is; value-space stops are spread over their own span.
            std::vector<TFStop> placed = stops;
            const float lo = stops.front().position;
            const float span = stops.back().position - lo;
            for (auto& stop : placed) {
                stop.position = space == VolumeRender::StopSpace::Values ? (span > 0.0f ? (stop.position - lo) / span : 0.0f)
                                                                         : std::clamp(stop.position, 0.0f, 1.0f);
            }
            return TransferFunction1D(std::move(placed), "custom");
        }

        void cleanStops(std::vector<TFStop>& stops)
        {
            std::erase_if(stops, [](const TFStop& stop) { return !std::isfinite(stop.position); });
            std::stable_sort(stops.begin(), stops.end(), [](const TFStop& a, const TFStop& b) { return a.position < b.position; });
        }

        constexpr int kTransferTexels = 256;

        /// float4 lookup texture, linearly filtered.
        std::shared_ptr<Texture> lookupTexture(GraphicsDevice* device, const std::vector<float>& texels, const uint32_t width,
            const uint32_t height, const char* name)
        {
            TextureOptions options;
            options.width = width;
            options.height = height;
            options.depth = 1;
            options.format = PixelFormat::PIXELFORMAT_RGBA32F;
            options.mipmaps = false;
            options.numLevels = 1;
            options.minFilter = FilterMode::FILTER_LINEAR;
            options.magFilter = FilterMode::FILTER_LINEAR;
            options.name = name;
            auto texture = std::make_shared<Texture>(device, options);
            texture->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            texture->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            texture->setLevelData(0, reinterpret_cast<const uint8_t*>(texels.data()), texels.size() * sizeof(float));
            texture->upload();
            return texture;
        }
    }

    float VolumeRender::Channel::windowMin() const
    {
        if (!stops.empty() && stopSpace == StopSpace::Values) return stops.front().position;
        return look.autoWindow ? valueMin : look.windowMin;
    }

    float VolumeRender::Channel::windowMax() const
    {
        if (!stops.empty() && stopSpace == StopSpace::Values) return stops.back().position;
        return look.autoWindow ? valueMax : look.windowMax;
    }

    bool VolumeRender::setChannelVolume(const int channel, std::shared_ptr<const Volume3D> volume)
    {
        if (channel < 1 || channel > kMaxChannels) {
            return false;
        }
        Channel& c = _channels[static_cast<size_t>(channel - 1)];
        c.volume = std::move(volume);
        c.uploaded = nullptr;
        if (c.volume) {
            std::tie(c.valueMin, c.valueMax) = c.volume->valueRange();
        } else {
            c.valueMin = c.valueMax = 0.0f;
            c.texture.reset();
        }
        return true;
    }

    std::shared_ptr<const Volume3D> VolumeRender::channelVolume(const int channel) const
    {
        return channel >= 1 && channel <= kMaxChannels ? _channels[static_cast<size_t>(channel - 1)].volume : nullptr;
    }

    VolumeRender::ChannelLook VolumeRender::channelLook(const int channel) const
    {
        return channel >= 1 && channel <= kMaxChannels ? _channels[static_cast<size_t>(channel - 1)].look : ChannelLook{};
    }

    bool VolumeRender::setChannelLook(const int channel, const ChannelLook& look)
    {
        if (channel < 1 || channel > kMaxChannels) {
            return false;
        }
        Channel& c = _channels[static_cast<size_t>(channel - 1)];
        const int presetCount = static_cast<int>(presets::names().size());
        ChannelLook next = look;
        // A non-finite field keeps its old value.
        const auto keep = [](float& value, const float old) { if (!std::isfinite(value)) value = old; };
        keep(next.density, c.look.density);
        keep(next.threshold, c.look.threshold);
        keep(next.windowMin, c.look.windowMin);
        keep(next.windowMax, c.look.windowMax);
        keep(next.isovalue, c.look.isovalue);
        for (size_t k = 0; k < 4; ++k) keep(next.isoColor[k], c.look.isoColor[k]);
        next.transferFunction = std::clamp(look.transferFunction, 0, presetCount - 1);
        next.density = std::max(next.density, 0.0f);
        next.threshold = std::clamp(next.threshold, 0.0f, 0.999f);
        next.isoColor[3] = std::clamp(next.isoColor[3], 0.0f, 1.0f);
        if (next.transferFunction != c.look.transferFunction) {
            c.stops.clear();
            ++_channelsTransferVersion;
        }
        c.look = next;
        return true;
    }

    bool VolumeRender::setChannelTransferStops(const int channel, std::vector<TFStop> stops, const StopSpace space)
    {
        if (channel < 1 || channel > kMaxChannels) {
            return false;
        }
        Channel& c = _channels[static_cast<size_t>(channel - 1)];
        cleanStops(stops);
        c.stops = std::move(stops);
        c.stopSpace = space;
        ++_channelsTransferVersion;
        return true;
    }

    std::vector<int> VolumeRender::drawnChannels() const
    {
        std::vector<int> drawn;
        if (_mode == Mode::Composite) {
            for (int i = 0; i < kMaxChannels; ++i) {
                if (_channels[static_cast<size_t>(i)].drawn()) drawn.push_back(i);
            }
        }
        return drawn;
    }

    void VolumeRender::setDetailVolume(std::shared_ptr<const Volume3D> volume)
    {
        _detailVolume = std::move(volume);
        _detailUploaded = nullptr;
        if (_detailVolume) {
            std::tie(_detailMin, _detailMax) = _detailVolume->valueRange();
        } else {
            _detailTexture.reset();
        }
    }

    bool VolumeRender::hasDetail() const
    {
        return _mode == Mode::Composite && _detailVolume && _detailVolume->valid();
    }

    bool VolumeRender::channelsShaded() const
    {
        const std::vector<int> drawn = drawnChannels();
        if (drawn.empty()) {
            return false;
        }
        return _lighting || std::any_of(drawn.begin(), drawn.end(),
            [this](const int index) { return _channels[static_cast<size_t>(index)].look.isosurface; });
    }

    int VolumeRender::channelCount() const { return static_cast<int>(drawnChannels().size()); }

    ColorScale VolumeRender::channelColorScale(const int channel) const
    {
        if (channel == 0) {
            return colorScale();
        }
        ColorScale scale;
        if (channel < 1 || channel > kMaxChannels) {
            return scale;
        }
        const Channel& c = _channels[static_cast<size_t>(channel - 1)];
        if (!c.volume || !c.volume->valid()) {
            return scale;
        }
        scale.colors = transferOf(c.look.transferFunction, c.stops, c.stopSpace);
        scale.min = c.windowMin();
        scale.max = c.windowMax();
        scale.quantity = c.volume->quantity;
        scale.unit = c.volume->unit;
        scale.valid = true;
        return scale;
    }

    VolumeRender::Mode VolumeRender::mode() const { return _mode; }
    void VolumeRender::setMode(const Mode value) { _mode = value; }
    void VolumeRender::setAmbient(const float value) { if (!std::isfinite(value)) return; _ambient = std::clamp(value, 0.0f, 1.0f); }
    void VolumeRender::setSpecular(const float value) { if (!std::isfinite(value)) return; _specular = std::clamp(value, 0.0f, 4.0f); }
    void VolumeRender::setShininess(const float value) { if (!std::isfinite(value)) return; _shininess = std::clamp(value, 1.0f, 1024.0f); }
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
        const int channels = channelCount();
        const bool shaded = channelsShaded();
        if (channels > 0) key += "+channels" + std::to_string(channels) + (shaded ? "s" : "");
        if (hasDetail()) key += "+detail";
        // With channels, each field is lit by its own gradient where they are mixed.
        if (_lighting && channels == 0) key += "+lit";
        if (_gradientOpacity) key += "+gradientOpacity";
        if (_lighting || _isosurface || shaded || _gradientOpacity) key += "+shading";
        if (_skipEmpty) key += "+skip";
        return key;
    }

    VolumeRender::VolumeRender()
        : _gradientComponent(std::make_shared<VolumeGradientOpacityComponent>())
        , _shadingComponent(std::make_shared<VolumeShadingComponent>())
        , _isoComponent(std::make_shared<VolumeIsosurfaceComponent>())
        , _detailComponent(std::make_shared<VolumeDetailComponent>())
        , _skipComponent(std::make_shared<VolumeSkipComponent>())
    {
        // Default to viridis.
        const auto names = presets::names();
        _transferFunction = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == "viridis") _transferFunction = static_cast<int>(i);
        }
    }

    namespace
    {
        constexpr int kNextSlot = 31;   // the gloss map's: the next frame's volume
    }

    VolumeRender::~VolumeRender()
    {
        releaseDepthRequest();
        // The material keeps raw pointers to the textures, and a mesh instance may outlive us.
        if (_material) {
            _material->setBaseColorTexture(nullptr);
            _material->setEmissiveTexture(nullptr);
            _material->clearComponentTextures();
        }
    }

    void VolumeRender::setVolume(std::shared_ptr<const Volume3D> volume)
    {
        if (volume != _volume) {
            _uploadedVolume = nullptr;
            // A frame moving from next to own keeps its range.
            if (volume && volume == _next) {
                std::swap(_ownRange, _nextRange);
            } else {
                _ownRange = {};
            }
        }
        _volume = std::move(volume);
        syncRange();
    }

    void VolumeRender::setBlend(std::shared_ptr<const Volume3D> next, const float alpha)
    {
        if (next != _next) {
            _uploadedNext = nullptr;
            _nextRange = {};
        }
        _next = std::move(next);
        _alpha = std::isfinite(alpha) ? std::clamp(alpha, 0.0f, 1.0f) : 0.0f;
        syncRange();
    }

    bool VolumeRender::blending() const
    {
        return _volume && _volume->valid() && _next && _alpha > 0.0f && _next != _volume && _next->valid() &&
               _next->dims == _volume->dims;
    }

    void VolumeRender::syncRange()
    {
        const auto measure = [](Range& range, const Volume3D* volume) {
            if (range.volume != volume || range.version != (volume ? volume->version : 0)) {
                range = {volume, volume ? volume->version : 0, 0.0f, 0.0f};
                if (volume) std::tie(range.min, range.max) = volume->valueRange();
            }
        };
        measure(_ownRange, _volume.get());
        const bool mixing = blending();
        measure(_nextRange, mixing ? _next.get() : nullptr);
        // The range moves with the mix, so the colours do not jump from frame to frame.
        const float t = mixing ? _alpha : 0.0f;
        _valueMin = _ownRange.min + (_nextRange.min - _ownRange.min) * t;
        _valueMax = _ownRange.max + (_nextRange.max - _ownRange.max) * t;
    }

    void VolumeRender::setTransferFunction(const int index)
    {
        const int count = static_cast<int>(presets::names().size());
        _transferFunction = std::clamp(index, 0, count - 1);
        _stops.clear();
        ++_transferVersion;
    }

    void VolumeRender::setTransferStops(std::vector<TFStop> stops, const StopSpace space)
    {
        cleanStops(stops);
        _stops = std::move(stops);
        _stopSpace = space;
        ++_transferVersion;
    }

    TransferFunction1D VolumeRender::transferFunctionInUse() const
    {
        return transferOf(_transferFunction, _stops, _stopSpace);
    }

    void VolumeRender::setOpacityStops(std::vector<OpacityStop> stops, const StopSpace space)
    {
        _opacity = OpacityFunction1D(std::move(stops));
        _opacitySpace = space;
        if (!_opacity.empty()) {
            _opacityFrom = OpacityFrom::Function;
        } else if (_opacityFrom == OpacityFrom::Function) {
            _opacityFrom = OpacityFrom::Ramp;
        }
        ++_transferVersion;
    }

    bool VolumeRender::opacityFromTable() const
    {
        return _opacityFrom == OpacityFrom::TransferFunction || (_opacityFrom == OpacityFrom::Function && !_opacity.empty());
    }

    std::vector<float> VolumeRender::transferTable() const
    {
        std::vector<float> table = transferFunctionInUse().generateLUTFlat(kTransferTexels);
        if (_opacityFrom == OpacityFrom::Function && !_opacity.empty()) {
            // Entry i stands for the value i / (count - 1) of the way across the window.
            const bool values = _opacitySpace == StopSpace::Values;
            const std::vector<float> alpha = opacityTable(_opacity, values ? effectiveWindowMin() : 0.0f,
                values ? effectiveWindowMax() : 1.0f, kTransferTexels);
            for (size_t i = 0; i < alpha.size(); ++i) {
                table[i * 4 + 3] = alpha[i];
            }
        }
        return table;
    }

    void VolumeRender::setGradientLow(const float value)
    {
        if (!std::isfinite(value)) return;
        _gradientLow = std::clamp(value, 0.0f, 1.0f);
        ++_gradientVersion;
    }

    void VolumeRender::setGradientHigh(const float value)
    {
        if (!std::isfinite(value)) return;
        _gradientHigh = std::clamp(value, 0.0f, 1.0f);
        ++_gradientVersion;
    }

    void VolumeRender::setGradientOpacityStops(std::vector<OpacityStop> stops, const StopSpace space)
    {
        _gradientFunction = OpacityFunction1D(std::move(stops));
        _gradientSpace = space;
        ++_gradientVersion;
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
        if (!detail_components::finite(value)) return;
        _clipMin[0] = std::clamp(value.getX(), 0.0f, 1.0f);
        _clipMin[1] = std::clamp(value.getY(), 0.0f, 1.0f);
        _clipMin[2] = std::clamp(value.getZ(), 0.0f, 1.0f);
    }

    void VolumeRender::setClipMax(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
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
        // Recompose the shader only when the wanted variant (mode, lighting, isosurface) changed.
        const std::string wanted = wantedVariant();
        if (_drawn && wanted == _shaderKey) {
            return;
        }
        _shaderKey = wanted;
        if (auto* existing = e->findComponent<RenderComponent>(); existing && _material) {
            detail_components::removeDrawn(*existing, _material.get());
        }
        _material.reset();

        std::vector<std::shared_ptr<VolumeShaderComponent>> components;
        _channelsComponent.reset();
        _channelsTransferUploaded = 0;   // a new material needs the textures re-bound
        if (_mode == Mode::Maximum) {
            components.push_back(std::make_shared<VolumeMaximumComponent>());
        } else {
            if (_isosurface) components.push_back(_isoComponent);
            components.push_back(std::make_shared<VolumeCompositeComponent>());
            const int channels = channelCount();
            const bool shaded = channelsShaded();
            if (channels > 0) {
                _channelsComponent = std::make_shared<VolumeChannelsComponent>(static_cast<size_t>(channels), shaded);
                components.push_back(_channelsComponent);
            }
            if (hasDetail()) components.push_back(_detailComponent);
            // With channels, each field is lit by its own gradient where they are mixed.
            if (_lighting && channels == 0) components.push_back(std::make_shared<VolumeLitComponent>());
            if (_gradientOpacity) components.push_back(_gradientComponent);
            if (_lighting || _isosurface || shaded || _gradientOpacity) components.push_back(_shadingComponent);
            // Last, so the other components keep their texture slots.
            if (_skipEmpty) components.push_back(_skipComponent);
        }
        _occupancyTexture.reset();
        _occupancyKey.clear();
        _gradientUploaded = 0;
        _composed = std::make_shared<ComposedVolumeShader>(
            composeVolumeShader(components, blendsFloatTexels(engine->graphicsDevice().get())));
        _components = std::move(components);   // the composed shader points at them
        if (!_composed->error.empty()) {
            spdlog::warn("[volumeRender] {}", _composed->error);
        }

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
        auto instance = std::make_unique<MeshInstance>(_quad, _material, e);
        instance->setCull(false);   // full-screen quad; the shader finds the box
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
        if (_volumeTexture && !(_volume && _volume->valid())) {
            // Unbind before freeing: the material keeps a raw pointer.
            _material->setBaseColorTexture(nullptr);
            _material->setComponentTexture(kNextSlot, nullptr);
            _volumeTexture.reset();
            _nextTexture.reset();
            _uploadedVolume = nullptr;
            _uploadedNext = nullptr;
        }
        if (_volume && _volume->valid() && (_uploadedVolume != _volume.get() || _uploadedVersion != _volume->version)) {
            auto uploaded = sharedVolumeTexture(_volume, device);
            _material->setBaseColorTexture(uploaded ? uploaded->texture.get() : nullptr);
            _volumeTexture = std::move(uploaded);   // after the rebind: frees the old one
            _uploadedVolume = _volume.get();
            _uploadedVersion = _volume->version;
        }
        // The next frame's texture: the one a later pair draws as its own, so each frame uploads once.
        const bool mixing = blending();
        if (mixing && (_uploadedNext != _next.get() || _uploadedNextVersion != _next->version)) {
            auto uploaded = sharedVolumeTexture(_next, device);
            _material->setComponentTexture(kNextSlot, uploaded ? uploaded->texture.get() : nullptr);
            _nextTexture = std::move(uploaded);     // after the rebind: frees the old one
            _uploadedNext = _next.get();
            _uploadedNextVersion = _next->version;
        } else if (!mixing && _nextTexture) {
            _material->setComponentTexture(kNextSlot, nullptr);
            _nextTexture.reset();
            _uploadedNext = nullptr;
        } else if (mixing && _nextTexture) {
            _material->setComponentTexture(kNextSlot, _nextTexture->texture.get());   // recomposing drops it
        }
        syncRange();    // a volume changed in place
        // Value-space opacity stops are laid across the window, so rebuild when it moves.
        const float window[2] = {effectiveWindowMin(), effectiveWindowMax()};
        const bool windowMoved = _opacityFrom == OpacityFrom::Function && !_opacity.empty() && _opacitySpace == StopSpace::Values &&
                                 (window[0] != _uploadedWindow[0] || window[1] != _uploadedWindow[1]);
        if (_uploadedTransfer != _transferVersion || windowMoved || !_transferTexture) {
            auto fresh = lookupTexture(device, transferTable(), kTransferTexels, 1, "VolumeTransfer");
            _material->setEmissiveTexture(fresh.get());
            _transferTexture = std::move(fresh);    // after the rebind: frees the old one
            _uploadedTransfer = _transferVersion;
            _uploadedWindow[0] = window[0];
            _uploadedWindow[1] = window[1];
        }

        // Gradient opacity: across the volume's gradients, or up to the last stop's magnitude.
        if (const int slot = _composed ? _composed->textureSlot(VolumeGradientOpacityComponent::textureName()) : -1; slot >= 0) {
            if (_volume && _volume->valid() && (_gradientOf != _volume.get() || _gradientOfVersion != _volume->version)) {
                _gradientMax = volumeGradientMax(*_volume);
                _gradientOf = _volume.get();
                _gradientOfVersion = _volume->version;
            }
            const bool magnitudes = !_gradientFunction.empty() && _gradientSpace == StopSpace::Values;
            const float top = magnitudes ? std::max(_gradientFunction.stops().back().position, 0.0f) : _gradientMax;
            if (_gradientUploaded != _gradientVersion || _gradientUploadedMax != top || !_gradientTexture) {
                const OpacityFunction1D function = _gradientFunction.empty() ? gradientOpacityRamp(_gradientLow, _gradientHigh)
                                                                             : _gradientFunction;
                const std::vector<float> factors = opacityTable(function, 0.0f, magnitudes ? top : 1.0f, kTransferTexels);
                std::vector<float> texels(factors.size() * 4);
                for (size_t i = 0; i < factors.size(); ++i) {
                    texels[i * 4] = texels[i * 4 + 1] = texels[i * 4 + 2] = texels[i * 4 + 3] = factors[i];
                }
                _gradientTexture = lookupTexture(device, texels, kTransferTexels, 1, "VolumeGradientOpacity");
                _gradientUploaded = _gradientVersion;
                _gradientUploadedMax = top;
            }
            _gradientComponent->gradientMax = top;
            _gradientComponent->tableSize = static_cast<float>(kTransferTexels);
            _material->setComponentTexture(slot, _gradientTexture.get());
        }

        if (const int slot = _composed ? _composed->textureSlot(VolumeDetailComponent::textureName()) : -1; slot >= 0) {
            if (hasDetail() && (_detailUploaded != _detailVolume.get() || _detailUploadedVersion != _detailVolume->version ||
                                   !_detailTexture)) {
                auto fresh = sharedVolumeTexture(_detailVolume, device);
                _detailTexture = std::move(fresh);
                _detailUploaded = _detailVolume.get();
                _detailUploadedVersion = _detailVolume->version;
                std::tie(_detailMin, _detailMax) = _detailVolume->valueRange();
            }
            _material->setComponentTexture(slot, _detailTexture ? _detailTexture->texture.get() : nullptr);
        }

        // One volume per channel plus a lookup texture with one transfer-function row each.
        if (!_channelsComponent || !_composed) {
            return;
        }
        const std::vector<int> drawn = drawnChannels();
        if (drawn.size() != _channelsComponent->channels.size()) {
            return;   // the shader is made over for the new count on the next update
        }
        uint64_t rows = _channelsTransferVersion;
        for (size_t j = 0; j < drawn.size(); ++j) {
            Channel& c = _channels[static_cast<size_t>(drawn[j])];
            if (c.uploaded != c.volume.get() || c.uploadedVersion != c.volume->version || !c.texture) {
                auto fresh = sharedVolumeTexture(c.volume, device);
                c.texture = std::move(fresh);   // keep the old one alive until now so its address isn't reused at once
                c.uploaded = c.volume.get();
                c.uploadedVersion = c.volume->version;
                std::tie(c.valueMin, c.valueMax) = c.volume->valueRange();
            }
            _material->setComponentTexture(_composed->textureSlot(VolumeChannelsComponent::volumeName(j)),
                c.texture ? c.texture->texture.get() : nullptr);
            rows = rows * 31 + static_cast<uint64_t>(drawn[j]) + 1;   // which channel has which row
        }
        if (rows != _channelsTransferUploaded || !_channelsTransferTexture) {
            std::vector<float> texels;
            texels.reserve(drawn.size() * kTransferTexels * 4);
            for (const int index : drawn) {
                const Channel& c = _channels[static_cast<size_t>(index)];
                const auto row = transferOf(c.look.transferFunction, c.stops, c.stopSpace).generateLUTFlat(kTransferTexels);
                texels.insert(texels.end(), row.begin(), row.end());
            }
            TextureOptions options;
            options.width = kTransferTexels;
            options.height = static_cast<uint32_t>(drawn.size());
            options.depth = 1;
            options.format = PixelFormat::PIXELFORMAT_RGBA32F;
            options.mipmaps = false;
            options.numLevels = 1;
            options.minFilter = FilterMode::FILTER_LINEAR;
            options.magFilter = FilterMode::FILTER_LINEAR;
            options.name = "VolumeChannelsTransfer";
            auto fresh = std::make_shared<Texture>(device, options);
            fresh->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            fresh->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            fresh->setLevelData(0, reinterpret_cast<const uint8_t*>(texels.data()), texels.size() * sizeof(float));
            fresh->upload();
            _channelsTransferTexture = std::move(fresh);
            _channelsTransferUploaded = rows;
        }
        _material->setComponentTexture(_composed->textureSlot(VolumeChannelsComponent::transferName()),
            _channelsTransferTexture.get());
    }

    void VolumeRender::syncOccupancy()
    {
        const int slot = _composed ? _composed->textureSlot(VolumeSkipComponent::textureName()) : -1;
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        if (slot < 0 || !_material || !engine || !engine->graphicsDevice()) {
            _emptySpace = 0.0f;
            return;
        }
        const bool haveVolume = _volume && _volume->valid();
        const Vec3i cells = haveVolume ? occupancyCells(_volume->dims) : Vec3i{1, 1, 1};
        const std::vector<int> drawn = drawnChannels();
        const Volume3D* next = blending() ? _next.get() : nullptr;

        // Everything the occupancy marks depend on, per drawn volume.
        struct Marked
        {
            size_t ranges;
            const Volume3D* volume;
            VolumeVisibility look;
            uint64_t transfer;
        };
        std::vector<Marked> marked;
        if (haveVolume) {
            Marked own{0, _volume.get(), {}, _transferVersion};
            own.look.windowMin = effectiveWindowMin();
            own.look.windowMax = effectiveWindowMax();
            own.look.density = _density;
            own.look.threshold = _threshold;
            own.look.alphaFromTransfer = opacityFromTable();
            own.look.isosurface = _isosurface;
            own.look.isovalue = _isovalue;
            marked.push_back(std::move(own));
            for (const int index : drawn) {
                const Channel& c = _channels[static_cast<size_t>(index)];
                Marked channel{static_cast<size_t>(index) + 1, c.volume.get(), {}, _channelsTransferVersion};
                channel.look.windowMin = c.windowMin();
                channel.look.windowMax = c.windowMax();
                channel.look.density = c.look.density;
                channel.look.threshold = std::min(c.look.threshold, 0.999f);
                channel.look.alphaFromTransfer = c.look.opacityFrom == OpacityFrom::TransferFunction;
                channel.look.isosurface = c.look.isosurface;
                channel.look.isovalue = c.look.isovalue;
                marked.push_back(std::move(channel));
            }
        }
        std::vector<float> key{static_cast<float>(cells[0]), static_cast<float>(cells[1]), static_cast<float>(cells[2])};
        for (const uint64_t n : {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(next)), next ? next->version : uint64_t{0}}) {
            key.push_back(static_cast<float>(n & 0xffffff));
            key.push_back(static_cast<float>((n >> 24) & 0xffffff));
        }
        for (const Marked& m : marked) {
            const VolumeVisibility& look = m.look;
            // Each 64-bit version as two 24-bit floats (exact in float).
            for (const uint64_t n : {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(m.volume)), m.volume->version, m.transfer}) {
                key.push_back(static_cast<float>(n & 0xffffff));
                key.push_back(static_cast<float>((n >> 24) & 0xffffff));
            }
            key.insert(key.end(), {static_cast<float>(m.ranges), look.windowMin, look.windowMax, look.density, look.threshold,
                look.alphaFromTransfer ? 1.0f : 0.0f, look.isosurface ? 1.0f : 0.0f, look.isovalue});
        }

        if (key != _occupancyKey || !_occupancyTexture) {
            std::vector<uint8_t> occupied(static_cast<size_t>(cells[0]) * static_cast<size_t>(cells[1]) * static_cast<size_t>(cells[2]),
                haveVolume ? uint8_t{0} : uint8_t{1});
            // A frame moving from next to own keeps its grid.
            if (haveVolume && _nextRanges.volume == _volume.get() && _nextRanges.version == _volume->version &&
                _nextRanges.grid.cells == cells) {
                std::swap(_ranges[0], _nextRanges);
            }
            if (next && (_nextRanges.volume != next || _nextRanges.version != next->version || _nextRanges.grid.cells != cells)) {
                _nextRanges = {next, next->version, volumeRangeGrid(*next, cells)};
            }
            for (Marked& m : marked) {
                Ranges& ranges = _ranges[m.ranges];
                if (ranges.volume != m.volume || ranges.version != m.volume->version || ranges.grid.cells != cells) {
                    ranges.grid = volumeRangeGrid(*m.volume, cells);
                    ranges.volume = m.volume;
                    ranges.version = m.volume->version;
                }
                if (m.look.alphaFromTransfer) {
                    m.look.setTransferTable(m.ranges == 0
                        ? transferTable()
                        : transferOf(_channels[m.ranges - 1].look.transferFunction, _channels[m.ranges - 1].stops,
                              _channels[m.ranges - 1].stopSpace).generateLUTFlat(kTransferTexels));
                }
                if (m.ranges == 0 && next) {
                    // Between two frames a cell holds anything between the two: mark by both ranges.
                    VolumeRangeGrid both = ranges.grid;
                    for (size_t i = 0; i < both.size(); ++i) {
                        both.lo[i] = std::min(both.lo[i], _nextRanges.grid.lo[i]);
                        both.hi[i] = std::max(both.hi[i], _nextRanges.grid.hi[i]);
                    }
                    markVisible(occupied, both, m.look);
                    continue;
                }
                markVisible(occupied, ranges.grid, m.look);
            }
            if (occupied != _occupancy || cells != _occupancyCells || !_occupancyTexture) {
                const std::vector<float> texels(occupied.begin(), occupied.end());
                TextureOptions options;
                options.width = static_cast<uint32_t>(cells[0]);
                options.height = static_cast<uint32_t>(cells[1]);
                options.depth = static_cast<uint32_t>(cells[2]);
                options.format = PixelFormat::PIXELFORMAT_R32F;
                options.volume = true;
                options.mipmaps = false;
                options.numLevels = 1;
                options.minFilter = FilterMode::FILTER_NEAREST;
                options.magFilter = FilterMode::FILTER_NEAREST;
                options.name = "VolumeOccupancy";
                auto fresh = std::make_shared<Texture>(engine->graphicsDevice().get(), options);
                fresh->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
                fresh->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
                fresh->setAddressW(AddressMode::ADDRESS_CLAMP_TO_EDGE);
                fresh->setLevelData(0, reinterpret_cast<const uint8_t*>(texels.data()), texels.size() * sizeof(float));
                fresh->upload();
                _occupancyTexture = std::move(fresh);   // keep the old one alive until now so its address isn't reused at once
                _occupancy = std::move(occupied);
                _occupancyCells = cells;
                const auto empty = std::count(_occupancy.begin(), _occupancy.end(), uint8_t{0});
                _emptySpace = static_cast<float>(empty) / static_cast<float>(_occupancy.size());
            }
            _occupancyKey = std::move(key);
        }
        _material->setComponentTexture(slot, _occupancyTexture.get());
        _skipComponent->cells = {static_cast<float>(cells[0]), static_cast<float>(cells[1]), static_cast<float>(cells[2])};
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

    void VolumeRender::postUpdate(const float dt)
    {
        ensureDrawn();
        if (!_material) {
            return;
        }
        syncTextures();

        // No volume draws nothing: the isosurface and channel paths ignore density.
        if (auto* render = entity()->findComponent<RenderComponent>()) {
            const bool hasVolume = _volume && _volume->valid();
            for (MeshInstance* instance : render->meshInstances()) {
                if (instance && instance->material() == _material.get()) {
                    instance->setVisible(hasVolume);
                }
            }
        }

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

        // Fewer samples while the view moves; full quality once it has settled.
        constexpr float kSettleSeconds = 0.15f;
        std::array<float, 32> view{};
        std::copy(std::begin(d.invViewProjection), std::end(d.invViewProjection), view.begin());
        std::copy(std::begin(d.worldToLocal), std::end(d.worldToLocal), view.begin() + 16);
        if (_haveLastView && view != _lastView) {
            _stillFor = 0.0f;
        } else {
            _stillFor = _haveLastView ? _stillFor + std::max(dt, 0.0f) : kSettleSeconds;
        }
        _lastView = view;
        _haveLastView = true;
        const bool moving = _stillFor < kSettleSeconds;
        _stepsInUse = moving ? std::max(static_cast<int>(std::lround(static_cast<float>(_steps) * _interactiveQuality)), 8) : _steps;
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
        d.clipMax[3] = blending() && _nextTexture ? _alpha : 0.0f;
        // The quad covers the screen, so report the volume's box instead (for framing and C API bounds).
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
        d.viewPosition[3] = static_cast<float>(_stepsInUse);
        forward.store(d.cameraForward);
        d.cameraForward[3] = _threshold;
        d.volumeDims[3] = opacityFromTable() ? 1.0f : 0.0f;
        _shadingComponent->ambient = _ambient;
        _shadingComponent->specular = _specular;
        _shadingComponent->shininess = _shininess;
        _isoComponent->isovalue = _isovalue;
        _isoComponent->color = {_isoColor[0], _isoColor[1], _isoColor[2], _isoColor[3]};
        _detailComponent->windowMin = _detailMin;
        _detailComponent->windowMax = _detailMax;
        _detailComponent->colorStrength = _detailStrength;
        _detailComponent->opacityStrength = _detailOpacity;
        if (_detailVolume && _detailVolume->valid()) {
            for (size_t a = 0; a < 3; ++a) {
                _detailComponent->dims[a] = static_cast<float>(std::max(_detailVolume->dims[a], 2));
            }
        }
        if (_channelsComponent) {
            _channelsComponent->lit = _lighting;
            const std::vector<int> drawn = drawnChannels();
            for (size_t j = 0; j < drawn.size() && j < _channelsComponent->channels.size(); ++j) {
                const Channel& c = _channels[static_cast<size_t>(drawn[j])];
                auto& out = _channelsComponent->channels[j];
                out.windowMin = c.windowMin();
                out.windowMax = c.windowMax();
                out.density = c.look.density;
                out.threshold = c.look.threshold;
                out.alphaFromTransfer = c.look.opacityFrom == OpacityFrom::TransferFunction;
                out.isosurface = c.look.isosurface;
                out.isovalue = c.look.isovalue;
                out.isoColor = c.look.isoColor;
                for (size_t a = 0; a < 3; ++a) {
                    out.dims[a] = static_cast<float>(std::max(c.volume->dims[a], 2));
                }
            }
        }
        syncOccupancy();
        if (_composed && _composed->uniformFloatCount > 0) {
            _composed->writeUniforms(_material->componentUniforms(_composed->uniformFloatCount));
        }
        const float lo = effectiveWindowMin();
        const float hi = effectiveWindowMax();
        d.cameraParams[0] = camera->nearClip();
        d.cameraParams[1] = camera->farClip();
        d.cameraParams[2] = lo;
        d.cameraParams[3] = 1.0f / std::max(hi - lo, 1e-20f);
        if (Engine* engine = cameraEntity->findEngine()) {
            _material->setOutput(engine->graphicsDevice().get(), engine->scene() ? engine->scene()->exposureFor(camera) : 1.0f);
        }
    }

    const Material* VolumeRender::drawnMaterial() const { return _material.get(); }
}
