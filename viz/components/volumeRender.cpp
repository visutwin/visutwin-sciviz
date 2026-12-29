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
#include <chrono>
#include <cstring>
#include <functional>
#include <future>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "framework/components/camera/cameraComponent.h"
#include "framework/components/componentRegistry.h"
#include "framework/components/componentSystem.h"
#include "framework/components/light/lightComponent.h"
#include "framework/components/render/primitiveGeometry.h"
#include "framework/components/render/renderComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "platform/graphics/blendState.h"
#include "platform/graphics/depthState.h"
#include "platform/graphics/texture.h"
#include "scene/camera.h"
#include "scene/light.h"
#include "scene/lighting/lightTextureAtlas.h"
#include "scene/materials/shaderMaterial.h"
#include "scene/materials/standardMaterial.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "scene/renderer/shadowMap.h"
#include "scene/scene.h"
#include "scene/shader-lib/slangShaders.h"
#include "spdlog/spdlog.h"

#include "../algorithms/volumeBricks.h"
#include "../algorithms/volumeOverview.h"
#include "../bridge/sharedVolumeTexture.h"
#include "../bridge/streamedBricks.h"
#include "backgroundReads.h"
#include "../bridge/volumeTexture3d.h"
#include "../data/transferFunctionPresets.h"
#include "../rendering/volumeOpacity.h"
#include "../rendering/volumeShaderComponents.h"
#include "../rendering/volumeShaderComposer.h"

namespace vis
{
    static_assert(VolumeRender::kMissingValue == kVolumeMissingValue);

    using namespace visutwin::canvas;

    namespace
    {
        /// False with an engine whose casters cast for every light.
        template <class Instance>
        bool castOnlyFor(Instance& instance, const Light* light)
        {
            if constexpr (requires { instance.setOnlyLight(light); }) {
                instance.setOnlyLight(light);
                return true;
            } else {
                return false;
            }
        }

        template <class Instance>
        constexpr bool kCastsForOne = requires(Instance& instance, const Light* light) { instance.setOnlyLight(light); };

        constexpr size_t kMaxCasters = 4;
        constexpr int kCasterTexels = 128;  // along a side of each face
    }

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
            float decode[11][4] = {};
            float bricks[4] = {1, 1, 1, static_cast<float>(kBrickCells)};
            float brickAtlas[4] = {1, 1, 1, 0};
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

        /// Called with the components' uniforms as they are drawn, for what the renderer settles
        /// after the update; empty for nothing.
        void setAtDraw(std::function<void(std::span<float>)> atDraw) { _atDraw = std::move(atDraw); }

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
            if (_atDraw) {
                _atDraw(_components);
            }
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
        mutable std::vector<float> _components;
        std::function<void(std::span<float>)> _atDraw;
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
            return _drawBricks ? "maximum+bricks" : "maximum";   // the largest value alone: nothing to light, no surface in it
        }
        std::string key = _isosurface ? "isosurface+composite" : "composite";
        const int channels = channelCount();
        const bool shaded = channelsShaded();
        if (channels > 0) key += "+channels" + std::to_string(channels) + (shaded ? "s" : "");
        if (hasDetail()) key += "+detail";
        // With channels, each field is lit by its own gradient where they are mixed.
        if (_lighting && channels == 0) key += "+lit";
        if (_gradientOpacity) key += "+gradientOpacity";
        if (_lighting || _isosurface || shaded || _gradientOpacity) {
            key += !sceneLit() ? "+shading" : (_receiving ? "+sceneShadingReceiving" : "+sceneShading");
        }
        if (_skipEmpty) key += "+skip";
        if (_drawBricks) key += "+bricks";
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
        // Steps of rays through the light grid done on the drawing thread at most: about a millisecond or two.
        constexpr size_t kLightSamplesHere = size_t{1} << 20;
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
            _material->setAtDraw({});
        }
        for (const Caster& caster : _casters) {
            // An instance left behind casts nothing.
            caster.material->setOpacityMap(nullptr);
            caster.material->setOpacity(0.0f);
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
        return _alpha > 0.0f && blendable();
    }

    bool VolumeRender::blendable() const
    {
        if (_bricks || !_volume || !_volume->valid() || !_next || _next == _volume || !_next->valid() || _next->dims != _volume->dims) {
            return false;
        }
        if (_volume->detail) return _next->detail && StreamedBricks::alike(*_volume->detail, *_next->detail);
        return !_streamed && !_next->detail;
    }

    void VolumeRender::syncRange()
    {
        const auto measure = [](Range& range, const Volume3D* volume) {
            if (range.volume != volume || range.version != (volume ? volume->version : 0)) {
                range = {volume, volume ? volume->version : 0, 0.0f, 0.0f};
                if (volume && volume->detail) std::tie(range.min, range.max) = std::pair(volume->detail->min, volume->detail->max);
                else if (volume) std::tie(range.min, range.max) = volume->valueRange();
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
        _sceneShading.reset();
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
            if (_lighting || _isosurface || shaded || _gradientOpacity) {
                if (sceneLit()) {
                    _sceneShading = std::make_shared<VolumeSceneShadingComponent>(_receiving);
                    components.push_back(_sceneShading);
                } else {
                    components.push_back(_shadingComponent);
                }
            }
            // Last, so the other components keep their texture slots.
            if (_skipEmpty) components.push_back(_skipComponent);
        }
        _occupancyTexture.reset();
        _occupancyKey.clear();
        _gradientUploaded = 0;
        _composed = std::make_shared<ComposedVolumeShader>(
            composeVolumeShader(components, blendsFloatTexels(engine->graphicsDevice().get()), _drawBricks));
        _components = std::move(components);   // the composed shader points at them
        if (sizeof(VolumeRenderMaterial::Data) + _composed->uniformFloatCount * sizeof(float) > kPerDrawUniformCapacity) {
            spdlog::warn("[volumeRender] the uniforms of {} are more than a draw can have", _shaderKey);
        }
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

        bindVolume();
        if (_receiving && _sceneShading) {
            _material->setAtDraw([this](const std::span<float> block) { writeSuns(block); });
        }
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
        instance->setReceiveShadows(true);  // else the shadow maps are not bound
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
        if (_uploadedPrecision != _precision) {
            _uploadedVolume = _uploadedNext = _detailUploaded = nullptr;
            for (Channel& c : _channels) c.uploaded = nullptr;
            _uploadedPrecision = _precision;
        }
        if (!_bricks && !_streamed && _volume && _volume->valid() && (_uploadedVolume != _volume.get() || _uploadedVersion != _volume->version)) {
            auto uploaded = sharedVolumeTexture(_volume, device, _precision);
            _material->setBaseColorTexture(uploaded ? uploaded->texture.get() : nullptr);
            _volumeTexture = std::move(uploaded);   // after the rebind: frees the old one
            _drawnDims = _volume->dims;
            _drawnDomain = _volume->domain;
            _uploadedVolume = _volume.get();
            _uploadedVersion = _volume->version;
        }
        // The next frame's texture: the one a later pair draws as its own, so each frame uploads once.
        const bool mixing = blending() && !_streamed;
        if (mixing && (_uploadedNext != _next.get() || _uploadedNextVersion != _next->version)) {
            auto uploaded = sharedVolumeTexture(_next, device, _precision);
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
                const auto fits = fitting(_detailVolume, device);
                _detailDims = fits->dims;
                auto fresh = sharedVolumeTexture(fits, device, _precision);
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
                const auto fits = fitting(c.volume, device);
                c.textureDims = fits->dims;
                auto fresh = sharedVolumeTexture(fits, device, _precision);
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
            Marked own{0, _volume.get(), ownVisibility(), _transferVersion};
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
                _nextRanges = {next, next->version, next->detail ? detailRangeGrid(*next->detail, cells) : volumeRangeGrid(*next, cells)};
            }
            for (Marked& m : marked) {
                Ranges& ranges = _ranges[m.ranges];
                if (ranges.volume != m.volume || ranges.version != m.volume->version || ranges.grid.cells != cells) {
                    // A channel is drawn from the overview, the volume itself from the detail.
                    ranges.grid = m.ranges == 0 && m.volume->detail ? detailRangeGrid(*m.volume->detail, cells) : volumeRangeGrid(*m.volume, cells);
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

    int VolumeRender::brickCount() const
    {
        return _drawBricks ? static_cast<int>(shownBricks()->bricks) : 0;
    }

    bool VolumeRender::computing() const { return _lightWork.valid() || (_bricks && _bricks->busy()) || (_streamed && _streamed->busy()); }

    int VolumeRender::brickLevel() const { return _drawBricks ? shownBricks()->level : 0; }

    VolumeVisibility VolumeRender::ownVisibility() const
    {
        VolumeVisibility look;
        look.windowMin = effectiveWindowMin();
        look.windowMax = effectiveWindowMax();
        look.density = _density;
        look.threshold = _threshold;
        look.alphaFromTransfer = opacityFromTable();
        look.isosurface = _isosurface;
        look.isovalue = _isovalue;
        return look;
    }

    std::shared_ptr<const Volume3D> VolumeRender::fitting(const std::shared_ptr<const Volume3D>& volume, GraphicsDevice* device) const
    {
        const int longest = std::max({volume->dims[0], volume->dims[1], volume->dims[2]});
        const int most = maxVolumeTextureSize(*device);
        if (longest <= most) {
            return volume;
        }
        const int step = (longest - 1 + most - 2) / (most - 1);
        spdlog::warn("[volumeRender] a channel or detail volume of {} samples a side is more than a texture holds: one in {} is drawn",
            longest, step);
        return std::make_shared<Volume3D>(coarseVolume(*volume, step));
    }

    const BrickedVolume::Shown* VolumeRender::shownBricks() const
    {
        return _streamed ? _streamed->shown() : _bricks ? _bricks->shown() : nullptr;
    }

    BrickView VolumeRender::brickView() const
    {
        BrickView view;
        Entity* cameraEntity = findCamera();
        auto* component = cameraEntity ? cameraEntity->findComponent<CameraComponent>() : nullptr;
        Camera* camera = component ? component->camera() : nullptr;
        if (!camera) {
            return view;
        }
        const Domain3D& box = _volume->domain;
        const Vec3i& dims = _volume->detail->dims;
        const Matrix4& world = entity()->worldTransform();
        const Matrix4 projection = camera->projectionMatrix();
        float lens[16];
        projection.store(lens);
        (projection * cameraEntity->worldTransform().inverse() * world).store(view.toClip.data());
        // From samples to the volume's space first.
        float largest = 0.0f;
        for (size_t a = 0; a < 3; ++a) {
            const float step = (box.max[a] - box.min[a]) / static_cast<float>(std::max(dims[a] - 1, 1));
            const Vector4 axis = world.getColumn(static_cast<int>(a));
            largest = std::max(largest, step * Vector3(axis.getX(), axis.getY(), axis.getZ()).length());
            for (size_t r = 0; r < 4; ++r) {
                view.toClip[12 + r] += view.toClip[4 * a + r] * box.min[a];
                view.toClip[4 * a + r] *= step;
            }
        }
        const auto& target = camera->renderTarget();
        const int height = target ? target->height() : entity()->findEngine()->graphicsDevice()->size().second;
        view.pixels = std::abs(lens[5]) * 0.5f * static_cast<float>(height) * largest;
        view.known = view.pixels > 0.0f;
        return view;
    }

    void VolumeRender::syncBricks()
    {
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        GraphicsDevice* device = engine ? engine->graphicsDevice().get() : nullptr;
        if (!device) {
            return;
        }
        const size_t budget = static_cast<size_t>(static_cast<double>(_textureBudget) * 1048576.0);
        const bool streamed = _volume && _volume->valid() && _volume->detail;
        bool cut = false;
        if (_volume && _volume->valid() && !streamed) {
            if (_precision != VolumePrecision::Full && (_gapsOf != _volume.get() || _gapsOfVersion != _volume->version)) {
                _gaps = hasGaps(*_volume);
                _gapsOf = _volume.get();
                _gapsOfVersion = _volume->version;
            }
            const VolumePrecision precision = usablePrecision(_precision, _gaps, detail_volumeTexture::formatSupport(*device));
            cut = _volume->data.size() * bytesPerSample(precision) > budget ||
                  std::max({_volume->dims[0], _volume->dims[1], _volume->dims[2]}) > maxVolumeTextureSize(*device);
        }
        const auto look = [this] {
            syncRange();
            VolumeVisibility out = ownVisibility();
            if (_mode == Mode::Maximum) {
                // The largest value counts whether or not it shows, unless it is a ramp's.
                out.isosurface = false;
                out.density = 1.0f;
                if (out.alphaFromTransfer) {
                    out.alphaFromTransfer = false;
                    out.threshold = -1.0f;
                }
            } else if (out.alphaFromTransfer) {
                out.setTransferTable(transferTable());
            }
            return out;
        };
        if (streamed) {
            if (!_streamed) _streamed = std::make_unique<StreamedBricks>();
            const auto memory = static_cast<size_t>(static_cast<double>(_brickMemory) * 1048576.0);
            _streamed->update({_volume->detail, blendable() ? _next->detail : nullptr, blending(), _precision, budget, memory, look(), brickView()}, device);
            _drawBricks = shownBricks() != nullptr;
        } else if (cut) {
            if (!_bricks) _bricks = std::make_unique<BrickedVolume>();
            _streamed.reset();
            _bricks->update({_volume, _precision, budget, look()}, device);
            _drawBricks = shownBricks() != nullptr;
        } else if (_bricks || _streamed) {
            _drawBricks = false;
            _uploadedVolume = nullptr;
            bindVolume();
            _bricks.reset();
            _streamed.reset();
        }
        if (streamed) _bricks.reset();
        if (_drawBricks) {
            _drawnDims = shownBricks()->dims;
            _drawnDomain = _streamed ? _volume->domain : shownBricks()->domain;
        }
        if (_material && _shaderKey == wantedVariant()) {
            bindVolume();
        }
    }

    void VolumeRender::bindVolume()
    {
        if (_drawBricks) {
            const BrickedVolume::Shown& shown = *shownBricks();
            if (_material) {
                _material->setBaseColorTexture(shown.atlas.get());
                _material->setComponentTexture(kNextSlot, shown.index.get());
            }
            _atlas = shown.atlas;   // after the rebind: frees the old ones
            _brickIndex = shown.index;
            _volumeTexture.reset();
            _nextTexture.reset();
            _uploadedVolume = _uploadedNext = nullptr;
            return;
        }
        if (_material) {
            _material->setBaseColorTexture(_volumeTexture ? _volumeTexture->texture.get() : nullptr);
            if (_brickIndex) _material->setComponentTexture(kNextSlot, nullptr);
        }
        _atlas.reset();
        _brickIndex.reset();
    }

    bool VolumeRender::sceneLit() const
    {
        return _lightFrom == LightFrom::Scene && _mode == Mode::Composite;
    }

    int VolumeRender::lightCount() const
    {
        return _sceneShading ? static_cast<int>(std::min(_sceneShading->lights.size(), VolumeSceneShadingComponent::kMaxLights)) : 0;
    }

    void VolumeRender::syncLights(const CameraComponent& camera)
    {
        Engine* engine = entity()->findEngine();
        GraphicsDevice* device = engine->graphicsDevice().get();
        const Scene* scene = engine->scene().get();
        const auto* render = entity()->findComponent<RenderComponent>();
        if (!scene || !render || (!sceneLit() && !_castShadows)) {
            _receiving = false;
            syncCasters(device, {});
            return;
        }

        struct Found
        {
            const LightComponent* source;
            VolumeSceneShadingComponent::Light light;
            float brightness;
        };
        std::vector<Found> found;
        int casters = 0;
        int sun = 0;
        bool receives = false;
        std::array<EntityId, VolumeSceneShadingComponent::kMaxSuns> suns{};
        std::optional<ShadowType> sunType;
        const Matrix4& world = entity()->worldTransform();
        const Vector3 middle = world.transformPoint(Vector3((_drawnDomain.min[0] + _drawnDomain.max[0]) * 0.5f,
            (_drawnDomain.min[1] + _drawnDomain.max[1]) * 0.5f, (_drawnDomain.min[2] + _drawnDomain.max[2]) * 0.5f));
        const float reach = world.transformPoint(Vector3(_drawnDomain.max[0], _drawnDomain.max[1], _drawnDomain.max[2])).distance(middle);
        for (const LightComponent* source : instancesOf<LightComponent>(scene->componentRegistry())) {
            if (!source || !source->active() || (source->mask() & MASK_AFFECT_DYNAMIC) == 0u) continue;
            const bool reachesLayer = std::any_of(render->layers().begin(), render->layers().end(),
                [&](const int layer) { return source->rendersLayer(layer) && camera.rendersLayer(layer); });
            if (!reachesLayer) continue;
            const float intensity = std::max(source->renderIntensity(scene->physicalUnits()), 0.0f);
            const bool directional = source->type() == LightType::LIGHTTYPE_DIRECTIONAL;
            if (source->castShadows()) ++casters;
            Found f{source, {}, intensity};
            // The renderer gives shadow maps to directional lights in this order, all of the first's type.
            if (directional && source->castShadows() && source->light() && source->light()->shadowMap() &&
                sun < static_cast<int>(suns.size()) && (!sunType || *sunType == source->light()->shadowType())) {
                sunType = source->light()->shadowType();
                if (*sunType != SHADOW_VSM_16F) {     // moments, not depths
                    f.light.sun = sun;
                    receives = true;
                    suns[static_cast<size_t>(sun)] = source->entity()->id();
                }
                ++sun;
            }
            if (!(intensity > 0.0f)) continue;
            using Kind = VolumeSceneShadingComponent::LightKind;
            f.light.kind = directional ? Kind::Directional : (source->type() == LightType::LIGHTTYPE_SPOT ? Kind::Spot : Kind::Point);
            const Vector3 along = source->direction().lengthSquared() > 1.0e-8f ? source->direction().normalized() : Vector3(0.0f, -1.0f, 0.0f);
            const Vector3 place = directional ? along * -1.0f : source->position();
            f.light.place = {place.getX(), place.getY(), place.getZ()};
            f.light.direction = {along.getX(), along.getY(), along.getZ()};
            if (f.light.kind == Kind::Spot) {
                // As the engine turns and opens the shadow camera.
                const Vector4 x = source->entity()->worldTransform().getColumn(0);
                const Vector3 right = Vector3(x.getX(), x.getY(), x.getZ()).normalized() *
                    (1.0f / std::tan(std::clamp(source->outerConeAngle(), 0.01f, 89.5f) * 0.017453292f));
                f.light.right = {right.getX(), right.getY(), right.getZ()};
            }
            f.light.shadowStrength = std::clamp(source->shadowIntensity(), 0.0f, 1.0f);
            f.light.shadowBias = f.light.kind == Kind::Point && source->light() ? std::max(-source->light()->shadowBias(), 0.0f) : 0.0f;
            const Color color = source->color();
            f.light.radiance = {gammaToLinear(color.r) * intensity, gammaToLinear(color.g) * intensity, gammaToLinear(color.b) * intensity};
            f.light.range = source->range();
            f.light.linearFalloff = source->falloffMode() == LightFalloff::LIGHTFALLOFF_LINEAR;
            constexpr float kRadians = 0.017453292f;
            f.light.outerCos = std::cos(std::max(source->outerConeAngle(), 0.0f) * kRadians);
            f.light.innerCos = std::max(std::cos(std::max(source->innerConeAngle(), 0.0f) * kRadians), f.light.outerCos + 1.0e-5f);
            f.brightness *= std::max({gammaToLinear(color.r), gammaToLinear(color.g), gammaToLinear(color.b)});
            if (!directional) {
                const float nearest = std::max(source->position().distance(middle) - reach, 0.0f);
                if (nearest >= f.light.range) continue;
                f.brightness *= f.light.linearFalloff ? 1.0f - nearest / f.light.range : 16.0f / (nearest * nearest + 1.0f);
            }
            found.push_back(std::move(f));
        }

        std::stable_sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.brightness > b.brightness; });
        if (found.size() > VolumeSceneShadingComponent::kMaxLights) found.resize(VolumeSceneShadingComponent::kMaxLights);
        const Matrix4 toLocal = world.inverse();
        const Vector3 localZero = toLocal.transformPoint(Vector3(0.0f, 0.0f, 0.0f));
        const auto seenFromBox = [&](const Found& f) {
            GridLight light;
            light.directional = f.light.kind == VolumeSceneShadingComponent::LightKind::Directional;
            Vector3 local = toLocal.transformPoint(Vector3(f.light.place[0], f.light.place[1], f.light.place[2]));
            if (light.directional) local = local - localZero;
            const float at[3] = {local.getX(), local.getY(), local.getZ()};
            for (int a = 0; a < 3; ++a) {
                const size_t k = static_cast<size_t>(a);
                const float side = std::max(_drawnDomain.max[k] - _drawnDomain.min[k], 1.0e-20f);
                const Vector4 axis = world.getColumn(a);
                light.toLight[k] = at[k] / side;
                light.position[k] = (at[k] - _drawnDomain.min[k]) / side;
                light.sideLength[k] = side * Vector3(axis.getX(), axis.getY(), axis.getZ()).length();
            }
            return light;
        };

        std::vector<const LightComponent*> casting;
        std::vector<std::pair<EntityId, GridLight>> casts;
        if (_castShadows && (kCastsForOne<MeshInstance> || casters == 1)) {
            for (const Found& f : found) {
                if (!f.source->castShadows() || !f.source->light() || casting.size() == kMaxCasters) continue;
                casting.push_back(f.source);
                casts.emplace_back(f.source->entity()->id(), seenFromBox(f));
            }
        } else if (_castShadows && casters > 1 && !_warnedCaster) {
            _warnedCaster = true;
            spdlog::warn("[volumeRender] with this engine castShadows needs there to be only one light casting shadows; no shadow thrown");
        }
        if (!sceneLit() || !_sceneShading) {
            _receiving = false;
            syncLightGrid(device, {}, casts);
            syncCasters(device, casting);
            return;
        }

        std::vector<GridLight> through;
        std::array<EntityId, VolumeSceneShadingComponent::kMaxLamps> lamps{};
        size_t lampCount = 0;
        // Point and spot lights have their shadow maps in one atlas, under clustered lighting.
        const bool atlas = scene->clusteredLightingEnabled() && scene->lighting().shadowsEnabled;
        for (Found& f : found) {
            if (!_shadows) f.light.sun = -1;
            if (!_shadows || !f.source->castShadows()) continue;
            if (atlas && f.light.kind != VolumeSceneShadingComponent::LightKind::Directional && lampCount < lamps.size() && f.source->light()) {
                f.light.lamp = static_cast<int>(lampCount);
                lamps[lampCount++] = f.source->entity()->id();
                receives = true;
                const ShadowMap* map = f.source->light()->shadowMap();
                _sceneShading->atlasTexels = static_cast<float>(map && map->shadowTexture() ? static_cast<int>(map->shadowTexture()->width())
                                                                                            : scene->lighting().shadowAtlasResolution);
            }
            if (through.size() == kGridLights) continue;
            f.light.gridChannel = static_cast<int>(through.size());
            through.push_back(seenFromBox(f));
        }
        _sceneShading->atlasEdge = static_cast<float>(LightTextureAtlas::kShadowEdgePixels);
        syncLightGrid(device, through, casts);
        syncCasters(device, casting);

        _sceneShading->ambient = _ambient;
        _sceneShading->specular = _specular;
        _sceneShading->shininess = _shininess;
        _sceneShading->shadows = !through.empty() && _lightTexture;
        for (size_t a = 0; a < 3; ++a) _sceneShading->gridCells[a] = static_cast<float>(_absorption.cells[a]);
        _sceneShading->lights.clear();
        for (const Found& f : found) _sceneShading->lights.push_back(f.light);
        const auto texels = _sceneShading->lightTexels();
        if (!_lightsTexture || !std::equal(texels.begin(), texels.end(), _lightTexels.begin(), _lightTexels.end())) {
            TextureOptions options;
            options.width = static_cast<uint32_t>(VolumeSceneShadingComponent::kLightTexels);
            options.height = static_cast<uint32_t>(VolumeSceneShadingComponent::kMaxLights);
            options.depth = 1;
            options.format = PixelFormat::PIXELFORMAT_RGBA32F;
            options.mipmaps = false;
            options.numLevels = 1;
            options.minFilter = FilterMode::FILTER_NEAREST;
            options.magFilter = FilterMode::FILTER_NEAREST;
            options.name = "VolumeLights";
            auto fresh = std::make_shared<Texture>(device, options);
            fresh->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            fresh->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            fresh->setLevelData(0, reinterpret_cast<const uint8_t*>(texels.data()), sizeof(texels));
            fresh->upload();
            if (const int slot = _composed ? _composed->textureSlot(VolumeSceneShadingComponent::lightsName()) : -1; slot >= 0) {
                _material->setComponentTexture(slot, fresh.get());
            }
            _lightsTexture = std::move(fresh);  // after the rebind: frees the old one
            _lightTexels.assign(texels.begin(), texels.end());
        }
        if (const int slot = _composed ? _composed->textureSlot(VolumeSceneShadingComponent::lightsName()) : -1; slot >= 0) {
            _material->setComponentTexture(slot, _lightsTexture.get());
        }
        _suns = suns;
        _lamps = lamps;
        _receiving = receives && _shadows;      // another shader, from the next update on
        if (const int slot = _composed ? _composed->textureSlot(VolumeSceneShadingComponent::textureName()) : -1; slot >= 0) {
            _material->setComponentTexture(slot, through.empty() || !_lightTexture ? nullptr : _lightTexture.get());
        }
    }

    struct VolumeRender::LightInput
    {
        std::vector<std::vector<float>> tables;     // the looks' spans point into them
        std::vector<VolumeAbsorption> looks;
        VolumeThinning detail;
        std::vector<detail_components::BackgroundRead> reads;
        Vec3i cells{1, 1, 1};
        Vec3f clipMin{}, clipMax{}, worldScale{1.0f, 1.0f, 1.0f};
        std::vector<GridLight> lights;
        std::vector<std::pair<EntityId, GridLight>> casts;
    };

    struct VolumeRender::LightGrid
    {
        std::vector<std::pair<EntityId, BoxShadow>> thrown;
        ExtinctionGrid absorption;
        std::vector<uint16_t> texels;               // half floats, rgba
        std::vector<float> key, lightKey;           // what they were made for
    };

    void VolumeRender::syncLightGrid(GraphicsDevice* device, const std::vector<GridLight>& lights,
        const std::vector<std::pair<EntityId, GridLight>>& casting)
    {
        if ((lights.empty() && casting.empty()) || !_volume || !_volume->valid()) {
            return;
        }
        // Between two frames, the nearer one shades.
        const std::shared_ptr<const Volume3D>& own = blending() && _alpha >= 0.5f ? _next : _volume;
        std::vector<float> key;
        const auto number = [&key](const uint64_t n) {
            for (int shift = 0; shift < 64; shift += 22) key.push_back(static_cast<float>((n >> shift) & 0x3fffff));
        };
        const auto identify = [&number](const Volume3D& volume) {
            number(reinterpret_cast<uintptr_t>(&volume));
            number(volume.version);
        };
        const Matrix4& world = entity()->worldTransform();
        Vec3f scale{1.0f, 1.0f, 1.0f}, size{1.0f, 1.0f, 1.0f};
        for (int a = 0; a < 3; ++a) {
            const Vector4 axis = world.getColumn(a);
            const size_t k = static_cast<size_t>(a);
            scale[k] = Vector3(axis.getX(), axis.getY(), axis.getZ()).length();
            size[k] = (own->domain.max[k] - own->domain.min[k]) * scale[k];
        }

        LightInput in;
        auto& [tables, looks, detail, reads, cells, clipMin, clipMax, worldScale, sources, casts] = in;
        VolumeAbsorption main;
        main.volume = own.get();
        main.windowMin = effectiveWindowMin();
        main.windowMax = effectiveWindowMax();
        main.density = _density;
        main.threshold = _threshold;
        main.isosurface = _isosurface;
        main.isovalue = _isovalue;
        main.isoAlpha = _isoColor[3];
        looks.push_back(main);
        identify(*own);
        number(opacityFromTable() ? _transferVersion : 0);
        number(_gradientOpacity ? _gradientVersion : 0);
        const std::vector<int> drawn = drawnChannels();
        for (const int index : drawn) {
            const Channel& c = _channels[static_cast<size_t>(index)];
            VolumeAbsorption look;
            look.volume = c.volume.get();
            look.windowMin = c.windowMin();
            look.windowMax = c.windowMax();
            look.density = c.look.density;
            look.threshold = std::min(c.look.threshold, 0.999f);
            look.isosurface = c.look.isosurface;
            look.isovalue = c.look.isovalue;
            look.isoAlpha = c.look.isoColor[3];
            looks.push_back(look);
            identify(*c.volume);
            number(c.look.opacityFrom == OpacityFrom::TransferFunction ? _channelsTransferVersion : 0);
        }
        for (const VolumeAbsorption& look : looks) {
            key.insert(key.end(), {look.windowMin, look.windowMax, look.density, look.threshold, look.isosurface ? 1.0f : 0.0f,
                look.isovalue, look.isoAlpha});
        }
        if (hasDetail() && _detailOpacity > 0.0f) {
            detail = {_detailVolume.get(), _detailMin, _detailMax, _detailOpacity};
            identify(*_detailVolume);
            key.push_back(_detailOpacity);
        }
        for (size_t a = 0; a < 3; ++a) {
            clipMin[a] = std::min(_clipMin[a], _clipMax[a]);
            clipMax[a] = std::max(_clipMin[a], _clipMax[a]);
        }
        key.insert(key.end(), {clipMin[0], clipMin[1], clipMin[2], clipMax[0], clipMax[1], clipMax[2], size[0], size[1], size[2],
            static_cast<float>(_shadowResolution)});

        std::vector<float> lightKey;
        const auto addLight = [&lightKey](const GridLight& light) {
            lightKey.push_back(light.directional ? 1.0f : 0.0f);
            for (const Vec3f& v : {light.toLight, light.position, light.sideLength}) lightKey.insert(lightKey.end(), v.begin(), v.end());
        };
        for (const GridLight& light : lights) addLight(light);
        lightKey.push_back(-1.0f);
        for (const auto& [id, light] : casting) {
            for (int shift = 0; shift < 64; shift += 22) lightKey.push_back(static_cast<float>((id.value >> shift) & 0x3fffff));
            addLight(light);
        }

        // What was drawn last stays until the worker is done.
        if (_lightWork.valid() && _lightWork.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            takeLightGrid(device);
        }
        const bool sameLook = key == _absorptionKey;
        if (_lightWork.valid() || (sameLook && lightKey == _lightGridKey)) {
            return;
        }
        if (!sameLook) {
            // The tables only when they are read.
            if (opacityFromTable()) {
                tables.push_back(transferTable());
                looks[0].transferTable = tables.back();
            }
            if (_gradientOpacity) {
                const bool magnitudes = !_gradientFunction.empty() && _gradientSpace == StopSpace::Values;
                looks[0].gradientMax = magnitudes ? std::max(_gradientFunction.stops().back().position, 0.0f)
                    : (_gradientOf == own.get() && _gradientOfVersion == own->version ? _gradientMax : volumeGradientMax(*own));
                tables.push_back(opacityTable(_gradientFunction.empty() ? gradientOpacityRamp(_gradientLow, _gradientHigh) : _gradientFunction,
                    0.0f, magnitudes ? looks[0].gradientMax : 1.0f, kTransferTexels));
                looks[0].gradientTable = tables.back();
            }
            for (size_t j = 0; j < drawn.size(); ++j) {
                const Channel& c = _channels[static_cast<size_t>(drawn[j])];
                if (c.look.opacityFrom != OpacityFrom::TransferFunction) continue;
                tables.push_back(transferOf(c.look.transferFunction, c.stops, c.stopSpace).generateLUTFlat(kTransferTexels));
                looks[j + 1].transferTable = tables.back();
            }
            cells = lightGridCells(size, _shadowResolution);
            worldScale = scale;
            reads.emplace_back(own);
            for (const int index : drawn) reads.emplace_back(_channels[static_cast<size_t>(index)].volume);
            if (detail.volume) reads.emplace_back(_detailVolume);
        }
        sources = lights;
        casts = casting;
        // Small work is done here, for a frame drawn right after a change to be right.
        const size_t samples = sameLook ? _absorption.extinction.size()
            : static_cast<size_t>(cells[0]) * static_cast<size_t>(cells[1]) * static_cast<size_t>(cells[2]);
        const bool background = !casting.empty() || samples * std::max<size_t>(lights.size(), 1) * static_cast<size_t>(_shadowResolution) > kLightSamplesHere;
        _lightWork = std::async(background ? std::launch::async : std::launch::deferred,
            [in = std::move(in), sameLook, absorption = sameLook ? _absorption : ExtinctionGrid{}, key = std::move(key),
                lightKey = std::move(lightKey)]() mutable {
                auto out = std::make_unique<LightGrid>();
                if (sameLook) {
                    out->absorption = std::move(absorption);
                } else {
                    out->absorption = volumeExtinctionGrid(in.looks, in.detail, in.cells, in.clipMin, in.clipMax, in.worldScale);
                    in.reads.clear();
                }
                out->key = std::move(key);
                out->lightKey = std::move(lightKey);
                if (!in.lights.empty()) {
                    const std::vector<float> through = lightTransmittance(out->absorption, in.lights);
                    out->texels.resize(through.size());
                    std::transform(through.begin(), through.end(), out->texels.begin(), [](const float v) { return halfFromFloat(v); });
                }
                for (const auto& [id, light] : in.casts) {
                    out->thrown.emplace_back(id, lightBoxShadow(out->absorption, light, kCasterTexels));
                }
                return out;
            });
        if (!background) {
            takeLightGrid(device);
        }
    }

    void VolumeRender::computeNow()
    {
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        if (_lightWork.valid() && engine) {
            takeLightGrid(engine->graphicsDevice().get());
        }
    }

    void VolumeRender::takeLightGrid(GraphicsDevice* device)
    {
        const std::unique_ptr<LightGrid> made = _lightWork.get();
        if (made->key != _absorptionKey) {
            _absorption = std::move(made->absorption);
            _absorptionKey = std::move(made->key);
        }
        _thrown = std::move(made->thrown);
        _thrownAnew = true;
        _lightGridKey = std::move(made->lightKey);
        const std::vector<uint16_t>& texels = made->texels;
        if (texels.empty()) {
            return;
        }
        TextureOptions options;
        options.width = static_cast<uint32_t>(_absorption.cells[0]);
        options.height = static_cast<uint32_t>(_absorption.cells[1]);
        options.depth = static_cast<uint32_t>(_absorption.cells[2]);
        options.format = PixelFormat::PIXELFORMAT_RGBA16F;
        options.volume = true;
        options.mipmaps = false;
        options.numLevels = 1;
        options.minFilter = FilterMode::FILTER_LINEAR;
        options.magFilter = FilterMode::FILTER_LINEAR;
        options.name = "VolumeLight";
        auto fresh = std::make_shared<Texture>(device, options);
        fresh->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        fresh->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        fresh->setAddressW(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        fresh->setLevelData(0, reinterpret_cast<const uint8_t*>(texels.data()), texels.size() * sizeof(uint16_t));
        fresh->upload();
        if (const int slot = _composed ? _composed->textureSlot(VolumeSceneShadingComponent::textureName()) : -1; slot >= 0) {
            _material->setComponentTexture(slot, fresh.get());
        }
        _lightTexture = std::move(fresh);   // after the rebind: frees the old one
    }

    void VolumeRender::syncCasters(GraphicsDevice* device, const std::vector<const LightComponent*>& lights)
    {
        auto* render = entity()->findComponent<RenderComponent>();
        const bool any = render && _volume && _volume->valid();
        std::erase_if(_casters, [&](const Caster& caster) {
            const bool wanted = any && !_thrownAnew && std::any_of(lights.begin(), lights.end(),
                [&](const LightComponent* light) { return light->entity()->id() == caster.light; });
            if (wanted) return false;
            if (render) detail_components::removeDrawn(*render, caster.material.get());
            caster.material->setOpacityMap(nullptr);
            return true;
        });
        _thrownAnew = false;
        if (!any) {
            return;
        }
        for (const LightComponent* light : lights) {
            const EntityId id = light->entity()->id();
            const auto built = std::find_if(_casters.begin(), _casters.end(), [&](const Caster& c) { return c.light == id; });
            if (built != _casters.end()) {
                // The component may have made its light anew.
                for (MeshInstance* instance : render->meshInstances()) {
                    if (instance && instance->material() == built->material.get()) castOnlyFor(*instance, light->light());
                }
                continue;
            }
            const auto thrown = std::find_if(_thrown.begin(), _thrown.end(), [&](const auto& t) { return t.first == id; });
            if (thrown == _thrown.end() || thrown->second.empty()) continue;
            const BoxShadow& shadow = thrown->second;

            // The six faces three by two in one texture; those the light leaves through in one mesh.
            const size_t n = static_cast<size_t>(shadow.size), width = 3 * n;
            std::vector<uint8_t> texels(width * 2 * n * 4);
            PrimitiveGeometry faces;
            for (size_t face = 0; face < 6; ++face) {
                const size_t left = face % 3 * n, top = face / 3 * n, axis = face / 2;
                for (size_t y = 0; y < n; ++y) {
                    for (size_t x = 0; x < n; ++x) {
                        const float lost = std::clamp(shadow.lost[(face * n + y) * n + x], 0.0f, 1.0f);
                        std::fill_n(texels.begin() + static_cast<std::ptrdiff_t>(((top + y) * width + left + x) * 4), 4,
                            static_cast<uint8_t>(std::lround(lost * 255.0f)));
                    }
                }
                if (!shadow.faces[face]) continue;
                const auto first = static_cast<uint32_t>(faces.positions.size() / 3);
                for (const auto& [s, t] : {std::pair{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}) {
                    float f[3];
                    f[axis] = static_cast<float>(face % 2);
                    f[axis == 0 ? 1 : 0] = s;
                    f[axis == 2 ? 1 : 2] = t;
                    for (size_t a = 0; a < 3; ++a) {
                        // A little outside the box, for its last samples not to be in the shadow.
                        const float side = _drawnDomain.max[a] - _drawnDomain.min[a];
                        faces.positions.push_back(_drawnDomain.min[a] + side * (0.5f + (f[a] - 0.5f) * 1.02f));
                        faces.normals.push_back(a == axis ? f[a] * 2.0f - 1.0f : 0.0f);
                    }
                    const float inside = static_cast<float>(n - 1);
                    faces.uvs.push_back((static_cast<float>(left) + 0.5f + s * inside) / static_cast<float>(width));
                    faces.uvs.push_back((static_cast<float>(top) + 0.5f + t * inside) / static_cast<float>(2 * n));
                }
                for (const uint32_t k : {0u, 1u, 2u, 0u, 2u, 3u}) faces.indices.push_back(first + k);
            }
            auto mesh = createMeshFromGeometry(entity()->findEngine()->graphicsDevice(), faces);
            if (!mesh) continue;

            TextureOptions options;
            options.width = static_cast<uint32_t>(width);
            options.height = static_cast<uint32_t>(2 * n);
            options.depth = 1;
            options.format = PixelFormat::PIXELFORMAT_RGBA8;
            options.mipmaps = false;
            options.numLevels = 1;
            options.minFilter = FilterMode::FILTER_LINEAR;
            options.magFilter = FilterMode::FILTER_LINEAR;
            options.name = "VolumeShadow";
            Caster caster;
            caster.light = id;
            caster.texture = std::make_shared<Texture>(device, options);
            caster.texture->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            caster.texture->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            caster.texture->setLevelData(0, texels.data(), texels.size());
            caster.texture->upload();

            // The shadow pass drops texels in proportion to how much light comes through.
            caster.material = std::make_shared<StandardMaterial>();
            caster.material->setName("vizVolumeCaster");
            caster.material->setCullMode(CullMode::CULLFACE_NONE);
            caster.material->setOpacityMap(caster.texture.get());
            caster.material->setOpacityShadowDitherMode(DitherMode::DITHER_BLUENOISE);
            if (!_nobody) _nobody = std::make_unique<Camera>();
            auto instance = std::make_unique<MeshInstance>(std::move(mesh), caster.material, entity());
            instance->setOnlyCamera(_nobody.get());
            castOnlyFor(*instance, light->light());
            instance->setCastShadows(true);
            instance->setReceiveShadows(false);
            render->addMeshInstance(std::move(instance));
            _casters.push_back(std::move(caster));
        }
    }

    void VolumeRender::writeSuns(const std::span<float> block) const
    {
        if (!_sceneShading || !_composed || !_sceneShading->receives()) {
            return;
        }
        const auto uniforms = std::find_if(_composed->uniforms.begin(), _composed->uniforms.end(),
            [this](const ComposedVolumeShader::Uniforms& u) { return u.component == _sceneShading.get(); });
        if (uniforms == _composed->uniforms.end() || uniforms->firstFloat + uniforms->floatCount > block.size()) {
            return;
        }
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        Entity* cameraEntity = findCamera();
        auto* cameraComponent = cameraEntity ? cameraEntity->findComponent<CameraComponent>() : nullptr;
        for (size_t i = 0; i < _suns.size(); ++i) {
            auto& sun = _sceneShading->suns[i];
            sun = {};
            Entity* source = engine && _suns[i] ? engine->entityById(_suns[i]) : nullptr;
            const auto* component = source ? source->findComponent<LightComponent>() : nullptr;
            const Light* light = component ? component->light() : nullptr;
            if (!light || !cameraComponent || !light->shadowMap() || !light->shadowMap()->shadowTexture()) continue;
            Camera* fit = light->directionalFitCamera(cameraComponent->camera());
            sun.matrices = light->shadowMatrixPalette(fit);
            sun.distances = light->shadowCascadeDistances(fit);
            sun.cascades = static_cast<float>(std::clamp(light->shadowCascadeCount(), 1, 4));
            sun.bias = kDirectionalPcfDepthBias;
            sun.mapSize = static_cast<float>(light->shadowMap()->shadowTexture()->width());
            sun.strength = component->shadowIntensity();
        }
        _sceneShading->writeSuns(block.subspan(uniforms->firstFloat + VolumeSceneShadingComponent::sunsAt()));
        for (size_t i = 0; i < _lamps.size(); ++i) {
            auto& lamp = _sceneShading->lamps[i];
            lamp = {};
            Entity* source = engine && _lamps[i] ? engine->entityById(_lamps[i]) : nullptr;
            const auto* component = source ? source->findComponent<LightComponent>() : nullptr;
            Light* light = component ? component->light() : nullptr;
            if (!light || !light->atlasViewportAllocated()) continue;
            Vector4 rect = light->atlasViewport();
            if (light->type() == LightType::LIGHTTYPE_SPOT) {
                const LightRenderData* data = light->getRenderData(nullptr, 0);
                if (!data) continue;
                rect = data->shadowViewport;    // inside the light's place, with an edge around it
            }
            lamp = {rect.getX(), rect.getY(), rect.getZ()};
        }
        _sceneShading->writeLamps(block.subspan(uniforms->firstFloat + VolumeSceneShadingComponent::lampsAt()));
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
        syncBricks();
        ensureDrawn();
        if (!_material) {
            return;
        }
        syncTextures();
        if (_drawBricks) {
            _precisionInUse = shownBricks()->precision;
            _textureMemory = static_cast<float>(static_cast<double>(shownBricks()->bytes) / 1048576.0);
        } else {
            _precisionInUse = _volumeTexture ? _volumeTexture->precision : VolumePrecision::Full;
            _textureMemory = _volumeTexture ? static_cast<float>(static_cast<double>(_drawnDims[0]) * _drawnDims[1] * _drawnDims[2] *
                static_cast<double>(bytesPerSample(_precisionInUse)) / 1048576.0) : 0.0f;
        }

        // No volume draws nothing: the isosurface and channel paths ignore density.
        if (auto* render = entity()->findComponent<RenderComponent>()) {
            const bool hasVolume = _volume && _volume->valid() && (_drawBricks || (_volumeTexture && _volumeTexture->texture));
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
        // Of what is bound: a large volume is drawn once its bricks are there, the one before it until then.
        const Domain3D box = _volume && _volume->valid() ? _drawnDomain : Domain3D{{0, 0, 0}, {1, 1, 1}};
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
        d.clipMax[3] = blending() && (_nextTexture || _streamed) ? _alpha : 0.0f;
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
            d.volumeDims[a] = _volume && _volume->valid() ? static_cast<float>(std::max(_drawnDims[a], 2)) : 2.0f;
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
                _detailComponent->dims[a] = static_cast<float>(std::max(_detailDims[a], 2));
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
                    out.dims[a] = static_cast<float>(std::max(c.textureDims[a], 2));
                }
            }
        }
        const auto decodeWith = [&d](const int entry, const VolumeDecode& decode) {
            if (entry < 0) return;
            d.decode[entry][0] = decode.scale;
            d.decode[entry][1] = decode.offset;
            d.decode[entry][2] = decode.missingBelow;
        };
        for (int i = 0; i < 11; ++i) decodeWith(i, {});
        if (_drawBricks) {
            const BrickedVolume::Shown& shown = *shownBricks();
            decodeWith(0, shown.decode);
            decodeWith(1, shown.nextDecode);
            d.decode[0][3] = static_cast<float>(shown.firstPlane);
            d.decode[1][3] = static_cast<float>(shown.nextPlane);
            d.brickAtlas[3] = 1.0f / static_cast<float>(shown.planes);
            for (size_t a = 0; a < 3; ++a) {
                d.bricks[a] = static_cast<float>(shown.counts[a]);
                d.brickAtlas[a] = 1.0f / static_cast<float>(shown.atlasTexels[a]);
            }
        } else if (_volumeTexture) {
            decodeWith(0, _volumeTexture->decode);
        }
        if (_nextTexture) decodeWith(1, _nextTexture->decode);
        if (_composed) {
            if (_detailTexture) decodeWith(_composed->decodeIndex(VolumeDetailComponent::textureName()), _detailTexture->decode);
            if (_channelsComponent) {
                const std::vector<int> drawn = drawnChannels();
                for (size_t j = 0; j < drawn.size(); ++j) {
                    if (const auto& texture = _channels[static_cast<size_t>(drawn[j])].texture) {
                        decodeWith(_composed->decodeIndex(VolumeChannelsComponent::volumeName(j)), texture->decode);
                    }
                }
            }
        }
        syncOccupancy();
        syncLights(*cameraComponent);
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
    std::vector<const Material*> VolumeRender::casterMaterials() const
    {
        std::vector<const Material*> materials;
        for (const Caster& caster : _casters) materials.push_back(caster.material.get());
        return materials;
    }
}
