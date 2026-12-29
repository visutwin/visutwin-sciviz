// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
#include "slice.h"

#include "../temporal/frameBlend.h"
#include "finite.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <tuple>
#include <vector>

#include "framework/components/componentSystem.h"
#include "framework/components/render/primitiveGeometry.h"
#include "framework/components/render/renderComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "platform/graphics/blendState.h"
#include "platform/graphics/depthState.h"
#include "platform/graphics/texture.h"
#include "scene/materials/shaderMaterial.h"
#include "scene/materials/standardMaterial.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "scene/shader-lib/slangShaders.h"
#include "spdlog/spdlog.h"

#include "../algorithms/contourExtractor3d.h"
#include "../algorithms/cuttingPlane3d.h"
#include "../algorithms/detailSlice.h"
#include "../algorithms/meshFilters.h"
#include "../algorithms/surfaceLIC.h"
#include "../bridge/sharedVolumeTexture.h"
#include "../data/transferFunctionPresets.h"
#include "../data/transferFunctionTexture.h"
#include "../rendering/sliceShader.h"
#include "../types/gridHelpers3d.h"
#include "../volumeDetail.h"
#include "coloredMesh.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        // As the volume renderer uploads them: far below any data, so the shader can tell.
        constexpr int kTransferTexels = 256;
        constexpr int kRangeResolution = 64;

        void clampToEdge(Texture& texture)
        {
            texture.setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
            texture.setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        }

        /// The range of all its samples, not of the coarser ones in memory: volumeRender's window too.
        std::pair<float, float> fullRange(const Volume3D& volume)
        {
            return volume.detail ? std::pair{volume.detail->min, volume.detail->max} : volume.valueRange();
        }
    }

    /// A volume read in parts, at the plane.
    struct Slice::Sharp
    {
        struct Key
        {
            std::shared_ptr<const VolumeDetail> detail;
            Vec3f position{}, normal{}, boxMin{}, boxMax{};
            bool operator==(const Key&) const = default;
        };
        Key key;
        uint64_t id = 0;
        DetailSlice image;                  // empty when it could not be read
        std::shared_ptr<Texture> texture;
    };

    struct Slice::Reading
    {
        Sharp::Key key;
        std::atomic<bool> stop{false};
        std::future<DetailSlice> image;     // the last: its end waits for the thread
    };

    class Slice::GpuMaterial final : public ShaderMaterial
    {
    public:
        using ShaderMaterial::ShaderMaterial;

        void setData(const SliceShaderData& data)
        {
            if (std::memcmp(&_data, &data, sizeof(data)) != 0) {
                _data = data;
                markUniformsDirty();
            }
        }

        /// The next frame's volume, on the gloss lane; null unbinds.
        void setNextTexture(Texture* texture)
        {
            if (_next != texture) {
                _next = texture;
                markUniformsDirty();
            }
        }

        /// The LIC image, on the opacity lane; null unbinds.
        void setLicTexture(Texture* texture)
        {
            if (_lic != texture) {
                _lic = texture;
                markUniformsDirty();
            }
        }

        void getTextureSlots(std::vector<TextureSlot>& slots) const override
        {
            ShaderMaterial::getTextureSlots(slots);
            if (_next) {
                slots.push_back({kNextSlot, _next});
            }
            if (_lic) {
                slots.push_back({kLicSlot, _lic});
            }
        }

        /// What the pass drawn into is asked of, and the exposure its compose applies.
        void setOutput(const GraphicsDevice* device, const float exposure)
        {
            _device = device;
            _exposure = exposure > 0.0f ? exposure : 1.0f;
        }

        const void* customUniformData(size_t& outSize) const override
        {
            _drawn = _data;
            _drawn.look[2] = _device && _device->hdrPass() ? 1.0f / _exposure : 0.0f;
            outSize = sizeof(_drawn);
            return &_drawn;
        }

    private:
        static constexpr int kNextSlot = 31;    // the gloss map's
        static constexpr int kLicSlot = 34;     // the opacity map's
        SliceShaderData _data;
        mutable SliceShaderData _drawn;
        const GraphicsDevice* _device = nullptr;
        float _exposure = 1.0f;
        Texture* _next = nullptr;
        Texture* _lic = nullptr;
    };

    Slice::Slice()
        : _material(detail_components::vertexColorMaterial("slice", 0.2f, true))
    {
        const auto names = presets::names();
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == "viridis") _transferFunction = static_cast<int>(i);
        }
    }

    Slice::~Slice()
    {
        stopReading();
        // The material keeps raw pointers to the textures.
        if (_gpuMaterial) {
            _gpuMaterial->setBaseColorTexture(nullptr);
            _gpuMaterial->setEmissiveTexture(nullptr);
            _gpuMaterial->setNextTexture(nullptr);
            _gpuMaterial->setLicTexture(nullptr);
        }
    }

    void Slice::setBlend(std::shared_ptr<const Volume3D> next, const float alpha)
    {
        if (next != _next) {
            _uploadedNext = nullptr;
            _nextRangeOf = nullptr;
        }
        _next = std::move(next);
        _alpha = std::isfinite(alpha) ? std::clamp(alpha, 0.0f, 1.0f) : 0.0f;
    }

    bool Slice::blending() const
    {
        return _volume && _next && _alpha > 0.0f && _next != _volume && _next->valid() && _next->dims == _volume->dims;
    }

    std::shared_ptr<const Volume3D> Slice::shownVolume() const
    {
        if (!blending()) {
            return _volume;
        }
        if (_mixed.a != _volume.get() || _mixed.b != _next.get() || _mixed.versionA != _volume->version ||
            _mixed.versionB != _next->version || _mixed.alpha != _alpha || !_mixed.data) {
            _mixed = {_volume.get(), _next.get(), _volume->version, _next->version, _alpha, blendFrames(*_volume, *_next, _alpha)};
        }
        return _mixed.data ? _mixed.data : _volume;
    }

    void Slice::setPosition(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        _position = {std::clamp(value.getX(), 0.0f, 1.0f), std::clamp(value.getY(), 0.0f, 1.0f), std::clamp(value.getZ(), 0.0f, 1.0f)};
    }

    void Slice::setNormal(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        const Vec3f n{value.getX(), value.getY(), value.getZ()};
        // A zero or non-finite direction is ignored.
        if (const float length = vecmath::length(n); std::isfinite(length) && length > 1.0e-12f) {
            _normal = n;
        }
    }

    void Slice::setTransferFunction(const int value)
    {
        _transferFunction = std::clamp(value, 0, static_cast<int>(presets::names().size()) - 1);
    }

    float Slice::opacity() const { return _material->opacity(); }
    void Slice::setOpacity(const float value) { if (!std::isfinite(value)) return; detail_components::setOpacity(*_material, value); }
    float Slice::gloss() const { return _material->gloss(); }
    void Slice::setGloss(const float value) { if (!std::isfinite(value)) return; _material->setGloss(value); }

    std::pair<float, float> Slice::window() const
    {
        if (!_autoWindow) {
            return {_windowMin, _windowMax};
        }
        if (_volume && (_rangeOf != _volume.get() || _rangeVersion != _volume->version)) {
            std::tie(_rangeMin, _rangeMax) = fullRange(*_volume);
            _rangeOf = _volume.get();
            _rangeVersion = _volume->version;
        }
        if (blending()) {
            // The range moves with the mix, so the colours do not jump from frame to frame.
            if (_nextRangeOf != _next.get() || _nextRangeVersion != _next->version) {
                std::tie(_nextRangeMin, _nextRangeMax) = fullRange(*_next);
                _nextRangeOf = _next.get();
                _nextRangeVersion = _next->version;
            }
            return {_rangeMin + (_nextRangeMin - _rangeMin) * _alpha, _rangeMax + (_nextRangeMax - _rangeMax) * _alpha};
        }
        return {_rangeMin, _rangeMax};
    }

    ColorScale Slice::colorScale() const
    {
        ColorScale scale;
        if (!_volume || !_volume->valid()) {
            return scale;
        }
        scale.colors = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
        std::tie(scale.min, scale.max) = window();
        scale.quantity = _volume->quantity;
        scale.unit = _volume->unit;
        scale.valid = true;
        return scale;
    }

    void Slice::initialize() { refresh(); }
    void Slice::update(float /*dt*/) { refresh(); }

    float Slice::valueMin() const
    {
        sampleRange();
        return _valueMin;
    }

    float Slice::valueMax() const
    {
        sampleRange();
        return _valueMax;
    }

    int Slice::contourLineCount() const
    {
        if (!_gpuDrawn) {
            return _contourLineCount;
        }
        // The shader draws a level wherever the slice crosses it: count those its values reach.
        sampleRange();
        const auto [lo, hi] = window();
        int crossed = 0;
        for (int i = 0; i < _contours && hi > lo; ++i) {
            const float level = lo + (hi - lo) * static_cast<float>(i + 1) / static_cast<float>(_contours + 1);
            crossed += _valueMin < level && level < _valueMax ? 1 : 0;
        }
        return crossed;
    }

    void Slice::sampleRange() const
    {
        if (!_gpuDrawn || !_volume || !_volume->valid()) {
            return;     // Cpu mode measured it while building the mesh
        }
        const Sharp* const sharp = sharpOf(_volume.get());
        const Sharp* const next = sharp && blending() ? sharpOf(_next.get()) : nullptr;
        if (sharp && (!blending() || (next && next->image.width == sharp->image.width && next->image.height == sharp->image.height))) {
            const RangeKey key{_volume.get(), _volume->version, _position, _normal, sharp->id, next ? next->id : 0, next ? _alpha : 0.0f};
            if (!_hasSampled || key != _sampledFor) {
                _sampledFor = key;
                _hasSampled = true;
                std::tie(_valueMin, _valueMax) = rangeOf(sharp->image, next ? &next->image : nullptr, _alpha);
            }
            return;
        }
        const std::shared_ptr<const Volume3D> shown = shownVolume();
        const RangeKey key{shown.get(), shown->version, _position, _normal};
        if (_hasSampled && key == _sampledFor) {
            return;
        }
        _sampledFor = key;
        _hasSampled = true;
        const Domain3D& d = shown->domain;
        Plane3D plane;
        for (size_t a = 0; a < 3; ++a) {
            plane.point[a] = d.min[a] + _position[a] * (d.max[a] - d.min[a]);
        }
        plane.normal = vecmath::normalize(_normal);
        CuttingPlaneParams sampling;
        sampling.resolution = kRangeResolution;
        const SliceImage2D image = CuttingPlane3D::extractSlice(*shown, plane, sampling);
        float least = std::numeric_limits<float>::max(), largest = std::numeric_limits<float>::lowest();
        for (const Vec3f& p : image.positions) {
            if (d.contains(p)) {
                const float value = shown->sampleTrilinear(p);
                least = std::min(least, value);
                largest = std::max(largest, value);
            }
        }
        _valueMin = least <= largest ? least : 0.0f;
        _valueMax = least <= largest ? largest : 0.0f;
    }

    void Slice::stopReading()
    {
        _computing = false;
        if (!_reading) return;
        _reading->stop = true;
        if (_reading->image.wait_for(std::chrono::seconds(0)) == std::future_status::ready) _reading.reset();
    }

    const Slice::Sharp* Slice::sharpOf(const Volume3D* volume) const
    {
        for (const auto& s : _sharp) if (volume && s->key.detail == volume->detail && s->texture) return s.get();
        return nullptr;
    }

    std::vector<std::shared_ptr<Slice::Sharp>> Slice::updateSharp(GraphicsDevice* device)
    {
        std::vector<Sharp::Key> wanted;
        for (const Volume3D* v : {_volume.get(), _next.get()}) {
            if (v && v->valid() && v->detail) wanted.push_back({v->detail, _position, _normal, _volume->domain.min, _volume->domain.max});
        }
        const auto isWanted = [&](const Sharp::Key& key) { return std::find(wanted.begin(), wanted.end(), key) != wanted.end(); };
        if (_reading) {
            if (!isWanted(_reading->key)) _reading->stop = true;
            if (_reading->image.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                if (!_reading->stop) {
                    auto fresh = std::make_shared<Sharp>();
                    fresh->key = _reading->key;
                    fresh->id = ++_sharpCount;
                    fresh->image = _reading->image.get();
                    if (fresh->image.valid()) {
                        TextureOptions options;
                        options.width = static_cast<uint32_t>(fresh->image.width);
                        options.height = static_cast<uint32_t>(fresh->image.height);
                        options.format = PixelFormat::PIXELFORMAT_R32F;
                        options.mipmaps = false;
                        options.numLevels = 1;
                        options.minFilter = FilterMode::FILTER_LINEAR;
                        options.magFilter = FilterMode::FILTER_LINEAR;
                        options.name = "SliceDetail";
                        fresh->texture = std::make_shared<Texture>(device, options);
                        clampToEdge(*fresh->texture);
                        fresh->texture->setLevelData(0, reinterpret_cast<const uint8_t*>(fresh->image.samples.data()),
                            fresh->image.samples.size() * sizeof(float));
                        fresh->texture->upload();
                    } else {
                        spdlog::warn("[slice] the volume cannot be read at the plane; it stays coarse");
                    }
                    _sharp.push_back(std::move(fresh));
                }
                _reading.reset();
            }
        }
        std::vector<std::shared_ptr<Sharp>> dropped;
        std::erase_if(_sharp, [&](const std::shared_ptr<Sharp>& s) {
            if (isWanted(s->key)) return false;
            dropped.push_back(s);
            return true;
        });
        _computing = false;
        for (const Sharp::Key& key : wanted) {
            if (std::any_of(_sharp.begin(), _sharp.end(), [&](const auto& s) { return s->key == key; })) continue;
            _computing = true;
            if (_reading) break;
            _reading = std::make_unique<Reading>();
            _reading->key = key;
            _reading->image = std::async(std::launch::async, [key, stop = &_reading->stop]() -> DetailSlice {
                try {
                    return readSlice(*key.detail, {key.boxMin, key.boxMax}, key.position, key.normal, 8192, size_t{1} << 24, stop);
                } catch (const std::exception& e) {
                    spdlog::warn("[slice] {}", e.what());
                    return {};
                }
            });
        }
        return dropped;
    }

    void Slice::releaseGpu()
    {
        stopReading();
        if (!_gpuDrawn) {
            return;
        }
        _gpuDrawn = false;
        _hasSampled = false;
        if (Entity* e = entity()) {
            if (auto* render = e->findComponent<RenderComponent>()) {
                detail_components::removeDrawn(*render, _gpuMaterial.get());
            }
        }
        _gpuMaterial->setBaseColorTexture(nullptr);
        _gpuMaterial->setEmissiveTexture(nullptr);
        _gpuMaterial->setNextTexture(nullptr);
        _gpuMaterial->setLicTexture(nullptr);
        _bound = _boundNext = nullptr;
        _sharp.clear();
        _licTexture.reset();
        _hasLic = false;
        _volumeTexture.reset();
        _nextTexture.reset();
        _transferTexture.reset();
        _uploadedVolume = nullptr;
        _uploadedNext = nullptr;
        _uploadedTransfer = -1;
    }

    bool Slice::updateLic(GraphicsDevice* device)
    {
        if (_licStrength <= 0.0f || !_licField || !_licField->valid()) {
            return false;
        }
        const Domain3D& box = _volume->domain;
        const LicKey key{_licField.get(), _licField->version, _position, _normal, box.min, box.max, _licResolution, _licLength};
        if (_hasLic && key == _licKey) {
            return _licTexture != nullptr;
        }
        _licKey = key;
        _hasLic = true;

        SliceShaderParams where;
        where.domain = box;
        where.position = _position;
        where.normal = _normal;
        const SliceLicFrame frame = sliceLicFrame(where);
        if (!(frame.width > 0.0f) || !(frame.height > 0.0f)) {
            _gpuMaterial->setLicTexture(nullptr);
            _licTexture.reset();
            return false;
        }
        // Square pixels, the longer side at the resolution.
        const float longer = std::max(frame.width, frame.height);
        const int w = std::max(2, static_cast<int>(std::lround(_licResolution * frame.width / longer)));
        const int h = std::max(2, static_cast<int>(std::lround(_licResolution * frame.height / longer)));
        // The field projected into the plane, in pixels; outside its box or without a number, none.
        VelocityImage2D velocity;
        velocity.resize(w, h);
        const VectorField3D& field = *_licField;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const Vec3f p = frame.at((x + 0.5f) / static_cast<float>(w), (y + 0.5f) / static_cast<float>(h));
                if (!field.domain.contains(p)) {
                    continue;
                }
                const Vec3f f = field.sampleTrilinear(p);
                const Vec2f in{f[0] * frame.u[0] + f[1] * frame.u[1] + f[2] * frame.u[2],
                    f[0] * frame.v[0] + f[1] * frame.v[1] + f[2] * frame.v[2]};
                if (std::isfinite(in[0]) && std::isfinite(in[1])) {
                    velocity.at(x, y) = in;
                }
            }
        }
        LICParams params;
        params.integrationSteps = _licLength;
        params.noiseSize = 256;
        const GrayImage2D image = SurfaceLIC::compute(velocity, {}, params);
        ++_licCount;
        _licWidth = w;
        _licHeight = h;

        std::vector<uint8_t> bytes(image.data.size());
        for (size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<uint8_t>(std::lround(std::clamp(image.data[i], 0.0f, 1.0f) * 255.0f));
        }
        TextureOptions options;
        options.width = static_cast<uint32_t>(w);
        options.height = static_cast<uint32_t>(h);
        options.depth = 1;
        options.format = PixelFormat::PIXELFORMAT_R8;
        options.mipmaps = false;
        options.numLevels = 1;
        options.minFilter = FilterMode::FILTER_LINEAR;
        options.magFilter = FilterMode::FILTER_LINEAR;
        options.name = "SliceLIC";
        auto texture = std::make_shared<Texture>(device, options);
        texture->setLevelData(0, bytes.data(), bytes.size());
        texture->upload();
        texture->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        texture->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        _gpuMaterial->setLicTexture(texture.get());
        _licTexture = std::move(texture);   // after the rebind: frees the old one
        return true;
    }

    bool Slice::drawGpu()
    {
        if (_gpuUnavailable) {
            return false;
        }
        Entity* e = entity();
        Engine* engine = e ? e->findEngine() : nullptr;
        GraphicsDevice* device = engine && engine->graphicsDevice() ? engine->graphicsDevice().get() : nullptr;
        if (!device) {
            return false;
        }
        if (!_gpuMaterial) {
            auto shader = getOrCreateSlangShaderFromSource(device, "viz-slice", sliceShaderSource(blendsFloatTexels(device)));
            if (!shader) {
                spdlog::info("[slice] the slice shader did not compile on this device; drawn on the CPU instead");
                _gpuUnavailable = true;
                return false;
            }
            _gpuMaterial = std::make_shared<GpuMaterial>("vizSlice", shader);
            _gpuMaterial->setCullMode(CullMode::CULLFACE_NONE);
            _gpuBlended = false;
        }

        // Kept until others are bound: a new texture at an old one's address would pass for it.
        const auto oldVolume = _volumeTexture, oldNext = _nextTexture;
        if (_uploadedPrecision != _precision) {
            _uploadedVolume = _uploadedNext = nullptr;
            _uploadedPrecision = _precision;
        }
        if (_uploadedVolume != _volume.get() || _uploadedVersion != _volume->version) {
            auto uploaded = sharedVolumeTexture(_volume, device, _precision);   // one upload with any other component drawing it
            if (!uploaded) {
                return false;   // longer than a texture can be: the CPU slices it
            }
            _volumeTexture = std::move(uploaded);
            _uploadedVolume = _volume.get();
            _uploadedVersion = _volume->version;
        }
        // The next frame's texture: the one a later pair draws as its own, so each frame uploads once.
        const bool mixing = blending();
        if (mixing && (_uploadedNext != _next.get() || _uploadedNextVersion != _next->version)) {
            auto uploaded = sharedVolumeTexture(_next, device, _precision);
            _nextTexture = std::move(uploaded);
            _uploadedNext = _next.get();
            _uploadedNextVersion = _next->version;
        } else if (!mixing && _nextTexture) {
            _nextTexture.reset();
            _uploadedNext = nullptr;
        }
        if (_uploadedTransfer != _transferFunction) {
            const TransferFunction1D colors = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
            auto uploaded = TransferFunctionTexture::create(colors, device, kTransferTexels);
            if (!uploaded || !uploaded->texture) {
                return false;
            }
            clampToEdge(*uploaded->texture);
            _gpuMaterial->setEmissiveTexture(uploaded->texture.get());
            _transferTexture = std::move(uploaded->texture);
            _uploadedTransfer = _transferFunction;
        }

        const auto dropped = updateSharp(device);
        const Sharp* const sharp = sharpOf(_volume.get());
        const Sharp* const nextSharp = mixing && _nextTexture ? sharpOf(_next.get()) : nullptr;
        if (Texture* own = sharp ? sharp->texture.get() : _volumeTexture->texture.get(); own != _bound) {
            _gpuMaterial->setBaseColorTexture(own);
            _bound = own;
        }
        if (Texture* next = nextSharp ? nextSharp->texture.get() : _nextTexture ? _nextTexture->texture.get() : nullptr; next != _boundNext) {
            _gpuMaterial->setNextTexture(next);
            _boundNext = next;
        }

        const float opacity = _material->opacity();
        if (const bool blended = opacity < 1.0f; blended != _gpuBlended || !_gpuDrawn) {
            auto blend = std::make_shared<BlendState>();
            if (blended) {
                blend->setColorOp(BLENDEQUATION_ADD);
                blend->setColorSrcFactor(BLENDMODE_SRC_ALPHA);
                blend->setColorDstFactor(BLENDMODE_ONE_MINUS_SRC_ALPHA);
                blend->setAlphaOp(BLENDEQUATION_ADD);
                blend->setAlphaSrcFactor(BLENDMODE_ONE);
                blend->setAlphaDstFactor(BLENDMODE_ONE_MINUS_SRC_ALPHA);
                blend->setEnabled(true);
            }
            _gpuMaterial->setBlendState(blend);
            _gpuMaterial->setDepthState(blended ? std::make_shared<DepthState>(DepthState::noWrite()) : DepthState::defaultState());
            _gpuMaterial->setTransparent(blended);
            _gpuBlended = blended;
        }

        const auto [lo, hi] = window();
        SliceShaderParams params;
        params.domain = _volume->domain;
        params.dims = _volume->dims;
        params.position = _position;
        params.normal = _normal;
        params.windowMin = lo;
        params.windowMax = hi;
        params.contours = _contours;
        params.contourColor = {_contourColor.r, _contourColor.g, _contourColor.b};
        params.contourWidth = _contourWidth;
        params.opacity = opacity;
        params.blend = mixing && _nextTexture ? _alpha : 0.0f;
        params.licStrength = updateLic(device) ? _licStrength : 0.0f;
        if (sharp) params.image = {sharp->image.width, sharp->image.height};
        else params.decode = _volumeTexture->decode;
        if (nextSharp) params.nextImage = {nextSharp->image.width, nextSharp->image.height};
        else if (_nextTexture) params.nextDecode = _nextTexture->decode;
        _gpuMaterial->setData(sliceShaderData(params));
        _gpuMaterial->setOutput(device, engine->scene() ? engine->scene()->exposure() : 1.0f);

        auto* render = e->findComponent<RenderComponent>();
        if (!_gpuDrawn) {
            if (!_quad) {
                PrimitiveGeometry quad;
                quad.positions = {-0.5f, -0.5f, 0.0f, 0.5f, -0.5f, 0.0f, 0.5f, 0.5f, 0.0f, -0.5f, 0.5f, 0.0f};
                quad.normals = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
                quad.uvs = {0, 1, 1, 1, 1, 0, 0, 0};
                quad.indices = {0, 1, 2, 0, 2, 3};
                _quad = createMeshFromGeometry(engine->graphicsDevice(), quad);
            }
            if (!_quad) {
                return false;
            }
            if (!render) {
                render = static_cast<RenderComponent*>(e->addComponent<RenderComponent>());
                if (!render) {
                    spdlog::warn("[slice] entity '{}' cannot have a render component; nothing drawn", e->name());
                    return false;
                }
                _ownsRenderComponent = true;
            }
            render->setType("asset");
            detail_components::removeDrawn(*render, _material.get());   // a CPU slice it replaces
            auto instance = std::make_unique<MeshInstance>(_quad, _gpuMaterial, e);
            instance->setCastShadows(false);
            instance->setReceiveShadows(false);
            render->addMeshInstance(std::move(instance));
            _gpuDrawn = true;
            _hasComputed = false;
        }

        // The quad overshoots the box; what is drawn is the plane's cut through it.
        if (render) {
            const Domain3D d = sliceBounds(params);
            BoundingBox local;
            local.setCenter(Vector3((d.min[0] + d.max[0]) * 0.5f, (d.min[1] + d.max[1]) * 0.5f, (d.min[2] + d.max[2]) * 0.5f));
            local.setHalfExtents(d.extentX() * 0.5f, d.extentY() * 0.5f, d.extentZ() * 0.5f);
            BoundingBox worldBox;
            worldBox.setFromTransformedAabb(local, e->worldTransform());
            for (MeshInstance* instance : render->meshInstances()) {
                if (instance && instance->material() == _gpuMaterial.get()) {
                    instance->setCustomAabb(worldBox);
                }
            }
        }
        _triangleCount = 2;
        return true;
    }

    void Slice::refresh()
    {
        if (!_volume || !_volume->valid()) {
            releaseGpu();
            if (_hasComputed) {
                _hasComputed = false;
                detail_components::show(entity(), TubeMesh{}, _material, _ownsRenderComponent, "slice");
            }
            _triangleCount = _contourLineCount = 0;
            _valueMin = _valueMax = 0.0f;
            return;
        }
        if (_mode == Mode::Gpu && drawGpu()) {
            return;
        }
        releaseGpu();
        const std::shared_ptr<const Volume3D> shown = shownVolume();
        const Key key{shown.get(), shown->version, _position, _normal, _resolution, _transferFunction, _autoWindow,
            _windowMin, _windowMax, _contours, _contourColor.r, _contourColor.g, _contourColor.b, _contourWidth};
        if (_hasComputed && key == _computed) {
            return;
        }
        _computed = key;
        _hasComputed = true;
        compute();
    }

    void Slice::compute()
    {
        using namespace vecmath;
        ++_computeCount;
        const std::shared_ptr<const Volume3D> shown = shownVolume();
        const Domain3D& d = shown->domain;
        Plane3D plane;
        for (size_t a = 0; a < 3; ++a) {
            plane.point[a] = d.min[a] + _position[a] * (d.max[a] - d.min[a]);
        }
        plane.normal = vecmath::normalize(_normal);
        CuttingPlaneParams sampling;
        sampling.resolution = _resolution;
        const SliceImage2D image = CuttingPlane3D::extractSlice(*shown, plane, sampling);

        TubeMesh mesh;
        _triangleCount = _contourLineCount = 0;
        _valueMin = _valueMax = 0.0f;
        if (image.valid()) {
            // The sampled rectangle overshoots oblique planes; cut to the box so each face is a clean edge.
            IsosurfaceMesh sheet;
            sheet.vertices.resize(image.positions.size());
            for (size_t i = 0; i < image.positions.size(); ++i) {
                sheet.vertices[i].position = image.positions[i];
                sheet.vertices[i].normal = plane.normal;
            }
            for (int y = 0; y + 1 < image.height; ++y) {
                for (int x = 0; x + 1 < image.width; ++x) {
                    const auto a = static_cast<uint32_t>(y * image.width + x), b = a + 1,
                               c = a + static_cast<uint32_t>(image.width), e = c + 1;
                    sheet.indices.insert(sheet.indices.end(), {a, b, e, a, e, c});
                }
            }
            for (size_t a = 0; a < 3; ++a) {
                Vec3f axis{0.0f, 0.0f, 0.0f};
                axis[a] = 1.0f;
                sheet = clipMesh(sheet, Plane3D{d.min, axis});
                sheet = clipMesh(sheet, Plane3D{d.max, scale(axis, -1.0f)});
            }

            const auto [lo, hi] = window();
            const float span = hi > lo ? hi - lo : 1.0f;
            const TransferFunction1D colors = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
            float least = std::numeric_limits<float>::max(), largest = std::numeric_limits<float>::lowest();
            mesh.vertices.resize(sheet.vertices.size());
            for (size_t i = 0; i < sheet.vertices.size(); ++i) {
                const float value = shown->sampleTrilinear(sheet.vertices[i].position);
                least = std::min(least, value);
                largest = std::max(largest, value);
                TubeVertex& v = mesh.vertices[i];
                v.position = sheet.vertices[i].position;
                v.normal = plane.normal;
                v.color = colors.sample(std::clamp((value - lo) / span, 0.0f, 1.0f));
                v.uv1 = {value, 0.0f};
            }
            mesh.indices = sheet.indices;
            _triangleCount = static_cast<int>(mesh.triangleCount());
            if (!sheet.vertices.empty()) {
                _valueMin = least;
                _valueMax = largest;
            }

            if (_contours > 0 && hi > lo) {
                ContourParams levels;
                for (int i = 0; i < _contours; ++i) {
                    levels.isovalues.push_back(lo + (hi - lo) * static_cast<float>(i + 1) / static_cast<float>(_contours + 1));
                }
                LineSet3D lines;
                for (const ContourLine3D& contour : ContourExtractor3D::extractContours(image, levels).lines) {
                    Polyline3D run;
                    auto close = [&] {
                        if (run.vertices.size() >= 2) {
                            lines.add(std::move(run));
                        }
                        run = {};
                    };
                    for (const Vec3f& p : contour.points) {
                        if (d.contains(p)) {
                            LineVertex3D v;
                            v.position = p;
                            run.vertices.push_back(v);
                        } else {
                            close();
                        }
                    }
                    close();
                }
                _contourLineCount = static_cast<int>(lines.size());
                if (!lines.empty()) {
                    TubeMeshParams tube;
                    tube.radius = _contourWidth * std::max({d.extentX(), d.extentY(), d.extentZ()});
                    tube.segments = 6;
                    const Vec4f color{_contourColor.r, _contourColor.g, _contourColor.b, 1.0f};
                    tube.transferFn = TransferFunction1D({{0.0f, color}, {1.0f, color}});
                    const TubeMesh tubes = TubeMeshGenerator{}.generate(lines, tube);
                    const auto base = static_cast<uint32_t>(mesh.vertices.size());
                    mesh.vertices.insert(mesh.vertices.end(), tubes.vertices.begin(), tubes.vertices.end());
                    for (const uint32_t index : tubes.indices) {
                        mesh.indices.push_back(base + index);
                    }
                }
            }
        }
        detail_components::show(entity(), mesh, _material, _ownsRenderComponent, "slice");
    }

    const Material* Slice::drawnMaterial() const
    {
        return _gpuDrawn ? static_cast<const Material*>(_gpuMaterial.get()) : _material.get();
    }
}
