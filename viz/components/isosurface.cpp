// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
#include "isosurface.h"
#include "coloredMesh.h"
#include "finite.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <exception>
#include <format>
#include <limits>
#include <tuple>
#include <utility>

#include "framework/components/componentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "platform/graphics/texture.h"
#include "scene/materials/standardMaterial.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "spdlog/spdlog.h"

#include "../algorithms/flyingEdges3d.h"
#include "../algorithms/lic3d.h"
#include "../algorithms/marchingCubes.h"
#include "../algorithms/meshFilters.h"
#include "../bridge/isosurfaceMeshBridge.h"

namespace vis
{
    using namespace visutwin::canvas;

    /// A standard material that also binds the LIC volume, on the thickness map's lane: the
    /// surface's own shading never reads it (no thickness map is set), only the LIC chunk.
    class Isosurface::LicMaterial final : public StandardMaterial
    {
    public:
        void setLicTexture(Texture* texture)
        {
            if (_lic != texture) {
                _lic = texture;
                markUniformsDirty();
            }
        }

        void getTextureSlots(std::vector<TextureSlot>& slots) const override
        {
            StandardMaterial::getTextureSlots(slots);
            if (_lic) {
                slots.push_back({kLicSlot, _lic});
            }
        }

    private:
        static constexpr int kLicSlot = 32;    // the thickness map's
        Texture* _lic = nullptr;
    };

    namespace
    {
        // Volumes up to these sizes take a few milliseconds at most: less than the frame of delay
        // a worker adds. The mesh filters cost far more than the extraction.
        constexpr size_t kInlineSamples = size_t{1} << 19;
        constexpr size_t kInlineFilteredSamples = size_t{1} << 16;

        /// The lit colour times the LIC, read where the fragment lies in the volume's box. The box
        /// is written in: it changes with the volume's, which recompiles the variant, while the
        /// strength is in the texture's values.
        std::string licChunk(const Volume3D& lic)
        {
            const Domain3D& d = lic.domain;
            return std::format(R"slang(
float3 forwardUserLitColor(float3 color, float3 albedo, float3 worldNormal, float3 worldPos)
{{
    // World back to the entity's own space: the model matrix's rows are its axes and origin.
    const float4x4 m = drawModel();
    const float3 a = m[0].xyz, b = m[1].xyz, c = m[2].xyz;
    const float3 w = worldPos - m[3].xyz;
    const float det = dot(a, cross(b, c));
    const float3 local = float3(dot(w, cross(b, c)), dot(w, cross(c, a)), dot(w, cross(a, b))) / det;
    const float3 boxMin = float3({:.9g}, {:.9g}, {:.9g});
    const float3 boxSize = float3({:.9g}, {:.9g}, {:.9g});
    const float3 dims = float3({}, {}, {});
    const float3 uvw = (saturate((local - boxMin) / boxSize) * (dims - 1.0) + 0.5) / dims;
    const float lic = VT_MAP_VOLUME_SAMPLE_LEVEL(VT_MAP_LANE_thicknessMap, uvw, 0.0).r;
    return color * (2.0 * lic);
}}

float forwardUserFogFactor(float fogFactor, float3 worldPos)
{{
    return fogFactor;
}}

float3 forwardUserFragmentEnd(float3 color, float3 worldPos, float3 worldNormal)
{{
    return color;
}}
)slang",
                d.min[0], d.min[1], d.min[2], std::max(d.max[0] - d.min[0], 1e-20f), std::max(d.max[1] - d.min[1], 1e-20f),
                std::max(d.max[2] - d.min[2], 1e-20f), lic.dims[0], lic.dims[1], lic.dims[2]);
        }
    }

    Isosurface::Isosurface()
        : _material(std::make_shared<LicMaterial>())
    {
        // The look createIsosurfaceMesh gives a surface by default.
        const IsosurfaceMaterialParams defaults;
        _material->setName("isosurface");
        _material->setDiffuse(defaults.baseColor);
        _material->setMetalness(defaults.metalness);
        _material->setUseMetalness(true);
        _material->setGloss(defaults.gloss);
        setTwoSided(defaults.twoSidedLighting);
    }

    Isosurface::~Isosurface()
    {
        // A worker still running is told to give up, then waited for: the future would wait anyway.
        _licCancel->store(true);
        if (_licPending.valid()) {
            _licPending.wait();
        }
        _material->setLicTexture(nullptr);   // it keeps a raw pointer
    }

    void Isosurface::setVolume(std::shared_ptr<const Volume3D> volume)
    {
        _volume = std::move(volume);
        updateValueRange();
    }

    void Isosurface::setIsovalue(const float value)
    {
        if (!std::isfinite(value)) return;
        _isovalue = value;
    }

    void Isosurface::setAlgorithm(const Algorithm value)
    {
        _algorithm = value;
    }

    void Isosurface::setFlipNormals(const bool value)
    {
        _flipNormals = value;
    }

    void Isosurface::setClipMin(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        _clipMin = {std::clamp(value.getX(), 0.0f, 1.0f), std::clamp(value.getY(), 0.0f, 1.0f),
            std::clamp(value.getZ(), 0.0f, 1.0f)};
    }

    void Isosurface::setClipMax(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        _clipMax = {std::clamp(value.getX(), 0.0f, 1.0f), std::clamp(value.getY(), 0.0f, 1.0f),
            std::clamp(value.getZ(), 0.0f, 1.0f)};
    }

    void Isosurface::setLargestRegions(const int value)
    {
        _largestRegions = std::max(value, 0);
    }

    void Isosurface::setSmoothing(const int value)
    {
        _smoothing = std::clamp(value, 0, 1000);
    }

    void Isosurface::setReduction(const float value)
    {
        if (!std::isfinite(value)) return;
        _reduction = std::clamp(value, 0.0f, 0.99f);
    }

    namespace
    {
        /// The surface with only the triangles wholly inside `box`, its vertices renumbered.
        IsosurfaceMesh clipped(const IsosurfaceMesh& surface, const Domain3D& box)
        {
            const auto inside = [&](const Vec3f& p) {
                return p[0] >= box.min[0] && p[0] <= box.max[0] && p[1] >= box.min[1] && p[1] <= box.max[1] &&
                       p[2] >= box.min[2] && p[2] <= box.max[2];
            };
            IsosurfaceMesh out;
            std::vector<uint32_t> remap(surface.vertices.size(), UINT32_MAX);
            for (size_t t = 0; t + 2 < surface.indices.size(); t += 3) {
                const uint32_t* tri = &surface.indices[t];
                if (!inside(surface.vertices[tri[0]].position) || !inside(surface.vertices[tri[1]].position) ||
                    !inside(surface.vertices[tri[2]].position)) {
                    continue;
                }
                for (int k = 0; k < 3; ++k) {
                    uint32_t& index = remap[tri[k]];
                    if (index == UINT32_MAX) {
                        index = static_cast<uint32_t>(out.vertices.size());
                        out.vertices.push_back(surface.vertices[tri[k]]);
                    }
                    out.indices.push_back(index);
                }
            }
            return out;
        }
    }

    Color Isosurface::color() const { return _material->diffuse(); }
    void Isosurface::setColor(const Color& value) { _material->setDiffuse(value); }

    float Isosurface::opacity() const { return _material->opacity(); }

    void Isosurface::setOpacity(const float value)
    {
        if (!std::isfinite(value)) return;
        const float opacity = std::clamp(value, 0.0f, 1.0f);
        const bool blend = opacity < 1.0f;
        _material->setOpacity(opacity);
        // Blending disables depth writes so translucent surfaces blend; switch only on change (it selects a shader).
        if (blend != (_material->alphaMode() == AlphaMode::BLEND)) {
            _material->setAlphaMode(blend ? AlphaMode::BLEND : AlphaMode::OPAQUE);
        }
    }

    float Isosurface::gloss() const { return _material->gloss(); }
    void Isosurface::setGloss(const float value) { if (!std::isfinite(value)) return; _material->setGloss(value); }

    float Isosurface::metalness() const { return _material->metalness(); }
    void Isosurface::setMetalness(const float value) { if (!std::isfinite(value)) return; _material->setMetalness(value); }

    bool Isosurface::twoSided() const { return _material->twoSidedLighting(); }
    void Isosurface::setTwoSided(const bool value)
    {
        _material->setTwoSidedLighting(value);
        _material->setCullMode(value ? CullMode::CULLFACE_NONE : CullMode::CULLFACE_BACK);
    }

    void Isosurface::initialize()
    {
        refresh();
    }

    void Isosurface::update(float /*dt*/)
    {
        refresh();
        updateLic(false);
    }

    void Isosurface::computeLicNow() { updateLic(true); }

    void Isosurface::updateLic(const bool wait)
    {
        // A throw in the worker comes out of get(): the last LIC stays, and the key is not tried again.
        const auto collect = [this] {
            try {
                _licVolume = _licPending.get();
                ++_licCount;
            } catch (const std::exception& e) {
                spdlog::warn("[isosurface] the surface LIC failed: {}", e.what());
            }
        };
        if (_licPending.valid() && (wait || _licPending.wait_for(std::chrono::seconds(0)) == std::future_status::ready)) {
            collect();
        }
        const bool wanted = _licStrength > 0.0f && _licField && _licField->valid() && _volume && _volume->valid();
        if (wanted) {
            const LicKey key{_volume.get(), _volume->version, _licField.get(), _licField->version, _licResolution, _licLength};
            if ((!_hasLicKey || !(key == _licKey)) && !_licPending.valid()) {
                _licKey = key;
                _hasLicKey = true;
                Lic3DOptions options;
                options.steps = _licLength;
                _licPending = std::async(std::launch::async,
                    [volumeInput = detail_components::InputCopy(_volume),
                        fieldInput = detail_components::InputCopy(_licField), resolution = _licResolution, options, cancel = _licCancel]() mutable {
                        options.cancel = cancel.get();
                        const Volume3D volume = volumeInput.take();
                        const VectorField3D field = fieldInput.take();
                        return lic3d::alongLevelSets(volume, field, resolution, options);
                    });
                if (wait) {
                    collect();
                }
            }
        }
        if (!wanted) {
            _hasLicKey = false;     // asked for again, it is made again
        }
        drawLic();
    }

    void Isosurface::drawLic()
    {
        // _uploadedLic is only compared: the volume it named may be gone.
        const bool show = _licStrength > 0.0f && _licField && _licVolume && _licVolume->valid();
        if (!show) {
            if (_licDrawn) {
                _material->removeShaderChunk("forward-fragment-user");
                _material->setLicTexture(nullptr);
                _licTexture.reset();
                _uploadedLic = nullptr;
                _licDrawn = false;
            }
            return;
        }
        if (_uploadedLic == _licVolume.get() && _uploadedStrength == _licStrength) {
            return;
        }
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        GraphicsDevice* device = engine ? engine->graphicsDevice().get() : nullptr;
        if (!device) {
            return;
        }
        // Around mid-grey, scaled by the strength: the shader doubles it, so the mean colour holds.
        const Volume3D& lic = *_licVolume;
        std::vector<uint8_t> bytes(lic.data.size());
        for (size_t i = 0; i < bytes.size(); ++i) {
            const float v = std::isfinite(lic.data[i]) ? 0.5f + (std::clamp(lic.data[i], 0.0f, 1.0f) - 0.5f) * _licStrength : 0.5f;
            bytes[i] = static_cast<uint8_t>(std::lround(v * 255.0f));
        }
        TextureOptions options;
        options.width = static_cast<uint32_t>(lic.dims[0]);
        options.height = static_cast<uint32_t>(lic.dims[1]);
        options.depth = static_cast<uint32_t>(lic.dims[2]);
        options.format = PixelFormat::PIXELFORMAT_R8;
        options.volume = true;
        options.mipmaps = false;
        options.numLevels = 1;
        options.minFilter = FilterMode::FILTER_LINEAR;
        options.magFilter = FilterMode::FILTER_LINEAR;
        options.name = "IsosurfaceLIC";
        auto texture = std::make_shared<Texture>(device, options);
        texture->setLevelData(0, bytes.data(), bytes.size());
        texture->upload();
        texture->setAddressU(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        texture->setAddressV(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        texture->setAddressW(AddressMode::ADDRESS_CLAMP_TO_EDGE);
        _material->setLicTexture(texture.get());
        _licTexture = std::move(texture);   // after the rebind: frees the old one
        if (std::string chunk = licChunk(lic); chunk != _licChunk || !_licDrawn) {
            _material->setShaderChunk("forward-fragment-user", chunk);
            _licChunk = std::move(chunk);
        }
        _uploadedLic = _licVolume.get();
        _uploadedStrength = _licStrength;
        _licDrawn = true;
    }

    void Isosurface::refresh(const bool wait)
    {
        if (const auto surface = _worker.take(wait, "isosurface")) {
            draw(*surface);
        }
        if (!_volume || !_volume->valid()) {
            _worker.discard();
            if (_hasExtracted) {
                clear();
            }
            return;
        }
        // A volume changed in place and touched since it was set.
        if (_rangeVolume != _volume.get() || _rangeVersion != _volume->version) {
            updateValueRange();
        }
        const Key key{_volume.get(), _volume->version, _isovalue, _algorithm, _flipNormals, _clipMin, _clipMax,
            _largestRegions, _smoothing, _reduction};
        // One extraction at a time; a change meanwhile starts the next when it is done.
        if ((_hasExtracted && key == _extracted) || _worker.running()) {
            return;
        }
        _extracted = key;
        _hasExtracted = true;
        const bool filtered = _largestRegions > 0 || _smoothing > 0 || _reduction > 0.0f;
        if (wait || _volume->data.size() <= (filtered ? kInlineFilteredSamples : kInlineSamples)) {
            draw(extract(*_volume, key, std::atomic<bool>{false}));
            return;
        }
        _worker.start(_volume, [volume = _volume, key](const std::atomic<bool>& cancel) { return extract(*volume, key, cancel); });
    }

    IsosurfaceMesh Isosurface::extract(const Volume3D& volume, const Key& key, const std::atomic<bool>& cancel)
    {
        MarchingCubesParams params;
        params.isovalue = key.isovalue;
        params.computeNormals = true;
        // Normals and fronts face lower values, higher ones when flipped.
        params.flipNormals = key.flipNormals;
        IsosurfaceMesh surface = key.algorithm == Algorithm::MarchingCubes
            ? MarchingCubes::extract(volume, params)
            : FlyingEdges::extract(volume, params);
        if (key.clipMin != Vec3f{0.0f, 0.0f, 0.0f} || key.clipMax != Vec3f{1.0f, 1.0f, 1.0f}) {
            const Domain3D& d = volume.domain;
            Domain3D box = d;
            for (int a = 0; a < 3; ++a) {
                const float size = d.max[a] - d.min[a];
                box.min[a] = d.min[a] + size * std::min(key.clipMin[a], key.clipMax[a]);
                box.max[a] = d.min[a] + size * std::max(key.clipMin[a], key.clipMax[a]);
            }
            surface = clipped(surface, box);
        }
        if (key.largestRegions > 0 && !cancel) {
            surface = keepLargestRegions(surface, static_cast<size_t>(key.largestRegions));
        }
        if (key.smoothing > 0 && !cancel) {
            MeshSmoothParams smooth;
            smooth.iterations = key.smoothing;
            smoothMesh(surface, smooth);
            // Smoothed normals come from triangles already wound as asked, so they agree.
        }
        if (key.reduction > 0.0f && !cancel) {
            MeshDecimateParams decimate;
            decimate.reduction = key.reduction;
            surface = decimateMesh(surface, decimate);
        }
        return surface;
    }

    void Isosurface::draw(const IsosurfaceMesh& surface)
    {
        ++_extractionCount;
        _vertexCount = static_cast<int>(surface.vertexCount());
        _triangleCount = static_cast<int>(surface.triangleCount());
        if (surface.empty()) {
            show(nullptr);
            return;
        }

        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        GraphicsDevice* device = engine ? engine->graphicsDevice().get() : nullptr;
        if (!device) {
            spdlog::warn("[isosurface] entity '{}' has no engine with a graphics device; nothing drawn",
                entity() ? entity()->name() : std::string{});
            show(nullptr);
            return;
        }
        // Keep our own material so a change of look never re-extracts.
        show(createIsosurfaceMesh(device, surface).mesh);
    }

    void Isosurface::show(std::shared_ptr<Mesh> mesh)
    {
        Entity* e = entity();
        if (!e) {
            return;
        }
        auto* render = e->findComponent<RenderComponent>();
        if (!mesh) {
            if (render) {
                detail_components::removeDrawn(*render, _material.get());
            }
            return;
        }
        if (!render) {
            render = static_cast<RenderComponent*>(e->addComponent<RenderComponent>());
            if (!render) {
                spdlog::warn("[isosurface] entity '{}' cannot have a render component (no render system); "
                             "nothing drawn", e->name());
                return;
            }
            _ownsRenderComponent = true;
        }
        // "asset": the render component draws the given mesh, building no primitive of its own.
        render->setType("asset");
        detail_components::removeDrawn(*render, _material.get());
        render->addMeshInstance(std::make_unique<MeshInstance>(std::move(mesh), _material, e));
    }

    void Isosurface::clear()
    {
        _hasExtracted = false;
        _vertexCount = 0;
        _triangleCount = 0;
        show(nullptr);
    }

    void Isosurface::updateValueRange()
    {
        _rangeVolume = _volume.get();
        _rangeVersion = _volume ? _volume->version : 0;
        _valueMin = 0.0f;
        _valueMax = 0.0f;
        if (!_volume) {
            return;
        }
        // Present samples only (Volume3D::missing).
        std::tie(_valueMin, _valueMax) = _volume->valueRange();
    }

    const Material* Isosurface::drawnMaterial() const { return _material.get(); }
}
