// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
#include "isosurface.h"
#include "coloredMesh.h"
#include "detailReads.h"
#include "finite.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <exception>
#include <format>
#include <limits>
#include <optional>
#include <thread>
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

#include "../algorithms/detailSurface.h"
#include "../algorithms/flyingEdges3d.h"
#include "../algorithms/lic3d.h"
#include "../algorithms/marchingCubes.h"
#include "../algorithms/meshFilters.h"
#include "../bridge/isosurfaceMeshBridge.h"
#include "../temporal/frameBlend.h"
#include "../volumeDetail.h"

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

        // A large surface goes to the GPU over some frames: in parts of about 5 MB, for this long in each.
        constexpr size_t kPartTriangles = size_t{1} << 17;
        constexpr auto kUploadTime = std::chrono::milliseconds(3);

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

    /// A surface made, drawn once all its parts are on the GPU.
    struct Isosurface::Surface
    {
        int step = 1;
        int vertexCount = 0, triangleCount = 0;
        std::vector<PackedIsosurface> parts;        ///< Those not sent yet, the last first.
        std::vector<std::shared_ptr<Mesh>> meshes;
    };

    /// The surfaces of volumes read in parts.
    struct Isosurface::Details
    {
        struct Key
        {
            std::shared_ptr<const VolumeDetail> detail, next;
            Vec3f boxMin{}, boxMax{};
            Shape shape;
            int maxTriangles = 0;
            bool operator==(const Key&) const = default;
        };
        using Clock = std::chrono::steady_clock;

        detail_components::DetailReads<Key, std::shared_ptr<Surface>> reads;       // null: none finer than the coarser volume's
        Shape shape;                        // the last asked for, and since when
        int maxTriangles = 0;
        std::optional<Clock::time_point> since;
        uint64_t drawn = 0;                 // the entry drawn, 0 for none
        bool waiting = false;
    };

    Isosurface::Isosurface()
        : _material(std::make_shared<LicMaterial>())
        , _details(std::make_unique<Details>())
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

    void Isosurface::setBlend(std::shared_ptr<const Volume3D> next, const float alpha)
    {
        _next = std::move(next);
        _alpha = std::isfinite(alpha) ? std::clamp(alpha, 0.0f, 1.0f) : 0.0f;
    }

    bool Isosurface::blending() const
    {
        return _volume && _next && _alpha > 0.0f && _next != _volume && _next->valid() && _next->dims == _volume->dims;
    }

    bool Isosurface::computing() const { return _worker.running() || _coming || _details->waiting; }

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
        // One made is drawn before the next is taken, or a moving isovalue would show none.
        if (!_coming) _coming = _worker.take(wait, "isosurface").value_or(nullptr);
        if (!_volume || !_volume->valid()) {
            _worker.discard();
            _coming.reset();
            _details->reads.stop();
            _details->reads.clear();
            _details->waiting = false;
            if (_hasExtracted || _details->drawn != 0) {
                clear();
            }
            return;
        }
        // A volume changed in place and touched since it was set.
        if (_rangeVolume != _volume.get() || _rangeVersion != _volume->version) {
            updateValueRange();
        }
        if (showDetail(wait)) {
            _worker.discard();
            _coming.reset();
            return;
        }
        if (_coming && upload(*_coming, wait)) {
            draw(*_coming);
            _coming.reset();
        }
        const bool mixing = blending();
        const Key key{_volume.get(), _volume->version, mixing ? _next.get() : nullptr, mixing ? _next->version : 0, _algorithm, shape()};
        // One extraction at a time; a change meanwhile starts the next when it is done.
        if ((_hasExtracted && key == _extracted) || _worker.running()) {
            return;
        }
        _extracted = key;
        _hasExtracted = true;
        const std::shared_ptr<const Volume3D> next = mixing ? _next : nullptr;
        if (wait || _volume->data.size() <= (key.shape.filtered() ? kInlineFilteredSamples : kInlineSamples)) {
            const std::shared_ptr<Surface> surface = extract(*_volume, next.get(), key, std::atomic<bool>{false});
            (void)upload(*surface, true);
            draw(*surface);
            return;
        }
        auto nextRead = std::make_shared<std::optional<detail_components::BackgroundRead>>();
        if (next) nextRead->emplace(next);
        _worker.start(_volume, [volume = _volume, next, nextRead, key](const std::atomic<bool>& cancel) {
            std::shared_ptr<Surface> out = extract(*volume, next.get(), key, cancel);
            nextRead->reset();
            return out;
        });
    }

    bool Isosurface::showDetail(const bool wait)
    {
        // A slider being dragged would only start reads to give up.
        constexpr auto kStill = std::chrono::milliseconds(150);
        Details& d = *_details;
        const Shape now = shape();
        std::vector<Details::Key> wanted;
        const auto want = [&](const Volume3D& v, const std::shared_ptr<const VolumeDetail>& next) {
            Details::Key key{v.detail, next, v.domain.min, v.domain.max, now, _maxTriangles};
            if (!next) key.shape.alpha = 0.0f;
            wanted.push_back(std::move(key));
        };
        const bool mixing = blending();
        if (_volume->detail && !mixing) want(*_volume, nullptr);
        else if (_volume->detail && _next->detail && _next->detail->dims == _volume->detail->dims) want(*_volume, _next->detail);
        if (wanted.empty()) {
            d.reads.stop();
            d.reads.clear();
            d.waiting = false;
            return false;
        }
        const Details::Key current = wanted.front();
        if (!mixing && _next && _next != _volume && _next->valid() && _next->detail) want(*_next, nullptr);

        const auto entryOf = [&](const Details::Key& key) -> std::shared_ptr<Surface> {
            for (const auto& e : d.reads.entries()) if (e->key == key) return e->data;
            return nullptr;
        };
        const auto known = [&](const Details::Key& key) {
            return std::any_of(d.reads.entries().begin(), d.reads.entries().end(), [&](const auto& e) { return e->key == key; });
        };
        if (d.since && (!(d.shape == now) || d.maxTriangles != _maxTriangles)) d.since = Details::Clock::now();
        else if (!d.since) d.since = Details::Clock::now() - kStill;
        d.shape = now;
        d.maxTriangles = _maxTriangles;
        const bool still = wait || Details::Clock::now() - *d.since >= kStill;
        if (!still) std::erase_if(wanted, [&](const Details::Key& key) { return !known(key); });

        const auto read = [](const Details::Key& key, const std::atomic<bool>& stop) -> std::shared_ptr<Surface> {
            DetailSurfaceParams params;
            params.isovalue = key.shape.isovalue;
            params.flipNormals = key.shape.flipNormals;
            params.box = {key.boxMin, key.boxMax};
            params.keep = key.shape.kept(params.box);
            params.maxTriangles = static_cast<size_t>(key.maxTriangles);
            params.next = key.next.get();
            params.alpha = key.shape.alpha;
            DetailSurface surface = extractDetail(*key.detail, params, &stop);
            if (surface.status == DetailSurface::Status::Unreadable) {
                spdlog::warn("[isosurface] the volume cannot be read; the surface is a coarser one's");
            }
            if (surface.status != DetailSurface::Status::Done) return nullptr;
            std::shared_ptr<Surface> out = finish(std::move(surface.mesh), key.shape, stop);
            out->step = 1 << surface.level;
            return out;
        };
        d.reads.update(wanted, read);
        while (wait && !known(current)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            d.reads.update(wanted, read);
        }
        d.waiting = !still || d.reads.computing();

        const std::shared_ptr<Surface> sharp = entryOf(current);
        // The one drawn before stays until all of this one is there.
        const bool there = sharp && upload(*sharp, wait);
        d.waiting = d.waiting || (sharp && !there);
        if (wanted.size() > 1 && (!sharp || there)) {
            if (const std::shared_ptr<Surface> ahead = entryOf(wanted.back()); ahead && !upload(*ahead, false)) d.waiting = true;
        }
        if (!sharp) return false;
        uint64_t id = 0;
        for (const auto& e : d.reads.entries()) if (e->key == current) id = e->id;
        if (!there || d.drawn == id) return true;
        draw(*sharp);
        d.drawn = id;
        _hasExtracted = false;      // the coarser one is no longer drawn
        return true;
    }

    Isosurface::Shape Isosurface::shape() const
    {
        return {_isovalue, _flipNormals, _clipMin, _clipMax, _largestRegions, _smoothing, _reduction, blending() ? _alpha : 0.0f};
    }

    Domain3D Isosurface::Shape::kept(const Domain3D& box) const
    {
        Domain3D out = box;
        for (size_t a = 0; a < 3; ++a) {
            const float size = box.max[a] - box.min[a], low = std::min(clipMin[a], clipMax[a]), high = std::max(clipMin[a], clipMax[a]);
            // A last vertex rounded past the box's own face is not outside it.
            out.min[a] = low > 0.0f ? box.min[a] + size * low : -std::numeric_limits<float>::infinity();
            out.max[a] = high < 1.0f ? box.min[a] + size * high : std::numeric_limits<float>::infinity();
        }
        return out;
    }

    std::shared_ptr<Isosurface::Surface> Isosurface::extract(const Volume3D& volume, const Volume3D* next, const Key& key,
        const std::atomic<bool>& cancel)
    {
        const std::shared_ptr<const Volume3D> mixed = next ? blendFrames(volume, *next, key.shape.alpha) : nullptr;
        const Volume3D& from = mixed ? *mixed : volume;
        MarchingCubesParams params;
        params.isovalue = key.shape.isovalue;
        params.computeNormals = true;
        // Normals and fronts face lower values, higher ones when flipped.
        params.flipNormals = key.shape.flipNormals;
        IsosurfaceMesh surface = key.algorithm == Algorithm::MarchingCubes
            ? MarchingCubes::extract(from, params)
            : FlyingEdges::extract(from, params);
        if (key.shape.clipMin != Vec3f{0.0f, 0.0f, 0.0f} || key.shape.clipMax != Vec3f{1.0f, 1.0f, 1.0f}) {
            surface = clipped(surface, key.shape.kept(volume.domain));
        }
        std::shared_ptr<Surface> out = finish(std::move(surface), key.shape, cancel);
        out->step = volume.detail ? 1 << volume.detail->coarseLevel : 1;
        return out;
    }

    std::shared_ptr<Isosurface::Surface> Isosurface::finish(IsosurfaceMesh surface, const Shape& shape, const std::atomic<bool>& cancel)
    {
        if (shape.largestRegions > 0 && !cancel) {
            surface = keepLargestRegions(surface, static_cast<size_t>(shape.largestRegions));
        }
        if (shape.smoothing > 0 && !cancel) {
            MeshSmoothParams smooth;
            smooth.iterations = shape.smoothing;
            smoothMesh(surface, smooth);
            // Smoothed normals come from triangles already wound as asked, so they agree.
        }
        if (shape.reduction > 0.0f && !cancel) {
            MeshDecimateParams decimate;
            decimate.reduction = shape.reduction;
            surface = decimateMesh(surface, decimate);
        }
        auto out = std::make_shared<Surface>();
        if (cancel) return out;
        out->vertexCount = static_cast<int>(surface.vertexCount());
        out->triangleCount = static_cast<int>(surface.triangleCount());
        out->parts = packIsosurfaceParts(surface, kPartTriangles);
        std::reverse(out->parts.begin(), out->parts.end());
        return out;
    }

    bool Isosurface::upload(Surface& surface, const bool all) const
    {
        if (surface.parts.empty()) return true;
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        GraphicsDevice* device = engine ? engine->graphicsDevice().get() : nullptr;
        if (!device) {
            spdlog::warn("[isosurface] entity '{}' has no engine with a graphics device; nothing drawn",
                entity() ? entity()->name() : std::string{});
            surface.parts.clear();
            return true;
        }
        const auto begun = std::chrono::steady_clock::now();
        do {
            // Its material is not used: with our own, a change of look never re-extracts.
            surface.meshes.push_back(createIsosurfaceMesh(device, std::move(surface.parts.back())).mesh);
            surface.parts.pop_back();
        } while (!surface.parts.empty() && (all || std::chrono::steady_clock::now() - begun < kUploadTime));
        return surface.parts.empty();
    }

    void Isosurface::draw(const Surface& surface)
    {
        ++_extractionCount;
        _vertexCount = surface.vertexCount;
        _triangleCount = surface.triangleCount;
        _step = surface.step;
        _details->drawn = 0;
        show(surface.meshes);
    }

    void Isosurface::show(const std::vector<std::shared_ptr<Mesh>>& meshes)
    {
        Entity* e = entity();
        if (!e) {
            return;
        }
        auto* render = e->findComponent<RenderComponent>();
        if (meshes.empty()) {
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
        for (const std::shared_ptr<Mesh>& mesh : meshes) render->addMeshInstance(std::make_unique<MeshInstance>(mesh, _material, e));
    }

    void Isosurface::clear()
    {
        _hasExtracted = false;
        _details->drawn = 0;
        _step = 1;
        _vertexCount = 0;
        _triangleCount = 0;
        show({});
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
        std::tie(_valueMin, _valueMax) = _volume->detail ? std::pair{_volume->detail->min, _volume->detail->max} : _volume->valueRange();
    }

    const Material* Isosurface::drawnMaterial() const { return _material.get(); }
}
