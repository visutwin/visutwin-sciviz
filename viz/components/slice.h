// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
// A slice component ("slice"): a plane through a scalar volume, cut to its box, coloured through a
// transfer function over the value window, with optional contour lines. The window follows the
// volume's range by default so slice and volume rendering colours agree.
//
// Drawn on the GPU by default (rendering/sliceShader.h): the volume is a texture, and the plane,
// window, colours and contours are uniforms, so changing them costs no CPU work. Unlit there:
// colours are the transfer function's own, and gloss does nothing. Mode::Cpu builds a lit,
// vertex-coloured mesh instead, rebuilt when the volume, plane or look change; it is also what a
// device that cannot compile the shader gets.
//
// Of a volume read in parts (volumeDetail.h) the samples at the plane are read at full resolution on
// a worker thread, and the coarser volume is drawn until they are there. Gpu mode only.
//
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "parkable.h"

#include "../bridge/volumeEncoding.h"
#include "../data/colorScale.h"
#include "../volume.h"

namespace visutwin::canvas
{
    class Material;
    class Mesh;
    class GraphicsDevice;
    class StandardMaterial;
    class Texture;
}

namespace vis
{
    struct VectorField3D;
    struct VolumeTexture3D;

    class Slice : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("slice")

        enum class Mode
        {
            Gpu,    ///< Sampled per pixel in a shader; falls back to Cpu where it does not compile.
            Cpu     ///< A lit, vertex-coloured mesh at `resolution`.
        };

        Slice();
        ~Slice() override;

        /// Null draws nothing. After changing its data in place, call Volume3D::touch().
        void setVolume(std::shared_ptr<const Volume3D> volume) { _volume = std::move(volume); }
        [[nodiscard]] const std::shared_ptr<const Volume3D>& volume() const { return _volume; }

        /// Draws `alpha` (0-1) of the way from the volume to `next`, as between two frames of a
        /// time series: mixed in the shader from the two textures, so moving alpha uploads
        /// nothing. Null, 0 or a volume sampled otherwise draws the volume alone. At 0 a `next` read
        /// in parts is read ahead: once computing() is false it can take the volume's place as sharp.
        void setBlend(std::shared_ptr<const Volume3D> next, float alpha);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& blendVolume() const { return _next; }
        [[nodiscard]] float blendAlpha() const { return _alpha; }

        /// A point on the plane, as fractions (0 to 1) of the volume's box.
        [[nodiscard]] visutwin::canvas::Vector3 position() const { return {_position[0], _position[1], _position[2]}; }
        void setPosition(const visutwin::canvas::Vector3& value);
        /// The plane normal in volume coordinates (any length).
        [[nodiscard]] visutwin::canvas::Vector3 normal() const { return {_normal[0], _normal[1], _normal[2]}; }
        void setNormal(const visutwin::canvas::Vector3& value);
        [[nodiscard]] Mode mode() const { return _mode; }
        void setMode(const Mode value) { _mode = value; }
        /// How it is drawn now: Cpu when asked for, or when the shader is not to be had.
        [[nodiscard]] Mode activeMode() const { return _gpuDrawn ? Mode::Gpu : Mode::Cpu; }
        /// The texels the GPU reads: smaller ones hold larger volumes. Colours only: the values
        /// reported come from the volume.
        [[nodiscard]] VolumePrecision precision() const { return _precision; }
        void setPrecision(const VolumePrecision value) { _precision = value; }
        /// Samples across the slice's longer side (Cpu mode).
        [[nodiscard]] int resolution() const { return _resolution; }
        void setResolution(int value) { _resolution = std::clamp(value, 8, 2048); }

        /// Index into presets::names().
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int value);
        /// The value window follows the volume's range; off, windowMin / windowMax hold.
        [[nodiscard]] bool autoWindow() const { return _autoWindow; }
        void setAutoWindow(bool value) { _autoWindow = value; }
        [[nodiscard]] float windowMin() const { return _windowMin; }
        void setWindowMin(float value) { if (!std::isfinite(value)) return; _windowMin = value; _autoWindow = false; }
        [[nodiscard]] float windowMax() const { return _windowMax; }
        void setWindowMax(float value) { if (!std::isfinite(value)) return; _windowMax = value; _autoWindow = false; }

        /// Contour lines evenly spaced inside the window (ends excluded); 0 for none.
        [[nodiscard]] int contours() const { return _contours; }
        void setContours(int value) { _contours = std::clamp(value, 0, 256); }
        [[nodiscard]] visutwin::canvas::Color contourColor() const { return _contourColor; }
        void setContourColor(const visutwin::canvas::Color& value) { _contourColor = value; }
        /// Half-width, as a fraction of the box's longest side.
        [[nodiscard]] float contourWidth() const { return _contourWidth; }
        void setContourWidth(float value) { if (!std::isfinite(value)) return; _contourWidth = std::clamp(value, 1.0e-5f, 0.1f); }

        [[nodiscard]] float opacity() const;
        void setOpacity(float value);
        [[nodiscard]] float gloss() const;
        void setGloss(float value);

        /// Invalid with no volume.
        [[nodiscard]] ColorScale colorScale() const;

        /// A volume read in parts is still drawn coarse, or its blendVolume() still being read.
        [[nodiscard]] bool computing() const { return _computing; }

        /// The volume's range on the slice. In Gpu mode it is sampled when asked for, not per frame.
        [[nodiscard]] float valueMin() const;
        [[nodiscard]] float valueMax() const;
        [[nodiscard]] int triangleCount() const { return _triangleCount; }
        /// Contour lines drawn (a level can give several, or none); in Gpu mode, the levels the
        /// slice's values cross.
        [[nodiscard]] int contourLineCount() const;
        /// CPU slices built: none in Gpu mode.
        [[nodiscard]] uint64_t computeCount() const { return _computeCount; }
        /// Surface LIC: streaks along this field's direction in the plane modulate the colours, so
        /// the flow shows over the scalar. In the volume's coordinates; null for none. Gpu mode only.
        void setLicField(std::shared_ptr<const VectorField3D> field) { _licField = std::move(field); }
        [[nodiscard]] const std::shared_ptr<const VectorField3D>& licField() const { return _licField; }
        /// 0 shows no streaks, 1 the strongest; drawn only with a LIC field.
        [[nodiscard]] float licStrength() const { return _licStrength; }
        void setLicStrength(float value) { if (std::isfinite(value)) _licStrength = std::clamp(value, 0.0f, 1.0f); }
        /// Pixels along the LIC image's longer side.
        [[nodiscard]] int licResolution() const { return _licResolution; }
        void setLicResolution(int value) { _licResolution = std::clamp(value, 32, 2048); }
        /// Streak length: pixels followed each way.
        [[nodiscard]] int licLength() const { return _licLength; }
        void setLicLength(int value) { _licLength = std::clamp(value, 1, 200); }
        /// LIC images computed so far (each plane, field or setting change makes one).
        [[nodiscard]] uint64_t licCount() const { return _licCount; }
        /// The latest LIC image's size; 0 before one.
        [[nodiscard]] int licWidth() const { return _licWidth; }
        [[nodiscard]] int licHeight() const { return _licHeight; }

        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }
        /// The material of the instances this component drew.
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const;

        void refresh();
        void initialize() override;
        void update(float dt) override;

    private:
        class GpuMaterial;
        struct Sharp;
        struct Reading;

        void compute();
        [[nodiscard]] bool blending() const;
        /// What is drawn as one volume, for the CPU's reading of it: the mix when blending.
        [[nodiscard]] std::shared_ptr<const Volume3D> shownVolume() const;
        [[nodiscard]] std::pair<float, float> window() const;
        [[nodiscard]] bool drawGpu();
        void releaseGpu();
        void sampleRange() const;
        /// Reads what the plane cuts of the volumes read in parts; returns what is no longer wanted,
        /// to be let go of once it is not bound.
        std::vector<std::shared_ptr<Sharp>> updateSharp(visutwin::canvas::GraphicsDevice* device);
        /// Null until it is there.
        [[nodiscard]] const Sharp* sharpOf(const Volume3D* volume) const;
        void stopReading();
        /// Recomputes and uploads the LIC image when its inputs changed; false draws none.
        [[nodiscard]] bool updateLic(visutwin::canvas::GraphicsDevice* device);

        std::shared_ptr<const Volume3D> _volume;
        std::shared_ptr<const Volume3D> _next;
        float _alpha = 0.0f;
        // The two mixed on the CPU, made when a CPU path asks.
        struct Mixed
        {
            const Volume3D* a = nullptr;
            const Volume3D* b = nullptr;
            uint64_t versionA = 0, versionB = 0;
            float alpha = 0.0f;
            std::shared_ptr<const Volume3D> data;
        };
        mutable Mixed _mixed;
        Vec3f _position{0.5f, 0.5f, 0.5f};
        Vec3f _normal{0.0f, 0.0f, 1.0f};
        Mode _mode = Mode::Gpu;
        int _resolution = 256;
        int _transferFunction = 0;
        bool _autoWindow = true;
        float _windowMin = 0.0f, _windowMax = 1.0f;
        int _contours = 0;
        visutwin::canvas::Color _contourColor{0.05f, 0.05f, 0.05f, 1.0f};
        float _contourWidth = 0.002f;
        std::shared_ptr<const VectorField3D> _licField;
        float _licStrength = 0.0f;
        int _licResolution = 512;
        int _licLength = 20;
        struct LicKey
        {
            const VectorField3D* field = nullptr;
            uint64_t version = 0;
            Vec3f position{}, normal{}, boxMin{}, boxMax{};
            int resolution = 0, length = 0;
            bool operator==(const LicKey&) const = default;
        };
        LicKey _licKey;
        bool _hasLic = false;
        uint64_t _licCount = 0;
        int _licWidth = 0, _licHeight = 0;
        std::shared_ptr<visutwin::canvas::Texture> _licTexture;

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;

        // Gpu mode: the quad, its material, and the two textures the material reads.
        std::shared_ptr<GpuMaterial> _gpuMaterial;
        std::shared_ptr<visutwin::canvas::Mesh> _quad;
        std::shared_ptr<VolumeTexture3D> _volumeTexture;   // shared with other components drawing the volume
        std::shared_ptr<VolumeTexture3D> _nextTexture;
        const Volume3D* _uploadedNext = nullptr;
        uint64_t _uploadedNextVersion = 0;
        std::shared_ptr<visutwin::canvas::Texture> _transferTexture;
        const Volume3D* _uploadedVolume = nullptr;
        std::vector<std::shared_ptr<Sharp>> _sharp;     // of the volume, and of the next
        std::unique_ptr<Reading> _reading;              // one at a time
        uint64_t _sharpCount = 0;
        bool _computing = false;
        const visutwin::canvas::Texture* _bound = nullptr;
        const visutwin::canvas::Texture* _boundNext = nullptr;
        VolumePrecision _precision = VolumePrecision::Full;
        VolumePrecision _uploadedPrecision = VolumePrecision::Full;
        uint64_t _uploadedVersion = 0;
        int _uploadedTransfer = -1;
        bool _gpuUnavailable = false;
        bool _gpuDrawn = false;
        bool _gpuBlended = false;

        struct Key
        {
            const Volume3D* volume = nullptr;
            uint64_t version = 0;
            Vec3f position{};
            Vec3f normal{};
            int resolution = 0;
            int transferFunction = 0;
            bool autoWindow = true;
            float windowMin = 0.0f, windowMax = 0.0f;
            int contours = 0;
            float r = 0, g = 0, b = 0;
            float contourWidth = 0.0f;
            bool operator==(const Key&) const = default;
        };
        Key _computed;
        bool _hasComputed = false;

        // The volume's range, for the window: of _rangeOf at _rangeVersion.
        mutable const Volume3D* _rangeOf = nullptr;
        mutable uint64_t _rangeVersion = 0;
        mutable float _rangeMin = 0.0f, _rangeMax = 0.0f;
        mutable const Volume3D* _nextRangeOf = nullptr;
        mutable uint64_t _nextRangeVersion = 0;
        mutable float _nextRangeMin = 0.0f, _nextRangeMax = 0.0f;

        // Gpu mode: the range on the slice, sampled for _sampledFor when asked.
        struct RangeKey
        {
            const Volume3D* volume = nullptr;
            uint64_t version = 0;
            Vec3f position{};
            Vec3f normal{};
            uint64_t sharp = 0, nextSharp = 0;
            float alpha = 0.0f;
            bool operator==(const RangeKey&) const = default;
        };
        mutable RangeKey _sampledFor;
        mutable bool _hasSampled = false;

        mutable float _valueMin = 0.0f, _valueMax = 0.0f;
        int _triangleCount = 0;
        int _contourLineCount = 0;
        uint64_t _computeCount = 0;
        bool _ownsRenderComponent = false;
    };
}
