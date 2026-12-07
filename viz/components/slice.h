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
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "parkable.h"

#include "../data/colorScale.h"
#include "../volume.h"

namespace visutwin::canvas
{
    class Material;
    class Mesh;
    class StandardMaterial;
    class Texture;
}

namespace vis
{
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

        /// The volume's range on the slice. In Gpu mode it is sampled when asked for, not per frame.
        [[nodiscard]] float valueMin() const;
        [[nodiscard]] float valueMax() const;
        [[nodiscard]] int triangleCount() const { return _triangleCount; }
        /// Contour lines drawn (a level can give several, or none); in Gpu mode, the levels the
        /// slice's values cross.
        [[nodiscard]] int contourLineCount() const;
        /// CPU slices built: none in Gpu mode.
        [[nodiscard]] uint64_t computeCount() const { return _computeCount; }
        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }
        /// The material of the instances this component drew.
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const;

        void refresh();
        void initialize() override;
        void update(float dt) override;

    private:
        class GpuMaterial;

        void compute();
        [[nodiscard]] std::pair<float, float> window() const;
        [[nodiscard]] bool drawGpu();
        void releaseGpu();
        void sampleRange() const;

        std::shared_ptr<const Volume3D> _volume;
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

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;

        // Gpu mode: the quad, its material, and the two textures the material reads.
        std::shared_ptr<GpuMaterial> _gpuMaterial;
        std::shared_ptr<visutwin::canvas::Mesh> _quad;
        std::shared_ptr<VolumeTexture3D> _volumeTexture;   // shared with other components drawing the volume
        std::shared_ptr<visutwin::canvas::Texture> _transferTexture;
        const Volume3D* _uploadedVolume = nullptr;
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

        // Gpu mode: the range on the slice, sampled for _sampledFor when asked.
        struct RangeKey
        {
            const Volume3D* volume = nullptr;
            uint64_t version = 0;
            Vec3f position{};
            Vec3f normal{};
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
