// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Direct volume rendering of a scalar volume, as a component of an entity: give it a Volume3D,
// and every pixel's view ray is marched through the volume's box (in the entity's own space, so
// the entity's transform places, turns and scales it), each sample's value mapped through a
// transfer function to a colour and an opacity, composited front to back.
//
// It is a script on the entity's script component, drawing through the entity's render component
// (added when the entity has none) with a full-screen quad and a Slang raymarch shader, as canvas's
// volume-texture example does. Rays stop at the scene's depth, so what is drawn in front of the
// volume (an isosurface in it, say) hides what is behind. Registered with canvas's property table
// as "volumeRender" (vis::registerVizTypes).
//
//   value -> s = (value - windowMin) / (windowMax - windowMin), clamped to [0, 1]
//   colour  = transferFunction(s) * brightness
//   opacity = density * max(0, s - threshold) / (1 - threshold), per unit of distance
//
// The window is the volume's value range unless autoWindow is off. Missing samples
// (Volume3D::missing) are uploaded as their stored value, usually 0.
//
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>

#include "core/math/vector3.h"

#include "framework/entityId.h"
#include "framework/script/script.h"

#include "../volume.h"

namespace visutwin::canvas
{
    class Mesh;
    class Texture;
}

namespace vis
{
    struct VolumeTexture3D;
    class VolumeRenderMaterial;

    class VolumeRender : public visutwin::canvas::Script
    {
    public:
        SCRIPT_NAME("volumeRender")

        VolumeRender();
        ~VolumeRender() override;

        void setVolume(std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& volume() const { return _volume; }

        /// The transfer function: an index into presets::names() (viridis, plasma, ...).
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int index);

        /// Opacity per unit of distance at the top of the value window.
        [[nodiscard]] float density() const { return _density; }
        void setDensity(float value) { _density = std::max(value, 0.0f); }

        /// Normalised values below this are transparent.
        [[nodiscard]] float threshold() const { return _threshold; }
        void setThreshold(float value) { _threshold = std::clamp(value, 0.0f, 0.999f); }

        [[nodiscard]] float brightness() const { return _brightness; }
        void setBrightness(float value) { _brightness = std::max(value, 0.0f); }

        /// Samples along each ray's path through the box.
        [[nodiscard]] int steps() const { return _steps; }
        void setSteps(int value) { _steps = std::clamp(value, 8, 2048); }

        /// The value window follows the volume's range; off, windowMin / windowMax hold.
        [[nodiscard]] bool autoWindow() const { return _autoWindow; }
        void setAutoWindow(bool value);
        [[nodiscard]] float windowMin() const { return _windowMin; }
        void setWindowMin(float value) { _windowMin = value; _autoWindow = false; }
        [[nodiscard]] float windowMax() const { return _windowMax; }
        void setWindowMax(float value) { _windowMax = value; _autoWindow = false; }

        /// The part of the box drawn, as fractions (0 to 1) of it on each axis: rays march only
        /// between clipMin and clipMax. Cuts a volume open, or trims slices that hold artefacts
        /// (a weather model's boundary zone).
        [[nodiscard]] visutwin::canvas::Vector3 clipMin() const { return {_clipMin[0], _clipMin[1], _clipMin[2]}; }
        void setClipMin(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 clipMax() const { return {_clipMax[0], _clipMax[1], _clipMax[2]}; }
        void setClipMax(const visutwin::canvas::Vector3& value);

        [[nodiscard]] float valueMin() const { return _valueMin; }
        [[nodiscard]] float valueMax() const { return _valueMax; }

        /// The camera it renders for; none (0) for the scene's first camera.
        [[nodiscard]] visutwin::canvas::EntityId camera() const { return _cameraChoice; }
        void setCamera(visutwin::canvas::EntityId id) { _cameraChoice = id; }

        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }

        void initialize() override;
        void postUpdate(float dt) override;

    private:
        void syncTextures();
        void ensureDrawn();
        void releaseDepthRequest();
        visutwin::canvas::Entity* findCamera() const;

        std::shared_ptr<const Volume3D> _volume;
        int _transferFunction = 0;
        float _density = 4.0f;
        float _threshold = 0.1f;
        float _brightness = 1.0f;
        int _steps = 192;
        bool _autoWindow = true;
        float _windowMin = 0.0f, _windowMax = 1.0f;
        float _valueMin = 0.0f, _valueMax = 0.0f;
        float _clipMin[3] = {0.0f, 0.0f, 0.0f};
        float _clipMax[3] = {1.0f, 1.0f, 1.0f};
        visutwin::canvas::EntityId _cameraChoice{};

        std::shared_ptr<VolumeRenderMaterial> _material;
        std::shared_ptr<visutwin::canvas::Mesh> _quad;
        std::shared_ptr<VolumeTexture3D> _volumeTexture;
        std::shared_ptr<visutwin::canvas::Texture> _transferTexture;
        const Volume3D* _uploadedVolume = nullptr;
        uint64_t _uploadedVersion = 0;
        int _uploadedTransfer = -1;
        visutwin::canvas::EntityId _depthCamera{};   // the camera holding our depth-map request
        bool _drawn = false;
        bool _ownsRenderComponent = false;
    };
}
