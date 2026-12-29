// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Direct volume rendering component ("volumeRender"): a full-screen raymarch through a Volume3D's
// box in entity space, composited front to back through a transfer function, or MIP. Rays stop at
// scene depth. Options: lighting by a headlight or the scene's lights, with shadows, an in-march isosurface, gradient opacity, up to kMaxChannels extra
// volumes, a detail (e.g. LIC) volume, empty-space skipping and fewer steps while the view moves.
// The shader is composed for the options in use (rendering/volumeShaderComposer.h).
// A volume larger than one texture, or than textureBudget, is drawn from the bricks that show.
// Missing samples upload as kMissingValue and are transparent; real data below -1e30 would read as missing.
//
#pragma once

#include <algorithm>
#include <cmath>
#include <array>
#include <cstdint>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/math/color.h"
#include "core/math/vector3.h"

#include "framework/entityId.h"
#include "framework/script/script.h"

#include "parkable.h"

#include "../bridge/brickedVolume.h"
#include "../bridge/volumeEncoding.h"
#include "../data/colorScale.h"
#include "../data/transferFunction.h"
#include "../rendering/volumeLightGrid.h"
#include "../rendering/volumeOccupancy.h"
#include "../volume.h"

namespace visutwin::canvas
{
    class Camera;
    class CameraComponent;
    class GraphicsDevice;
    class LightComponent;
    class Material;
    class Mesh;
    class StandardMaterial;
    class Texture;
}

namespace vis
{
    struct VolumeTexture3D;
    struct ComposedVolumeShader;
    class StreamedBricks;
    struct BrickView;
    class VolumeRenderMaterial;
    class VolumeShaderComponent;
    class VolumeShadingComponent;
    class VolumeSceneShadingComponent;
    class VolumeIsosurfaceComponent;
    class VolumeChannelsComponent;
    class VolumeDetailComponent;
    class VolumeSkipComponent;
    class VolumeGradientOpacityComponent;

    class VolumeRender : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("volumeRender")

        static constexpr float kMissingValue = -3.0e38f;

        enum class Mode
        {
            Composite = 0,
            Maximum = 1     ///< Maximum intensity projection.
        };

        enum class OpacityFrom
        {
            Ramp = 0,               ///< A ramp over the window above `threshold`.
            TransferFunction = 1,   ///< The transfer function's own alpha.
            Function = 2            ///< setOpacityStops(); a ramp while there are none.
        };

        enum class StopSpace
        {
            Window = 0,     ///< Fractions of the value window.
            Values = 1      ///< Data values; the window becomes the stops' span.
        };

        enum class LightFrom
        {
            Headlight = 0,  ///< A light at the eye.
            Scene = 1       ///< The scene's lights, brightest first, at most eight.
        };

        VolumeRender();
        ~VolumeRender() override;

        void setVolume(std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& volume() const { return _volume; }

        /// Draws `alpha` (0-1) of the way from the volume to `next`, as between two frames of a
        /// time series: mixed in the shader from the two textures, so moving alpha uploads
        /// nothing. Null, 0, a volume sampled otherwise or one cut into bricks draws the volume alone.
        /// Two volumes read in parts (volumeDetail.h) share textureBudget and brickMemory, and with
        /// alpha 0 the bricks of `next` are read ahead: once computing() is false, setVolume(next)
        /// shows it as sharp.
        void setBlend(std::shared_ptr<const Volume3D> next, float alpha);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& blendVolume() const { return _next; }
        [[nodiscard]] float blendAlpha() const { return _alpha; }

        /// Index into presets::names().
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int index);

        /// Overrides the preset (linear, ends held; non-finite positions dropped). No stops, or
        /// setTransferFunction(), goes back to the preset.
        void setTransferStops(std::vector<TFStop> stops, StopSpace space = StopSpace::Window);
        [[nodiscard]] const std::vector<TFStop>& transferStops() const { return _stops; }
        [[nodiscard]] StopSpace transferStopSpace() const { return _stopSpace; }

        /// The transfer function in use, its window, and the volume's quantity and unit.
        /// Invalid with no volume.
        [[nodiscard]] ColorScale colorScale() const;

        [[nodiscard]] OpacityFrom opacityFrom() const { return _opacityFrom; }
        void setOpacityFrom(OpacityFrom value) { _opacityFrom = value; }

        /// Opacity (times density) independent of the colours. Data-value stops do not change the
        /// window. Stops set opacityFrom to Function; none resets it to Ramp.
        void setOpacityStops(std::vector<OpacityStop> stops, StopSpace space = StopSpace::Window);
        [[nodiscard]] const std::vector<OpacityStop>& opacityStops() const { return _opacity.stops(); }
        [[nodiscard]] StopSpace opacityStopSpace() const { return _opacitySpace; }

        /// Scales the main volume's opacity by gradient magnitude (composite mode).
        [[nodiscard]] bool gradientOpacity() const { return _gradientOpacity; }
        void setGradientOpacity(bool value) { _gradientOpacity = value; }
        /// Ramp from 0 at gradientLow to 1 at gradientHigh, as fractions of gradientMax.
        [[nodiscard]] float gradientLow() const { return _gradientLow; }
        void setGradientLow(float value);
        [[nodiscard]] float gradientHigh() const { return _gradientHigh; }
        void setGradientHigh(float value);
        /// Replaces the ramp; positions are fractions of gradientMax or absolute magnitudes
        /// (values per unit distance). No stops goes back to the ramp.
        void setGradientOpacityStops(std::vector<OpacityStop> stops, StopSpace space = StopSpace::Window);
        [[nodiscard]] const std::vector<OpacityStop>& gradientOpacityStops() const { return _gradientFunction.stops(); }
        /// 0 until gradient opacity has been drawn.
        [[nodiscard]] float gradientMax() const { return _gradientMax; }

        /// Maximum draws neither lighting nor the isosurface.
        [[nodiscard]] Mode mode() const;
        void setMode(Mode value);

        /// Gradient shading, by the light lightFrom says.
        [[nodiscard]] bool lighting() const { return _lighting; }
        void setLighting(bool value) { _lighting = value; }
        /// Of lit samples and the isosurface.
        [[nodiscard]] LightFrom lightFrom() const { return _lightFrom; }
        void setLightFrom(LightFrom value) { _lightFrom = value; }
        /// The scene's lights that light it now; 0 with the headlight.
        [[nodiscard]] int lightCount() const;
        /// With the scene's lights: those that cast shadows are dimmed by the volume on their way
        /// through it (the first four), and directional ones by the scene's geometry (two).
        [[nodiscard]] bool shadows() const { return _shadows; }
        void setShadows(bool value) { _shadows = value; }
        /// Cells along the box's longest side in the grid the light through the volume is kept in.
        [[nodiscard]] int shadowResolution() const { return _shadowResolution; }
        void setShadowResolution(int value) { _shadowResolution = std::clamp(value, 8, 192); }
        /// The volume throws a shadow on what is outside its box, as thin as the volume is
        /// clear, from the four brightest lights that cast shadows. With an engine that has no
        /// MeshInstance::setOnlyLight, only when there is one such light.
        [[nodiscard]] bool castShadows() const { return _castShadows; }
        void setCastShadows(bool value) { _castShadows = value; }
        /// New shadows or bricks are being made on a worker; the last ones are drawn meanwhile.
        [[nodiscard]] bool computing() const;
        /// Waits for the shadows being made.
        void computeNow();
        [[nodiscard]] bool castingShadow() const { return !_casters.empty(); }
        /// Shared by lit samples and the isosurface.
        [[nodiscard]] float ambient() const { return _ambient; }
        void setAmbient(float value);
        [[nodiscard]] float specular() const { return _specular; }
        void setSpecular(float value);
        [[nodiscard]] float shininess() const { return _shininess; }
        void setShininess(float value);

        /// Isosurface inside the march at data value `isovalue`; isoColor alpha is its opacity.
        [[nodiscard]] bool isosurface() const { return _isosurface; }
        void setIsosurface(bool value) { _isosurface = value; }
        [[nodiscard]] float isovalue() const { return _isovalue; }
        void setIsovalue(float value) { if (!std::isfinite(value)) return; _isovalue = value; }
        [[nodiscard]] visutwin::canvas::Color isoColor() const;
        void setIsoColor(const visutwin::canvas::Color& value);

        // Channels

        /// Channels are numbered 1..kMaxChannels; 0 is the main volume.
        static constexpr int kMaxChannels = 3;

        /// Same meaning as the volume's own settings of these names.
        struct ChannelLook
        {
            bool enabled = true;
            int transferFunction = 0;           ///< Index into presets::names().
            OpacityFrom opacityFrom = OpacityFrom::Ramp;
            float density = 4.0f;
            float threshold = 0.1f;
            bool autoWindow = true;             ///< Window follows the channel volume's range.
            float windowMin = 0.0f, windowMax = 1.0f;
            /// Isosurface of this channel at `isovalue` (its data value); isoColor alpha is opacity.
            bool isosurface = false;
            float isovalue = 0.0f;
            std::array<float, 4> isoColor{1.0f, 1.0f, 1.0f, 1.0f};
        };

        /// Drawn over the first volume's box regardless of its own; null removes it.
        /// False unless 1 <= channel <= kMaxChannels.
        bool setChannelVolume(int channel, std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] std::shared_ptr<const Volume3D> channelVolume(int channel) const;

        [[nodiscard]] ChannelLook channelLook(int channel) const;
        bool setChannelLook(int channel, const ChannelLook& look);

        /// As setTransferStops; no stops goes back to the channel's preset.
        bool setChannelTransferStops(int channel, std::vector<TFStop> stops, StopSpace space = StopSpace::Window);

        /// Channels with a volume, enabled, in composite mode.
        [[nodiscard]] int channelCount() const;

        /// 0 is the volume's own (colorScale()); invalid for a channel with no volume.
        [[nodiscard]] ColorScale channelColorScale(int channel) const;

        // Detail

        /// Scales every composited sample (over the first volume's box); null for none.
        void setDetailVolume(std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& detailVolume() const { return _detailVolume; }
        /// 0 = none, 1 = black at the detail's lowest value to twice as bright at its highest.
        [[nodiscard]] float detailStrength() const { return _detailStrength; }
        void setDetailStrength(float value) { if (!std::isfinite(value)) return; _detailStrength = std::clamp(value, 0.0f, 1.0f); }
        /// 0 = none, 1 = opacity thinned to nothing at the detail's lowest value.
        [[nodiscard]] float detailOpacity() const { return _detailOpacity; }
        void setDetailOpacity(float value) { if (!std::isfinite(value)) return; _detailOpacity = std::clamp(value, 0.0f, 1.0f); }
        /// There is a detail volume and the mode is composite.
        [[nodiscard]] bool hasDetail() const;

        /// Components of the shader in use ("isosurface+composite+shading"); empty before the first draw.
        [[nodiscard]] const std::string& shaderVariant() const { return _shaderKey; }

        /// Opacity per unit distance at the top of the value window.
        [[nodiscard]] float density() const { return _density; }
        void setDensity(float value) { if (!std::isfinite(value)) return; _density = std::max(value, 0.0f); }

        /// Normalised values below this are transparent (opacityFrom Ramp).
        [[nodiscard]] float threshold() const { return _threshold; }
        void setThreshold(float value) { if (!std::isfinite(value)) return; _threshold = std::clamp(value, 0.0f, 0.999f); }

        [[nodiscard]] float brightness() const { return _brightness; }
        void setBrightness(float value) { if (!std::isfinite(value)) return; _brightness = std::max(value, 0.0f); }

        [[nodiscard]] int steps() const { return _steps; }
        void setSteps(int value) { _steps = std::clamp(value, 8, 2048); }

        /// Composite mode only; the picture is identical either way.
        [[nodiscard]] bool emptySpaceSkipping() const { return _skipEmpty; }
        void setEmptySpaceSkipping(bool value) { _skipEmpty = value; }
        /// Fraction of cells rays skip now; 0 when skipping is off.
        [[nodiscard]] float emptySpace() const { return _emptySpace; }

        // Texture memory

        /// The texels the GPU reads, of every volume here: smaller ones hold larger volumes.
        [[nodiscard]] VolumePrecision precision() const { return _precision; }
        void setPrecision(VolumePrecision value) { _precision = value; }
        /// What the volume is drawn from: with gaps in the data, or on a device or engine without a
        /// format, the nearest that can hold it.
        [[nodiscard]] VolumePrecision precisionInUse() const { return _precisionInUse; }
        /// MiB the volume's texture may take. A larger volume is cut into bricks and only those that
        /// show are kept; when they do not fit either, a coarser volume is drawn.
        [[nodiscard]] float textureBudget() const { return _textureBudget; }
        void setTextureBudget(float value) { if (!std::isfinite(value)) return; _textureBudget = std::clamp(value, 0.01f, 1.0e6f); }
        /// MiB of main memory for bricks of a volume read in parts (volumeDetail.h), kept for when the
        /// view comes back to them.
        [[nodiscard]] float brickMemory() const { return _brickMemory; }
        void setBrickMemory(float value) { if (!std::isfinite(value)) return; _brickMemory = std::clamp(value, 0.0f, 1.0e6f); }
        /// MiB it takes now.
        [[nodiscard]] float textureMemory() const { return _textureMemory; }
        /// Bricks on the GPU; 0 when the volume is one texture.
        [[nodiscard]] int brickCount() const;
        /// Drawn from every 2^level-th sample along each axis; 0 is the volume as it is. Of a volume
        /// read in parts, the finest brick's.
        [[nodiscard]] int brickLevel() const;

        /// Fraction of `steps` used while the camera or entity moves; all steps once still.
        [[nodiscard]] float interactiveQuality() const { return _interactiveQuality; }
        void setInteractiveQuality(float value) { if (!std::isfinite(value)) return; _interactiveQuality = std::clamp(value, 0.1f, 1.0f); }
        [[nodiscard]] int stepsInUse() const { return _stepsInUse; }

        /// Follow the volume's range; when off, windowMin / windowMax hold.
        [[nodiscard]] bool autoWindow() const { return _autoWindow; }
        void setAutoWindow(bool value);
        [[nodiscard]] float windowMin() const { return _windowMin; }
        void setWindowMin(float value) { if (!std::isfinite(value)) return; _windowMin = value; _autoWindow = false; }
        [[nodiscard]] float windowMax() const { return _windowMax; }
        void setWindowMax(float value) { if (!std::isfinite(value)) return; _windowMax = value; _autoWindow = false; }
        /// The stops' span for stops at data values, else the volume's range (autoWindow) or
        /// windowMin / windowMax.
        [[nodiscard]] float effectiveWindowMin() const;
        [[nodiscard]] float effectiveWindowMax() const;

        /// Rays march only between clipMin and clipMax (fractions of the box per axis), to cut a
        /// volume open or trim boundary artefacts.
        [[nodiscard]] visutwin::canvas::Vector3 clipMin() const { return {_clipMin[0], _clipMin[1], _clipMin[2]}; }
        void setClipMin(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 clipMax() const { return {_clipMax[0], _clipMax[1], _clipMax[2]}; }
        void setClipMax(const visutwin::canvas::Vector3& value);

        [[nodiscard]] float valueMin() const { return _valueMin; }
        [[nodiscard]] float valueMax() const { return _valueMax; }

        /// 0 = the scene's first camera.
        [[nodiscard]] visutwin::canvas::EntityId camera() const { return _cameraChoice; }
        void setCamera(visutwin::canvas::EntityId id) { _cameraChoice = id; }

        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }
        /// The material of the instances this component drew.
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const;
        /// Of what throws its shadows, one for each light.
        [[nodiscard]] std::vector<const visutwin::canvas::Material*> casterMaterials() const;

        void initialize() override;
        void postUpdate(float dt) override;

    private:
        void syncTextures();
        [[nodiscard]] bool blending() const;
        /// As blending(), whatever the alpha.
        [[nodiscard]] bool blendable() const;
        void syncRange();
        void syncOccupancy();
        void syncBricks();
        void bindVolume();
        void syncLights(const visutwin::canvas::CameraComponent& camera);
        void syncLightGrid(visutwin::canvas::GraphicsDevice* device, const std::vector<GridLight>& lights,
            const std::vector<std::pair<visutwin::canvas::EntityId, GridLight>>& casting);
        void takeLightGrid(visutwin::canvas::GraphicsDevice* device);
        /// Hides the caster when `light` is null.
        void syncCasters(visutwin::canvas::GraphicsDevice* device, const std::vector<const visutwin::canvas::LightComponent*>& lights);
        /// Shadow maps as the frame being drawn has them, into the material's block.
        void writeSuns(std::span<float> block) const;
        [[nodiscard]] bool sceneLit() const;
        [[nodiscard]] VolumeVisibility ownVisibility() const;
        /// A volume that fits in a texture: this one, or a coarser one.
        [[nodiscard]] std::shared_ptr<const Volume3D> fitting(const std::shared_ptr<const Volume3D>& volume,
            visutwin::canvas::GraphicsDevice* device) const;
        void ensureDrawn();
        [[nodiscard]] std::string wantedVariant() const;
        [[nodiscard]] TransferFunction1D transferFunctionInUse() const;
        /// Whether opacity comes from the uploaded table's alpha (the opacity function's, if any).
        [[nodiscard]] bool opacityFromTable() const;
        [[nodiscard]] std::vector<float> transferTable() const;
        void releaseDepthRequest();

        struct Channel
        {
            std::shared_ptr<const Volume3D> volume;
            ChannelLook look;
            std::vector<TFStop> stops;
            StopSpace stopSpace = StopSpace::Window;
            float valueMin = 0.0f, valueMax = 0.0f;
            std::shared_ptr<VolumeTexture3D> texture;
            Vec3i textureDims{2, 2, 2};
            const Volume3D* uploaded = nullptr;
            uint64_t uploadedVersion = 0;

            [[nodiscard]] bool drawn() const { return look.enabled && volume && volume->valid(); }
            [[nodiscard]] float windowMin() const;
            [[nodiscard]] float windowMax() const;
        };
        /// Indices into _channels.
        [[nodiscard]] std::vector<int> drawnChannels() const;
        /// The fields are lit, or a drawn channel has an isosurface.
        [[nodiscard]] bool channelsShaded() const;
        visutwin::canvas::Entity* findCamera() const;
        [[nodiscard]] BrickView brickView() const;
        [[nodiscard]] const BrickedVolume::Shown* shownBricks() const;

        std::shared_ptr<const Volume3D> _volume;
        std::shared_ptr<const Volume3D> _next;
        float _alpha = 0.0f;
        // The value range of each of the two, kept while they stay.
        struct Range
        {
            const Volume3D* volume = nullptr;
            uint64_t version = 0;
            float min = 0.0f, max = 0.0f;
        };
        Range _ownRange, _nextRange;
        int _transferFunction = 0;
        std::vector<TFStop> _stops;             // sorted by position; empty: the preset
        StopSpace _stopSpace = StopSpace::Window;
        OpacityFrom _opacityFrom = OpacityFrom::Ramp;
        uint64_t _transferVersion = 1;          // moves when the preset or the stops change
        OpacityFunction1D _opacity;             // empty: none given
        StopSpace _opacitySpace = StopSpace::Window;
        float _uploadedWindow[2] = {0.0f, 0.0f};    // the window the table was made for
        bool _gradientOpacity = false;
        float _gradientLow = 0.05f, _gradientHigh = 0.3f;
        OpacityFunction1D _gradientFunction;    // empty: the ramp
        StopSpace _gradientSpace = StopSpace::Window;
        uint64_t _gradientVersion = 1;          // moves when the ramp or the stops change
        uint64_t _gradientUploaded = 0;
        float _gradientUploadedMax = -1.0f;
        float _gradientMax = 0.0f;              // of _gradientOf at _gradientOfVersion
        const Volume3D* _gradientOf = nullptr;
        uint64_t _gradientOfVersion = 0;
        std::shared_ptr<VolumeGradientOpacityComponent> _gradientComponent;
        std::shared_ptr<visutwin::canvas::Texture> _gradientTexture;
        Mode _mode = Mode::Composite;
        bool _lighting = false;
        float _ambient = 0.3f, _specular = 0.3f, _shininess = 32.0f;
        bool _isosurface = false;
        float _isovalue = 0.0f;
        float _isoColor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        std::string _shaderKey;                                 // the variant the material was made for
        std::shared_ptr<ComposedVolumeShader> _composed;
        std::vector<std::shared_ptr<VolumeShaderComponent>> _components;
        std::shared_ptr<VolumeShadingComponent> _shadingComponent;
        std::shared_ptr<VolumeSceneShadingComponent> _sceneShading;     // of the shader in use, or null
        std::shared_ptr<VolumeIsosurfaceComponent> _isoComponent;
        std::shared_ptr<VolumeChannelsComponent> _channelsComponent;   // of the shader in use, or null
        std::shared_ptr<VolumeDetailComponent> _detailComponent;
        std::shared_ptr<const Volume3D> _detailVolume;
        float _detailStrength = 1.0f, _detailOpacity = 0.5f;
        float _detailMin = 0.0f, _detailMax = 1.0f;
        std::shared_ptr<VolumeTexture3D> _detailTexture;
        Vec3i _detailDims{2, 2, 2};
        const Volume3D* _detailUploaded = nullptr;
        uint64_t _detailUploadedVersion = 0;
        std::array<Channel, kMaxChannels> _channels;
        uint64_t _channelsTransferVersion = 1;      // moves when a channel's transfer function changes
        uint64_t _channelsTransferUploaded = 0;     // what the lookup texture was made for
        std::shared_ptr<visutwin::canvas::Texture> _channelsTransferTexture;
        float _density = 4.0f;
        float _threshold = 0.1f;
        float _brightness = 1.0f;
        int _steps = 192;
        bool _autoWindow = true;
        float _windowMin = 0.0f, _windowMax = 1.0f;
        float _valueMin = 0.0f, _valueMax = 0.0f;
        float _clipMin[3] = {0.0f, 0.0f, 0.0f};
        float _clipMax[3] = {1.0f, 1.0f, 1.0f};

        // Empty-space skipping: per-volume range grids, the cell marks, and their texture.
        struct Ranges
        {
            const Volume3D* volume = nullptr;
            uint64_t version = 0;
            VolumeRangeGrid grid;
        };
        bool _skipEmpty = true;
        float _emptySpace = 0.0f;
        std::shared_ptr<VolumeSkipComponent> _skipComponent;
        std::array<Ranges, kMaxChannels + 1> _ranges;      // [0]: the volume's own
        Ranges _nextRanges;
        std::vector<float> _occupancyKey;                   // what the marks were made for
        std::vector<uint8_t> _occupancy;
        Vec3i _occupancyCells{0, 0, 0};
        std::shared_ptr<visutwin::canvas::Texture> _occupancyTexture;

        // Fewer samples while the view moves.
        float _interactiveQuality = 1.0f;
        int _stepsInUse = 192;
        std::array<float, 32> _lastView{};                  // the camera's and the entity's matrices
        bool _haveLastView = false;
        float _stillFor = 0.0f;                             // seconds since they last changed
        visutwin::canvas::EntityId _cameraChoice{};

        // Texture memory.
        VolumePrecision _precision = VolumePrecision::Full;
        VolumePrecision _uploadedPrecision = VolumePrecision::Full;
        VolumePrecision _precisionInUse = VolumePrecision::Full;
        const Volume3D* _gapsOf = nullptr;                  // the volume _gaps is of
        uint64_t _gapsOfVersion = 0;
        bool _gaps = false;
        float _textureBudget = 2048.0f;
        float _brickMemory = 1024.0f;
        float _textureMemory = 0.0f;
        std::unique_ptr<BrickedVolume> _bricks;             // null while the volume is one texture
        std::unique_ptr<StreamedBricks> _streamed;          // for a volume read in parts
        bool _drawBricks = false;                           // the shader in use reads them
        std::shared_ptr<visutwin::canvas::Texture> _atlas, _brickIndex;     // as bound
        Vec3i _drawnDims{2, 2, 2};                          // of what is bound
        Domain3D _drawnDomain{};

        // The scene's lights.
        LightFrom _lightFrom = LightFrom::Headlight;
        bool _shadows = true;
        int _shadowResolution = 64;
        bool _castShadows = false;
        bool _receiving = false;                            // the shader in use reads shadow maps
        std::array<visutwin::canvas::EntityId, 2> _suns{};  // the lights whose maps those are
        std::array<visutwin::canvas::EntityId, 4> _lamps{}; // and whose places in the shadow atlas
        struct LightInput;
        struct LightGrid;
        std::future<std::unique_ptr<LightGrid>> _lightWork; // the next one, made on a worker
        std::vector<float> _lightTexels;                    // as uploaded
        std::shared_ptr<visutwin::canvas::Texture> _lightsTexture;
        std::vector<float> _absorptionKey, _lightGridKey;                   // what each was made for
        ExtinctionGrid _absorption;
        std::shared_ptr<visutwin::canvas::Texture> _lightTexture;
        /// The far faces of the box as one light sees them, as opaque as the volume before them.
        struct Caster
        {
            visutwin::canvas::EntityId light;
            std::shared_ptr<visutwin::canvas::StandardMaterial> material;
            std::shared_ptr<visutwin::canvas::Texture> texture;
        };
        std::vector<Caster> _casters;
        std::vector<std::pair<visutwin::canvas::EntityId, BoxShadow>> _thrown;      // what they are made from
        bool _thrownAnew = false;
        std::unique_ptr<visutwin::canvas::Camera> _nobody;  // the only camera that sees the casters
        bool _warnedCaster = false;

        std::shared_ptr<VolumeRenderMaterial> _material;
        std::shared_ptr<visutwin::canvas::Mesh> _quad;
        std::shared_ptr<VolumeTexture3D> _volumeTexture;
        std::shared_ptr<visutwin::canvas::Texture> _transferTexture;
        const Volume3D* _uploadedVolume = nullptr;
        std::shared_ptr<VolumeTexture3D> _nextTexture;
        const Volume3D* _uploadedNext = nullptr;
        uint64_t _uploadedNextVersion = 0;
        uint64_t _uploadedVersion = 0;
        uint64_t _uploadedTransfer = 0;
        visutwin::canvas::EntityId _depthCamera{};   // the camera holding our depth-map request
        bool _drawn = false;
        bool _ownsRenderComponent = false;
    };
}
