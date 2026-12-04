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
// (added when the entity has none) with a full-screen quad and a Slang raymarch shader, as the engine's
// volume-texture example does. Rays stop at the scene's depth, so what is drawn in front of the
// volume (an isosurface in it, say) hides what is behind. Registered with the engine's property table
// as "volumeRender" (vis::registerVizTypes).
//
//   value -> s = (value - windowMin) / (windowMax - windowMin), clamped to [0, 1]
//   colour  = transferFunction(s) * brightness
//   opacity = density * max(0, s - threshold) / (1 - threshold), per unit of distance
//             (opacityFrom ramp), or density * transferFunction(s).alpha (opacityFrom
//             transferFunction), or density * an opacity function of its own (setOpacityStops,
//             opacityFrom function), which leaves the colours whatever they are: a preset's
//             colours with an opacity drawn by hand
//
// Gradient opacity (gradientOpacity) then scales a sample's opacity by a function of how steep
// the field is there: nothing where it is even, all of it where it changes fast, so the insides
// of things go clear and the boundaries between them stay. The function is a ramp between
// gradientLow and gradientHigh (fractions of the volume's largest gradient, gradientMax), or
// stops given by hand (setGradientOpacityStops).
//
// The window is the volume's value range unless autoWindow is off. The transfer function is a
// preset, or stops given by hand (setTransferStops): across the window, or at data values, in
// which case the window is the stops' own span and the colours stay on their values whatever
// volume is shown.
//
// What a ray does with its samples is the mode: composite (the above, front to back) or maximum
// (the largest value it meets, through the transfer function). Composited samples can be lit by
// the field's gradient (lighting: a headlight, from where the eye is), and an isosurface can be
// drawn inside the march (isosurface, isovalue, isoColor), so a surface and the haze around it
// come from one pass and hide each other correctly. The shader is put together for what is asked
// for (rendering/volumeShaderComposer.h), and made over when that changes.
//
// Further volumes can be mixed into the same march (channels): up to kMaxChannels more fields over
// the volume's box (the cloud, the rain and the wind of one storm), each with samples of its own
// count, a transfer function, window and opacity of its own. Where several put something, their
// opacities add and the colour is theirs weighted by opacity. Lit, each field is shaded by its own
// gradient before the mixing, and each channel can draw an isosurface of its own in the march.
// The first volume stays what the missing mask is taken from; the maximum mode draws it alone.
//
// A detail volume (setDetailVolume) scales every composited sample: a second volume over the same
// box whose value brightens or darkens the colour and thins the opacity. Given a line integral
// convolution of a vector field (algorithms/lic3d.h) over a volume of the field's speed, the
// result is streaks along the flow in the speed's colours.
//
// Two things make it faster without the caller doing anything else. Empty space is skipped
// (emptySpaceSkipping, on as it comes): the box is cut into coarse cells, and a ray passes over the
// cells where nothing would show under the look in use, the picture staying what marching every
// sample gives (rendering/volumeOccupancy.h). And while the view moves (the camera or the entity)
// a ray can take fewer samples (interactiveQuality, a fraction of steps; 1, as it comes, leaves
// them alone), going back to all of them once it has stood still for a moment.
//
// Missing samples (Volume3D::missing) are transparent: a ray skips every sample that touches
// one, so the volume ends half a voxel short of a gap, as an isosurface does. They are uploaded
// as a value far below any real one (kMissingValue) for the shader to tell; data really below
// -1e30 would be taken for missing.
//
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/math/color.h"
#include "core/math/vector3.h"

#include "framework/entityId.h"
#include "framework/script/script.h"

#include "../data/colorScale.h"
#include "../data/transferFunction.h"
#include "../rendering/volumeOccupancy.h"
#include "../volume.h"

namespace visutwin::canvas
{
    class Mesh;
    class Texture;
}

namespace vis
{
    struct VolumeTexture3D;
    struct ComposedVolumeShader;
    class VolumeRenderMaterial;
    class VolumeShaderComponent;
    class VolumeShadingComponent;
    class VolumeIsosurfaceComponent;
    class VolumeChannelsComponent;
    class VolumeDetailComponent;
    class VolumeSkipComponent;
    class VolumeGradientOpacityComponent;

    class VolumeRender : public visutwin::canvas::Script
    {
    public:
        SCRIPT_NAME("volumeRender")

        /// What a missing sample is uploaded as.
        static constexpr float kMissingValue = -3.0e38f;

        enum class Mode
        {
            Composite = 0,  ///< Samples composited front to back (direct volume rendering).
            Maximum = 1     ///< The largest value along the ray (maximum intensity projection).
        };

        enum class OpacityFrom
        {
            Ramp = 0,               ///< A ramp over the window above `threshold`.
            TransferFunction = 1,   ///< The transfer function's own alpha.
            Function = 2            ///< The opacity stops (setOpacityStops); a ramp while there are none.
        };

        enum class StopSpace
        {
            Window = 0,     ///< Positions are fractions (0 to 1) of the value window.
            Values = 1      ///< Positions are data values; the window is the stops' span.
        };

        VolumeRender();
        ~VolumeRender() override;

        void setVolume(std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& volume() const { return _volume; }

        /// The transfer function: an index into presets::names() (viridis, plasma, ...).
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int index);

        /// A transfer function given by hand, used in place of the preset: colour (and alpha, for
        /// opacityFrom TransferFunction) at each position, linear between them, the first and
        /// last held beyond. Positions that are not finite are dropped; no stops, or choosing a
        /// preset (setTransferFunction), goes back to the preset.
        void setTransferStops(std::vector<TFStop> stops, StopSpace space = StopSpace::Window);
        [[nodiscard]] const std::vector<TFStop>& transferStops() const { return _stops; }
        [[nodiscard]] StopSpace transferStopSpace() const { return _stopSpace; }

        /// What the colours mean now: the transfer function in use (the stops given by hand, or
        /// the preset), the window it spans, and the volume's quantity and unit. Not valid with
        /// no volume.
        [[nodiscard]] ColorScale colorScale() const;

        /// Where a sample's opacity comes from.
        [[nodiscard]] OpacityFrom opacityFrom() const { return _opacityFrom; }
        void setOpacityFrom(OpacityFrom value) { _opacityFrom = value; }

        /// An opacity function of its own, apart from the colours: the opacity (0 to 1, times
        /// the density) at each position, linear between, the first and last held beyond.
        /// Positions are fractions of the value window, or data values (which, unlike colour
        /// stops at data values, leave the window as it is). Giving stops sets opacityFrom to
        /// Function; giving none takes it back to Ramp.
        void setOpacityStops(std::vector<OpacityStop> stops, StopSpace space = StopSpace::Window);
        [[nodiscard]] const std::vector<OpacityStop>& opacityStops() const { return _opacity.stops(); }
        [[nodiscard]] StopSpace opacityStopSpace() const { return _opacitySpace; }

        /// A sample's opacity scaled by how steep the field is there (composite mode; the
        /// volume's own samples, not the channels').
        [[nodiscard]] bool gradientOpacity() const { return _gradientOpacity; }
        void setGradientOpacity(bool value) { _gradientOpacity = value; }
        /// The ramp it is scaled by: nothing up to gradientLow, all of it from gradientHigh, as
        /// fractions (0 to 1) of gradientMax.
        [[nodiscard]] float gradientLow() const { return _gradientLow; }
        void setGradientLow(float value);
        [[nodiscard]] float gradientHigh() const { return _gradientHigh; }
        void setGradientHigh(float value);
        /// A function given by hand in place of the ramp: the factor (0 to 1) at each gradient
        /// magnitude, as fractions of gradientMax or as magnitudes themselves (the volume's
        /// values for each unit of distance in the entity's space; the last stop is then where
        /// the function ends). No stops goes back to the ramp.
        void setGradientOpacityStops(std::vector<OpacityStop> stops, StopSpace space = StopSpace::Window);
        [[nodiscard]] const std::vector<OpacityStop>& gradientOpacityStops() const { return _gradientFunction.stops(); }
        /// The volume's largest gradient magnitude; 0 until gradient opacity has been drawn.
        [[nodiscard]] float gradientMax() const { return _gradientMax; }

        /// What a ray does with its samples. Maximum draws neither lighting nor the isosurface.
        [[nodiscard]] Mode mode() const;
        void setMode(Mode value);

        /// Composited samples shaded by the field's gradient, lit from where the eye is.
        [[nodiscard]] bool lighting() const { return _lighting; }
        void setLighting(bool value) { _lighting = value; }
        /// The light's numbers, for lit samples and the isosurface alike: the part of a colour
        /// that shows whatever a surface faces, the highlight's strength, and how tight it is.
        [[nodiscard]] float ambient() const { return _ambient; }
        void setAmbient(float value);
        [[nodiscard]] float specular() const { return _specular; }
        void setSpecular(float value);
        [[nodiscard]] float shininess() const { return _shininess; }
        void setShininess(float value);

        /// An isosurface drawn inside the march, where the volume crosses `isovalue` (a data
        /// value), in isoColor (its alpha the surface's opacity), shaded as lit samples are.
        [[nodiscard]] bool isosurface() const { return _isosurface; }
        void setIsosurface(bool value) { _isosurface = value; }
        [[nodiscard]] float isovalue() const { return _isovalue; }
        void setIsovalue(float value) { _isovalue = value; }
        [[nodiscard]] visutwin::canvas::Color isoColor() const;
        void setIsoColor(const visutwin::canvas::Color& value);

        // ── Channels ───────────────────────────────────────────────────

        /// How many further volumes can be mixed in; they are numbered 1 to kMaxChannels (0 is
        /// the volume itself, where a channel is asked for by number).
        static constexpr int kMaxChannels = 3;

        /// How a channel is drawn: as the volume's own settings of the same names.
        struct ChannelLook
        {
            bool enabled = true;
            int transferFunction = 0;           ///< An index into presets::names().
            OpacityFrom opacityFrom = OpacityFrom::Ramp;
            float density = 4.0f;
            float threshold = 0.1f;
            bool autoWindow = true;             ///< The window follows the channel volume's range.
            float windowMin = 0.0f, windowMax = 1.0f;
            /// An isosurface of the channel's own, drawn inside the march where its volume
            /// crosses `isovalue` (a data value of that volume), in isoColor (its alpha the
            /// surface's opacity), shaded by the channel's gradient.
            bool isosurface = false;
            float isovalue = 0.0f;
            std::array<float, 4> isoColor{1.0f, 1.0f, 1.0f, 1.0f};
        };

        /// A further volume mixed into the march, over the first volume's box whatever its own
        /// says; null takes the channel away. False for a channel that is not 1 to kMaxChannels.
        bool setChannelVolume(int channel, std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] std::shared_ptr<const Volume3D> channelVolume(int channel) const;

        [[nodiscard]] ChannelLook channelLook(int channel) const;
        bool setChannelLook(int channel, const ChannelLook& look);

        /// A channel's transfer function given by hand, as setTransferStops; no stops goes back
        /// to its preset.
        bool setChannelTransferStops(int channel, std::vector<TFStop> stops, StopSpace space = StopSpace::Window);

        /// How many channels are mixed in now: those with a volume, enabled, in composite mode.
        [[nodiscard]] int channelCount() const;

        /// What a channel's colours mean (0: the volume's own, colorScale()). Not valid for a
        /// channel with no volume.
        [[nodiscard]] ColorScale channelColorScale(int channel) const;

        // ── Detail ─────────────────────────────────────────────────────

        /// A volume over the first volume's box (whatever its own says) that every composited
        /// sample is scaled by, across the detail's own value range; null for none.
        void setDetailVolume(std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& detailVolume() const { return _detailVolume; }
        /// How far the detail scales a sample's colour: 0 not at all, 1 from black at the
        /// detail's lowest value to twice as bright at its highest.
        [[nodiscard]] float detailStrength() const { return _detailStrength; }
        void setDetailStrength(float value) { _detailStrength = std::clamp(value, 0.0f, 1.0f); }
        /// How far it thins a sample's opacity: 0 not at all, 1 to nothing at its lowest value.
        [[nodiscard]] float detailOpacity() const { return _detailOpacity; }
        void setDetailOpacity(float value) { _detailOpacity = std::clamp(value, 0.0f, 1.0f); }
        /// Whether a detail volume is drawn now (there is one, in composite mode).
        [[nodiscard]] bool hasDetail() const;

        /// The components the shader in use is composed of ("isosurface+composite+shading");
        /// empty before the first draw.
        [[nodiscard]] const std::string& shaderVariant() const { return _shaderKey; }

        /// Opacity per unit of distance at the top of the value window.
        [[nodiscard]] float density() const { return _density; }
        void setDensity(float value) { _density = std::max(value, 0.0f); }

        /// Normalised values below this are transparent (opacityFrom Ramp).
        [[nodiscard]] float threshold() const { return _threshold; }
        void setThreshold(float value) { _threshold = std::clamp(value, 0.0f, 0.999f); }

        [[nodiscard]] float brightness() const { return _brightness; }
        void setBrightness(float value) { _brightness = std::max(value, 0.0f); }

        /// Samples along each ray's path through the box.
        [[nodiscard]] int steps() const { return _steps; }
        void setSteps(int value) { _steps = std::clamp(value, 8, 2048); }

        /// Rays pass over the parts of the box where nothing would show (composite mode; the
        /// maximum mode has to look at every sample). The picture is the same either way.
        [[nodiscard]] bool emptySpaceSkipping() const { return _skipEmpty; }
        void setEmptySpaceSkipping(bool value) { _skipEmpty = value; }
        /// The part of the box (0 to 1, by cells) rays pass over now; 0 when skipping is off.
        [[nodiscard]] float emptySpace() const { return _emptySpace; }

        /// The fraction of `steps` a ray takes while the view moves: 1 for all of them always,
        /// 0.5 for half while the camera or the entity moves and all once they stand still.
        [[nodiscard]] float interactiveQuality() const { return _interactiveQuality; }
        void setInteractiveQuality(float value) { _interactiveQuality = std::clamp(value, 0.1f, 1.0f); }
        /// The samples a ray takes this frame.
        [[nodiscard]] int stepsInUse() const { return _stepsInUse; }

        /// The value window follows the volume's range; off, windowMin / windowMax hold.
        [[nodiscard]] bool autoWindow() const { return _autoWindow; }
        void setAutoWindow(bool value);
        [[nodiscard]] float windowMin() const { return _windowMin; }
        void setWindowMin(float value) { _windowMin = value; _autoWindow = false; }
        [[nodiscard]] float windowMax() const { return _windowMax; }
        void setWindowMax(float value) { _windowMax = value; _autoWindow = false; }
        /// The window in use: the stops' span for stops at data values, else the volume's range
        /// (autoWindow) or windowMin / windowMax.
        [[nodiscard]] float effectiveWindowMin() const;
        [[nodiscard]] float effectiveWindowMax() const;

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
        void syncOccupancy();
        void ensureDrawn();
        [[nodiscard]] std::string wantedVariant() const;
        [[nodiscard]] TransferFunction1D transferFunctionInUse() const;
        /// Whether opacity is read from the lookup table's alpha, and that table as uploaded:
        /// the transfer function's colours, its alpha the opacity function's when one is in use.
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
            const Volume3D* uploaded = nullptr;
            uint64_t uploadedVersion = 0;

            [[nodiscard]] bool drawn() const { return look.enabled && volume && volume->valid(); }
            [[nodiscard]] float windowMin() const;
            [[nodiscard]] float windowMax() const;
        };
        /// The channels drawn now, by their index in _channels.
        [[nodiscard]] std::vector<int> drawnChannels() const;
        /// Whether the channels' part of the shader shades: the fields are lit, or a drawn
        /// channel has an isosurface.
        [[nodiscard]] bool channelsShaded() const;
        visutwin::canvas::Entity* findCamera() const;

        std::shared_ptr<const Volume3D> _volume;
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
        std::shared_ptr<VolumeIsosurfaceComponent> _isoComponent;
        std::shared_ptr<VolumeChannelsComponent> _channelsComponent;   // of the shader in use, or null
        std::shared_ptr<VolumeDetailComponent> _detailComponent;
        std::shared_ptr<const Volume3D> _detailVolume;
        float _detailStrength = 1.0f, _detailOpacity = 0.5f;
        float _detailMin = 0.0f, _detailMax = 1.0f;
        std::shared_ptr<VolumeTexture3D> _detailTexture;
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

        // Empty-space skipping: each drawn volume's range grid (kept while the volume is the
        // same), the cells marked from them, and the texture the shader reads.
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

        std::shared_ptr<VolumeRenderMaterial> _material;
        std::shared_ptr<visutwin::canvas::Mesh> _quad;
        std::shared_ptr<VolumeTexture3D> _volumeTexture;
        std::shared_ptr<visutwin::canvas::Texture> _transferTexture;
        const Volume3D* _uploadedVolume = nullptr;
        uint64_t _uploadedVersion = 0;
        uint64_t _uploadedTransfer = 0;
        visutwin::canvas::EntityId _depthCamera{};   // the camera holding our depth-map request
        bool _drawn = false;
        bool _ownsRenderComponent = false;
    };
}
