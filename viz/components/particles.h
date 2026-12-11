// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Particles carried by a vector field ("particles"): emitted at a steady rate in a seed box (or
// at given points), advected by RK4 each update through whatever field is set then, so a field
// replaced step by step (a time series, an in-situ run) carries them through time. They live for
// a random span, then respawn at their seed or die, as `boundary` says. Drawn as instanced
// spheres coloured by speed, shrinking away at the end of their life.
//
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "coloredMesh.h"
#include "parkable.h"

#include "../algorithms/particleSystem3d.h"
#include "../data/colorScale.h"
#include "../types/vectorField3d.h"

namespace visutwin::canvas
{
    class Material;
    class Mesh;
    class StandardMaterial;
}

namespace vis
{
    class Particles : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("particles")

        enum class ColorBy
        {
            Speed = 0,
            Solid = 1,
        };

        enum class Boundary
        {
            Respawn = 0,   ///< Back to their seed, with a new life.
            Kill = 1,
        };

        Particles();
        ~Particles() override;

        /// The field the particles move through; replace it each step for an unsteady flow.
        /// Changing its values in place must be followed by VectorField3D::touch().
        void setField(std::shared_ptr<const VectorField3D> field) { _field = std::move(field); }
        [[nodiscard]] const std::shared_ptr<const VectorField3D>& field() const { return _field; }

        [[nodiscard]] bool playing() const { return _playing; }
        void setPlaying(const bool value) { _playing = value; }
        /// Field time units per second of the frame loop.
        [[nodiscard]] float timeScale() const { return _timeScale; }
        void setTimeScale(float value);

        /// Particles emitted per field time unit.
        [[nodiscard]] float emitRate() const { return _emitRate; }
        void setEmitRate(float value);
        /// A particle lives between these, in field time units.
        [[nodiscard]] float lifetimeMin() const { return _lifetimeMin; }
        void setLifetimeMin(float value);
        [[nodiscard]] float lifetimeMax() const { return _lifetimeMax; }
        void setLifetimeMax(float value);
        [[nodiscard]] int maxParticles() const { return _maxParticles; }
        void setMaxParticles(int value);
        [[nodiscard]] Boundary boundary() const { return _boundary; }
        void setBoundary(Boundary value) { _boundary = value; }

        /// Seed points in the field's coordinates, replacing the seed box; empty restores the box.
        void setSeeds(std::vector<Vec3f> seeds);
        [[nodiscard]] const std::vector<Vec3f>& seeds() const { return _seeds; }
        /// The seed box, as fractions (0 to 1) of the field's box.
        [[nodiscard]] visutwin::canvas::Vector3 seedMin() const;
        void setSeedMin(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 seedMax() const;
        void setSeedMax(const visutwin::canvas::Vector3& value);

        /// A fraction of the field's longest side.
        [[nodiscard]] float radius() const { return _radius; }
        void setRadius(float value);
        [[nodiscard]] ColorBy colorBy() const { return _colorBy; }
        void setColorBy(ColorBy value) { _colorBy = value; }
        /// Index into presets::names().
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int value);
        /// sRGB.
        [[nodiscard]] visutwin::canvas::Color color() const { return _color; }
        void setColor(const visutwin::canvas::Color& value) { _color = value; }
        /// The speed window is the field's range; off, speedMin and speedMax hold.
        [[nodiscard]] bool autoRange() const { return _autoRange; }
        void setAutoRange(const bool value) { _autoRange = value; }
        [[nodiscard]] float speedMin() const { return _speedMin; }
        void setSpeedMin(float value);
        [[nodiscard]] float speedMax() const { return _speedMax; }
        void setSpeedMax(float value);

        /// What the colours mean, for a legend; not valid when solid or without a field.
        [[nodiscard]] ColorScale colorScale() const;

        [[nodiscard]] int particleCount() const { return static_cast<int>(_system.aliveCount()); }
        [[nodiscard]] int emittedCount() const { return static_cast<int>(_system.stats().totalEmitted); }
        /// Field time advanced since the last reset.
        [[nodiscard]] float time() const { return _time; }

        /// Removes every particle; emission starts again.
        void reset();
        /// Advances by `fieldTime` (not scaled, whether playing or not) and redraws: for stepping
        /// by hand. 0 does nothing.
        void step(float fieldTime);

        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const;

        void initialize() override;
        void update(float dt) override;

    private:
        void configure();
        void draw();

        std::shared_ptr<const VectorField3D> _field;
        bool _playing = true;
        float _timeScale = 1.0f;
        float _emitRate = 400.0f;
        float _lifetimeMin = 2.0f;
        float _lifetimeMax = 6.0f;
        int _maxParticles = 20000;
        Boundary _boundary = Boundary::Respawn;
        std::vector<Vec3f> _seeds;
        Vec3f _seedMin{0.0f, 0.0f, 0.0f};
        Vec3f _seedMax{1.0f, 1.0f, 1.0f};
        float _radius = 0.004f;
        ColorBy _colorBy = ColorBy::Speed;
        int _transferFunction = 0;
        visutwin::canvas::Color _color{0.95f, 0.85f, 0.4f, 1.0f};
        bool _autoRange = true;
        float _speedMin = 0.0f;
        float _speedMax = 1.0f;

        ParticleSystem3D _system;
        float _time = 0.0f;
        // The field whose speed range is known.
        const VectorField3D* _rangeOf = nullptr;
        uint64_t _rangeVersion = 0;

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;
        std::shared_ptr<visutwin::canvas::Mesh> _sphere;
        detail_components::InstanceBuffers _instanceBuffers;
        bool _ownsRenderComponent = false;
    };
}
