// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A probe component ("probe"): reads a scalar volume or a vector field (the one given last) at a
// point, or along a line with the least, largest and mean of what it finds, and marks where it
// reads with a ball (and a rod along the line). Sampled again only when the data or the probe change.
//
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "parkable.h"

#include "../algorithms/probe.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace visutwin::canvas
{
    class Material;
    class Mesh;
    class StandardMaterial;
}

namespace vis
{
    class Probe : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("probe")

        enum class Shape { Point, Line };

        Probe();
        ~Probe() override;

        /// Replaces the vector field. Null (with no field) reads nothing. Call Volume3D::touch() after in-place edits.
        void setVolume(std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& volume() const { return _volume; }
        /// Replaces the volume: the value read is the vector's length.
        void setField(std::shared_ptr<const VectorField3D> field);
        [[nodiscard]] const std::shared_ptr<const VectorField3D>& field() const { return _field; }

        [[nodiscard]] Shape shape() const { return _shape; }
        void setShape(const Shape value) { _shape = value; }
        /// The point, or the line's start, as fractions (0 to 1) of the data's box.
        [[nodiscard]] visutwin::canvas::Vector3 position() const { return {_position[0], _position[1], _position[2]}; }
        void setPosition(const visutwin::canvas::Vector3& value);
        /// The line's end, as fractions of the box.
        [[nodiscard]] visutwin::canvas::Vector3 end() const { return {_end[0], _end[1], _end[2]}; }
        void setEnd(const visutwin::canvas::Vector3& value);
        /// Samples along the line, its ends included.
        [[nodiscard]] int samples() const { return _samples; }
        void setSamples(const int value) { _samples = std::clamp(value, 2, 4096); }

        [[nodiscard]] bool showMarker() const { return _showMarker; }
        void setShowMarker(const bool value) { _showMarker = value; }
        /// The marker's colour (sRGB); an alpha below 1 blends.
        [[nodiscard]] visutwin::canvas::Color color() const { return _color; }
        void setColor(const visutwin::canvas::Color& value) { _color = value; }
        /// The ball's radius, as a fraction of the box's longest side.
        [[nodiscard]] float size() const { return _size; }
        void setSize(const float value) { if (!std::isfinite(value)) return; _size = std::clamp(value, 1.0e-4f, 0.25f); }

        /// Whether `position` has a value: inside the box, not on a missing sample, a number.
        [[nodiscard]] bool valid() const { return _at.valid; }
        /// At `position`: the scalar, or the vector's length; 0 when not valid.
        [[nodiscard]] float value() const { return _at.value; }
        /// At `position`, of a vector field; zero for a volume.
        [[nodiscard]] visutwin::canvas::Vector3 vector() const { return {_at.vector[0], _at.vector[1], _at.vector[2]}; }
        /// `position` in the data's coordinates.
        [[nodiscard]] visutwin::canvas::Vector3 worldPosition() const { return {_at.position[0], _at.position[1], _at.position[2]}; }

        /// Along the line (for a point: that one sample).
        [[nodiscard]] const ProbeProfile& profile() const { return _profile; }
        [[nodiscard]] float valueMin() const { return _profile.min; }
        [[nodiscard]] float valueMax() const { return _profile.max; }
        [[nodiscard]] float mean() const { return _profile.mean; }
        [[nodiscard]] float length() const { return _profile.length; }
        [[nodiscard]] int validCount() const { return static_cast<int>(_profile.validCount); }

        [[nodiscard]] uint64_t computeCount() const { return _computeCount; }
        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const;

        void refresh();
        void initialize() override;
        void update(float dt) override;

    private:
        void compute();

        std::shared_ptr<const Volume3D> _volume;
        std::shared_ptr<const VectorField3D> _field;
        Shape _shape = Shape::Point;
        Vec3f _position{0.5f, 0.5f, 0.5f};
        Vec3f _end{1.0f, 0.5f, 0.5f};
        int _samples = 64;
        bool _showMarker = true;
        visutwin::canvas::Color _color{1.0f, 0.85f, 0.2f, 1.0f};
        float _size = 0.015f;

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;

        struct Key
        {
            const void* data = nullptr;
            uint64_t version = 0;
            bool vectors = false;
            Shape shape = Shape::Point;
            Vec3f position{}, end{};
            int samples = 0;
            bool showMarker = true;
            float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f, size = 0.0f;
            bool operator==(const Key&) const = default;
        };
        Key _computed;
        bool _hasComputed = false;

        ProbeSample _at;
        ProbeProfile _profile;
        uint64_t _computeCount = 0;
        bool _ownsRenderComponent = false;
    };
}
