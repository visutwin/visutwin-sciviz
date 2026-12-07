// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Isosurface of a Volume3D as an entity script ("isosurface" in the property table). Extracted on
// the CPU in the volume's coordinates and re-extracted in update() only when an input that shapes
// it changes; material properties change only the material.
//
#pragma once

#include <cstdint>
#include <memory>

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "parkable.h"

#include "../volume.h"

namespace visutwin::canvas
{
    class Material;
    class Mesh;
    class StandardMaterial;
}

namespace vis
{
    class Isosurface : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("isosurface")

        enum class Algorithm
        {
            MarchingCubes = 0,
            FlyingEdges = 1
        };

        Isosurface();
        ~Isosurface() override;

        /// The volume the surface is extracted from; null draws nothing. Changing the volume's
        /// data in place must be followed by Volume3D::touch() for the surface to follow.
        void setVolume(std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& volume() const { return _volume; }

        [[nodiscard]] float isovalue() const { return _isovalue; }
        void setIsovalue(float value);

        [[nodiscard]] Algorithm algorithm() const { return _algorithm; }
        void setAlgorithm(Algorithm value);

        /// Face toward higher values instead of lower (flips normals and winding together);
        /// e.g. for a distance field.
        [[nodiscard]] bool flipNormals() const { return _flipNormals; }
        void setFlipNormals(bool value);

        /// Kept sub-box of the volume, as 0..1 fractions per axis; triangles outside are dropped.
        [[nodiscard]] visutwin::canvas::Vector3 clipMin() const { return {_clipMin[0], _clipMin[1], _clipMin[2]}; }
        void setClipMin(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 clipMax() const { return {_clipMax[0], _clipMax[1], _clipMax[2]}; }
        void setClipMax(const visutwin::canvas::Vector3& value);

        /// Keep only this many largest-area connected pieces; 0 keeps all.
        [[nodiscard]] int largestRegions() const { return _largestRegions; }
        void setLargestRegions(int value);

        /// Taubin (non-shrinking) smoothing passes; 0 for none.
        [[nodiscard]] int smoothing() const { return _smoothing; }
        void setSmoothing(int value);

        /// Fraction of triangles removed by decimation, 0 to 0.99.
        [[nodiscard]] float reduction() const { return _reduction; }
        void setReduction(float value);

        /// Authored sRGB, like a standard material's diffuse.
        [[nodiscard]] visutwin::canvas::Color color() const;
        void setColor(const visutwin::canvas::Color& value);

        [[nodiscard]] float opacity() const;
        void setOpacity(float value);

        [[nodiscard]] float gloss() const;
        void setGloss(float value);

        [[nodiscard]] float metalness() const;
        void setMetalness(float value);

        /// Draw and light both faces; off culls back faces.
        [[nodiscard]] bool twoSided() const;
        void setTwoSided(bool value);

        [[nodiscard]] int vertexCount() const { return _vertexCount; }
        [[nodiscard]] int triangleCount() const { return _triangleCount; }
        /// The volume's value range (0, 0 without one).
        [[nodiscard]] float valueMin() const { return _valueMin; }
        [[nodiscard]] float valueMax() const { return _valueMax; }
        [[nodiscard]] uint64_t extractionCount() const { return _extractionCount; }

        /// True if this script added the render component (and removes it on removal).
        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }
        /// The material of the instances this component drew.
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const;

        /// Re-extracts now if needed; update() already calls it every frame.
        void refresh();

        void initialize() override;
        void update(float dt) override;

    private:
        void extract();
        void show(std::shared_ptr<visutwin::canvas::Mesh> mesh);
        void clear();
        void updateValueRange();

        std::shared_ptr<const Volume3D> _volume;
        float _isovalue = 0.5f;
        Algorithm _algorithm = Algorithm::FlyingEdges;
        bool _flipNormals = false;
        Vec3f _clipMin{0.0f, 0.0f, 0.0f};
        Vec3f _clipMax{1.0f, 1.0f, 1.0f};
        int _largestRegions = 0;
        int _smoothing = 0;
        float _reduction = 0.0f;

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;

        // Inputs of the surface on show; any change re-extracts.
        struct Key
        {
            const Volume3D* volume = nullptr;
            uint64_t version = 0;
            float isovalue = 0.0f;
            Algorithm algorithm = Algorithm::FlyingEdges;
            bool flipNormals = false;
            Vec3f clipMin{};
            Vec3f clipMax{};
            int largestRegions = 0;
            int smoothing = 0;
            float reduction = 0.0f;
            bool operator==(const Key&) const = default;
        };
        Key _extracted;
        bool _hasExtracted = false;

        const Volume3D* _rangeVolume = nullptr;
        uint64_t _rangeVersion = 0;

        int _vertexCount = 0;
        int _triangleCount = 0;
        float _valueMin = 0.0f;
        float _valueMax = 0.0f;
        uint64_t _extractionCount = 0;
        bool _ownsRenderComponent = false;
    };
}
