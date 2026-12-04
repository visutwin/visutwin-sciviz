// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The isosurface of a scalar volume, as a component of an entity: give it a Volume3D and an
// isovalue, and the entity draws the surface where the volume crosses that value.
//
// It is a script on the entity's script component (as the engine's cameraControls is), and it
// draws through the entity's render component, which it fills with the surface's mesh and
// adds when the entity has none. Registered with the engine's property table under the type name
// "isosurface" (vis::registerVizTypes), so its properties are reached like any engine
// component's: "isosurface.isovalue" from C++ by name, from the C API, from Julia, in an
// inspector.
//
// The surface is extracted on the CPU (marching cubes or flying edges), in the volume's own
// coordinates, which the entity's transform then places. It is re-extracted in the script's
// update, and only when something that shapes it changed: another volume, a new version of
// the volume (Volume3D::touch), the isovalue, the algorithm, the normal orientation, the clip or what is done to the surface
// after it (the pieces kept, smoothing, decimation). The
// material properties change the material alone.
//
#pragma once

#include <cstdint>
#include <memory>

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "../volume.h"

namespace visutwin::canvas
{
    class Mesh;
    class StandardMaterial;
}

namespace vis
{
    class Isosurface : public visutwin::canvas::Script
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

        // ── What it extracts from ──────────────────────────────────────

        /// The volume the surface is extracted from; null draws nothing. Changing the volume's
        /// data in place must be followed by Volume3D::touch() for the surface to follow.
        void setVolume(std::shared_ptr<const Volume3D> volume);
        [[nodiscard]] const std::shared_ptr<const Volume3D>& volume() const { return _volume; }

        [[nodiscard]] float isovalue() const { return _isovalue; }
        void setIsovalue(float value);

        [[nodiscard]] Algorithm algorithm() const { return _algorithm; }
        void setAlgorithm(Algorithm value);

        /// The surface faces toward higher values instead of lower ones: its normals and its
        /// triangles' front, together. By default it faces out of where the field is high, as a
        /// density's surface faces out of the dense region; a field that grows away from the
        /// surface's inside (a distance) wants it flipped.
        [[nodiscard]] bool flipNormals() const { return _flipNormals; }
        void setFlipNormals(bool value);

        /// The part of the volume's box the surface is kept in, as fractions (0 to 1) of it on
        /// each axis: triangles outside are dropped. Trims slices that hold artefacts (a weather
        /// model's boundary zone) or cuts the surface open; the same as volumeRender's clip.
        [[nodiscard]] visutwin::canvas::Vector3 clipMin() const { return {_clipMin[0], _clipMin[1], _clipMin[2]}; }
        void setClipMin(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 clipMax() const { return {_clipMax[0], _clipMax[1], _clipMax[2]}; }
        void setClipMax(const visutwin::canvas::Vector3& value);

        // ── What is done to the surface ────────────────────────────────

        /// Keeps this many of the surface's connected pieces, the largest by area; 0 keeps them
        /// all. 1 takes the specks of a noisy field off its one real surface.
        [[nodiscard]] int largestRegions() const { return _largestRegions; }
        void setLargestRegions(int value);

        /// Smoothing passes over the surface (Taubin's, which does not shrink it); 0 for none.
        /// Takes out the steps the grid leaves in it.
        [[nodiscard]] int smoothing() const { return _smoothing; }
        void setSmoothing(int value);

        /// The share of the triangles taken away by decimation, 0 (none) to 0.99: the surface
        /// keeps its shape with fewer of them, for drawing a large one faster.
        [[nodiscard]] float reduction() const { return _reduction; }
        void setReduction(float value);

        // ── How it looks ───────────────────────────────────────────────

        /// The surface colour, authored sRGB like a standard material's diffuse.
        [[nodiscard]] visutwin::canvas::Color color() const;
        void setColor(const visutwin::canvas::Color& value);

        /// Below 1 the surface blends over what is behind it.
        [[nodiscard]] float opacity() const;
        void setOpacity(float value);

        [[nodiscard]] float gloss() const;
        void setGloss(float value);

        [[nodiscard]] float metalness() const;
        void setMetalness(float value);

        /// Draw and light both faces (an isosurface is often seen from inside); off, the back
        /// faces are culled.
        [[nodiscard]] bool twoSided() const;
        void setTwoSided(bool value);

        // ── What it extracted ──────────────────────────────────────────

        [[nodiscard]] int vertexCount() const { return _vertexCount; }
        [[nodiscard]] int triangleCount() const { return _triangleCount; }
        /// The volume's smallest and largest value (0 and 0 without one): the range the
        /// isovalue means something in.
        [[nodiscard]] float valueMin() const { return _valueMin; }
        [[nodiscard]] float valueMax() const { return _valueMax; }
        /// How many times the surface was extracted, for tests and for telling whether a
        /// change cost an extraction.
        [[nodiscard]] uint64_t extractionCount() const { return _extractionCount; }

        /// Whether this isosurface added the entity's render component (and so removes it
        /// when it is removed itself).
        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }

        /// Re-extracts now if anything that shapes the surface changed; update() calls it every
        /// frame, so a caller needs it only to see the result before the next update.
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

        // What the surface on show was extracted from; a change to any of it re-extracts.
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

        // The volume the value range was computed for.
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
