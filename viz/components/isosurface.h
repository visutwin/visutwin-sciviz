// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Isosurface of a Volume3D as an entity script ("isosurface" in the property table). Extracted on
// the CPU in the volume's coordinates and re-extracted only when an input that shapes it changes;
// material properties change only the material. update() extracts from a small volume at once, from
// a larger one on a worker thread, the last surface drawn until the new one is done. Optional surface LIC of a vector field
// (licStrength): a 3D texture sampled per pixel by a forward-fragment-user chunk.
//
#pragma once

#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <future>
#include <memory>
#include <string>

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "parkable.h"
#include "surfaceWorker.h"

#include "../algorithms/marchingCubes.h"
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
    struct VectorField3D;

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
        /// data in place must follow waitForBackgroundReads() (backgroundReads.h), and be followed by
        /// Volume3D::touch() for the surface to follow.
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

        /// Surface LIC: streaks along this field where it runs in the surface, over its colour. In
        /// the volume's coordinates; null for none. The streaks are a 3D LIC of the field less its
        /// part along the volume's gradient, made on a worker thread and kept across isovalues.
        /// Change the field in place as the volume.
        void setLicField(std::shared_ptr<const VectorField3D> field) { _licField = std::move(field); }
        [[nodiscard]] const std::shared_ptr<const VectorField3D>& licField() const { return _licField; }
        /// 0 shows no streaks, 1 the strongest; drawn only with a LIC field.
        [[nodiscard]] float licStrength() const { return _licStrength; }
        void setLicStrength(float value) { if (std::isfinite(value)) _licStrength = std::clamp(value, 0.0f, 1.0f); }
        /// Samples of the LIC volume along the box's longest side; the streaks' fineness.
        [[nodiscard]] int licResolution() const { return _licResolution; }
        void setLicResolution(int value) { _licResolution = std::clamp(value, 16, 512); }
        /// Streak length: samples followed each way.
        [[nodiscard]] int licLength() const { return _licLength; }
        void setLicLength(int value) { _licLength = std::clamp(value, 1, 200); }
        /// A LIC volume is being made.
        [[nodiscard]] bool licComputing() const { return _licPending.valid(); }
        /// LIC volumes made so far, and whether one is drawn now.
        [[nodiscard]] uint64_t licCount() const { return _licCount; }
        [[nodiscard]] bool licDrawn() const { return _licDrawn; }
        /// Makes the LIC volume now if it is due, waiting for it: for tests and scripts.
        void computeLicNow();

        /// A surface is being extracted on a worker thread; the counts are the drawn one's.
        [[nodiscard]] bool computing() const { return _worker.running(); }
        /// Extracts now if it is due, waiting for it: for tests, scripts and still pictures.
        void computeNow() { refresh(true); }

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

        /// What update() does every frame: draws a surface that is done, and starts on one that is due.
        void refresh() { refresh(false); }

        void initialize() override;
        void update(float dt) override;

    private:
        struct Key;
        void refresh(bool wait);
        [[nodiscard]] static IsosurfaceMesh extract(const Volume3D& volume, const Key& key, const std::atomic<bool>& cancel);
        void draw(const IsosurfaceMesh& surface);
        void show(std::shared_ptr<visutwin::canvas::Mesh> mesh);
        void clear();
        void updateValueRange();
        void updateLic(bool wait);
        void drawLic();
        class LicMaterial;

        std::shared_ptr<const Volume3D> _volume;
        float _isovalue = 0.5f;
        Algorithm _algorithm = Algorithm::FlyingEdges;
        bool _flipNormals = false;
        Vec3f _clipMin{0.0f, 0.0f, 0.0f};
        Vec3f _clipMax{1.0f, 1.0f, 1.0f};
        int _largestRegions = 0;
        int _smoothing = 0;
        float _reduction = 0.0f;

        std::shared_ptr<LicMaterial> _material;

        std::shared_ptr<const VectorField3D> _licField;
        float _licStrength = 0.0f;
        int _licResolution = 128;
        int _licLength = 20;
        struct LicKey
        {
            const Volume3D* volume = nullptr;
            uint64_t volumeVersion = 0;
            const VectorField3D* field = nullptr;
            uint64_t fieldVersion = 0;
            int resolution = 0, length = 0;
            bool operator==(const LicKey&) const = default;
        };
        LicKey _licKey;             // of the volume made, or being made
        bool _hasLicKey = false;
        std::future<std::shared_ptr<Volume3D>> _licPending;
        std::shared_ptr<std::atomic<bool>> _licCancel = std::make_shared<std::atomic<bool>>(false);   // set when we go
        std::shared_ptr<Volume3D> _licVolume;
        std::shared_ptr<visutwin::canvas::Texture> _licTexture;
        const Volume3D* _uploadedLic = nullptr;
        std::string _licChunk;
        float _uploadedStrength = -1.0f;
        uint64_t _licCount = 0;
        bool _licDrawn = false;

        // Inputs of the last surface asked for; any change re-extracts.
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
        detail_components::SurfaceWorker<IsosurfaceMesh> _worker;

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
