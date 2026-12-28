// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A scalar derived from a vector field ("derivedField"): Q criterion, lambda2, or forward or
// backward FTLE. Computed on a worker thread when the field or a setting changes, then handed at
// every update to the viz components on the entity that show a scalar: volumeRender, slice,
// isosurface and probe. Until the first result they keep what they had; while a new one is
// computed, the last is shown. With a dataSet on the entity, its vector feeds this and its scalar
// is not handed out (this takes the scalar's place).
//
#pragma once

#include <atomic>
#include <cstdint>
#include <future>
#include <memory>

#include "framework/script/script.h"

#include "parkable.h"

#include "../types/vectorField3d.h"
#include "../volume.h"

namespace visutwin::canvas
{
    class Material;
}

namespace vis
{
    class DerivedField : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("derivedField")

        enum class Quantity
        {
            QCriterion = 0,   ///< Q > 0 where rotation beats strain: vortex cores.
            Lambda2 = 1,      ///< lambda2 < 0 in vortex cores (Jeong and Hussain, 1995).
            FtleForward = 2,  ///< Ridges are repelling Lagrangian coherent structures.
            FtleBackward = 3, ///< Ridges are attracting ones.
        };

        ~DerivedField() override;

        /// The vector field derived from; null shows nothing new. Changing its values in place
        /// must follow waitForBackgroundReads(), and be followed by VectorField3D::touch().
        void setField(std::shared_ptr<const VectorField3D> field) { _field = std::move(field); }
        [[nodiscard]] const std::shared_ptr<const VectorField3D>& field() const { return _field; }

        [[nodiscard]] Quantity quantity() const { return _quantity; }
        void setQuantity(Quantity value) { _quantity = value; }

        /// FTLE: how long particles are advected, in the field's time units (velocity times
        /// this is distance). Longer shows larger structures.
        [[nodiscard]] float ftleTime() const { return _ftleTime; }
        void setFtleTime(float value);
        /// FTLE: samples along each axis; 0 for the field's own dims (at most 128 each).
        [[nodiscard]] int ftleResolution() const { return _ftleResolution; }
        void setFtleResolution(int value);
        /// FTLE: RK4 steps per time unit.
        [[nodiscard]] int ftleSteps() const { return _ftleSteps; }
        void setFtleSteps(int value);

        /// Sets the isosurface on the entity to suggestedIsovalue() as each result arrives.
        [[nodiscard]] bool autoIsovalue() const { return _autoIsovalue; }
        void setAutoIsovalue(const bool value) { _autoIsovalue = value; }

        /// The result handed out, or null before the first.
        [[nodiscard]] const std::shared_ptr<const Volume3D>& volume() const { return _result.volume; }
        [[nodiscard]] bool computing() const { return _pending.valid(); }
        [[nodiscard]] float valueMin() const { return _result.min; }
        [[nodiscard]] float valueMax() const { return _result.max; }
        /// Where a surface shows the structures: a tenth of the way from 0 to the strongest
        /// vortex for Q and lambda2, the 95th percentile for FTLE.
        [[nodiscard]] float suggestedIsovalue() const { return _result.suggested; }
        [[nodiscard]] float computeMs() const { return _result.ms; }

        /// Starts a computation if the field or a setting changed, and waits for it: the
        /// result is handed out on return. For tests and batch use.
        void computeNow();

        // What the property table's removal asks of a viz component: this one draws nothing.
        [[nodiscard]] bool ownsRenderComponent() const { return false; }
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const { return nullptr; }

        void initialize() override;
        void update(float dt) override;

        struct Result
        {
            std::shared_ptr<const Volume3D> volume;
            float min = 0.0f, max = 0.0f, suggested = 0.0f, ms = 0.0f;
        };

    private:
        struct Key
        {
            const VectorField3D* field = nullptr;
            uint64_t version = 0;
            Quantity quantity = Quantity::QCriterion;
            float ftleTime = 0.0f;
            int ftleResolution = 0, ftleSteps = 0;
            bool operator==(const Key&) const = default;
        };

        [[nodiscard]] Key currentKey() const;
        void start(const Key& key);
        void collect(bool wait);
        void handOut();

        std::shared_ptr<const VectorField3D> _field;
        Quantity _quantity = Quantity::QCriterion;
        float _ftleTime = 2.0f;
        int _ftleResolution = 0;
        int _ftleSteps = 20;
        bool _autoIsovalue = true;

        Key _computed{};          // what _result (or the pending one) is of
        bool _hasComputed = false;
        std::future<Result> _pending;
        std::shared_ptr<std::atomic<bool>> _cancel = std::make_shared<std::atomic<bool>>(false);   // set when we go
        Result _result;
        bool _fresh = false;      // a result not yet handed to the isosurface's isovalue
    };
}
