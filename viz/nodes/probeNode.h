// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// Dataflow node wrapping FieldProbe3D: samples an optional Volume3D and/or VectorField3D at a point,
// along a line, or at a list of points, producing a ProbeResult3D.

#pragma once

#include <memory>
#include <span>

#include "../algorithms/fieldProbe3d.h"
#include "../dataFlow.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace vis
{
    enum class ProbeMode
    {
        Point,
        Line,
        Points
    };

    class ProbeNode final : public DataflowNode
    {
    public:
        explicit ProbeNode(
            std::shared_ptr<DataflowNode> volumeInput = nullptr,
            std::shared_ptr<DataflowNode> vectorFieldInput = nullptr)
            : volumeInput_(std::move(volumeInput))
            , vectorFieldInput_(std::move(vectorFieldInput))
        {
        }

        void setVolumeInput(std::shared_ptr<DataflowNode> input)
        {
            volumeInput_ = std::move(input);
        }

        void setVectorFieldInput(std::shared_ptr<DataflowNode> input)
        {
            vectorFieldInput_ = std::move(input);
        }

        void setMode(ProbeMode mode) { mode_ = mode; }
        [[nodiscard]] ProbeMode mode() const { return mode_; }

        void setProbePosition(const Vec3f& pos) { probePos_ = pos; }

        void setProbeLine(const ProbeLine& line) { probeLine_ = line; }

        void setProbePositions(const std::vector<Vec3f>& positions)
        {
            probePositions_ = positions;
        }

        [[nodiscard]] const ProbeResult3D& lastResult() const { return lastResult_; }

        std::span<const PortDesc> inputPorts() const override { return {in_, 2}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0) return {};

            // Scalar volume first, then vector field.
            if (volumeInput_) {
                const AnyData volAny = volumeInput_->evaluate(0, ctx);
                if (volAny.is<Volume3D>()) {
                    auto volume = volAny.get<Volume3D>();
                    if (volume && volume->valid()) {
                        lastResult_ = probeScalar(*volume);
                        return AnyData::make(
                            std::make_shared<ProbeResult3D>(lastResult_));
                    }
                }
            }

            if (vectorFieldInput_) {
                const AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);
                if (fieldAny.is<VectorField3D>()) {
                    auto field = fieldAny.get<VectorField3D>();
                    if (field && field->valid()) {
                        lastResult_ = probeVector(*field);
                        return AnyData::make(
                            std::make_shared<ProbeResult3D>(lastResult_));
                    }
                }
            }

            return {};
        }

    private:
        ProbeResult3D probeScalar(const Volume3D& volume)
        {
            switch (mode_) {
                case ProbeMode::Point: {
                    ProbeResult3D r;
                    r.samples.push_back(FieldProbe3D::probePoint(volume, probePos_));
                    r.computeStatistics();
                    return r;
                }
                case ProbeMode::Line:
                    return FieldProbe3D::probeLine(volume, probeLine_);
                case ProbeMode::Points:
                    return FieldProbe3D::probePoints(volume, probePositions_);
            }
            return {};
        }

        ProbeResult3D probeVector(const VectorField3D& field)
        {
            switch (mode_) {
                case ProbeMode::Point: {
                    ProbeResult3D r;
                    r.samples.push_back(FieldProbe3D::probePoint(field, probePos_));
                    r.computeStatistics();
                    return r;
                }
                case ProbeMode::Line:
                    return FieldProbe3D::probeLine(field, probeLine_);
                case ProbeMode::Points:
                    return FieldProbe3D::probePoints(field, probePositions_);
            }
            return {};
        }

        std::shared_ptr<DataflowNode> volumeInput_;
        std::shared_ptr<DataflowNode> vectorFieldInput_;

        ProbeMode mode_ = ProbeMode::Line;
        Vec3f probePos_{0,0,0};
        ProbeLine probeLine_;
        std::vector<Vec3f> probePositions_;
        ProbeResult3D lastResult_;

        PortDesc in_[2]{
            {"volume",      type_id<Volume3D>()},
            {"vectorField", type_id<VectorField3D>()}
        };
        PortDesc out_[1]{{"probeResult", type_id<ProbeResult3D>()}};
    };
} // namespace vis
