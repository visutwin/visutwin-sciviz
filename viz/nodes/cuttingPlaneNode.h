//
// Cutting plane dataflow node.
//
// Wraps CuttingPlane3D + ContourExtractor3D for use in the dataflow graph.
//
// Inputs:
//   - volume: Volume3D (scalar field to slice)
//
// Outputs:
//   - sliceImage: SliceImage2D (raw scalar slice)
//   - sliceMesh:  SliceMesh (transfer-function colored mesh)
//   - contours:   ContourLineSet (isocontour lines on the slice)
//
// Configuration:
//   - Plane definition (axis-aligned or arbitrary)
//   - Transfer function for mesh coloring
//   - Contour isovalues (optional)
//   - Slice resolution
//

#pragma once

#include <memory>
#include <span>

#include "../algorithms/contourExtractor3d.h"
#include "../algorithms/cuttingPlane3d.h"
#include "../data/transferFunction.h"
#include "../data/transferFunctionPresets.h"
#include "../dataFlow.h"
#include "../volume.h"

namespace vis
{
    class CuttingPlaneNode final : public DataflowNode
    {
    public:
        explicit CuttingPlaneNode(
            std::shared_ptr<DataflowNode> volumeInput = nullptr)
            : volumeInput_(std::move(volumeInput))
        {
        }

        // ── Configuration ────────────────────────────────────────────

        void setVolumeInput(std::shared_ptr<DataflowNode> input)
        {
            volumeInput_ = std::move(input);
        }

        void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
        {
            if (portIdx == 0) setVolumeInput(std::move(source));
        }

        void setPlane(const Plane3D& plane) { plane_ = plane; }
        [[nodiscard]] const Plane3D& plane() const { return plane_; }

        void setSliceParams(const CuttingPlaneParams& params) { sliceParams_ = params; }
        [[nodiscard]] const CuttingPlaneParams& sliceParams() const { return sliceParams_; }

        void setTransferFunction(const TransferFunction1D& tf) { transferFunction_ = tf; }

        void setContourParams(const ContourParams& params) { contourParams_ = params; }
        void setContourEnabled(bool enabled) { contourEnabled_ = enabled; }

        // ── DataflowNode interface ───────────────────────────────────

        std::span<const PortDesc> inputPorts() const override { return {in_, 1}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 3}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx > 2) return {};
            if (!volumeInput_) return {};

            const AnyData volAny = volumeInput_->evaluate(0, ctx);
            if (!volAny.is<Volume3D>()) return {};
            auto volume = volAny.get<Volume3D>();
            if (!volume || !volume->valid()) return {};

            // Extract slice (cached if plane/params unchanged)
            ensureSlice(*volume);

            switch (outIdx) {
                case 0: // SliceImage2D
                    return AnyData::make(lastSlice_);

                case 1: { // SliceMesh
                    if (!lastSliceMesh_) {
                        lastSliceMesh_ = std::make_shared<SliceMesh>(
                            CuttingPlane3D::generateMesh(
                                *lastSlice_, transferFunction_,
                                sliceParams_.rangeMin, sliceParams_.rangeMax));
                    }
                    return AnyData::make(lastSliceMesh_);
                }

                case 2: { // ContourLineSet
                    if (!contourEnabled_) return {};
                    if (!lastContours_) {
                        lastContours_ = std::make_shared<ContourLineSet>(
                            ContourExtractor3D::extractContours(
                                *lastSlice_, contourParams_));
                    }
                    return AnyData::make(lastContours_);
                }

                default:
                    return {};
            }
        }

    private:
        void ensureSlice(const Volume3D& volume)
        {
            if (lastSlice_ && lastVolumeVersion_ == volume.version) {
                return;  // Cached
            }

            lastSlice_ = std::make_shared<SliceImage2D>(
                CuttingPlane3D::extractSlice(volume, plane_, sliceParams_));
            lastVolumeVersion_ = volume.version;

            // Invalidate derived outputs
            lastSliceMesh_.reset();
            lastContours_.reset();
        }

        std::shared_ptr<DataflowNode> volumeInput_;

        Plane3D plane_ = Plane3D::axisY(0.0f);
        CuttingPlaneParams sliceParams_;
        TransferFunction1D transferFunction_ = presets::viridis();
        ContourParams contourParams_;
        bool contourEnabled_ = false;

        // Cached outputs
        std::shared_ptr<SliceImage2D> lastSlice_;
        std::shared_ptr<SliceMesh> lastSliceMesh_;
        std::shared_ptr<ContourLineSet> lastContours_;
        uint64_t lastVolumeVersion_ = 0;

        PortDesc in_[1]{
            {"volume", type_id<Volume3D>()}
        };
        PortDesc out_[3]{
            {"sliceImage", type_id<SliceImage2D>()},
            {"sliceMesh",  type_id<SliceMesh>()},
            {"contours",   type_id<ContourLineSet>()}
        };
    };

} // namespace vis
