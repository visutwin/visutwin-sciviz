//
// Dataflow nodes for glyph-based field visualization.
//
// Three node types:
//
//   ArrowGlyphNode     — Vector field → arrow glyphs (batched triangles)
//   TensorGlyphNode    — Tensor field → ellipsoid glyphs (batched triangles)
//   HedgehogNode       — Vector field → hedgehog line segments
//
// Each node takes a field input and produces a GlyphMesh or GlyphLineMesh
// that can be fed to the GlyphFieldBridge for GPU upload.
//
// Outputs are cached and invalidated when the input field version changes.
//
#pragma once

#include <memory>
#include <span>

#include "../algorithms/glyphGenerator3d.h"
#include "../dataFlow.h"
#include "../types/tensorField3d.h"
#include "../types/vectorField3d.h"

namespace vis
{

// ═══════════════════════════════════════════════════════════════════════
// Arrow Glyph Node
// ═══════════════════════════════════════════════════════════════════════

/// Dataflow node: VectorField3D → GlyphMesh (arrow glyphs).
class ArrowGlyphNode final : public DataflowNode
{
public:
    explicit ArrowGlyphNode(
        std::shared_ptr<DataflowNode> fieldInput = nullptr)
        : fieldInput_(std::move(fieldInput))
    {
    }

    void setFieldInput(std::shared_ptr<DataflowNode> input)
    {
        fieldInput_ = std::move(input);
    }

    void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
    {
        if (portIdx == 0) setFieldInput(std::move(source));
    }

    void setArrowParams(const ArrowGlyphParams& p) { arrowParams_ = p; }
    ArrowGlyphParams& arrowParams() { return arrowParams_; }
    const ArrowGlyphParams& arrowParams() const { return arrowParams_; }

    void setPlacement(const GlyphPlacement& p) { placement_ = p; }
    GlyphPlacement& placement() { return placement_; }

    void setTransferFunction(const TransferFunction1D& tf) { tf_ = tf; }

    const GlyphMesh& lastResult() const { return cachedMesh_; }

    std::span<const PortDesc> inputPorts() const override { return {in_, 1}; }
    std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

    AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
    {
        if (outIdx != 0 || !fieldInput_) return {};

        const AnyData fieldAny = fieldInput_->evaluate(0, ctx);
        if (!fieldAny.is<VectorField3D>()) return {};

        auto fieldPtr = fieldAny.get<VectorField3D>();
        if (!fieldPtr || !fieldPtr->valid()) return {};

        // Cache check
        if (fieldPtr->version == lastFieldVersion_ && !cachedMesh_.empty()) {
            return AnyData::make(std::make_shared<GlyphMesh>(cachedMesh_));
        }

        cachedMesh_ = generateArrowGlyphs(*fieldPtr, arrowParams_, placement_, tf_);
        lastFieldVersion_ = fieldPtr->version;

        return AnyData::make(std::make_shared<GlyphMesh>(cachedMesh_));
    }

private:
    std::shared_ptr<DataflowNode> fieldInput_;

    ArrowGlyphParams arrowParams_;
    GlyphPlacement placement_;
    TransferFunction1D tf_ = presets::turbo();
    GlyphMesh cachedMesh_;
    uint64_t lastFieldVersion_ = 0;

    PortDesc in_[1]{{"vectorField", type_id<VectorField3D>()}};
    PortDesc out_[1]{{"glyphMesh", type_id<GlyphMesh>()}};
};

// ═══════════════════════════════════════════════════════════════════════
// Tensor Glyph Node
// ═══════════════════════════════════════════════════════════════════════

/// Dataflow node: TensorField3D → GlyphMesh (ellipsoid glyphs).
class TensorGlyphNode final : public DataflowNode
{
public:
    explicit TensorGlyphNode(
        std::shared_ptr<DataflowNode> fieldInput = nullptr)
        : fieldInput_(std::move(fieldInput))
    {
    }

    void setFieldInput(std::shared_ptr<DataflowNode> input)
    {
        fieldInput_ = std::move(input);
    }

    void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
    {
        if (portIdx == 0) setFieldInput(std::move(source));
    }

    void setTensorParams(const TensorGlyphParams& p) { tensorParams_ = p; }
    TensorGlyphParams& tensorParams() { return tensorParams_; }
    const TensorGlyphParams& tensorParams() const { return tensorParams_; }

    void setPlacement(const GlyphPlacement& p) { placement_ = p; }
    GlyphPlacement& placement() { return placement_; }

    void setTransferFunction(const TransferFunction1D& tf) { tf_ = tf; }

    const GlyphMesh& lastResult() const { return cachedMesh_; }

    std::span<const PortDesc> inputPorts() const override { return {in_, 1}; }
    std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

    AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
    {
        if (outIdx != 0 || !fieldInput_) return {};

        const AnyData fieldAny = fieldInput_->evaluate(0, ctx);
        if (!fieldAny.is<TensorField3D>()) return {};

        auto fieldPtr = fieldAny.get<TensorField3D>();
        if (!fieldPtr || !fieldPtr->valid()) return {};

        if (fieldPtr->version == lastFieldVersion_ && !cachedMesh_.empty()) {
            return AnyData::make(std::make_shared<GlyphMesh>(cachedMesh_));
        }

        cachedMesh_ = generateTensorGlyphs(*fieldPtr, tensorParams_, placement_, tf_);
        lastFieldVersion_ = fieldPtr->version;

        return AnyData::make(std::make_shared<GlyphMesh>(cachedMesh_));
    }

private:
    std::shared_ptr<DataflowNode> fieldInput_;

    TensorGlyphParams tensorParams_;
    GlyphPlacement placement_;
    TransferFunction1D tf_ = presets::plasma();
    GlyphMesh cachedMesh_;
    uint64_t lastFieldVersion_ = 0;

    PortDesc in_[1]{{"tensorField", type_id<TensorField3D>()}};
    PortDesc out_[1]{{"glyphMesh", type_id<GlyphMesh>()}};
};

// ═══════════════════════════════════════════════════════════════════════
// Hedgehog Node
// ═══════════════════════════════════════════════════════════════════════

/// Dataflow node: VectorField3D → GlyphLineMesh (hedgehog plot).
class HedgehogNode final : public DataflowNode
{
public:
    explicit HedgehogNode(
        std::shared_ptr<DataflowNode> fieldInput = nullptr)
        : fieldInput_(std::move(fieldInput))
    {
    }

    void setFieldInput(std::shared_ptr<DataflowNode> input)
    {
        fieldInput_ = std::move(input);
    }

    void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
    {
        if (portIdx == 0) setFieldInput(std::move(source));
    }

    void setHedgehogParams(const HedgehogParams& p) { hedgehogParams_ = p; }
    HedgehogParams& hedgehogParams() { return hedgehogParams_; }
    const HedgehogParams& hedgehogParams() const { return hedgehogParams_; }

    void setPlacement(const GlyphPlacement& p) { placement_ = p; }
    GlyphPlacement& placement() { return placement_; }

    void setTransferFunction(const TransferFunction1D& tf) { tf_ = tf; }

    const GlyphLineMesh& lastResult() const { return cachedMesh_; }

    std::span<const PortDesc> inputPorts() const override { return {in_, 1}; }
    std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

    AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
    {
        if (outIdx != 0 || !fieldInput_) return {};

        const AnyData fieldAny = fieldInput_->evaluate(0, ctx);
        if (!fieldAny.is<VectorField3D>()) return {};

        auto fieldPtr = fieldAny.get<VectorField3D>();
        if (!fieldPtr || !fieldPtr->valid()) return {};

        if (fieldPtr->version == lastFieldVersion_ && !cachedMesh_.empty()) {
            return AnyData::make(std::make_shared<GlyphLineMesh>(cachedMesh_));
        }

        cachedMesh_ = generateHedgehogPlot(*fieldPtr, hedgehogParams_, placement_, tf_);
        lastFieldVersion_ = fieldPtr->version;

        return AnyData::make(std::make_shared<GlyphLineMesh>(cachedMesh_));
    }

private:
    std::shared_ptr<DataflowNode> fieldInput_;

    HedgehogParams hedgehogParams_;
    GlyphPlacement placement_;
    TransferFunction1D tf_ = presets::turbo();
    GlyphLineMesh cachedMesh_;
    uint64_t lastFieldVersion_ = 0;

    PortDesc in_[1]{{"vectorField", type_id<VectorField3D>()}};
    PortDesc out_[1]{{"lineMesh", type_id<GlyphLineMesh>()}};
};

} // namespace vis
