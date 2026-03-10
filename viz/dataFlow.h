//
// Unified visualization dataflow API.
//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

namespace vis
{
    using TypeId = std::size_t;

    template <typename T>
    constexpr TypeId type_id()
    {
        return typeid(T).hash_code();
    }

    struct PortDesc
    {
        std::string name;
        TypeId type;
    };

    class AnyData
    {
    public:
        AnyData() = default;

        template <typename T>
        static AnyData make(std::shared_ptr<T> value)
        {
            if (!value) {
                return {};
            }
            AnyData out;
            out.data_ = std::static_pointer_cast<void>(value);
            out.type_ = type_id<T>();
            return out;
        }

        [[nodiscard]] bool empty() const { return !data_; }
        [[nodiscard]] TypeId type() const { return type_; }

        template <typename T>
        [[nodiscard]] bool is() const
        {
            return type_ == type_id<T>() && static_cast<bool>(data_);
        }

        template <typename T>
        std::shared_ptr<T> get() const
        {
            if (!is<T>()) {
                throw std::bad_cast{};
            }
            return std::static_pointer_cast<T>(data_);
        }

    private:
        std::shared_ptr<void> data_{};
        TypeId type_{0};
    };

    struct EvalContext
    {
        uint64_t frame = 0;
        double timeSeconds = 0.0;

        // -- Temporal navigation (backward-compatible defaults) ----------

        /// Current timestep as continuous value (e.g. 5.3 = 30% between step 5 and 6).
        double timestep = 0.0;

        /// Integer index of the primary (floor) timestep.
        int timestepIndex = 0;

        /// Fractional part for interpolation [0.0, 1.0).
        float timestepFraction = 0.0f;

        /// Playback direction: +1 forward, -1 backward, 0 paused.
        int playbackDirection = 0;

        /// Playback speed multiplier (1.0 = real-time).
        float playbackSpeed = 1.0f;

        /// Whether temporal statistics should be computed this frame.
        bool computeTemporalStats = false;

        /// Temporal statistics sliding-window size.
        int statsWindowSize = 10;
    };

    class DataflowNode
    {
    public:
        virtual ~DataflowNode() = default;

        virtual std::span<const PortDesc> inputPorts() const = 0;
        virtual std::span<const PortDesc> outputPorts() const = 0;

        virtual AnyData evaluate(uint32_t outIdx, EvalContext& ctx) = 0;

        // ── Network evaluator integration (backward-compatible) ──────

        /// Property version — increment when node parameters change.
        /// The NetworkEvaluator uses this to detect stale caches.
        uint64_t nodeVersion() const { return nodeVersion_; }
        void bumpVersion() { ++nodeVersion_; }

        /// Wire an input connection by port index.  Override in subclasses
        /// to dispatch to the correct typed setter (e.g., setFieldInput).
        /// Default: no-op — connections must then be wired manually.
        virtual void setInputNode(uint32_t /*portIdx*/,
                                  std::shared_ptr<DataflowNode> /*source*/) {}

    protected:
        uint64_t nodeVersion_ = 0;
    };

    struct Field
    {
        std::vector<float> values;
        std::vector<std::array<float, 3>> positions;
    };

    struct ColorBuffer
    {
        std::vector<std::array<float, 3>> rgb;
    };

    class FieldDataNode final : public DataflowNode
    {
    public:
        std::span<const PortDesc> inputPorts() const override { return {in_, 0}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext&) override
        {
            if (outIdx != 0) {
                return {};
            }
            auto field = std::make_shared<Field>();
            field->positions = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
            field->values = {0.1f, 0.5f, 0.9f};
            return AnyData::make(field);
        }

    private:
        PortDesc in_[0]{};
        PortDesc out_[1]{{"field", type_id<Field>()}};
    };

    enum class ColormapType
    {
        Grayscale,
        Viridis,
        Jet
    };

    class ColorMapperNode final : public DataflowNode
    {
    public:
        explicit ColorMapperNode(std::shared_ptr<DataflowNode> input = nullptr)
            : input_(std::move(input))
        {
        }

        void setInput(std::shared_ptr<DataflowNode> input) { input_ = std::move(input); }

        void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
        {
            if (portIdx == 0) setInput(std::move(source));
        }

        void setColormap(ColormapType colormap) { colormap_ = colormap; }

        std::span<const PortDesc> inputPorts() const override { return {in_, 1}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0 || !input_) {
                return {};
            }

            AnyData inData = input_->evaluate(0, ctx);
            if (!inData.is<Field>()) {
                return {};
            }

            const auto field = inData.get<Field>();
            if (!field || field->values.empty()) {
                return {};
            }

            const auto [minIt, maxIt] = std::minmax_element(field->values.begin(), field->values.end());
            const float minV = *minIt;
            const float maxV = *maxIt;
            const float range = (maxV > minV) ? (maxV - minV) : 1.0f;

            auto out = std::make_shared<ColorBuffer>();
            out->rgb.reserve(field->values.size());
            for (const float v : field->values) {
                const float n = (v - minV) / range;
                out->rgb.push_back(applyColormap(n, colormap_));
            }
            return AnyData::make(out);
        }

    private:
        static std::array<float, 3> applyColormap(const float value, const ColormapType type)
        {
            const float v = std::clamp(value, 0.0f, 1.0f);
            switch (type) {
                case ColormapType::Grayscale:
                    return {v, v, v};
                case ColormapType::Jet: {
                    const float r = std::clamp(1.5f - std::abs(4.0f * v - 3.0f), 0.0f, 1.0f);
                    const float g = std::clamp(1.5f - std::abs(4.0f * v - 2.0f), 0.0f, 1.0f);
                    const float b = std::clamp(1.5f - std::abs(4.0f * v - 1.0f), 0.0f, 1.0f);
                    return {r, g, b};
                }
                case ColormapType::Viridis:
                default: {
                    const float r = std::clamp(0.267f + v * (0.748f - 0.267f), 0.0f, 1.0f);
                    const float g = std::clamp(0.005f + v * (0.993f - 0.005f), 0.0f, 1.0f);
                    const float b = std::clamp(0.329f + v * (0.984f - 0.329f), 0.0f, 1.0f);
                    return {r, g, b};
                }
            }
        }

        std::shared_ptr<DataflowNode> input_{};
        ColormapType colormap_{ColormapType::Viridis};

        PortDesc in_[1]{{"field", type_id<Field>()}};
        PortDesc out_[1]{{"color", type_id<ColorBuffer>()}};
    };
}
