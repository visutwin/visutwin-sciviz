//
// Inviwo-inspired factory-based node registration system.
//
// Provides:
//   - NodeFactory     — runtime registry for DataflowNode types
//   - DataTypeInfo    — registered data type metadata
//   - DataConverter   — type-safe data conversion between AnyData types
//   - VizModule       — base class for module-based registration
//   - VizModuleRegistry — manages loaded modules and aggregated factory
//
// The factory enables:
//   1. Creating nodes by type name (for deserialization, UI)
//   2. Querying available node types with metadata (category, ports)
//   3. Runtime registration of new node types from modules
//   4. Data type conversion between compatible types
//
// Usage:
//
//   NodeFactory factory;
//
//   // Register via module
//   FlowModule flow;
//   flow.registerAll(factory);
//
//   // Or register individually
//   factory.registerNode<StreamLines3DNode>("StreamLines3D", "Streamlines", "Flow");
//
//   // Create by name
//   auto node = factory.createNode("StreamLines3D");
//
//   // Query
//   for (const auto& info : factory.registeredNodes()) {
//       std::cout << info.typeName << " [" << info.category << "]\n";
//   }
//

#pragma once

#include <algorithm>
#include <cassert>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../dataFlow.h"

namespace vis
{

// ═══════════════════════════════════════════════════════════════════════════
// NodeRegistration — Metadata for a registered node type
// ═══════════════════════════════════════════════════════════════════════════

struct NodeRegistration
{
    std::string typeName;       ///< Unique type key (e.g., "StreamLines3D").
    std::string displayName;    ///< Human-readable name (e.g., "3D Stream Lines").
    std::string category;       ///< Grouping category (e.g., "Flow", "Volume").
    std::string description;    ///< Optional short description.

    /// Factory function — creates a default-constructed node.
    std::function<std::shared_ptr<DataflowNode>()> creator;

    /// Port metadata (captured from a prototype instance at registration).
    std::vector<PortDesc> inputPorts;
    std::vector<PortDesc> outputPorts;
};

// ═══════════════════════════════════════════════════════════════════════════
// DataTypeInfo — Registered data type metadata
// ═══════════════════════════════════════════════════════════════════════════

struct DataTypeInfo
{
    std::string typeName;   ///< Human-readable name (e.g., "VectorField3D").
    TypeId      typeId;     ///< Runtime type_id<T>() hash.
    std::string category;   ///< Grouping (e.g., "Field", "Geometry", "Scalar").
};

// ═══════════════════════════════════════════════════════════════════════════
// DataConverter — Type-safe data conversion
// ═══════════════════════════════════════════════════════════════════════════

struct ConverterRegistration
{
    TypeId sourceType;
    TypeId targetType;
    std::string description;
    std::function<AnyData(const AnyData&)> convert;
};

// ═══════════════════════════════════════════════════════════════════════════
// NodeFactory — Runtime registry for node types, data types, and converters
// ═══════════════════════════════════════════════════════════════════════════

class NodeFactory
{
public:
    // ── Node registration ────────────────────────────────────────────

    /// Register a node type with full metadata.
    void registerNode(NodeRegistration reg)
    {
        // Capture port metadata from a prototype instance
        if (reg.creator && reg.inputPorts.empty() && reg.outputPorts.empty()) {
            auto prototype = reg.creator();
            if (prototype) {
                for (const auto& p : prototype->inputPorts()) {
                    reg.inputPorts.push_back(p);
                }
                for (const auto& p : prototype->outputPorts()) {
                    reg.outputPorts.push_back(p);
                }
            }
        }

        const std::string key = reg.typeName;
        nodes_[key] = std::move(reg);
    }

    /// Convenience: register a default-constructible node type.
    template <typename T>
    void registerNode(std::string typeName,
                      std::string displayName = {},
                      std::string category = {},
                      std::string description = {})
    {
        static_assert(std::is_base_of_v<DataflowNode, T>,
                      "T must derive from DataflowNode");

        if (displayName.empty()) displayName = typeName;

        NodeRegistration reg;
        reg.typeName    = std::move(typeName);
        reg.displayName = std::move(displayName);
        reg.category    = std::move(category);
        reg.description = std::move(description);
        reg.creator     = []() -> std::shared_ptr<DataflowNode> {
            return std::make_shared<T>();
        };

        registerNode(std::move(reg));
    }

    /// Register with a custom creator function (for non-default construction).
    void registerNode(std::string typeName,
                      std::string displayName,
                      std::string category,
                      std::function<std::shared_ptr<DataflowNode>()> creator,
                      std::string description = {})
    {
        NodeRegistration reg;
        reg.typeName    = std::move(typeName);
        reg.displayName = std::move(displayName);
        reg.category    = std::move(category);
        reg.description = std::move(description);
        reg.creator     = std::move(creator);

        registerNode(std::move(reg));
    }

    // ── Node creation ────────────────────────────────────────────────

    /// Create a node by its registered type name.
    /// Returns nullptr if the type is not registered.
    [[nodiscard]] std::shared_ptr<DataflowNode> createNode(
        const std::string& typeName) const
    {
        auto it = nodes_.find(typeName);
        if (it == nodes_.end() || !it->second.creator) return nullptr;
        return it->second.creator();
    }

    /// Check if a node type is registered.
    [[nodiscard]] bool hasNode(const std::string& typeName) const
    {
        return nodes_.contains(typeName);
    }

    /// Get metadata for a registered node type.
    [[nodiscard]] const NodeRegistration* getNodeInfo(
        const std::string& typeName) const
    {
        auto it = nodes_.find(typeName);
        return (it != nodes_.end()) ? &it->second : nullptr;
    }

    /// All registered node types.
    [[nodiscard]] std::vector<const NodeRegistration*> registeredNodes() const
    {
        std::vector<const NodeRegistration*> result;
        result.reserve(nodes_.size());
        for (const auto& [_, reg] : nodes_) {
            result.push_back(&reg);
        }
        return result;
    }

    /// All registered node types in a specific category.
    [[nodiscard]] std::vector<const NodeRegistration*> registeredNodes(
        const std::string& category) const
    {
        std::vector<const NodeRegistration*> result;
        for (const auto& [_, reg] : nodes_) {
            if (reg.category == category) {
                result.push_back(&reg);
            }
        }
        return result;
    }

    /// All unique category names.
    [[nodiscard]] std::vector<std::string> categories() const
    {
        std::vector<std::string> cats;
        for (const auto& [_, reg] : nodes_) {
            if (std::find(cats.begin(), cats.end(), reg.category) == cats.end()) {
                cats.push_back(reg.category);
            }
        }
        return cats;
    }

    // ── Data type registration ───────────────────────────────────────

    /// Register a data type.
    template <typename T>
    void registerDataType(std::string typeName,
                          std::string category = {})
    {
        DataTypeInfo info;
        info.typeName = std::move(typeName);
        info.typeId   = type_id<T>();
        info.category = std::move(category);
        dataTypes_[info.typeId] = std::move(info);
    }

    /// Get info for a data type by TypeId.
    [[nodiscard]] const DataTypeInfo* getDataTypeInfo(TypeId typeId) const
    {
        auto it = dataTypes_.find(typeId);
        return (it != dataTypes_.end()) ? &it->second : nullptr;
    }

    /// Get the human-readable name for a data type.
    [[nodiscard]] std::string dataTypeName(TypeId typeId) const
    {
        auto it = dataTypes_.find(typeId);
        return (it != dataTypes_.end()) ? it->second.typeName : "unknown";
    }

    /// All registered data types.
    [[nodiscard]] std::vector<const DataTypeInfo*> registeredDataTypes() const
    {
        std::vector<const DataTypeInfo*> result;
        result.reserve(dataTypes_.size());
        for (const auto& [_, info] : dataTypes_) {
            result.push_back(&info);
        }
        return result;
    }

    // ── Data converters ──────────────────────────────────────────────

    /// Register a converter from one data type to another.
    template <typename From, typename To>
    void registerConverter(
        std::function<std::shared_ptr<To>(std::shared_ptr<From>)> converter,
        std::string description = {})
    {
        ConverterRegistration reg;
        reg.sourceType  = type_id<From>();
        reg.targetType  = type_id<To>();
        reg.description = std::move(description);
        reg.convert     = [conv = std::move(converter)](const AnyData& data) -> AnyData {
            if (!data.is<From>()) return {};
            auto from = data.get<From>();
            auto to = conv(from);
            return to ? AnyData::make(std::move(to)) : AnyData{};
        };

        const uint64_t key = converterKey(reg.sourceType, reg.targetType);
        converters_[key] = std::move(reg);
    }

    /// Convert data from one type to another using a registered converter.
    [[nodiscard]] AnyData convert(const AnyData& data, TypeId targetType) const
    {
        if (data.empty()) return {};
        if (data.type() == targetType) return data; // Identity

        const uint64_t key = converterKey(data.type(), targetType);
        auto it = converters_.find(key);
        if (it == converters_.end() || !it->second.convert) return {};
        return it->second.convert(data);
    }

    /// Check if a conversion path exists.
    [[nodiscard]] bool canConvert(TypeId from, TypeId to) const
    {
        if (from == to) return true;
        return converters_.contains(converterKey(from, to));
    }

    /// All registered converters.
    [[nodiscard]] std::vector<const ConverterRegistration*>
    registeredConverters() const
    {
        std::vector<const ConverterRegistration*> result;
        result.reserve(converters_.size());
        for (const auto& [_, reg] : converters_) {
            result.push_back(&reg);
        }
        return result;
    }

    // ── Aggregate info ───────────────────────────────────────────────

    /// Dump all registrations as a human-readable string.
    [[nodiscard]] std::string dump() const
    {
        std::string out;
        out += "NodeFactory: " + std::to_string(nodes_.size()) + " nodes, "
             + std::to_string(dataTypes_.size()) + " data types, "
             + std::to_string(converters_.size()) + " converters\n";

        // Group nodes by category
        for (const auto& cat : categories()) {
            out += "\n  [" + cat + "]\n";
            for (const auto* reg : registeredNodes(cat)) {
                out += "    " + reg->typeName;
                if (reg->displayName != reg->typeName) {
                    out += " (" + reg->displayName + ")";
                }
                out += "  in:" + std::to_string(reg->inputPorts.size())
                     + " out:" + std::to_string(reg->outputPorts.size()) + "\n";
            }
        }

        if (!dataTypes_.empty()) {
            out += "\n  Data Types:\n";
            for (const auto& [_, info] : dataTypes_) {
                out += "    " + info.typeName;
                if (!info.category.empty()) out += " [" + info.category + "]";
                out += "\n";
            }
        }

        if (!converters_.empty()) {
            out += "\n  Converters:\n";
            for (const auto& [_, reg] : converters_) {
                out += "    " + dataTypeName(reg.sourceType) + " -> "
                     + dataTypeName(reg.targetType);
                if (!reg.description.empty()) out += " (" + reg.description + ")";
                out += "\n";
            }
        }

        return out;
    }

private:
    static uint64_t converterKey(TypeId from, TypeId to)
    {
        // Combine two TypeIds into a single uint64_t key.
        // TypeId is size_t; take lower 32 bits of each (adequate for uniqueness).
        return (static_cast<uint64_t>(from) << 32)
             | (static_cast<uint64_t>(to) & 0xFFFFFFFF);
    }

    std::unordered_map<std::string, NodeRegistration> nodes_;
    std::unordered_map<TypeId, DataTypeInfo> dataTypes_;
    std::unordered_map<uint64_t, ConverterRegistration> converters_;
};

// ═══════════════════════════════════════════════════════════════════════════
// VizModule — Base class for module-based registration
// ═══════════════════════════════════════════════════════════════════════════

class VizModule
{
public:
    virtual ~VizModule() = default;

    /// Module name (e.g., "Flow", "Volume").
    [[nodiscard]] virtual std::string name() const = 0;

    /// Human-readable description.
    [[nodiscard]] virtual std::string description() const = 0;

    /// Module version (for compatibility tracking).
    [[nodiscard]] virtual int version() const { return 1; }

    /// Register all node types, data types, and converters with the factory.
    virtual void registerAll(NodeFactory& factory) const = 0;
};

// ═══════════════════════════════════════════════════════════════════════════
// VizModuleRegistry — Manages loaded modules and provides a unified factory
// ═══════════════════════════════════════════════════════════════════════════

class VizModuleRegistry
{
public:
    /// Register a module.  Its types are immediately added to the factory.
    void registerModule(std::unique_ptr<VizModule> module)
    {
        module->registerAll(factory_);
        modules_.push_back(std::move(module));
    }

    /// Convenience: register and construct a module in one step.
    template <typename M, typename... Args>
    void registerModule(Args&&... args)
    {
        registerModule(std::make_unique<M>(std::forward<Args>(args)...));
    }

    /// Register all built-in modules.
    /// Call this once at startup to populate the factory with all
    /// standard node types, data types, and converters.
    void registerBuiltinModules();

    /// Access the unified factory (contains registrations from all modules).
    [[nodiscard]] NodeFactory& factory() { return factory_; }
    [[nodiscard]] const NodeFactory& factory() const { return factory_; }

    /// List of loaded modules.
    [[nodiscard]] const std::vector<std::unique_ptr<VizModule>>& modules() const
    {
        return modules_;
    }

    /// Dump information about all modules and the factory.
    [[nodiscard]] std::string dump() const
    {
        std::string out = "VizModuleRegistry: "
            + std::to_string(modules_.size()) + " modules\n";
        for (const auto& mod : modules_) {
            out += "  - " + mod->name() + " v" + std::to_string(mod->version())
                 + ": " + mod->description() + "\n";
        }
        out += "\n" + factory_.dump();
        return out;
    }

private:
    NodeFactory factory_;
    std::vector<std::unique_ptr<VizModule>> modules_;
};

} // namespace vis
