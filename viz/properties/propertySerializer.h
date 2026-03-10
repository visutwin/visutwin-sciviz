//
// Serialization for visualization pipelines.
//
// Provides save/load of:
//   - Individual node properties (PropertyOwner → PropertyMap)
//   - Full network topology + property values (NetworkEvaluator → PipelineData)
//
// The serialization format is a simple text-based key-value representation
// that can be easily written to files or converted to JSON/XML.
//
// PropertyMap: ordered map of property identifier → serialized string value
//
// PipelineData: complete network state:
//   - Per-node: name, type, property values
//   - Connections: source port → destination port
//   - Sinks: which nodes are consumed externally
//
// Usage (single node):
//   auto map = PropertySerializer::serializeProperties(myOwner);
//   PropertySerializer::deserializeProperties(myOwner, map);
//
// Usage (full pipeline save/load):
//   PipelineData data = PropertySerializer::serializePipeline(network);
//   std::string text = PropertySerializer::pipelineToString(data);
//   // ... write to file ...
//   // ... read from file ...
//   PipelineData loaded = PropertySerializer::pipelineFromString(text);
//   PropertySerializer::deserializePipeline(network, loaded);
//

#pragma once

#include <algorithm>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../networkEvaluator.h"
#include "../factory/nodeFactory.h"
#include "property.h"

namespace vis
{

/// Ordered key-value map for property serialization.
using PropertyMap = std::vector<std::pair<std::string, std::string>>;

// ═══════════════════════════════════════════════════════════════════════════
// PipelineData — Complete serialized network state
// ═══════════════════════════════════════════════════════════════════════════

struct PipelineNodeData
{
    std::string name;           ///< Node name (from addNode).
    std::string type;           ///< Node type name (for factory reconstruction).
    PropertyMap properties;     ///< All serialized property values.
};

struct PipelineConnectionData
{
    std::string srcNode;
    uint32_t    srcPort = 0;
    std::string dstNode;
    uint32_t    dstPort = 0;
};

struct PipelineData
{
    std::vector<PipelineNodeData>       nodes;
    std::vector<PipelineConnectionData> connections;
    std::vector<std::string>            sinkNames;  ///< Names of sink nodes.
};

// ═══════════════════════════════════════════════════════════════════════════
// PropertySerializer
// ═══════════════════════════════════════════════════════════════════════════

class PropertySerializer
{
public:
    // ── Single-node serialization ────────────────────────────────────

    /// Serialize all properties of a PropertyOwner to a map.
    static PropertyMap serializeProperties(const PropertyOwner& owner)
    {
        PropertyMap map;
        for (const auto* prop : owner.properties()) {
            map.emplace_back(prop->identifier(), prop->serialize());
        }
        return map;
    }

    /// Deserialize properties from a map.  Only properties that exist
    /// in both the owner and the map are updated.
    static void deserializeProperties(PropertyOwner& owner, const PropertyMap& map)
    {
        for (const auto& [key, value] : map) {
            auto* prop = owner.getProperty(key);
            if (prop) {
                prop->deserialize(value);
            }
        }
    }

    // ── Full pipeline serialization ──────────────────────────────────

    /// Serialize the entire network (nodes + connections + sinks).
    /// Nodes must be PropertyOwners for their properties to be saved.
    /// If a NodeFactory is provided, factory type names are used (portable);
    /// otherwise falls back to typeid().name() (compiler-specific).
    static PipelineData serializePipeline(const NetworkEvaluator& net,
                                          const NodeFactory* factory = nullptr)
    {
        PipelineData data;

        // Build a nodeId → name map
        const auto allIds = net.allNodeIds();
        std::unordered_map<NetworkEvaluator::NodeId, std::string> idToName;
        for (const auto id : allIds) {
            const auto stats = net.getNodeStats(id);
            idToName[id] = stats.name;
        }

        // Build a reverse lookup: typeid hash → factory type name
        std::unordered_map<std::size_t, std::string> typeHashToName;
        if (factory) {
            for (const auto* reg : factory->registeredNodes()) {
                if (!reg->creator) continue;
                auto proto = reg->creator();
                if (proto) {
                    // Dereference once to a reference, then take typeid.
                    const DataflowNode& ref = *proto;
                    typeHashToName[typeid(ref).hash_code()] = reg->typeName;
                }
            }
        }

        // Serialize nodes
        for (const auto id : allIds) {
            PipelineNodeData nd;
            nd.name = idToName[id];

            // Try to get properties if the node is a PropertyOwner
            const auto* node = net.getNode(id);
            if (const auto* owner = dynamic_cast<const PropertyOwner*>(node)) {
                nd.properties = serializeProperties(*owner);
            }

            // Type name: prefer factory name, fall back to typeid
            const auto hashIt = typeHashToName.find(typeid(*node).hash_code());
            if (hashIt != typeHashToName.end()) {
                nd.type = hashIt->second;
            } else {
                nd.type = typeid(*node).name();
            }

            data.nodes.push_back(std::move(nd));
        }

        // Serialize connections
        for (const auto& conn : net.allConnections()) {
            PipelineConnectionData cd;
            auto srcIt = idToName.find(conn.srcNode);
            auto dstIt = idToName.find(conn.dstNode);
            if (srcIt != idToName.end() && dstIt != idToName.end()) {
                cd.srcNode = srcIt->second;
                cd.srcPort = conn.srcPort;
                cd.dstNode = dstIt->second;
                cd.dstPort = conn.dstPort;
                data.connections.push_back(cd);
            }
        }

        // Serialize sinks
        for (const auto sinkId : net.allSinkIds()) {
            auto nameIt = idToName.find(sinkId);
            if (nameIt != idToName.end()) {
                data.sinkNames.push_back(nameIt->second);
            }
        }

        return data;
    }

    /// Restore property values from serialized data.
    /// The network must already have nodes with matching names registered.
    static void deserializePipeline(NetworkEvaluator& net, const PipelineData& data)
    {
        for (const auto& nd : data.nodes) {
            const auto id = net.findNode(nd.name);
            if (id == NetworkEvaluator::INVALID_NODE) continue;

            auto* node = net.getNode(id);
            if (!node) continue;

            auto* owner = dynamic_cast<PropertyOwner*>(node);
            if (owner && !nd.properties.empty()) {
                deserializeProperties(*owner, nd.properties);
            }
        }
    }

    // ── Factory-based pipeline reconstruction ──────────────────────────

    /// Reconstruct a complete pipeline from serialized data using the factory.
    ///
    /// This creates nodes via the NodeFactory, registers them with the
    /// NetworkEvaluator, wires connections, restores property values,
    /// and marks sinks.
    ///
    /// Returns true if all nodes were successfully created.
    static bool reconstructPipeline(NetworkEvaluator& net,
                                    const NodeFactory& factory,
                                    const PipelineData& data)
    {
        net.clear();

        // 1. Create nodes and register them
        std::unordered_map<std::string, NetworkEvaluator::NodeId> nameToId;
        bool allCreated = true;

        for (const auto& nd : data.nodes) {
            auto node = factory.createNode(nd.type);
            if (!node) {
                allCreated = false;
                continue;
            }

            const auto id = net.addNode(std::move(node), nd.name);
            nameToId[nd.name] = id;

            // Restore properties
            auto* nodePtr = net.getNode(id);
            if (auto* owner = dynamic_cast<PropertyOwner*>(nodePtr)) {
                deserializeProperties(*owner, nd.properties);
            }
        }

        // 2. Wire connections
        for (const auto& c : data.connections) {
            auto srcIt = nameToId.find(c.srcNode);
            auto dstIt = nameToId.find(c.dstNode);
            if (srcIt != nameToId.end() && dstIt != nameToId.end()) {
                net.connect(srcIt->second, c.srcPort,
                            dstIt->second, c.dstPort);
            }
        }

        // 3. Mark sinks
        for (const auto& sinkName : data.sinkNames) {
            auto it = nameToId.find(sinkName);
            if (it != nameToId.end()) {
                net.addSink(it->second);
            }
        }

        return allCreated;
    }

    // ── Text format (INI-like) ───────────────────────────────────────

    /// Serialize PipelineData to a human-readable text format.
    ///
    /// Format:
    ///   [node:fieldGen]
    ///   type = VectorFieldGenerator3DNode
    ///   preset = Tornado
    ///   domainMin = -1 -1 -1
    ///
    ///   [node:seeds]
    ///   type = SeedPointGenerator3DNode
    ///   mode = Grid
    ///
    ///   [connections]
    ///   fieldGen:0 -> seeds:0
    ///   fieldGen:0 -> lines:0
    ///
    ///   [sinks]
    ///   lines
    ///
    static std::string pipelineToString(const PipelineData& data)
    {
        std::ostringstream out;

        // Nodes
        for (const auto& nd : data.nodes) {
            out << "[node:" << nd.name << "]\n";
            out << "type = " << nd.type << "\n";
            for (const auto& [key, value] : nd.properties) {
                out << key << " = " << value << "\n";
            }
            out << "\n";
        }

        // Connections
        if (!data.connections.empty()) {
            out << "[connections]\n";
            for (const auto& c : data.connections) {
                out << c.srcNode << ":" << c.srcPort
                    << " -> " << c.dstNode << ":" << c.dstPort << "\n";
            }
            out << "\n";
        }

        // Sinks
        if (!data.sinkNames.empty()) {
            out << "[sinks]\n";
            for (const auto& name : data.sinkNames) {
                out << name << "\n";
            }
            out << "\n";
        }

        return out.str();
    }

    /// Parse PipelineData from the text format produced by pipelineToString().
    static PipelineData pipelineFromString(const std::string& text)
    {
        PipelineData data;

        std::istringstream input(text);
        std::string line;

        enum class Section { None, Node, Connections, Sinks };
        Section section = Section::None;
        PipelineNodeData currentNode;
        bool hasCurrentNode = false;

        auto flushNode = [&]() {
            if (hasCurrentNode) {
                data.nodes.push_back(std::move(currentNode));
                currentNode = {};
                hasCurrentNode = false;
            }
        };

        while (std::getline(input, line)) {
            // Trim whitespace
            auto start = line.find_first_not_of(" \t\r\n");
            if (start == std::string::npos) continue;
            line = line.substr(start);
            if (line.empty()) continue;

            // Section header
            if (line.front() == '[') {
                auto end = line.find(']');
                if (end == std::string::npos) continue;
                std::string header = line.substr(1, end - 1);

                if (header.starts_with("node:")) {
                    flushNode();
                    currentNode.name = header.substr(5);
                    hasCurrentNode = true;
                    section = Section::Node;
                } else if (header == "connections") {
                    flushNode();
                    section = Section::Connections;
                } else if (header == "sinks") {
                    flushNode();
                    section = Section::Sinks;
                }
                continue;
            }

            switch (section) {
                case Section::Node: {
                    auto eq = line.find(" = ");
                    if (eq == std::string::npos) break;
                    std::string key = line.substr(0, eq);
                    std::string val = line.substr(eq + 3);
                    if (key == "type") {
                        currentNode.type = val;
                    } else {
                        currentNode.properties.emplace_back(key, val);
                    }
                    break;
                }

                case Section::Connections: {
                    // Parse "srcName:srcPort -> dstName:dstPort"
                    auto arrow = line.find(" -> ");
                    if (arrow == std::string::npos) break;

                    std::string srcStr = line.substr(0, arrow);
                    std::string dstStr = line.substr(arrow + 4);

                    PipelineConnectionData conn;
                    auto srcColon = srcStr.rfind(':');
                    if (srcColon != std::string::npos) {
                        conn.srcNode = srcStr.substr(0, srcColon);
                        try {
                            conn.srcPort = static_cast<uint32_t>(
                                std::stoul(srcStr.substr(srcColon + 1)));
                        } catch (...) {}
                    }

                    auto dstColon = dstStr.rfind(':');
                    if (dstColon != std::string::npos) {
                        conn.dstNode = dstStr.substr(0, dstColon);
                        try {
                            conn.dstPort = static_cast<uint32_t>(
                                std::stoul(dstStr.substr(dstColon + 1)));
                        } catch (...) {}
                    }

                    data.connections.push_back(conn);
                    break;
                }

                case Section::Sinks:
                    data.sinkNames.push_back(line);
                    break;

                default:
                    break;
            }
        }

        flushNode();
        return data;
    }
};

} // namespace vis
