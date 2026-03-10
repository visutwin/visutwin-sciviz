//
// Inviwo-inspired network evaluator for the visualization dataflow graph.
//
// Replaces manual node evaluation with automatic dependency-driven execution:
//
//   1. Topological sort of the DAG
//      Kahn's algorithm produces a stable evaluation order.
//      Cycles are detected and reported.
//
//   2. Lazy evaluation
//      Only nodes whose outputs are consumed (directly or transitively by
//      a sink) are evaluated.  Source-only branches are skipped.
//
//   3. Invalidation propagation
//      When a property changes (bumpVersion()) or invalidate() is called,
//      the node and all downstream dependents are marked dirty.
//      Multiple invalidations between evaluate() calls are batched into a
//      single multi-source BFS (Phase 3).
//
//   4. Version-based change detection
//      DataflowNode::nodeVersion() is compared against the last-seen
//      version so that even nodes that forget to call invalidate() are
//      detected as stale.
//
// Usage:
//
//   NetworkEvaluator net;
//
//   auto fieldGen = std::make_shared<VectorFieldGenerator3DNode>();
//   auto seeds    = std::make_shared<SeedPointGenerator3DNode>();
//   auto lines    = std::make_shared<StreamLines3DNode>();
//
//   auto fgId = net.addNode(fieldGen, "fieldGen");
//   auto sdId = net.addNode(seeds,    "seeds");
//   auto lnId = net.addNode(lines,    "lines");
//
//   net.connect(fgId, 0, sdId, 0);   // field → seeds domain
//   net.connect(fgId, 0, lnId, 0);   // field → streamlines field input
//   net.connect(sdId, 0, lnId, 1);   // seeds → streamlines seed input
//
//   net.addSink(lnId, 0);            // we want the streamline output
//
//   EvalContext ctx;
//   net.evaluate(ctx);
//
//   AnyData result = net.getOutput(lnId, 0);
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "dataFlow.h"

namespace vis
{

/// Identifies a specific port on a specific node.
struct PortAddress
{
    uint32_t nodeId = ~uint32_t(0);
    uint32_t port   = 0;

    bool operator==(const PortAddress& o) const
    {
        return nodeId == o.nodeId && port == o.port;
    }
};

/// Hash for PortAddress (allows use as unordered_map key).
struct PortAddressHash
{
    std::size_t operator()(const PortAddress& pa) const
    {
        return std::hash<uint64_t>{}(
            (static_cast<uint64_t>(pa.nodeId) << 32) | pa.port);
    }
};

// ═══════════════════════════════════════════════════════════════════════════
// NetworkEvaluator
// ═══════════════════════════════════════════════════════════════════════════

class NetworkEvaluator
{
public:
    using NodeId = uint32_t;
    static constexpr NodeId INVALID_NODE = ~uint32_t(0);

    // ── Per-node statistics ──────────────────────────────────────────

    struct NodeStats
    {
        std::string name;
        uint64_t evaluationCount = 0;   ///< Total times evaluate() was called.
        double   lastEvalTimeMs  = 0.0; ///< Wall time of most recent evaluate().
        bool     dirty           = true;
        bool     reachable       = false; ///< Reachable from any sink.
    };

    /// Public connection descriptor for serialization / inspection.
    struct ConnectionInfo
    {
        NodeId   srcNode;
        uint32_t srcPort;
        NodeId   dstNode;
        uint32_t dstPort;
    };

    // ── Node management ──────────────────────────────────────────────

    /// Register a node with the evaluator.  Returns a stable NodeId.
    NodeId addNode(std::shared_ptr<DataflowNode> node, std::string name = "");

    /// Remove a node and all its connections.
    void removeNode(NodeId id);

    /// Access a node by id.
    DataflowNode* getNode(NodeId id) const;

    /// Access a node by id, cast to a specific type.
    template <typename T>
    T* getNodeAs(NodeId id) const { return dynamic_cast<T*>(getNode(id)); }

    /// Get the shared_ptr to a node.
    std::shared_ptr<DataflowNode> getNodePtr(NodeId id) const;

    /// Look up a node id by name.  Returns INVALID_NODE if not found.
    NodeId findNode(const std::string& name) const;

    // ── Connections ──────────────────────────────────────────────────

    /// Add a connection from src output port to dst input port.
    /// Also calls dst->setInputNode() to wire the data path.
    void connect(NodeId srcNode, uint32_t srcPort,
                 NodeId dstNode, uint32_t dstPort);

    /// Remove a connection to a specific input port.
    void disconnect(NodeId dstNode, uint32_t dstPort);

    /// Remove all connections from a specific output port.
    void disconnectOutput(NodeId srcNode, uint32_t srcPort);

    // ── Sink management ──────────────────────────────────────────────

    /// Mark a node as a sink — its outputs are consumed externally.
    /// Only nodes reachable from sinks will be evaluated.
    void addSink(NodeId id, uint32_t portIdx = 0);

    /// Remove a sink designation.
    void removeSink(NodeId id);

    /// Check if a node is a sink.
    bool isSink(NodeId id) const { return sinks_.contains(id); }

    // ── Invalidation ─────────────────────────────────────────────────

    /// Queue a node (and all its downstream dependents) for dirty marking.
    /// The actual BFS propagation is deferred until evaluate(), so multiple
    /// invalidations between frames are batched into one multi-source BFS.
    void invalidate(NodeId id);

    /// Mark every node dirty (immediate, no BFS needed).
    void invalidateAll();

    // ── Evaluation ───────────────────────────────────────────────────

    /// Evaluate the network.
    ///
    /// 1. Rebuilds topology if the graph structure changed.
    /// 2. Flushes batched invalidations (single multi-source BFS).
    /// 3. Detects version bumps on any node (added to same batch).
    /// 4. Evaluates dirty + reachable nodes in topological order.
    /// 5. Caches output data for getOutput() queries.
    void evaluate(EvalContext& ctx);

    // ── Output access ────────────────────────────────────────────────

    /// Get cached output data from a node's output port.
    /// Only valid after evaluate() has been called.
    AnyData getOutput(NodeId id, uint32_t portIdx) const;

    // ── Diagnostics ──────────────────────────────────────────────────

    /// Whether the graph contains cycles (detected during topological sort).
    bool hasCycles() const;

    /// Number of registered nodes.
    size_t nodeCount() const { return entries_.size(); }

    /// Number of connections.
    size_t connectionCount() const { return connections_.size(); }

    /// The most recent topological evaluation order.
    const std::vector<NodeId>& evaluationOrder() const;

    /// Get statistics for a specific node.
    NodeStats getNodeStats(NodeId id) const;

    /// Dump the network topology as a human-readable string (for debugging).
    std::string dumpTopology() const;

    /// Get all node IDs.
    std::vector<NodeId> allNodeIds() const;

    /// Get all connections (for serialization).
    std::vector<ConnectionInfo> allConnections() const;

    /// Get all sink node IDs.
    std::vector<NodeId> allSinkIds() const;

    /// Clear the entire network (all nodes, connections, sinks).
    void clear();

private:
    struct Connection
    {
        PortAddress source;
        PortAddress target;
    };

    struct NodeEntry
    {
        std::shared_ptr<DataflowNode> node;
        std::string name;

        // Dirty tracking
        bool dirty = true;
        bool inputEvaluated = false;  // forward-pushed by upstream when it evaluates
        uint64_t lastSeenVersion = 0;

        // Reachability (from sinks)
        bool reachable = false;

        // Cached outputs
        std::vector<AnyData> cachedOutputs;

        // Statistics
        NodeStats stats;
    };

    // ── Internal helpers ─────────────────────────────────────────────

    void ensureTopology() const;
    void ensureReachable() const;
    void rebuildTopology();
    void flushInvalidations();
    void propagateDirtySet(const std::unordered_set<NodeId>& roots);
    std::unordered_set<NodeId> computeReachable() const;

    // ── State ────────────────────────────────────────────────────────

    std::unordered_map<NodeId, NodeEntry> entries_;
    std::vector<Connection> connections_;
    std::unordered_map<NodeId, std::unordered_set<uint32_t>> sinks_;

    std::vector<NodeId> topoOrder_;
    bool topoDirty_      = true;
    bool reachableDirty_ = false;  // sink set changed, reachable cache stale
    bool hasCycles_      = false;

    // Cached adjacency maps — rebuilt in rebuildTopology(), reused by
    // flushInvalidations(), computeReachable(), and evaluate().
    std::unordered_map<NodeId, std::vector<NodeId>> adjForward_;   // src → [dst]
    std::unordered_map<NodeId, std::vector<NodeId>> adjReverse_;   // dst → [src]
    std::unordered_set<NodeId> reachableCache_;                    // backward from sinks

    // Batched invalidation — roots collected between evaluate() calls,
    // flushed as a single multi-source BFS at the start of evaluate().
    std::unordered_set<NodeId> pendingInvalidations_;

    NodeId nextId_ = 0;
};

} // namespace vis
