#include "networkEvaluator.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <queue>

namespace vis
{

// ═══════════════════════════════════════════════════════════════════════════
// Node management
// ═══════════════════════════════════════════════════════════════════════════

NetworkEvaluator::NodeId NetworkEvaluator::addNode(
    std::shared_ptr<DataflowNode> node, std::string name)
{
    const NodeId id = nextId_++;
    NodeEntry entry;
    entry.node = std::move(node);
    entry.name = std::move(name);
    entries_[id] = std::move(entry);
    topoDirty_ = true;
    return id;
}

void NetworkEvaluator::removeNode(NodeId id)
{
    std::erase_if(connections_, [id](const Connection& c) {
        return c.source.nodeId == id || c.target.nodeId == id;
    });
    sinks_.erase(id);
    entries_.erase(id);
    pendingInvalidations_.erase(id);
    topoDirty_ = true;
}

DataflowNode* NetworkEvaluator::getNode(NodeId id) const
{
    auto it = entries_.find(id);
    return (it != entries_.end()) ? it->second.node.get() : nullptr;
}

std::shared_ptr<DataflowNode> NetworkEvaluator::getNodePtr(NodeId id) const
{
    auto it = entries_.find(id);
    return (it != entries_.end()) ? it->second.node : nullptr;
}

NetworkEvaluator::NodeId NetworkEvaluator::findNode(const std::string& name) const
{
    for (const auto& [id, entry] : entries_) {
        if (entry.name == name) return id;
    }
    return INVALID_NODE;
}

// ═══════════════════════════════════════════════════════════════════════════
// Connections
// ═══════════════════════════════════════════════════════════════════════════

void NetworkEvaluator::connect(NodeId srcNode, uint32_t srcPort,
                               NodeId dstNode, uint32_t dstPort)
{
    assert(srcNode != dstNode);

    // Remove any existing connection to this input port
    disconnect(dstNode, dstPort);

    Connection c;
    c.source = {srcNode, srcPort};
    c.target = {dstNode, dstPort};
    connections_.push_back(c);

    // Wire the data path via the node's virtual setInputNode()
    auto srcIt = entries_.find(srcNode);
    auto dstIt = entries_.find(dstNode);
    if (srcIt != entries_.end() && dstIt != entries_.end()) {
        dstIt->second.node->setInputNode(dstPort, srcIt->second.node);
    }

    topoDirty_ = true;
    invalidate(dstNode);
}

void NetworkEvaluator::disconnect(NodeId dstNode, uint32_t dstPort)
{
    auto it = std::remove_if(connections_.begin(), connections_.end(),
        [dstNode, dstPort](const Connection& c) {
            return c.target.nodeId == dstNode && c.target.port == dstPort;
        });

    if (it != connections_.end()) {
        connections_.erase(it, connections_.end());

        // Clear the data path
        auto dstIt = entries_.find(dstNode);
        if (dstIt != entries_.end()) {
            dstIt->second.node->setInputNode(dstPort, nullptr);
        }

        topoDirty_ = true;
        invalidate(dstNode);
    }
}

void NetworkEvaluator::disconnectOutput(NodeId srcNode, uint32_t srcPort)
{
    std::vector<Connection> toRemove;
    for (const auto& c : connections_) {
        if (c.source.nodeId == srcNode && c.source.port == srcPort) {
            toRemove.push_back(c);
        }
    }
    for (const auto& c : toRemove) {
        disconnect(c.target.nodeId, c.target.port);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Sink management
// ═══════════════════════════════════════════════════════════════════════════

void NetworkEvaluator::addSink(NodeId id, uint32_t portIdx)
{
    sinks_[id].insert(portIdx);
    reachableDirty_ = true;
}

void NetworkEvaluator::removeSink(NodeId id)
{
    sinks_.erase(id);
    reachableDirty_ = true;
}

// ═══════════════════════════════════════════════════════════════════════════
// Invalidation
// ═══════════════════════════════════════════════════════════════════════════

void NetworkEvaluator::invalidate(NodeId id)
{
    // Deferred: just record the root.  The downstream BFS happens once
    // in flushInvalidations() at the start of evaluate().
    pendingInvalidations_.insert(id);
}

void NetworkEvaluator::invalidateAll()
{
    for (auto& [id, entry] : entries_) {
        entry.dirty = true;
    }
    pendingInvalidations_.clear();  // all already dirty, nothing to propagate
}

// ═══════════════════════════════════════════════════════════════════════════
// Evaluation
// ═══════════════════════════════════════════════════════════════════════════

void NetworkEvaluator::evaluate(EvalContext& ctx)
{
    ensureTopology();
    ensureReachable();

    // ── Version-based change detection ───────────────────────────
    // Nodes that bumped their version since last evaluate() are added
    // to the pending set so they participate in the same batched BFS.
    for (auto& [id, entry] : entries_) {
        const uint64_t currentVersion = entry.node->nodeVersion();
        if (currentVersion != entry.lastSeenVersion) {
            entry.lastSeenVersion = currentVersion;
            pendingInvalidations_.insert(id);
        }
    }

    // ── Flush batched invalidations (single multi-source BFS) ────
    flushInvalidations();

    // ── Use cached reachable set (rebuilt only on topology/sink change) ──
    for (auto& [id, entry] : entries_) {
        entry.reachable = reachableCache_.contains(id);
    }

    // ── Evaluate dirty nodes in topological order ───────────────
    // Phase 4: forward-push pattern.  When a node evaluates, it pushes
    // inputEvaluated=true to all downstream neighbors via adjForward_.
    // This eliminates the per-node adjReverse_ backward scan.
    for (const NodeId id : topoOrder_) {
        auto it = entries_.find(id);
        if (it == entries_.end()) continue;

        auto& entry = it->second;

        // Skip if not reachable from any sink (lazy evaluation)
        if (!entry.reachable) continue;

        // inputEvaluated was forward-pushed by an upstream that evaluated
        if (!entry.dirty && !entry.inputEvaluated) {
            continue;
        }

        // Evaluate the node — call evaluate() for each output port
        const auto t0 = std::chrono::high_resolution_clock::now();

        const auto outputPorts = entry.node->outputPorts();
        entry.cachedOutputs.resize(outputPorts.size());
        for (uint32_t p = 0; p < static_cast<uint32_t>(outputPorts.size()); ++p) {
            entry.cachedOutputs[p] = entry.node->evaluate(p, ctx);
        }

        const auto t1 = std::chrono::high_resolution_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        entry.dirty = false;
        entry.stats.evaluationCount++;
        entry.stats.lastEvalTimeMs = ms;

        // Forward-push: notify all downstream neighbors that an input was evaluated
        if (auto fwdIt = adjForward_.find(id); fwdIt != adjForward_.end()) {
            for (const NodeId downstream : fwdIt->second) {
                auto dstIt = entries_.find(downstream);
                if (dstIt != entries_.end()) {
                    dstIt->second.inputEvaluated = true;
                }
            }
        }
    }

    // Clear inputEvaluated for next frame
    for (auto& [id, entry] : entries_) {
        entry.inputEvaluated = false;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Output access
// ═══════════════════════════════════════════════════════════════════════════

AnyData NetworkEvaluator::getOutput(NodeId id, uint32_t portIdx) const
{
    auto it = entries_.find(id);
    if (it == entries_.end()) return {};
    const auto& outs = it->second.cachedOutputs;
    if (portIdx >= outs.size()) return {};
    return outs[portIdx];
}

// ═══════════════════════════════════════════════════════════════════════════
// Diagnostics
// ═══════════════════════════════════════════════════════════════════════════

bool NetworkEvaluator::hasCycles() const
{
    ensureTopology();
    return hasCycles_;
}

const std::vector<NetworkEvaluator::NodeId>& NetworkEvaluator::evaluationOrder() const
{
    ensureTopology();
    return topoOrder_;
}

NetworkEvaluator::NodeStats NetworkEvaluator::getNodeStats(NodeId id) const
{
    auto it = entries_.find(id);
    if (it == entries_.end()) return {};
    const auto& e = it->second;
    return {
        e.name,
        e.stats.evaluationCount,
        e.stats.lastEvalTimeMs,
        e.dirty,
        e.reachable
    };
}

std::string NetworkEvaluator::dumpTopology() const
{
    ensureTopology();

    std::string out;
    out += "NetworkEvaluator: " + std::to_string(entries_.size()) + " nodes, "
         + std::to_string(connections_.size()) + " connections\n";

    if (hasCycles_) {
        out += "  WARNING: graph contains cycles!\n";
    }

    out += "  Evaluation order:\n";
    for (size_t i = 0; i < topoOrder_.size(); ++i) {
        const NodeId id = topoOrder_[i];
        auto it = entries_.find(id);
        if (it == entries_.end()) continue;
        const auto& e = it->second;
        out += "    [" + std::to_string(i) + "] id=" + std::to_string(id)
             + " \"" + e.name + "\""
             + (e.dirty ? " DIRTY" : " clean")
             + (e.reachable ? " reachable" : " unreachable");
        if (sinks_.contains(id)) out += " SINK";
        out += "\n";
    }

    out += "  Connections:\n";
    for (const auto& c : connections_) {
        auto srcIt = entries_.find(c.source.nodeId);
        auto dstIt = entries_.find(c.target.nodeId);
        const std::string srcName = (srcIt != entries_.end()) ? srcIt->second.name : "?";
        const std::string dstName = (dstIt != entries_.end()) ? dstIt->second.name : "?";
        out += "    " + srcName + "[" + std::to_string(c.source.port) + "]"
             + " -> " + dstName + "[" + std::to_string(c.target.port) + "]\n";
    }

    return out;
}

std::vector<NetworkEvaluator::NodeId> NetworkEvaluator::allNodeIds() const
{
    std::vector<NodeId> ids;
    ids.reserve(entries_.size());
    for (const auto& [id, _] : entries_) {
        ids.push_back(id);
    }
    return ids;
}

std::vector<NetworkEvaluator::ConnectionInfo> NetworkEvaluator::allConnections() const
{
    std::vector<ConnectionInfo> result;
    result.reserve(connections_.size());
    for (const auto& c : connections_) {
        result.push_back({c.source.nodeId, c.source.port,
                          c.target.nodeId, c.target.port});
    }
    return result;
}

std::vector<NetworkEvaluator::NodeId> NetworkEvaluator::allSinkIds() const
{
    std::vector<NodeId> result;
    for (const auto& [id, _] : sinks_) {
        result.push_back(id);
    }
    return result;
}

void NetworkEvaluator::clear()
{
    entries_.clear();
    connections_.clear();
    sinks_.clear();
    topoOrder_.clear();
    adjForward_.clear();
    adjReverse_.clear();
    reachableCache_.clear();
    pendingInvalidations_.clear();
    topoDirty_ = true;
    reachableDirty_ = false;
    hasCycles_ = false;
}

// ═══════════════════════════════════════════════════════════════════════════
// Internal helpers
// ═══════════════════════════════════════════════════════════════════════════

void NetworkEvaluator::ensureTopology() const
{
    if (!topoDirty_) return;
    const_cast<NetworkEvaluator*>(this)->rebuildTopology();
}

void NetworkEvaluator::ensureReachable() const
{
    if (!reachableDirty_) return;
    auto* self = const_cast<NetworkEvaluator*>(this);
    self->reachableCache_ = computeReachable();
    self->reachableDirty_ = false;
}

void NetworkEvaluator::rebuildTopology()
{
    topoOrder_.clear();
    hasCycles_ = false;

    // Rebuild cached adjacency maps alongside in-degree for Kahn's.
    // These persist across evaluate() calls — only rebuilt when
    // topoDirty_ is set (node/connection add/remove).
    adjForward_.clear();
    adjReverse_.clear();

    std::unordered_map<NodeId, int> inDegree;
    for (const auto& [id, _] : entries_) {
        inDegree[id] = 0;
    }

    for (const auto& c : connections_) {
        if (entries_.contains(c.source.nodeId) &&
            entries_.contains(c.target.nodeId))
        {
            inDegree[c.target.nodeId]++;
            adjForward_[c.source.nodeId].push_back(c.target.nodeId);
            adjReverse_[c.target.nodeId].push_back(c.source.nodeId);
        }
    }

    // Enqueue all nodes with in-degree 0
    std::queue<NodeId> ready;
    for (const auto& [id, deg] : inDegree) {
        if (deg == 0) {
            ready.push(id);
        }
    }

    while (!ready.empty()) {
        const NodeId id = ready.front();
        ready.pop();
        topoOrder_.push_back(id);

        if (auto it = adjForward_.find(id); it != adjForward_.end()) {
            for (const NodeId neighbor : it->second) {
                if (--inDegree[neighbor] == 0) {
                    ready.push(neighbor);
                }
            }
        }
    }

    // If not all nodes are in the order, there's a cycle
    if (topoOrder_.size() != entries_.size()) {
        hasCycles_ = true;
        // Add remaining nodes anyway (they'll be evaluated but
        // topological order is not guaranteed for the cyclic part)
        for (const auto& [id, _] : entries_) {
            if (std::find(topoOrder_.begin(), topoOrder_.end(), id) == topoOrder_.end()) {
                topoOrder_.push_back(id);
            }
        }
    }

    // Cache the reachable set (only changes when topology or sinks change).
    reachableCache_ = computeReachable();

    topoDirty_ = false;
    reachableDirty_ = false;
}

// ── Batch invalidation (Phase 3) ─────────────────────────────────────────
//
// Between evaluate() calls, invalidate() collects root node IDs into
// pendingInvalidations_.  At the start of evaluate(), version-bumped nodes
// are also added.  flushInvalidations() then performs a SINGLE multi-source
// BFS from all roots, marking each reachable node dirty.
//
// Benefit: if N nodes are invalidated between frames and their downstream
// cones overlap, the overlapping region is visited only once (vs. N times
// with per-call propagation).

void NetworkEvaluator::flushInvalidations()
{
    if (pendingInvalidations_.empty()) return;

    propagateDirtySet(pendingInvalidations_);
    pendingInvalidations_.clear();
}

void NetworkEvaluator::propagateDirtySet(const std::unordered_set<NodeId>& roots)
{
    std::queue<NodeId> frontier;
    std::unordered_set<NodeId> visited;

    // Seed the BFS from all root nodes at once.
    for (const NodeId root : roots) {
        if (visited.contains(root)) continue;
        visited.insert(root);
        auto it = entries_.find(root);
        if (it != entries_.end()) {
            it->second.dirty = true;
        }
        frontier.push(root);
    }

    // Single BFS using cached forward adjacency.
    while (!frontier.empty()) {
        const NodeId id = frontier.front();
        frontier.pop();

        if (auto it = adjForward_.find(id); it != adjForward_.end()) {
            for (const NodeId downstream : it->second) {
                if (visited.contains(downstream)) continue;
                visited.insert(downstream);
                auto entryIt = entries_.find(downstream);
                if (entryIt != entries_.end()) {
                    entryIt->second.dirty = true;
                }
                frontier.push(downstream);
            }
        }
    }
}

std::unordered_set<NetworkEvaluator::NodeId>
NetworkEvaluator::computeReachable() const
{
    std::unordered_set<NodeId> reachable;

    // BFS backward from sinks using cached reverse adjacency.
    std::queue<NodeId> frontier;
    for (const auto& [sinkId, _] : sinks_) {
        if (!reachable.contains(sinkId) && entries_.contains(sinkId)) {
            frontier.push(sinkId);
            reachable.insert(sinkId);
        }
    }

    while (!frontier.empty()) {
        const NodeId id = frontier.front();
        frontier.pop();

        if (auto revIt = adjReverse_.find(id); revIt != adjReverse_.end()) {
            for (const NodeId upstream : revIt->second) {
                if (!reachable.contains(upstream)) {
                    reachable.insert(upstream);
                    frontier.push(upstream);
                }
            }
        }
    }

    return reachable;
}

} // namespace vis
