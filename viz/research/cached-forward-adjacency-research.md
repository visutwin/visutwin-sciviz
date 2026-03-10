# Cached Forward Adjacency in Dataflow Graph Evaluation

## Eliminating O(V*E) Connection Scan in Dirty Propagation

**Date**: 2026-03-03
**Context**: VisuTwin Canvas `viz/networkEvaluator.h` optimization
**Scope**: Dataflow graph evaluation patterns across visualization frameworks

---

## 1. Problem Statement

The current `NetworkEvaluator` in `/Users/arnis/dev/visutwin/visutwin-canvas/viz/networkEvaluator.h`
has three hot paths that rebuild adjacency data structures from the flat `connections_` vector on
every invocation:

### 1.1 propagateDirty() -- Lines 594-628

```cpp
void propagateDirty(NodeId startId)
{
    // ...
    // Build forward adjacency for fast lookup
    // (Inline for simplicity; could cache if performance matters)
    std::unordered_map<NodeId, std::vector<NodeId>> forward;
    for (const auto& c : connections_) {                    // O(E) scan
        forward[c.source.nodeId].push_back(c.target.nodeId);
    }
    // BFS traversal: O(V + E)
    // ...
}
```

### 1.2 computeReachable() -- Lines 632-667

```cpp
std::unordered_set<NodeId> computeReachable() const
{
    // Build reverse adjacency
    std::unordered_map<NodeId, std::vector<NodeId>> reverse;
    for (const auto& c : connections_) {                    // O(E) scan
        reverse[c.target.nodeId].push_back(c.source.nodeId);
    }
    // BFS from sinks: O(V + E)
    // ...
}
```

### 1.3 evaluate() upstream-dirty check -- Lines 310-318

```cpp
for (const NodeId id : topoOrder_) {
    // ...
    bool upstreamDirty = false;
    for (const auto& c : connections_) {                    // O(E) scan per node
        if (c.target.nodeId == id) {
            auto srcIt = entries_.find(c.source.nodeId);
            if (srcIt != entries_.end() && srcIt->second.evaluatedThisFrame) {
                upstreamDirty = true;
                break;
            }
        }
    }
}
```

This last pattern is the worst offender: it scans all E connections for each of the V nodes in
topological order, yielding **O(V * E)** in the worst case. For a graph with 50 nodes and 200
connections, that is 10,000 comparisons per frame -- manageable but wasteful. For 500 nodes and
2,000 connections, it becomes 1,000,000 comparisons per frame, which is clearly unacceptable for
interactive visualization.

### 1.4 Summary of Current Complexity per evaluate() Call

| Operation                     | Current Cost | Target Cost | Called Per  |
|-------------------------------|-------------|-------------|-------------|
| `propagateDirty` adjacency    | O(E)        | O(1) amort. | Each invalidation |
| `computeReachable` adjacency  | O(E)        | O(1) amort. | Each evaluate() |
| Upstream-dirty check          | O(V * E)    | O(V + E)    | Each evaluate() |
| `rebuildTopology`             | O(V + E)    | O(V + E)    | On topo change |
| **Total per evaluate()**      | **O(V * E)**| **O(V + E)**| Each frame  |

---

## 2. How Major Visualization Frameworks Handle This

### 2.1 Inviwo -- Port-Level Adjacency (Source-Verified)

**Source**: `/Users/arnis/sources/visualization/inviwo/` (local codebase, 2026 release)

Inviwo's architecture avoids the adjacency-rebuild problem entirely by storing connections
**at the port level**, not in a central flat list:

**Outport** (outport.h, line 122):
```cpp
std::vector<Inport*> connectedInports_;
```

**Inport** (inport.h, line 169):
```cpp
std::vector<Outport*> connectedOutports_;
```

Each port maintains its own adjacency list. When a connection is created:
- `Inport::connectTo(Outport*)` adds to `connectedOutports_`
- `Outport::connectTo(Inport*)` adds to `connectedInports_`

**Forward adjacency** (finding downstream consumers of an outport) is O(1) lookup -- just read
`outport->getConnectedInports()`. **Backward adjacency** is equally O(1) via
`inport->getConnectedOutports()`.

**Dirty propagation** works through the port connections directly. When `Outport::invalidate()`
is called (triggered by `Processor::invalidate()`), it calls `invalidate()` on each connected
inport, which in turn invalidates its owning processor. The traversal is implicit: no separate
graph scan needed.

**Topological sort** (networkutils.cpp, `topologicalSortFiltered`) uses DFS post-order traversal
starting from sink processors, navigating through port connections:

```cpp
// From networkutils.h, lines 91-109 (traverseNetwork template)
if constexpr (D == TraversalDirection::Down) {
    for (auto port : processor->getOutports()) {
        for (auto connectedPort : port->getConnectedInports()) {
            if (connectionFilter(processor, port, connectedPort)) {
                traverseNetwork<D, V, Func>(state, connectedPort->getProcessor(), f,
                                            connectionFilter);
            }
        }
    }
}
```

**Adjacency maintenance cost**: O(1) per connection add/remove. The adjacency is always current
because ports maintain it directly.

**Key insight**: Inviwo uses a **distributed adjacency model** -- each node (via its ports) owns
a fragment of the adjacency list. There is no central connection registry that needs scanning.
The `ProcessorNetwork::connections_` set exists only for serialization and querying, never for
evaluation-time adjacency lookups.

**Topology invalidation**: The evaluator sets `needsSorting_ = true` when processors or
connections are added/removed (processornetworkevaluator.cpp, lines 171-193). The sorted list is
rebuilt lazily on the next evaluate() call. This is analogous to the `topoDirty_` flag in
NetworkEvaluator.

### 2.2 VTK -- Demand-Driven MTime Pipeline

**Source**: VTK GitHub (Kitware/VTK), vtkDemandDrivenPipeline.cxx

VTK takes a fundamentally different approach: instead of "dirty propagation," it uses
**demand-driven evaluation with monotonic timestamps (MTime)**.

**No explicit dirty propagation at all.** When a filter parameter changes, `Modified()` increments
the object's MTime (a global monotonic counter). No downstream notifications are sent.

**At evaluation time**, the pipeline walks **backwards** from the requested output:

```
// Pseudocode of VTK's NeedToExecuteData logic:
ComputePipelineMTime(output_port):
    mtime = this->algorithm->GetMTime()
    for each input connection:
        producer = get_producer(input)
        upstream_mtime = producer.ComputePipelineMTime()
        mtime = max(mtime, upstream_mtime)
    return mtime

NeedToExecuteData(output_port):
    pipeline_mtime = ComputePipelineMTime(output_port)
    return pipeline_mtime > output_data.GetUpdateTime()
```

**Adjacency tracking**: VTK stores connections through `vtkInformation` key-value maps.
Each input port has a `PRODUCER` key pointing to the upstream executive and port. Each output
port has `CONSUMERS` keys pointing to downstream connections. This is similar to Inviwo's
distributed approach.

**Complexity**: `ComputePipelineMTime` traverses the full upstream subgraph from the output --
O(V + E) per update request. However, since it only traverses reachable nodes and compares
timestamps rather than propagating state, it avoids redundant work when nothing has changed.

**Trade-off**: VTK sacrifices the "instant dirty notification" for simplicity. There is no
forward propagation at all. The cost is paid at query time, not at modification time. This
works well for batch processing but can be inefficient for interactive visualization where you
want to know immediately which nodes are dirty.

### 2.3 Houdini -- Micro-Node Dependencies with Extra Inputs

**Source**: SideFX HDK Documentation, Dependencies page

Houdini uses a sophisticated dependency tracking system with two key features:

1. **Static dependencies** follow network wires (like Inviwo's port connections)
2. **Dynamic dependencies ("extra inputs")** are declared at cook time via `addExtraInput()`

**Dirty propagation**: When a parameter changes, the system traverses all dependents and marks
them dirty. The traversal follows both static wire connections and dynamic extra inputs. Critical
implementation detail: **extra inputs are cleared after each dirty propagation**, requiring nodes
to re-declare them on every cook. This prevents stale dependencies from accumulating.

**Cook order**: The system dirties bottom-up through the graph, then cooks top-down. Forum
discussions from SideFX engineers confirm the two-phase approach: "dirtying sop nodes, traversing
bottom up through the graph setting states to understand what nodes need to be cooked, then
working top down to do the node cooking."

**Micro-nodes**: Houdini decomposes each OP_Node into multiple micro-nodes (parameter micro-node,
data micro-node, flags micro-node), enabling fine-grained dependency tracking. A downstream node
can depend on a specific aspect of an upstream node, not the entire node.

**Adjacency**: Each OP_Node maintains its dependency links directly (forward to dependents,
backward to dependencies). No central connection scan is needed for dirty propagation.

### 2.4 Blender -- DagNode with Child Adjacency List

**Source**: Blender Developer Wiki, Dependency Graph Implementation

Blender's dependency graph uses an explicit adjacency list representation:

```c
typedef struct DagNode {
    int color;              // WHITE=0, GRAY=1, BLACK=2 (DFS states)
    int DFS_dvtm;           // Discovery time
    int DFS_fntm;           // Finishing time
    struct DagAdjList *child;   // Forward adjacency list
    struct DagNode *next;       // Linked list of all nodes
} DagNode;

typedef struct DagAdjList {
    struct DagNode *node;       // Target node
    dag_rel_type type;          // Relationship type
    int count;                  // Parallel arc count
    struct DagAdjList *next;    // Next adjacency entry
} DagAdjList;
```

Each `DagNode` has a `child` pointer to a singly-linked list of `DagAdjList` entries
representing forward edges. This is a classic **per-node forward adjacency list**.

**Evaluation order**: `topo_sort_baselist()` performs topological sort using DFS with the
standard three-color marking (WHITE/GRAY/BLACK) and discovery/finishing times.

**Dirty propagation**: After a change, the system traverses the `child` adjacency list forward
to mark dependents as needing re-evaluation. The traversal is O(V + E) because the adjacency
is pre-built.

**Modern Blender (2.8+)**: Replaced the old DAG with a new "depsgraph" system using operation
nodes and ID nodes, with a more hierarchical structure. But the fundamental principle remains:
adjacency is stored at the node level, not in a central connection list.

### 2.5 Unreal Engine Niagara -- Stack-Based Evaluation

Niagara uses a different model from traditional dataflow graphs. Modules within an emitter
execute in a fixed stack order (top to bottom), and the dependency graph operates at the
emitter/system level rather than at the individual node level. Parameter bindings between
modules are resolved at compile time, not through runtime graph traversal.

### 2.6 Comparative Summary

| Framework       | Adjacency Storage        | Dirty Propagation     | Topo Sort         | Rebuild Cost     |
|-----------------|-------------------------|-----------------------|-------------------|------------------|
| **Inviwo**      | Per-port vectors         | Forward via ports     | DFS post-order    | O(1) per connect |
| **VTK**         | vtkInformation keys      | None (demand-driven)  | Implicit (demand) | O(1) per connect |
| **Houdini**     | Per-node + extra inputs  | Forward + dynamic     | Top-down cook     | O(1) per connect |
| **Blender**     | DagAdjList linked list   | Forward via children  | DFS 3-color       | O(1) per connect |
| **VisuTwin**    | Central `connections_`   | Rebuild per call      | Kahn's algorithm  | O(E) per call    |

**VisuTwin is the only system that rebuilds adjacency from a flat connection list on every
dirty propagation call.** Every other framework maintains pre-built adjacency at the
node or port level.

---

## 3. Forward Adjacency Caching Strategies

### 3.1 Strategy A: Cached Adjacency Maps (Minimal Change)

Add two persistent maps alongside `connections_`, rebuilt when `topoDirty_` is set:

```cpp
// Add to NetworkEvaluator private members:
std::unordered_map<NodeId, std::vector<NodeId>> adjForward_;   // src -> [dst]
std::unordered_map<NodeId, std::vector<NodeId>> adjReverse_;   // dst -> [src]
```

**Rebuild** in `rebuildTopology()` (already called when `topoDirty_` is set):

```cpp
void rebuildTopology()
{
    // ... existing Kahn's algorithm ...

    // Rebuild adjacency caches (reuse data computed for Kahn's)
    adjForward_.clear();
    adjReverse_.clear();
    for (const auto& c : connections_) {
        if (entries_.contains(c.source.nodeId) && entries_.contains(c.target.nodeId)) {
            adjForward_[c.source.nodeId].push_back(c.target.nodeId);
            adjReverse_[c.target.nodeId].push_back(c.source.nodeId);
        }
    }

    topoDirty_ = false;
}
```

**Eliminate all three hot-path scans**:

```cpp
// propagateDirty: use adjForward_ directly
void propagateDirty(NodeId startId)
{
    std::queue<NodeId> frontier;
    std::unordered_set<NodeId> visited;

    auto markAndEnqueue = [&](NodeId id) {
        if (visited.contains(id)) return;
        visited.insert(id);
        if (auto it = entries_.find(id); it != entries_.end())
            it->second.dirty = true;
        frontier.push(id);
    };

    markAndEnqueue(startId);
    while (!frontier.empty()) {
        const NodeId id = frontier.front();
        frontier.pop();
        if (auto it = adjForward_.find(id); it != adjForward_.end()) {
            for (const NodeId downstream : it->second)
                markAndEnqueue(downstream);
        }
    }
}

// computeReachable: use adjReverse_ directly
std::unordered_set<NodeId> computeReachable() const
{
    std::unordered_set<NodeId> reachable;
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
        if (auto it = adjReverse_.find(id); it != adjReverse_.end()) {
            for (const NodeId upstream : it->second) {
                if (!reachable.contains(upstream)) {
                    reachable.insert(upstream);
                    frontier.push(upstream);
                }
            }
        }
    }
    return reachable;
}

// evaluate() upstream-dirty check: use adjReverse_ instead of linear scan
for (const NodeId id : topoOrder_) {
    // ...
    bool upstreamDirty = false;
    if (auto it = adjReverse_.find(id); it != adjReverse_.end()) {
        for (const NodeId upstream : it->second) {
            auto srcIt = entries_.find(upstream);
            if (srcIt != entries_.end() && srcIt->second.evaluatedThisFrame) {
                upstreamDirty = true;
                break;
            }
        }
    }
    // ...
}
```

**Costs**:
- Memory: O(E) total for both maps (same as the connections_ vector)
- Rebuild: O(E) when topology changes (already paid in `rebuildTopology`)
- Per-invalidation: O(V_reachable + E_reachable) -- only traverses the affected subgraph
- Per-evaluate: O(V + E) total -- each connection checked at most once across all nodes

**This is the recommended approach.** It requires minimal code changes (add two maps, modify
three methods) and eliminates all O(V*E) behavior.

### 3.2 Strategy B: Per-Node Adjacency (Inviwo-Style)

Store adjacency directly in `NodeEntry`:

```cpp
struct NodeEntry
{
    std::shared_ptr<DataflowNode> node;
    std::string name;

    // Adjacency (maintained incrementally)
    std::vector<NodeId> downstream;   // Forward: nodes that read from this node
    std::vector<NodeId> upstream;     // Reverse: nodes that this node reads from

    // ... rest of fields ...
};
```

Update adjacency in `connect()` and `disconnect()`:

```cpp
void connect(NodeId srcNode, uint32_t srcPort, NodeId dstNode, uint32_t dstPort)
{
    // ... existing connection logic ...

    // Incremental adjacency update
    auto srcIt = entries_.find(srcNode);
    auto dstIt = entries_.find(dstNode);
    if (srcIt != entries_.end() && dstIt != entries_.end()) {
        srcIt->second.downstream.push_back(dstNode);
        dstIt->second.upstream.push_back(srcNode);
    }
}

void disconnect(NodeId dstNode, uint32_t dstPort)
{
    // Find the connection being removed
    for (auto it = connections_.begin(); it != connections_.end(); ) {
        if (it->target.nodeId == dstNode && it->target.port == dstPort) {
            NodeId srcNode = it->source.nodeId;

            // Incremental adjacency removal
            if (auto srcIt = entries_.find(srcNode); srcIt != entries_.end())
                std::erase(srcIt->second.downstream, dstNode);
            if (auto dstIt = entries_.find(dstNode); dstIt != entries_.end())
                std::erase(dstIt->second.upstream, srcNode);

            // ... existing disconnect logic ...
        }
    }
}
```

**Costs**:
- Memory: O(E) distributed across nodes
- Connection add: O(1) amortized (vector push_back)
- Connection remove: O(degree) for std::erase on small vectors
- Dirty propagation: O(V_reachable + E_reachable) with no rebuild step

**Trade-off vs Strategy A**: Slightly more complex to maintain (must update adjacency in every
connect/disconnect path, including `removeNode()`), but eliminates even the O(E) rebuild when
topology changes. For graphs that change topology frequently (interactive editor), this is
better. For graphs that change rarely (batch visualization), the difference is negligible.

**Complication**: Multiple connections between the same pair of nodes (e.g., node A feeds both
port 0 and port 1 of node B) must not create duplicate entries in the adjacency lists, or
removal becomes ambiguous. Solutions: (a) use a counted multiset, (b) deduplicate on insertion,
or (c) store at port granularity.

### 3.3 Strategy C: Compressed Sparse Row (CSR) Representation

For very large graphs (1000+ nodes), CSR provides better cache locality than hash maps:

```cpp
struct CSRAdjacency
{
    // Forward adjacency
    std::vector<uint32_t> fwdRowPtr;     // Size: V+1. fwdRowPtr[i]..fwdRowPtr[i+1] = neighbors of node i
    std::vector<NodeId>   fwdColIdx;     // Size: E. Packed neighbor indices

    // Reverse adjacency
    std::vector<uint32_t> revRowPtr;     // Size: V+1
    std::vector<NodeId>   revColIdx;     // Size: E

    // Node ID -> row index mapping (since NodeIds may be sparse)
    std::unordered_map<NodeId, uint32_t> nodeToRow;
    std::vector<NodeId> rowToNode;
};
```

CSR packs all neighbor lists into a single contiguous array, with an offset array indicating
where each node's neighbors begin. This gives:
- O(V + E) memory
- Excellent cache performance during BFS (sequential memory access)
- O(V + E) rebuild cost (same as hash map, but with better constants)
- No incremental update (must rebuild on topology change)

**When to use**: Only justified for graphs >500 nodes where cache performance dominates.
For typical visualization dataflow graphs (5-50 nodes), the overhead of the CSR rebuild and
the indirection through `nodeToRow` outweighs the cache benefit.

**Verdict**: Overkill for VisuTwin's use case. CSR is the standard for GPU graph algorithms
and very large graphs, but visualization dataflow graphs are too small to benefit.

### 3.4 Recommendation: Strategy A (Cached Maps)

Strategy A is recommended because:
1. **Minimal code change**: Add two member variables, modify `rebuildTopology()`, and simplify
   three methods.
2. **No new invariants**: The maps are rebuilt whenever `topoDirty_` triggers, using the exact
   same rebuild path already established.
3. **Already partially present**: The `rebuildTopology()` method already builds `adjForward`
   locally for Kahn's algorithm -- it just discards it afterward.
4. **No duplicate-edge complexity**: The `adjForward_` map naturally handles duplicates because
   it is rebuilt from the authoritative `connections_` list.

---

## 4. Dirty Propagation Algorithms

### 4.1 BFS Forward Propagation (Current Approach -- Correct)

The current BFS approach in `propagateDirty()` is algorithmically correct:

```
BFS-DIRTY(startNode, adjForward):
    queue = [startNode]
    visited = {startNode}
    mark startNode dirty
    while queue not empty:
        node = dequeue()
        for each downstream in adjForward[node]:
            if downstream not in visited:
                mark downstream dirty
                visited.add(downstream)
                enqueue(downstream)
```

**Complexity**: O(V_reachable + E_reachable) where V_reachable and E_reachable are the nodes
and edges reachable from startNode.

**Correctness**: BFS guarantees every reachable node is visited exactly once. The order does
not matter for dirty marking (we only need to visit, not process in order).

**Why BFS over DFS**: For dirty marking, both are equivalent in correctness and complexity.
BFS has slightly better cache behavior for wide graphs (common in visualization: a source
feeds many consumers). DFS has lower memory overhead (stack instead of queue) but risks
stack overflow for deep chains.

### 4.2 Topological Sort-Based Evaluation (Current Approach -- Correct)

The current approach uses Kahn's algorithm for topological sort, then evaluates in that order.
This is the standard approach used by Inviwo, Blender, and effectively by VTK (which uses
DFS post-order, equivalent to reverse topological sort).

**Kahn's algorithm**: O(V + E) using in-degree counting and a ready queue.
**DFS post-order**: O(V + E) using recursive DFS with finishing-time ordering.

Both are correct. Kahn's is preferred for the NetworkEvaluator because:
- It naturally detects cycles (nodes with remaining in-degree after algorithm completes)
- It produces a stable order (deterministic for the same graph)
- It avoids recursion depth issues

### 4.3 Incremental Evaluation (Current Approach -- Partially Implemented)

The current evaluator already implements incremental evaluation:
1. **Lazy evaluation**: Only nodes reachable from sinks are evaluated (via `computeReachable()`)
2. **Dirty tracking**: Only dirty nodes are evaluated (via `entry.dirty` flag)
3. **Version-based change detection**: Nodes that forget to call `invalidate()` are caught via
   `nodeVersion()` comparison

**Missing optimization**: The current evaluator recomputes `computeReachable()` on every
`evaluate()` call, even when the graph topology has not changed. The reachable set only changes
when:
- A sink is added or removed
- A connection is added or removed
- A node is added or removed

All of these already set `topoDirty_ = true`. Therefore, the reachable set should be cached
alongside `topoOrder_` and only rebuilt when `topoDirty_` is set.

### 4.4 Cycle Detection

The current implementation correctly detects cycles via Kahn's algorithm: if the topological
order does not include all nodes, the remaining nodes form cycles. The cyclic nodes are appended
to the order for best-effort evaluation.

**Inviwo** handles cycles similarly: `topologicalSortFiltered` uses DFS post-order, which
naturally handles cycles through the visited-state set. Cyclic processors are simply not
evaluated (they never become "ready").

**VTK** prevents cycles at connection time: `canConnect()` checks would reject a connection
that creates a cycle.

**Recommendation**: The current approach is fine. For strictness, consider rejecting cyclic
connections at `connect()` time (like VTK) rather than allowing them and handling the
consequences at evaluation time.

---

## 5. Complexity Analysis

### 5.1 The O(V * E) Problem

The current `evaluate()` method has an inner loop that, for each node in topological order,
scans all connections to find upstream connections:

```cpp
for (const NodeId id : topoOrder_) {           // O(V) iterations
    // ...
    for (const auto& c : connections_) {         // O(E) per iteration
        if (c.target.nodeId == id) { ... }
    }
}
```

This is equivalent to an **adjacency matrix lookup implemented via linear scan**, which is
the worst of both worlds: O(V * E) time with O(E) space.

For context:
- **Adjacency matrix**: O(V^2) space, O(V) lookup per node, O(V^2) total
- **Adjacency list**: O(V + E) space, O(degree) lookup per node, O(V + E) total
- **Linear scan of edge list**: O(E) space, O(E) lookup per node, O(V * E) total

### 5.2 Target Complexity: O(V + E)

With cached adjacency lists, every operation in `evaluate()` becomes O(V + E):

| Operation                | Current    | With Cache |
|--------------------------|------------|------------|
| Version check            | O(V)       | O(V)       |
| Dirty propagation (each) | O(E) build + O(V+E) BFS | O(V_r + E_r) BFS only |
| Reachable computation    | O(E) build + O(V+E) BFS | O(V+E) BFS only (cached when topo clean) |
| Evaluation loop          | O(V * E)   | O(V + E)   |
| **Total per frame**      | **O(V * E)** | **O(V + E)** |

### 5.3 Amortized Cost of Adjacency Maintenance

**Strategy A (rebuild with topology)**:
- Rebuild cost: O(E) when topology changes
- Topology changes: proportional to user edits (add/remove node/connection)
- Amortized over evaluate() calls: O(E/F) where F = frames between topology changes
- For interactive visualization: F >> 1, so amortized cost is negligible

**Strategy B (incremental per-node)**:
- Cost per connection add: O(1) amortized
- Cost per connection remove: O(degree of affected nodes)
- No rebuild needed
- Strictly better than Strategy A, but more complex to maintain

### 5.4 Space Overhead

Both strategies add O(E) storage for adjacency. For typical visualization graphs:

| Graph Size    | Nodes | Edges | connections_ | adjForward_ + adjReverse_ | Overhead |
|---------------|-------|-------|-------------|--------------------------|----------|
| Small         | 10    | 15    | 240 B       | ~600 B                   | +250%    |
| Medium        | 50    | 100   | 1.6 KB      | ~4 KB                    | +250%    |
| Large         | 200   | 500   | 8 KB        | ~20 KB                   | +250%    |
| Very Large    | 1000  | 3000  | 48 KB       | ~120 KB                  | +250%    |

The ~2.5x memory overhead is negligible in all cases. Even the "very large" case adds only
~120 KB, which is trivial compared to the data flowing through the graph (volumes, meshes,
field data).

---

## 6. Additional Optimizations

### 6.1 Cache the Reachable Set

The reachable set from `computeReachable()` only changes when topology or sinks change.
Cache it alongside `topoOrder_`:

```cpp
// Add to private members:
std::unordered_set<NodeId> reachableCache_;

// In rebuildTopology():
void rebuildTopology()
{
    // ... existing code ...
    reachableCache_ = computeReachable();
    topoDirty_ = false;
}

// In addSink/removeSink: also invalidate
void addSink(NodeId id, uint32_t portIdx = 0)
{
    sinks_[id].insert(portIdx);
    topoDirty_ = true;  // or separate flag: reachableDirty_
}
```

This saves one O(V + E) BFS per `evaluate()` call in the steady state.

### 6.2 Eliminate the evaluatedThisFrame Scan

The current evaluate() tracks `evaluatedThisFrame` per node, then scans upstream connections
to check if any upstream was re-evaluated. With cached adjacency, this becomes:

```cpp
// Replace the entire upstream-dirty check with:
// After evaluating a node, propagate evaluatedThisFrame to its downstream:

for (const NodeId id : topoOrder_) {
    auto& entry = entries_[id];
    if (!entry.reachable) continue;

    // A node needs evaluation if:
    // (a) it was marked dirty by invalidation or version bump, OR
    // (b) any of its upstream nodes was evaluated this frame
    if (!entry.dirty && !entry.upstreamEvaluatedThisFrame) {
        entry.evaluatedThisFrame = false;
        continue;
    }

    // ... evaluate ...
    entry.evaluatedThisFrame = true;

    // Propagate to downstream nodes
    if (auto it = adjForward_.find(id); it != adjForward_.end()) {
        for (const NodeId downstream : it->second) {
            entries_[downstream].upstreamEvaluatedThisFrame = true;
        }
    }
}

// Clear flags for next call
for (auto& [id, entry] : entries_) {
    entry.evaluatedThisFrame = false;
    entry.upstreamEvaluatedThisFrame = false;
}
```

This pushes the "upstream was evaluated" information forward during the topological traversal,
eliminating the per-node backward lookup entirely. Each edge is visited at most once across
the entire evaluation loop: O(V + E) total.

### 6.3 Batch Invalidation

When multiple properties change in a single frame (e.g., user drags a slider that affects
several parameters), the current code calls `propagateDirty()` once per invalidation. If
5 upstream nodes are invalidated, that is 5 BFS traversals, potentially visiting the same
downstream nodes multiple times.

**Optimization**: Queue invalidations and process them in a single batch:

```cpp
void invalidate(NodeId id)
{
    pendingInvalidations_.push_back(id);
}

void flushInvalidations()
{
    if (pendingInvalidations_.empty()) return;
    ensureTopology();

    std::queue<NodeId> frontier;
    std::unordered_set<NodeId> visited;

    for (NodeId id : pendingInvalidations_) {
        if (!visited.contains(id)) {
            visited.insert(id);
            if (auto it = entries_.find(id); it != entries_.end())
                it->second.dirty = true;
            frontier.push(id);
        }
    }
    pendingInvalidations_.clear();

    // Single BFS for all invalidation roots
    while (!frontier.empty()) {
        const NodeId id = frontier.front();
        frontier.pop();
        if (auto it = adjForward_.find(id); it != adjForward_.end()) {
            for (const NodeId downstream : it->second) {
                if (!visited.contains(downstream)) {
                    visited.insert(downstream);
                    if (auto e = entries_.find(downstream); e != entries_.end())
                        e->second.dirty = true;
                    frontier.push(downstream);
                }
            }
        }
    }
}
```

Call `flushInvalidations()` at the start of `evaluate()`.

### 6.4 Thread Safety Considerations

For concurrent evaluation (parallel node processing), the adjacency cache introduces
shared state that must be protected:

**Read-only during evaluation**: If `adjForward_` and `adjReverse_` are only read during
`evaluate()` and only written during `rebuildTopology()`, then no locking is needed as long
as topology changes are serialized with evaluation. This is the typical pattern (edit on
main thread, evaluate in render loop).

**If concurrent topology changes and evaluation are needed**:
- Use `std::shared_mutex`: topology changes take exclusive lock, evaluation takes shared lock
- Or use a double-buffered approach: build new adjacency in a separate structure, swap
  atomically
- Or use read-copy-update (RCU): readers access old adjacency while writer builds new one

For VisuTwin's current single-threaded evaluation, no locking is needed.

**Future concurrent node evaluation**: If nodes are evaluated in parallel (e.g., independent
branches of the DAG evaluated on different threads), the `dirty` flag and `evaluatedThisFrame`
flag become shared mutable state. Solutions:
- Use `std::atomic<bool>` for these flags
- Evaluate each topological level in parallel (all nodes at the same level are independent)
- Use a work-stealing thread pool with dependency tracking

### 6.5 Memory Layout for Graph Traversal

For cache-coherent traversal, consider storing `NodeEntry` objects in a vector indexed by
topological order rather than an `unordered_map<NodeId, NodeEntry>`:

```cpp
// Current (hash map, poor cache locality during evaluation):
std::unordered_map<NodeId, NodeEntry> entries_;

// Alternative (vector, excellent cache locality during evaluation):
std::vector<NodeEntry> entries_;    // Indexed by internal dense ID
std::unordered_map<NodeId, uint32_t> idToIndex_;   // Sparse NodeId -> dense index
```

During `evaluate()`, iterating over `entries_` in topological order would access sequential
memory locations, giving excellent L1/L2 cache hit rates. The `unordered_map` version jumps
around memory unpredictably.

**However**: This optimization only matters for large graphs (100+ nodes). For the typical
5-50 node visualization graph, the entire entry set fits in L1 cache regardless of layout.

---

## 7. Recommended Implementation Plan

### Phase 1: Cached Adjacency Maps (Immediate, Minimal Change)

**Files to modify**: `viz/networkEvaluator.h` only

1. Add `adjForward_` and `adjReverse_` as private members
2. Populate them in `rebuildTopology()` (which already iterates `connections_`)
3. Replace the inline adjacency build in `propagateDirty()` with `adjForward_` lookup
4. Replace the inline adjacency build in `computeReachable()` with `adjReverse_` lookup
5. Replace the O(V*E) upstream check in `evaluate()` with the forward-propagation pattern
   from Section 6.2

**Estimated impact**: Eliminates all O(V*E) and O(E)-per-call behavior. Total evaluate()
drops from O(V*E) to O(V+E).

### Phase 2: Cache the Reachable Set

6. Cache `reachableCache_` in `rebuildTopology()`
7. Add `topoDirty_ = true` to `addSink()` and `removeSink()`
8. Use `reachableCache_` in `evaluate()` instead of calling `computeReachable()` every frame

**Estimated impact**: Saves one O(V+E) BFS per evaluate() call in steady state.

### Phase 3: Batch Invalidation (If Needed)

9. Add `pendingInvalidations_` vector and `flushInvalidations()` method
10. Change `invalidate()` to queue instead of immediately propagate
11. Call `flushInvalidations()` at the start of `evaluate()`

**Estimated impact**: Reduces redundant BFS traversals when multiple properties change per frame.

### Phase 4: Forward-Push evaluatedThisFrame (If Needed)

12. Replace backward upstream-dirty check with forward push during topological evaluation
13. Add `upstreamEvaluatedThisFrame` flag to NodeEntry

**Estimated impact**: Slightly cleaner code, marginally better constants.

---

## 8. References

### Visualization Framework Sources (Local)

- Inviwo ProcessorNetwork: `/Users/arnis/sources/visualization/inviwo/include/inviwo/core/network/processornetwork.h`
- Inviwo ProcessorNetworkEvaluator: `/Users/arnis/sources/visualization/inviwo/include/inviwo/core/network/processornetworkevaluator.h`
- Inviwo NetworkUtils (topological sort): `/Users/arnis/sources/visualization/inviwo/src/core/network/networkutils.cpp`
- Inviwo Outport (forward adjacency): `/Users/arnis/sources/visualization/inviwo/include/inviwo/core/ports/outport.h`
- Inviwo Inport (reverse adjacency): `/Users/arnis/sources/visualization/inviwo/include/inviwo/core/ports/inport.h`
- VisuTwin NetworkEvaluator: `/Users/arnis/dev/visutwin/visutwin-canvas/viz/networkEvaluator.h`

### Visualization Framework Sources (Web)

- VTK DemandDrivenPipeline: https://github.com/Kitware/VTK/blob/master/Common/ExecutionModel/vtkDemandDrivenPipeline.cxx
- VTK Pipeline Primer: https://www.kitware.com/a-vtk-pipeline-primer-part-1/
- Houdini HDK Dependencies: https://www.sidefx.com/docs/hdk/_h_d_k__op_basics__overview__dependencies.html
- Houdini SOP Cooking: https://www.sidefx.com/forum/topic/56569/
- Blender Dependency Graph Implementation: https://archive.blender.org/wiki/index.php/Dev:Source/Data_System/Dependency_Graph/Implementation/
- Blender Depsgraph Documentation: https://developer.blender.org/docs/features/core/depsgraph/

### Graph Algorithm References

- Kahn, A.B. (1962). "Topological sorting of large networks." Communications of the ACM 5(11):558-562.
- Tarjan, R.E. (1976). "Edge-disjoint spanning trees and depth-first search." Acta Informatica 6(2):171-185.
- Cormen, Leiserson, Rivest, Stein. "Introduction to Algorithms." Chapter 22: Elementary Graph Algorithms.

### Data Structure References

- CSR format for graph processing: https://www.researchgate.net/figure/CSR-format-example-a-The-example-graph-and-its-adjacency-list-b-CSR-representation_fig1_342373866
- Packed CSR for dynamic graphs: https://itshelenxu.github.io/files/papers/pcsr.pdf

---

## 9. Appendix: Complete Optimized NetworkEvaluator Sketch

The following shows the key methods after applying Phase 1 and Phase 2 optimizations.
Only the changed methods are shown; unchanged methods (addNode, removeNode, getNode, etc.)
remain identical.

```cpp
class NetworkEvaluator
{
    // ... (unchanged public interface) ...

private:
    // ── Topological sort + adjacency rebuild ─────────────────────────

    void rebuildTopology()
    {
        topoOrder_.clear();
        hasCycles_ = false;
        adjForward_.clear();
        adjReverse_.clear();

        // Build in-degree map and adjacency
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

        // Kahn's algorithm (unchanged)
        std::queue<NodeId> ready;
        for (const auto& [id, deg] : inDegree) {
            if (deg == 0) ready.push(id);
        }
        while (!ready.empty()) {
            const NodeId id = ready.front();
            ready.pop();
            topoOrder_.push_back(id);
            if (auto it = adjForward_.find(id); it != adjForward_.end()) {
                for (const NodeId neighbor : it->second) {
                    if (--inDegree[neighbor] == 0) ready.push(neighbor);
                }
            }
        }

        if (topoOrder_.size() != entries_.size()) {
            hasCycles_ = true;
            for (const auto& [id, _] : entries_) {
                if (std::find(topoOrder_.begin(), topoOrder_.end(), id) == topoOrder_.end()) {
                    topoOrder_.push_back(id);
                }
            }
        }

        // Cache reachable set
        reachableCache_ = computeReachable();

        topoDirty_ = false;
    }

    // ── Dirty propagation (uses cached adjForward_) ──────────────────

    void propagateDirty(NodeId startId)
    {
        std::queue<NodeId> frontier;
        std::unordered_set<NodeId> visited;

        auto markAndEnqueue = [&](NodeId id) {
            if (visited.contains(id)) return;
            visited.insert(id);
            if (auto it = entries_.find(id); it != entries_.end())
                it->second.dirty = true;
            frontier.push(id);
        };

        markAndEnqueue(startId);
        while (!frontier.empty()) {
            const NodeId id = frontier.front();
            frontier.pop();
            if (auto it = adjForward_.find(id); it != adjForward_.end()) {
                for (const NodeId downstream : it->second)
                    markAndEnqueue(downstream);
            }
        }
    }

    // ── Reachability (uses cached adjReverse_) ───────────────────────

    std::unordered_set<NodeId> computeReachable() const
    {
        std::unordered_set<NodeId> reachable;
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
            if (auto it = adjReverse_.find(id); it != adjReverse_.end()) {
                for (const NodeId upstream : it->second) {
                    if (!reachable.contains(upstream)) {
                        reachable.insert(upstream);
                        frontier.push(upstream);
                    }
                }
            }
        }
        return reachable;
    }

    // ── State ────────────────────────────────────────────────────────

    std::unordered_map<NodeId, NodeEntry> entries_;
    std::vector<Connection> connections_;
    std::unordered_map<NodeId, std::unordered_set<uint32_t>> sinks_;

    std::vector<NodeId> topoOrder_;
    std::unordered_map<NodeId, std::vector<NodeId>> adjForward_;   // NEW
    std::unordered_map<NodeId, std::vector<NodeId>> adjReverse_;   // NEW
    std::unordered_set<NodeId> reachableCache_;                    // NEW
    bool topoDirty_ = true;
    bool hasCycles_  = false;

    NodeId nextId_ = 0;
};
```

The `evaluate()` method's inner loop changes from:

```cpp
// OLD: O(E) scan per node = O(V*E) total
for (const auto& c : connections_) {
    if (c.target.nodeId == id) {
        auto srcIt = entries_.find(c.source.nodeId);
        if (srcIt != entries_.end() && srcIt->second.evaluatedThisFrame) {
            upstreamDirty = true;
            break;
        }
    }
}
```

to:

```cpp
// NEW: O(degree) per node = O(V+E) total
if (auto it = adjReverse_.find(id); it != adjReverse_.end()) {
    for (const NodeId upstream : it->second) {
        auto srcIt = entries_.find(upstream);
        if (srcIt != entries_.end() && srcIt->second.evaluatedThisFrame) {
            upstreamDirty = true;
            break;
        }
    }
}
```

Or, using the forward-push pattern from Section 6.2, eliminate the backward lookup entirely.
