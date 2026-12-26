// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Abstract channel between a simulation (writer) and a visualization (reader) process; see
// SharedMemoryTransport and NetworkServer/ClientTransport. Messages are binary snapshots or JSON-RPC.
// One thread may send while another receives; interrupt() from any thread wakes a blocked
// open()/receive(), then close() from the owning thread.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vis
{
    enum class MessageKind : uint8_t
    {
        Binary = 1,   ///< A serialized snapshot.
        Json = 2,     ///< A JSON-RPC 2.0 message (UTF-8 text).
    };

    /// One message through a transport. Owns its bytes; move it, large payloads are not copied.
    struct TransportMessage
    {
        MessageKind kind = MessageKind::Binary;
        std::vector<uint8_t> data;

        [[nodiscard]] bool empty() const { return data.empty(); }
        [[nodiscard]] size_t size() const { return data.size(); }

        [[nodiscard]] static TransportMessage text(const std::string& s)
        {
            return {MessageKind::Json, std::vector<uint8_t>(s.begin(), s.end())};
        }
        [[nodiscard]] std::string asText() const { return {data.begin(), data.end()}; }
    };

    enum class TransportStatus : uint8_t
    {
        Ok,
        WouldBlock,   ///< Nothing to receive (or no room to send) yet: try again.
        Disconnected, ///< The peer went away or timed out.
        Error         ///< See lastError().
    };

    /// A bidirectional channel between the two processes.
    class Transport
    {
    public:
        virtual ~Transport() = default;

        /// Opens the channel: creates or attaches the shared region, or connects (client) or
        /// accepts a client (server). False on failure, with lastError() saying why.
        virtual bool open() = 0;

        /// Releases the channel. Call it from the thread that owns the transport, once no other
        /// thread is inside it (interrupt() first, then join that thread).
        virtual void close() = 0;

        /// Wakes a thread blocked in open() or receive() on this transport, from any thread;
        /// they return as if disconnected. The transport is then closed for use.
        virtual void interrupt() {}

        [[nodiscard]] virtual bool isOpen() const = 0;

        /// Sends a message; Ok may mean only queued. A snapshot does not wait for a slow peer: one
        /// it has not taken yet is replaced by the next. Never raises a signal.
        virtual TransportStatus send(TransportMessage message) = 0;

        /// Memory of a snapshot this transport has finished sending, for the next one: a large new
        /// buffer costs more than filling it. Empty when there is none.
        [[nodiscard]] virtual std::vector<uint8_t> reuseBuffer() { return {}; }

        /// Receives the next message without waiting: WouldBlock when there is none.
        virtual TransportStatus receive(TransportMessage& out) = 0;

        /// Why the last open, send or receive failed (empty when nothing has).
        [[nodiscard]] virtual std::string lastError() const { return {}; }
    };

}  // namespace vis
