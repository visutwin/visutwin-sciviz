// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Abstract transport interface for inter-process in-situ coupling.
//
// The channel between a simulation process (the writer) and a visualization process (the
// reader). Concrete implementations:
//   - SharedMemoryTransport — POSIX shm_open + mmap (same machine)
//   - NetworkServerTransport / NetworkClientTransport — TCP (same machine or across machines)
//
// A message is one of two kinds:
//   - Binary: a serialized snapshot (snapshotSerialization.h), simulation to visualization.
//   - Json: a JSON-RPC 2.0 message (rpc.h), either way: the visualization's requests and
//     notifications (requestSnapshot, pause, status, the simulation's own methods) and the
//     simulation's responses.
//
// Thread use: one thread may send while another receives; sends from several threads are
// serialized by the transport. interrupt() may be called from any thread to wake a blocked
// open() or receive() so its thread can be joined; close() then releases everything, from the
// thread that owns the transport, after that thread has stopped using it.
//

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vis
{
    /// What a message carries.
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

    /// Result of a send() or receive().
    enum class TransportStatus : uint8_t
    {
        Ok,           ///< Done.
        WouldBlock,   ///< Nothing to receive yet (or, for a send, no room yet): try again.
        Disconnected, ///< The peer went away (or a stalled peer timed out).
        Error         ///< Not open, a message too large, or a protocol violation; see lastError().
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

        /// Sends a message. May block briefly (TCP); never raises a signal.
        virtual TransportStatus send(TransportMessage message) = 0;

        /// Receives the next message without waiting: WouldBlock when there is none.
        virtual TransportStatus receive(TransportMessage& out) = 0;

        /// Why the last open, send or receive failed (empty when nothing has).
        [[nodiscard]] virtual std::string lastError() const { return {}; }
    };

}  // namespace vis
