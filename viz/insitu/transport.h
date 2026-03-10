//
// Abstract transport interface for inter-process in-situ coupling.
//
// Defines the communication channel between a simulation process (writer)
// and a visualization process (reader).  Concrete implementations:
//   - SharedMemoryTransport — POSIX shm_open + mmap (same machine)
//   - NetworkServerTransport / NetworkClientTransport — TCP sockets (remote)
//
// The transport is bidirectional:
//   - Primary flow (sim → viz): serialized Snapshot messages
//   - Control flow (viz → sim): RequestSnapshot, Pause, Resume
//
// Both directions use the same send()/receive() interface.  The caller
// is responsible for distinguishing message types (snapshot vs control)
// via the serialization layer (snapshotSerialization.h).
//

#pragma once

#include <cstdint>
#include <vector>

namespace vis
{
    // ── Transport message ────────────────────────────────────────────

    /// Opaque byte buffer passed through a transport channel.
    /// Owns its memory.  Movable, not copyable (large payloads).
    struct TransportMessage
    {
        std::vector<uint8_t> data;

        [[nodiscard]] bool empty() const { return data.empty(); }
        [[nodiscard]] size_t size() const { return data.size(); }
    };

    // ── Transport status ─────────────────────────────────────────────

    /// Result of a send() or receive() operation.
    enum class TransportStatus : uint8_t
    {
        Ok,           ///< Operation completed successfully.
        WouldBlock,   ///< Non-blocking: no data available yet.
        Disconnected, ///< Peer has disconnected.
        Error         ///< Unrecoverable error (see errno / logs).
    };

    // ── Control message types ────────────────────────────────────────

    /// Control messages sent from visualization (reader) to simulation (writer).
    enum class TransportControlType : uint8_t
    {
        RequestSnapshot = 1,  ///< On-demand: viz requests an immediate snapshot.
        Pause           = 2,  ///< Pause periodic publishing.
        Resume          = 3,  ///< Resume periodic publishing.
    };

    // ── Abstract transport ───────────────────────────────────────────

    /// Abstract bidirectional transport channel for inter-process coupling.
    ///
    /// Implementations must be thread-safe for the intended usage pattern:
    /// one thread calls send(), a different thread may call receive().
    class Transport
    {
    public:
        virtual ~Transport() = default;

        /// Open the transport channel.
        /// For SharedMemory: creates or opens the shared memory region.
        /// For Network: connects (client) or accepts (server).
        /// @returns true on success.
        virtual bool open() = 0;

        /// Close the transport channel and release resources.
        virtual void close() = 0;

        /// Check if the transport is currently open.
        [[nodiscard]] virtual bool isOpen() const = 0;

        /// Send a message through the transport.
        /// Non-blocking for SharedMemory; may block briefly for Network.
        virtual TransportStatus send(TransportMessage message) = 0;

        /// Receive a message from the transport (non-blocking).
        /// Returns WouldBlock if no message is available.
        virtual TransportStatus receive(TransportMessage& out) = 0;
    };

}  // namespace vis
