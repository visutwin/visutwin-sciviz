// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// TCP transport for in-situ coupling (POSIX sockets).
//
// Protocol 2 frame, little-endian header: [magic u32 'vtsn'][version u8 = 2][kind u8: 1 binary,
// 2 JSON][flags u16 = 0][length u64][payload]. The client opens with a `vtsn.hello` JSON-RPC
// request (protocol, role, token); a version mismatch is refused immediately.
// Guards: oversize frames are refused before allocating, stalled peers dropped after ioTimeoutMs,
// no SIGPIPE, loopback by default. The token is compared in constant time but sent in clear: use
// an SSH tunnel or VPN across untrusted networks. A protocol violation drops the connection
// (receive() reports Error once, then Disconnected).
// Snapshots are written by a thread of the connection's own, so a slow peer does not hold up the
// simulation: a snapshot still waiting is replaced by the next. JSON-RPC is never dropped.
// Protocol 1 ([magic][u32 length], no handshake; e.g. CAST-Twin's Kotlin publisher) is still
// accepted unless acceptLegacyClients is off or a token is set.
//
//   NetworkServerTransport server({.port = 9876, .token = "s3cret"});   // visualization
//   server.open();   // blocks until a client completes the handshake
//   NetworkClientTransport client({.host = "viz-host", .port = 9876, .token = "s3cret"});
//   client.open();   // within connectTimeoutMs
//

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include "rpc.h"
#include "transport.h"

namespace vis
{
    constexpr uint32_t kVtsnMagic = 0x6e737476;   ///< "vtsn", little-endian
    constexpr uint32_t kVtssMagicWire = 0x73737476;   ///< "vtss": a snapshot's first four bytes
    constexpr uint32_t kVtscMagicWire = 0x63737476;   ///< "vtsc": protocol 1's 8-byte control message
    constexpr size_t kLegacyHeaderBytes = 8;          ///< protocol 1: [magic u32][length u32]
    constexpr uint8_t kVtsnProtocol = 2;
    constexpr size_t kVtsnHeaderBytes = 16;

    struct NetworkConfig
    {
        /// Client: server name or address. Server: listen address; loopback by default,
        /// "0.0.0.0" or "::" for every interface.
        std::string host = "127.0.0.1";
        uint16_t port = 9876;          ///< Server: 0 picks a free port (see boundPort()).
        bool nodelay = true;           ///< TCP_NODELAY.
        std::string token;             ///< Shared secret the client must present; empty: none.
        uint64_t maxMessageBytes = 1ull << 30;   ///< Larger frames are refused (1 GiB).
        int connectTimeoutMs = 5000;   ///< Connecting and the handshake.
        int ioTimeoutMs = 30000;       ///< A frame stalled halfway for this long drops the peer.
        std::string role;              ///< Reported in the handshake ("simulation", "visualization").
        /// Server: also accept protocol-1 clients (no handshake, snapshots only; requestSnapshot,
        /// pause and resume map to 8-byte control messages). Never with a token.
        bool acceptLegacyClients = true;
    };

    namespace detail
    {
        inline void putLE(uint8_t* p, uint64_t v, const int bytes)
        {
            for (int i = 0; i < bytes; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
        }
        inline uint64_t getLE(const uint8_t* p, const int bytes)
        {
            uint64_t v = 0;
            for (int i = 0; i < bytes; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
            return v;
        }

        inline void encodeHeader(uint8_t out[kVtsnHeaderBytes], const MessageKind kind, const uint64_t length)
        {
            putLE(out, kVtsnMagic, 4);
            out[4] = kVtsnProtocol;
            out[5] = static_cast<uint8_t>(kind);
            putLE(out + 6, 0, 2);
            putLE(out + 8, length, 8);
        }

        inline int msLeft(const std::chrono::steady_clock::time_point deadline)
        {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
            return static_cast<int>(std::max<int64_t>(0, left.count()));
        }

        /// Waits until fd is readable (or writable); false on timeout, error, or interrupt.
        inline bool waitFor(const int fd, const short events, const int timeoutMs, const std::atomic<bool>* interrupted)
        {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
            for (;;) {
                if (interrupted && interrupted->load(std::memory_order_acquire)) return false;
                // In slices, so an interrupt is seen within 100 ms.
                const int slice = std::min(msLeft(deadline), 100);
                pollfd p{fd, events, 0};
                const int n = ::poll(&p, 1, slice);
                if (n > 0) return (p.revents & (events | POLLHUP | POLLERR)) != 0;
                if (n < 0 && errno != EINTR) return false;
                if (msLeft(deadline) == 0) return false;
            }
        }

        inline void noSigPipe([[maybe_unused]] const int fd)
        {
#ifdef SO_NOSIGPIPE
            int one = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        }

        inline constexpr int sendFlags()
        {
#ifdef MSG_NOSIGNAL
            return MSG_NOSIGNAL;
#else
            return 0;
#endif
        }

        /// All `len` bytes, waiting at most timeoutMs for each stretch of progress.
        inline bool sendAll(const int fd, const void* data, size_t len, const int timeoutMs)
        {
            const auto* p = static_cast<const uint8_t*>(data);
            while (len > 0) {
                const auto n = ::send(fd, p, len, sendFlags());
                if (n > 0) {
                    p += n;
                    len -= static_cast<size_t>(n);
                    continue;
                }
                if (n < 0 && errno == EINTR) continue;
                if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) && waitFor(fd, POLLOUT, timeoutMs, nullptr)) continue;
                return false;
            }
            return true;
        }

        /// All `len` bytes, waiting at most timeoutMs for each stretch of progress.
        inline bool recvAll(const int fd, void* data, size_t len, const int timeoutMs, const std::atomic<bool>* interrupted)
        {
            auto* p = static_cast<uint8_t*>(data);
            while (len > 0) {
                if (!waitFor(fd, POLLIN, timeoutMs, interrupted)) return false;
                const auto n = ::recv(fd, p, len, 0);
                if (n > 0) {
                    p += n;
                    len -= static_cast<size_t>(n);
                    continue;
                }
                if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
                return false;   // closed (0) or failed
            }
            return true;
        }

        /// A connected socket, closed when the last user lets go.
        struct Socket
        {
            explicit Socket(const int f) : fd(f) {}
            Socket(const Socket&) = delete;
            Socket& operator=(const Socket&) = delete;
            ~Socket() { ::close(fd); }
            const int fd;
            std::mutex writeMutex;   // frames from two threads never interleave
        };

        /// One protocol-2 frame, whole; false when the peer is gone or stalled.
        inline bool writeFrame(Socket& socket, const TransportMessage& m, const int timeoutMs)
        {
            uint8_t header[kVtsnHeaderBytes];
            encodeHeader(header, m.kind, m.size());
            const std::lock_guard lock(socket.writeMutex);
            return sendAll(socket.fd, header, sizeof(header), timeoutMs) &&
                   (m.empty() || sendAll(socket.fd, m.data.data(), m.size(), timeoutMs));
        }

        /// Writes one connection's frames on a thread of its own, in order. At most one snapshot
        /// waits: a newer one takes its place, behind the JSON queued meanwhile.
        /// Shut the socket down before destroying it, or the destructor waits for the frame being written.
        class FrameQueue
        {
        public:
            FrameQueue(std::shared_ptr<Socket> socket, const int timeoutMs)
                : socket_(std::move(socket)), timeoutMs_(timeoutMs), thread_([this] { run(); }) {}
            FrameQueue(const FrameQueue&) = delete;
            FrameQueue& operator=(const FrameQueue&) = delete;
            ~FrameQueue()
            {
                {
                    const std::lock_guard lock(mutex_);
                    stop_ = true;
                }
                changed_.notify_all();
                thread_.join();
            }

            /// Queues a message; false when the connection is lost. `replaced`: a snapshot was dropped for it.
            bool push(TransportMessage m, bool& replaced)
            {
                replaced = false;
                TransportMessage old;   // freed after the lock is released
                std::unique_lock lock(mutex_);
                if (m.kind == MessageKind::Json) {
                    // JSON is not dropped, so a peer that never reads it has to hold the sender up.
                    changed_.wait(lock, [&] {
                        return lost_ || jsonBytes_ == 0 || jsonBytes_ + m.size() <= kMaxQueuedJson;
                    });
                }
                if (lost_) return false;
                if (m.kind == MessageKind::Json) {
                    jsonBytes_ += m.size();
                } else if (const auto it = std::find_if(waiting_.begin(), waiting_.end(),
                               [](const auto& w) { return w.kind == MessageKind::Binary; }); it != waiting_.end()) {
                    old = std::move(*it);
                    waiting_.erase(it);
                    keep(old);
                    replaced = true;
                }
                waiting_.push_back(std::move(m));
                changed_.notify_all();
                return true;
            }

            [[nodiscard]] std::vector<uint8_t> reuseBuffer()
            {
                const std::lock_guard lock(mutex_);
                if (spares_.empty()) return {};
                auto buffer = std::move(spares_.back());
                spares_.pop_back();
                return buffer;
            }

            /// Waits until everything queued is written, or the connection is lost.
            void flush()
            {
                std::unique_lock lock(mutex_);
                changed_.wait(lock, [&] { return lost_ || (waiting_.empty() && !writing_); });
            }

            [[nodiscard]] bool lost() const
            {
                const std::lock_guard lock(mutex_);
                return lost_;
            }

        private:
            static constexpr size_t kMaxQueuedJson = 16u << 20;
            static constexpr size_t kMaxSpares = 2;   // a third is being filled, waiting or written

            void keep(TransportMessage& m)
            {
                if (m.kind == MessageKind::Binary && spares_.size() < kMaxSpares) spares_.push_back(std::move(m.data));
            }

            void run()
            {
                std::unique_lock lock(mutex_);
                for (;;) {
                    changed_.wait(lock, [&] { return stop_ || !waiting_.empty(); });
                    if (stop_) return;
                    TransportMessage m = std::move(waiting_.front());
                    waiting_.pop_front();
                    writing_ = true;
                    lock.unlock();
                    const bool written = writeFrame(*socket_, m, timeoutMs_);
                    const size_t json = m.kind == MessageKind::Json ? m.size() : 0;
                    if (json > 0) m = {};
                    lock.lock();
                    keep(m);
                    writing_ = false;
                    jsonBytes_ -= json;
                    lost_ = !written;
                    changed_.notify_all();
                    if (lost_) {
                        waiting_.clear();
                        return;
                    }
                }
            }

            const std::shared_ptr<Socket> socket_;
            const int timeoutMs_;
            mutable std::mutex mutex_;
            std::condition_variable changed_;
            std::deque<TransportMessage> waiting_;
            std::vector<std::vector<uint8_t>> spares_;   // of snapshots written or replaced
            size_t jsonBytes_ = 0;   // waiting or being written
            bool writing_ = false, lost_ = false, stop_ = false;
            std::thread thread_;     // last: it uses the members above
        };

        /// One connected TCP peer: framing, limits and the handshake.
        class Connection
        {
        public:
            Connection() = default;
            Connection(const Connection&) = delete;
            Connection& operator=(const Connection&) = delete;
            ~Connection() { reset(); }

            void adopt(const int fd, const NetworkConfig& config)
            {
                reset();
                auto socket = std::make_shared<Socket>(fd);
                noSigPipe(fd);
                if (config.nodelay) {
                    int one = 1;
                    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                }
                // Non-blocking: every wait is a poll with a timeout.
                ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
                legacy_.store(false);
                const std::lock_guard lock(socketMutex_);
                socket_ = std::move(socket);
            }

            /// Drops the socket. Threads still in send()/receive() are woken and it closes when the
            /// last of them leaves, so the descriptor's number is not reused under them.
            void reset()
            {
                std::shared_ptr<Socket> old;
                std::shared_ptr<FrameQueue> queue;
                {
                    const std::lock_guard lock(socketMutex_);
                    old = std::move(socket_);
                    queue = std::move(queue_);
                }
                if (old) ::shutdown(old->fd, SHUT_RDWR);   // before the queue goes: it wakes its thread
            }

            /// Waits until the queued messages are written, or the peer is gone or stalled.
            void flush() const
            {
                if (const auto q = queue()) q->flush();
            }

            /// The writing thread found the peer gone (or stalled).
            [[nodiscard]] bool lost() const
            {
                const auto q = queue();
                return q && q->lost();
            }

            /// Snapshots replaced by a newer one before they were written, over all connections.
            [[nodiscard]] uint64_t droppedSnapshots() const { return dropped_.load(std::memory_order_relaxed); }

            /// Wakes a thread blocked on this connection (it then sees a disconnect).
            void shutdown() const
            {
                if (const auto s = socket()) ::shutdown(s->fd, SHUT_RDWR);
            }

            [[nodiscard]] bool connected() const { return socket() != nullptr; }

            /// Protocol 1 framing from now on (a legacy client).
            void setLegacy(const bool legacy) { legacy_.store(legacy); }
            [[nodiscard]] bool legacy() const { return legacy_.load(); }

            /// The first `n` bytes waiting, left unread; false when fewer arrive within timeoutMs.
            bool peek(uint8_t* out, const size_t n, const int timeoutMs, const std::atomic<bool>* interrupted) const
            {
                const auto held = socket();
                const int fd = held ? held->fd : -1;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
                while (fd >= 0) {
                    const auto got = ::recv(fd, out, n, MSG_PEEK);
                    if (got >= static_cast<ssize_t>(n)) return true;
                    if (got == 0) return false;   // closed
                    if (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return false;
                    if (msLeft(deadline) == 0) return false;
                    if (!waitFor(fd, POLLIN, std::min(msLeft(deadline), 20), interrupted)) {
                        if (interrupted && interrupted->load()) return false;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                return false;
            }

            /// A snapshot is only queued here, and so is everything after the first one.
            TransportStatus send(TransportMessage m, const NetworkConfig& config, std::string& error)
            {
                const auto held = socket();   // keeps the descriptor open across a reset()
                const int fd = held ? held->fd : -1;
                if (fd < 0) {
                    error = "not connected";
                    return TransportStatus::Error;
                }
                if (m.size() > config.maxMessageBytes) {
                    error = "message of " + std::to_string(m.size()) + " bytes exceeds the limit of " +
                            std::to_string(config.maxMessageBytes);
                    return TransportStatus::Error;
                }
                if (legacy_.load()) return sendLegacy(*held, m, config, error);
                std::shared_ptr<FrameQueue> queue;
                {
                    const std::lock_guard lock(socketMutex_);
                    if (m.kind == MessageKind::Binary && !queue_ && socket_ == held) {
                        queue_ = std::make_shared<FrameQueue>(held, config.ioTimeoutMs);
                    }
                    if (socket_ == held) queue = queue_;
                }
                bool replaced = false;
                const bool sent = queue ? queue->push(std::move(m), replaced) : writeFrame(*held, m, config.ioTimeoutMs);
                if (replaced) dropped_.fetch_add(1, std::memory_order_relaxed);
                if (!sent) {
                    error = kLost;
                    return TransportStatus::Disconnected;
                }
                return TransportStatus::Ok;
            }

            /// The next frame: WouldBlock when nothing has arrived, else waits for the whole of it
            /// (at most ioTimeoutMs for each stretch). `waitMs` > 0 first waits that long for one.
            TransportStatus receive(TransportMessage& out, const NetworkConfig& config, std::string& error,
                const std::atomic<bool>* interrupted, const int waitMs = 0)
            {
                const auto held = socket();
                const int fd = held ? held->fd : -1;
                if (fd < 0) {
                    error = "not connected";
                    return TransportStatus::Disconnected;
                }
                if (!waitFor(fd, POLLIN, waitMs, interrupted)) {
                    if (interrupted && interrupted->load()) return TransportStatus::Disconnected;
                    return TransportStatus::WouldBlock;
                }
                if (legacy_.load()) return receiveLegacy(fd, out, config, error, interrupted);
                uint8_t header[kVtsnHeaderBytes];
                if (!recvAll(fd, header, sizeof(header), config.ioTimeoutMs, interrupted)) {
                    error = "peer disconnected (or stalled) in a frame header";
                    reset();
                    return TransportStatus::Disconnected;
                }
                const uint32_t magic = static_cast<uint32_t>(getLE(header, 4));
                const uint8_t version = header[4];
                const uint8_t kind = header[5];
                const uint64_t length = getLE(header + 8, 8);
                if (magic != kVtsnMagic || version != kVtsnProtocol ||
                    (kind != static_cast<uint8_t>(MessageKind::Binary) && kind != static_cast<uint8_t>(MessageKind::Json))) {
                    error = magic != kVtsnMagic ? "not a vtsn frame"
                          : version != kVtsnProtocol ? "peer speaks vtsn protocol " + std::to_string(version) + ", this side " +
                                                       std::to_string(kVtsnProtocol)
                          : "unknown frame kind " + std::to_string(kind);
                    reset();   // the stream cannot be resynchronized
                    return TransportStatus::Error;
                }
                if (length > config.maxMessageBytes) {
                    error = "frame of " + std::to_string(length) + " bytes exceeds the limit of " +
                            std::to_string(config.maxMessageBytes);
                    reset();
                    return TransportStatus::Error;
                }
                out.kind = static_cast<MessageKind>(kind);
                out.data.resize(static_cast<size_t>(length));
                if (length > 0 && !recvAll(fd, out.data.data(), out.data.size(), config.ioTimeoutMs, interrupted)) {
                    error = "peer disconnected (or stalled) in a frame";
                    out.data.clear();
                    reset();
                    return TransportStatus::Disconnected;
                }
                return TransportStatus::Ok;
            }

            [[nodiscard]] std::vector<uint8_t> reuseBuffer()
            {
                const auto held = queue();
                return held ? held->reuseBuffer() : std::vector<uint8_t>{};
            }

            static constexpr const char* kLost = "peer disconnected (or stalled) while sending";

        private:
            [[nodiscard]] std::shared_ptr<Socket> socket() const
            {
                const std::lock_guard lock(socketMutex_);
                return socket_;
            }
            [[nodiscard]] std::shared_ptr<FrameQueue> queue() const
            {
                const std::lock_guard lock(socketMutex_);
                return queue_;
            }

            /// Protocol 1: binary only; the three control notifications become 8-byte vtsc messages.
            TransportStatus sendLegacy(Socket& socket, const TransportMessage& m, const NetworkConfig& config, std::string& error)
            {
                std::vector<uint8_t> payload;
                if (m.kind == MessageKind::Json) {
                    const auto message = rpc::parse(m.asText());
                    const std::string method = message ? rpc::stringOr(*message, "method") : "";
                    const uint8_t type = method == "requestSnapshot" ? 1 : method == "pause" ? 2 : method == "resume" ? 3 : 0;
                    if (type == 0) {
                        error = "a protocol-1 peer understands no JSON-RPC (only requestSnapshot, pause and resume)";
                        return TransportStatus::Error;
                    }
                    payload.assign(8, 0);
                    putLE(payload.data(), kVtscMagicWire, 4);
                    payload[4] = type;
                } else {
                    if (m.size() > UINT32_MAX) {
                        error = "a protocol-1 frame holds at most 4 GB";
                        return TransportStatus::Error;
                    }
                    payload = m.data;
                }
                uint8_t header[kLegacyHeaderBytes];
                putLE(header, kVtsnMagic, 4);
                putLE(header + 4, payload.size(), 4);
                const std::lock_guard lock(socket.writeMutex);
                if (!sendAll(socket.fd, header, sizeof(header), config.ioTimeoutMs) ||
                    !sendAll(socket.fd, payload.data(), payload.size(), config.ioTimeoutMs)) {
                    error = kLost;
                    return TransportStatus::Disconnected;
                }
                return TransportStatus::Ok;
            }

            TransportStatus receiveLegacy(const int fd, TransportMessage& out, const NetworkConfig& config, std::string& error,
                const std::atomic<bool>* interrupted)
            {
                uint8_t header[kLegacyHeaderBytes];
                if (!recvAll(fd, header, sizeof(header), config.ioTimeoutMs, interrupted)) {
                    error = "peer disconnected (or stalled) in a frame header";
                    reset();
                    return TransportStatus::Disconnected;
                }
                const uint64_t length = getLE(header + 4, 4);
                if (getLE(header, 4) != kVtsnMagic || length > config.maxMessageBytes) {
                    error = getLE(header, 4) != kVtsnMagic ? "not a vtsn frame" : "frame exceeds the size limit";
                    reset();
                    return TransportStatus::Error;
                }
                out.kind = MessageKind::Binary;
                out.data.resize(static_cast<size_t>(length));
                if (length > 0 && !recvAll(fd, out.data.data(), out.data.size(), config.ioTimeoutMs, interrupted)) {
                    error = "peer disconnected (or stalled) in a frame";
                    out.data.clear();
                    reset();
                    return TransportStatus::Disconnected;
                }
                return TransportStatus::Ok;
            }

            mutable std::mutex socketMutex_;
            std::shared_ptr<Socket> socket_;       // both under socketMutex_
            std::shared_ptr<FrameQueue> queue_;    // from the first snapshot on
            std::atomic<bool> legacy_{false};
            std::atomic<uint64_t> dropped_{0};
        };

        /// Constant time.
        inline bool sameToken(const std::string& a, const std::string& b)
        {
            unsigned diff = a.size() == b.size() ? 0u : 1u;
            const size_t n = std::max(a.size(), b.size());
            for (size_t i = 0; i < n; ++i) {
                const unsigned char x = i < a.size() ? static_cast<unsigned char>(a[i]) : 0;
                const unsigned char y = i < b.size() ? static_cast<unsigned char>(b[i]) : 0;
                diff |= static_cast<unsigned>(x ^ y);
            }
            return diff == 0;
        }

        /// Addresses for a host and port (passive: to listen on).
        inline addrinfo* resolve(const std::string& host, const uint16_t port, const bool passive, std::string& error)
        {
            addrinfo hints{};
            hints.ai_family = AF_UNSPEC;
            hints.ai_socktype = SOCK_STREAM;
            hints.ai_flags = passive ? AI_PASSIVE : 0;
            addrinfo* list = nullptr;
            const std::string service = std::to_string(port);
            if (const int rc = ::getaddrinfo(host.empty() ? nullptr : host.c_str(), service.c_str(), &hints, &list); rc != 0) {
                error = "cannot resolve '" + host + "': " + ::gai_strerror(rc);
                return nullptr;
            }
            return list;
        }
    }

    /// The visualization side: listens, accepts one client at a time, and after it leaves can
    /// accept the next (waitForReconnect()).
    class NetworkServerTransport final : public Transport
    {
    public:
        explicit NetworkServerTransport(NetworkConfig config) : config_(std::move(config))
        {
            if (config_.role.empty()) config_.role = "visualization";
        }
        ~NetworkServerTransport() override { close(); }

        /// Binds and listens (no client yet). boundPort() then says which port.
        bool listen()
        {
            if (listener()) return true;
            interrupted_.store(false);
            std::string why;
            addrinfo* list = detail::resolve(config_.host, config_.port, true, why);
            if (!list) {
                setError(std::move(why));
                return false;
            }
            for (addrinfo* a = list; a; a = a->ai_next) {
                const int fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
                if (fd < 0) continue;
                int one = 1;
                ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
                if (::bind(fd, a->ai_addr, a->ai_addrlen) == 0 && ::listen(fd, 4) == 0) {
                    ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
                    const std::lock_guard lock(listenMutex_);
                    listener_ = std::make_shared<Listener>(fd);
                    break;
                }
                why = std::string("cannot listen on ") + config_.host + ":" + std::to_string(config_.port) + ": " +
                      std::strerror(errno);
                ::close(fd);
            }
            ::freeaddrinfo(list);
            if (listener()) return true;
            setError(std::move(why));
            return false;
        }

        /// The port listened on (useful with port 0), or 0 when not listening.
        [[nodiscard]] uint16_t boundPort() const
        {
            sockaddr_storage addr{};
            socklen_t len = sizeof(addr);
            const auto listening = listener();
            const int fd = listening ? listening->fd : -1;
            if (fd < 0 || ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) return 0;
            if (addr.ss_family == AF_INET) return ntohs(reinterpret_cast<sockaddr_in*>(&addr)->sin_port);
            if (addr.ss_family == AF_INET6) return ntohs(reinterpret_cast<sockaddr_in6*>(&addr)->sin6_port);
            return 0;
        }

        /// Blocks until a client completes the handshake (clients that fail it are turned away and
        /// the wait goes on) or until interrupt(). False when interrupted or not listening.
        bool accept()
        {
            // Each pass holds the listener, so a close() meanwhile cannot hand its descriptor to another socket.
            for (auto listening = listener(); listening && !interrupted_.load(); listening = listener()) {
                if (!detail::waitFor(listening->fd, POLLIN, 1000, &interrupted_)) continue;
                const int fd = ::accept(listening->fd, nullptr, nullptr);
                if (fd < 0) continue;
                conn_.adopt(fd, config_);
                if (handshake()) {
                    open_.store(true);
                    return true;
                }
                conn_.reset();   // refused: wait for the next
            }
            return false;
        }

        bool open() override
        {
            if (open_.load()) return true;
            return listen() && accept();
        }

        /// Drops the current client and waits for the next (blocking, like accept()).
        bool waitForReconnect()
        {
            open_.store(false);
            conn_.reset();
            return accept();
        }

        void interrupt() override
        {
            interrupted_.store(true);
            conn_.shutdown();
        }

        /// Sends what is queued first, for as long as the peer takes it; interrupt() skips that.
        void close() override
        {
            conn_.flush();
            interrupted_.store(true);
            open_.store(false);
            conn_.reset();
            // Closed when the last holder lets go: another thread may still be in accept().
            const std::lock_guard lock(listenMutex_);
            listener_.reset();
        }

        [[nodiscard]] bool isOpen() const override { return open_.load() && !conn_.lost(); }

        TransportStatus send(TransportMessage message) override
        {
            if (!open_.load()) return TransportStatus::Error;
            std::string why;
            const auto s = conn_.send(std::move(message), config_, why);
            if (s == TransportStatus::Disconnected) open_.store(false);
            if (!why.empty()) setError(std::move(why));
            return s;
        }

        [[nodiscard]] std::vector<uint8_t> reuseBuffer() override { return conn_.reuseBuffer(); }

        TransportStatus receive(TransportMessage& out) override
        {
            if (!isOpen()) return TransportStatus::Disconnected;
            std::string why;
            const auto s = conn_.receive(out, config_, why, &interrupted_);
            if (s == TransportStatus::Disconnected || s == TransportStatus::Error) open_.store(false);
            if (!why.empty()) setError(std::move(why));
            return s;
        }

        [[nodiscard]] std::string lastError() const override
        {
            if (conn_.lost()) return detail::Connection::kLost;
            const std::lock_guard lock(errorMutex_);
            return error_;
        }
        /// Snapshots replaced by a newer one before they were written, because the peer was slow.
        [[nodiscard]] uint64_t droppedSnapshots() const { return conn_.droppedSnapshots(); }
        [[nodiscard]] const NetworkConfig& config() const { return config_; }
        /// The role the connected client gave in its hello.
        [[nodiscard]] std::string peerRole() const
        {
            const std::lock_guard lock(errorMutex_);
            return peerRole_;
        }
        /// The connected client speaks protocol 1 (see NetworkConfig::acceptLegacyClients).
        [[nodiscard]] bool legacyPeer() const { return conn_.legacy(); }

    private:
        /// Reads the client's vtsn.hello and answers it.
        bool handshake()
        {
            // A protocol-1 client sends no hello: its snapshot's own magic lands where protocol 2
            // has the length's low bytes.
            uint8_t first[12];
            // The receive thread runs this on a reconnect, so errors and the role go through the mutex.
            auto fail = [&](std::string why) {
                setError(std::move(why));
                return false;
            };
            if (!conn_.peek(first, sizeof(first), config_.connectTimeoutMs, &interrupted_)) {
                return fail("client sent nothing");
            }
            if (detail::getLE(first, 4) == kVtsnMagic && detail::getLE(first + 8, 4) == kVtssMagicWire) {
                if (!config_.acceptLegacyClients || !config_.token.empty()) {
                    return fail(config_.token.empty() ? "protocol-1 clients are not accepted"
                                                      : "protocol-1 clients cannot present the token");
                }
                conn_.setLegacy(true);
                setPeerRole("simulation (protocol 1)");
                return true;
            }
            TransportMessage m;
            std::string why;
            if (conn_.receive(m, config_, why, &interrupted_, config_.connectTimeoutMs) != TransportStatus::Ok ||
                m.kind != MessageKind::Json) {
                return fail(why.empty() ? "client sent no handshake" : why);
            }
            const auto hello = rpc::parse(m.asText());
            const rpc::json id = hello && hello->is_object() && hello->contains("id") ? (*hello)["id"] : rpc::json(nullptr);
            auto refuse = [&](const int code, const std::string& reason) {
                std::string ignored;
                conn_.send(TransportMessage::text(rpc::error(id, code, reason).dump()), config_, ignored);
                return fail("client refused: " + reason);
            };
            // A hello is the peer's to shape: read it with the non-throwing accessors only.
            if (!hello || rpc::stringOr(*hello, "method") != "vtsn.hello" || !hello->contains("params")) {
                return refuse(rpc::InvalidRequest, "the first message must be a vtsn.hello request");
            }
            const auto& params = (*hello)["params"];
            if (!params.is_object() || rpc::intOr(params, "protocol") != kVtsnProtocol) {
                return refuse(rpc::InvalidParams, "this server speaks vtsn protocol " + std::to_string(kVtsnProtocol));
            }
            if (!config_.token.empty() && !detail::sameToken(rpc::stringOr(params, "token"), config_.token)) {
                return refuse(-32001, "wrong or missing token");
            }
            setPeerRole(rpc::stringOr(params, "role"));
            const auto answer = rpc::result(id, {{"protocol", kVtsnProtocol}, {"role", config_.role}});
            if (conn_.send(TransportMessage::text(answer.dump()), config_, why) != TransportStatus::Ok) return fail(why);
            return true;
        }

        void setPeerRole(std::string role)
        {
            const std::lock_guard lock(errorMutex_);
            peerRole_ = std::move(role);
        }

        NetworkConfig config_;
        /// Owns the listening descriptor: closed when the last user lets go.
        struct Listener
        {
            explicit Listener(const int f) : fd(f) {}
            Listener(const Listener&) = delete;
            Listener& operator=(const Listener&) = delete;
            ~Listener() { ::close(fd); }
            const int fd;
        };

        [[nodiscard]] std::shared_ptr<Listener> listener() const
        {
            const std::lock_guard lock(listenMutex_);
            return listener_;
        }

        mutable std::mutex listenMutex_;
        std::shared_ptr<Listener> listener_;
        detail::Connection conn_;
        std::atomic<bool> open_{false};
        std::atomic<bool> interrupted_{false};
        void setError(std::string why)
        {
            const std::lock_guard lock(errorMutex_);
            error_ = std::move(why);
        }

        mutable std::mutex errorMutex_;
        std::string error_;      // both under errorMutex_
        std::string peerRole_;
    };

    /// The simulation side: connects to the visualization's server.
    class NetworkClientTransport final : public Transport
    {
    public:
        explicit NetworkClientTransport(NetworkConfig config) : config_(std::move(config))
        {
            if (config_.role.empty()) config_.role = "simulation";
        }
        ~NetworkClientTransport() override { close(); }

        /// Connects (trying each address the host resolves to) and shakes hands, within
        /// connectTimeoutMs. False with lastError() on failure, including a refused handshake.
        bool open() override
        {
            if (open_.load()) return true;
            interrupted_.store(false);
            std::string why;
            addrinfo* list = detail::resolve(config_.host, config_.port, false, why);
            if (!list) {
                setError(std::move(why));
                return false;
            }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(config_.connectTimeoutMs);
            bool connected = false;
            for (addrinfo* a = list; a && !connected; a = a->ai_next) {
                const int fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
                if (fd < 0) continue;
                ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
                int rc = ::connect(fd, a->ai_addr, a->ai_addrlen);
                if (rc != 0 && errno == EINPROGRESS &&
                    detail::waitFor(fd, POLLOUT, detail::msLeft(deadline), &interrupted_)) {
                    int err = 0;
                    socklen_t len = sizeof(err);
                    ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
                    rc = err == 0 ? 0 : -1;
                    errno = err;
                }
                if (rc == 0) {
                    conn_.adopt(fd, config_);
                    connected = true;
                } else {
                    why = "cannot connect to " + config_.host + ":" + std::to_string(config_.port) + ": " +
                          (errno ? std::strerror(errno) : "timed out");
                    ::close(fd);
                }
            }
            ::freeaddrinfo(list);
            if (!connected) {
                setError(std::move(why));
                return false;
            }
            if (!handshake(detail::msLeft(deadline))) {
                conn_.reset();
                return false;
            }
            open_.store(true);
            return true;
        }

        void interrupt() override
        {
            interrupted_.store(true);
            conn_.shutdown();
        }

        /// Sends what is queued first, for as long as the peer takes it; interrupt() skips that.
        void close() override
        {
            conn_.flush();
            interrupted_.store(true);
            open_.store(false);
            conn_.reset();
        }

        [[nodiscard]] bool isOpen() const override { return open_.load() && !conn_.lost(); }

        TransportStatus send(TransportMessage message) override
        {
            if (!open_.load()) return TransportStatus::Error;
            std::string why;
            const auto s = conn_.send(std::move(message), config_, why);
            if (s == TransportStatus::Disconnected) open_.store(false);
            if (!why.empty()) setError(std::move(why));
            return s;
        }

        [[nodiscard]] std::vector<uint8_t> reuseBuffer() override { return conn_.reuseBuffer(); }

        TransportStatus receive(TransportMessage& out) override
        {
            if (!isOpen()) return TransportStatus::Disconnected;
            std::string why;
            const auto s = conn_.receive(out, config_, why, &interrupted_);
            if (s == TransportStatus::Disconnected || s == TransportStatus::Error) open_.store(false);
            if (!why.empty()) setError(std::move(why));
            return s;
        }

        [[nodiscard]] std::string lastError() const override
        {
            if (conn_.lost()) return detail::Connection::kLost;
            const std::lock_guard lock(errorMutex_);
            return error_;
        }
        /// Snapshots replaced by a newer one before they were written, because the peer was slow.
        [[nodiscard]] uint64_t droppedSnapshots() const { return conn_.droppedSnapshots(); }
        [[nodiscard]] const NetworkConfig& config() const { return config_; }
        [[nodiscard]] std::string peerRole() const
        {
            const std::lock_guard lock(errorMutex_);
            return peerRole_;
        }

    private:
        bool handshake(const int timeoutMs)
        {
            auto fail = [&](std::string why) {
                setError(std::move(why));
                return false;
            };
            rpc::json params = {{"protocol", kVtsnProtocol}, {"role", config_.role}};
            if (!config_.token.empty()) params["token"] = config_.token;
            std::string why;
            if (conn_.send(TransportMessage::text(rpc::request("vtsn.hello", params, 0).dump()), config_, why) !=
                TransportStatus::Ok) {
                return fail(why);
            }
            TransportMessage m;
            if (conn_.receive(m, config_, why, &interrupted_, std::max(timeoutMs, 1)) != TransportStatus::Ok ||
                m.kind != MessageKind::Json) {
                return fail(why.empty() ? "server did not answer the handshake" : why);
            }
            const auto answer = rpc::parse(m.asText());
            if (!answer || !answer->is_object()) {
                return fail("server answered the handshake with something that is not JSON-RPC");
            }
            // The answer is the peer's to shape: read it with the non-throwing accessors only.
            if (answer->contains("error")) {
                return fail("server refused: " + rpc::stringOr((*answer)["error"], "message", "no reason given"));
            }
            const auto result = answer->find("result");
            if (result == answer->end() || rpc::intOr(*result, "protocol") != kVtsnProtocol) {
                return fail("server speaks another vtsn protocol");
            }
            const std::lock_guard lock(errorMutex_);
            peerRole_ = rpc::stringOr(*result, "role");
            return true;
        }

        NetworkConfig config_;
        detail::Connection conn_;
        std::atomic<bool> open_{false};
        std::atomic<bool> interrupted_{false};
        void setError(std::string why)
        {
            const std::lock_guard lock(errorMutex_);
            error_ = std::move(why);
        }

        mutable std::mutex errorMutex_;
        std::string error_;      // both under errorMutex_
        std::string peerRole_;
    };

}  // namespace vis
