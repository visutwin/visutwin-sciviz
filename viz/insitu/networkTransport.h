// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// TCP transport for in-situ coupling, on one machine or across machines (POSIX sockets, no
// dependencies beyond the JSON used by the handshake).
//
// Frames (protocol 2). Every message is one frame, its header little-endian on the wire
// whatever the machine:
//   [magic   u32: 'vtsn' = 0x6e737476]
//   [version u8 : 2]
//   [kind    u8 : 1 binary snapshot, 2 JSON-RPC text]
//   [flags   u16: 0]
//   [length  u64: payload bytes]
//   [payload]
//
// Handshake. The client opens with a JSON-RPC request, `vtsn.hello`, giving the protocol it
// speaks, its role and (when the server wants one) the shared token; the server answers with
// its own protocol and role, or an error, and closes. A peer of another protocol version is
// refused at once instead of misreading the stream.
//
// What it guards against, since the bytes come from another process, maybe another machine:
//   - a frame claiming more than maxMessageBytes is refused before anything is allocated;
//   - a peer that stalls in the middle of a frame is dropped after ioTimeoutMs;
//   - writing to a closed peer returns Disconnected instead of raising SIGPIPE;
//   - the server listens on loopback unless told otherwise (`host = "0.0.0.0"` or `"::"`),
//     and with a token set, refuses clients that do not present it. The token is compared in
//     constant time but sent in clear: across an untrusted network, carry the connection
//     through an SSH tunnel or a VPN.
// Protocol 1 (an 8-byte [magic][u32 length] frame, no handshake, binary control messages) is
// still spoken by clients such as CAST-Twin's Kotlin publisher: the server accepts them (unless
// acceptLegacyClients is off or a token is set), telling them by a first frame that holds a
// snapshot rather than a hello, and speaks protocol 1 back to them.
//
// A protocol violation (bad magic, version or kind, a length over the limit) leaves the stream
// unreadable, so the connection is dropped: receive() reports Error once, then Disconnected.
//
// Usage (visualization: the server):
//   NetworkServerTransport server({.port = 9876, .token = "s3cret"});
//   server.open();                      // listens, then blocks until a client completes the handshake
// Usage (simulation: the client):
//   NetworkClientTransport client({.host = "viz-host", .port = 9876, .token = "s3cret"});
//   client.open();                      // connects and shakes hands, within connectTimeoutMs
//

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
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
        /// Client: the server to connect to (a name or an address, IPv4 or IPv6). Server: the
        /// address to listen on; loopback by default, "0.0.0.0" (or "::") for every interface.
        std::string host = "127.0.0.1";
        uint16_t port = 9876;          ///< Server: 0 picks a free port (see boundPort()).
        bool nodelay = true;           ///< TCP_NODELAY.
        std::string token;             ///< Shared secret the client must present; empty: none.
        uint64_t maxMessageBytes = 1ull << 30;   ///< Larger frames are refused (1 GiB).
        int connectTimeoutMs = 5000;   ///< Connecting and the handshake.
        int ioTimeoutMs = 30000;       ///< A frame stalled halfway for this long drops the peer.
        std::string role;              ///< Reported in the handshake ("simulation", "visualization").
        /// Server: also accept clients of protocol 1 (an 8-byte [magic][u32 length] frame, no
        /// handshake; recognised by a first frame holding a vtss snapshot), such as CAST-Twin's
        /// Kotlin publisher. They send snapshots only; of JSON-RPC they get requestSnapshot, pause
        /// and resume, as the old 8-byte control messages. Never with a token: they cannot present one.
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

        /// Milliseconds left until `deadline`, at least 0.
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

        /// All of `len` bytes, waiting at most timeoutMs for each stretch of progress.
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

        /// All of `len` bytes, waiting at most timeoutMs for each stretch of progress.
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

        /// One connected TCP peer: framing, limits and the handshake, shared by client and server.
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
                noSigPipe(fd);
                if (config.nodelay) {
                    int one = 1;
                    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                }
                // Non-blocking: every wait is a poll with a timeout.
                ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
                legacy_.store(false);
                fd_.store(fd);
            }

            /// Closes the socket. The descriptor is atomic: the receiving thread drops a broken
            /// connection here while another may be interrupting it.
            void reset()
            {
                if (const int fd = fd_.exchange(-1); fd >= 0) ::close(fd);
            }

            /// Wakes a thread blocked on this connection (it then sees a disconnect).
            void shutdown() const
            {
                if (const int fd = fd_.load(); fd >= 0) ::shutdown(fd, SHUT_RDWR);
            }

            [[nodiscard]] bool connected() const { return fd_.load() >= 0; }

            /// Protocol 1 framing from now on (a legacy client).
            void setLegacy(const bool legacy) { legacy_.store(legacy); }
            [[nodiscard]] bool legacy() const { return legacy_.load(); }

            /// The first `n` bytes waiting, left unread; false when fewer arrive within timeoutMs.
            bool peek(uint8_t* out, const size_t n, const int timeoutMs, const std::atomic<bool>* interrupted) const
            {
                const int fd = fd_.load();
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
                while (fd >= 0) {
                    const auto got = ::recv(fd, out, n, MSG_PEEK);
                    if (got >= static_cast<ssize_t>(n)) return true;
                    if (got == 0) return false;   // closed
                    if (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return false;
                    if (msLeft(deadline) == 0) return false;
                    // More may be on the way: wait a little and look again.
                    if (!waitFor(fd, POLLIN, std::min(msLeft(deadline), 20), interrupted)) {
                        if (interrupted && interrupted->load()) return false;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                return false;
            }

            TransportStatus send(const TransportMessage& m, const NetworkConfig& config, std::string& error)
            {
                const int fd = fd_.load();
                if (fd < 0) {
                    error = "not connected";
                    return TransportStatus::Error;
                }
                if (m.size() > config.maxMessageBytes) {
                    error = "message of " + std::to_string(m.size()) + " bytes exceeds the limit of " +
                            std::to_string(config.maxMessageBytes);
                    return TransportStatus::Error;
                }
                if (legacy_.load()) return sendLegacy(fd, m, config, error);
                uint8_t header[kVtsnHeaderBytes];
                encodeHeader(header, m.kind, m.size());
                const std::lock_guard lock(sendMutex_);   // frames from two threads never interleave
                if (!sendAll(fd, header, sizeof(header), config.ioTimeoutMs) ||
                    (!m.empty() && !sendAll(fd, m.data.data(), m.size(), config.ioTimeoutMs))) {
                    error = "peer disconnected while sending";
                    return TransportStatus::Disconnected;
                }
                return TransportStatus::Ok;
            }

            /// The next frame: WouldBlock when nothing has arrived, else waits for the whole of it
            /// (at most ioTimeoutMs for each stretch). `waitMs` > 0 first waits that long for one.
            TransportStatus receive(TransportMessage& out, const NetworkConfig& config, std::string& error,
                const std::atomic<bool>* interrupted, const int waitMs = 0)
            {
                const int fd = fd_.load();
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

        private:
            /// Protocol 1: binary only; the three control notifications become 8-byte vtsc messages.
            TransportStatus sendLegacy(const int fd, const TransportMessage& m, const NetworkConfig& config, std::string& error)
            {
                std::vector<uint8_t> payload;
                if (m.kind == MessageKind::Json) {
                    const auto message = rpc::parse(m.asText());
                    const std::string method = message && message->is_object() ? message->value("method", "") : "";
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
                const std::lock_guard lock(sendMutex_);
                if (!sendAll(fd, header, sizeof(header), config.ioTimeoutMs) ||
                    !sendAll(fd, payload.data(), payload.size(), config.ioTimeoutMs)) {
                    error = "peer disconnected while sending";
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

            std::atomic<int> fd_{-1};
            std::atomic<bool> legacy_{false};
            std::mutex sendMutex_;
        };

        /// Constant-time comparison of two tokens.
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

    // ── NetworkServerTransport ───────────────────────────────────────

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
            if (listenFd_.load() >= 0) return true;
            interrupted_.store(false);
            addrinfo* list = detail::resolve(config_.host, config_.port, true, error_);
            if (!list) return false;
            for (addrinfo* a = list; a; a = a->ai_next) {
                const int fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
                if (fd < 0) continue;
                int one = 1;
                ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
                if (::bind(fd, a->ai_addr, a->ai_addrlen) == 0 && ::listen(fd, 4) == 0) {
                    ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
                    listenFd_.store(fd);
                    break;
                }
                error_ = std::string("cannot listen on ") + config_.host + ":" + std::to_string(config_.port) + ": " +
                         std::strerror(errno);
                ::close(fd);
            }
            ::freeaddrinfo(list);
            return listenFd_.load() >= 0;
        }

        /// The port listened on (useful with port 0), or 0 when not listening.
        [[nodiscard]] uint16_t boundPort() const
        {
            sockaddr_storage addr{};
            socklen_t len = sizeof(addr);
            const int fd = listenFd_.load();
            if (fd < 0 || ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) return 0;
            if (addr.ss_family == AF_INET) return ntohs(reinterpret_cast<sockaddr_in*>(&addr)->sin_port);
            if (addr.ss_family == AF_INET6) return ntohs(reinterpret_cast<sockaddr_in6*>(&addr)->sin6_port);
            return 0;
        }

        /// Blocks until a client completes the handshake (clients that fail it are turned away and
        /// the wait goes on) or until interrupt(). False when interrupted or not listening.
        bool accept()
        {
            for (int listening = listenFd_.load(); listening >= 0 && !interrupted_.load(); listening = listenFd_.load()) {
                if (!detail::waitFor(listening, POLLIN, 1000, &interrupted_)) continue;
                const int fd = ::accept(listening, nullptr, nullptr);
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

        void close() override
        {
            interrupted_.store(true);
            open_.store(false);
            conn_.reset();
            // Atomic: another thread may still be in accept() (it then sees -1 and leaves).
            if (const int fd = listenFd_.exchange(-1); fd >= 0) ::close(fd);
        }

        [[nodiscard]] bool isOpen() const override { return open_.load(); }

        TransportStatus send(TransportMessage message) override
        {
            if (!open_.load()) return TransportStatus::Error;
            std::string why;
            const auto s = conn_.send(message, config_, why);
            if (s == TransportStatus::Disconnected) open_.store(false);
            if (!why.empty()) setError(std::move(why));
            return s;
        }

        TransportStatus receive(TransportMessage& out) override
        {
            if (!open_.load()) return TransportStatus::Disconnected;
            std::string why;
            const auto s = conn_.receive(out, config_, why, &interrupted_);
            if (s == TransportStatus::Disconnected || s == TransportStatus::Error) open_.store(false);
            if (!why.empty()) setError(std::move(why));
            return s;
        }

        [[nodiscard]] std::string lastError() const override
        {
            const std::lock_guard lock(errorMutex_);
            return error_;
        }
        [[nodiscard]] const NetworkConfig& config() const { return config_; }
        /// The role the connected client gave in its hello.
        [[nodiscard]] const std::string& peerRole() const { return peerRole_; }
        /// The connected client speaks protocol 1 (see NetworkConfig::acceptLegacyClients).
        [[nodiscard]] bool legacyPeer() const { return conn_.legacy(); }

    private:
        /// Reads the client's vtsn.hello and answers it.
        bool handshake()
        {
            // A protocol-1 client sends no hello: its first frame is [magic][u32 length] and a
            // snapshot, whose own magic sits where protocol 2 has the length's low bytes.
            uint8_t first[12];
            if (!conn_.peek(first, sizeof(first), config_.connectTimeoutMs, &interrupted_)) {
                error_ = "client sent nothing";
                return false;
            }
            if (detail::getLE(first, 4) == kVtsnMagic && detail::getLE(first + 8, 4) == kVtssMagicWire) {
                if (!config_.acceptLegacyClients || !config_.token.empty()) {
                    error_ = config_.token.empty() ? "protocol-1 clients are not accepted"
                                                   : "protocol-1 clients cannot present the token";
                    return false;
                }
                conn_.setLegacy(true);
                peerRole_ = "simulation (protocol 1)";
                return true;
            }
            TransportMessage m;
            if (conn_.receive(m, config_, error_, &interrupted_, config_.connectTimeoutMs) != TransportStatus::Ok ||
                m.kind != MessageKind::Json) {
                if (error_.empty()) error_ = "client sent no handshake";
                return false;
            }
            const auto hello = rpc::parse(m.asText());
            const rpc::json id = hello && hello->is_object() && hello->contains("id") ? (*hello)["id"] : rpc::json(nullptr);
            auto refuse = [&](const int code, const std::string& why) {
                error_ = "client refused: " + why;
                conn_.send(TransportMessage::text(rpc::error(id, code, why).dump()), config_, error_);
                return false;
            };
            if (!hello || !hello->is_object() || hello->value("method", "") != "vtsn.hello" || !hello->contains("params")) {
                return refuse(rpc::InvalidRequest, "the first message must be a vtsn.hello request");
            }
            const auto& params = (*hello)["params"];
            if (!params.is_object() || params.value("protocol", 0) != kVtsnProtocol) {
                return refuse(rpc::InvalidParams, "this server speaks vtsn protocol " + std::to_string(kVtsnProtocol));
            }
            if (!config_.token.empty() && !detail::sameToken(params.value("token", ""), config_.token)) {
                return refuse(-32001, "wrong or missing token");
            }
            peerRole_ = params.value("role", "");
            const auto answer = rpc::result(id, {{"protocol", kVtsnProtocol}, {"role", config_.role}});
            return conn_.send(TransportMessage::text(answer.dump()), config_, error_) == TransportStatus::Ok;
        }

        NetworkConfig config_;
        std::atomic<int> listenFd_{-1};
        detail::Connection conn_;
        std::atomic<bool> open_{false};
        std::atomic<bool> interrupted_{false};
        void setError(std::string why)
        {
            const std::lock_guard lock(errorMutex_);
            error_ = std::move(why);
        }

        mutable std::mutex errorMutex_;
        std::string error_;   // written by open() (one thread) and through setError()
        std::string peerRole_;
    };

    // ── NetworkClientTransport ───────────────────────────────────────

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
            addrinfo* list = detail::resolve(config_.host, config_.port, false, error_);
            if (!list) return false;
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
                    error_ = "cannot connect to " + config_.host + ":" + std::to_string(config_.port) + ": " +
                             (errno ? std::strerror(errno) : "timed out");
                    ::close(fd);
                }
            }
            ::freeaddrinfo(list);
            if (!connected) return false;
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

        void close() override
        {
            interrupted_.store(true);
            open_.store(false);
            conn_.reset();
        }

        [[nodiscard]] bool isOpen() const override { return open_.load(); }

        TransportStatus send(TransportMessage message) override
        {
            if (!open_.load()) return TransportStatus::Error;
            std::string why;
            const auto s = conn_.send(message, config_, why);
            if (s == TransportStatus::Disconnected) open_.store(false);
            if (!why.empty()) setError(std::move(why));
            return s;
        }

        TransportStatus receive(TransportMessage& out) override
        {
            if (!open_.load()) return TransportStatus::Disconnected;
            std::string why;
            const auto s = conn_.receive(out, config_, why, &interrupted_);
            if (s == TransportStatus::Disconnected || s == TransportStatus::Error) open_.store(false);
            if (!why.empty()) setError(std::move(why));
            return s;
        }

        [[nodiscard]] std::string lastError() const override
        {
            const std::lock_guard lock(errorMutex_);
            return error_;
        }
        [[nodiscard]] const NetworkConfig& config() const { return config_; }
        [[nodiscard]] const std::string& peerRole() const { return peerRole_; }

    private:
        bool handshake(const int timeoutMs)
        {
            rpc::json params = {{"protocol", kVtsnProtocol}, {"role", config_.role}};
            if (!config_.token.empty()) params["token"] = config_.token;
            if (conn_.send(TransportMessage::text(rpc::request("vtsn.hello", params, 0).dump()), config_, error_) !=
                TransportStatus::Ok) {
                return false;
            }
            TransportMessage m;
            if (conn_.receive(m, config_, error_, &interrupted_, std::max(timeoutMs, 1)) != TransportStatus::Ok ||
                m.kind != MessageKind::Json) {
                if (error_.empty()) error_ = "server did not answer the handshake";
                return false;
            }
            const auto answer = rpc::parse(m.asText());
            if (!answer || !answer->is_object()) {
                error_ = "server answered the handshake with something that is not JSON-RPC";
                return false;
            }
            if (answer->contains("error")) {
                error_ = "server refused: " + (*answer)["error"].value("message", std::string("no reason given"));
                return false;
            }
            const auto& result = (*answer)["result"];
            if (!result.is_object() || result.value("protocol", 0) != kVtsnProtocol) {
                error_ = "server speaks another vtsn protocol";
                return false;
            }
            peerRole_ = result.value("role", "");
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
        std::string error_;   // written by open() (one thread) and through setError()
        std::string peerRole_;
    };

}  // namespace vis
