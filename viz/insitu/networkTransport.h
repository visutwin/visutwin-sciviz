//
// TCP network transport for inter-process in-situ coupling across machines.
//
// Uses BSD sockets (no external dependencies) with a simple framing protocol:
//   [4 bytes: magic 'vtsn' = 0x6e737476]
//   [4 bytes: messageLength (uint32)]
//   [payload: messageLength bytes]
//
// Two classes:
//   NetworkServerTransport — viz side, listens for one client connection
//   NetworkClientTransport — sim side, connects to server
//
// Both implement the Transport interface so they can be used interchangeably
// with SharedMemoryTransport.
//
// Usage (visualization / server side):
//   NetworkServerTransport server({.port = 9876});
//   server.open();   // blocks until client connects
//   TransportMessage msg;
//   server.receive(msg);  // non-blocking poll
//
// Usage (simulation / client side):
//   NetworkClientTransport client({.host = "192.168.1.50", .port = 9876});
//   client.open();   // connects to server
//   client.send(msg);
//

#pragma once

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

// BSD sockets
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include "transport.h"

namespace vis
{
    // ── Wire constants ───────────────────────────────────────────────

    /// Magic bytes for network frame header: "vtsn" (little-endian).
    constexpr uint32_t kVtsnMagic = 0x6e737476;

    // ── Configuration ────────────────────────────────────────────────

    /// Configuration for network transports.
    struct NetworkConfig
    {
        std::string host = "127.0.0.1"; ///< Server address (client connects to this).
        uint16_t port = 9876;           ///< TCP port number.
        bool nodelay = true;            ///< TCP_NODELAY (disable Nagle's algorithm).
    };

    // ── Shared helpers ───────────────────────────────────────────────

    namespace detail
    {
        /// Send exactly `len` bytes.  Handles partial writes and EINTR.
        inline bool sendAll(int fd, const void* data, size_t len)
        {
            const auto* ptr = static_cast<const uint8_t*>(data);
            size_t sent = 0;
            while (sent < len) {
                const auto n = ::send(fd, ptr + sent, len - sent, 0);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (n == 0) return false;  // peer closed
                sent += static_cast<size_t>(n);
            }
            return true;
        }

        /// Receive exactly `len` bytes.  Handles partial reads and EINTR.
        inline bool recvAll(int fd, void* data, size_t len)
        {
            auto* ptr = static_cast<uint8_t*>(data);
            size_t received = 0;
            while (received < len) {
                const auto n = ::recv(fd, ptr + received, len - received, 0);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (n == 0) return false;  // peer closed
                received += static_cast<size_t>(n);
            }
            return true;
        }

        /// Send a framed message: [magic:4][length:4][payload].
        inline TransportStatus sendFramed(int fd, const TransportMessage& msg)
        {
            uint32_t header[2];
            header[0] = kVtsnMagic;
            header[1] = static_cast<uint32_t>(msg.size());

            if (!sendAll(fd, header, sizeof(header))) {
                return TransportStatus::Disconnected;
            }
            if (!msg.empty()) {
                if (!sendAll(fd, msg.data.data(), msg.size())) {
                    return TransportStatus::Disconnected;
                }
            }
            return TransportStatus::Ok;
        }

        /// Receive a framed message (non-blocking peek, then blocking read).
        /// Returns WouldBlock if no data is available.
        inline TransportStatus recvFramed(int fd, TransportMessage& out)
        {
            // Non-blocking peek: check if at least 8 bytes (frame header) are available
            uint8_t peekBuf[8];
            const auto peekN = ::recv(fd, peekBuf, sizeof(peekBuf),
                                      MSG_PEEK | MSG_DONTWAIT);
            if (peekN < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    return TransportStatus::WouldBlock;
                }
                return TransportStatus::Error;
            }
            if (peekN == 0) {
                return TransportStatus::Disconnected;
            }
            if (static_cast<size_t>(peekN) < sizeof(peekBuf)) {
                return TransportStatus::WouldBlock;  // Partial header, wait for more
            }

            // Read the full frame header (blocking)
            uint32_t header[2];
            if (!recvAll(fd, header, sizeof(header))) {
                return TransportStatus::Disconnected;
            }

            if (header[0] != kVtsnMagic) {
                return TransportStatus::Error;  // Protocol error
            }

            const uint32_t payloadLen = header[1];
            out.data.resize(payloadLen);

            if (payloadLen > 0) {
                if (!recvAll(fd, out.data.data(), payloadLen)) {
                    return TransportStatus::Disconnected;
                }
            }

            return TransportStatus::Ok;
        }

        /// Apply TCP_NODELAY to a socket.
        inline void setNoDelay(int fd, bool enable)
        {
            int flag = enable ? 1 : 0;
            ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
        }

    }  // namespace detail

    // ── NetworkServerTransport ───────────────────────────────────────

    /// Server-side TCP transport.  Listens for client connections.
    ///
    /// Designed for the visualization side: starts a server, waits for
    /// the simulation to connect, then exchanges data.  Supports
    /// reconnection: after the client disconnects, call waitForReconnect()
    /// to accept a new client on the same listen socket.
    class NetworkServerTransport final : public Transport
    {
    public:
        explicit NetworkServerTransport(NetworkConfig config)
            : config_(std::move(config))
        {
        }

        ~NetworkServerTransport() override { close(); }

        /// Bind, listen, and accept one client connection.
        /// The accept call BLOCKS until a client connects.
        bool open() override
        {
            if (isOpen_) return true;

            // Create listening socket
            listenFd_ = ::socket(AF_INET, SOCK_STREAM, 0);
            if (listenFd_ < 0) return false;

            // Allow port reuse
            int opt = 1;
            ::setsockopt(listenFd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

            // Bind
            struct sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(config_.port);
            addr.sin_addr.s_addr = INADDR_ANY;

            if (::bind(listenFd_, reinterpret_cast<struct sockaddr*>(&addr),
                       sizeof(addr)) < 0) {
                ::close(listenFd_); listenFd_ = -1;
                return false;
            }

            // Listen
            if (::listen(listenFd_, 1) < 0) {
                ::close(listenFd_); listenFd_ = -1;
                return false;
            }

            if (!acceptClient()) {
                ::close(listenFd_); listenFd_ = -1;
                return false;
            }

            isOpen_ = true;
            return true;
        }

        /// Close the current client and wait for a new connection on the
        /// same listen socket.  BLOCKS until a new client connects.
        /// Returns false if the listen socket is gone.
        bool waitForReconnect()
        {
            // Close only the client, keep the listen socket
            if (clientFd_ >= 0) { ::close(clientFd_); clientFd_ = -1; }
            isOpen_ = false;

            if (listenFd_ < 0) return false;

            if (!acceptClient()) return false;

            isOpen_ = true;
            return true;
        }

        void close() override
        {
            if (clientFd_ >= 0) { ::close(clientFd_); clientFd_ = -1; }
            if (listenFd_ >= 0) { ::close(listenFd_); listenFd_ = -1; }
            isOpen_ = false;
        }

        [[nodiscard]] bool isOpen() const override { return isOpen_; }

        TransportStatus send(TransportMessage message) override
        {
            if (!isOpen_ || clientFd_ < 0) return TransportStatus::Error;
            return detail::sendFramed(clientFd_, message);
        }

        TransportStatus receive(TransportMessage& out) override
        {
            if (!isOpen_ || clientFd_ < 0) return TransportStatus::Error;
            return detail::recvFramed(clientFd_, out);
        }

        [[nodiscard]] const NetworkConfig& config() const { return config_; }

    private:
        bool acceptClient()
        {
            struct sockaddr_in clientAddr{};
            socklen_t clientLen = sizeof(clientAddr);
            clientFd_ = ::accept(listenFd_,
                                 reinterpret_cast<struct sockaddr*>(&clientAddr),
                                 &clientLen);
            if (clientFd_ < 0) return false;

            if (config_.nodelay) {
                detail::setNoDelay(clientFd_, true);
            }
            return true;
        }

        NetworkConfig config_;
        int listenFd_ = -1;
        int clientFd_ = -1;
        bool isOpen_ = false;
    };

    // ── NetworkClientTransport ───────────────────────────────────────

    /// Client-side TCP transport.  Connects to a server.
    ///
    /// Designed for the simulation side: connects to the visualization
    /// server, then sends snapshot data and receives control messages.
    class NetworkClientTransport final : public Transport
    {
    public:
        explicit NetworkClientTransport(NetworkConfig config)
            : config_(std::move(config))
        {
        }

        ~NetworkClientTransport() override { close(); }

        /// Connect to the server (blocking).
        bool open() override
        {
            if (isOpen_) return true;

            sockFd_ = ::socket(AF_INET, SOCK_STREAM, 0);
            if (sockFd_ < 0) return false;

            struct sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(config_.port);

            if (::inet_pton(AF_INET, config_.host.c_str(), &addr.sin_addr) <= 0) {
                ::close(sockFd_); sockFd_ = -1;
                return false;
            }

            if (::connect(sockFd_, reinterpret_cast<struct sockaddr*>(&addr),
                          sizeof(addr)) < 0) {
                ::close(sockFd_); sockFd_ = -1;
                return false;
            }

            if (config_.nodelay) {
                detail::setNoDelay(sockFd_, true);
            }

            isOpen_ = true;
            return true;
        }

        void close() override
        {
            if (sockFd_ >= 0) { ::close(sockFd_); sockFd_ = -1; }
            isOpen_ = false;
        }

        [[nodiscard]] bool isOpen() const override { return isOpen_; }

        TransportStatus send(TransportMessage message) override
        {
            if (!isOpen_ || sockFd_ < 0) return TransportStatus::Error;
            return detail::sendFramed(sockFd_, message);
        }

        TransportStatus receive(TransportMessage& out) override
        {
            if (!isOpen_ || sockFd_ < 0) return TransportStatus::Error;
            return detail::recvFramed(sockFd_, out);
        }

        [[nodiscard]] const NetworkConfig& config() const { return config_; }

    private:
        NetworkConfig config_;
        int sockFd_ = -1;
        bool isOpen_ = false;
    };

}  // namespace vis
