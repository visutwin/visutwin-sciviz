// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// In-situ transports (TCP loopback, POSIX shared memory) and their JSON-RPC channel, including
// hostile peers: bad tokens, oversized or malformed frames, stalls, vanished peers, protocol 1.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "support/check.h"
#include "viz/insitu/networkTransport.h"
#include "viz/insitu/rpc.h"
#include "viz/insitu/sharedMemoryTransport.h"
#include "viz/insitu/snapshotSerialization.h"
#include "viz/insitu/transportAdaptor.h"

using namespace vis;
using namespace vis::test;
using namespace std::chrono_literals;
using rpc::json;

namespace
{
    NetworkConfig loopback(const uint16_t port = 0)
    {
        NetworkConfig c;
        c.host = "127.0.0.1";
        c.port = port;
        c.connectTimeoutMs = 2000;
        c.ioTimeoutMs = 2000;
        return c;
    }

    int rawConnect(const uint16_t port)
    {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(port);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
            ::close(fd);
            return -1;
        }
#ifdef SO_NOSIGPIPE
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        return fd;
    }

    void rawSend(const int fd, const void* data, const size_t n) { [[maybe_unused]] auto r = ::send(fd, data, n, 0); }

    /// A frame written by hand.
    void rawFrame(const int fd, const MessageKind kind, const std::string& payload, const uint64_t claimed = UINT64_MAX)
    {
        uint8_t header[kVtsnHeaderBytes];
        vis::detail::encodeHeader(header, kind, claimed == UINT64_MAX ? payload.size() : claimed);
        rawSend(fd, header, sizeof(header));
        rawSend(fd, payload.data(), payload.size());
    }

    /// Reads one frame's payload by hand (blocking, with a 2 s limit).
    std::string rawRead(const int fd)
    {
        timeval tv{2, 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        uint8_t header[kVtsnHeaderBytes];
        if (::recv(fd, header, sizeof(header), MSG_WAITALL) != static_cast<ssize_t>(sizeof(header))) return {};
        const uint64_t n = vis::detail::getLE(header + 8, 8);
        std::string payload(n, '\0');
        if (n && ::recv(fd, payload.data(), n, MSG_WAITALL) != static_cast<ssize_t>(n)) return {};
        return payload;
    }

    std::string hello(const std::string& token = "")
    {
        json params = {{"protocol", kVtsnProtocol}, {"role", "hand-written"}};
        if (!token.empty()) params["token"] = token;
        return rpc::request("vtsn.hello", params, 0).dump();
    }

    std::shared_ptr<Volume3D> smallVolume(const float value)
    {
        auto v = std::make_shared<Volume3D>();
        v->resize({4, 4, 4});
        for (auto& x : v->data) x = value;
        v->touch();
        return v;
    }

    void testRpc()
    {
        std::cout << "JSON-RPC\n";
        rpc::RpcDispatcher d;
        d.on("add", [](const json& p) { return json(p.at(0).get<int>() + p.at(1).get<int>()); });
        d.on("fail", [](const json&) -> json { throw rpc::Error(-32010, "it failed", {{"why", "on purpose"}}); });
        d.on("boom", [](const json&) -> json { throw std::runtime_error("unexpected"); });

        auto r = d.handleText(R"({"jsonrpc": "2.0", "id": 7, "method": "add", "params": [2, 3]})");
        check(r && (*r)["id"] == 7 && (*r)["result"] == 5, "a request is answered with its result and its id");
        check(!d.handleText(R"({"jsonrpc": "2.0", "method": "add", "params": [2, 3]})"), "a notification is not answered");
        r = d.handleText(R"({"jsonrpc": "2.0", "id": 1, "method": "nope"})");
        check(r && (*r)["error"]["code"] == rpc::MethodNotFound, "an unknown method: -32601");
        r = d.handleText(std::string_view("{not json"));
        check(r && (*r)["error"]["code"] == rpc::ParseError && (*r)["id"].is_null(), "text that is not JSON: -32700, id null");
        r = d.handleText(R"({"jsonrpc": "1.0", "id": 2, "method": "add"})");
        check(r && (*r)["error"]["code"] == rpc::InvalidRequest, "not JSON-RPC 2.0: -32600");
        r = d.handleText(R"({"jsonrpc": "2.0", "id": 3, "method": "add", "params": ["a", 1]})");
        check(r && (*r)["error"]["code"] == rpc::InvalidParams, "params of the wrong type: -32602");
        r = d.handleText(R"({"jsonrpc": "2.0", "id": 4, "method": "fail"})");
        check(r && (*r)["error"]["code"] == -32010 && (*r)["error"]["data"]["why"] == "on purpose",
            "a handler's rpc::Error comes back with its code and data");
        r = d.handleText(R"({"jsonrpc": "2.0", "id": 5, "method": "boom"})");
        check(r && (*r)["error"]["code"] == rpc::InternalError, "any other exception: -32603, and the dispatcher survives");
        r = d.handleText(R"([{"jsonrpc": "2.0", "id": 1, "method": "add", "params": [1, 1]},
                         {"jsonrpc": "2.0", "method": "add", "params": [1, 1]},
                         {"jsonrpc": "2.0", "id": 2, "method": "nope"}])");
        check(r && r->is_array() && r->size() == 2, "a batch is answered for its requests, not its notifications");
        // Fields of the wrong type are the peer's doing: answered, never thrown.
        r = d.handleText(R"({"jsonrpc": 2.0, "id": 6, "method": "add"})");
        check(r && (*r)["error"]["code"] == rpc::InvalidRequest && (*r)["id"] == 6, "a \"jsonrpc\" that is not a string: -32600");
        r = d.handleText(R"({"jsonrpc": "2.0", "id": 7, "method": ["add"]})");
        check(r && (*r)["error"]["code"] == rpc::InvalidRequest, "a method that is not a string: -32600");
        check(rpc::stringOr(json::parse(R"({"a": 1})"), "a", "x") == "x" && rpc::intOr(json::parse(R"({"a": "1"})"), "a", 5) == 5 &&
                  rpc::stringOr(json(3), "a", "x") == "x",
            "stringOr and intOr fall back on a value of another type");
    }

    void testTcpHandshake()
    {
        std::cout << "\nTCP: handshake\n";
        NetworkServerTransport server([] {
            auto c = loopback();
            c.token = "s3cret";
            return c;
        }());
        check(server.listen() && server.boundPort() != 0, "the server listens on an ephemeral loopback port");
        const uint16_t port = server.boundPort();
        auto accepted = std::async(std::launch::async, [&] { return server.accept(); });

        // Turned away, one after the other; the server keeps waiting.
        {
            NetworkClientTransport wrong([&] {
                auto c = loopback(port);
                c.token = "guess";
                return c;
            }());
            check(!wrong.open() && wrong.lastError().find("token") != std::string::npos,
                "a client with the wrong token is refused, and told why");
        }
        {
            const int fd = rawConnect(port);
            rawSend(fd, "GET / HTTP/1.1\r\nHost: x\r\n\r\n", 27);
            char c;
            timeval tv{2, 0};
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            check(::recv(fd, &c, 1, 0) <= 0, "bytes that are not a frame: the connection is dropped");
            ::close(fd);
        }
        {
            // An old (protocol 1) client: [magic][u32 length], then a binary control message.
            const int fd = rawConnect(port);
            const uint32_t v1[3] = {kVtsnMagic, 8, 0x63737476};
            rawSend(fd, v1, sizeof(v1));
            char c;
            timeval tv{2, 0};
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            check(::recv(fd, &c, 1, 0) <= 0, "a protocol-1 client whose first message is no snapshot is dropped, not misread");
            ::close(fd);
        }
        NetworkClientTransport client([&] {
            auto c = loopback(port);
            c.token = "s3cret";
            return c;
        }());
        check(client.open(), "a client with the token is accepted");
        check(accepted.wait_for(3s) == std::future_status::ready && accepted.get() && server.isOpen(),
            "and the server's accept() returns, after turning the others away");
        check(server.peerRole() == "simulation" && client.peerRole() == "visualization", "each side knows the other's role");

        TransportMessage m;
        check(client.send(TransportMessage::text(R"({"jsonrpc":"2.0","method":"ping"})")) == TransportStatus::Ok,
            "a JSON frame is sent");
        auto got = TransportStatus::WouldBlock;
        for (int i = 0; i < 200 && got == TransportStatus::WouldBlock; ++i) {
            got = server.receive(m);
            std::this_thread::sleep_for(5ms);
        }
        check(got == TransportStatus::Ok && m.kind == MessageKind::Json && m.asText().find("ping") != std::string::npos,
            "and arrives as JSON");
        // 3 MB exceeds the kernel buffers, so the far end must read while it is sent.
        auto reading = std::async(std::launch::async, [&] {
            TransportMessage in;
            auto s = TransportStatus::WouldBlock;
            for (int i = 0; i < 400 && s == TransportStatus::WouldBlock; ++i) {
                s = client.receive(in);
                if (s == TransportStatus::WouldBlock) std::this_thread::sleep_for(5ms);
            }
            return std::make_pair(s, std::move(in));
        });
        TransportMessage big{MessageKind::Binary, std::vector<uint8_t>(3 << 20, 0x5a)};
        check(server.send(std::move(big)) == TransportStatus::Ok, "a 3 MB binary frame is sent");
        const auto [status, in] = reading.get();
        check(status == TransportStatus::Ok && in.kind == MessageKind::Binary && in.size() == (3u << 20) &&
                  in.data[12345] == 0x5a,
            "and arrives whole, as binary");
    }

    void testTcpLimits()
    {
        std::cout << "\nTCP: limits\n";
        auto config = loopback();
        config.maxMessageBytes = 1024;
        config.ioTimeoutMs = 300;
        NetworkServerTransport server(config);
        server.listen();
        const uint16_t port = server.boundPort();

        // A frame claiming 1 GB: refused before anything is allocated.
        {
            auto accepted = std::async(std::launch::async, [&] { return server.accept(); });
            const int fd = rawConnect(port);
            rawFrame(fd, MessageKind::Json, hello());
            check(json::parse(rawRead(fd)).contains("result"), "a hand-written client shakes hands");
            check(accepted.get(), "and is accepted");
            rawFrame(fd, MessageKind::Binary, "", 1ull << 30);
            TransportMessage m;
            auto s = TransportStatus::WouldBlock;
            for (int i = 0; i < 200 && s == TransportStatus::WouldBlock; ++i) {
                s = server.receive(m);
                std::this_thread::sleep_for(5ms);
            }
            check(s == TransportStatus::Error && server.lastError().find("exceeds") != std::string::npos,
                "a frame claiming 1 GB over a 1 KB limit is refused, unread");
            check(server.receive(m) == TransportStatus::Disconnected, "and the connection is dropped (the stream cannot resync)");
            ::close(fd);
        }
        // A peer that stalls halfway through a frame is dropped after ioTimeoutMs.
        {
            auto accepted = std::async(std::launch::async, [&] { return server.waitForReconnect(); });
            const int fd = rawConnect(port);
            rawFrame(fd, MessageKind::Json, hello());
            rawRead(fd);
            check(accepted.get(), "another hand-written client is accepted");
            rawFrame(fd, MessageKind::Binary, std::string(10, 'x'), 100);   // says 100, sends 10
            const auto t0 = std::chrono::steady_clock::now();
            TransportMessage m;
            auto s = TransportStatus::WouldBlock;
            while (s == TransportStatus::WouldBlock && std::chrono::steady_clock::now() - t0 < 3s) {
                s = server.receive(m);
                std::this_thread::sleep_for(5ms);
            }
            const auto waited = std::chrono::steady_clock::now() - t0;
            check(s == TransportStatus::Disconnected && waited < 2s,
                "a frame stalled after 10 of its 100 bytes drops the peer after the 300 ms timeout");
            ::close(fd);
        }
        // Writing to a peer that is gone returns Disconnected; the process is not killed by SIGPIPE.
        {
            auto accepted = std::async(std::launch::async, [&] { return server.waitForReconnect(); });
            const int fd = rawConnect(port);
            rawFrame(fd, MessageKind::Json, hello());
            rawRead(fd);
            check(accepted.get(), "a third hand-written client is accepted");
            ::close(fd);
            std::this_thread::sleep_for(50ms);
            // The first writes may still land in the kernel buffer before the reset arrives.
            auto s = TransportStatus::Ok;
            for (int i = 0; i < 200 && s == TransportStatus::Ok; ++i) {
                s = server.send(TransportMessage::text(std::string(1000, ' ')));
                if (s == TransportStatus::Ok) std::this_thread::sleep_for(10ms);
            }
            check(s == TransportStatus::Disconnected, "sending to a closed peer reports Disconnected (and SIGPIPE is not raised)");
            TransportMessage tooBig{MessageKind::Binary, std::vector<uint8_t>(2048)};
            check(server.send(std::move(tooBig)) != TransportStatus::Ok, "and nothing over the limit is sent anyway");
        }
        // interrupt() wakes a thread blocked in accept().
        {
            auto waiting = std::async(std::launch::async, [&] { return server.waitForReconnect(); });
            std::this_thread::sleep_for(50ms);
            const auto t0 = std::chrono::steady_clock::now();
            server.interrupt();
            check(waiting.wait_for(2s) == std::future_status::ready && !waiting.get() &&
                      std::chrono::steady_clock::now() - t0 < 1s,
                "interrupt() wakes a waiting accept() within a fraction of a second");
        }
        server.close();
        NetworkClientTransport nobody(loopback(port));
        check(!nobody.open() && !nobody.lastError().empty(), "connecting to a closed port fails, with the reason");
    }

    /// The next message, waiting up to 3 s for it; anything but Ok is the last status seen.
    TransportStatus next(Transport& t, TransportMessage& m)
    {
        auto s = TransportStatus::WouldBlock;
        for (const auto t0 = std::chrono::steady_clock::now();
             s == TransportStatus::WouldBlock && std::chrono::steady_clock::now() - t0 < 3s;) {
            s = t.receive(m);
            if (s == TransportStatus::WouldBlock) std::this_thread::sleep_for(1ms);
        }
        return s;
    }

    /// 16 MB, more than the kernel buffers hold, marked with a number.
    TransportMessage bigSnapshot(const uint8_t number)
    {
        return {MessageKind::Binary, std::vector<uint8_t>(16 << 20, number)};
    }

    void testTcpSlowPeer()
    {
        std::cout << "\nTCP: a peer that does not keep up\n";
        NetworkServerTransport viewer(loopback());
        viewer.listen();
        const auto connect = [&](NetworkClientTransport& client) {
            auto accepted = std::async(std::launch::async, [&] { return viewer.waitForReconnect(); });
            return client.open() && accepted.get();
        };
        {
            NetworkClientTransport simulation(loopback(viewer.boundPort()));
            check(connect(simulation), "connected; the viewer reads nothing yet");
            constexpr int count = 8;
            std::vector<TransportMessage> messages;   // made beforehand: slow in a debug build
            for (int i = 0; i < count; ++i) messages.push_back(bigSnapshot(static_cast<uint8_t>(i)));
            const auto t0 = std::chrono::steady_clock::now();
            bool allOk = true;
            for (int i = 0; i < count; ++i) {
                allOk = allOk && simulation.send(std::move(messages[static_cast<size_t>(i)])) == TransportStatus::Ok &&
                        simulation.send(TransportMessage::text(std::to_string(i))) == TransportStatus::Ok;
            }
            check(allOk && std::chrono::steady_clock::now() - t0 < 1s,
                "8 snapshots of 16 MB and a JSON message after each are sent without waiting for it");

            int snapshots = 0, texts = 0, last = -1;
            bool whole = true, inOrder = true;
            TransportMessage m;
            while (texts < count && next(viewer, m) == TransportStatus::Ok) {
                if (m.kind == MessageKind::Json) {
                    inOrder = inOrder && m.asText() == std::to_string(texts++);
                } else {
                    ++snapshots;
                    whole = whole && m.size() == (16u << 20) && m.data.front() == m.data.back();
                    // Behind the JSON sent before it, and never older than one already seen.
                    inOrder = inOrder && m.data[0] > last && texts <= m.data[0];
                    last = m.data[0];
                }
            }
            check(texts == count && inOrder, "every JSON message arrives, in order");
            check(whole && last == count - 1, "the snapshots that arrive are whole, the newest among them");
            check(simulation.droppedSnapshots() > 0 && snapshots + simulation.droppedSnapshots() == count,
                "the others were replaced, and are counted");
        }
        {
            NetworkClientTransport simulation(loopback(viewer.boundPort()));
            check(connect(simulation), "connected again");
            simulation.send(bigSnapshot(7));
            simulation.send(TransportMessage::text("last"));
            auto closing = std::async(std::launch::async, [&] { simulation.close(); });
            TransportMessage m;
            const bool snapshot = next(viewer, m) == TransportStatus::Ok && m.size() == (16u << 20) && m.data.back() == 7;
            check(snapshot && next(viewer, m) == TransportStatus::Ok && m.asText() == "last",
                "close() delivers what was queued before it");
            closing.get();
            check(next(viewer, m) == TransportStatus::Disconnected, "and then hangs up");
        }
        {
            auto config = loopback(viewer.boundPort());
            config.ioTimeoutMs = 300;
            NetworkClientTransport simulation(config);
            check(connect(simulation), "and again, to a viewer that stays stuck");
            check(simulation.send(bigSnapshot(1)) == TransportStatus::Ok, "a snapshot is queued");
            const auto t0 = std::chrono::steady_clock::now();
            while (simulation.isOpen() && std::chrono::steady_clock::now() - t0 < 3s) std::this_thread::sleep_for(5ms);
            check(!simulation.isOpen() && simulation.lastError().find("stalled") != std::string::npos,
                "after ioTimeoutMs the connection counts as lost, with the reason");
            TransportMessage m;
            check(simulation.send(bigSnapshot(2)) != TransportStatus::Ok && simulation.receive(m) == TransportStatus::Disconnected,
                "and nothing more is sent or received");
        }
        {
            NetworkClientTransport simulation(loopback(viewer.boundPort()));
            check(connect(simulation), "a last time");
            simulation.send(bigSnapshot(1));
            const auto t0 = std::chrono::steady_clock::now();
            simulation.interrupt();
            simulation.close();
            check(std::chrono::steady_clock::now() - t0 < 1s, "after interrupt(), close() does not wait for a stuck viewer");
        }
    }

    /// A listening loopback socket for a server written by hand; its port in `port`.
    int rawListen(uint16_t& port)
    {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t len = sizeof(a);
        if (::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || ::listen(fd, 4) != 0 ||
            ::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len) != 0) {
            ::close(fd);
            return -1;
        }
        port = ntohs(a.sin_port);
        return fd;
    }

    void testMalformedJson()
    {
        std::cout << "\nTCP: JSON of the wrong shape\n";
        // Hellos whose fields have the wrong types: each is refused with an error, none throws.
        {
            NetworkServerTransport server([] {
                auto c = loopback();
                c.token = "s3cret";
                return c;
            }());
            server.listen();
            const uint16_t port = server.boundPort();
            auto accepted = std::async(std::launch::async, [&] { return server.accept(); });
            const char* hostile[] = {
                R"({"jsonrpc":"2.0","id":0,"method":5,"params":{}})",
                R"({"jsonrpc":"2.0","id":0,"method":"vtsn.hello","params":{"protocol":"two"}})",
                R"({"jsonrpc":"2.0","id":0,"method":"vtsn.hello","params":{"protocol":2,"token":7}})",
                R"({"jsonrpc":"2.0","id":0,"method":"vtsn.hello","params":[2]})",
                R"([1, 2, 3])",
            };
            bool allRefused = true;
            for (const char* text : hostile) {
                const int fd = rawConnect(port);
                rawFrame(fd, MessageKind::Json, text);
                const auto answer = rpc::parse(rawRead(fd));
                allRefused = allRefused && answer && answer->is_object() && answer->contains("error");
                ::close(fd);
            }
            check(allRefused, "hellos with a numeric method, a string protocol, a numeric token: each answered with an error");
            const int fd = rawConnect(port);
            rawFrame(fd, MessageKind::Json,
                R"({"jsonrpc":"2.0","id":0,"method":"vtsn.hello","params":{"protocol":2,"token":"s3cret","role":9}})");
            const auto answer = rpc::parse(rawRead(fd));
            check(answer && answer->contains("result") && accepted.wait_for(3s) == std::future_status::ready && accepted.get(),
                "and the server is still there for a well-formed one (a role that is no string reads as none)");
            check(server.peerRole().empty() && server.lastError().find("refused") != std::string::npos,
                "peerRole() and lastError() report it");
            ::close(fd);
        }
        // A server answering the hello with JSON of the wrong shape: open() fails, with the reason.
        {
            const char* answers[] = {
                R"({"jsonrpc":"2.0","id":0,"error":"nope"})",
                R"({"jsonrpc":"2.0","id":0,"error":{"message":404}})",
                R"({"jsonrpc":"2.0","id":0})",
                R"({"jsonrpc":"2.0","id":0,"result":{"protocol":"2"}})",
                R"({"jsonrpc":"2.0","id":0,"result":7})",
            };
            bool allFailed = true;
            for (const char* text : answers) {
                uint16_t port = 0;
                const int listening = rawListen(port);
                auto serving = std::async(std::launch::async, [&] {
                    const int fd = ::accept(listening, nullptr, nullptr);
                    rawRead(fd);
                    rawFrame(fd, MessageKind::Json, text);
                    char c;
                    timeval tv{2, 0};
                    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                    [[maybe_unused]] const auto n = ::recv(fd, &c, 1, 0);   // until the client hangs up
                    ::close(fd);
                });
                NetworkClientTransport client(loopback(port));
                allFailed = allFailed && !client.open() && !client.lastError().empty();
                client.close();
                serving.get();
                ::close(listening);
            }
            check(allFailed, "handshake answers with a string error, no result, a string protocol: open() fails, nothing throws");
        }
        // A notification whose method is no string, then a handler that throws: the receive thread lives on.
        {
            auto serverTransport = std::make_shared<NetworkServerTransport>(loopback());
            serverTransport->listen();
            const uint16_t port = serverTransport->boundPort();
            TransportReceiver receiver(serverTransport, std::make_shared<InSituDataStore>());
            auto started = std::async(std::launch::async, [&] { return receiver.start(); });
            const int fd = rawConnect(port);
            rawFrame(fd, MessageKind::Json, hello());
            rawRead(fd);
            check(started.get(), "a receiver with a hand-written simulation");
            std::promise<void> seen;
            auto seenFuture = seen.get_future();
            receiver.setOnNotification([&](const std::string& method, const json& params) {
                if (method == "done") seen.set_value();
                [[maybe_unused]] const int x = params.at("x").get<int>();   // throws on "bad"
            });
            rawFrame(fd, MessageKind::Json, R"({"jsonrpc":"2.0","method":42})");
            rawFrame(fd, MessageKind::Json, R"({"jsonrpc":"2.0","method":"bad","params":{"x":"text"}})");
            rawFrame(fd, MessageKind::Json, R"({"jsonrpc":"2.0","method":"done","params":{"x":1}})");
            check(seenFuture.wait_for(3s) == std::future_status::ready && receiver.isRunning(),
                "a numeric method and a throwing handler are survived; the next notification arrives");
            receiver.stop();
            ::close(fd);
        }
    }

    void testReceiverRestart()
    {
        std::cout << "\nreceiver: start() again after a disconnect\n";
        NetworkServerTransport server(loopback());
        server.listen();
        auto accepted = std::async(std::launch::async, [&] { return server.accept(); });
        TransportReceiver receiver(std::make_shared<NetworkClientTransport>(loopback(server.boundPort())),
            std::make_shared<InSituDataStore>());
        check(receiver.start() && accepted.get(), "a receiver on a client transport connects");

        // The server drops it: the receive loop ends by itself, its thread still joinable.
        auto again = std::async(std::launch::async, [&] { return server.waitForReconnect(); });
        bool ended = false;
        for (int i = 0; i < 600 && !ended; ++i) {
            ended = !receiver.isRunning();
            if (!ended) std::this_thread::sleep_for(5ms);
        }
        check(ended, "dropped by the server, its loop ends");
        check(receiver.start() && receiver.isRunning(), "start() joins the old thread and reconnects (it used to terminate)");
        check(again.wait_for(3s) == std::future_status::ready && again.get(), "and the server has its client back");
        receiver.stop();
        server.close();
    }

    /// A protocol-1 frame by hand: [magic][u32 length][payload], as CAST-Twin's Kotlin client writes.
    void legacyFrame(const int fd, const std::vector<uint8_t>& payload)
    {
        uint8_t header[8];
        vis::detail::putLE(header, kVtsnMagic, 4);
        vis::detail::putLE(header + 4, payload.size(), 4);
        rawSend(fd, header, sizeof(header));
        rawSend(fd, payload.data(), payload.size());
    }

    std::vector<uint8_t> snapshotBytes(const int step)
    {
        InSituDataStore::Snapshot snap;
        snap.time = step * 0.5;
        snap.step = step;
        snap.volumes["density"] = smallVolume(static_cast<float>(step));
        return serializeSnapshot(snap).data;
    }

    void testLegacyClients()
    {
        std::cout << "\nTCP: protocol-1 clients (CAST-Twin's Kotlin publisher)\n";
        auto transport = std::make_shared<NetworkServerTransport>(loopback());
        transport->listen();
        const uint16_t port = transport->boundPort();
        auto store = std::make_shared<InSituDataStore>();
        TransportReceiver receiver(transport, store);
        auto started = std::async(std::launch::async, [&] { return receiver.start(); });

        const int fd = rawConnect(port);
        legacyFrame(fd, snapshotBytes(4));   // no hello: straight to a snapshot
        check(started.get() && transport->legacyPeer(), "a client opening with a protocol-1 snapshot is accepted as one");
        bool arrived = false;
        for (int i = 0; i < 400 && !arrived; ++i) {
            arrived = store->getLiveSnapshot().step == 4 && store->getLiveSnapshot().volumes.contains("density");
            std::this_thread::sleep_for(5ms);
        }
        check(arrived, "and its snapshot reaches the store");
        legacyFrame(fd, snapshotBytes(5));
        for (int i = 0; i < 400 && store->getLiveSnapshot().step != 5; ++i) std::this_thread::sleep_for(5ms);
        check(store->getLiveSnapshot().step == 5, "as does the next");

        receiver.pauseSimulation();
        uint8_t got[16] = {};
        timeval tv{2, 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        const auto n = ::recv(fd, got, sizeof(got), MSG_WAITALL);
        check(n == 16 && vis::detail::getLE(got, 4) == kVtsnMagic && vis::detail::getLE(got + 4, 4) == 8 &&
                  vis::detail::getLE(got + 8, 4) == kVtscMagicWire && got[12] == 2,
            "pauseSimulation() reaches it as protocol 1's 8-byte pause message");
        const auto r = receiver.call("status", nullptr, 500ms);
        check(r.contains("error"), "a JSON-RPC request is refused: it understands none");
        ::close(fd);
        receiver.stop();

        // With a token, or with the mode off, protocol-1 clients are turned away.
        for (const bool withToken : {true, false}) {
            auto config = loopback();
            config.connectTimeoutMs = 500;
            if (withToken) config.token = "s3cret";
            else config.acceptLegacyClients = false;
            NetworkServerTransport server(config);
            server.listen();
            auto accepted = std::async(std::launch::async, [&] { return server.accept(); });
            const int legacy = rawConnect(server.boundPort());
            legacyFrame(legacy, snapshotBytes(1));
            char c;
            ::setsockopt(legacy, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            check(::recv(legacy, &c, 1, 0) <= 0,
                withToken ? "with a token set, a protocol-1 client is refused (it cannot present one)"
                          : "with acceptLegacyClients off, a protocol-1 client is refused");
            ::close(legacy);
            server.interrupt();
            [[maybe_unused]] const bool done = accepted.get();
        }
    }

    void testEndToEnd()
    {
        std::cout << "\nsimulation and visualization over TCP\n";
        auto serverTransport = std::make_shared<NetworkServerTransport>(loopback());
        serverTransport->listen();
        const uint16_t port = serverTransport->boundPort();
        auto store = std::make_shared<InSituDataStore>();
        TransportReceiver receiver(serverTransport, store);
        auto started = std::async(std::launch::async, [&] { return receiver.start(); });

        auto clientTransport = std::make_shared<NetworkClientTransport>(loopback(port));
        check(clientTransport->open(), "the simulation connects");
        check(started.get() && receiver.isRunning(), "the visualization's receiver is running");

        // Before the simulation starts: a notification nobody listens for is dropped.
        std::promise<json> milestone;
        auto milestoneSeen = milestone.get_future();
        receiver.setOnNotification([&, done = false](const std::string& method, const json& params) mutable {
            if (method == "milestone" && !done) {
                done = true;
                milestone.set_value(params);
            }
        });

        std::atomic<bool> running{true};
        std::atomic<double> viscosity{0.01};
        std::atomic<int> steps{0};
        std::thread simulation([&] {
            TransportAdaptor adaptor(clientTransport, {.everyNSteps = 1000000, .onDemandOnly = false});
            adaptor.rpc().on("setViscosity", [&](const json& p) {
                viscosity.store(p.at("value").get<double>());
                return json(viscosity.load());
            });
            // From step 1: step 0 is a multiple of any everyNSteps, and would publish.
            for (int step = 1; running.load(); ++step) {
                adaptor.beginTimestep(step * 0.1, step);
                adaptor.publishVolume("density", smallVolume(static_cast<float>(step)));
                if (step == 3) adaptor.notify("milestone", {{"step", step}});
                adaptor.endTimestep();
                steps.store(step);
                std::this_thread::sleep_for(2ms);
            }
        });

        auto r = receiver.call("status");
        check(r.contains("result") && r["result"]["step"].get<int>() >= 0 && r["result"]["publishedTimesteps"] == 0,
            "call(\"status\") answers with the simulation's step, nothing published yet");
        r = receiver.call("requestSnapshot");
        check(r["result"] == true, "requestSnapshot is accepted");
        bool arrived = false;
        for (int i = 0; i < 400 && !arrived; ++i) {
            arrived = store->getLiveSnapshot().volumes.contains("density");
            std::this_thread::sleep_for(5ms);
        }
        check(arrived, "and the snapshot arrives in the visualization's store");
        r = receiver.call("listChannels");
        check(r["result"]["volumes"] == json::array({"density"}), "listChannels names what was published");
        r = receiver.call("setViscosity", {{"value", 0.25}});
        check(r["result"] == 0.25 && viscosity.load() == 0.25,
            "a method the simulation registered is called, on its thread, and steers it");
        r = receiver.call("pause");
        r = receiver.call("status");
        check(r["result"]["paused"] == true, "pause shows in the status");
        r = receiver.call("setFrequency", {{"everyNSteps", 0}});
        check(r.contains("error") && r["error"]["code"] == rpc::InvalidParams, "a bad frequency is refused: -32602");
        r = receiver.call("noSuchMethod");
        check(r["error"]["code"] == rpc::MethodNotFound, "an unknown method: -32601");
        r = receiver.call("listMethods");
        check(r["result"].size() >= 7, "listMethods lists the built-ins and the simulation's own");
        check(milestoneSeen.wait_for(3s) == std::future_status::ready && milestoneSeen.get()["step"] == 3,
            "a notification from the simulation reaches onNotification");

        running.store(false);
        simulation.join();
        clientTransport->close();
        r = receiver.call("status", nullptr, 3s);
        check(r.contains("error"), "with the simulation gone, a call returns an error, not a hang");
        receiver.stop();
        check(!receiver.isRunning(), "the receiver stops (and frees the port)");
    }

    void testSharedMemory()
    {
        std::cout << "\nshared memory\n";
        const std::string name = "/vtss_test_" + std::to_string(::getpid());
        SharedMemoryTransport writer({.name = name, .bufferSize = 4096, .mailboxSize = 512, .isWriter = true});
        check(writer.open(), "the writer creates the region");
        SharedMemoryTransport reader({.name = name, .bufferSize = 1, .isWriter = false});   // sizes come from the region
        check(reader.open(), "the reader attaches (its own bufferSize is ignored)");

        {
            const int fd = ::shm_open(name.c_str(), O_RDONLY, 0);
            struct stat st{};
            ::fstat(fd, &st);
            check((st.st_mode & 0777) == 0600, "the region is readable and writable by its owner only");
            ::close(fd);
        }

        check(reader.send(TransportMessage::text(R"({"jsonrpc":"2.0","method":"pause"})")) == TransportStatus::Ok,
            "the reader posts a JSON message");
        TransportMessage m;
        check(writer.receive(m) == TransportStatus::Ok && m.kind == MessageKind::Json && m.asText().find("pause") != std::string::npos,
            "and the writer gets it (it used to land in the snapshot buffers)");
        TransportMessage noMail;
        check(reader.receive(noMail) == TransportStatus::WouldBlock, "nothing for the reader yet");
        check(reader.send(TransportMessage::text("{}")) == TransportStatus::Ok &&
                  reader.send(TransportMessage::text("{}")) == TransportStatus::WouldBlock,
            "a second message waits until the first is taken");
        writer.receive(m);
        check(reader.send(TransportMessage{MessageKind::Binary, {1, 2, 3}}) == TransportStatus::Error,
            "the reader sends no snapshots");

        TransportMessage snap{MessageKind::Binary, std::vector<uint8_t>(3000, 7)};
        check(writer.send(std::move(snap)) == TransportStatus::Ok, "the writer publishes a snapshot");
        check(reader.receive(m) == TransportStatus::Ok && m.kind == MessageKind::Binary && m.size() == 3000 && m.data[2999] == 7,
            "and the reader takes it, whole");
        check(reader.receive(m) == TransportStatus::WouldBlock, "once");
        check(writer.send(TransportMessage{MessageKind::Binary, std::vector<uint8_t>(5000)}) == TransportStatus::Error,
            "a snapshot larger than the buffer is refused");

        // A copy that overlaps a write is thrown away: mark the buffer as being written.
        {
            writer.send(TransportMessage{MessageKind::Binary, std::vector<uint8_t>(100, 9)});
            const int fd = ::shm_open(name.c_str(), O_RDWR, 0);
            auto* block = static_cast<ShmControlBlock*>(::mmap(nullptr, sizeof(ShmControlBlock), PROT_READ | PROT_WRITE,
                MAP_SHARED, fd, 0));
            const uint32_t active = block->activeBuffer.load();
            block->bufferSeq[active].fetch_add(1);   // odd: "being written"
            check(reader.receive(m) == TransportStatus::WouldBlock, "a buffer being written is not read");
            block->bufferSeq[active].fetch_add(1);   // even: done
            check(reader.receive(m) == TransportStatus::Ok && m.size() == 100, "and is once the write is done");
            ::munmap(block, sizeof(ShmControlBlock));
            ::close(fd);
        }

        // The JSON-RPC loop through the mailboxes.
        auto w = std::make_shared<SharedMemoryTransport>(SharedMemoryConfig{.name = name + "b", .bufferSize = 1 << 16, .isWriter = true});
        auto r = std::make_shared<SharedMemoryTransport>(SharedMemoryConfig{.name = name + "b"});
        check(w->open() && r->open(), "a second region for the full loop");
        TransportReceiver receiver(r, std::make_shared<InSituDataStore>());
        receiver.start();
        std::atomic<bool> running{true};
        std::thread simulation([&] {
            TransportAdaptor adaptor(w, {.everyNSteps = 5});
            for (int step = 0; running.load(); ++step) {
                adaptor.beginTimestep(step, step);
                adaptor.publishVolume("density", smallVolume(1.0f));
                adaptor.endTimestep();
                std::this_thread::sleep_for(2ms);
            }
        });
        const auto status = receiver.call("status");
        check(status.contains("result") && status["result"]["everyNSteps"] == 5, "call(\"status\") works over shared memory");
        bool arrived = false;
        for (int i = 0; i < 400 && !arrived; ++i) {
            arrived = receiver.stats().receivedSnapshots > 0;
            std::this_thread::sleep_for(5ms);
        }
        check(arrived, "and the snapshots arrive");
        running.store(false);
        simulation.join();
        receiver.stop();
        reader.close();
        writer.close();
        check(::shm_open(name.c_str(), O_RDONLY, 0) < 0, "the writer removes the region when it closes");
    }

    void testSharedMemoryHostile()
    {
        std::cout << "\nshared memory: a control block rewritten by the other process\n";
        const std::string name = "/vtss_hostile_" + std::to_string(::getpid());
        SharedMemoryTransport writer({.name = name, .bufferSize = 4096, .mailboxSize = 512, .isWriter = true});
        SharedMemoryTransport reader({.name = name});
        check(writer.open() && reader.open(), "a region with both ends attached");
        const int fd = ::shm_open(name.c_str(), O_RDWR, 0);
        auto* block = static_cast<ShmControlBlock*>(::mmap(nullptr, sizeof(ShmControlBlock), PROT_READ | PROT_WRITE,
            MAP_SHARED, fd, 0));

        TransportMessage m;
        writer.send(TransportMessage{MessageKind::Binary, std::vector<uint8_t>(64, 1)});
        const uint32_t active = block->activeBuffer.load();
        block->activeBuffer.store(7);
        check(reader.receive(m) == TransportStatus::Error && reader.lastError().find("out of range") != std::string::npos,
            "the reader refuses an active buffer of 7 (it indexed with it)");
        check(writer.send(TransportMessage{MessageKind::Binary, std::vector<uint8_t>(64, 2)}) == TransportStatus::Error,
            "and so does the writer");
        block->activeBuffer.store(active);

        // Capacities changed after the open: offsets and limits stay those checked then.
        block->bufferCapacity.store(1ull << 40);
        block->mailboxCapacity.store(1ull << 40);
        check(writer.send(TransportMessage{MessageKind::Binary, std::vector<uint8_t>(5000)}) == TransportStatus::Error,
            "a capacity raised afterwards does not let a larger snapshot through");
        check(writer.send(TransportMessage{MessageKind::Binary, std::vector<uint8_t>(64, 3)}) == TransportStatus::Ok &&
                  reader.receive(m) == TransportStatus::Ok && m.size() == 64 && m.data[63] == 3,
            "and snapshots still go where they did");
        check(reader.send(TransportMessage::text("{}")) == TransportStatus::Ok && writer.receive(m) == TransportStatus::Ok &&
                  m.asText() == "{}",
            "as do mailbox messages");

        // 2 * capacity wraps around 2^64 to something small.
        block->mailboxCapacity.store(512);
        block->bufferCapacity.store((1ull << 63) + 16);
        SharedMemoryTransport late({.name = name});
        check(!late.open() && late.lastError().find("smaller") != std::string::npos,
            "a buffer capacity whose double wraps around is not taken for one that fits");
        block->bufferCapacity.store(4096);
        block->mailboxCapacity.store((1ull << 63) + 16);
        check(!late.open(), "nor such a mailbox capacity");

        ::munmap(block, sizeof(ShmControlBlock));
        ::close(fd);
        reader.close();
        writer.close();
    }

    /// A simulation of one thread and a receiver, over an already connected pair of transports:
    /// steering changes are counted, answered with their revision and step, and reach the store.
    void checkSteering(const std::string& over, const std::shared_ptr<Transport>& simulationSide, TransportReceiver& receiver)
    {
        const auto store = receiver.store();
        std::atomic<bool> running{true};
        std::thread simulation([&] {
            TransportAdaptor adaptor(simulationSide);
            float level = 0.0f;
            adaptor.rpc().on("setLevel", [&](const json& p) { return json(level = p.at("value").get<float>()); });
            adaptor.rpc().on("level", [&](const json&) { return json(level); }, rpc::Effect::ReadOnly);
            for (int step = 1; running.load(); ++step) {
                adaptor.beginTimestep(step, step);
                adaptor.publishVolume("level", smallVolume(level));
                adaptor.endTimestep();
                std::this_thread::sleep_for(2ms);
            }
        });
        /// The first stored snapshot of at least this revision (or the last one, after 2 s).
        const auto waitFor = [&](const uint32_t revision) {
            for (int i = 0; i < 400 && store->liveSteeringRevision() < revision; ++i) std::this_thread::sleep_for(5ms);
            return store->getLiveSnapshot();
        };

        for (const char* query : {"status", "listChannels", "listMethods", "level", "requestSnapshot"}) {
            const auto r = receiver.call(query);
            check(r.contains("result") && !r.contains("steering"), over + ": " + query + " is no steering change");
        }
        check(receiver.call("status")["result"]["steeringRevision"] == 0, over + ": and none has been counted");

        auto r = receiver.call("setLevel", {{"value", 5.0}});
        check(r["result"] == 5.0 && r["steering"]["revision"] == 1 && r["steering"]["step"].get<int>() >= 1,
            over + ": a change is answered with its result, revision 1 and the step it was applied at");
        const int applied = r["steering"]["step"].get<int>();
        auto snap = waitFor(1);
        check(snap.steeringRevision == 1 && snap.step >= applied && snap.volumes.at("level")->data[0] == 5.0f,
            over + ": a snapshot of revision 1 reaches the store, computed with the change");
        check(store->timestepInfo().steeringRevision == 1, over + ": timestepInfo() has it too");

        r = receiver.call("setLevel", {{"value", "high"}});
        check(r.contains("error") && !r.contains("steering"), over + ": a change that fails is not counted");
        receiver.notify("setLevel", {{"value", 6.0}});
        snap = waitFor(2);
        check(snap.steeringRevision == 2 && snap.volumes.at("level")->data[0] == 6.0f,
            over + ": one sent as a notification is, unanswered");
        r = receiver.call("setFrequency", {{"everyNSteps", 1}});
        check(r["steering"]["revision"] == 3, over + ": so is a built-in that changes something");
        check(receiver.call("status")["result"]["steeringRevision"] == 3, over + ": status reports the count");
        running.store(false);
        simulation.join();
    }

    void testSteeringRevision()
    {
        std::cout << "\nsteering revisions\n";
        {
            // A request answered after the timestep began is not claimed by that timestep's snapshot.
            const std::string name = "/vtss_rev_" + std::to_string(::getpid());
            auto w = std::make_shared<SharedMemoryTransport>(SharedMemoryConfig{.name = name, .bufferSize = 4096, .isWriter = true});
            SharedMemoryTransport r({.name = name});
            check(w->open() && r.open(), "a region to step through by hand");
            TransportAdaptor adaptor(w);
            adaptor.rpc().on("change", [](const json&) { return json(true); });
            const auto publish = [&](const int step, const bool changeMeanwhile) {
                adaptor.beginTimestep(step, step);
                if (changeMeanwhile) {
                    r.send(TransportMessage::text(R"({"jsonrpc":"2.0","method":"change"})"));
                    adaptor.pollControl();
                }
                adaptor.endTimestep();
                TransportMessage m;
                const auto s = r.receive(m) == TransportStatus::Ok ? deserializeSnapshot(m) : std::nullopt;
                return s ? static_cast<int>(s->steeringRevision) : -1;
            };
            check(publish(1, true) == 0 && adaptor.steeringRevision() == 1,
                "a change answered in the middle of a timestep is counted, but not in that timestep's snapshot");
            check(publish(2, false) == 1, "the next one carries it");
        }
        {
            auto serverTransport = std::make_shared<NetworkServerTransport>(loopback());
            serverTransport->listen();
            TransportReceiver receiver(serverTransport, std::make_shared<InSituDataStore>());
            auto started = std::async(std::launch::async, [&] { return receiver.start(); });
            auto client = std::make_shared<NetworkClientTransport>(loopback(serverTransport->boundPort()));
            check(client->open() && started.get(), "TCP: connected");
            checkSteering("TCP", client, receiver);
            receiver.stop();
        }
        {
            const std::string name = "/vtss_steer_" + std::to_string(::getpid());
            auto w = std::make_shared<SharedMemoryTransport>(SharedMemoryConfig{.name = name, .bufferSize = 1 << 16, .isWriter = true});
            check(w->open(), "shared memory: the region is there");
            TransportReceiver receiver(std::make_shared<SharedMemoryTransport>(SharedMemoryConfig{.name = name}),
                std::make_shared<InSituDataStore>());
            check(receiver.start(), "shared memory: attached");
            checkSteering("shared memory", w, receiver);
            receiver.stop();
        }
    }

    void testSharedMemoryCapacity()
    {
        std::cout << "\nshared memory: capacity\n";
        const std::string name = "/vtss_cap_" + std::to_string(::getpid());
        auto volume = std::make_shared<Volume3D>();
        volume->resize({256, 256, 256});
        volume->data.back() = 3.0f;
        InSituDataStore::Snapshot first;
        first.volumes["density"] = volume;
        const size_t needed = serializedSnapshotBytes(first);
        check(needed > SharedMemoryConfig{}.bufferSize, "a 256^3 float volume does not fit the default buffer");

        const auto publish = [&](TransportAdaptor& adaptor, const int step) {
            adaptor.beginTimestep(step, step);
            adaptor.publishVolume("density", volume);
            adaptor.endTimestep();
        };
        {
            auto w = std::make_shared<SharedMemoryTransport>(SharedMemoryConfig{.name = name, .isWriter = true});
            check(w->open(), "a region of the default size");
            TransportAdaptor adaptor(w);
            publish(adaptor, 1);
            publish(adaptor, 2);
            const auto stats = adaptor.stats();
            check(stats.publishedTimesteps == 0 && stats.sendErrors == 2 &&
                      stats.lastSendError.find("bufferSize") != std::string::npos &&
                      stats.lastSendError.find(std::to_string(needed)) != std::string::npos,
                "its snapshots fail, and the statistics say why, how large they are and what to raise");
            SharedMemoryTransport r({.name = name});
            TransportMessage m;
            check(r.open() && r.send(TransportMessage::text(R"({"jsonrpc":"2.0","id":1,"method":"status"})")) == TransportStatus::Ok,
                "a viewer asks for the status");
            adaptor.pollControl();
            check(r.receive(m) == TransportStatus::Ok &&
                      json::parse(m.asText())["result"]["lastSendError"] == stats.lastSendError,
                "and is told the same");
        }
        {
            auto w = std::make_shared<SharedMemoryTransport>(
                SharedMemoryConfig{.name = name, .bufferSize = needed, .isWriter = true});
            SharedMemoryTransport r({.name = name});
            check(w->open() && r.open(), "a region of serializedSnapshotBytes()");
            TransportAdaptor adaptor(w);
            publish(adaptor, 1);
            TransportMessage m;
            check(adaptor.stats().publishedTimesteps == 1 && adaptor.stats().lastSendError.empty() &&
                      r.receive(m) == TransportStatus::Ok && m.size() == needed,
                "takes it, to the byte");
            const auto snap = deserializeSnapshot(m);
            check(snap && snap->volumes.at("density")->data.back() == 3.0f, "and it arrives whole");
        }
    }

    void testReusedMemory()
    {
        std::cout << "\nmemory of sent snapshots\n";
        const auto snapshot = [](const uint8_t fill) { return TransportMessage{MessageKind::Binary, std::vector<uint8_t>(100'000, fill)}; };
        {
            SharedMemoryTransport writer({.name = "/vt_reuse_" + std::to_string(::getpid()), .bufferSize = 200'000, .isWriter = true});
            check(writer.open() && writer.reuseBuffer().empty(), "shared memory: nothing to reuse before the first");
            auto first = snapshot(1);
            const auto* memory = first.data.data();
            check(writer.send(std::move(first)) == TransportStatus::Ok, "a snapshot is sent");
            const auto buffer = writer.reuseBuffer();
            check(buffer.data() == memory, "its memory comes back");
            check(writer.reuseBuffer().capacity() == 0, "once");
            check(writer.send(TransportMessage::text("{}")) == TransportStatus::Ok && writer.reuseBuffer().capacity() == 0,
                "that of JSON does not");
        }
        {
            NetworkServerTransport server(loopback());
            check(server.listen(), "TCP: listening");
            NetworkClientTransport client(loopback(server.boundPort()));
            std::thread accept([&] { (void)server.open(); });
            const bool connected = client.open();
            accept.join();
            check(connected, "connected");
            // Each is filled in memory that came back: none may be written over while it is on its way.
            std::atomic<bool> stop{false};
            int mixed = 0, received = 0;
            std::thread reader([&] {
                TransportMessage m;
                while (!stop.load()) {
                    if (server.receive(m) != TransportStatus::Ok || m.kind != MessageKind::Binary) {
                        std::this_thread::sleep_for(100us);
                        continue;
                    }
                    ++received;
                    if (std::ranges::any_of(m.data, [&](const uint8_t b) { return b != m.data.front(); })) ++mixed;
                    if (received % 50 == 0) std::this_thread::sleep_for(5ms);   // some are replaced, waiting
                }
            });
            int reused = 0;
            bool sent = true;
            for (int i = 0; i < 2000; ++i) {
                auto buffer = client.reuseBuffer();
                reused += buffer.capacity() > 0;
                buffer.assign(1'000'000, static_cast<uint8_t>(i));
                sent = sent && client.send({MessageKind::Binary, std::move(buffer)}) == TransportStatus::Ok;
            }
            std::this_thread::sleep_for(50ms);
            stop.store(true);
            reader.join();
            check(sent && received > 0, "2000 snapshots are sent, some received");
            check(mixed == 0, "none was written over on its way");
            check(reused >= 1990, "nearly all in memory used before");
            client.close();
            server.close();
        }
    }
}

int main()
{
    std::cout << std::unitbuf;
    testRpc();
    testTcpHandshake();
    testTcpLimits();
    testTcpSlowPeer();
    testMalformedJson();
    testLegacyClients();
    testEndToEnd();
    testReceiverRestart();
    testSharedMemory();
    testSharedMemoryHostile();
    testSteeringRevision();
    testSharedMemoryCapacity();
    testReusedMemory();
    return finish("insitu-transport");
}
