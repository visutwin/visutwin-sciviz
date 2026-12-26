// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// What the in-situ benchmark's programs share: the description of a run, and its receiving side.
// The engine-free receiver is in insituBenchmark.cpp, the one that draws in insituDisplayViewer.cpp.

#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "viz/insitu/networkTransport.h"
#include "viz/insitu/sharedMemoryTransport.h"
#include "viz/insitu/transportAdaptor.h"

namespace bench
{
    using namespace vis;
    using namespace std::chrono_literals;
    using rpc::json;

    /// steady_clock reads one system-wide clock on macOS and Linux, so both processes' times
    /// compare; every steering request checks it (sent <= applied <= answered).
    inline int64_t now()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    constexpr auto kPatience = 120s;   // for one answer or snapshot

    struct Run
    {
        int id = 0, rep = 0;
        std::string scenario, transport;   // transport: none, shm, tcp, catalyst[-early|-slice]
        int n = 0, sweeps = 0, warmup = 0, steps = 0;
        int requests = 0;   // steering changes; the simulation then runs until told to stop
        int delayMs = 0;    // the receiver sleeps this long after each snapshot
        std::string channel;   // shared-memory name or TCP port
        std::string solver = "diffusion";   // or flow
        int threads = 0;   // of the flow solver; 0: all
        std::string captures;  // where to keep the frames or volumes that are checked; empty: no check
        std::string paraview;  // where ParaView is, for Catalyst
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Run, id, rep, scenario, transport, n, sweeps, warmup, steps, requests, delayMs, channel, solver, threads, captures, paraview)

    inline NetworkConfig networkConfig(const Run& run)
    {
        return {.port = static_cast<uint16_t>(std::stoi(run.channel))};
    }

    /// Forwards to a transport; the two sides below time what passes.
    class ForwardingTransport : public Transport
    {
    public:
        explicit ForwardingTransport(std::shared_ptr<Transport> inner) : _inner(std::move(inner)) {}
        bool open() override { return _inner->open(); }
        void close() override { _inner->close(); }
        void interrupt() override { _inner->interrupt(); }
        [[nodiscard]] bool isOpen() const override { return _inner->isOpen(); }
        TransportStatus send(TransportMessage message) override { return _inner->send(std::move(message)); }
        [[nodiscard]] std::vector<uint8_t> reuseBuffer() override { return _inner->reuseBuffer(); }
        TransportStatus receive(TransportMessage& out) override { return _inner->receive(out); }
        [[nodiscard]] std::string lastError() const override { return _inner->lastError(); }

    protected:
        std::shared_ptr<Transport> _inner;
    };

    struct Arrival
    {
        int step = 0;
        uint32_t revision = 0;
        int64_t delivered = 0;   ///< The transport handed the message over.
        int64_t stored = 0;      ///< It is decoded and in the store.
    };

    /// Logs each snapshot. TransportReceiver calls receive() again as soon as a snapshot is in the
    /// store, which marks that moment without polling the store.
    class TimedReader final : public ForwardingTransport
    {
    public:
        TimedReader(std::shared_ptr<Transport> inner, std::shared_ptr<InSituDataStore> store, const int delayMs)
            : ForwardingTransport(std::move(inner)), _store(std::move(store)), _delay(delayMs) {}

        TransportStatus receive(TransportMessage& out) override
        {
            if (_delivered != 0) {
                const int64_t stored = now();
                const auto info = _store->timestepInfo();
                {
                    const std::lock_guard lock(_mutex);
                    _arrivals.push_back({info.step, info.steeringRevision, std::exchange(_delivered, 0), stored});
                }
                _changed.notify_all();
                if (_delay.count() > 0) std::this_thread::sleep_for(_delay);
            }
            const auto status = _inner->receive(out);
            if (status == TransportStatus::Ok && out.kind == MessageKind::Binary) _delivered = now();
            if (status != TransportStatus::Ok) {
                const std::lock_guard lock(_mutex);
                _drained = _done;   // nothing more after "done"
                _lost = _lost || status != TransportStatus::WouldBlock;
                _changed.notify_all();
            }
            return status;
        }

        void setDone()
        {
            const std::lock_guard lock(_mutex);
            _done = true;
        }

        /// Waits until condition(arrivals) holds; false when it does not in time or the peer is gone.
        template <class Condition>
        bool wait(Condition&& condition)
        {
            std::unique_lock lock(_mutex);
            _changed.wait_for(lock, kPatience, [&] { return _lost || condition(_arrivals); });
            return condition(_arrivals);
        }
        [[nodiscard]] bool lost() const
        {
            const std::lock_guard lock(_mutex);
            return _lost;
        }
        bool waitDrained()
        {
            std::unique_lock lock(_mutex);
            return _changed.wait_for(lock, kPatience, [&] { return _drained || _lost; }) && _drained;
        }
        [[nodiscard]] std::vector<Arrival> arrivals() const
        {
            const std::lock_guard lock(_mutex);
            return _arrivals;
        }

    private:
        std::shared_ptr<InSituDataStore> _store;
        std::chrono::milliseconds _delay;
        int64_t _delivered = 0;   // the receive thread's own
        mutable std::mutex _mutex;
        std::condition_variable _changed;
        std::vector<Arrival> _arrivals;
        bool _done = false, _drained = false, _lost = false;
    };

    /// What request i sets the marker to in the display scenario: 0 or 1 in turn.
    inline int markerOf(const int request) { return (request + 1) % 2; }

    /// `afterEach(revision)` is called once a request's snapshot is in the store.
    template <class AfterEach>
    json steer(const Run& run, TransportReceiver& receiver, TimedReader& reader, AfterEach&& afterEach)
    {
        json rows = json::array();
        std::mt19937 random(static_cast<uint32_t>(run.id));
        if (!reader.wait([&](const auto& a) { return a.size() >= 2 && a.back().step >= run.warmup; })) {
            throw std::runtime_error("no snapshots to steer by");
        }
        for (int i = 0; i < run.requests; ++i) {
            // At a random phase of the step, or requests would lock onto the snapshots' rhythm.
            const auto seen = reader.arrivals();
            const auto& a = seen[seen.size() - 2];
            const auto& b = seen.back();
            const double stepNs = static_cast<double>(b.stored - a.stored) / std::max(1, b.step - a.step);
            std::this_thread::sleep_for(std::chrono::nanoseconds(
                static_cast<int64_t>(stepNs * std::uniform_real_distribution(0.0, 1.0)(random))));

            const int64_t sent = now();
            const auto response = receiver.call("setSource", {{"value", 1.0 + 0.01 * i}, {"marker", markerOf(i)}}, kPatience);
            const int64_t answered = now();
            if (!response.contains("steering")) throw std::runtime_error("steering failed: " + response.dump());
            const int64_t applied = response["result"].get<int64_t>();
            if (applied < sent || applied > answered) throw std::runtime_error("the processes' clocks disagree");
            const auto revision = response["steering"]["revision"].get<uint32_t>();
            const auto carries = [revision](const Arrival& x) { return x.revision >= revision; };
            if (!reader.wait([&](const auto& x) { return !x.empty() && carries(x.back()); })) {
                throw std::runtime_error("no snapshot carried the change");
            }
            const auto all = reader.arrivals();
            const auto first = std::find_if(all.begin(), all.end(), carries);
            rows.push_back({i, revision, sent, applied, answered, response["steering"]["step"], first->step,
                first->delivered, first->stored});
            afterEach(revision);
        }
        receiver.call("bench.stop", nullptr, kPatience);
        return rows;
    }

    /// Receives a whole run. `work(receiver, reader, store)` is called once connected: it calls
    /// announceReady() and returns what to add to the result.
    template <class Work>
    json receiveRun(const Run& run, Work&& work)
    {
        const auto store = std::make_shared<InSituDataStore>();
        std::shared_ptr<SharedMemoryTransport> shm;
        std::shared_ptr<Transport> inner;
        if (run.transport == "shm") inner = shm = std::make_shared<SharedMemoryTransport>(SharedMemoryConfig{.name = run.channel});
        else inner = std::make_shared<NetworkServerTransport>(networkConfig(run));
        const auto reader = std::make_shared<TimedReader>(inner, store, run.delayMs);
        TransportReceiver receiver(reader, store);
        receiver.setOnNotification([&](const std::string& method, const json&) {
            if (method == "bench.done") reader->setDone();
        });
        const int64_t deadline = now() + std::chrono::nanoseconds(kPatience).count();
        while (!receiver.start()) {   // shared memory: until the simulation has made the region
            if (run.transport == "tcp" || now() > deadline) throw std::runtime_error(inner->lastError());
            std::this_thread::sleep_for(10ms);
        }
        json result = work(receiver, *reader, *store);
        if (!reader->waitDrained()) throw std::runtime_error("the simulation did not finish");
        const auto stats = receiver.stats();
        receiver.notify("bench.bye");
        json arrivals = json::array();
        for (const auto& a : reader->arrivals()) arrivals.push_back({a.step, a.revision, a.delivered, a.stored});
        receiver.stop();
        result.update({{"received", stats.receivedSnapshots}, {"undecoded", stats.deserializeErrors},
            {"torn", shm ? shm->tornReads() : 0}, {"arrivals", std::move(arrivals)}});
        return result;
    }

    /// The simulation starts stepping.
    inline void announceReady(TransportReceiver& receiver)
    {
        if (!receiver.call("bench.ready", nullptr, kPatience).contains("result")) {
            throw std::runtime_error("the simulation did not answer");
        }
    }

    /// Runs one side of a run in this process and leaves its result, or its error, in a file.
    template <class Play>
    int playRole(const std::string& role, const std::string& config, const std::string& resultFile, Play&& play)
    {
        json result;
        try {
            result = play(json::parse(config).get<Run>());
        } catch (const std::exception& e) {
            result = {{"error", role + ": " + e.what()}};
        }
        std::ofstream(resultFile) << result.dump();
        return result.contains("error") ? 1 : 0;
    }
}
