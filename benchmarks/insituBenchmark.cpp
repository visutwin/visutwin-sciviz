// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// What in-situ coupling costs a simulation, and how long a steering change takes to come back in a
// snapshot. Every run is a fresh pair of processes, a simulation and a receiver, over the public
// API (TransportAdaptor, TransportReceiver); this program starts them and writes the CSV files.
//
//   visutwin-insitu-benchmark --out DIR [--quick] [--scenarios overhead,steering,slow]
//                             [--sizes 64,128] [--sweeps 4,32] [--reps N] [--env key=value]...
//
// benchmarks/README.md describes the scenarios, the files and how to reproduce the summary.
//

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <signal.h>
#include <time.h>
#include <spawn.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include "viz/insitu/networkTransport.h"
#include "viz/insitu/sharedMemoryTransport.h"
#include "viz/insitu/transportAdaptor.h"

extern char** environ;

using namespace vis;
using namespace std::chrono_literals;
using rpc::json;

namespace
{
    /// steady_clock reads one system-wide clock on macOS and Linux, so both processes' times
    /// compare; every steering request checks it (sent <= applied <= answered).
    int64_t now()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    constexpr auto kPatience = 120s;   // for one answer or snapshot

    struct Run
    {
        int id = 0, rep = 0;
        std::string scenario, transport;   // transport: none, shm, tcp
        int n = 0, sweeps = 0, warmup = 0, steps = 0;
        int requests = 0;   // steering changes; the simulation then runs until told to stop
        int delayMs = 0;    // the receiver sleeps this long after each snapshot
        std::string channel;   // shared-memory name or TCP port
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Run, id, rep, scenario, transport, n, sweeps, warmup, steps, requests, delayMs, channel)

    NetworkConfig networkConfig(const Run& run)
    {
        return {.port = static_cast<uint16_t>(std::stoi(run.channel))};
    }

    // ── The simulation process ─────────────────────────────────────────

    /// Explicit diffusion with a source in the middle, one thread: `sweeps` 7-point sweeps a step.
    class Diffusion
    {
    public:
        explicit Diffusion(const int n) : _n(n)
        {
            for (auto& field : _fields) {
                field = std::make_shared<Volume3D>();
                field->resize({n, n, n});
            }
            // Away from zero, so that no sample becomes a (slow) denormal.
            for (size_t i = 0; i < _fields[0]->data.size(); ++i) {
                _fields[0]->data[i] = _fields[1]->data[i] = 1.0f + 0.001f * static_cast<float>(i * 2654435761u % 1000);
            }
        }

        void setSource(const float source) { _source = source; }

        void advance(const int sweeps)
        {
            for (int s = 0; s < sweeps; ++s) {
                sweep(_fields[0]->data.data(), _fields[1]->data.data());
                std::swap(_fields[0], _fields[1]);
                _fields[0]->at(_n / 2, _n / 2, _n / 2) += _source;
            }
            _fields[0]->touch();
        }

        [[nodiscard]] std::shared_ptr<Volume3D> field() const { return _fields[0]; }

        /// FNV-1a over the samples: equal runs end in equal fields.
        [[nodiscard]] std::string checksum() const
        {
            uint64_t h = 14695981039346656037ull;
            for (const float v : _fields[0]->data) {
                uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof bits);
                h = (h ^ bits) * 1099511628211ull;
            }
            char text[17];
            std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(h));
            return text;
        }

    private:
        void sweep(const float* __restrict in, float* __restrict out) const
        {
            const ptrdiff_t n = _n, slab = n * n;
            for (ptrdiff_t k = 1; k < n - 1; ++k) {
                for (ptrdiff_t j = 1; j < n - 1; ++j) {
                    const ptrdiff_t row = k * slab + j * n;
                    for (ptrdiff_t c = row + 1; c < row + n - 1; ++c) {
                        out[c] = in[c] + 0.1f * (in[c - 1] + in[c + 1] + in[c - n] + in[c + n] + in[c - slab] +
                                                 in[c + slab] - 6.0f * in[c]);
                    }
                }
            }
        }

        int _n;
        float _source = 1.0f;
        std::shared_ptr<Volume3D> _fields[2];
    };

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
        TransportStatus receive(TransportMessage& out) override { return _inner->receive(out); }
        [[nodiscard]] std::string lastError() const override { return _inner->lastError(); }

    protected:
        std::shared_ptr<Transport> _inner;
    };

    /// Times the sending of snapshots, the release of the message included.
    class TimedSender final : public ForwardingTransport
    {
    public:
        using ForwardingTransport::ForwardingTransport;
        TransportStatus send(TransportMessage message) override
        {
            if (message.kind != MessageKind::Binary) return _inner->send(std::move(message));
            const int64_t start = now();
            const auto status = _inner->send(std::move(message));
            _sendNs += now() - start;
            return status;
        }
        [[nodiscard]] int64_t takeSendNs() { return std::exchange(_sendNs, 0); }

    private:
        int64_t _sendNs = 0;
    };

    json simulate(const Run& run)
    {
        Diffusion solver(run.n);
        std::shared_ptr<TimedSender> transport;
        std::unique_ptr<TransportAdaptor> adaptor;
        bool ready = false, stop = false, bye = false;

        if (run.transport != "none") {
            std::shared_ptr<Transport> inner;
            if (run.transport == "shm") {
                InSituDataStore::Snapshot first;
                first.volumes["field"] = solver.field();
                inner = std::make_shared<SharedMemoryTransport>(SharedMemoryConfig{
                    .name = run.channel, .bufferSize = serializedSnapshotBytes(first), .isWriter = true});
            } else {
                inner = std::make_shared<NetworkClientTransport>(networkConfig(run));
            }
            const int64_t deadline = now() + std::chrono::nanoseconds(kPatience).count();
            while (!inner->open()) {   // TCP: until the receiver listens
                if (run.transport == "shm" || now() > deadline) throw std::runtime_error(inner->lastError());
                std::this_thread::sleep_for(10ms);
            }
            transport = std::make_shared<TimedSender>(inner);
            adaptor = std::make_unique<TransportAdaptor>(transport);
            auto& methods = adaptor->rpc();
            methods.on("setSource", [&](const json& p) {
                const int64_t applied = now();
                solver.setSource(p.at("value").get<float>());
                return json(applied);
            });
            methods.on("bench.ready", [&](const json&) { return json(ready = true); }, rpc::Effect::ReadOnly);
            methods.on("bench.stop", [&](const json&) { return json(stop = true); }, rpc::Effect::ReadOnly);
            methods.on("bench.bye", [&](const json&) { return json(bye = true); }, rpc::Effect::ReadOnly);
            while (!ready) {
                adaptor->pollControl();
                if (!transport->isOpen() || now() > deadline) throw std::runtime_error("the receiver never got ready");
                std::this_thread::sleep_for(1ms);
            }
        }

        json steps = json::array();
        const auto more = [&](const int step) { return run.requests > 0 ? !stop : step < run.warmup + run.steps; };
        for (int step = 0; more(step); ++step) {
            const int64_t begin = now();
            if (adaptor) adaptor->beginTimestep(step, step);
            const int64_t polled = now();
            solver.advance(run.sweeps);
            const int64_t computed = now();
            if (adaptor) {
                adaptor->publishVolume("field", solver.field());
                adaptor->endTimestep();
                if (!transport->isOpen()) throw std::runtime_error("the receiver went away: " + transport->lastError());
            }
            const int64_t end = now();
            const int64_t send = transport ? transport->takeSendNs() : 0;
            steps.push_back({step, begin, polled - begin, computed - polled, end - computed - send, send, end - begin});
        }

        json result = {{"steps", std::move(steps)}, {"checksum", solver.checksum()}};
        if (adaptor) {
            const auto stats = adaptor->stats();
            result["messageBytes"] = stats.lastMessageBytes;
            result["sent"] = stats.publishedTimesteps;
            result["sendErrors"] = stats.sendErrors;
            const int64_t deadline = now() + std::chrono::nanoseconds(kPatience).count();
            while (adaptor->notify("bench.done") == TransportStatus::WouldBlock && now() < deadline) {
                std::this_thread::sleep_for(1ms);
            }
            // The receiver drains what is on its way, then says so.
            while (!bye && transport->isOpen() && now() < deadline) {
                adaptor->pollControl();
                std::this_thread::sleep_for(1ms);
            }
            transport->close();
        }
        return result;
    }

    // ── The receiver process ───────────────────────────────────────────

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

    json steer(const Run& run, TransportReceiver& receiver, TimedReader& reader)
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
            const auto response = receiver.call("setSource", {{"value", 1.0 + 0.01 * i}}, kPatience);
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
        }
        receiver.call("bench.stop", nullptr, kPatience);
        return rows;
    }

    json receive(const Run& run)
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
        if (!receiver.call("bench.ready", nullptr, kPatience).contains("result")) {
            throw std::runtime_error("the simulation did not answer");
        }
        json steering = run.requests > 0 ? steer(run, receiver, *reader) : json::array();
        if (!reader->waitDrained()) throw std::runtime_error("the simulation did not finish");
        const auto stats = receiver.stats();
        receiver.notify("bench.bye");
        json arrivals = json::array();
        for (const auto& a : reader->arrivals()) arrivals.push_back({a.step, a.revision, a.delivered, a.stored});
        receiver.stop();
        return {{"received", stats.receivedSnapshots}, {"undecoded", stats.deserializeErrors},
            {"torn", shm ? shm->tornReads() : 0}, {"arrivals", std::move(arrivals)}, {"steering", std::move(steering)}};
    }

    int playRole(const std::string& role, const std::string& config, const std::string& resultFile)
    {
        json result;
        try {
            const Run run = json::parse(config).get<Run>();
            result = role == "simulation" ? simulate(run) : receive(run);
        } catch (const std::exception& e) {
            result = {{"error", role + ": " + e.what()}};
        }
        std::ofstream(resultFile) << result.dump();
        return result.contains("error") ? 1 : 0;
    }

    // ── The driver ─────────────────────────────────────────────────────

    uint64_t availableMemory()
    {
#ifdef __APPLE__
        vm_statistics64_data_t vm{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) != KERN_SUCCESS) return 0;
        return (uint64_t{vm.free_count} + vm.inactive_count) * static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
#else
        return static_cast<uint64_t>(::sysconf(_SC_AVPHYS_PAGES)) * static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
#endif
    }

    /// How long this machine has slept since it booted. A run it slept through measures the sleep.
    int64_t sleptNs()
    {
        const auto read = [](const clockid_t clock) {
            timespec t{};
            ::clock_gettime(clock, &t);
            return int64_t{t.tv_sec} * 1'000'000'000 + t.tv_nsec;
        };
#ifdef __APPLE__
        return read(CLOCK_MONOTONIC_RAW) - read(CLOCK_UPTIME_RAW);
#else
        return read(CLOCK_BOOTTIME) - read(CLOCK_MONOTONIC);
#endif
    }

    /// Why the run cannot be made here; empty when it can.
    std::string obstacle(const Run& run)
    {
        const uint64_t volume = sizeof(float) * static_cast<uint64_t>(run.n) * run.n * run.n;
        const uint64_t message = volume + 4096;   // with room for the headers
        if (run.transport == "tcp" && message > NetworkConfig{}.maxMessageBytes) return "over the TCP message limit";
        if (run.transport != "none" && message > UINT32_MAX) return "over the snapshot format's 4 GiB";
        // The solver's two fields; the chunk and the message; the region's two buffers, or TCP's
        // waiting message and the one being written; the reader's copy, the decoded volume and the
        // one it replaces.
        const uint64_t copies = run.transport == "none" ? 2 : 9;
        const uint64_t available = availableMemory();
        if (copies * volume > available) {
            return "needs " + std::to_string(copies * volume >> 20) + " MiB of memory; " +
                   std::to_string(available >> 20) + " MiB available";
        }
#ifdef __linux__
        struct statvfs fs{};
        if (run.transport == "shm" && ::statvfs("/dev/shm", &fs) == 0 && 2 * message > uint64_t{fs.f_bavail} * fs.f_frsize) {
            return "/dev/shm is too small";
        }
#endif
        return {};
    }

    /// A loopback port nobody listens on. Below the ephemeral ranges, where a client retrying before
    /// its server is up could be given the same port and connect to itself.
    std::string freePort()
    {
        constexpr int first = 20000, count = 12000;
        static int next = static_cast<int>(::getpid()) % count;
        for (int tried = 0; tried < count; ++tried) {
            const int port = first + next;
            next = (next + 1) % count;
            if (NetworkServerTransport probe({.port = static_cast<uint16_t>(port)}); probe.listen()) return std::to_string(port);
        }
        throw std::runtime_error("no free port");
    }

    pid_t start(const std::string& self, const std::string& role, const std::string& config, const std::string& resultFile)
    {
        std::vector<std::string> args = {self, "--role", role, config, resultFile};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);
        pid_t pid = -1;
        return ::posix_spawn(&pid, self.c_str(), nullptr, nullptr, argv.data(), environ) == 0 ? pid : -1;
    }

    json finishRole(const pid_t pid, const std::string& resultFile)
    {
        int status = 0;
        if (pid < 0 || ::waitpid(pid, &status, 0) != pid) return {{"error", "could not start a process"}};
        std::ifstream in(resultFile);
        json result = json::parse(in, nullptr, false);
        in.close();
        std::filesystem::remove(resultFile);
        if (!result.is_object()) return {{"error", "a process died with status " + std::to_string(status)}};
        return result;
    }

    std::vector<int> numbers(const std::string& list)
    {
        std::vector<int> out;
        std::stringstream in(list);
        for (std::string item; std::getline(in, item, ',');) out.push_back(std::stoi(item));
        return out;
    }

    struct Options
    {
        std::string out;
        bool quick = false;
        std::string scenarios = "overhead,steering,slow";
        std::vector<int> sizes = {64, 128, 256, 512}, sweeps = {4, 32};
        int reps = 5;
        std::vector<std::pair<std::string, std::string>> environment;
    };

    /// Steps and requests of one run, fewer where a step is dearer.
    struct Length { int warmup, steps, requests; };
    Length lengthFor(const Options& o, const int n)
    {
        if (o.quick) return {3, 20, 5};
        return n <= 64 ? Length{20, 200, 40} : n <= 128 ? Length{10, 100, 40} : n <= 256 ? Length{5, 20, 15} : Length{2, 8, 6};
    }

    std::vector<Run> plan(const Options& o)
    {
        std::vector<Run> runs;
        const std::vector<std::string> kinds = {"none", "shm", "tcp"};
        const auto wants = [&](const char* s) { return o.scenarios.find(s) != std::string::npos; };
        for (int rep = 0; rep < o.reps; ++rep) {
            for (const int n : o.sizes) {
                const auto [warmup, steps, requests] = lengthFor(o, n);
                for (const int sweeps : o.sweeps) {
                    // The baseline and the transports side by side, in turning order, so drift
                    // (temperature, other load) falls on all alike.
                    for (size_t i = 0; wants("overhead") && i < kinds.size(); ++i) {
                        runs.push_back({.rep = rep, .scenario = "overhead", .transport = kinds[(i + static_cast<size_t>(rep)) % kinds.size()],
                            .n = n, .sweeps = sweeps, .warmup = warmup, .steps = steps});
                    }
                    for (size_t i = 0; wants("steering") && i < 2; ++i) {
                        runs.push_back({.rep = rep, .scenario = "steering", .transport = kinds[1 + (i + static_cast<size_t>(rep)) % 2],
                            .n = n, .sweeps = sweeps, .warmup = warmup, .requests = requests});
                    }
                }
                // Its effect is far above the noise: two sizes and three repetitions are enough.
                if (!wants("slow") || rep >= 3 || (!o.quick && n != 128 && n != 256)) continue;
                for (const int delay : o.quick ? std::vector{20} : std::vector{0, 100, 400}) {
                    for (const char* kind : {"shm", "tcp"}) {
                        runs.push_back({.rep = rep, .scenario = "slow", .transport = kind, .n = n, .sweeps = o.sweeps.front(),
                            .warmup = warmup, .steps = delay >= 400 ? 10 : 30, .delayMs = delay});
                    }
                }
            }
        }
        for (size_t i = 0; i < runs.size(); ++i) {
            runs[i].id = static_cast<int>(i);
            if (runs[i].transport == "shm") runs[i].channel = "/vtbench_" + std::to_string(::getpid()) + "_" + std::to_string(i);
        }
        return runs;
    }

    /// Text safe in a CSV cell.
    std::string cell(std::string s)
    {
        std::replace(s.begin(), s.end(), '"', '\'');
        return '"' + s + '"';
    }

    void rowOf(std::ofstream& out, const int run, const json& values)
    {
        out << run;
        for (const auto& v : values) out << ',' << v.dump();
        out << '\n';
    }

    int drive(const std::string& self, const Options& o)
    {
        const std::filesystem::path dir = o.out;
        std::filesystem::create_directories(dir);
        {
            std::ofstream env(dir / "environment.csv");
            env << "key,value\ncompiler," << cell(__VERSION__) << "\nbuild_type," << cell(VISUTWIN_BENCHMARK_BUILD_TYPE)
                << "\nhardware_threads," << std::thread::hardware_concurrency() << '\n';
            for (const auto& [key, value] : o.environment) env << key << ',' << cell(value) << '\n';
        }
        std::ofstream runsCsv(dir / "runs.csv"), stepsCsv(dir / "steps.csv"), arrivalsCsv(dir / "snapshots.csv"),
            steeringCsv(dir / "steering.csv");
        runsCsv << "run,rep,scenario,transport,n,sweeps,warmup,delay_ms,status,reason,steps,message_bytes,sent,send_errors,"
                   "received,dropped,torn,undecoded,checksum,load_average\n";
        stepsCsv << "run,step,begin_ns,poll_ns,compute_ns,serialize_ns,send_ns,total_ns\n";
        arrivalsCsv << "run,step,revision,delivered_ns,stored_ns\n";
        steeringCsv << "run,request,revision,sent_ns,applied_ns,answered_ns,applied_step,snapshot_step,delivered_ns,stored_ns\n";

        auto runs = plan(o);
        int failures = 0;
        std::map<std::string, std::string> checksums;   // by problem: runs without steering must agree
        constexpr int kMaxSleeps = 20;
        int sleeps = 0;
        for (size_t index = 0; index < runs.size(); ++index) {
            auto& run = runs[index];
            if (run.transport == "tcp") run.channel = freePort();   // now: a port free earlier may be taken since
            double load = 0.0;
            ::getloadavg(&load, 1);
            std::string status = "ok", reason = obstacle(run);
            json sim = json::object(), seen = json::object();
            if (!reason.empty()) {
                status = "skipped";
            } else {
                const int64_t sleptBefore = sleptNs();
                const std::string config = json(run).dump();
                const std::string simFile = (dir / "simulation.tmp").string(), receiverFile = (dir / "receiver.tmp").string();
                const bool coupled = run.transport != "none";
                const pid_t receiver = coupled ? start(self, "receiver", config, receiverFile) : -1;
                sim = finishRole(start(self, "simulation", config, simFile), simFile);
                // It would wait for a simulation that failed.
                if (coupled && receiver > 0 && sim.contains("error")) ::kill(receiver, SIGTERM);
                if (coupled) seen = finishRole(receiver, receiverFile);
                reason = sim.value("error", seen.value("error", std::string()));
                if (reason.empty() && run.requests == 0) {
                    const auto problem = std::to_string(run.n) + "/" + std::to_string(run.sweeps) + "/" + std::to_string(run.warmup + run.steps);
                    const auto checksum = sim["checksum"].get<std::string>();
                    if (checksums.emplace(problem, checksum).first->second != checksum) reason = "the result differs from the other runs'";
                }
                // Milliseconds of slack: the two clocks are not read at the same instant.
                if (sleptNs() - sleptBefore > 5'000'000) {
                    if (++sleeps <= kMaxSleeps) {
                        std::printf("[%d/%zu] the machine slept: again\n", run.id + 1, runs.size());
                        std::fflush(stdout);
                        --index;
                        continue;
                    }
                    reason = "the machine slept";
                }
                if (!reason.empty()) {
                    status = "failed";
                    ++failures;
                }
            }
            const auto sent = sim.value("sent", int64_t{0}), received = seen.value("received", int64_t{0});
            runsCsv << run.id << ',' << run.rep << ',' << run.scenario << ',' << run.transport << ',' << run.n << ',' << run.sweeps << ','
                    << run.warmup << ',' << run.delayMs << ',' << status << ',' << cell(reason) << ','
                    << (sim.contains("steps") ? sim["steps"].size() : 0) << ',' << sim.value("messageBytes", int64_t{0}) << ',' << sent << ','
                    << sim.value("sendErrors", int64_t{0}) << ',' << received << ',' << sent - received << ','
                    << seen.value("torn", int64_t{0}) << ',' << seen.value("undecoded", int64_t{0}) << ','
                    << sim.value("checksum", std::string()) << ',' << load << std::endl;
            if (status == "ok") {
                for (const auto& s : sim["steps"]) rowOf(stepsCsv, run.id, s);
                if (seen.contains("arrivals")) for (const auto& a : seen["arrivals"]) rowOf(arrivalsCsv, run.id, a);
                if (seen.contains("steering")) for (const auto& r : seen["steering"]) rowOf(steeringCsv, run.id, r);
            }
            std::printf("[%d/%zu] %s %s %d^3 x%d%s: %s%s%s\n", run.id + 1, runs.size(), run.scenario.c_str(), run.transport.c_str(),
                run.n, run.sweeps, run.delayMs ? (" delay " + std::to_string(run.delayMs) + " ms").c_str() : "", status.c_str(),
                reason.empty() ? "" : ": ", reason.c_str());
            std::fflush(stdout);
        }
        std::printf("%zu runs, %d failed; CSV files in %s\n", runs.size(), failures, dir.string().c_str());
        return failures == 0 ? 0 : 1;
    }

    [[noreturn]] void usage(const std::string& why)
    {
        std::fprintf(stderr, "%s\nusage: visutwin-insitu-benchmark --out DIR [--quick] [--scenarios overhead,steering,slow]\n"
                             "       [--sizes 64,128] [--sweeps 4,32] [--reps N] [--env key=value]...\n", why.c_str());
        std::exit(2);
    }
}

int main(const int argc, char** argv)
{
    if (argc == 5 && std::string(argv[1]) == "--role") return playRole(argv[2], argv[3], argv[4]);

    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quick") {
            o.quick = true;
            o.sizes = {16, 32};
            o.sweeps = {1};
            o.reps = 1;
            continue;
        }
        if (i + 1 >= argc) usage("no value after " + arg);
        const std::string value = argv[++i];
        try {
            if (arg == "--out") o.out = value;
            else if (arg == "--scenarios") o.scenarios = value;
            else if (arg == "--sizes") o.sizes = numbers(value);
            else if (arg == "--sweeps") o.sweeps = numbers(value);
            else if (arg == "--reps") o.reps = std::stoi(value);
            else if (arg == "--env" && value.find('=') != std::string::npos) {
                o.environment.emplace_back(value.substr(0, value.find('=')), value.substr(value.find('=') + 1));
            } else usage("unknown option " + arg);
        } catch (const std::exception&) {
            usage("bad value for " + arg + ": " + value);
        }
    }
    if (o.out.empty()) usage("--out is needed");
    if (o.sizes.empty() || o.sweeps.empty() || std::ranges::min(o.sizes) < 4 || std::ranges::max(o.sizes) > 1024 ||
        std::ranges::min(o.sweeps) < 1) {
        usage("sizes are 4 to 1024, sweeps at least 1");
    }
    return drive(std::filesystem::absolute(argv[0]).string(), o);
}
