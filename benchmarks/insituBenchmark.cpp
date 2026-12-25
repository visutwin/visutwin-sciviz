// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// What in-situ coupling costs a simulation, and how long a steering change takes to come back in a
// snapshot. Every run is a fresh pair of processes, a simulation and a receiver, over the public
// API (TransportAdaptor, TransportReceiver); this program starts them and writes the CSV files.
//
//   visutwin-insitu-benchmark --out DIR [--quick] [--scenarios overhead,steering,slow,display]
//                             [--viewer PROGRAM] [--check]
//                             [--solver diffusion|flow] [--threads N]
//                             [--sizes 64,128] [--sweeps 4,32] [--reps N] [--env key=value]...
//
// benchmarks/README.md describes the scenarios, the files and how to reproduce the summary.
//

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <signal.h>
#include <time.h>
#include <spawn.h>
#include <sys/statvfs.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include "insituBenchmarkShared.h"
#include "latticeBoltzmann.h"

extern char** environ;

using namespace bench;

namespace
{
    // ── The simulation process ─────────────────────────────────────────

    class Solver
    {
    public:
        virtual ~Solver() = default;

        /// `value` is about 1; `side` is 0 or 1.
        virtual void steer(float value, int side) = 0;

        /// From now on a block in the middle holds this value after every step.
        void setMarker(const float value) { _marker = value; }

        void advance(const int sweeps)
        {
            compute(sweeps);
            const auto f = field();
            const int n = f->dims[0];
            if (_marker) {
                for (int k = n * 3 / 8; k < n * 5 / 8; ++k)
                    for (int j = n * 3 / 8; j < n * 5 / 8; ++j)
                        for (int i = n * 3 / 8; i < n * 5 / 8; ++i) f->at(i, j, k) = *_marker;
            }
            f->touch();
        }

        [[nodiscard]] virtual std::shared_ptr<Volume3D> field() const = 0;

        /// FNV-1a over the samples: equal runs end in equal fields.
        [[nodiscard]] std::string checksum() const
        {
            uint64_t h = 14695981039346656037ull;
            for (const float v : field()->data) {
                if (!std::isfinite(v)) throw std::runtime_error("the simulation blew up");
                uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof bits);
                h = (h ^ bits) * 1099511628211ull;
            }
            char text[17];
            std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(h));
            return text;
        }

    protected:
        virtual void compute(int sweeps) = 0;

    private:
        std::optional<float> _marker;
    };

    /// Explicit diffusion with a source in the middle, one thread: `sweeps` 7-point sweeps a step.
    class Diffusion final : public Solver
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

        void steer(const float value, int) override { _source = value; }
        [[nodiscard]] std::shared_ptr<Volume3D> field() const override { return _fields[0]; }

    private:
        void compute(const int sweeps) override
        {
            for (int s = 0; s < sweeps; ++s) {
                sweep(_fields[0]->data.data(), _fields[1]->data.data());
                std::swap(_fields[0], _fields[1]);
                _fields[0]->at(_n / 2, _n / 2, _n / 2) += _source;
            }
        }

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

    /// Flow past a sphere on all cores, at a Reynolds number of about 100: `sweeps` time steps a
    /// step, which publishes the speed over the first inflow's.
    class Flow final : public Solver
    {
    public:
        Flow(const int n, const int threads)
            : _n(n), _team(threads),
              _lattice({.nx = n, .ny = n, .nz = n,
                  .viscosity = std::max(kInflow * n / 5.0f / 100.0f, LatticeBoltzmann::kMinViscosity),
                  .ends = LatticeBoltzmann::Ends::Tunnel, .inflow = kInflow}, _team)
        {
            _speed->resize({n, n, n});
            place(1);
        }

        void steer(const float value, const int side) override
        {
            _lattice.setInflow(kInflow * value);
            place(side);
        }
        [[nodiscard]] std::shared_ptr<Volume3D> field() const override { return _speed; }

    private:
        static constexpr float kInflow = 0.05f;

        void place(const int side)
        {
            const float n = static_cast<float>(_n);
            _lattice.setSphere({0.3f * n, (side ? 0.55f : 0.45f) * n, 0.5f * n}, 0.1f * n);
        }
        void compute(const int sweeps) override
        {
            for (int s = 1; s < sweeps; ++s) _lattice.step();
            _lattice.step(_speed->data.data(), 1.0f / kInflow);
        }

        int _n;
        ThreadTeam _team;
        LatticeBoltzmann _lattice;
        std::shared_ptr<Volume3D> _speed = std::make_shared<Volume3D>();
    };

    std::unique_ptr<Solver> makeSolver(const Run& run)
    {
        if (run.solver == "flow") return std::make_unique<Flow>(run.n, run.threads);
        return std::make_unique<Diffusion>(run.n);
    }

    json simulate(const Run& run)
    {
        const auto owned = makeSolver(run);
        Solver& solver = *owned;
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
                const int side = p.at("marker").get<int>();
                solver.steer(p.at("value").get<float>(), side);
                if (run.scenario == "display") solver.setMarker(2.0f * static_cast<float>(side));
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

    json receive(const Run& run)
    {
        return receiveRun(run, [&](TransportReceiver& receiver, TimedReader& reader, InSituDataStore&) {
            announceReady(receiver);
            json steering = run.requests > 0 ? steer(run, receiver, reader, [](uint32_t) {}) : json::array();
            for (auto& row : steering) row.insert(row.end(), {0, 0, 0});   // nothing is drawn here
            return json{{"steering", std::move(steering)}};
        });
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
        // The diffusion solver's two fields, the flow solver's lattice; the chunk and the message; the region's two buffers, or TCP's
        // waiting message and the one being written; the reader's copy, the decoded volume and the
        // one it replaces.
        const uint64_t copies = run.transport == "none" ? 2 : run.scenario == "display" ? 12 : 9;   // and textures
        const uint64_t lattice = run.solver == "flow" ? volume / sizeof(float) * LatticeBoltzmann::kBytesPerCell : 0;
        const uint64_t needed = copies * volume + lattice, available = availableMemory();
        if (needed > available) {
            return "needs " + std::to_string(needed >> 20) + " MiB of memory; " +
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

    /// Waits until either has ended, and leaves its status to be collected.
    pid_t firstToEnd()
    {
        siginfo_t ended{};
        while (::waitid(P_ALL, 0, &ended, WEXITED | WNOWAIT) != 0 && errno == EINTR) {}
        return ended.si_pid;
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
        std::vector<int> sizes = {64, 128, 256, 512}, sweeps;   // empty: the solver's own
        int reps = 5;
        std::string solver = "diffusion";
        int threads = 0;
        std::string viewer;   // the program that draws, for the display scenario
        bool check = false;   // display: check the pixels, which spoils the times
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
                    for (size_t i = 0; wants("display") && i < 2; ++i) {
                        runs.push_back({.rep = rep, .scenario = "display", .transport = kinds[1 + (i + static_cast<size_t>(rep)) % 2],
                            .n = n, .sweeps = sweeps, .warmup = warmup, .requests = requests,
                            .captures = o.check ? std::filesystem::absolute(o.out).string() : ""});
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
            runs[i].solver = o.solver;
            runs[i].threads = o.threads;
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
                << "\nhardware_threads," << std::thread::hardware_concurrency()
                << "\nsolver," << o.solver << "\nsolver_threads,"
                << (o.solver == "flow" ? o.threads ? o.threads : static_cast<int>(std::thread::hardware_concurrency()) : 1) << '\n';
            for (const auto& [key, value] : o.environment) env << key << ',' << cell(value) << '\n';
        }
        std::string display;   // as the viewer reports it; goes into environment.csv once known
        std::ofstream runsCsv(dir / "runs.csv"), stepsCsv(dir / "steps.csv"), arrivalsCsv(dir / "snapshots.csv"),
            steeringCsv(dir / "steering.csv"), framesCsv(dir / "frames.csv");
        runsCsv << "run,rep,scenario,transport,n,sweeps,warmup,delay_ms,status,reason,steps,message_bytes,sent,send_errors,"
                   "received,dropped,torn,undecoded,checksum,load_average\n";
        stepsCsv << "run,step,begin_ns,poll_ns,compute_ns,serialize_ns,send_ns,total_ns\n";
        arrivalsCsv << "run,step,revision,delivered_ns,stored_ns\n";
        steeringCsv << "run,request,revision,sent_ns,applied_ns,answered_ns,applied_step,snapshot_step,delivered_ns,stored_ns,"
                       "frame_ns,submitted_ns,presented_ns\n";
        framesCsv << "run,frame,phase,begin_ns,step,revision,submitted_ns,presented_ns\n";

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
                const pid_t receiver = coupled ? start(run.scenario == "display" ? o.viewer : self, "receiver", config, receiverFile) : -1;
                const pid_t simulation = start(self, "simulation", config, simFile);
                // Either would wait for the other when that one failed.
                if (coupled && receiver > 0 && simulation > 0 && firstToEnd() == receiver) {
                    seen = finishRole(receiver, receiverFile);
                    if (seen.contains("error")) ::kill(simulation, SIGTERM);
                    sim = finishRole(simulation, simFile);
                    reason = seen.value("error", sim.value("error", std::string()));
                } else {
                    sim = finishRole(simulation, simFile);
                    if (receiver > 0 && sim.contains("error")) ::kill(receiver, SIGTERM);
                    if (coupled) seen = finishRole(receiver, receiverFile);
                    reason = sim.value("error", seen.value("error", std::string()));
                }
                if (run.transport == "shm") ::shm_unlink(run.channel.c_str());   // left by a simulation that was stopped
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
                if (seen.contains("frames")) for (const auto& f : seen["frames"]) rowOf(framesCsv, run.id, f);
                if (display.empty() && seen.contains("display")) {
                    display = seen["display"].get<std::string>();
                    std::ofstream(dir / "environment.csv", std::ios::app) << "display," << cell(display) << '\n';
                }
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
        std::fprintf(stderr, "%s\nusage: visutwin-insitu-benchmark --out DIR [--quick] [--scenarios overhead,steering,slow,display]\n"
                             "       [--viewer PROGRAM] [--check]\n"
                             "       [--solver diffusion|flow] [--threads N]\n"
                             "       [--sizes 64,128] [--sweeps 4,32] [--reps N] [--env key=value]...\n", why.c_str());
        std::exit(2);
    }
}

int main(const int argc, char** argv)
{
    if (argc == 5 && std::string(argv[1]) == "--role") {
        const std::string role = argv[2];
        return playRole(role, argv[3], argv[4], [&](const Run& run) { return role == "simulation" ? simulate(run) : receive(run); });
    }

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
        if (arg == "--check") {
            o.check = true;
            continue;
        }
        if (i + 1 >= argc) usage("no value after " + arg);
        const std::string value = argv[++i];
        try {
            if (arg == "--out") o.out = value;
            else if (arg == "--scenarios") o.scenarios = value;
            else if (arg == "--viewer") o.viewer = std::filesystem::absolute(value).string();
            else if (arg == "--sizes") o.sizes = numbers(value);
            else if (arg == "--sweeps") o.sweeps = numbers(value);
            else if (arg == "--solver") o.solver = value;
            else if (arg == "--threads") o.threads = std::stoi(value);
            else if (arg == "--reps") o.reps = std::stoi(value);
            else if (arg == "--env" && value.find('=') != std::string::npos) {
                o.environment.emplace_back(value.substr(0, value.find('=')), value.substr(value.find('=') + 1));
            } else usage("unknown option " + arg);
        } catch (const std::exception&) {
            usage("bad value for " + arg + ": " + value);
        }
    }
    if (o.out.empty()) usage("--out is needed");
    if (o.solver != "diffusion" && o.solver != "flow") usage("solvers are diffusion and flow");
    if (o.threads < 0 || (o.threads > 0 && o.solver != "flow")) usage("--threads is for the flow solver");
    if (o.sweeps.empty()) o.sweeps = o.solver == "flow" ? std::vector{1, 8} : std::vector{4, 32};
    if (o.scenarios.find("display") != std::string::npos && o.viewer.empty()) usage("the display scenario needs --viewer");
    if (o.sizes.empty() || o.sweeps.empty() || std::ranges::min(o.sizes) < 4 || std::ranges::max(o.sizes) > 1024 ||
        std::ranges::min(o.sweeps) < 1) {
        usage("sizes are 4 to 1024, sweeps at least 1");
    }
    return drive(std::filesystem::absolute(argv[0]).string(), o);
}
