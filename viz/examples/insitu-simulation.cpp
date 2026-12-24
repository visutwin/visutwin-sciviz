// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The simulation half of the two-process in-situ example: no engine, no window, only
// visutwin::viz-insitu. Each step it publishes a density volume and a velocity field through a
// TransportAdaptor, which sends them to visutwin-insitu-viewer as one snapshot and answers the
// viewer's JSON-RPC between steps. Start the viewer first for TCP, this first for shared memory.
//
//   visutwin-insitu-simulation [--tcp [host:]port | --shm /name] [--token secret] [--every N] [--steps N]
//                             [--grid N] [--buffer MiB]
//
// Defaults: --tcp 127.0.0.1:9876, every step, until Ctrl-C or the viewer goes, a 48^3 density. The
// shared-memory buffers are sized for the grid; --buffer sets them by hand.
//
// Beside the adaptor's own methods (pause, resume, setFrequency, status, ...) it answers
//   setOrbitSpeed {value}   radians per time unit the blob goes round (default 0.8)
//   setSharpness  {value}   how tight the blob is (default 1)
//   reset                   back to time 0
// and sends the viewer a "lap" notification each time the blob comes round.
//

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <format>
#include <memory>
#include <numbers>
#include <string>
#include <thread>

#include "insituBlob.h"
#include "../insitu/networkTransport.h"
#include "../insitu/sharedMemoryTransport.h"
#include "../insitu/transportAdaptor.h"

namespace
{
    std::atomic<bool> stopRequested{false};

    void onSignal(int) { stopRequested.store(true); }

    struct Options
    {
        bool shm = false;
        std::string host = "127.0.0.1";
        uint16_t port = 9876;
        std::string shmName = "/visutwin-insitu";
        std::string token;
        int every = 1;
        long steps = -1;   // -1: until stopped
        int grid = 48;     // density samples along each axis
        size_t bufferMiB = 0;   // 0: from the data
    };

    [[noreturn]] void usage(const char* why)
    {
        std::fprintf(stderr, "%s\nusage: visutwin-insitu-simulation [--tcp [host:]port | --shm /name] [--token secret] "
                             "[--every N] [--steps N] [--grid N] [--buffer MiB]\n", why);
        std::exit(2);
    }

    Options parse(const int argc, char** argv)
    {
        Options o;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() -> std::string {
                if (i + 1 >= argc) usage(("no value after " + arg).c_str());
                return argv[++i];
            };
            if (arg == "--tcp") {
                const std::string v = value();
                const auto colon = v.rfind(':');
                if (colon != std::string::npos) o.host = v.substr(0, colon);
                o.port = static_cast<uint16_t>(std::atoi(v.c_str() + (colon == std::string::npos ? 0 : colon + 1)));
                if (o.port == 0) usage("--tcp needs a port");
            } else if (arg == "--shm") {
                o.shm = true;
                o.shmName = value();
                if (o.shmName.empty() || o.shmName[0] != '/') usage("--shm needs a name starting with '/'");
            } else if (arg == "--token") {
                o.token = value();
            } else if (arg == "--every") {
                o.every = std::max(1, std::atoi(value().c_str()));
            } else if (arg == "--steps") {
                o.steps = std::atol(value().c_str());
            } else if (arg == "--grid") {
                o.grid = std::atoi(value().c_str());
                if (o.grid < 2 || o.grid > 1024) usage("--grid needs a number from 2 to 1024");
            } else if (arg == "--buffer") {
                const long mib = std::atol(value().c_str());
                if (mib < 1 || mib > 4096) usage("--buffer needs MiB, from 1 to 4096");
                o.bufferMiB = static_cast<size_t>(mib);
            } else {
                usage(("unknown option " + arg).c_str());
            }
        }
        return o;
    }

    /// A number from {"value": x}, or an InvalidParams error.
    float valueOf(const vis::rpc::json& params, const float lo, const float hi)
    {
        if (!params.is_object() || !params.contains("value") || !params.at("value").is_number()) {
            throw vis::rpc::Error(vis::rpc::InvalidParams, "params are {\"value\": number}");
        }
        const float v = params.at("value").get<float>();
        if (!(v >= lo && v <= hi)) {
            throw vis::rpc::Error(vis::rpc::InvalidParams, std::format("value must be in [{}, {}]", lo, hi));
        }
        return v;
    }
}

int main(const int argc, char** argv)
{
    const Options options = parse(argc, argv);
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);

    std::shared_ptr<vis::Transport> transport;
    if (options.shm) {
        // The simulation creates the region; the viewer attaches to it.
        size_t bufferSize = options.bufferMiB << 20;
        if (bufferSize == 0) {
            vis::InSituDataStore::Snapshot first;
            first.volumes["density"] = vis::example::blob::density(0.0, 0.0, 1.0f, options.grid);
            first.fields["velocity"] = vis::example::blob::velocity(0.0);
            bufferSize = vis::serializedSnapshotBytes(first) + (1 << 20);
        }
        transport = std::make_shared<vis::SharedMemoryTransport>(
            vis::SharedMemoryConfig{.name = options.shmName, .bufferSize = bufferSize, .isWriter = true});
        if (!transport->open()) {
            std::fprintf(stderr, "%s\n", transport->lastError().c_str());
            return 1;
        }
        std::printf("Shared memory %s is open: start visutwin-insitu-viewer --shm %s\n", options.shmName.c_str(), options.shmName.c_str());
    } else {
        // The viewer listens; this connects, and waits for it if it is not up yet.
        transport = std::make_shared<vis::NetworkClientTransport>(
            vis::NetworkConfig{.host = options.host, .port = options.port, .token = options.token, .role = "simulation"});
        bool said = false;
        while (!transport->open()) {
            if (stopRequested.load()) return 0;
            if (!said) {
                std::printf("Waiting for visutwin-insitu-viewer on %s:%u (%s)\n", options.host.c_str(), options.port,
                    transport->lastError().c_str());
                said = true;
            }
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
        std::printf("Connected to the viewer on %s:%u\n", options.host.c_str(), options.port);
    }

    vis::TransportAdaptor adaptor(transport, {.everyNSteps = options.every});

    // The model's own state: the handlers run on this thread, between steps, so no locks.
    constexpr double dt = 0.05;
    double time = 0.0, angle = 0.0;
    float orbitSpeed = 0.8f, sharpness = 1.0f;
    adaptor.rpc().on("setOrbitSpeed", [&](const vis::rpc::json& p) { return orbitSpeed = valueOf(p, -10.0f, 10.0f); });
    adaptor.rpc().on("setSharpness", [&](const vis::rpc::json& p) { return sharpness = valueOf(p, 0.1f, 10.0f); });
    adaptor.rpc().on("reset", [&](const vis::rpc::json&) {
        time = angle = 0.0;
        return vis::rpc::json(true);
    });

    int lap = 0;
    for (long step = 0; !stopRequested.load() && (options.steps < 0 || step < options.steps); ++step) {
        const auto start = std::chrono::steady_clock::now();
        adaptor.beginTimestep(time, int(step));   // answers the viewer's requests first
        if (!adaptor.paused()) {
            time += dt;
            angle += dt * orbitSpeed;
        }
        adaptor.publishVolume("density", vis::example::blob::density(time, angle, sharpness, options.grid));
        adaptor.publishField("velocity", vis::example::blob::velocity(angle, orbitSpeed));
        adaptor.endTimestep();

        if (const int now = int(std::floor(std::abs(angle) / (2.0 * std::numbers::pi))); now != lap) {
            lap = now;
            adaptor.notify("lap", {{"lap", lap}, {"time", time}, {"step", step}});
        }
        if (!transport->isOpen()) {
            std::printf("The viewer went away\n");
            break;
        }
        std::this_thread::sleep_until(start + std::chrono::milliseconds(50));
    }

    const auto stats = adaptor.stats();
    std::printf("%llu steps, %llu sent (%zu bytes each), %llu send errors, %llu requests answered\n",
        static_cast<unsigned long long>(stats.totalTimesteps), static_cast<unsigned long long>(stats.publishedTimesteps),
        stats.lastMessageBytes, static_cast<unsigned long long>(stats.sendErrors),
        static_cast<unsigned long long>(stats.requestsAnswered));
    if (!stats.lastSendError.empty()) std::printf("Last send error: %s\n", stats.lastSendError.c_str());
    transport->close();
    return 0;
}
