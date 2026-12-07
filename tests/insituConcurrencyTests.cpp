// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// In-situ coupling across threads: the co-processing store's pacing policies with a simulation
// and a render thread running flat out, and a TCP connection reset under threads still using it.

#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <memory>
#include <thread>

#include <sys/socket.h>
#include <unistd.h>

#include "support/check.h"
#include "viz/insitu/coProcessingStore.h"
#include "viz/insitu/networkTransport.h"

using namespace vis;
using namespace vis::test;
using namespace std::chrono_literals;

namespace
{
    void publish(CoProcessingStore& store, const int step)
    {
        store.beginTimestep(step * 0.5, step);
        store.endTimestep();
    }

    void testAtomicSharedPtr()
    {
        std::cout << "AtomicSharedPtr\n";
        // The old value's destructor reads the pointer it was in: a deadlock if it ran inside the lock.
        struct Probe
        {
            vis::detail::AtomicSharedPtr<Probe>* owner = nullptr;
            bool* sawSuccessor = nullptr;
            ~Probe()
            {
                if (owner) *sawSuccessor = owner->load() != nullptr;
            }
        };
        vis::detail::AtomicSharedPtr<Probe> slot;
        bool sawSuccessor = false;
        auto first = std::make_shared<Probe>();
        first->owner = &slot;
        first->sawSuccessor = &sawSuccessor;
        slot.store(std::move(first));
        slot.store(std::make_shared<Probe>());
        check(sawSuccessor, "store() releases the old value outside its lock, the new one already in place");
    }

    void testBufferedOverflow()
    {
        std::cout << "\nBuffered: a producer overflowing the ring while the consumer pops\n";
        CoProcessingStore store(FramePacingPolicy::Buffered);
        store.setBufferDepth(4);
        constexpr int kFrames = 200000;

        std::atomic<bool> done{false};
        int lastStep = -1;
        bool ordered = true;
        uint64_t taken = 0;
        std::thread consumer([&] {
            auto take = [&] {
                const auto frame = store.acquireFrame();
                if (!frame) return false;
                ordered = ordered && frame->step > lastStep && frame->time == frame->step * 0.5;
                lastStep = frame->step;
                ++taken;
                return true;
            };
            while (!done.load()) take();
            while (take()) {
            }
        });
        for (int step = 0; step < kFrames; ++step) publish(store, step);
        done.store(true);
        consumer.join();

        const auto stats = store.stats();
        check(ordered, "frames come out whole and in order");
        check(stats.publishedFrames == kFrames && stats.consumedFrames == taken, "every publish and every take is counted");
        check(stats.consumedFrames + stats.droppedFrames == stats.publishedFrames,
            "each frame is either consumed or dropped, exactly once");
        check(lastStep == kFrames - 1, "the newest frame is never the one dropped");

        // Without a consumer: the oldest goes, the newest three (depth - 1) stay.
        CoProcessingStore quiet(FramePacingPolicy::Buffered);
        quiet.setBufferDepth(4);
        for (int step = 0; step < 10; ++step) publish(quiet, step);
        const auto a = quiet.acquireFrame(), b = quiet.acquireFrame(), c = quiet.acquireFrame();
        check(a && b && c && a->step == 7 && b->step == 8 && c->step == 9 && !quiet.acquireFrame() &&
                  quiet.stats().droppedFrames == 7,
            "a full ring drops its oldest frame for the new one");
    }

    void testThrottled()
    {
        std::cout << "\nThrottled: release and shutdown\n";
        CoProcessingStore store(FramePacingPolicy::Throttled);

        // Flat out both ways: a release between the simulation's check and its wait was lost.
        constexpr int kFrames = 20000;
        std::atomic<int> published{0};
        auto simulation = std::async(std::launch::async, [&] {
            for (int step = 0; step < kFrames; ++step) {
                publish(store, step);
                published.store(step + 1);
            }
        });
        int taken = 0;
        bool ordered = true;
        const auto deadline = std::chrono::steady_clock::now() + 20s;
        while (taken < kFrames && std::chrono::steady_clock::now() < deadline) {
            if (const auto frame = store.acquireFrame()) {
                ordered = ordered && frame->step == taken;
                ++taken;
                store.releaseFrame();
            }
        }
        const bool finished = taken == kFrames && simulation.wait_for(5s) == std::future_status::ready;
        check(finished && ordered, "20000 frames handed over one at a time, no release lost");
        if (!finished) {
            store.shutdown();
            simulation.wait();
            return;
        }
        check(store.stats().droppedFrames == 0 && store.stats().consumedFrames == kFrames, "none dropped");

        // A simulation blocked with nobody rendering any more.
        CoProcessingStore stalled(FramePacingPolicy::Throttled);
        auto blocked = std::async(std::launch::async, [&] { publish(stalled, 0); });
        check(blocked.wait_for(100ms) == std::future_status::timeout, "endTimestep() blocks until the frame is released");
        check(!stalled.isShutdown(), "not shut down yet");
        stalled.shutdown();
        check(blocked.wait_for(5s) == std::future_status::ready && stalled.isShutdown(), "shutdown() wakes it");
        auto after = std::async(std::launch::async, [&] {
            publish(stalled, 1);
            publish(stalled, 2);
        });
        check(after.wait_for(5s) == std::future_status::ready, "and later timesteps no longer block");
        const auto last = stalled.acquireFrame();
        check(last && last->step == 2 && stalled.stats().publishedFrames == 3, "they are still published");
    }

    void testConnectionReset()
    {
        std::cout << "\nConnection: reset() under threads inside send() and receive()\n";
        NetworkConfig config;
        config.ioTimeoutMs = 2000;

        // A receive() waiting for a frame is woken by reset(), and reports the disconnect.
        {
            int pair[2];
            check(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "a socket pair");
            vis::detail::Connection conn;
            conn.adopt(pair[0], config);
            std::atomic<bool> entered{false};
            auto waiting = std::async(std::launch::async, [&] {
                TransportMessage m;
                std::string why;
                entered.store(true);
                return conn.receive(m, config, why, nullptr, 10000);
            });
            while (!entered.load()) std::this_thread::yield();
            std::this_thread::sleep_for(20ms);   // into its poll
            const auto t0 = std::chrono::steady_clock::now();
            conn.reset();
            check(waiting.wait_for(5s) == std::future_status::ready && std::chrono::steady_clock::now() - t0 < 2s,
                "reset() wakes a receive() waiting on the connection");
            check(waiting.get() != TransportStatus::Ok && !conn.connected(), "which does not report a frame");
            char c;
            check(::recv(pair[1], &c, 1, 0) == 0, "and the peer sees the connection closed");
            ::close(pair[1]);
        }

        // One thread sends and one receives while a third keeps swapping the socket under them.
        {
            vis::detail::Connection conn;
            std::atomic<bool> stop{false};
            std::atomic<int> sent{0}, echoed{0}, corrupt{0};
            std::thread sender([&] {
                const auto frame = TransportMessage::text(std::string(200, 'x'));
                std::string why;
                while (!stop.load()) {
                    if (conn.send(frame, config, why) == TransportStatus::Ok) sent.fetch_add(1);
                }
            });
            std::thread receiver([&] {
                TransportMessage m;
                std::string why;
                while (!stop.load()) {
                    if (conn.receive(m, config, why, &stop, 1) == TransportStatus::Ok) {
                        echoed.fetch_add(1);
                        if (m.kind != MessageKind::Json || m.asText() != std::string(200, 'x')) corrupt.fetch_add(1);
                    }
                }
            });
            // Each socket is looped back to itself through its pair, by a pump owning the far end.
            int swaps = 0;
            for (; swaps < 200; ++swaps) {
                int pair[2];
                if (::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) != 0) break;
                vis::detail::noSigPipe(pair[1]);
                std::thread pump([far = pair[1]] {
                    char buffer[4096];
                    for (;;) {
                        const auto n = ::recv(far, buffer, sizeof(buffer), 0);
                        if (n <= 0) break;
                        if (::send(far, buffer, static_cast<size_t>(n), vis::detail::sendFlags()) != n) break;
                    }
                    ::close(far);
                });
                conn.adopt(pair[0], config);
                std::this_thread::sleep_for(2ms);
                conn.reset();
                pump.join();
            }
            stop.store(true);
            sender.join();
            receiver.join();
            check(swaps == 200 && sent.load() > 0 && echoed.load() > 0,
                "200 sockets adopted and reset under a sender and a receiver");
            check(corrupt.load() == 0, "every frame received is one that was sent on that socket, whole");
        }
    }
}

int main()
{
    std::cout << std::unitbuf;
    testAtomicSharedPtr();
    testBufferedOverflow();
    testThrottled();
    testConnectionReset();
    return vis::test::finish("insituConcurrency");
}
