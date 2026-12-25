// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Threads kept between loops, for a solver that runs thousands of short ones.

#pragma once

#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

namespace bench
{
    class ThreadTeam
    {
    public:
        /// The calling thread is one of them; 0: one per hardware thread.
        explicit ThreadTeam(int threads = 0)
        {
            if (threads <= 0) threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
            for (int i = 1; i < threads; ++i) _workers.emplace_back([this] { work(); });
        }
        ~ThreadTeam()
        {
            _quit = true;
            _round.fetch_add(1);
            _round.notify_all();
            for (auto& w : _workers) w.join();
        }
        ThreadTeam(const ThreadTeam&) = delete;
        ThreadTeam& operator=(const ThreadTeam&) = delete;

        [[nodiscard]] int size() const { return static_cast<int>(_workers.size()) + 1; }

        /// Calls body(i) for 0 <= i < count and returns when all are done. Handed out in small
        /// pieces: cores differ in speed, and a coupled simulation shares them.
        void forEach(const int count, const std::function<void(int)>& body)
        {
            _body = &body;
            _count = count;
            _chunk = std::max(1, count / (size() * 8));
            _next.store(0);
            _busy.store(static_cast<int>(_workers.size()));
            _round.fetch_add(1);
            _round.notify_all();
            take();
            for (int busy = _busy.load(); busy > 0; busy = _busy.load()) _busy.wait(busy);
        }

    private:
        void take()
        {
            for (int first = _next.fetch_add(_chunk); first < _count; first = _next.fetch_add(_chunk)) {
                for (int i = first; i < std::min(first + _chunk, _count); ++i) (*_body)(i);
            }
        }
        void work()
        {
            for (unsigned seen = 0;;) {
                _round.wait(seen);
                seen = _round.load();
                if (_quit) return;
                take();
                if (_busy.fetch_sub(1) == 1) _busy.notify_all();
            }
        }

        const std::function<void(int)>* _body = nullptr;
        int _count = 0, _chunk = 1;
        std::atomic<int> _next{0}, _busy{0};
        std::atomic<unsigned> _round{0};
        std::atomic<bool> _quit{false};
        std::vector<std::thread> _workers;   // last: they use the rest
    };
}
