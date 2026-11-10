// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Data-parallel loops for viz's CPU algorithms (marching cubes, FTLE, LIC, glyphs): a range split
// into contiguous chunks, one per thread. Plain std::thread, because Apple's libc++ has no
// parallel standard algorithms. A chunk's result goes into its own slot and the slots are joined
// in order, so an algorithm built on this produces the same output as its serial loop.
//
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace vis
{
    namespace detail_parallel
    {
        inline std::atomic<unsigned>& threadLimit()
        {
            static std::atomic<unsigned> limit{0};
            return limit;
        }
    }

    /// Caps the threads parallel loops use; 0 (the default) means one per hardware thread, 1 runs
    /// them serially (tests compare the two).
    inline void setMaxThreads(const unsigned count) { detail_parallel::threadLimit().store(count); }

    /// How many threads a parallel loop over `n` items with at least `minChunk` each uses.
    inline unsigned parallelThreads(const size_t n, const size_t minChunk = 1)
    {
        const unsigned hardware = std::max(1u, std::thread::hardware_concurrency());
        const unsigned limit = detail_parallel::threadLimit().load();
        const unsigned threads = limit ? std::min(limit, hardware) : hardware;
        const size_t byWork = std::max<size_t>(1, n / std::max<size_t>(1, minChunk));
        return static_cast<unsigned>(std::max<size_t>(1, std::min<size_t>(threads, byWork)));
    }

    /// body(chunk, begin, end) over [0, n) in contiguous chunks: chunk c gets the c-th piece, in
    /// order, so per-chunk results stored by c and joined 0, 1, 2 ... are in serial order. Runs
    /// inline when one chunk is all there is. The first exception a chunk throws is rethrown here
    /// once all have finished.
    template <class Body>
    void parallelChunks(const size_t n, const unsigned chunks, Body&& body)
    {
        if (n == 0) {
            return;
        }
        if (chunks <= 1) {
            body(0u, size_t{0}, n);
            return;
        }
        std::exception_ptr failure;
        std::mutex failureMutex;
        std::vector<std::thread> workers;
        workers.reserve(chunks - 1);
        auto run = [&](const unsigned c) {
            const size_t begin = n * c / chunks;
            const size_t end = n * (c + 1) / chunks;
            try {
                body(c, begin, end);
            } catch (...) {
                const std::lock_guard lock(failureMutex);
                if (!failure) {
                    failure = std::current_exception();
                }
            }
        };
        for (unsigned c = 1; c < chunks; ++c) {
            workers.emplace_back(run, c);
        }
        run(0);
        for (auto& worker : workers) {
            worker.join();
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
    }

    /// body(i) for every i in [0, n), in parallel (chunks of at least `minChunk`).
    template <class Body>
    void parallelFor(const size_t n, Body&& body, const size_t minChunk = 1)
    {
        parallelChunks(n, parallelThreads(n, minChunk), [&](unsigned, const size_t begin, const size_t end) {
            for (size_t i = begin; i < end; ++i) {
                body(i);
            }
        });
    }
}
