// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// One surface at a time made on a worker thread, for components that keep drawing the last one
// meanwhile. All calls come from the thread that updates the engine.
//
#pragma once

#include <atomic>
#include <chrono>
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <system_error>
#include <utility>

#include "spdlog/spdlog.h"

#include "backgroundReads.h"

namespace vis::detail_components
{
    template <class Result>
    class SurfaceWorker
    {
    public:
        SurfaceWorker() = default;
        SurfaceWorker(const SurfaceWorker&) = delete;
        SurfaceWorker& operator=(const SurfaceWorker&) = delete;

        ~SurfaceWorker()
        {
            _cancel.store(true);
            if (_pending.valid()) _pending.wait();
        }

        [[nodiscard]] bool running() const { return _pending.valid(); }

        /// Runs compute(cancel) on a worker that reads `data`. Only when not running().
        template <class Compute>
        void start(std::shared_ptr<const void> data, Compute compute)
        {
            _discarded = false;
            try {
                _pending = std::async(std::launch::async,
                    [this, compute, read = BackgroundRead(std::move(data))]() mutable {
                        const BackgroundRead reading = std::move(read);   // ends with the work, not with the future
                        return compute(_cancel);
                    });
            } catch (const std::system_error&) {
                // No thread to be had: take() does the work.
                _pending = std::async(std::launch::deferred, [this, compute] { return compute(_cancel); });
            }
        }

        /// The surface, once, when it is done (or after waiting for it); none if it failed or was discarded.
        [[nodiscard]] std::optional<Result> take(const bool wait, const char* who)
        {
            if (!_pending.valid() ||
                (!wait && _pending.wait_for(std::chrono::seconds(0)) == std::future_status::timeout)) {
                return std::nullopt;
            }
            try {
                Result result = _pending.get();
                if (!_discarded) return result;
            } catch (const std::exception& e) {
                spdlog::warn("[{}] making the surface failed: {}", who, e.what());
            }
            return std::nullopt;
        }

        /// The surface being made is no longer wanted.
        void discard() { _discarded = true; }

    private:
        std::atomic<bool> _cancel{false};
        bool _discarded = false;
        std::future<Result> _pending;
    };
}
