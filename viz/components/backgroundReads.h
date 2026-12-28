// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// Which data worker threads are reading now, so that data edited in place is not changed under them:
//
//   waitForBackgroundReads(volume.get());   // at most a surface extraction, a texture upload or a copy
//   volume->data[i] = ...;
//   volume->touch();
//
#pragma once

#include <memory>
#include <utility>

namespace vis
{
    /// Returns once no component's worker is reading `data` (a volume, vector field or grid). Call
    /// it on the thread that updates the engine: only updates start new reads.
    void waitForBackgroundReads(const void* data);

    namespace detail_components
    {
        /// Counts as a read of `data`, and keeps it alive, from construction to destruction.
        class BackgroundRead
        {
        public:
            explicit BackgroundRead(std::shared_ptr<const void> data);
            ~BackgroundRead();
            BackgroundRead(BackgroundRead&&) noexcept = default;
            BackgroundRead& operator=(BackgroundRead&&) = delete;

        private:
            std::shared_ptr<const void> _data;   // null once moved from
        };

        /// The input of a computation too long for an edit to wait for: made where the worker is
        /// started, it counts as a read until the worker has taken its copy.
        template <class T>
        class InputCopy
        {
        public:
            explicit InputCopy(std::shared_ptr<const T> data)
                : _data(data.get()), _read(std::move(data)) {}

            /// The copy; once, on the worker.
            [[nodiscard]] T take()
            {
                const BackgroundRead reading = std::move(_read);
                return *_data;
            }

        private:
            const T* _data;
            BackgroundRead _read;
        };
    }
}
