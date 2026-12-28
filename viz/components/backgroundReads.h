// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// Which data worker threads are extracting surfaces from now, so that data edited in place is not
// changed under them:
//
//   waitForSurfaceReads(volume.get());   // the wait lasts at most the extraction under way
//   volume->data[i] = ...;
//   volume->touch();
//
#pragma once

#include <memory>

namespace vis
{
    /// Returns once no worker is extracting a surface from `data` (a Volume3D or an
    /// UnstructuredScalarField3D). Call it on the thread that updates the engine: only updates
    /// start new extractions.
    void waitForSurfaceReads(const void* data);

    namespace detail_components
    {
        /// Counts as a read of `data`, and keeps it alive, from construction to destruction.
        class SurfaceRead
        {
        public:
            explicit SurfaceRead(std::shared_ptr<const void> data);
            ~SurfaceRead();
            SurfaceRead(SurfaceRead&&) noexcept = default;
            SurfaceRead& operator=(SurfaceRead&&) = delete;

        private:
            std::shared_ptr<const void> _data;   // null once moved from
        };
    }
}
