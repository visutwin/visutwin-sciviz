// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
#include "backgroundReads.h"

#include <condition_variable>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace vis
{
    namespace
    {
        std::mutex gMutex;
        std::condition_variable gFinished;
        std::unordered_map<const void*, int> gReads;
    }

    void waitForBackgroundReads(const void* data)
    {
        std::unique_lock lock(gMutex);
        gFinished.wait(lock, [data] { return !gReads.contains(data); });
    }

    namespace detail_components
    {
        BackgroundRead::BackgroundRead(std::shared_ptr<const void> data)
            : _data(std::move(data))
        {
            const std::lock_guard lock(gMutex);
            ++gReads[_data.get()];
        }

        BackgroundRead::~BackgroundRead()
        {
            if (!_data) {
                return;
            }
            {
                const std::lock_guard lock(gMutex);
                if (const auto it = gReads.find(_data.get()); --it->second == 0) {
                    gReads.erase(it);
                }
            }
            gFinished.notify_all();
        }
    }
}
