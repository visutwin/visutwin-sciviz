// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 29.12.2026
//
// What a component needs of volumes read in parts (volumeDetail.h), read on a worker thread, one
// thing at a time, and kept while it is wanted. A key says what is read; it holds the `detail`.
//
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <utility>
#include <vector>

#include "spdlog/spdlog.h"

namespace vis::detail_components
{
    template <class Key, class Data>
    class DetailReads
    {
    public:
        struct Entry
        {
            Key key;
            Data data;
            uint64_t id = 0;        ///< Of no other entry.
        };

        ~DetailReads() { if (_reading) _reading->stop = true; }     // its future waits for the thread

        /// Takes what has been read and starts on what is missing, the first wanted first. Returns the
        /// entries no longer wanted. `read(key, stop)` gives the Data, on the worker thread.
        template <class Read>
        std::vector<std::shared_ptr<Entry>> update(const std::vector<Key>& wanted, const Read& read)
        {
            const auto isWanted = [&](const Key& key) { return std::find(wanted.begin(), wanted.end(), key) != wanted.end(); };
            if (_reading) {
                if (!isWanted(_reading->key)) _reading->stop = true;
                if (ready()) {
                    if (!_reading->stop) _entries.push_back(std::make_shared<Entry>(Entry{_reading->key, _reading->data.get(), ++_count}));
                    _reading.reset();
                }
            }
            std::vector<std::shared_ptr<Entry>> dropped;
            std::erase_if(_entries, [&](const std::shared_ptr<Entry>& e) {
                if (isWanted(e->key)) return false;
                dropped.push_back(e);
                return true;
            });
            _computing = false;
            for (const Key& key : wanted) {
                if (std::any_of(_entries.begin(), _entries.end(), [&](const auto& e) { return e->key == key; })) continue;
                _computing = true;
                if (_reading) break;
                _reading = std::make_unique<Reading>();
                _reading->key = key;
                _reading->data = std::async(std::launch::async, [key, read, stop = &_reading->stop]() -> Data {
                    try {
                        return read(key, *stop);
                    } catch (const std::exception& e) {
                        spdlog::warn("[volume detail] {}", e.what());
                        return {};
                    }
                });
            }
            return dropped;
        }

        /// Gives up what is being read, without waiting for it: call again to let go of it.
        void stop()
        {
            _computing = false;
            if (!_reading) return;
            _reading->stop = true;
            if (ready()) _reading.reset();
        }

        void clear() { _entries.clear(); }

        /// Something wanted has still to be read.
        [[nodiscard]] bool computing() const { return _computing; }
        [[nodiscard]] const std::vector<std::shared_ptr<Entry>>& entries() const { return _entries; }

    private:
        struct Reading
        {
            Key key;
            std::atomic<bool> stop{false};
            std::future<Data> data;
        };

        [[nodiscard]] bool ready() const { return _reading->data.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }

        std::vector<std::shared_ptr<Entry>> _entries;
        std::unique_ptr<Reading> _reading;
        uint64_t _count = 0;
        bool _computing = false;
    };
}
