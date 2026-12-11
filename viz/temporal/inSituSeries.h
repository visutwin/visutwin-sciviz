// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Fills time series from an in-situ store (InSituDataStore or CoProcessingStore): at each poll,
// what every followed channel holds is appended at the store's time, once per published timestep.
//
//   InSituSeriesRecorder recorder(store);
//   recorder.follow("pressure", pressureSeries);
//   recorder.followSet(results, {"pressure"}, {"velocity"});     whole timesteps, as data sets
//   ...each frame:  recorder.poll();
//
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../types/dataSet.h"
#include "../types/vectorField3d.h"
#include "../volume.h"
#include "timeSeries.h"

namespace vis
{
    /// `Store` has timestepCount() and getLiveSnapshot().
    template <class Store>
    class InSituSeriesRecorder
    {
    public:
        explicit InSituSeriesRecorder(std::shared_ptr<const Store> store) : _store(std::move(store)) {}

        void follow(std::string channel, std::shared_ptr<TimeSeries<Volume3D>> series)
        {
            if (series) _volumes.emplace_back(std::move(channel), std::move(series));
        }
        void follow(std::string channel, std::shared_ptr<TimeSeries<VectorField3D>> series)
        {
            if (series) _fields.emplace_back(std::move(channel), std::move(series));
        }

        /// Each timestep's named volume and field channels as one data set, the arrays named as
        /// the channels; a timestep with none of them adds nothing.
        void followSet(std::shared_ptr<TimeSeries<DataSet>> series, std::vector<std::string> volumeChannels,
            std::vector<std::string> fieldChannels = {})
        {
            if (series) _sets.push_back({std::move(series), std::move(volumeChannels), std::move(fieldChannels)});
        }

        /// Appends the store's current timestep if it has not been taken yet; returns how many
        /// frames were added. A simulation restarted at an earlier time starts each series anew.
        /// Timesteps published between two polls are not seen: poll at least once per timestep
        /// to keep them all.
        size_t poll()
        {
            if (!_store) {
                return 0;
            }
            const uint64_t count = _store->timestepCount();
            if (count == _taken) {
                return 0;
            }
            _taken = count;
            // One timestep whole: channel by channel, a publish in between would mix two.
            const auto snapshot = _store->getLiveSnapshot();
            const double time = snapshot.time;
            const auto volumeOf = [&snapshot](const std::string& channel) {
                const auto it = snapshot.volumes.find(channel);
                return it != snapshot.volumes.end() ? it->second : nullptr;
            };
            const auto fieldOf = [&snapshot](const std::string& channel) {
                const auto it = snapshot.fields.find(channel);
                return it != snapshot.fields.end() ? it->second : nullptr;
            };
            size_t added = 0;
            for (auto& [channel, series] : _volumes) {
                added += take(*series, time, volumeOf(channel));
            }
            for (auto& [channel, series] : _fields) {
                added += take(*series, time, fieldOf(channel));
            }
            for (auto& followed : _sets) {
                auto set = std::make_shared<DataSet>();
                for (const std::string& channel : followed.volumes) {
                    set->set(channel, DataSet::Scalar(volumeOf(channel)));
                }
                for (const std::string& channel : followed.fields) {
                    set->set(channel, DataSet::Vector(fieldOf(channel)));
                }
                if (!set->empty()) {
                    added += take(*followed.series, time, std::move(set));
                }
            }
            return added;
        }

    private:
        template <class T>
        static size_t take(TimeSeries<T>& series, const double time, std::type_identity_t<std::shared_ptr<const T>> data)
        {
            if (!data) {
                return 0;
            }
            if (!series.empty() && time < series.timeMax()) {
                series.clear();
            }
            return series.push(time, std::move(data)) ? 1 : 0;
        }

        struct FollowedSet
        {
            std::shared_ptr<TimeSeries<DataSet>> series;
            std::vector<std::string> volumes, fields;
        };

        std::shared_ptr<const Store> _store;
        std::vector<FollowedSet> _sets;
        std::vector<std::pair<std::string, std::shared_ptr<TimeSeries<Volume3D>>>> _volumes;
        std::vector<std::pair<std::string, std::shared_ptr<TimeSeries<VectorField3D>>>> _fields;
        uint64_t _taken = 0;
    };

    /// The steps of `cache` that are loaded now, step i at i * timestepDuration. `Cache` is a
    /// TimestepCache<T>: steps still loading or evicted are left out.
    template <class T, class Cache>
    [[nodiscard]] std::vector<typename TimeSeries<T>::Frame> loadedFrames(const Cache& cache, const int totalTimesteps,
        const double timestepDuration)
    {
        std::vector<typename TimeSeries<T>::Frame> frames;
        for (int i = 0; i < totalTimesteps; ++i) {
            if (std::shared_ptr<const T> data = cache.getTimestep(i)) {
                frames.push_back({static_cast<double>(i) * timestepDuration, std::move(data)});
            }
        }
        return frames;
    }
}
