// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A field over time: frames at strictly increasing times, whether loaded up front, read from a
// cache or appended as a simulation publishes them. One thread may append while others read;
// readers take frames() once and work on that.
//
//   auto series = std::make_shared<TimeSeries<Volume3D>>(64);   // the last 64 frames
//   series->push(sim.time(), volume);                           // simulation side
//   auto now = series->at(time);                                // drawing side
//
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace vis
{
    template <class T>
    class TimeSeries
    {
    public:
        struct Frame
        {
            double time = 0.0;
            std::shared_ptr<const T> data;
        };

        /// The frames a time lies between; both the same at or beyond an end.
        struct Bracket
        {
            size_t lower = 0, upper = 0;
            float alpha = 0.0f;   ///< 0 at lower, 1 at upper.
        };

        /// `capacity` frames are kept, the oldest dropped first; 0 keeps all.
        explicit TimeSeries(const size_t capacity = 0) : _capacity(capacity) {}

        /// Appends a frame later than the last, or replaces the last at the same time. False (and
        /// nothing changed) for no data, a time that is not a number, or one before the last.
        bool push(const double time, std::shared_ptr<const T> data)
        {
            if (!data || !std::isfinite(time)) {
                return false;
            }
            const std::lock_guard lock(_mutex);
            if (!_frames.empty() && time < _frames.back().time) {
                return false;
            }
            if (!_frames.empty() && time == _frames.back().time) {
                _frames.back().data = std::move(data);
            } else {
                _frames.push_back({time, std::move(data)});
                if (_capacity > 0 && _frames.size() > _capacity) {
                    _frames.erase(_frames.begin(), _frames.end() - static_cast<std::ptrdiff_t>(_capacity));
                }
            }
            ++_version;
            return true;
        }

        /// Replaces every frame. False (and nothing changed) unless each has data and a time later
        /// than the one before. More than the capacity keeps the latest.
        bool assign(std::vector<Frame> frames)
        {
            for (size_t i = 0; i < frames.size(); ++i) {
                if (!frames[i].data || !std::isfinite(frames[i].time) || (i > 0 && !(frames[i].time > frames[i - 1].time))) {
                    return false;
                }
            }
            const std::lock_guard lock(_mutex);
            if (_capacity > 0 && frames.size() > _capacity) {
                frames.erase(frames.begin(), frames.end() - static_cast<std::ptrdiff_t>(_capacity));
            }
            _frames = std::move(frames);
            ++_version;
            return true;
        }

        void clear()
        {
            const std::lock_guard lock(_mutex);
            _frames.clear();
            ++_version;
        }

        [[nodiscard]] size_t capacity() const { return _capacity; }

        /// Advances with every change.
        [[nodiscard]] uint64_t version() const
        {
            const std::lock_guard lock(_mutex);
            return _version;
        }

        [[nodiscard]] size_t size() const
        {
            const std::lock_guard lock(_mutex);
            return _frames.size();
        }
        [[nodiscard]] bool empty() const { return size() == 0; }

        /// 0 when empty.
        [[nodiscard]] double timeMin() const
        {
            const std::lock_guard lock(_mutex);
            return _frames.empty() ? 0.0 : _frames.front().time;
        }
        [[nodiscard]] double timeMax() const
        {
            const std::lock_guard lock(_mutex);
            return _frames.empty() ? 0.0 : _frames.back().time;
        }

        /// A copy of the frames as they are now (the data is shared, not copied).
        [[nodiscard]] std::vector<Frame> frames() const
        {
            const std::lock_guard lock(_mutex);
            return _frames;
        }

        /// The last frame; no data when empty.
        [[nodiscard]] Frame latest() const
        {
            const std::lock_guard lock(_mutex);
            return _frames.empty() ? Frame{} : _frames.back();
        }

        /// The frame in force at `time`: the last one not after it, the first for an earlier time.
        /// `index`, when given, gets its place among the frames.
        [[nodiscard]] Frame at(const double time, size_t* index = nullptr) const
        {
            const std::lock_guard lock(_mutex);
            if (_frames.empty()) {
                return {};
            }
            const size_t i = bracket(_frames, time).lower;
            if (index) {
                *index = i;
            }
            return _frames[i];
        }

        /// Where `time` lies among `frames` (not empty). A time that is not a number is the start.
        [[nodiscard]] static Bracket bracket(const std::vector<Frame>& frames, const double time)
        {
            Bracket b;
            if (frames.size() < 2 || !(time > frames.front().time)) {
                return b;
            }
            if (time >= frames.back().time) {
                b.lower = b.upper = frames.size() - 1;
                return b;
            }
            const auto upper = std::upper_bound(frames.begin(), frames.end(), time,
                [](const double t, const Frame& f) { return t < f.time; });
            b.upper = static_cast<size_t>(upper - frames.begin());
            b.lower = b.upper - 1;
            b.alpha = static_cast<float>((time - frames[b.lower].time) / (frames[b.upper].time - frames[b.lower].time));
            return b;
        }

    private:
        mutable std::mutex _mutex;
        std::vector<Frame> _frames;
        size_t _capacity = 0;
        uint64_t _version = 1;
    };
}
