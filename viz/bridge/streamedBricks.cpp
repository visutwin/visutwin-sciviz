// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
#include "streamedBricks.h"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <list>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <spdlog/spdlog.h>

#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/texture.h"

#include "volumeTexture3d.h"
#include "../algorithms/volumeOverview.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        constexpr size_t kBrickTexels = size_t(kBrickSamples) * kBrickSamples * kBrickSamples;
        constexpr size_t kUploadsPerFrame = 128;
        constexpr size_t kReadAhead = 256;      // bricks read and not yet collected
        constexpr auto kResendEvery = std::chrono::milliseconds(400);
        constexpr auto kSelectEvery = std::chrono::milliseconds(100);

        uint64_t keyOf(const BrickId& b) { return uint64_t(b.level) << 32 | b.index; }

        struct Box
        {
            const void* data;
            Vec3i at, size;
        };

        // Texture::write, of engines that have it.
        template <class R>
        R regionOf(bool (Texture::*)(std::span<const R>));
        template <class T>
        concept PartlyWritable = requires { regionOf(&T::write); };

        template <class T>
        bool writeBoxes(T& texture, const std::span<const Box> boxes)
        {
            if constexpr (PartlyWritable<T>) {
                std::vector<decltype(regionOf(&T::write))> regions;
                for (const Box& b : boxes) {
                    auto& r = regions.emplace_back();
                    r.data = b.data;
                    r.x = uint32_t(b.at[0]);
                    r.y = uint32_t(b.at[1]);
                    r.z = uint32_t(b.at[2]);
                    r.width = uint32_t(b.size[0]);
                    r.height = uint32_t(b.size[1]);
                    r.depth = uint32_t(b.size[2]);
                }
                return texture.write(regions);
            } else {
                (void)texture; (void)boxes;
                return false;
            }
        }
    }

    /// Reads bricks on its own thread, in the order asked for, and keeps those read before.
    class StreamedBricks::Loader
    {
    public:
        Loader(std::shared_ptr<const VolumeDetail> detail, const VolumePrecision precision, const VolumeDecode& decode, const size_t memory)
            : _detail(std::move(detail)), _precision(precision), _decode(decode), _memory(memory), _thread([this] { run(); }) {}

        ~Loader()
        {
            {
                const std::lock_guard lock(_mutex);
                _stop = true;
            }
            _wake.notify_all();
            _thread.join();
        }

        using Texels = std::shared_ptr<const std::vector<uint8_t>>;

        /// In place of what was asked for before; a brick being read is still finished.
        void ask(const std::vector<BrickId>& ids)
        {
            {
                const std::lock_guard lock(_mutex);
                _queue.clear();
                for (const BrickId& id : ids) {
                    if (const auto kept = _kept.find(keyOf(id)); kept != _kept.end()) {
                        if (!std::exchange(kept->second.fresh, true)) ++_ahead;     // stays until taken
                    } else if (!_failed.contains(keyOf(id)) && !(_reading && *_reading == id)) {
                        _queue.push_back(id);
                    }
                }
            }
            _wake.notify_all();
        }

        void setMemory(const size_t bytes)
        {
            const std::lock_guard lock(_mutex);
            _memory = bytes;
            trim();
        }

        /// Null when it has not been read.
        [[nodiscard]] Texels take(const BrickId& id)
        {
            const std::lock_guard lock(_mutex);
            const auto it = _kept.find(keyOf(id));
            if (it == _kept.end()) return nullptr;
            _order.splice(_order.begin(), _order, it->second.at);
            if (std::exchange(it->second.fresh, false)) {
                --_ahead;
                _wake.notify_all();
            }
            Texels texels = it->second.texels;
            trim();
            return texels;
        }

        [[nodiscard]] bool failed(const BrickId& id)
        {
            const std::lock_guard lock(_mutex);
            return _failed.contains(keyOf(id));
        }

        /// Those read and not wanted any more need not wait to be taken.
        void settle(const std::unordered_set<uint64_t>& wanted)
        {
            const std::lock_guard lock(_mutex);
            for (auto& [key, kept] : _kept) {
                if (kept.fresh && !wanted.contains(key)) {
                    kept.fresh = false;
                    --_ahead;
                }
            }
            trim();
        }

    private:
        struct Kept
        {
            Texels texels;
            std::list<uint64_t>::iterator at;
            bool fresh = true;
        };

        void trim()
        {
            const size_t each = kBrickTexels * bytesPerSample(_precision);
            for (auto it = _order.end(); it != _order.begin() && _kept.size() * each > _memory;) {
                --it;
                const auto kept = _kept.find(*it);
                if (kept->second.fresh) continue;
                _kept.erase(kept);
                it = _order.erase(it);
            }
        }

        void run()
        {
            std::unique_lock lock(_mutex);
            while (true) {
                _wake.wait(lock, [this] { return _stop || (!_queue.empty() && _ahead < kReadAhead); });
                if (_stop) return;
                const BrickId id = _queue.front();
                _queue.pop_front();
                _reading = id;
                lock.unlock();
                Texels texels;
                try {
                    const Vec3i cells = brickCounts(levelDims(_detail->dims, id.level));
                    const Vec3i at{int(id.index % uint32_t(cells[0])), int(id.index / uint32_t(cells[0]) % uint32_t(cells[1])),
                        int(id.index / (uint32_t(cells[0]) * uint32_t(cells[1])))};
                    const std::vector<float> samples = readBrick(*_detail, id.level, at);
                    if (!samples.empty()) {
                        texels = std::make_shared<const std::vector<uint8_t>>(
                            encodeSamples(samples.size(), _precision, _decode, [&](const size_t i) { return samples[i]; }));
                    }
                } catch (const std::exception& e) {
                    spdlog::warn("[streamedBricks] {}", e.what());
                }
                lock.lock();
                _reading.reset();
                if (!texels) {
                    if (_failed.empty()) spdlog::warn("[streamedBricks] a part of the volume cannot be read; it stays coarse");
                    _failed.insert(keyOf(id));
                    continue;
                }
                _order.push_front(keyOf(id));
                _kept.emplace(keyOf(id), Kept{std::move(texels), _order.begin()});
                ++_ahead;
            }
        }

        std::shared_ptr<const VolumeDetail> _detail;
        VolumePrecision _precision;
        VolumeDecode _decode;
        std::mutex _mutex;
        std::condition_variable _wake;
        size_t _memory;
        std::deque<BrickId> _queue;
        std::optional<BrickId> _reading;
        std::unordered_map<uint64_t, Kept> _kept;
        std::list<uint64_t> _order;             // the last used first
        std::unordered_set<uint64_t> _failed;
        size_t _ahead = 0;
        bool _stop = false;
        std::thread _thread;
    };

    StreamedBricks::StreamedBricks() = default;
    StreamedBricks::~StreamedBricks() = default;

    void StreamedBricks::reset(const Want& want, GraphicsDevice* device)
    {
        _loader.reset();
        const VolumeDetail& d = *want.detail;
        if (_detail != want.detail) _tree = BrickTree(d.ranges, d.levels());
        _detail = want.detail;
        _asked = want.precision;
        _budget = want.budgetBytes;

        auto shown = std::make_unique<BrickedVolume::Shown>();
        shown->precision = usablePrecision(want.precision, d.gaps, detail_volumeTexture::formatSupport(*device));
        shown->decode = volumeDecodeFor(shown->precision, d.min, d.max);
        shown->domain = d.domain;
        shown->dims = d.dims;
        shown->counts = _tree.level(0).cells;
        const size_t brickBytes = kBrickTexels * bytesPerSample(shown->precision);
        const int top = _tree.levels() - 1;
        _fixed = _tree.level(top).size();
        const int maxSide = maxVolumeTextureSize(*device);
        const size_t most = size_t(maxSide / kBrickSamples);
        size_t room = std::max(std::min(want.budgetBytes / brickBytes, most * most * most), _fixed);
        room = std::min(room, _tree.level(0).size() + _fixed);
        _layout = atlasLayout(room, maxSide);
        if (size_t(_layout[0]) * size_t(_layout[1]) * size_t(_layout[2]) * brickBytes > want.budgetBytes) {
            // The layout rounds up: whole layers that fit.
            const int layers = int(room / (size_t(_layout[0]) * size_t(_layout[1])));
            if (size_t(layers) * size_t(_layout[0]) * size_t(_layout[1]) >= _fixed) _layout[2] = std::max(layers, 1);
        }
        _slots.assign(size_t(_layout[0]) * size_t(_layout[1]) * size_t(_layout[2]), {});
        for (size_t a = 0; a < 3; ++a) shown->atlasTexels[a] = _layout[a] * kBrickSamples;
        shown->bytes = _slots.size() * brickBytes;
        _atlasTexels.clear();
        if constexpr (PartlyWritable<Texture>) {
            shown->atlas = detail_volumeTexture::plainTexture(device, shown->atlasTexels, detail_volumeTexture::pixelFormat(shown->precision),
                FilterMode::FILTER_LINEAR, "VolumeBricks");
            shown->index = detail_volumeTexture::plainTexture(device, shown->counts, PixelFormat::PIXELFORMAT_RGBA32F, FilterMode::FILTER_NEAREST,
                "VolumeBrickIndex");
        } else {
            _atlasTexels.assign(shown->bytes, 0);
        }
        _shown = std::move(shown);

        _slotOf.clear();
        for (int k = 0; k <= top; ++k) _slotOf.emplace_back(_tree.level(k).size(), -1);
        _shows.assign(_tree.level(0).size(), 1);
        _index.assign(_tree.level(0).size() * 4, 0.0f);
        _changedPlanes.assign(size_t(_shown->counts[2]), 1);
        _wanted.clear();
        _selection = 0;
        _missing = 0;
        _loader = std::make_unique<Loader>(_detail, _shown->precision, _shown->decode, want.memoryBytes);
    }

    void StreamedBricks::select(const Want& want)
    {
        if (_selection == 0 || !(_look == want.look)) {
            _look = want.look;
            _shows = _tree.shown(_look);
            for (uint32_t b = 0; b < _shows.size(); ++b) place(b);
            std::fill(_changedPlanes.begin(), _changedPlanes.end(), uint8_t{1});
        }
        _view = want.view;
        ++_selection;
        _stale = false;
        _selectedAt = std::chrono::steady_clock::now();
        _wanted = _tree.select(_look, _view, _slots.size() - _fixed);
        std::vector<BrickId> toRead;
        std::unordered_set<uint64_t> keys;
        for (const BrickId& b : _wanted) {
            keys.insert(keyOf(b));
            if (const int32_t slot = slotOf(b); slot >= 0) _slots[size_t(slot)].used = _selection;
            else toRead.push_back(b);
        }
        _missing = toRead.size();
        _loader->settle(keys);
        _loader->ask(toRead);
    }

    /// Points a finest brick's entry at the finest of the bricks there that hold it.
    void StreamedBricks::place(const uint32_t finest)
    {
        float* const entry = _index.data() + size_t(finest) * 4;
        const VolumeRangeGrid& ranges = _tree.level(0);
        if (!_shows[finest]) {
            entry[0] = ranges.lo[finest] <= ranges.hi[finest] ? ranges.lo[finest] * 0.5f + ranges.hi[finest] * 0.5f : kVolumeMissingValue;
            entry[1] = entry[2] = entry[3] = 0.0f;
            return;
        }
        BrickId id{0, finest};
        while (slotOf(id) < 0 && id.level + 1 < _tree.levels()) id = _tree.parentOf(id);
        const int32_t slot = slotOf(id);
        if (slot < 0) return;       // the coarsest are on their way, before anything is drawn
        const Vec3i in{slot % _layout[0], slot / _layout[0] % _layout[1], slot / (_layout[0] * _layout[1])};
        const Vec3i at = _tree.place({0, finest}), of = _tree.place(id);
        const float scale = 1.0f / float(1 << id.level);
        for (size_t a = 0; a < 3; ++a) {
            entry[a] = float(in[a] * kBrickSamples) + float((at[a] - (of[a] << id.level)) * kBrickCells) * scale;
        }
        entry[3] = scale;
    }

    void StreamedBricks::placeUnder(const BrickId& b)
    {
        const Vec3i& cells = _tree.level(0).cells;
        const Vec3i at = _tree.place(b);
        const auto end = [&](const size_t a) { return std::min((at[a] + 1) << b.level, cells[a]); };
        for (int z = at[2] << b.level; z < end(2); ++z) {
            _changedPlanes[size_t(z)] = 1;
            for (int y = at[1] << b.level; y < end(1); ++y) {
                for (int x = at[0] << b.level; x < end(0); ++x) {
                    place((uint32_t(z) * uint32_t(cells[1]) + uint32_t(y)) * uint32_t(cells[0]) + uint32_t(x));
                }
            }
        }
    }

    void StreamedBricks::bringIn(GraphicsDevice* device)
    {
        const size_t texelBytes = bytesPerSample(_shown->precision);
        std::vector<Loader::Texels> held;
        std::vector<Box> boxes;
        std::vector<BrickId> moved;
        const auto put = [&](const BrickId& id, const size_t slot, Loader::Texels texels) {
            if (_slots[slot].used != 0) {
                slotOf(_slots[slot].id) = -1;
                moved.push_back(_slots[slot].id);
            }
            _slots[slot] = {id, _selection};
            slotOf(id) = int32_t(slot);
            moved.push_back(id);
            const Vec3i at{int(slot) % _layout[0] * kBrickSamples, int(slot) / _layout[0] % _layout[1] * kBrickSamples,
                int(slot) / (_layout[0] * _layout[1]) * kBrickSamples};
            boxes.push_back({texels->data(), at, {kBrickSamples, kBrickSamples, kBrickSamples}});
            held.push_back(std::move(texels));
        };

        const int top = _tree.levels() - 1;
        const auto now = std::chrono::steady_clock::now();
        if constexpr (!PartlyWritable<Texture>) {
            // Each time the whole atlas is sent.
            if (_slotOf[size_t(top)][0] >= 0 && now - _sentAt < kResendEvery) return;
        }
        if (_slotOf[size_t(top)][0] < 0) {      // the first time: the whole of the coarsest level
            for (uint32_t b = 0; b < _fixed; ++b) {
                const std::vector<float> samples = readBrick(*_detail, top, _tree.place({top, b}));
                put({top, b}, b, std::make_shared<const std::vector<uint8_t>>(
                    encodeSamples(samples.size(), _shown->precision, _shown->decode, [&](const size_t i) { return samples[i]; })));
            }
        }
        if (_missing > 0) {
            // Free slots first, then the longest unused.
            std::vector<uint32_t> spare;
            for (size_t s = _fixed; s < _slots.size(); ++s) if (_slots[s].used != _selection) spare.push_back(uint32_t(s));
            const size_t some = std::min(spare.size(), PartlyWritable<Texture> ? kUploadsPerFrame : kReadAhead);
            std::partial_sort(spare.begin(), spare.begin() + std::ptrdiff_t(some), spare.end(),
                [&](const uint32_t a, const uint32_t b) { return std::pair(_slots[a].used, a) < std::pair(_slots[b].used, b); });
            size_t next = 0;
            _missing = 0;
            for (const BrickId& id : _wanted) {
                if (slotOf(id) >= 0) continue;
                Loader::Texels texels = next < some ? _loader->take(id) : nullptr;
                if (texels) put(id, spare[next++], std::move(texels));
                else if (!_loader->failed(id)) ++_missing;
            }
        }
        if (boxes.empty()) {
            return;
        }
        _sentAt = now;
        for (const BrickId& id : moved) placeUnder(id);
        if constexpr (PartlyWritable<Texture>) {
            if (!writeBoxes(*_shown->atlas, boxes)) spdlog::error("[streamedBricks] bricks could not be sent to the GPU");
        } else {
            const size_t row = size_t(_shown->atlasTexels[0]), slice = row * size_t(_shown->atlasTexels[1]);
            for (const Box& b : boxes) {
                for (size_t z = 0; z < size_t(kBrickSamples); ++z) for (size_t y = 0; y < size_t(kBrickSamples); ++y) {
                    const size_t to = (size_t(b.at[2]) + z) * slice + (size_t(b.at[1]) + y) * row + size_t(b.at[0]);
                    std::memcpy(_atlasTexels.data() + to * texelBytes, static_cast<const uint8_t*>(b.data) + (z * kBrickSamples + y) * kBrickSamples * texelBytes,
                        kBrickSamples * texelBytes);
                }
            }
            auto atlas = detail_volumeTexture::plainTexture(device, _shown->atlasTexels, detail_volumeTexture::pixelFormat(_shown->precision),
                FilterMode::FILTER_LINEAR, "VolumeBricks");
            atlas->setLevelData(0, _atlasTexels.data(), _atlasTexels.size());
            atlas->upload();
            _shown->atlas = std::move(atlas);
        }
    }

    void StreamedBricks::sendIndex(GraphicsDevice* device)
    {
        const Vec3i& c = _shown->counts;
        const size_t plane = size_t(c[0]) * size_t(c[1]) * 4;
        std::vector<Box> boxes;
        for (int z = 0; z < c[2]; ++z) {
            if (!std::exchange(_changedPlanes[size_t(z)], uint8_t{0})) continue;
            if (!boxes.empty() && boxes.back().at[2] + boxes.back().size[2] == z) ++boxes.back().size[2];
            else boxes.push_back({_index.data() + size_t(z) * plane, {0, 0, z}, {c[0], c[1], 1}});
        }
        if (boxes.empty()) {
            return;
        }
        if constexpr (PartlyWritable<Texture>) {
            if (!writeBoxes(*_shown->index, boxes)) spdlog::error("[streamedBricks] the bricks' index could not be sent to the GPU");
        } else {
            auto index = detail_volumeTexture::plainTexture(device, c, PixelFormat::PIXELFORMAT_RGBA32F, FilterMode::FILTER_NEAREST, "VolumeBrickIndex");
            index->setLevelData(0, reinterpret_cast<const uint8_t*>(_index.data()), _index.size() * sizeof(float));
            index->upload();
            _shown->index = std::move(index);
        }
    }

    void StreamedBricks::update(const Want& want, GraphicsDevice* device)
    {
        if (!want.detail || want.detail->coarse.empty() || !device) {
            return;
        }
        if (_detail != want.detail || _asked != want.precision || _budget != want.budgetBytes || !_shown) {
            reset(want, device);
        }
        _loader->setMemory(want.memoryBytes);
        _stale = _selection == 0 || !(_look == want.look) || !(_view == want.view);
        // A selection takes some milliseconds: not in every frame of a moving view.
        if (_stale && (_selection == 0 || !(_look == want.look) || std::chrono::steady_clock::now() - _selectedAt >= kSelectEvery)) {
            select(want);
        }
        bringIn(device);
        sendIndex(device);
        _shown->bricks = 0;
        _shown->level = _tree.levels() - 1;
        for (const Slot& s : _slots) {
            if (s.used == 0) continue;
            ++_shown->bricks;
            if (s.used == _selection) _shown->level = std::min(_shown->level, s.id.level);
        }
    }
}
