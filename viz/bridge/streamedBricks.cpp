// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
#include "streamedBricks.h"

#include <algorithm>
#include <array>
#include <compare>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <list>
#include <mutex>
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

    /// Reads bricks on threads of its own, in the order asked for but neighbours with neighbours, and
    /// keeps those read before.
    class StreamedBricks::Loader
    {
    public:
        Loader(std::shared_ptr<const VolumeDetail> detail, const VolumePrecision precision, const VolumeDecode& decode, const size_t memory)
            : _detail(std::move(detail)), _precision(precision), _decode(decode), _memory(memory)
        {
            for (std::thread& t : _threads) t = std::thread([this] { run(); });
        }

        ~Loader()
        {
            {
                const std::lock_guard lock(_mutex);
                _stop = true;
            }
            _wake.notify_all();
            for (std::thread& t : _threads) t.join();
        }

        using Texels = std::shared_ptr<const std::vector<uint8_t>>;

        /// In place of what was asked for before; bricks being read are still finished.
        void ask(const std::vector<BrickId>& ids)
        {
            {
                const std::lock_guard lock(_mutex);
                _queue.clear();
                _groups.clear();
                for (const BrickId& id : ids) {
                    if (const auto kept = _kept.find(keyOf(id)); kept != _kept.end()) {
                        if (!std::exchange(kept->second.fresh, true)) ++_ahead;     // stays until taken
                    } else if (!_failed.contains(keyOf(id)) && !_reading.contains(keyOf(id))) {
                        // The place in the queue of the first of them is all of theirs.
                        const auto [group, added] = _groups.try_emplace(groupOf(id));
                        if (added) _queue.push_back(group->first);
                        group->second.push_back(id);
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

        /// Neighbours are read as one box: at most four bricks a side, and as many samples of the file at
        /// coarser levels.
        [[nodiscard]] uint64_t groupOf(const BrickId& id) const
        {
            const Vec3i at = placeOf(id);
            const int side = std::max(4 >> id.level, 1);
            return keyOf({id.level, indexOf(id.level, {at[0] / side * side, at[1] / side * side, at[2] / side * side})});
        }

        [[nodiscard]] Vec3i placeOf(const BrickId& id) const
        {
            const Vec3i cells = brickCounts(levelDims(_detail->dims, id.level));
            return {int(id.index % uint32_t(cells[0])), int(id.index / uint32_t(cells[0]) % uint32_t(cells[1])),
                int(id.index / (uint32_t(cells[0]) * uint32_t(cells[1])))};
        }

        [[nodiscard]] uint32_t indexOf(const int level, const Vec3i& at) const
        {
            const Vec3i cells = brickCounts(levelDims(_detail->dims, level));
            return (uint32_t(at[2]) * uint32_t(cells[1]) + uint32_t(at[1])) * uint32_t(cells[0]) + uint32_t(at[0]);
        }

        /// Encoded, in the order of `ids`; none when they cannot be read.
        [[nodiscard]] std::vector<Texels> readGroup(const std::vector<BrickId>& ids) const
        {
            Vec3i low = placeOf(ids.front()), high = low;
            for (const BrickId& id : ids) {
                const Vec3i at = placeOf(id);
                for (size_t a = 0; a < 3; ++a) {
                    low[a] = std::min(low[a], at[a]);
                    high[a] = std::max(high[a], at[a]);
                }
            }
            const Vec3i count{high[0] - low[0] + 1, high[1] - low[1] + 1, high[2] - low[2] + 1};
            const auto bricks = readBricks(*_detail, ids.front().level, low, count);
            std::vector<Texels> out(bricks.empty() ? 0 : ids.size());
            parallelFor(out.size(), [&](const size_t n) {
                const Vec3i at = placeOf(ids[n]);
                const std::vector<float>& samples = bricks[(size_t(at[2] - low[2]) * size_t(count[1]) + size_t(at[1] - low[1])) * size_t(count[0]) +
                    size_t(at[0] - low[0])];
                out[n] = std::make_shared<const std::vector<uint8_t>>(
                    encodeSamples(samples.size(), _precision, _decode, [&](const size_t i) { return samples[i]; }));
            }, 8);
            return out;
        }

        void run()
        {
            std::unique_lock lock(_mutex);
            while (true) {
                _wake.wait(lock, [this] { return _stop || (!_queue.empty() && _ahead < kReadAhead); });
                if (_stop) return;
                const auto group = _groups.extract(_queue.front());
                _queue.pop_front();
                const std::vector<BrickId>& ids = group.mapped();
                for (const BrickId& id : ids) _reading.insert(keyOf(id));
                lock.unlock();
                std::vector<Texels> texels;
                try {
                    texels = readGroup(ids);
                    // Together some could not be read, each perhaps can.
                    if (texels.empty() && ids.size() > 1) {
                        for (const BrickId& id : ids) {
                            auto one = readGroup({id});
                            texels.push_back(one.empty() ? nullptr : std::move(one.front()));
                        }
                    }
                } catch (const std::exception& e) {
                    spdlog::warn("[streamedBricks] {}", e.what());
                }
                texels.resize(ids.size());
                lock.lock();
                for (size_t n = 0; n < ids.size(); ++n) {
                    const uint64_t key = keyOf(ids[n]);
                    _reading.erase(key);
                    if (!texels[n]) {
                        if (_failed.empty()) spdlog::warn("[streamedBricks] a part of the volume cannot be read; it stays coarse");
                        _failed.insert(key);
                        continue;
                    }
                    _order.push_front(key);
                    _kept.emplace(key, Kept{std::move(texels[n]), _order.begin()});
                    ++_ahead;
                }
            }
        }

        std::shared_ptr<const VolumeDetail> _detail;
        VolumePrecision _precision;
        VolumeDecode _decode;
        std::mutex _mutex;
        std::condition_variable _wake;
        size_t _memory;
        std::deque<uint64_t> _queue;            // of groups
        std::unordered_map<uint64_t, std::vector<BrickId>> _groups;
        std::unordered_set<uint64_t> _reading;
        std::unordered_map<uint64_t, Kept> _kept;
        std::list<uint64_t> _order;             // the last used first
        std::unordered_set<uint64_t> _failed;
        size_t _ahead = 0;
        bool _stop = false;
        std::array<std::thread, 2> _threads;    // one unpacks while the other reads
    };

    StreamedBricks::StreamedBricks() = default;
    StreamedBricks::~StreamedBricks() = default;

    bool StreamedBricks::alike(const VolumeDetail& a, const VolumeDetail& b)
    {
        return a.dims == b.dims && a.levels() == b.levels() && a.ranges.cells == b.ranges.cells && !a.coarse.empty() && !b.coarse.empty();
    }

    void StreamedBricks::retire(std::unique_ptr<Loader> loader)
    {
        std::erase_if(_retired, [](const std::future<void>& f) { return f.wait_for(std::chrono::seconds(0)) == std::future_status::ready; });
        if (loader) _retired.push_back(std::async(std::launch::async, [gone = std::move(loader)]() mutable { gone.reset(); }));
    }

    /// Bricks along each side of the atlas.
    Vec3i StreamedBricks::layoutFor(const bool two, const size_t brickBytes, const int maxSide) const
    {
        const size_t least = _fixed * (two ? 2 : 1), most = size_t(maxSide / kBrickSamples);
        size_t room = std::max(std::min(_budget / brickBytes, most * most * most), least);
        room = std::min(room, _tree.level(0).size() * (two ? 2 : 1) + least);
        Vec3i layout = atlasLayout(room, maxSide);
        if (size_t(layout[0]) * size_t(layout[1]) * size_t(layout[2]) * brickBytes > _budget) {
            // The layout rounds up: whole layers that fit.
            const int layers = int(room / (size_t(layout[0]) * size_t(layout[1])));
            if (size_t(layers) * size_t(layout[0]) * size_t(layout[1]) >= least) layout[2] = std::max(layers, 1);
        }
        return layout;
    }

    /// An empty atlas and index. The steps stay, and what they have in main memory.
    void StreamedBricks::makeAtlas(const Want& want, GraphicsDevice* device)
    {
        const VolumeDetail& d = *want.detail;
        auto shown = std::make_unique<BrickedVolume::Shown>();
        shown->precision = usablePrecision(want.precision, _gaps, detail_volumeTexture::formatSupport(*device));
        shown->dims = d.dims;
        shown->counts = _tree.level(0).cells;
        shown->planes = 2 * shown->counts[2];
        const size_t brickBytes = kBrickTexels * bytesPerSample(shown->precision);
        _two = want.next != nullptr;
        _layout = layoutFor(_two, brickBytes, maxVolumeTextureSize(*device));
        _slots.assign(size_t(_layout[0]) * size_t(_layout[1]) * size_t(_layout[2]), {});
        for (size_t a = 0; a < 3; ++a) shown->atlasTexels[a] = _layout[a] * kBrickSamples;
        shown->bytes = _slots.size() * brickBytes;
        _atlasTexels.clear();
        if constexpr (PartlyWritable<Texture>) {
            shown->atlas = detail_volumeTexture::plainTexture(device, shown->atlasTexels, detail_volumeTexture::pixelFormat(shown->precision),
                FilterMode::FILTER_LINEAR, "VolumeBricks");
            shown->index = detail_volumeTexture::plainTexture(device, {shown->counts[0], shown->counts[1], shown->planes},
                PixelFormat::PIXELFORMAT_RGBA32F, FilterMode::FILTER_NEAREST, "VolumeBrickIndex");
        } else {
            _atlasTexels.assign(shown->bytes, 0);
        }
        _shown = std::move(shown);
        for (Step& step : _steps) {
            for (auto& level : step.slotOf) std::fill(level.begin(), level.end(), -1);
        }
        _index.assign(_tree.level(0).size() * 2 * 4, 0.0f);
        _changedPlanes.assign(size_t(_shown->planes), 1);
        _refill = true;
    }

    void StreamedBricks::setStep(const size_t s, std::shared_ptr<const VolumeDetail> detail, const size_t memory)
    {
        Step& step = _steps[s];
        retire(std::move(step.loader));
        for (Slot& slot : _slots) if (slot.step == s) slot = {};
        step = {};
        step.detail = std::move(detail);
        if (!step.detail) {
            return;
        }
        for (int k = 0; k < step.detail->levels(); ++k) step.slotOf.emplace_back(_tree.level(k).size(), -1);
        step.loader = std::make_unique<Loader>(step.detail, _shown->precision,
            volumeDecodeFor(_shown->precision, step.detail->min, step.detail->max), memory);
    }

    void StreamedBricks::select(const Want& want)
    {
        if (std::exchange(_changed, false) || !(_look == want.look)) {
            _look = want.look;
            _shows = _tree.shown(_look);
            placeAll();
        }
        _view = want.view;
        ++_selection;
        _stale = false;
        _selectedAt = std::chrono::steady_clock::now();
        _wanted = _tree.select(_look, _view, (_slots.size() - fixedSlots()) / (want.next ? 2 : 1));
        _wantedKeys.clear();
        _above.clear();
        for (const BrickId& b : _wanted) _wantedKeys.insert(keyOf(b));
        for (BrickId b : _wanted) {
            while (b.level + 1 < _tree.levels()) {
                b = _tree.parentOf(b);
                if (!_above.insert(keyOf(b)).second) break;
            }
        }
        for (size_t s = 0; s < 2; ++s) {
            Step& step = _steps[s];
            step.missing = 0;
            step.asked = false;
            if (!step.detail) continue;
            for (const BrickId& b : _wanted) {
                if (const int32_t slot = slotOf(s, b); slot >= 0) _slots[size_t(slot)].used = _selection;
                else ++step.missing;
            }
            step.loader->settle(_wantedKeys);
            step.loader->ask({});
        }
    }

    /// Not wanted, but drawn until what is wanted in its place arrives.
    bool StreamedBricks::standsIn(const Slot& slot) const
    {
        const Step& step = _steps[slot.step];
        if (slot.used == 0 || step.missing == 0) return false;
        if (_above.contains(keyOf(slot.id))) return true;
        for (BrickId b = slot.id; b.level + 1 < _tree.levels();) {
            b = _tree.parentOf(b);
            if (_wantedKeys.contains(keyOf(b))) return step.slotOf[size_t(b.level)][b.index] < 0;
        }
        return false;
    }

    /// What is on the screen first; a step to come only once that is there.
    void StreamedBricks::ask(const bool blending)
    {
        for (size_t s = 0; s < 2; ++s) {
            Step& step = _steps[s];
            if (step.asked || !step.detail || (s != _own && !blending && _steps[_own].missing > 0)) continue;
            step.asked = true;
            std::vector<BrickId> toRead;
            for (const BrickId& b : _wanted) if (slotOf(s, b) < 0) toRead.push_back(b);
            step.loader->ask(toRead);
        }
    }

    /// Points a finest brick's entry at the finest of the bricks there that hold it.
    void StreamedBricks::place(const size_t s, const uint32_t finest)
    {
        const Step& step = _steps[s];
        if (!step.detail) return;
        float* const entry = _index.data() + (s * _tree.level(0).size() + finest) * 4;
        const VolumeRangeGrid& ranges = step.detail->ranges;
        if (!_shows[finest]) {
            entry[0] = ranges.lo[finest] <= ranges.hi[finest] ? ranges.lo[finest] * 0.5f + ranges.hi[finest] * 0.5f : kVolumeMissingValue;
            entry[1] = entry[2] = entry[3] = 0.0f;
            return;
        }
        BrickId id{0, finest};
        while (slotOf(s, id) < 0 && id.level + 1 < _tree.levels()) id = _tree.parentOf(id);
        const int32_t slot = slotOf(s, id);
        if (slot < 0) return;       // the coarsest are on their way, before anything is drawn
        const Vec3i in{slot % _layout[0], slot / _layout[0] % _layout[1], slot / (_layout[0] * _layout[1])};
        const Vec3i at = _tree.place({0, finest}), of = _tree.place(id);
        const float scale = 1.0f / float(1 << id.level);
        for (size_t a = 0; a < 3; ++a) {
            entry[a] = float(in[a] * kBrickSamples) + float((at[a] - (of[a] << id.level)) * kBrickCells) * scale;
        }
        entry[3] = scale;
    }

    void StreamedBricks::placeAll()
    {
        for (size_t s = 0; s < 2; ++s) {
            for (uint32_t b = 0; b < _shows.size(); ++b) place(s, b);
        }
        std::fill(_changedPlanes.begin(), _changedPlanes.end(), uint8_t{1});
    }

    void StreamedBricks::placeUnder(const size_t s, const BrickId& b)
    {
        const Vec3i& cells = _tree.level(0).cells;
        const Vec3i at = _tree.place(b);
        const auto end = [&](const size_t a) { return std::min((at[a] + 1) << b.level, cells[a]); };
        for (int z = at[2] << b.level; z < end(2); ++z) {
            _changedPlanes[s * size_t(cells[2]) + size_t(z)] = 1;
            for (int y = at[1] << b.level; y < end(1); ++y) {
                for (int x = at[0] << b.level; x < end(0); ++x) {
                    place(s, (uint32_t(z) * uint32_t(cells[1]) + uint32_t(y)) * uint32_t(cells[0]) + uint32_t(x));
                }
            }
        }
    }

    void StreamedBricks::bringIn(GraphicsDevice* device)
    {
        const size_t texelBytes = bytesPerSample(_shown->precision);
        std::vector<Loader::Texels> held;
        std::vector<Box> boxes;
        std::vector<std::pair<size_t, BrickId>> moved;
        const auto put = [&](const size_t s, const BrickId& id, const size_t slot, Loader::Texels texels) {
            if (_slots[slot].used != 0) {
                slotOf(_slots[slot].step, _slots[slot].id) = -1;
                moved.emplace_back(_slots[slot].step, _slots[slot].id);
            }
            _slots[slot] = {id, s, _selection};
            slotOf(s, id) = int32_t(slot);
            moved.emplace_back(s, id);
            const Vec3i at{int(slot) % _layout[0] * kBrickSamples, int(slot) / _layout[0] % _layout[1] * kBrickSamples,
                int(slot) / (_layout[0] * _layout[1]) * kBrickSamples};
            boxes.push_back({texels->data(), at, {kBrickSamples, kBrickSamples, kBrickSamples}});
            held.push_back(std::move(texels));
        };

        const int top = _tree.levels() - 1;
        const auto now = std::chrono::steady_clock::now();
        const std::array<size_t, 2> order{_own, 1 - _own};
        const auto bare = [&](const size_t s) { return _steps[s].detail && _steps[s].slotOf[size_t(top)][0] < 0; };
        if constexpr (!PartlyWritable<Texture>) {
            // Each time the whole atlas is sent.
            if (!bare(0) && !bare(1) && now - _sentAt < kResendEvery) return;
        }
        for (const size_t s : order) {
            if (!bare(s)) continue;             // the first time: the whole of the coarsest level
            const VolumeDetail& d = *_steps[s].detail;
            const VolumeDecode decode = volumeDecodeFor(_shown->precision, d.min, d.max);
            for (uint32_t b = 0; b < _fixed; ++b) {
                const std::vector<float> samples = readBrick(d, top, _tree.place({top, b}));
                put(s, {top, b}, s * _fixed + b, std::make_shared<const std::vector<uint8_t>>(
                    encodeSamples(samples.size(), _shown->precision, decode, [&](const size_t i) { return samples[i]; })));
            }
        }
        if (_steps[0].missing + _steps[1].missing > 0) {
            // Free slots first, then the longest unused, and last those that stand in for others.
            struct Spare
            {
                bool standsIn;
                uint64_t used;
                uint32_t slot;
                auto operator<=>(const Spare&) const = default;
            };
            std::vector<Spare> spare;
            for (size_t s = fixedSlots(); s < _slots.size(); ++s) {
                if (_slots[s].used != _selection) spare.push_back({standsIn(_slots[s]), _slots[s].used, uint32_t(s)});
            }
            // With nothing else to draw, a new atlas takes all of it at once.
            const bool atOnce = _refill && (!PartlyWritable<Texture> || !_held);
            const size_t some = std::min(spare.size(), atOnce ? spare.size() : PartlyWritable<Texture> ? kUploadsPerFrame : kReadAhead);
            std::partial_sort(spare.begin(), spare.begin() + std::ptrdiff_t(some), spare.end());
            size_t next = 0;
            _refill = _refill && !atOnce;
            for (const size_t s : order) {
                Step& step = _steps[s];
                if (step.missing == 0) continue;
                step.missing = 0;
                for (const BrickId& id : _wanted) {
                    if (slotOf(s, id) >= 0) continue;
                    Loader::Texels texels = next < some ? step.loader->take(id) : nullptr;
                    if (texels) put(s, id, spare[next++].slot, std::move(texels));
                    else if (!step.loader->failed(id)) ++step.missing;
                }
            }
            if (next < some || next == spare.size()) _refill = false;       // no more to take, or no room
        } else {
            _refill = false;
        }
        if (!_refill) {
            _held.reset();
            _heldOf.reset();
        }
        if (boxes.empty()) {
            return;
        }
        _sentAt = now;
        for (const auto& [s, id] : moved) placeUnder(s, id);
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
        for (int z = 0; z < _shown->planes; ++z) {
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
            auto index = detail_volumeTexture::plainTexture(device, {c[0], c[1], _shown->planes}, PixelFormat::PIXELFORMAT_RGBA32F, FilterMode::FILTER_NEAREST, "VolumeBrickIndex");
            index->setLevelData(0, reinterpret_cast<const uint8_t*>(_index.data()), _index.size() * sizeof(float));
            index->upload();
            _shown->index = std::move(index);
        }
    }

    void StreamedBricks::update(const Want& given, GraphicsDevice* device)
    {
        if (!given.detail || given.detail->coarse.empty() || !device) {
            return;
        }
        Want want = given;
        if (want.next && (want.next == want.detail || !alike(*want.detail, *want.next))) want.next.reset();

        const std::shared_ptr<const VolumeDetail>& present = _steps[_own].detail;
        const bool changed = present != want.detail || _steps[1 - _own].detail != want.next;
        if (changed || !_shown || _asked != want.precision || _budget != want.budgetBytes) {
            const bool sameGrid = _shown && alike(*present, *want.detail);
            const bool goesOn = sameGrid && (want.detail == present || want.detail == _steps[1 - _own].detail || (want.next && want.next == present));
            // Kept through a series, so that its steps do not go from one format to another and back.
            _gaps = (goesOn && _gaps) || want.detail->gaps || (want.next && want.next->gaps);
            const VolumePrecision precision = usablePrecision(want.precision, _gaps, detail_volumeTexture::formatSupport(*device));
            const bool keeps = sameGrid && precision == _shown->precision;
            _asked = want.precision;
            const bool sameBudget = std::exchange(_budget, want.budgetBytes) == want.budgetBytes;

            VolumeRangeGrid ranges = want.detail->ranges;
            if (want.next) {
                // Between the two a brick holds anything between their values.
                const VolumeRangeGrid& other = want.next->ranges;
                for (size_t b = 0; b < ranges.size(); ++b) {
                    ranges.lo[b] = std::min(ranges.lo[b], other.lo[b]);
                    ranges.hi[b] = std::max(ranges.hi[b], other.hi[b]);
                }
            }
            _tree = BrickTree(std::move(ranges), want.detail->levels());
            _fixed = _tree.level(_tree.levels() - 1).size();
            if (!keeps || want.detail != _heldOf) {
                _held.reset();
                _heldOf.reset();
            }
            if (!keeps) {
                for (size_t s = 0; s < 2; ++s) setStep(s, nullptr, 0);
            }
            bool fits = keeps && sameBudget;
            if (fits && want.next) {
                const Vec3i two = layoutFor(true, kBrickTexels * bytesPerSample(precision), maxVolumeTextureSize(*device));
                // The GPU takes a while over the first use of a large texture: not for a few more bricks.
                fits = _slots.size() > 2 * _fixed && size_t(two[0]) * size_t(two[1]) * size_t(two[2]) <= _slots.size() + _slots.size() / 4;
            }
            if (!fits) {
                if (PartlyWritable<Texture> && keeps && present == want.detail && !_held) {
                    _held = std::move(_shown);
                    _heldOf = want.detail;
                    if (_steps[1 - _own].detail != want.next) {     // it has none of the next one's: a blend shows its own
                        _held->nextPlane = _held->firstPlane;
                        _held->nextDecode = _held->decode;
                    }
                }
                makeAtlas(want, device);
            } else if (want.next && !std::exchange(_two, true)) {
                for (size_t i = _fixed; i < fixedSlots(); ++i) {    // room for its coarsest level
                    if (_slots[i].used != 0) slotOf(_slots[i].step, _slots[i].id) = -1;
                    _slots[i] = {};
                }
            }

            if (!_two) {
                _own = 0;       // the only one with slots for its coarsest level
            } else if (_steps[_own].detail != want.detail && (_steps[1 - _own].detail == want.detail || (want.next && _steps[_own].detail == want.next))) {
                _own = 1 - _own;
            }
            if (_steps[_own].detail != want.detail) setStep(_own, want.detail, want.memoryBytes);
            if (_steps[1 - _own].detail != want.next) setStep(1 - _own, want.next, want.memoryBytes);
            _changed = true;

            const auto decodeOf = [&](const VolumeDetail& d) { return volumeDecodeFor(_shown->precision, d.min, d.max); };
            _shown->decode = decodeOf(*want.detail);
            _shown->nextDecode = want.next ? decodeOf(*want.next) : VolumeDecode{};
            _shown->firstPlane = int(_own) * _shown->counts[2];
            _shown->nextPlane = int(1 - _own) * _shown->counts[2];
        }

        const bool lookChanged = !(_look == want.look);
        _stale = _changed || lookChanged || !(_view == want.view);
        // A selection takes some milliseconds: not in every frame of a moving view, nor of a blend
        // that moves the window along.
        if (_stale && (_changed || (lookChanged && !want.next) || std::chrono::steady_clock::now() - _selectedAt >= kSelectEvery)) {
            select(want);
        }
        ask(want.blending);
        bringIn(device);
        sendIndex(device);
        // After a new atlas has taken what it could.
        for (const Step& step : _steps) if (step.loader && !_refill) step.loader->setMemory(want.memoryBytes / (want.next ? 2 : 1));
        _shown->bricks = 0;
        _shown->level = _tree.levels() - 1;
        for (const Slot& s : _slots) {
            if (s.used == 0) continue;
            ++_shown->bricks;
            if (s.used == _selection && s.step == _own) _shown->level = std::min(_shown->level, s.id.level);
        }
    }
}
