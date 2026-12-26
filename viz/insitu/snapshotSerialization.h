// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// Binary "vtss" serialization of InSituDataStore::Snapshot for inter-process transport:
// a 32-byte header, a directory of 32-byte chunk descriptors, then the chunk data.
// Native little-endian numbers, length-prefixed strings.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "inSituAdaptor.h"
#include "transport.h"

namespace vis
{
    /// "vtss" read as a little-endian uint32.
    constexpr uint32_t kVtssMagic   = 0x73737476;
    // 2: the box of a volume or a field carries its double origin.
    // The header's steeringRevision needed no new version: it was a reserved field, always sent
    // as 0 and never read, so ends with and without it understand each other.
    constexpr uint32_t kVtssVersion = 2;

    enum class ChunkType : uint8_t
    {
        Volume      = 0,
        VectorField = 1,
        Sensors     = 2,
        Mesh        = 3,
        Annotations = 4,
    };

    #pragma pack(push, 1)

    /// Wire header for a complete snapshot message (32 bytes).
    struct SnapshotHeader
    {
        uint32_t magic;
        uint32_t version;
        double   time;
        int32_t  step;
        uint32_t chunkCount;
        uint32_t totalByteLength;
        uint32_t steeringRevision;   ///< Snapshot::steeringRevision; 0 also from senders without it.
    };
    static_assert(sizeof(SnapshotHeader) == 32);

    /// Directory entry describing one data chunk (32 bytes).
    struct ChunkDescriptor
    {
        ChunkType type;
        uint8_t   reserved[3];
        uint32_t  nameLength;     ///< UTF-8 bytes.
        uint64_t  dataOffset;     ///< From message start.
        uint64_t  dataLength;     ///< Includes the name.
        uint64_t  version;
    };
    static_assert(sizeof(ChunkDescriptor) == 32);

    #pragma pack(pop)

    /// Memory of received volumes and fields that nobody holds any more, for the next ones: a large
    /// new buffer costs more than filling it. Pass one to every deserializeSnapshot() of a stream.
    class SnapshotMemory
    {
    public:
        /// Buffers of one element type, from any thread.
        template <class T>
        class Pool
        {
        public:
            /// Keeps at most this many unused ones: what one snapshot needs.
            void setLimit(const size_t limit)
            {
                const std::lock_guard lock(mutex_);
                limit_ = limit;
                if (unused_.size() > limit_) unused_.resize(limit_);
            }
            [[nodiscard]] std::vector<T> take(const size_t count)
            {
                const std::lock_guard lock(mutex_);
                const auto it = std::find_if(unused_.begin(), unused_.end(), [&](const auto& b) { return b.capacity() >= count; });
                if (it == unused_.end()) return {};
                auto buffer = std::move(*it);
                unused_.erase(it);
                return buffer;
            }
            void give(std::vector<T> buffer)
            {
                const std::lock_guard lock(mutex_);
                if (buffer.capacity() > 0 && unused_.size() < limit_) unused_.push_back(std::move(buffer));
            }

        private:
            std::mutex mutex_;
            std::vector<std::vector<T>> unused_;
            size_t limit_ = 0;
        };

        Pool<float> samples;
        Pool<Vec3f> vectors;
    };

    namespace detail
    {
        /// A Data whose buffer goes back to the pool with its last owner, if the pool still exists.
        template <class Data, class T>
        std::shared_ptr<Data> makePooled(const std::shared_ptr<SnapshotMemory>& memory,
            SnapshotMemory::Pool<T> SnapshotMemory::* pool, std::vector<T> Data::* buffer)
        {
            if (!memory) return std::make_shared<Data>();
            return std::shared_ptr<Data>(new Data, [weak = std::weak_ptr(memory), pool, buffer](Data* data) {
                if (const auto held = weak.lock()) ((*held).*pool).give(std::move(data->*buffer));
                delete data;
            });
        }

        template <typename T>
        inline void appendRaw(std::vector<uint8_t>& buf, const T& value)
        {
            static_assert(std::is_trivially_copyable_v<T>);
            const auto* ptr = reinterpret_cast<const uint8_t*>(&value);
            buf.insert(buf.end(), ptr, ptr + sizeof(T));
        }

        template <typename T>
        inline void appendSpan(std::vector<uint8_t>& buf,
                               const T* data, size_t count)
        {
            const auto* ptr = reinterpret_cast<const uint8_t*>(data);
            buf.insert(buf.end(), ptr, ptr + count * sizeof(T));
        }

        inline void appendString(std::vector<uint8_t>& buf, const std::string& str)
        {
            const auto len = static_cast<uint32_t>(str.size());
            appendRaw(buf, len);
            buf.insert(buf.end(), str.begin(), str.end());
        }

        /// Whether [offset, offset + bytes) lies within dataLen; overflow-safe for wire values.
        inline bool fits(const uint64_t offset, const uint64_t bytes, const uint64_t dataLen)
        {
            return offset <= dataLen && bytes <= dataLen - offset;
        }

        /// Advances offset.
        template <typename T>
        inline bool readRaw(const uint8_t* data, size_t dataLen,
                            size_t& offset, T& out)
        {
            if (!fits(offset, sizeof(T), dataLen)) return false;
            std::memcpy(&out, data + offset, sizeof(T));
            offset += sizeof(T);
            return true;
        }

        /// Advances offset.
        template <typename T>
        inline bool readSpan(const uint8_t* data, size_t dataLen,
                             size_t& offset, T* out, size_t count)
        {
            if (offset > dataLen || count > (dataLen - offset) / sizeof(T)) return false;
            const size_t bytes = count * sizeof(T);
            if (bytes > 0) std::memcpy(out, data + offset, bytes);   // out may be null for none
            offset += bytes;
            return true;
        }

        /// Whether `count` elements of at least `elemBytes` each can still follow offset. Checked
        /// before allocating for a count off the wire.
        inline bool hasElements(const size_t dataLen, const size_t offset, const uint64_t count, const size_t elemBytes)
        {
            return offset <= dataLen && count <= (dataLen - offset) / elemBytes;
        }

        /// Whether three dims off the wire are non-negative and multiply to `count`.
        template <class Dims>
        inline bool dimsHold(const Dims& dims, const uint64_t count)
        {
            uint64_t product = 1;
            for (int a = 0; a < 3; ++a) {
                if (dims[a] < 0) return false;
                product *= static_cast<uint64_t>(dims[a]);   // each below 2^31, count below 2^32: checked before it can wrap
                if (product > count) return false;
            }
            return product == count;
        }

        /// Advances offset.
        inline bool readString(const uint8_t* data, size_t dataLen,
                               size_t& offset, std::string& out)
        {
            uint32_t len = 0;
            if (!readRaw(data, dataLen, offset, len)) return false;
            if (!fits(offset, len, dataLen)) return false;
            out.assign(reinterpret_cast<const char*>(data + offset), len);
            offset += len;
            return true;
        }

        // Optional sections after a volume's/field's samples: tag (u8), length (u32), payload.
        // Written only when non-empty; unknown tags are skipped, so old and new ends interoperate.

        enum class Section : uint8_t
        {
            Quantity = 1,   ///< Two strings: what the samples measure, and their unit.
            Missing = 2,    ///< A volume's missing samples: their count, then a bit for each sample.
            Axes = 3        ///< Six strings: the names of the box's three axes, then their units.
        };

        inline void appendSection(std::vector<uint8_t>& buf, const Section tag, const std::vector<uint8_t>& payload)
        {
            appendRaw(buf, static_cast<uint8_t>(tag));
            appendRaw(buf, static_cast<uint32_t>(payload.size()));
            buf.insert(buf.end(), payload.begin(), payload.end());
        }

        inline void appendQuantity(std::vector<uint8_t>& buf, const std::string& quantity, const std::string& unit)
        {
            if (quantity.empty() && unit.empty()) return;
            std::vector<uint8_t> payload;
            appendString(payload, quantity);
            appendString(payload, unit);
            appendSection(buf, Section::Quantity, payload);
        }

        inline void appendAxes(std::vector<uint8_t>& buf, const std::array<std::string, 3>& names,
                               const std::array<std::string, 3>& units)
        {
            bool any = false;
            for (int a = 0; a < 3; ++a) any = any || !names[a].empty() || !units[a].empty();
            if (!any) return;
            std::vector<uint8_t> payload;
            for (const auto& name : names) appendString(payload, name);
            for (const auto& unit : units) appendString(payload, unit);
            appendSection(buf, Section::Axes, payload);
        }

        inline void appendMissing(std::vector<uint8_t>& buf, const std::vector<uint8_t>& missing)
        {
            if (missing.empty()) return;
            std::vector<uint8_t> payload;
            appendRaw(payload, static_cast<uint32_t>(missing.size()));
            const size_t start = payload.size();
            payload.resize(start + (missing.size() + 7) / 8, 0);
            for (size_t i = 0; i < missing.size(); ++i) {
                if (missing[i]) payload[start + i / 8] |= static_cast<uint8_t>(1u << (i % 8));
            }
            appendSection(buf, Section::Missing, payload);
        }

        struct Sections
        {
            std::string quantity, unit;
            std::array<std::string, 3> axisNames, axisUnits;
            std::vector<uint8_t> missing;   ///< One entry per sample; empty when not sent.
        };

        /// False when a section overruns the chunk or is malformed; the mask must cover sampleCount.
        inline bool readSections(const uint8_t* data, const size_t chunkEnd, size_t& offset, const size_t sampleCount,
                                 Sections& out)
        {
            while (offset < chunkEnd) {
                uint8_t tag = 0;
                uint32_t length = 0;
                if (!readRaw(data, chunkEnd, offset, tag) || !readRaw(data, chunkEnd, offset, length)) return false;
                if (!fits(offset, length, chunkEnd)) return false;
                const size_t end = offset + length;
                if (tag == static_cast<uint8_t>(Section::Quantity)) {
                    if (!readString(data, end, offset, out.quantity) || !readString(data, end, offset, out.unit)) return false;
                } else if (tag == static_cast<uint8_t>(Section::Axes)) {
                    for (auto& name : out.axisNames) if (!readString(data, end, offset, name)) return false;
                    for (auto& unit : out.axisUnits) if (!readString(data, end, offset, unit)) return false;
                } else if (tag == static_cast<uint8_t>(Section::Missing)) {
                    uint32_t count = 0;
                    if (!readRaw(data, end, offset, count)) return false;
                    if (count != sampleCount || !fits(offset, (static_cast<size_t>(count) + 7) / 8, end)) return false;
                    out.missing.assign(count, 0);
                    bool any = false;
                    for (size_t i = 0; i < count; ++i) {
                        out.missing[i] = (data[offset + i / 8] >> (i % 8)) & 1u;
                        any = any || out.missing[i] != 0;
                    }
                    if (!any) out.missing.clear();
                }
                offset = end;   // also skips unknown tags
            }
            return true;
        }

        inline void encodeVolumeChunk(
            std::vector<uint8_t>& buf, const std::string& name, const Volume3D& vol)
        {
            appendString(buf, name);
            appendRaw(buf, vol.dims[0]); appendRaw(buf, vol.dims[1]); appendRaw(buf, vol.dims[2]);
            appendRaw(buf, vol.spacing[0]); appendRaw(buf, vol.spacing[1]); appendRaw(buf, vol.spacing[2]);
            appendRaw(buf, vol.domain.min[0]); appendRaw(buf, vol.domain.min[1]); appendRaw(buf, vol.domain.min[2]);
            appendRaw(buf, vol.domain.max[0]); appendRaw(buf, vol.domain.max[1]); appendRaw(buf, vol.domain.max[2]);
            appendRaw(buf, vol.domain.origin[0]); appendRaw(buf, vol.domain.origin[1]); appendRaw(buf, vol.domain.origin[2]);
            const auto count = static_cast<uint32_t>(vol.data.size());
            appendRaw(buf, count);
            appendSpan(buf, vol.data.data(), vol.data.size());
            appendQuantity(buf, vol.quantity, vol.unit);
            appendAxes(buf, vol.axisNames, vol.axisUnits);
            // A mask that does not match the sample count is useless to a receiver.
            if (vol.missing.size() == vol.data.size()) appendMissing(buf, vol.missing);
        }

        inline std::shared_ptr<Volume3D> decodeVolumeChunk(
            const uint8_t* data, size_t len, size_t& offset,
            const std::string& /*name already read*/, const std::shared_ptr<SnapshotMemory>& memory = nullptr)
        {
            auto vol = makePooled(memory, &SnapshotMemory::samples, &Volume3D::data);
            if (!readRaw(data, len, offset, vol->dims[0])) return nullptr;
            if (!readRaw(data, len, offset, vol->dims[1])) return nullptr;
            if (!readRaw(data, len, offset, vol->dims[2])) return nullptr;
            if (!readRaw(data, len, offset, vol->spacing[0])) return nullptr;
            if (!readRaw(data, len, offset, vol->spacing[1])) return nullptr;
            if (!readRaw(data, len, offset, vol->spacing[2])) return nullptr;
            if (!readRaw(data, len, offset, vol->domain.min[0])) return nullptr;
            if (!readRaw(data, len, offset, vol->domain.min[1])) return nullptr;
            if (!readRaw(data, len, offset, vol->domain.min[2])) return nullptr;
            if (!readRaw(data, len, offset, vol->domain.max[0])) return nullptr;
            if (!readRaw(data, len, offset, vol->domain.max[1])) return nullptr;
            if (!readRaw(data, len, offset, vol->domain.max[2])) return nullptr;
            if (!readRaw(data, len, offset, vol->domain.origin[0])) return nullptr;
            if (!readRaw(data, len, offset, vol->domain.origin[1])) return nullptr;
            if (!readRaw(data, len, offset, vol->domain.origin[2])) return nullptr;
            uint32_t count = 0;
            if (!readRaw(data, len, offset, count)) return nullptr;
            if (!dimsHold(vol->dims, count)) return nullptr;
            if (!hasElements(len, offset, count, sizeof(float))) return nullptr;
            if (memory) vol->data = memory->samples.take(count);
            vol->data.resize(count);
            if (!readSpan(data, len, offset, vol->data.data(), count)) return nullptr;
            return vol;
        }

        inline void encodeVectorFieldChunk(
            std::vector<uint8_t>& buf, const std::string& name, const VectorField3D& field)
        {
            appendString(buf, name);
            appendRaw(buf, field.dims[0]); appendRaw(buf, field.dims[1]); appendRaw(buf, field.dims[2]);
            appendRaw(buf, field.domain.min[0]); appendRaw(buf, field.domain.min[1]); appendRaw(buf, field.domain.min[2]);
            appendRaw(buf, field.domain.max[0]); appendRaw(buf, field.domain.max[1]); appendRaw(buf, field.domain.max[2]);
            appendRaw(buf, field.domain.origin[0]); appendRaw(buf, field.domain.origin[1]); appendRaw(buf, field.domain.origin[2]);
            const auto count = static_cast<uint32_t>(field.values.size());
            appendRaw(buf, count);
            appendSpan(buf, field.values.data(), field.values.size());
            appendQuantity(buf, field.quantity, field.unit);
            appendAxes(buf, field.axisNames, field.axisUnits);
        }

        inline std::shared_ptr<VectorField3D> decodeVectorFieldChunk(
            const uint8_t* data, size_t len, size_t& offset, const std::shared_ptr<SnapshotMemory>& memory = nullptr)
        {
            auto field = makePooled(memory, &SnapshotMemory::vectors, &VectorField3D::values);
            if (!readRaw(data, len, offset, field->dims[0])) return nullptr;
            if (!readRaw(data, len, offset, field->dims[1])) return nullptr;
            if (!readRaw(data, len, offset, field->dims[2])) return nullptr;
            if (!readRaw(data, len, offset, field->domain.min[0])) return nullptr;
            if (!readRaw(data, len, offset, field->domain.min[1])) return nullptr;
            if (!readRaw(data, len, offset, field->domain.min[2])) return nullptr;
            if (!readRaw(data, len, offset, field->domain.max[0])) return nullptr;
            if (!readRaw(data, len, offset, field->domain.max[1])) return nullptr;
            if (!readRaw(data, len, offset, field->domain.max[2])) return nullptr;
            if (!readRaw(data, len, offset, field->domain.origin[0])) return nullptr;
            if (!readRaw(data, len, offset, field->domain.origin[1])) return nullptr;
            if (!readRaw(data, len, offset, field->domain.origin[2])) return nullptr;
            uint32_t count = 0;
            if (!readRaw(data, len, offset, count)) return nullptr;
            if (!dimsHold(field->dims, count)) return nullptr;
            if (!hasElements(len, offset, count, sizeof(Vec3f))) return nullptr;
            if (memory) field->values = memory->vectors.take(count);
            field->values.resize(count);
            if (!readSpan(data, len, offset, field->values.data(), count)) return nullptr;
            return field;
        }

        inline void encodeSensorsChunk(
            std::vector<uint8_t>& buf, const std::string& name, const SensorDataSet& sensors)
        {
            appendString(buf, name);
            const auto sensorCount = static_cast<uint32_t>(sensors.sensors.size());
            appendRaw(buf, sensorCount);

            for (const auto& sd : sensors.sensors) {
                appendString(buf, sd.id);
                appendString(buf, sd.label);
                appendString(buf, sd.unit);
                appendRaw(buf, static_cast<uint8_t>(sd.type));
                const uint8_t spad[3] = {0, 0, 0};
                appendSpan(buf, spad, 3);
                appendRaw(buf, sd.position[0]);
                appendRaw(buf, sd.position[1]);
                appendRaw(buf, sd.position[2]);
                const auto sampleCount = static_cast<uint32_t>(sd.timeSeries.samples.size());
                appendRaw(buf, sampleCount);
                for (const auto& sample : sd.timeSeries.samples) {
                    appendRaw(buf, sample.timestamp);
                    appendRaw(buf, sample.value[0]);
                    appendRaw(buf, sample.value[1]);
                    appendRaw(buf, sample.value[2]);
                    appendRaw(buf, sample.value[3]);
                }
            }
        }

        inline std::shared_ptr<SensorDataSet> decodeSensorsChunk(
            const uint8_t* data, size_t len, size_t& offset)
        {
            auto sensors = std::make_shared<SensorDataSet>();
            uint32_t sensorCount = 0;
            if (!readRaw(data, len, offset, sensorCount)) return nullptr;

            // The least a sensor takes: three string lengths, type and padding, sample count.
            if (!hasElements(len, offset, sensorCount, 20)) return nullptr;
            sensors->sensors.resize(sensorCount);
            for (uint32_t i = 0; i < sensorCount; ++i) {
                auto& sd = sensors->sensors[i];
                if (!readString(data, len, offset, sd.id)) return nullptr;
                if (!readString(data, len, offset, sd.label)) return nullptr;
                if (!readString(data, len, offset, sd.unit)) return nullptr;
                uint8_t typeVal = 0;
                if (!readRaw(data, len, offset, typeVal)) return nullptr;
                if (typeVal > static_cast<uint8_t>(SensorType::Vector)) return nullptr;
                sd.type = static_cast<SensorType>(typeVal);
                uint8_t spad[3];
                if (!readSpan(data, len, offset, spad, 3)) return nullptr;
                if (!readRaw(data, len, offset, sd.position[0])) return nullptr;
                if (!readRaw(data, len, offset, sd.position[1])) return nullptr;
                if (!readRaw(data, len, offset, sd.position[2])) return nullptr;
                uint32_t sampleCount = 0;
                if (!readRaw(data, len, offset, sampleCount)) return nullptr;
                if (!hasElements(len, offset, sampleCount,
                        sizeof(sd.timeSeries.samples[0].timestamp) + 4 * sizeof(sd.timeSeries.samples[0].value[0]))) {
                    return nullptr;
                }
                sd.timeSeries.samples.resize(sampleCount);
                for (uint32_t j = 0; j < sampleCount; ++j) {
                    auto& s = sd.timeSeries.samples[j];
                    if (!readRaw(data, len, offset, s.timestamp)) return nullptr;
                    if (!readRaw(data, len, offset, s.value[0])) return nullptr;
                    if (!readRaw(data, len, offset, s.value[1])) return nullptr;
                    if (!readRaw(data, len, offset, s.value[2])) return nullptr;
                    if (!readRaw(data, len, offset, s.value[3])) return nullptr;
                }
            }
            return sensors;
        }

        inline void encodeMeshChunk(
            std::vector<uint8_t>& buf, const std::string& name, const SimMesh& mesh)
        {
            appendString(buf, name);
            const auto vertexCount = static_cast<uint32_t>(mesh.positions.size());
            const auto indexCount = static_cast<uint32_t>(mesh.indices.size());
            const auto hasNormals = static_cast<uint8_t>(mesh.hasNormals() ? 1 : 0);
            const auto hasColors = static_cast<uint8_t>(mesh.hasColors() ? 1 : 0);
            appendRaw(buf, vertexCount);
            appendRaw(buf, indexCount);
            appendRaw(buf, hasNormals);
            appendRaw(buf, hasColors);
            const uint8_t mpad[2] = {0, 0};
            appendSpan(buf, mpad, 2);
            appendSpan(buf, mesh.positions.data(), mesh.positions.size());
            if (hasNormals) {
                appendSpan(buf, mesh.normals.data(), mesh.normals.size());
            }
            appendSpan(buf, mesh.indices.data(), mesh.indices.size());
            if (hasColors) {
                appendSpan(buf, mesh.colors.data(), mesh.colors.size());
            }
        }

        inline std::shared_ptr<SimMesh> decodeMeshChunk(
            const uint8_t* data, size_t len, size_t& offset)
        {
            auto mesh = std::make_shared<SimMesh>();
            uint32_t vertexCount = 0, indexCount = 0;
            uint8_t hasNormals = 0, hasColors = 0;
            if (!readRaw(data, len, offset, vertexCount)) return nullptr;
            if (!readRaw(data, len, offset, indexCount)) return nullptr;
            if (!readRaw(data, len, offset, hasNormals)) return nullptr;
            if (!readRaw(data, len, offset, hasColors)) return nullptr;
            uint8_t mpad[2];
            if (!readSpan(data, len, offset, mpad, 2)) return nullptr;

            // Each array is sized only once its bytes are known to be there.
            auto readArray = [&](auto& out, const uint32_t count) {
                if (!hasElements(len, offset, count, sizeof(out[0]))) return false;
                out.resize(count);
                return readSpan(data, len, offset, out.data(), count);
            };
            if (!readArray(mesh->positions, vertexCount)) return nullptr;
            if (hasNormals && !readArray(mesh->normals, vertexCount)) return nullptr;
            if (!readArray(mesh->indices, indexCount)) return nullptr;
            if (hasColors && !readArray(mesh->colors, vertexCount)) return nullptr;
            for (const uint32_t index : mesh->indices) {
                if (index >= vertexCount) return nullptr;
            }
            return mesh;
        }

        inline void encodeAnnotationsChunk(
            std::vector<uint8_t>& buf, const std::string& name, const AnnotationSet& annotations)
        {
            appendString(buf, name);
            const auto count = static_cast<uint32_t>(annotations.annotations.size());
            appendRaw(buf, count);
            for (const auto& ann : annotations.annotations) {
                appendString(buf, ann.id);
                appendString(buf, ann.text);
                appendRaw(buf, ann.severity);
                appendRaw(buf, ann.timestamp);
            }
        }

        inline std::shared_ptr<AnnotationSet> decodeAnnotationsChunk(
            const uint8_t* data, size_t len, size_t& offset)
        {
            auto set = std::make_shared<AnnotationSet>();
            uint32_t count = 0;
            if (!readRaw(data, len, offset, count)) return nullptr;
            // The least an annotation takes: two string lengths, severity, timestamp.
            if (!hasElements(len, offset, count, 8 + sizeof(set->annotations[0].severity) + sizeof(set->annotations[0].timestamp))) {
                return nullptr;
            }
            set->annotations.resize(count);
            for (uint32_t i = 0; i < count; ++i) {
                auto& a = set->annotations[i];
                if (!readString(data, len, offset, a.id)) return nullptr;
                if (!readString(data, len, offset, a.text)) return nullptr;
                if (!readRaw(data, len, offset, a.severity)) return nullptr;
                if (!readRaw(data, len, offset, a.timestamp)) return nullptr;
            }
            return set;
        }

    }  // namespace detail

    /// The size of serializeSnapshot(snapshot), without copying its volumes and fields. Use it to
    /// size SharedMemoryConfig::bufferSize, with room to spare for what grows between timesteps.
    [[nodiscard]] inline size_t serializedSnapshotBytes(const InSituDataStore::Snapshot& snapshot)
    {
        size_t bytes = sizeof(SnapshotHeader);
        std::vector<uint8_t> chunk;
        const auto add = [&](const auto& encode, const std::string& name, const auto& what, const size_t more = 0) {
            chunk.clear();
            encode(chunk, name, what);
            bytes += sizeof(ChunkDescriptor) + chunk.size() + more;
        };
        for (const auto& [name, vol] : snapshot.volumes) {
            if (!vol) continue;
            Volume3D shell;   // everything but the samples
            shell.quantity = vol->quantity;
            shell.unit = vol->unit;
            shell.axisNames = vol->axisNames;
            shell.axisUnits = vol->axisUnits;
            const size_t count = vol->data.size();
            const bool masked = !vol->missing.empty() && vol->missing.size() == count;
            add(detail::encodeVolumeChunk, name, shell, count * sizeof(float) +
                (masked ? 9 + (count + 7) / 8 : 0));   // 9: the section's tag, length and count
        }
        for (const auto& [name, field] : snapshot.fields) {
            if (!field) continue;
            VectorField3D shell;
            shell.quantity = field->quantity;
            shell.unit = field->unit;
            shell.axisNames = field->axisNames;
            shell.axisUnits = field->axisUnits;
            add(detail::encodeVectorFieldChunk, name, shell, field->values.size() * sizeof(Vec3f));
        }
        for (const auto& [name, s] : snapshot.sensors) if (s) add(detail::encodeSensorsChunk, name, *s);
        for (const auto& [name, m] : snapshot.meshes) if (m) add(detail::encodeMeshChunk, name, *m);
        for (const auto& [name, a] : snapshot.annotations) if (a) add(detail::encodeAnnotationsChunk, name, *a);
        return bytes;
    }

    /// No bytes when the snapshot is over the format's 4 GiB. `buffer` is written over: pass one
    /// that held a snapshot before to reuse its memory (Transport::reuseBuffer()).
    [[nodiscard]] inline TransportMessage serializeSnapshot(
        const InSituDataStore::Snapshot& snapshot, std::vector<uint8_t> buffer = {})
    {
        // The header's length and the arrays' counts are 32-bit.
        constexpr size_t limit = std::numeric_limits<uint32_t>::max();
        size_t chunkCount = 0, large = 0;   // large: the samples, nearly all of most snapshots
        const auto count = [&chunkCount](const auto& map) { for (const auto& [name, item] : map) if (item) ++chunkCount; };
        count(snapshot.volumes);
        count(snapshot.fields);
        count(snapshot.sensors);
        count(snapshot.meshes);
        count(snapshot.annotations);
        for (const auto& [name, vol] : snapshot.volumes) if (vol) large += vol->data.size() * sizeof(float) + vol->missing.size() / 8;
        for (const auto& [name, field] : snapshot.fields) if (field) large += field->values.size() * sizeof(Vec3f);
        if (large > limit) return {};

        TransportMessage msg;
        msg.data = std::move(buffer);
        auto& out = msg.data;
        out.clear();
        out.reserve(sizeof(SnapshotHeader) + large + chunkCount * (sizeof(ChunkDescriptor) + 512));   // 512: names and units
        out.resize(sizeof(SnapshotHeader) + chunkCount * sizeof(ChunkDescriptor));   // filled in below

        size_t next = sizeof(SnapshotHeader);
        const auto add = [&](const ChunkType type, const auto& map, const auto& encode) {
            for (const auto& [name, item] : map) {
                if (!item) continue;
                ChunkDescriptor desc{};   // zeroed: its reserved bytes go on the wire
                desc.type = type;
                desc.nameLength = static_cast<uint32_t>(name.size());
                desc.version = item->version;
                desc.dataOffset = out.size();
                encode(out, name, *item);
                desc.dataLength = out.size() - desc.dataOffset;
                std::memcpy(out.data() + next, &desc, sizeof desc);
                next += sizeof desc;
            }
        };
        add(ChunkType::Volume, snapshot.volumes, detail::encodeVolumeChunk);
        add(ChunkType::VectorField, snapshot.fields, detail::encodeVectorFieldChunk);
        add(ChunkType::Sensors, snapshot.sensors, detail::encodeSensorsChunk);
        add(ChunkType::Mesh, snapshot.meshes, detail::encodeMeshChunk);
        add(ChunkType::Annotations, snapshot.annotations, detail::encodeAnnotationsChunk);
        if (out.size() > limit) return {};

        SnapshotHeader header{};
        header.magic = kVtssMagic;
        header.version = kVtssVersion;
        header.time = snapshot.time;
        header.step = static_cast<int32_t>(snapshot.step);
        header.chunkCount = static_cast<uint32_t>(chunkCount);
        header.totalByteLength = static_cast<uint32_t>(out.size());
        header.steeringRevision = snapshot.steeringRevision;
        std::memcpy(out.data(), &header, sizeof header);
        return msg;
    }

    /// std::nullopt on format errors or version mismatch.
    [[nodiscard]] inline std::optional<InSituDataStore::Snapshot>
    deserializeSnapshot(const TransportMessage& message, const std::shared_ptr<SnapshotMemory>& memory = nullptr)
    {
        const auto* data = message.data.data();
        const size_t len = message.data.size();

        if (len < sizeof(SnapshotHeader)) return std::nullopt;
        SnapshotHeader header{};
        std::memcpy(&header, data, sizeof(SnapshotHeader));

        if (header.magic != kVtssMagic) return std::nullopt;
        if (header.version != kVtssVersion) return std::nullopt;
        if (header.totalByteLength != len) return std::nullopt;

        const size_t directoryStart = sizeof(SnapshotHeader);
        const size_t directorySize = header.chunkCount * sizeof(ChunkDescriptor);
        if (!detail::fits(directoryStart, directorySize, len)) return std::nullopt;

        std::vector<ChunkDescriptor> descriptors(header.chunkCount);
        if (directorySize > 0) std::memcpy(descriptors.data(), data + directoryStart, directorySize);

        InSituDataStore::Snapshot snap;
        snap.time = header.time;
        snap.step = header.step;
        snap.steeringRevision = header.steeringRevision;

        if (memory) {
            const auto count = [&](const ChunkType type) {
                return static_cast<size_t>(std::count_if(descriptors.begin(), descriptors.end(), [&](const auto& d) { return d.type == type; }));
            };
            memory->samples.setLimit(count(ChunkType::Volume));
            memory->vectors.setLimit(count(ChunkType::VectorField));
        }

        for (const auto& desc : descriptors) {
            if (!detail::fits(desc.dataOffset, desc.dataLength, len)) return std::nullopt;

            // Decoders are bounded by the chunk, not the message: none reads into the next one.
            const size_t chunkEnd = static_cast<size_t>(desc.dataOffset + desc.dataLength);
            size_t offset = desc.dataOffset;
            std::string name;
            if (!detail::readString(data, chunkEnd, offset, name)) return std::nullopt;

            switch (desc.type) {
                case ChunkType::Volume: {
                    auto vol = detail::decodeVolumeChunk(data, chunkEnd, offset, name, memory);
                    if (!vol) return std::nullopt;
                    detail::Sections sections;
                    if (!detail::readSections(data, chunkEnd, offset, vol->data.size(), sections)) {
                        return std::nullopt;
                    }
                    vol->quantity = std::move(sections.quantity);
                    vol->unit = std::move(sections.unit);
                    vol->axisNames = std::move(sections.axisNames);
                    vol->axisUnits = std::move(sections.axisUnits);
                    vol->missing = std::move(sections.missing);
                    // The sender's version is another process's counter; restamp locally to avoid collisions.
                    vol->touch();
                    snap.volumes[name] = std::move(vol);
                    break;
                }
                case ChunkType::VectorField: {
                    auto field = detail::decodeVectorFieldChunk(data, chunkEnd, offset, memory);
                    if (!field) return std::nullopt;
                    detail::Sections sections;
                    if (!detail::readSections(data, chunkEnd, offset, 0, sections)) {
                        return std::nullopt;
                    }
                    field->quantity = std::move(sections.quantity);
                    field->unit = std::move(sections.unit);
                    field->axisNames = std::move(sections.axisNames);
                    field->axisUnits = std::move(sections.axisUnits);
                    field->version = desc.version;
                    snap.fields[name] = std::move(field);
                    break;
                }
                case ChunkType::Sensors: {
                    auto sensors = detail::decodeSensorsChunk(data, chunkEnd, offset);
                    if (!sensors) return std::nullopt;
                    sensors->version = desc.version;
                    snap.sensors[name] = std::move(sensors);
                    break;
                }
                case ChunkType::Mesh: {
                    auto mesh = detail::decodeMeshChunk(data, chunkEnd, offset);
                    if (!mesh) return std::nullopt;
                    mesh->version = desc.version;
                    snap.meshes[name] = std::move(mesh);
                    break;
                }
                case ChunkType::Annotations: {
                    auto ann = detail::decodeAnnotationsChunk(data, chunkEnd, offset);
                    if (!ann) return std::nullopt;
                    ann->version = desc.version;
                    snap.annotations[name] = std::move(ann);
                    break;
                }
                default:
                    return std::nullopt;
            }
        }

        return snap;
    }

}  // namespace vis
