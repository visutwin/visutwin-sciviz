// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The in-situ snapshot wire format: a snapshot survives a round trip, and a message that
// lies about its layout is refused instead of read past its end.
//
// The messages come from another process (or another machine), so every offset and length
// in them is untrusted. A bounds check written as `offset + length > size` passes for an
// offset near 2^64 whose sum wraps to a small number, and the read that follows lands
// before the buffer; these tests build such messages by editing a valid one.

#include <cstring>
#include <iostream>
#include <memory>

#include "support/check.h"
#include "viz/insitu/snapshotSerialization.h"

using namespace vis;
using namespace vis::test;

namespace
{
    TransportMessage validMessage()
    {
        InSituDataStore::Snapshot snap;
        snap.time = 2.5;
        snap.step = 7;
        auto vol = std::make_shared<Volume3D>();
        vol->resize({2, 3, 4});
        vol->domain = {{-1.0f, 0.0f, 1.0f}, {1.0f, 2.0f, 5.0f}};
        for (size_t i = 0; i < vol->data.size(); ++i) {
            vol->data[i] = 0.5f * static_cast<float>(i);
        }
        snap.volumes["density"] = vol;
        return serializeSnapshot(snap);
    }

    ChunkDescriptor firstChunk(const TransportMessage& msg)
    {
        ChunkDescriptor desc;
        std::memcpy(&desc, msg.data.data() + sizeof(SnapshotHeader), sizeof desc);
        return desc;
    }

    TransportMessage withFirstChunk(TransportMessage msg, const ChunkDescriptor& desc)
    {
        std::memcpy(msg.data.data() + sizeof(SnapshotHeader), &desc, sizeof desc);
        return msg;
    }
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "round trip\n";
    {
        const auto msg = validMessage();
        const auto snap = deserializeSnapshot(msg);
        if (check(snap.has_value(), "a serialized snapshot decodes")) {
            check(snap->time == 2.5 && snap->step == 7, "with its time and step");
            const auto it = snap->volumes.find("density");
            if (check(it != snap->volumes.end() && it->second, "and its volume by name")) {
                const auto& vol = *it->second;
                bool same = vol.dims == Vec3i{2, 3, 4} && vol.data.size() == 24 &&
                            vol.domain.min == Vec3f{-1.0f, 0.0f, 1.0f} && vol.domain.max == Vec3f{1.0f, 2.0f, 5.0f};
                for (size_t i = 0; same && i < vol.data.size(); ++i) {
                    same = vol.data[i] == 0.5f * static_cast<float>(i);
                }
                check(same, "whose dims, domain and voxels are the ones sent");
                check(vol.version != 0 && vol.version != firstChunk(msg).version,
                    "stamped here, not with the sender's version (another process's counter)");
            }
        }
    }

    std::cout << "\nmessages that lie about their layout\n";
    {
        const auto msg = validMessage();
        auto desc = firstChunk(msg);
        desc.dataOffset = ~uint64_t{0} - 3;   // + 4 wraps to 0
        desc.dataLength = 4;
        check(!deserializeSnapshot(withFirstChunk(msg, desc)).has_value(),
            "a chunk whose offset + length wraps past 2^64 is refused");
    }
    {
        const auto msg = validMessage();
        auto desc = firstChunk(msg);
        desc.dataLength = ~uint64_t{0} - desc.dataOffset + 1;   // offset + length wraps to 0
        check(!deserializeSnapshot(withFirstChunk(msg, desc)).has_value(),
            "a chunk whose length wraps the sum is refused");
    }
    {
        const auto msg = validMessage();
        auto desc = firstChunk(msg);
        desc.dataLength = msg.data.size();   // runs past the end
        check(!deserializeSnapshot(withFirstChunk(msg, desc)).has_value(),
            "a chunk running past the end of the message is refused");
    }
    {
        auto msg = validMessage();
        SnapshotHeader header;
        std::memcpy(&header, msg.data.data(), sizeof header);
        header.chunkCount = 0x40000000u;   // a directory far larger than the message
        std::memcpy(msg.data.data(), &header, sizeof header);
        check(!deserializeSnapshot(msg).has_value(), "a chunk count larger than the message holds is refused");
    }
    {
        auto msg = validMessage();
        msg.data.resize(msg.data.size() - 1);
        check(!deserializeSnapshot(msg).has_value(), "a truncated message is refused");
    }
    {
        auto msg = validMessage();
        msg.data[0] ^= 0xffu;
        check(!deserializeSnapshot(msg).has_value(), "a message with the wrong magic is refused");
    }
    {
        TransportMessage msg;
        msg.data.resize(sizeof(SnapshotHeader) - 1);
        check(!deserializeSnapshot(msg).has_value(), "a message shorter than its header is refused");
    }

    return finish("snapshot-serialization");
}
