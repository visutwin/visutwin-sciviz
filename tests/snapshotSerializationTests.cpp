// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The in-situ snapshot wire format: a snapshot survives a round trip, and a message that
// lies about its layout is refused instead of read past its end.
//
// Offsets and lengths come from another process, so these tests forge messages whose
// `offset + length` wraps around 2^64 and must be refused.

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

    std::cout << "\nwhat the data measures\n";
    {
        InSituDataStore::Snapshot snap;
        auto vol = std::make_shared<Volume3D>();
        vol->resize({2, 2, 2});
        vol->quantity = "air temperature";
        vol->unit = "K";
        vol->axisNames = {"longitude", "", "height"};
        vol->axisUnits = {"deg", "deg", "km"};
        snap.volumes["t"] = vol;
        auto bare = std::make_shared<Volume3D>();
        bare->resize({2, 2, 2});
        snap.volumes["bare"] = bare;
        auto field = std::make_shared<VectorField3D>();
        field->domain = {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
        field->resize({2, 2, 2});
        field->quantity = "velocity";
        field->unit = "m/s";
        field->axisNames = {"east", "north", ""};
        field->axisUnits = {"km", "km", "hPa"};
        snap.fields["u"] = field;
        auto unit = std::make_shared<VectorField3D>();
        unit->domain = field->domain;
        unit->resize({2, 2, 2});
        unit->unit = "m/s";
        snap.fields["onlyUnit"] = unit;

        const auto msg = serializeSnapshot(snap);
        const auto back = deserializeSnapshot(msg);
        if (check(back.has_value() && back->volumes.count("t") && back->volumes.count("bare") && back->fields.count("u") &&
                      back->fields.count("onlyUnit"),
                "a snapshot of named and unnamed data decodes")) {
            check(back->volumes.at("t")->quantity == "air temperature" && back->volumes.at("t")->unit == "K",
                "a volume's quantity and unit arrive with it");
            check(back->volumes.at("t")->axisNames == vol->axisNames && back->volumes.at("t")->axisUnits == vol->axisUnits &&
                    back->volumes.at("bare")->axisNames[0].empty(), "and its axes' names and units");
            check(back->fields.at("u")->quantity == "velocity" && back->fields.at("u")->unit == "m/s", "and a vector field's");
            check(back->fields.at("u")->axisNames == field->axisNames && back->fields.at("u")->axisUnits == field->axisUnits &&
                    back->fields.at("onlyUnit")->axisUnits[0].empty(), "and a vector field's axes");
            check(back->fields.at("onlyUnit")->quantity.empty() && back->fields.at("onlyUnit")->unit == "m/s",
                "a unit alone arrives alone");
            check(back->volumes.at("bare")->quantity.empty() && back->volumes.at("bare")->unit.empty() &&
                      back->volumes.at("bare")->data.size() == 8,
                "data that says neither arrives with neither");
        }

        // Unnamed data is written as it always was: a volume's chunk ends at its samples.
        InSituDataStore::Snapshot plain;
        plain.volumes["v"] = bare;
        InSituDataStore::Snapshot named;
        auto same = std::make_shared<Volume3D>(*bare);
        same->quantity = "q";
        same->unit = "u";
        named.volumes["v"] = same;
        const auto plainMsg = serializeSnapshot(plain);
        const auto namedMsg = serializeSnapshot(named);
        // A section: its tag (1 byte) and length (4), then here two strings of one character,
        // each after its own length (4).
        constexpr size_t section = 1 + 4 + 2 * (4 + 1);
        check(namedMsg.data.size() == plainMsg.data.size() + section,
            "one section is all a named volume adds; an unnamed one's bytes are as before");

        // A chunk cut short inside the strings is refused, not read as far as it goes.
        ChunkDescriptor cut = firstChunk(namedMsg);
        cut.dataLength -= 1;
        check(!deserializeSnapshot(withFirstChunk(namedMsg, cut)).has_value(), "a chunk that ends inside its unit is refused");
        // One that ends at its samples is whole: what a sender that knows nothing of them sends.
        ChunkDescriptor old = firstChunk(namedMsg);
        old.dataLength -= section;
        const auto asOld = deserializeSnapshot(withFirstChunk(namedMsg, old));
        check(asOld.has_value() && asOld->volumes.count("v") && asOld->volumes.at("v")->quantity.empty() &&
                  asOld->volumes.at("v")->data.size() == 8,
            "one that ends at its samples decodes, with no quantity: an older sender's");
        // A section under a tag this receiver does not know is passed by, the rest still read.
        TransportMessage unknown = namedMsg;
        const ChunkDescriptor whole = firstChunk(namedMsg);
        unknown.data[whole.dataOffset + whole.dataLength - section] = 200;
        const auto passed = deserializeSnapshot(unknown);
        check(passed.has_value() && passed->volumes.count("v") && passed->volumes.at("v")->quantity.empty() &&
                  passed->volumes.at("v")->data.size() == 8,
            "a section of a kind not known is passed by: the volume arrives without what it said");
    }

    std::cout << "\nmissing samples\n";
    {
        InSituDataStore::Snapshot snap;
        auto gappy = std::make_shared<Volume3D>();
        gappy->resize({3, 3, 2});   // 18 samples: more than two bytes of mask, the last one partly used
        for (size_t i = 0; i < gappy->data.size(); ++i) gappy->data[i] = static_cast<float>(i);
        gappy->data[0] = -999.0f;
        gappy->data[9] = -999.0f;
        gappy->data[17] = -999.0f;
        const size_t marked = gappy->markMissing(-999.0f);
        gappy->quantity = "depth";
        gappy->unit = "m";
        snap.volumes["gappy"] = gappy;
        auto whole = std::make_shared<Volume3D>();
        whole->resize({2, 2, 2});
        snap.volumes["whole"] = whole;

        const auto msg = serializeSnapshot(snap);
        const auto back = deserializeSnapshot(msg);
        if (check(marked == 3 && back.has_value() && back->volumes.count("gappy") && back->volumes.count("whole"),
                "a snapshot of a volume with gaps decodes")) {
            const Volume3D& v = *back->volumes.at("gappy");
            bool same = v.missing.size() == 18;
            for (size_t i = 0; same && i < 18; ++i) same = (v.missing[i] != 0) == (i == 0 || i == 9 || i == 17);
            check(same, "its missing samples arrive missing, and no others");
            const auto [lo, hi] = v.valueRange();
            check(lo == 1.0f && hi == 16.0f, "so its value range leaves them out, as the sender's does");
            check(v.quantity == "depth" && v.unit == "m", "beside its quantity and unit: two sections in one chunk");
            check(!back->volumes.at("whole")->hasMissing(), "a volume with no gaps arrives with no mask");
        }

        // A mask for another number of samples is refused.
        auto wrong = std::make_shared<Volume3D>(*gappy);
        InSituDataStore::Snapshot one;
        one.volumes["g"] = wrong;
        auto bytes = serializeSnapshot(one);
        const ChunkDescriptor desc = firstChunk(bytes);
        // The missing section is the chunk's last: tag, length, the count (18), then 3 bytes of bits.
        const size_t countAt = desc.dataOffset + desc.dataLength - 3 - sizeof(uint32_t);
        uint32_t count = 0;
        std::memcpy(&count, bytes.data.data() + countAt, sizeof count);
        const uint32_t lie = 17;
        std::memcpy(bytes.data.data() + countAt, &lie, sizeof lie);
        check(count == 18 && !deserializeSnapshot(bytes).has_value(), "a mask that covers another number of samples is refused");

        // A mask that does not fit its volume's samples is not sent at all.
        auto broken = std::make_shared<Volume3D>(*whole);
        broken->missing = {1, 0, 1};
        InSituDataStore::Snapshot odd;
        odd.volumes["b"] = broken;
        InSituDataStore::Snapshot even;
        even.volumes["b"] = whole;
        check(serializeSnapshot(odd).data.size() == serializeSnapshot(even).data.size(),
            "a mask that does not fit the samples is not sent");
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

    std::cout << "\ncounts and chunk bounds from a hostile sender\n";
    {
        // Every element count is checked against the bytes left before anything is sized by it
        // (0xffffffff floats would be 16 GB; as many sensors, far more).
        auto forged = [](const InSituDataStore::Snapshot& snap, const size_t countOffsetAfterName) {
            auto msg = serializeSnapshot(snap);
            const auto desc = firstChunk(msg);
            const uint32_t huge = 0xffffffffu;
            std::memcpy(msg.data.data() + desc.dataOffset + 4 + desc.nameLength + countOffsetAfterName, &huge, 4);
            return msg;
        };
        InSituDataStore::Snapshot snap;
        auto vol = std::make_shared<Volume3D>();
        vol->resize({2, 2, 2});
        snap.volumes["v"] = vol;
        // Past the name: dims, spacing, box (36) and its origin in doubles (24).
        check(!deserializeSnapshot(forged(snap, 72)).has_value(), "a volume claiming 2^32-1 samples is refused, unallocated");

        snap = {};
        auto field = std::make_shared<VectorField3D>();
        field->resize({2, 2, 2});
        snap.fields["f"] = field;
        check(!deserializeSnapshot(forged(snap, 60)).has_value(), "a vector field claiming 2^32-1 values is refused");

        snap = {};
        auto sensors = std::make_shared<SensorDataSet>();
        sensors->sensors.resize(1);
        sensors->sensors[0].id = "s0";
        sensors->sensors[0].timeSeries.samples.resize(2);
        snap.sensors["s"] = sensors;
        check(deserializeSnapshot(serializeSnapshot(snap)).has_value(), "sensors survive a round trip");
        check(!deserializeSnapshot(forged(snap, 0)).has_value(), "a sensor count of 2^32-1 is refused");
        // Past the count: id (4 + 2), label (4), unit (4), type and padding (4), position (12).
        check(!deserializeSnapshot(forged(snap, 4 + 6 + 4 + 4 + 4 + 12)).has_value(), "and so is a sample count of 2^32-1");

        snap = {};
        auto mesh = std::make_shared<SimMesh>();
        mesh->positions = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        mesh->indices = {0, 1, 2};
        snap.meshes["m"] = mesh;
        check(deserializeSnapshot(serializeSnapshot(snap)).has_value(), "a mesh survives a round trip");
        check(!deserializeSnapshot(forged(snap, 0)).has_value(), "a mesh claiming 2^32-1 vertices is refused");
        check(!deserializeSnapshot(forged(snap, 4)).has_value(), "or 2^32-1 indices");

        snap = {};
        auto notes = std::make_shared<AnnotationSet>();
        notes->annotations.push_back({"a0", "text", 0.5f, 1.0});
        snap.annotations["a"] = notes;
        check(deserializeSnapshot(serializeSnapshot(snap)).has_value(), "annotations survive a round trip");
        check(!deserializeSnapshot(forged(snap, 0)).has_value(), "an annotation count of 2^32-1 is refused");
    }
    {
        // A chunk is read within its own length, not the message's: here its last sample lies
        // past the chunk's end (but inside the message, where the next chunk would be).
        const auto msg = validMessage();
        auto desc = firstChunk(msg);
        desc.dataLength -= sizeof(float);
        check(!deserializeSnapshot(withFirstChunk(msg, desc)).has_value(),
            "a chunk whose samples run past its own end is refused");
    }
    {
        // Two chunks, the first cut short: it may not borrow the second one's bytes.
        InSituDataStore::Snapshot snap;
        auto mesh = std::make_shared<SimMesh>();
        mesh->positions = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        mesh->indices = {0, 1, 2};
        snap.meshes["m"] = mesh;
        auto notes = std::make_shared<AnnotationSet>();
        notes->annotations.push_back({"a0", "text", 0.5f, 1.0});
        snap.annotations["a"] = notes;
        auto msg = serializeSnapshot(snap);
        check(deserializeSnapshot(msg).has_value(), "a two-chunk message decodes");
        auto desc = firstChunk(msg);
        desc.dataLength -= 8;
        check(!deserializeSnapshot(withFirstChunk(msg, desc)).has_value(),
            "a chunk shortened in the directory does not read on into the next one");
    }

    std::cout << "\nreused memory\n";
    {
        InSituDataStore::Snapshot snap;
        snap.step = 3;
        auto vol = std::make_shared<Volume3D>();
        vol->resize({8, 8, 8});
        for (size_t i = 0; i < vol->data.size(); ++i) vol->data[i] = static_cast<float>(i);
        snap.volumes["v"] = vol;
        auto mesh = std::make_shared<SimMesh>();
        mesh->positions = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        mesh->indices = {0, 1, 2};
        snap.meshes["m"] = mesh;
        const auto fresh = serializeSnapshot(snap);
        std::vector<uint8_t> used(2 * fresh.size(), 0xff);
        const auto* memory = used.data();
        const auto again = serializeSnapshot(snap, std::move(used));
        check(again.data == fresh.data, "a used buffer gives the same bytes as a new one");
        check(again.data.data() == memory, "in the same memory");
        check(serializeSnapshot(snap, std::vector<uint8_t>(10, 0xff)).data == fresh.data, "a buffer that is too small grows");
        check(serializedSnapshotBytes(snap) == fresh.size(), "the size is known beforehand");

        auto pool = std::make_shared<SnapshotMemory>();
        auto first = deserializeSnapshot(fresh, pool);
        auto held = first->volumes["v"];
        const auto* samples = held->data.data();
        first.reset();
        vol->data[0] = -1.0f;
        const auto changed = serializeSnapshot(snap);
        auto second = deserializeSnapshot(changed, pool);
        check(second->volumes["v"]->data.data() != samples && held->data[0] == 0.0f, "a received volume that is held is left alone");
        held.reset();
        auto third = deserializeSnapshot(changed, pool);
        check(third->volumes["v"]->data.data() == samples && third->volumes["v"]->data == vol->data,
            "once nobody holds it, the next one takes its memory");
        pool.reset();
        second.reset();
        check(third->volumes["v"]->data == vol->data, "a volume outlives the memory it came from");
    }

    std::cout << "\nchunks that lie about their contents\n";
    {
        const auto msg = validMessage();
        const auto desc = firstChunk(msg);
        check(desc.reserved[0] == 0 && desc.reserved[1] == 0 && desc.reserved[2] == 0,
            "a descriptor's reserved bytes are sent as zero");
        // The dims follow the chunk's name: 2 x 3 x 4 said to be 2 x 3 x 5 over the same 24 samples.
        auto forged = msg;
        const int32_t five = 5;
        std::memcpy(forged.data.data() + desc.dataOffset + 4 + desc.nameLength + 2 * sizeof(int32_t), &five, sizeof five);
        check(!deserializeSnapshot(forged).has_value(), "dims that do not multiply to the sample count are refused");
        const int32_t minus = -4;
        std::memcpy(forged.data.data() + desc.dataOffset + 4 + desc.nameLength + 2 * sizeof(int32_t), &minus, sizeof minus);
        check(!deserializeSnapshot(forged).has_value(), "and so is a negative one");
    }
    {
        InSituDataStore::Snapshot snap;
        auto mesh = std::make_shared<SimMesh>();
        mesh->positions = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        mesh->indices = {0, 1, 2};
        snap.meshes["m"] = mesh;
        check(deserializeSnapshot(serializeSnapshot(snap)).has_value(), "a triangle decodes");
        mesh->indices = {0, 1, 3};
        check(!deserializeSnapshot(serializeSnapshot(snap)).has_value(), "an index past the last vertex is refused");
    }
    {
        InSituDataStore::Snapshot snap;
        auto sensors = std::make_shared<SensorDataSet>();
        sensors->sensors.emplace_back();
        sensors->sensors.back().id = "T-01";
        sensors->sensors.back().type = static_cast<SensorType>(7);
        snap.sensors["s"] = sensors;
        check(!deserializeSnapshot(serializeSnapshot(snap)).has_value(), "a sensor of no known type is refused");
        sensors->sensors.back().type = SensorType::Vector;
        check(deserializeSnapshot(serializeSnapshot(snap)).has_value(), "and one of a known type decodes");
    }

    std::cout << "\nthe steering revision and the size\n";
    {
        InSituDataStore::Snapshot snap;
        check(serializedSnapshotBytes(snap) == serializeSnapshot(snap).size(), "the size of an empty snapshot is known beforehand");
        snap.steeringRevision = 0xfffffffe;
        const auto back = deserializeSnapshot(serializeSnapshot(snap));
        check(back && back->steeringRevision == 0xfffffffe, "the steering revision survives a round trip");

        auto plain = std::make_shared<Volume3D>();
        plain->resize({3, 4, 5});
        auto masked = std::make_shared<Volume3D>(*plain);
        masked->quantity = "salinity";
        masked->unit = "g/kg";
        masked->axisNames[1] = "depth";
        masked->missing.assign(masked->data.size(), 0);
        masked->missing[7] = 1;
        snap.volumes = {{"plain", plain}, {"masked", masked}, {"none", nullptr}};
        auto field = std::make_shared<VectorField3D>();
        field->resize({2, 3, 7});
        field->unit = "m/s";
        field->axisUnits[0] = "km";
        snap.fields["wind"] = field;
        auto mesh = std::make_shared<SimMesh>();
        mesh->positions = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        mesh->normals = mesh->positions;
        mesh->indices = {0, 1, 2};
        snap.meshes["m"] = mesh;
        auto sensors = std::make_shared<SensorDataSet>();
        sensors->sensors.emplace_back();
        sensors->sensors.back().id = "T-01";
        snap.sensors["s"] = sensors;
        auto notes = std::make_shared<AnnotationSet>();
        notes->annotations.push_back({"a0", "text", 0.5f, 1.0});
        snap.annotations["a"] = notes;
        check(serializedSnapshotBytes(snap) == serializeSnapshot(snap).size(),
            "and so is one with every kind of channel, a mask, units and axis names");
    }

    return finish("snapshot-serialization");
}
