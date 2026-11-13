// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Shared-memory transport for in-situ coupling on one machine (POSIX shm_open + mmap).
//
// One writer (the simulation) and one reader (the visualization) share a named region:
//   [ShmControlBlock    : 256 bytes]       atomics both sides coordinate through
//   [mailbox to writer  : mailboxCapacity] JSON-RPC text, visualization to simulation
//   [mailbox to reader  : mailboxCapacity] JSON-RPC text, simulation to visualization
//   [buffer 0           : bufferCapacity]  snapshots, double-buffered
//   [buffer 1           : bufferCapacity]
// The reader takes every size from the control block, not from its own configuration, and
// checks the region is as large as they say.
//
// Snapshots (latest only): the writer fills the buffer the reader was not last pointed at, then
// points it there. A reader slower than two snapshots could still be copying a buffer the writer
// is filling again, so each buffer has a sequence count, odd while it is being written: the
// reader notes it before copying and checks it after; a change means the copy may be torn, and
// it is thrown away and tried again on the next receive (a seqlock). The writer never waits.
//
// JSON-RPC (both ways): each direction is a one-slot mailbox. A sender may write only once the
// previous message has been taken (else send() returns WouldBlock), and the receiver takes a
// message only once it is complete, so neither side ever reads a half-written one.
//
// The region is created readable and writable by its owner only (mode 0600). The writer removes
// the name when it closes; a writer that crashed leaves it, and the next writer reuses it.
//

#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "transport.h"

namespace vis
{
    constexpr uint32_t kVtsmMagic = 0x6d737476;   ///< "vtsm"
    constexpr uint32_t kVtsmVersion = 2;

    /// At offset 0 of the region. Every field is an atomic: two processes write it.
    struct ShmControlBlock
    {
        std::atomic<uint32_t> magic;
        std::atomic<uint32_t> version;
        std::atomic<uint64_t> bufferCapacity;    ///< Bytes in each snapshot buffer.
        std::atomic<uint64_t> mailboxCapacity;   ///< Bytes in each mailbox.
        std::atomic<uint64_t> writerSeq;         ///< Snapshots published.
        std::atomic<uint64_t> readerSeq;         ///< The last one the reader took.
        std::atomic<uint32_t> activeBuffer;      ///< The buffer holding the latest snapshot.
        std::atomic<uint32_t> writerPid;
        std::atomic<uint64_t> bufferSeq[2];      ///< Odd while the buffer is being written.
        std::atomic<uint64_t> bufferSize[2];     ///< Bytes of the snapshot in each buffer.
        std::atomic<uint32_t> readerPid;
        std::atomic<uint32_t> reserved0;
        // One-slot mailboxes: [0] to the writer, [1] to the reader. A message is waiting while
        // posted != taken.
        std::atomic<uint64_t> mailPosted[2];
        std::atomic<uint64_t> mailTaken[2];
        std::atomic<uint64_t> mailSize[2];
        uint8_t pad_[256 - 136];
    };
    static_assert(sizeof(ShmControlBlock) == 256);

    struct SharedMemoryConfig
    {
        std::string name = "/vtss_default";       ///< POSIX shm name (starts with '/').
        size_t bufferSize = 64 * 1024 * 1024;     ///< Writer: bytes in each snapshot buffer.
        size_t mailboxSize = 64 * 1024;           ///< Writer: bytes in each JSON mailbox.
        bool isWriter = false;                    ///< Writer (simulation, creates) or reader (attaches).
    };

    class SharedMemoryTransport final : public Transport
    {
    public:
        explicit SharedMemoryTransport(SharedMemoryConfig config) : config_(std::move(config)) {}
        ~SharedMemoryTransport() override { close(); }

        bool open() override
        {
            if (isOpen_.load()) return true;
            return config_.isWriter ? create() : attach();
        }

        void close() override
        {
            if (region_) {
                ::munmap(region_, regionSize_);
                region_ = nullptr;
            }
            if (fd_ >= 0) {
                ::close(fd_);
                fd_ = -1;
            }
            if (config_.isWriter && created_) {
                ::shm_unlink(config_.name.c_str());
                created_ = false;
            }
            control_ = nullptr;
            isOpen_.store(false);
        }

        [[nodiscard]] bool isOpen() const override { return isOpen_.load(); }

        /// Writer: a snapshot into the buffers (Binary), or a JSON message to the reader. Reader:
        /// a JSON message to the writer (it sends no snapshots).
        TransportStatus send(TransportMessage message) override
        {
            if (!isOpen_.load()) return fail("not open");
            if (message.kind == MessageKind::Json) {
                return post(config_.isWriter ? 1 : 0, message);
            }
            if (!config_.isWriter) return fail("the reader sends no snapshots");
            const uint64_t capacity = control_->bufferCapacity.load(std::memory_order_relaxed);
            if (message.size() > capacity) {
                return fail("snapshot of " + std::to_string(message.size()) + " bytes exceeds the buffer of " +
                            std::to_string(capacity));
            }
            const uint32_t target = 1 - control_->activeBuffer.load(std::memory_order_acquire);
            auto& seq = control_->bufferSeq[target];
            const uint64_t s = seq.load(std::memory_order_relaxed);
            seq.store(s + 1, std::memory_order_relaxed);             // odd: being written
            std::atomic_thread_fence(std::memory_order_release);
            std::memcpy(buffer(target), message.data.data(), message.size());
            control_->bufferSize[target].store(message.size(), std::memory_order_relaxed);
            seq.store(s + 2, std::memory_order_release);             // even again: complete
            control_->activeBuffer.store(target, std::memory_order_release);
            control_->writerSeq.fetch_add(1, std::memory_order_acq_rel);
            return TransportStatus::Ok;
        }

        /// Writer: the next JSON message from the reader. Reader: the next JSON message from the
        /// writer, else the latest snapshot not yet taken. WouldBlock when there is nothing (or
        /// when the snapshot was being rewritten as it was copied: the next call tries again).
        TransportStatus receive(TransportMessage& out) override
        {
            if (!isOpen_.load()) return TransportStatus::Disconnected;
            if (config_.isWriter) return take(0, out);
            if (const auto s = take(1, out); s != TransportStatus::WouldBlock) return s;

            const uint64_t latest = control_->writerSeq.load(std::memory_order_acquire);
            if (latest <= lastTaken_) return TransportStatus::WouldBlock;
            const uint32_t which = control_->activeBuffer.load(std::memory_order_acquire);
            auto& seq = control_->bufferSeq[which];
            const uint64_t before = seq.load(std::memory_order_acquire);
            if (before & 1u) return TransportStatus::WouldBlock;   // being written now
            const uint64_t size = control_->bufferSize[which].load(std::memory_order_relaxed);
            if (size == 0 || size > control_->bufferCapacity.load(std::memory_order_relaxed)) {
                return fail("snapshot size " + std::to_string(size) + " out of range");
            }
            out.kind = MessageKind::Binary;
            out.data.resize(static_cast<size_t>(size));
            // A seqlock read: the writer may overwrite this buffer while it is copied; the counts
            // before and after tell, and a torn copy is discarded.
            std::memcpy(out.data.data(), buffer(which), static_cast<size_t>(size));
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq.load(std::memory_order_relaxed) != before) {
                ++tornReads_;
                out.data.clear();
                return TransportStatus::WouldBlock;
            }
            lastTaken_ = latest;
            control_->readerSeq.store(latest, std::memory_order_release);
            return TransportStatus::Ok;
        }

        [[nodiscard]] std::string lastError() const override { return error_; }
        [[nodiscard]] const SharedMemoryConfig& config() const { return config_; }
        /// Snapshot copies thrown away because the writer rewrote the buffer during them.
        [[nodiscard]] uint64_t tornReads() const { return tornReads_; }

    private:
        TransportStatus fail(std::string why)
        {
            error_ = std::move(why);
            return TransportStatus::Error;
        }

        [[nodiscard]] uint8_t* mailbox(const int box) const
        {
            return static_cast<uint8_t*>(region_) + sizeof(ShmControlBlock) +
                   static_cast<size_t>(box) * static_cast<size_t>(control_->mailboxCapacity.load(std::memory_order_relaxed));
        }

        [[nodiscard]] uint8_t* buffer(const uint32_t which) const
        {
            const auto mail = static_cast<size_t>(control_->mailboxCapacity.load(std::memory_order_relaxed));
            const auto cap = static_cast<size_t>(control_->bufferCapacity.load(std::memory_order_relaxed));
            return static_cast<uint8_t*>(region_) + sizeof(ShmControlBlock) + 2 * mail + which * cap;
        }

        TransportStatus post(const int box, const TransportMessage& m)
        {
            const uint64_t capacity = control_->mailboxCapacity.load(std::memory_order_relaxed);
            if (m.size() > capacity) {
                return fail("JSON message of " + std::to_string(m.size()) + " bytes exceeds the mailbox of " +
                            std::to_string(capacity));
            }
            const uint64_t posted = control_->mailPosted[box].load(std::memory_order_relaxed);
            if (control_->mailTaken[box].load(std::memory_order_acquire) != posted) {
                return TransportStatus::WouldBlock;   // the last one has not been taken yet
            }
            std::memcpy(mailbox(box), m.data.data(), m.size());
            control_->mailSize[box].store(m.size(), std::memory_order_relaxed);
            control_->mailPosted[box].store(posted + 1, std::memory_order_release);
            return TransportStatus::Ok;
        }

        TransportStatus take(const int box, TransportMessage& out)
        {
            const uint64_t posted = control_->mailPosted[box].load(std::memory_order_acquire);
            if (control_->mailTaken[box].load(std::memory_order_relaxed) == posted) {
                return TransportStatus::WouldBlock;
            }
            const uint64_t size = control_->mailSize[box].load(std::memory_order_relaxed);
            if (size > control_->mailboxCapacity.load(std::memory_order_relaxed)) {
                control_->mailTaken[box].store(posted, std::memory_order_release);
                return fail("mailbox message size out of range");
            }
            out.kind = MessageKind::Json;
            out.data.assign(mailbox(box), mailbox(box) + size);
            control_->mailTaken[box].store(posted, std::memory_order_release);
            return TransportStatus::Ok;
        }

        bool create()
        {
            regionSize_ = sizeof(ShmControlBlock) + 2 * config_.mailboxSize + 2 * config_.bufferSize;
            fd_ = ::shm_open(config_.name.c_str(), O_CREAT | O_RDWR, 0600);
            if (fd_ < 0) return failOpen("cannot create " + config_.name + ": " + std::strerror(errno));
            created_ = true;
            if (::ftruncate(fd_, static_cast<off_t>(regionSize_)) != 0) {
                return failOpen("cannot size " + config_.name + ": " + std::strerror(errno));
            }
            if (!map()) return false;
            std::memset(region_, 0, sizeof(ShmControlBlock));
            control_->bufferCapacity.store(config_.bufferSize, std::memory_order_relaxed);
            control_->mailboxCapacity.store(config_.mailboxSize, std::memory_order_relaxed);
            control_->writerPid.store(static_cast<uint32_t>(::getpid()), std::memory_order_relaxed);
            control_->version.store(kVtsmVersion, std::memory_order_relaxed);
            control_->magic.store(kVtsmMagic, std::memory_order_release);   // last: the region is ready
            isOpen_.store(true);
            return true;
        }

        bool attach()
        {
            fd_ = ::shm_open(config_.name.c_str(), O_RDWR, 0);
            if (fd_ < 0) return failOpen("no shared region " + config_.name + ": " + std::strerror(errno));
            struct stat st{};
            if (::fstat(fd_, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(ShmControlBlock)) {
                return failOpen(config_.name + " is too small to be a vtsm region");
            }
            regionSize_ = static_cast<size_t>(st.st_size);
            if (!map()) return false;
            if (control_->magic.load(std::memory_order_acquire) != kVtsmMagic) {
                return failOpen(config_.name + " is not a vtsm region (or its writer is still setting it up)");
            }
            if (const uint32_t v = control_->version.load(std::memory_order_relaxed); v != kVtsmVersion) {
                return failOpen(config_.name + " is vtsm version " + std::to_string(v) + ", this side " +
                                std::to_string(kVtsmVersion));
            }
            const uint64_t need = sizeof(ShmControlBlock) + 2 * control_->mailboxCapacity.load() +
                                  2 * control_->bufferCapacity.load();
            if (need > regionSize_) {
                return failOpen(config_.name + " is smaller than its control block says");
            }
            control_->readerPid.store(static_cast<uint32_t>(::getpid()), std::memory_order_release);
            lastTaken_ = control_->readerSeq.load(std::memory_order_acquire);
            isOpen_.store(true);
            return true;
        }

        bool map()
        {
            void* p = ::mmap(nullptr, regionSize_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
            if (p == MAP_FAILED) return failOpen("cannot map " + config_.name + ": " + std::strerror(errno));
            region_ = p;
            control_ = static_cast<ShmControlBlock*>(region_);
            return true;
        }

        bool failOpen(std::string why)
        {
            error_ = std::move(why);
            close();
            return false;
        }

        SharedMemoryConfig config_;
        int fd_ = -1;
        void* region_ = nullptr;
        size_t regionSize_ = 0;
        ShmControlBlock* control_ = nullptr;
        bool created_ = false;
        std::atomic<bool> isOpen_{false};
        uint64_t lastTaken_ = 0;
        uint64_t tornReads_ = 0;
        std::string error_;
    };

}  // namespace vis
