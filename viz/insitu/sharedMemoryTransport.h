// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Shared-memory transport for in-situ coupling on one machine (POSIX shm_open + mmap).
//
// Layout: [ShmControlBlock 256 B][mailbox to writer][mailbox to reader][snapshot buffer 0][buffer 1].
// The reader takes all sizes from the control block and checks them against the region size.
// Snapshots are latest-only and double-buffered; each buffer has a seqlock count (odd while
// written) so a reader slower than two snapshots discards torn copies. The writer never waits.
// JSON-RPC uses one-slot mailboxes each way: send() returns WouldBlock until the last is taken.
// The region is mode 0600; the writer unlinks it on close (a crashed writer's is reused).
//
// The default buffers hold one 255^3 float volume. Size them from the data for more:
//   SharedMemoryConfig{.name = "/sim", .bufferSize = serializedSnapshotBytes(first) + spare, .isWriter = true}
//

#pragma once

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <signal.h>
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
        // One-slot mailboxes: [0] to the writer, [1] to the reader; waiting while posted != taken.
        std::atomic<uint64_t> mailPosted[2];
        std::atomic<uint64_t> mailTaken[2];
        std::atomic<uint64_t> mailSize[2];
        uint8_t pad_[256 - 136];
    };
    static_assert(sizeof(ShmControlBlock) == 256);
    // Shared between processes: a lock inside an atomic would be one process's own.
    static_assert(std::atomic<uint32_t>::is_always_lock_free && std::atomic<uint64_t>::is_always_lock_free);

    struct SharedMemoryConfig
    {
        std::string name = "/vtss_default";       ///< POSIX shm name (starts with '/').
        size_t bufferSize = 64 * 1024 * 1024;     ///< Writer: bytes in each snapshot buffer (see serializedSnapshotBytes()).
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

        /// Writer: a snapshot (Binary) or JSON to the reader. Reader: JSON to the writer only.
        TransportStatus send(TransportMessage message) override
        {
            if (!isOpen_.load()) return fail("not open");
            if (message.kind == MessageKind::Json) {
                return post(config_.isWriter ? 1 : 0, message);
            }
            if (!config_.isWriter) return fail("the reader sends no snapshots");
            const uint64_t capacity = bufferCapacity_;
            if (message.size() > capacity) {
                return fail("snapshot of " + std::to_string(message.size()) + " bytes exceeds the buffer of " +
                            std::to_string(capacity) + ": raise SharedMemoryConfig::bufferSize");
            }
            // The other process can write the control block: an index from it is checked.
            const uint32_t active = control_->activeBuffer.load(std::memory_order_acquire);
            if (active > 1) return fail("active buffer " + std::to_string(active) + " out of range");
            const uint32_t target = 1 - active;
            auto& seq = control_->bufferSeq[target];
            const uint64_t s = seq.load(std::memory_order_relaxed);
            seq.store(s + 1, std::memory_order_relaxed);             // odd: being written
            std::atomic_thread_fence(std::memory_order_release);
            if (message.size() > 0) std::memcpy(buffer(target), message.data.data(), message.size());
            control_->bufferSize[target].store(message.size(), std::memory_order_relaxed);
            seq.store(s + 2, std::memory_order_release);             // even again: complete
            control_->activeBuffer.store(target, std::memory_order_release);
            control_->writerSeq.fetch_add(1, std::memory_order_acq_rel);
            spare_ = std::move(message.data);
            return TransportStatus::Ok;
        }

        [[nodiscard]] std::vector<uint8_t> reuseBuffer() override { return std::exchange(spare_, {}); }

        /// Writer: next JSON message from the reader. Reader: next JSON message, else the latest
        /// untaken snapshot. WouldBlock when there is nothing or the snapshot copy was torn.
        TransportStatus receive(TransportMessage& out) override
        {
            if (!isOpen_.load()) return TransportStatus::Disconnected;
            if (config_.isWriter) return take(0, out);
            if (const auto s = take(1, out); s != TransportStatus::WouldBlock) return s;

            const uint64_t latest = control_->writerSeq.load(std::memory_order_acquire);
            if (latest <= lastTaken_) return TransportStatus::WouldBlock;
            const uint32_t which = control_->activeBuffer.load(std::memory_order_acquire);
            if (which > 1) return fail("active buffer " + std::to_string(which) + " out of range");
            auto& seq = control_->bufferSeq[which];
            const uint64_t before = seq.load(std::memory_order_acquire);
            if (before & 1u) return TransportStatus::WouldBlock;   // being written now
            const uint64_t size = control_->bufferSize[which].load(std::memory_order_relaxed);
            if (size == 0 || size > bufferCapacity_) {
                return fail("snapshot size " + std::to_string(size) + " out of range");
            }
            out.kind = MessageKind::Binary;
            out.data.resize(static_cast<size_t>(size));
            // Seqlock read: a changed count after the copy means it was torn; discard it.
            std::memcpy(out.data.data(), buffer(which), static_cast<size_t>(size));
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq.load(std::memory_order_relaxed) != before) {
                tornReads_.fetch_add(1, std::memory_order_relaxed);
                out.data.clear();
                return TransportStatus::WouldBlock;
            }
            lastTaken_ = latest;
            control_->readerSeq.store(latest, std::memory_order_release);
            return TransportStatus::Ok;
        }

        [[nodiscard]] std::string lastError() const override
        {
            const std::lock_guard lock(errorMutex_);
            return error_;
        }
        [[nodiscard]] const SharedMemoryConfig& config() const { return config_; }
        /// Snapshot copies thrown away because the writer rewrote the buffer during them.
        [[nodiscard]] uint64_t tornReads() const { return tornReads_.load(std::memory_order_relaxed); }

    private:
        TransportStatus fail(std::string why)
        {
            const std::lock_guard lock(errorMutex_);
            error_ = std::move(why);
            return TransportStatus::Error;
        }

        // Offsets use the capacities checked at open, not the shared block's current ones.

        [[nodiscard]] uint8_t* mailbox(const int box) const
        {
            return static_cast<uint8_t*>(region_) + sizeof(ShmControlBlock) + static_cast<size_t>(box) * mailboxCapacity_;
        }

        [[nodiscard]] uint8_t* buffer(const uint32_t which) const
        {
            return static_cast<uint8_t*>(region_) + sizeof(ShmControlBlock) + 2 * mailboxCapacity_ + which * bufferCapacity_;
        }

        TransportStatus post(const int box, const TransportMessage& m)
        {
            const uint64_t capacity = mailboxCapacity_;
            if (m.size() > capacity) {
                return fail("JSON message of " + std::to_string(m.size()) + " bytes exceeds the mailbox of " +
                            std::to_string(capacity));
            }
            const uint64_t posted = control_->mailPosted[box].load(std::memory_order_relaxed);
            if (control_->mailTaken[box].load(std::memory_order_acquire) != posted) {
                return TransportStatus::WouldBlock;   // the last one has not been taken yet
            }
            if (m.size() > 0) std::memcpy(mailbox(box), m.data.data(), m.size());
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
            if (size > mailboxCapacity_) {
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
            // Exclusive: a second writer would clobber a live one's region. One left by a writer
            // that is gone is taken over.
            fd_ = ::shm_open(config_.name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
            if (fd_ < 0 && errno == EEXIST) {
                if (writerAlive()) return failOpen(config_.name + " belongs to a running writer");
                ::shm_unlink(config_.name.c_str());
                fd_ = ::shm_open(config_.name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
            }
            if (fd_ < 0) return failOpen("cannot create " + config_.name + ": " + std::strerror(errno));
            created_ = true;
            if (::ftruncate(fd_, static_cast<off_t>(regionSize_)) != 0) {
                return failOpen("cannot size " + config_.name + ": " + std::strerror(errno));
            }
            if (!map()) return false;
            bufferCapacity_ = config_.bufferSize;
            mailboxCapacity_ = config_.mailboxSize;
            control_ = new (region_) ShmControlBlock{};   // atomics are begun, not memset
            control_->bufferCapacity.store(config_.bufferSize, std::memory_order_relaxed);
            control_->mailboxCapacity.store(config_.mailboxSize, std::memory_order_relaxed);
            control_->writerPid.store(static_cast<uint32_t>(::getpid()), std::memory_order_relaxed);
            control_->version.store(kVtsmVersion, std::memory_order_relaxed);
            control_->magic.store(kVtsmMagic, std::memory_order_release);   // last: the region is ready
            isOpen_.store(true);
            return true;
        }

        /// Whether the region of this name was made by a process that still runs.
        [[nodiscard]] bool writerAlive() const
        {
            const int fd = ::shm_open(config_.name.c_str(), O_RDONLY, 0);
            if (fd < 0) return false;
            bool alive = false;
            struct stat st{};
            if (::fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= sizeof(ShmControlBlock)) {
                if (void* p = ::mmap(nullptr, sizeof(ShmControlBlock), PROT_READ, MAP_SHARED, fd, 0); p != MAP_FAILED) {
                    const auto* block = static_cast<const ShmControlBlock*>(p);
                    const uint32_t pid = block->writerPid.load(std::memory_order_relaxed);
                    alive = block->magic.load(std::memory_order_acquire) == kVtsmMagic && pid != 0 &&
                            (::kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM);
                    ::munmap(p, sizeof(ShmControlBlock));
                }
            }
            ::close(fd);
            return alive;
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
            // Compared by division: 2 * capacity from another process can wrap around 2^64.
            const uint64_t mail = control_->mailboxCapacity.load();
            const uint64_t cap = control_->bufferCapacity.load();
            const uint64_t room = regionSize_ - sizeof(ShmControlBlock);
            if (mail > room / 2 || cap > (room - 2 * mail) / 2) {
                return failOpen(config_.name + " is smaller than its control block says");
            }
            mailboxCapacity_ = static_cast<size_t>(mail);
            bufferCapacity_ = static_cast<size_t>(cap);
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
            {
                const std::lock_guard lock(errorMutex_);
                error_ = std::move(why);
            }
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
        size_t bufferCapacity_ = 0;    ///< As checked at open.
        size_t mailboxCapacity_ = 0;
        std::atomic<uint64_t> tornReads_{0};
        std::vector<uint8_t> spare_;   ///< The last snapshot's memory; the writer thread's own.
        mutable std::mutex errorMutex_;
        std::string error_;
    };

}  // namespace vis
