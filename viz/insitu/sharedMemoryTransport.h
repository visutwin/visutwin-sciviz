//
// Shared-memory transport for inter-process in-situ coupling on the same machine.
//
// Uses POSIX shm_open() + mmap() to create a double-buffered shared memory
// region.  One writer process and one reader process communicate through
// atomic flags in a 128-byte control block at the start of the region.
//
// Shared memory layout:
//   [ShmControlBlock : 128 bytes]  — atomics for coordination
//   [Buffer A        : bufferSize] — snapshot data (writable by sim)
//   [Buffer B        : bufferSize] — snapshot data (writable by sim)
//
// Double-buffer protocol:
//   1. Writer writes to the INACTIVE buffer (opposite of activeBuffer).
//   2. Writer atomically flips activeBuffer and increments writerSeq.
//   3. Reader checks writerSeq > lastReaderSeq, reads from active buffer.
//   4. No mutex needed — one writer, one reader, atomics prevent overlap.
//
// Usage (writer / simulation side):
//   SharedMemoryTransport writer({.name = "/vtss_sim", .isWriter = true});
//   writer.open();
//   writer.send(msg);  // writes to inactive buffer, flips
//
// Usage (reader / visualization side):
//   SharedMemoryTransport reader({.name = "/vtss_sim", .isWriter = false});
//   reader.open();
//   TransportMessage msg;
//   if (reader.receive(msg) == TransportStatus::Ok) { /* process */ }
//

#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>

// POSIX shared memory
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "transport.h"

namespace vis
{
    // ── Shared memory control block ──────────────────────────────────

    /// Control block at offset 0 of the shared memory region.
    /// All fields are atomics for safe cross-process access.
    /// Padded to 128 bytes to avoid false sharing and ensure alignment.
    struct ShmControlBlock
    {
        std::atomic<uint32_t> magic;         ///< 'vtsm' = 0x6d737476 — validates region
        std::atomic<uint32_t> version;       ///< Protocol version (1)
        std::atomic<uint64_t> writerSeq;     ///< Incremented after each write
        std::atomic<uint64_t> readerSeq;     ///< Updated by reader after each read
        std::atomic<uint32_t> activeBuffer;  ///< 0 or 1: which buffer writer last wrote to
        std::atomic<uint32_t> messageSize;   ///< Byte size of message in active buffer
        std::atomic<uint32_t> bufferCapacity;///< Capacity of each buffer
        std::atomic<uint32_t> writerPid;     ///< Writer PID (for stale detection)
        std::atomic<uint32_t> readerPid;     ///< Reader PID
        // Control channel (viz → sim back-channel)
        std::atomic<uint32_t> controlFlag;   ///< Non-zero = pending control message
        std::atomic<uint32_t> controlType;   ///< TransportControlType value
        uint8_t pad_[128 - 56];              ///< Pad to 128 bytes
    };
    static_assert(sizeof(ShmControlBlock) == 128);

    /// Magic bytes for shared memory control block.
    constexpr uint32_t kVtsmMagic   = 0x6d737476;  // "vtsm"
    constexpr uint32_t kVtsmVersion = 1;

    // ── Configuration ────────────────────────────────────────────────

    /// Configuration for SharedMemoryTransport.
    struct SharedMemoryConfig
    {
        std::string name = "/vtss_default";           ///< POSIX shm name (must start with '/').
        size_t bufferSize = 64 * 1024 * 1024;         ///< Per-buffer capacity in bytes (64 MB).
        bool isWriter = false;                         ///< true = writer (creates), false = reader (opens).
    };

    // ── SharedMemoryTransport ────────────────────────────────────────

    /// POSIX shared-memory transport with double-buffered atomic swap.
    ///
    /// The writer and reader never access the same buffer simultaneously:
    /// the writer writes to the inactive buffer, then atomically flips the
    /// activeBuffer flag.  If the reader is slow, the writer overwrites
    /// the previous inactive buffer (LatestOnly semantics).
    class SharedMemoryTransport final : public Transport
    {
    public:
        explicit SharedMemoryTransport(SharedMemoryConfig config)
            : config_(std::move(config))
        {
        }

        ~SharedMemoryTransport() override
        {
            close();
        }

        /// Open the shared memory region.
        /// Writer: creates + initializes.  Reader: opens existing.
        bool open() override
        {
            if (isOpen_) return true;

            regionSize_ = sizeof(ShmControlBlock) + 2 * config_.bufferSize;

            if (config_.isWriter) {
                // Create shared memory region
                fd_ = ::shm_open(config_.name.c_str(), O_CREAT | O_RDWR, 0666);
                if (fd_ < 0) return false;

                if (::ftruncate(fd_, static_cast<off_t>(regionSize_)) != 0) {
                    ::close(fd_); fd_ = -1;
                    return false;
                }

                mappedRegion_ = ::mmap(nullptr, regionSize_,
                                       PROT_READ | PROT_WRITE,
                                       MAP_SHARED, fd_, 0);
                if (mappedRegion_ == MAP_FAILED) {
                    ::close(fd_); fd_ = -1;
                    mappedRegion_ = nullptr;
                    return false;
                }

                // Initialize control block
                control_ = reinterpret_cast<ShmControlBlock*>(mappedRegion_);
                std::memset(control_, 0, sizeof(ShmControlBlock));
                control_->magic.store(kVtsmMagic, std::memory_order_relaxed);
                control_->version.store(kVtsmVersion, std::memory_order_relaxed);
                control_->writerSeq.store(0, std::memory_order_relaxed);
                control_->readerSeq.store(0, std::memory_order_relaxed);
                control_->activeBuffer.store(0, std::memory_order_relaxed);
                control_->messageSize.store(0, std::memory_order_relaxed);
                control_->bufferCapacity.store(
                    static_cast<uint32_t>(config_.bufferSize), std::memory_order_relaxed);
                control_->writerPid.store(
                    static_cast<uint32_t>(::getpid()), std::memory_order_release);
            } else {
                // Open existing shared memory region
                fd_ = ::shm_open(config_.name.c_str(), O_RDWR, 0);
                if (fd_ < 0) return false;

                // Determine region size from file
                struct stat st{};
                if (::fstat(fd_, &st) != 0) {
                    ::close(fd_); fd_ = -1;
                    return false;
                }
                regionSize_ = static_cast<size_t>(st.st_size);

                mappedRegion_ = ::mmap(nullptr, regionSize_,
                                       PROT_READ | PROT_WRITE,
                                       MAP_SHARED, fd_, 0);
                if (mappedRegion_ == MAP_FAILED) {
                    ::close(fd_); fd_ = -1;
                    mappedRegion_ = nullptr;
                    return false;
                }

                control_ = reinterpret_cast<ShmControlBlock*>(mappedRegion_);

                // Validate control block
                if (control_->magic.load(std::memory_order_acquire) != kVtsmMagic) {
                    close();
                    return false;
                }
                if (control_->version.load(std::memory_order_acquire) != kVtsmVersion) {
                    close();
                    return false;
                }

                control_->readerPid.store(
                    static_cast<uint32_t>(::getpid()), std::memory_order_release);

                // Initialize local tracking
                lastReaderSeq_ = control_->readerSeq.load(std::memory_order_acquire);
            }

            auto* base = static_cast<uint8_t*>(mappedRegion_);
            bufferA_ = base + sizeof(ShmControlBlock);
            bufferB_ = bufferA_ + config_.bufferSize;
            isOpen_ = true;
            return true;
        }

        /// Close and unmap the shared memory region.
        /// Writer also unlinks (removes) the named region.
        void close() override
        {
            if (mappedRegion_ && mappedRegion_ != MAP_FAILED) {
                ::munmap(mappedRegion_, regionSize_);
                mappedRegion_ = nullptr;
            }
            if (fd_ >= 0) {
                ::close(fd_);
                fd_ = -1;
            }
            if (config_.isWriter) {
                ::shm_unlink(config_.name.c_str());
            }
            control_ = nullptr;
            bufferA_ = nullptr;
            bufferB_ = nullptr;
            isOpen_ = false;
        }

        [[nodiscard]] bool isOpen() const override { return isOpen_; }

        /// Send a message by writing to the inactive buffer and flipping.
        ///
        /// Writer-only.  Returns Error if message exceeds buffer capacity.
        TransportStatus send(TransportMessage message) override
        {
            if (!isOpen_ || !control_) return TransportStatus::Error;

            if (message.size() > config_.bufferSize) {
                return TransportStatus::Error;  // Message too large
            }

            // Write to the inactive buffer
            const uint32_t active = control_->activeBuffer.load(std::memory_order_acquire);
            const uint32_t inactiveIdx = 1 - active;
            uint8_t* inactiveBuf = (inactiveIdx == 0) ? bufferA_ : bufferB_;

            std::memcpy(inactiveBuf, message.data.data(), message.size());

            // Publish: update size, flip active, increment sequence
            control_->messageSize.store(
                static_cast<uint32_t>(message.size()), std::memory_order_relaxed);
            control_->activeBuffer.store(inactiveIdx, std::memory_order_release);
            control_->writerSeq.fetch_add(1, std::memory_order_release);

            return TransportStatus::Ok;
        }

        /// Receive the latest message (non-blocking).
        ///
        /// Reader-only.  Returns WouldBlock if no new message since last read.
        /// Also checks the back-channel control flag and returns control
        /// messages (send() from reader side stores to controlFlag).
        TransportStatus receive(TransportMessage& out) override
        {
            if (!isOpen_ || !control_) return TransportStatus::Error;

            if (config_.isWriter) {
                // Writer receiving = check control back-channel
                uint32_t flag = control_->controlFlag.exchange(0, std::memory_order_acq_rel);
                if (flag != 0) {
                    // Return control message
                    out.data.resize(8);
                    uint32_t magic = 0x63737476;  // kVtscMagic
                    uint8_t type = static_cast<uint8_t>(
                        control_->controlType.load(std::memory_order_acquire));
                    std::memcpy(out.data.data(), &magic, 4);
                    out.data[4] = type;
                    out.data[5] = out.data[6] = out.data[7] = 0;
                    return TransportStatus::Ok;
                }
                return TransportStatus::WouldBlock;
            }

            // Reader: check for new snapshot data
            const uint64_t seq = control_->writerSeq.load(std::memory_order_acquire);
            if (seq <= lastReaderSeq_) {
                return TransportStatus::WouldBlock;
            }

            const uint32_t active = control_->activeBuffer.load(std::memory_order_acquire);
            const uint32_t size = control_->messageSize.load(std::memory_order_acquire);

            if (size == 0 || size > config_.bufferSize) {
                return TransportStatus::Error;
            }

            const uint8_t* activeBuf = (active == 0) ? bufferA_ : bufferB_;

            out.data.resize(size);
            std::memcpy(out.data.data(), activeBuf, size);

            lastReaderSeq_ = seq;
            control_->readerSeq.store(seq, std::memory_order_release);

            return TransportStatus::Ok;
        }

        // ── Back-channel: reader sends control messages to writer ────

        /// Send a control message through the shared memory back-channel.
        /// This is called by the reader (viz side) to send commands to the writer (sim).
        /// Uses the controlFlag/controlType atomics in the control block.
        TransportStatus sendControl(TransportControlType type)
        {
            if (!isOpen_ || !control_) return TransportStatus::Error;
            control_->controlType.store(
                static_cast<uint32_t>(type), std::memory_order_relaxed);
            control_->controlFlag.store(1, std::memory_order_release);
            return TransportStatus::Ok;
        }

        // ── Accessors ────────────────────────────────────────────────

        [[nodiscard]] const SharedMemoryConfig& config() const { return config_; }

    private:
        SharedMemoryConfig config_;
        int fd_ = -1;
        void* mappedRegion_ = nullptr;
        size_t regionSize_ = 0;
        ShmControlBlock* control_ = nullptr;
        uint8_t* bufferA_ = nullptr;
        uint8_t* bufferB_ = nullptr;
        bool isOpen_ = false;
        uint64_t lastReaderSeq_ = 0;
    };

}  // namespace vis
