//
// TransportAdaptor and TransportReceiver for inter-process in-situ coupling.
//
// TransportAdaptor (simulation side):
//   Implements InSituAdaptor.  Collects published data into a staging
//   Snapshot, then serializes and sends it at endTimestep() if the
//   frequency policy allows.
//
// TransportReceiver (visualization side):
//   Runs a background thread that receives serialized snapshots from the
//   transport, deserializes them, and pushes into an InSituDataStore.
//   The entire visualization pipeline (InSituSourceNode, bridge, etc.)
//   works unchanged — it just reads from the store.
//
// Usage (simulation process):
//   auto transport = std::make_shared<NetworkClientTransport>(config);
//   transport->open();
//   TransportAdaptor adaptor(transport, {.everyNSteps = 5});
//   for (int step = 0; step < 1000; ++step) {
//       adaptor.beginTimestep(step * dt, step);
//       adaptor.publishVolume("temperature", computeTemp());
//       adaptor.endTimestep();  // sends every 5th step
//   }
//
// Usage (visualization process):
//   auto store = std::make_shared<InSituDataStore>();
//   auto transport = std::make_shared<NetworkServerTransport>(config);
//   TransportReceiver receiver(transport, store);
//   receiver.start();  // launches background thread
//   // ... render loop reads from store via InSituSourceNode ...
//   receiver.stop();
//

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include "inSituAdaptor.h"
#include "networkTransport.h"
#include "snapshotSerialization.h"
#include "transport.h"

namespace vis
{
    // ── Frequency control ────────────────────────────────────────────

    /// Controls how often the TransportAdaptor publishes snapshots.
    struct PublishFrequency
    {
        int everyNSteps = 1;         ///< Publish every N timesteps (1 = every step).
        bool onDemandOnly = false;   ///< If true, only publish when viz requests it.
    };

    // ── TransportAdaptor ─────────────────────────────────────────────

    /// InSituAdaptor that serializes and sends snapshots via a Transport.
    ///
    /// The simulation thread calls beginTimestep/publish*/endTimestep.
    /// At endTimestep(), if the frequency policy allows, the snapshot is
    /// serialized into the vtss binary format and sent through the transport.
    class TransportAdaptor final : public InSituAdaptor
    {
    public:
        /// Statistics for monitoring transport adaptor performance.
        struct Stats
        {
            uint64_t totalTimesteps = 0;      ///< Total timesteps seen.
            uint64_t publishedTimesteps = 0;  ///< Timesteps actually sent.
            uint64_t skippedTimesteps = 0;    ///< Timesteps skipped (frequency control).
            uint64_t sendErrors = 0;          ///< Failed send() attempts.
            size_t lastMessageBytes = 0;      ///< Size of last serialized message.
        };

        TransportAdaptor(std::shared_ptr<Transport> transport,
                         PublishFrequency frequency = {})
            : transport_(std::move(transport))
            , frequency_(frequency)
        {
        }

        // ── InSituAdaptor interface ──────────────────────────────────

        void beginTimestep(double time, int step) override
        {
            staging_.clear();
            staging_.time = time;
            staging_.step = step;

            // Auto-poll for control messages from viz
            pollControl();
        }

        void publishVolume(const std::string& name,
                            std::shared_ptr<Volume3D> volume) override
        {
            staging_.volumes[name] = std::move(volume);
        }

        void publishField(const std::string& name,
                           std::shared_ptr<VectorField3D> field) override
        {
            staging_.fields[name] = std::move(field);
        }

        void publishSensors(const std::string& name,
                             std::shared_ptr<SensorDataSet> sensors) override
        {
            staging_.sensors[name] = std::move(sensors);
        }

        void publishMesh(const std::string& name,
                          std::shared_ptr<SimMesh> mesh) override
        {
            staging_.meshes[name] = std::move(mesh);
        }

        void endTimestep() override
        {
            ++stats_.totalTimesteps;

            if (!shouldPublish()) {
                ++stats_.skippedTimesteps;
                return;
            }

            // Serialize and send
            auto msg = serializeSnapshot(staging_);
            stats_.lastMessageBytes = msg.size();

            auto status = transport_->send(std::move(msg));
            if (status == TransportStatus::Ok) {
                ++stats_.publishedTimesteps;
            } else {
                ++stats_.sendErrors;
            }

            triggerPending_ = false;
        }

        // ── Configuration ────────────────────────────────────────────

        void setFrequency(PublishFrequency freq) { frequency_ = freq; }
        [[nodiscard]] PublishFrequency frequency() const { return frequency_; }

        /// Force a publish on the next endTimestep(), regardless of frequency.
        void triggerPublish() { triggerPending_ = true; }

        // ── Control message handling ─────────────────────────────────

        /// Poll the transport for control messages from the viz side.
        /// Called automatically at beginTimestep(), but can also be called
        /// manually between timesteps.
        void pollControl()
        {
            if (!transport_ || !transport_->isOpen()) return;

            TransportMessage msg;
            while (transport_->receive(msg) == TransportStatus::Ok) {
                auto ctrl = deserializeControl(msg);
                if (!ctrl) continue;

                switch (*ctrl) {
                    case TransportControlType::RequestSnapshot:
                        triggerPending_ = true;
                        break;
                    case TransportControlType::Pause:
                        savedFrequency_ = frequency_;
                        frequency_.onDemandOnly = true;
                        break;
                    case TransportControlType::Resume:
                        frequency_ = savedFrequency_;
                        break;
                }
            }
        }

        // ── Statistics ───────────────────────────────────────────────

        [[nodiscard]] Stats stats() const { return stats_; }

        /// Access the underlying transport.
        [[nodiscard]] std::shared_ptr<Transport> transport() const
        {
            return transport_;
        }

    private:
        [[nodiscard]] bool shouldPublish() const
        {
            // On-demand only: publish only if triggered
            if (frequency_.onDemandOnly) {
                return triggerPending_;
            }

            // Periodic + optional trigger override
            if (triggerPending_) return true;

            return (frequency_.everyNSteps > 0) &&
                   (staging_.step % frequency_.everyNSteps == 0);
        }

        std::shared_ptr<Transport> transport_;
        PublishFrequency frequency_;
        PublishFrequency savedFrequency_;  ///< Saved before Pause.
        InSituDataStore::Snapshot staging_;
        Stats stats_;
        bool triggerPending_ = false;
    };

    // ── TransportReceiver ────────────────────────────────────────────

    /// Receives serialized snapshots from a Transport and pushes them
    /// into an InSituDataStore on a background thread.
    ///
    /// The receiver bridges the transport layer to the in-situ data store,
    /// so the entire visualization side (InSituSourceNode, bridge utilities,
    /// dataflow graph) works identically whether data comes from same-process
    /// coupling (Phase 4a/4b) or from a remote transport (Phase 4c).
    class TransportReceiver
    {
    public:
        /// Statistics for monitoring receiver performance.
        struct Stats
        {
            uint64_t receivedSnapshots = 0;  ///< Successfully deserialized snapshots.
            uint64_t deserializeErrors = 0;  ///< Failed deserialization attempts.
            uint64_t bytesReceived = 0;      ///< Total bytes received.
        };

        TransportReceiver(std::shared_ptr<Transport> transport,
                          std::shared_ptr<InSituDataStore> store)
            : transport_(std::move(transport))
            , store_(std::move(store))
        {
        }

        ~TransportReceiver()
        {
            stop();
        }

        /// Start the background receive thread.
        /// Opens the transport if not already open.
        bool start()
        {
            if (running_.load(std::memory_order_acquire)) return true;

            if (!transport_->isOpen()) {
                if (!transport_->open()) return false;
            }

            running_.store(true, std::memory_order_release);
            thread_ = std::thread([this] { receiveLoop(); });
            return true;
        }

        /// Signal the receive thread to stop and join it.
        /// Closes the transport to unblock any pending accept()/recv().
        void stop()
        {
            running_.store(false, std::memory_order_release);
            // Close the transport to unblock accept() or recv() in the
            // receive thread — otherwise join() hangs forever.
            if (transport_) {
                transport_->close();
            }
            if (thread_.joinable()) {
                thread_.join();
            }
        }

        /// Check if the receiver is running.
        [[nodiscard]] bool isRunning() const
        {
            return running_.load(std::memory_order_acquire);
        }

        // ── Control commands (viz → sim) ─────────────────────────────

        /// Request the simulation to publish an immediate snapshot.
        void requestSnapshot()
        {
            sendControlMessage(TransportControlType::RequestSnapshot);
        }

        /// Pause periodic publishing on the simulation side.
        void pauseSimulation()
        {
            sendControlMessage(TransportControlType::Pause);
        }

        /// Resume periodic publishing on the simulation side.
        void resumeSimulation()
        {
            sendControlMessage(TransportControlType::Resume);
        }

        // ── Statistics ───────────────────────────────────────────────

        [[nodiscard]] Stats stats() const { return stats_; }

        /// Access the underlying data store.
        [[nodiscard]] std::shared_ptr<InSituDataStore> store() const
        {
            return store_;
        }

    private:
        void receiveLoop()
        {
            while (running_.load(std::memory_order_acquire)) {
                TransportMessage msg;
                auto status = transport_->receive(msg);

                if (status == TransportStatus::WouldBlock) {
                    // No data available — sleep briefly to avoid busy spin
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }

                if (status == TransportStatus::Disconnected ||
                    status == TransportStatus::Error) {
                    if (!running_.load(std::memory_order_acquire)) break;
                    // Try to re-accept a new client on the same listen socket.
                    auto* server = dynamic_cast<NetworkServerTransport*>(transport_.get());
                    if (server) {
                        std::fprintf(stderr, "[TransportReceiver] client disconnected, waiting for reconnect on port %u...\n",
                            server->config().port);
                        if (server->waitForReconnect()) {
                            std::fprintf(stderr, "[TransportReceiver] new client connected\n");
                            continue;
                        }
                    }
                    break;
                }

                stats_.bytesReceived += msg.size();

                // Try control message first (small, 8 bytes)
                auto ctrl = deserializeControl(msg);
                if (ctrl) {
                    continue;  // Control messages consumed silently
                }

                // Deserialize snapshot
                auto snapshot = deserializeSnapshot(msg);
                if (!snapshot) {
                    ++stats_.deserializeErrors;
                    if (stats_.deserializeErrors <= 5) {
                        std::fprintf(stderr, "[TransportReceiver] deserialize failed (%zu bytes, error #%llu)\n",
                            msg.size(), static_cast<unsigned long long>(stats_.deserializeErrors));
                    }
                    continue;
                }

                // Push into store via standard InSituDataStore API
                store_->beginTimestep(snapshot->time, snapshot->step);
                for (auto& [name, vol] : snapshot->volumes) {
                    store_->publishVolume(name, std::move(vol));
                }
                for (auto& [name, field] : snapshot->fields) {
                    store_->publishField(name, std::move(field));
                }
                for (auto& [name, sensors] : snapshot->sensors) {
                    store_->publishSensors(name, std::move(sensors));
                }
                for (auto& [name, mesh] : snapshot->meshes) {
                    store_->publishMesh(name, std::move(mesh));
                }
                for (auto& [name, annotations] : snapshot->annotations) {
                    store_->publishAnnotations(name, std::move(annotations));
                }
                store_->endTimestep();

                ++stats_.receivedSnapshots;
            }
        }

        void sendControlMessage(TransportControlType type)
        {
            if (!transport_ || !transport_->isOpen()) return;
            auto msg = serializeControl(type);
            transport_->send(std::move(msg));
        }

        std::shared_ptr<Transport> transport_;
        std::shared_ptr<InSituDataStore> store_;
        std::thread thread_;
        std::atomic<bool> running_{false};
        Stats stats_;
    };

}  // namespace vis
