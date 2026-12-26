// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// In-situ coupling between two processes.
// TransportAdaptor (simulation side) sends published data as one snapshot at endTimestep() and
// answers JSON-RPC requests at beginTimestep()/pollControl() on the simulation thread, so handlers
// need no locks. Built-ins: requestSnapshot, pause/resume, setFrequency, status, listChannels,
// listMethods; add more with adaptor.rpc().on(...), passing rpc::Effect::ReadOnly for queries.
// Each successful state-changing method advances the steering revision, and its response carries
// "steering": {"revision", "step"}. A snapshot carries the revision reached when its timestep
// began, so compute what you publish between beginTimestep() and endTimestep().
// TransportReceiver (visualization side) receives snapshots into an InSituDataStore on a background
// thread and does JSON-RPC both ways (call(), notify(), onNotification).
//
// Usage (simulation):
//   auto transport = std::make_shared<NetworkClientTransport>(NetworkConfig{.host = "viz-host"});
//   if (!transport->open()) { log(transport->lastError()); }
//   TransportAdaptor adaptor(transport, {.everyNSteps = 5});
//   adaptor.rpc().on("setViscosity", [&](const rpc::json& p) { nu = p.at("value"); return nu; });
//   for (int step = 0; step < 1000; ++step) {
//       adaptor.beginTimestep(step * dt, step);      // answers pending requests
//       adaptor.publishVolume("temperature", computeTemp());
//       adaptor.endTimestep();                        // sends every 5th step
//   }
//
// Usage (visualization):
//   auto store = std::make_shared<InSituDataStore>();
//   TransportReceiver receiver(std::make_shared<NetworkServerTransport>(NetworkConfig{}), store);
//   receiver.start();                                  // listens and receives in the background
//   auto status = receiver.call("status");             // {"jsonrpc": "2.0", "id": 1, "result": {...}}
//   receiver.call("setViscosity", {{"value", 0.02}});
//   receiver.stop();
//

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include "inSituAdaptor.h"
#include "networkTransport.h"
#include "rpc.h"
#include "snapshotSerialization.h"
#include "transport.h"

namespace vis
{
    /// How often the TransportAdaptor publishes.
    struct PublishFrequency
    {
        int everyNSteps = 1;         ///< Every N timesteps (1: every one).
        bool onDemandOnly = false;   ///< Only when the visualization asks (requestSnapshot).
    };

    class TransportAdaptor final : public InSituAdaptor
    {
    public:
        struct Stats
        {
            uint64_t totalTimesteps = 0;
            uint64_t publishedTimesteps = 0;
            uint64_t skippedTimesteps = 0;
            uint64_t sendErrors = 0;
            uint64_t requestsAnswered = 0;   ///< JSON-RPC messages handled.
            size_t lastMessageBytes = 0;
            std::string lastSendError;       ///< Why the last failed snapshot failed; kept after a success.
        };

        TransportAdaptor(std::shared_ptr<Transport> transport, PublishFrequency frequency = {})
            : transport_(std::move(transport))
            , frequency_(frequency)
        {
            registerBuiltins();
        }

        void beginTimestep(double time, int step) override
        {
            staging_.clear();
            staging_.time = time;
            staging_.step = step;
            pollControl();
            // Only now: a pollControl() later in this timestep changes what the next one computes.
            staging_.steeringRevision = steeringRevision_;
        }

        void publishVolume(const std::string& name, std::shared_ptr<Volume3D> volume) override
        {
            staging_.volumes[name] = std::move(volume);
        }
        void publishField(const std::string& name, std::shared_ptr<VectorField3D> field) override
        {
            staging_.fields[name] = std::move(field);
        }
        void publishSensors(const std::string& name, std::shared_ptr<SensorDataSet> sensors) override
        {
            staging_.sensors[name] = std::move(sensors);
        }
        void publishMesh(const std::string& name, std::shared_ptr<SimMesh> mesh) override
        {
            staging_.meshes[name] = std::move(mesh);
        }
        void publishAnnotations(const std::string& name, std::shared_ptr<AnnotationSet> annotations)
        {
            staging_.annotations[name] = std::move(annotations);
        }

        void endTimestep() override
        {
            ++stats_.totalTimesteps;
            lastTime_ = staging_.time;
            lastStep_ = staging_.step;
            if (!shouldPublish()) {
                ++stats_.skippedTimesteps;
                return;
            }
            auto msg = serializeSnapshot(staging_, transport_ ? transport_->reuseBuffer() : std::vector<uint8_t>{});
            msg.kind = MessageKind::Binary;
            stats_.lastMessageBytes = msg.size();
            // Empty: the timestep is over the format's 4 GiB.
            const bool encoded = !msg.data.empty();
            if (encoded && transport_ && transport_->send(std::move(msg)) == TransportStatus::Ok) {
                ++stats_.publishedTimesteps;
                rememberChannels();
            } else {
                sendFailed(!encoded ? "the timestep is over the snapshot format's 4 GiB"
                           : transport_ ? transport_->lastError() : "no transport");
            }
            triggerPending_ = false;
        }

        void setFrequency(PublishFrequency f) { frequency_ = f; }
        [[nodiscard]] PublishFrequency frequency() const { return frequency_; }
        [[nodiscard]] bool paused() const { return paused_; }
        /// Publish at the next endTimestep(), whatever the policy.
        void triggerPublish() { triggerPending_ = true; }

        /// State-changing methods answered successfully so far (0: none).
        [[nodiscard]] uint32_t steeringRevision() const { return steeringRevision_; }

        /// The methods this side answers: add the simulation's own here.
        [[nodiscard]] rpc::RpcDispatcher& rpc() { return dispatcher_; }

        /// Answers every JSON-RPC message waiting from the visualization (beginTimestep() calls it).
        void pollControl()
        {
            if (!transport_ || !transport_->isOpen()) return;
            TransportMessage msg;
            while (transport_->receive(msg) == TransportStatus::Ok) {
                if (msg.kind != MessageKind::Json) continue;   // the visualization sends no snapshots
                ++stats_.requestsAnswered;
                if (auto response = dispatcher_.handleText(msg.asText())) {
                    sendJson(*response);
                }
            }
        }

        /// A notification to the visualization (an event of the simulation's).
        TransportStatus notify(const std::string& method, rpc::json params = nullptr)
        {
            return sendJson(rpc::notification(method, std::move(params)));
        }

        [[nodiscard]] Stats stats() const { return stats_; }
        [[nodiscard]] std::shared_ptr<Transport> transport() const { return transport_; }

    private:
        void registerBuiltins()
        {
            dispatcher_.setOnChange([this] {
                return rpc::json{{"revision", ++steeringRevision_}, {"step", staging_.step}};
            });
            // ReadOnly: it asks for data and leaves the simulation as it is.
            dispatcher_.on("requestSnapshot", [this](const rpc::json&) {
                triggerPending_ = true;
                return rpc::json(true);
            }, rpc::Effect::ReadOnly);
            dispatcher_.on("pause", [this](const rpc::json&) {
                paused_ = true;
                return rpc::json(true);
            });
            dispatcher_.on("resume", [this](const rpc::json&) {
                paused_ = false;
                return rpc::json(true);
            });
            dispatcher_.on("setFrequency", [this](const rpc::json& p) {
                if (!p.is_object()) throw rpc::Error(rpc::InvalidParams, "params are {everyNSteps, onDemandOnly}");
                if (p.contains("everyNSteps")) {
                    const int n = p.at("everyNSteps").get<int>();
                    if (n < 1) throw rpc::Error(rpc::InvalidParams, "everyNSteps must be at least 1");
                    frequency_.everyNSteps = n;
                }
                if (p.contains("onDemandOnly")) frequency_.onDemandOnly = p.at("onDemandOnly").get<bool>();
                return rpc::json{{"everyNSteps", frequency_.everyNSteps}, {"onDemandOnly", frequency_.onDemandOnly}};
            });
            dispatcher_.on("status", [this](const rpc::json&) {
                return rpc::json{{"time", lastTime_}, {"step", lastStep_}, {"paused", paused_},
                    {"everyNSteps", frequency_.everyNSteps}, {"onDemandOnly", frequency_.onDemandOnly},
                    {"totalTimesteps", stats_.totalTimesteps}, {"publishedTimesteps", stats_.publishedTimesteps},
                    {"skippedTimesteps", stats_.skippedTimesteps}, {"sendErrors", stats_.sendErrors},
                    {"lastMessageBytes", stats_.lastMessageBytes}, {"lastSendError", stats_.lastSendError},
                    {"steeringRevision", steeringRevision_}};
            }, rpc::Effect::ReadOnly);
            dispatcher_.on("listChannels", [this](const rpc::json&) { return channels_; }, rpc::Effect::ReadOnly);
            dispatcher_.on("listMethods", [this](const rpc::json&) { return rpc::json(dispatcher_.methods()); },
                rpc::Effect::ReadOnly);
        }

        /// Counted, kept for status, and printed: when the reason changes, at most five times.
        void sendFailed(std::string why)
        {
            ++stats_.sendErrors;
            if (why.empty()) why = "the transport is closed";
            if (why == stats_.lastSendError) return;
            stats_.lastSendError = std::move(why);
            if (++sendErrorsPrinted_ <= 5) {
                std::fprintf(stderr, "[TransportAdaptor] the snapshot of step %d was not sent: %s\n", staging_.step,
                    stats_.lastSendError.c_str());
            }
        }

        void rememberChannels()
        {
            auto names = [](const auto& map) {
                rpc::json list = rpc::json::array();
                for (const auto& [name, _] : map) list.push_back(name);
                return list;
            };
            channels_ = {{"volumes", names(staging_.volumes)}, {"fields", names(staging_.fields)},
                {"sensors", names(staging_.sensors)}, {"meshes", names(staging_.meshes)},
                {"annotations", names(staging_.annotations)}};
        }

        TransportStatus sendJson(const rpc::json& message)
        {
            if (!transport_) return TransportStatus::Error;
            return transport_->send(TransportMessage::text(message.dump()));
        }

        [[nodiscard]] bool shouldPublish() const
        {
            if (triggerPending_) return true;
            if (paused_ || frequency_.onDemandOnly) return false;
            return frequency_.everyNSteps > 0 && staging_.step % frequency_.everyNSteps == 0;
        }

        std::shared_ptr<Transport> transport_;
        PublishFrequency frequency_;
        bool paused_ = false;
        bool triggerPending_ = false;
        InSituDataStore::Snapshot staging_;
        double lastTime_ = 0.0;
        int lastStep_ = 0;
        uint32_t steeringRevision_ = 0;
        int sendErrorsPrinted_ = 0;
        rpc::json channels_ = rpc::json::object();
        rpc::RpcDispatcher dispatcher_;
        Stats stats_;
    };

    class TransportReceiver
    {
    public:
        struct Stats
        {
            uint64_t receivedSnapshots = 0;
            uint64_t deserializeErrors = 0;
            uint64_t bytesReceived = 0;
            uint64_t jsonMessages = 0;
            uint64_t reconnects = 0;
        };

        TransportReceiver(std::shared_ptr<Transport> transport, std::shared_ptr<InSituDataStore> store)
            : transport_(std::move(transport))
            , store_(std::move(store))
        {
        }

        ~TransportReceiver() { stop(); }

        /// Opens the transport if needed (a server waits for its client here) and starts the
        /// background thread. False, with transport()->lastError(), when it cannot open.
        bool start()
        {
            if (running_.load()) return true;
            // A loop that ended by itself (a disconnect) left its thread to be joined.
            if (thread_.joinable()) thread_.join();
            if (!transport_->isOpen() && !transport_->open()) return false;
            running_.store(true);
            thread_ = std::thread([this] { receiveLoop(); });
            return true;
        }

        /// Stops the thread (waking it wherever it waits) and closes the transport.
        void stop()
        {
            running_.store(false);
            if (transport_) transport_->interrupt();
            if (thread_.joinable()) thread_.join();
            if (transport_) transport_->close();
            failPending("the receiver stopped");
        }

        [[nodiscard]] bool isRunning() const { return running_.load(); }

        /// Sends a request and waits for its response: the whole response object, with "result"
        /// or "error". On timeout or disconnect, an error response made here (code -32000).
        /// The simulation answers between its timesteps, so allow for one.
        rpc::json call(const std::string& method, rpc::json params = nullptr,
            const std::chrono::milliseconds timeout = std::chrono::seconds(10))
        {
            const int64_t id = nextId_.fetch_add(1);
            {
                const std::lock_guard lock(pendingMutex_);
                pending_[id] = std::nullopt;
            }
            if (sendJson(rpc::request(method, std::move(params), id), timeout) != TransportStatus::Ok) {
                const std::lock_guard lock(pendingMutex_);
                pending_.erase(id);
                return rpc::error(id, -32000, "could not send the request: " + transport_->lastError());
            }
            std::unique_lock lock(pendingMutex_);
            const bool answered = pendingReady_.wait_for(lock, timeout, [&] {
                const auto it = pending_.find(id);
                return it == pending_.end() || it->second.has_value();
            });
            const auto it = pending_.find(id);
            rpc::json response = answered && it != pending_.end() && it->second
                ? std::move(*it->second)
                : rpc::error(id, -32000, answered ? "the connection closed" : "no response in time");
            if (it != pending_.end()) pending_.erase(it);
            return response;
        }

        /// Sends a notification (no response).
        TransportStatus notify(const std::string& method, rpc::json params = nullptr)
        {
            return sendJson(rpc::notification(method, std::move(params)), std::chrono::seconds(1));
        }

        void requestSnapshot() { notify("requestSnapshot"); }
        void pauseSimulation() { notify("pause"); }
        void resumeSimulation() { notify("resume"); }

        /// Called on the receive thread for each notification from the simulation (method, params).
        void setOnNotification(std::function<void(const std::string&, const rpc::json&)> f)
        {
            const std::lock_guard lock(pendingMutex_);
            onNotification_ = std::move(f);
        }

        [[nodiscard]] Stats stats() const
        {
            const std::lock_guard lock(statsMutex_);
            return stats_;
        }
        [[nodiscard]] std::shared_ptr<InSituDataStore> store() const { return store_; }
        [[nodiscard]] std::shared_ptr<Transport> transport() const { return transport_; }

    private:
        TransportStatus sendJson(const rpc::json& message, const std::chrono::milliseconds timeout)
        {
            if (!transport_ || !transport_->isOpen()) return TransportStatus::Disconnected;
            const std::string text = message.dump();
            // A shared-memory mailbox holds one message: wait for it to be taken.
            const auto deadline = std::chrono::steady_clock::now() + timeout;
            for (;;) {
                const auto s = transport_->send(TransportMessage::text(text));
                if (s != TransportStatus::WouldBlock || std::chrono::steady_clock::now() >= deadline) return s;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

        void receiveLoop()
        {
            TransportMessage msg;   // out here, to keep its memory
            while (running_.load()) {
                const auto status = transport_->receive(msg);
                if (status == TransportStatus::WouldBlock) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                if (status != TransportStatus::Ok) {
                    if (!running_.load()) break;
                    failPending("the connection closed");
                    auto* server = dynamic_cast<NetworkServerTransport*>(transport_.get());
                    if (server) {
                        std::fprintf(stderr, "[TransportReceiver] client gone (%s); waiting for another on port %u\n",
                            transport_->lastError().c_str(), server->boundPort());
                        if (server->waitForReconnect()) {
                            const std::lock_guard lock(statsMutex_);
                            ++stats_.reconnects;
                            continue;
                        }
                    }
                    break;
                }
                if (msg.kind == MessageKind::Json) {
                    handleJson(msg.asText());
                    continue;
                }
                handleSnapshot(msg);
            }
            running_.store(false);
        }

        void handleJson(const std::string& text)
        {
            {
                const std::lock_guard lock(statsMutex_);
                ++stats_.jsonMessages;
            }
            const auto message = rpc::parse(text);
            if (!message) return;
            if (rpc::isResponse(*message)) {
                const auto& id = (*message)["id"];
                if (!id.is_number_integer()) return;
                const std::lock_guard lock(pendingMutex_);
                if (const auto it = pending_.find(id.get<int64_t>()); it != pending_.end()) {
                    it->second = *message;
                    pendingReady_.notify_all();
                }
                return;
            }
            if (message->is_object() && message->contains("method") && !message->contains("id")) {
                if (!(*message)["method"].is_string()) return;   // malformed: nothing to answer
                std::function<void(const std::string&, const rpc::json&)> f;
                {
                    const std::lock_guard lock(pendingMutex_);
                    f = onNotification_;
                }
                if (!f) return;
                try {
                    f((*message)["method"].get<std::string>(), message->value("params", rpc::json(nullptr)));
                } catch (const std::exception& e) {   // e.g. a callback reading params of the wrong shape
                    std::fprintf(stderr, "[TransportReceiver] notification handler failed: %s\n", e.what());
                }
                return;
            }
            // A request from the simulation: this side has no methods; answer as the spec asks.
            if (message->is_object() && message->contains("id")) {
                sendJson(rpc::error((*message)["id"], rpc::MethodNotFound, "the visualization answers no requests"),
                    std::chrono::seconds(1));
            }
        }

        void handleSnapshot(const TransportMessage& msg)
        {
            auto snapshot = deserializeSnapshot(msg, memory_);
            {
                const std::lock_guard lock(statsMutex_);
                stats_.bytesReceived += msg.size();
                if (!snapshot) {
                    if (++stats_.deserializeErrors <= 5) {
                        std::fprintf(stderr, "[TransportReceiver] a snapshot of %zu bytes did not decode\n", msg.size());
                    }
                    return;
                }
                ++stats_.receivedSnapshots;
            }
            store_->beginTimestep(snapshot->time, snapshot->step, snapshot->steeringRevision);
            for (auto& [name, v] : snapshot->volumes) store_->publishVolume(name, std::move(v));
            for (auto& [name, f] : snapshot->fields) store_->publishField(name, std::move(f));
            for (auto& [name, s] : snapshot->sensors) store_->publishSensors(name, std::move(s));
            for (auto& [name, m] : snapshot->meshes) store_->publishMesh(name, std::move(m));
            for (auto& [name, a] : snapshot->annotations) store_->publishAnnotations(name, std::move(a));
            store_->endTimestep();
        }

        /// Every waiting call() returns an error now.
        void failPending(const std::string& why)
        {
            const std::lock_guard lock(pendingMutex_);
            for (auto& [id, response] : pending_) {
                if (!response) response = rpc::error(id, -32000, why);
            }
            pendingReady_.notify_all();
        }

        std::shared_ptr<Transport> transport_;
        std::shared_ptr<InSituDataStore> store_;
        const std::shared_ptr<SnapshotMemory> memory_ = std::make_shared<SnapshotMemory>();
        std::thread thread_;
        std::atomic<bool> running_{false};
        std::atomic<int64_t> nextId_{1};

        std::mutex pendingMutex_;
        std::condition_variable pendingReady_;
        std::map<int64_t, std::optional<rpc::json>> pending_;
        std::function<void(const std::string&, const rpc::json&)> onNotification_;

        mutable std::mutex statsMutex_;
        Stats stats_;
    };

}  // namespace vis
