// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// JSON-RPC 2.0 (https://www.jsonrpc.org/specification) for the in-situ control channel.
//
// Snapshots travel as binary frames (snapshotSerialization.h); everything else between the two
// processes is JSON-RPC: the visualization asks the simulation for a snapshot, pauses or resumes
// it, reads its status, or calls a method the simulation registered itself (a parameter to
// steer, say). Being JSON, the channel can be driven from Python, Julia or a browser without
// this library: a request is one text frame, `{"jsonrpc": "2.0", "id": 1, "method": "status"}`.
//
// RpcDispatcher holds the methods one side answers; it turns a request into its response (or
// nothing, for a notification) and never throws: a handler that throws answers with an error.
//
#pragma once

#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace vis::rpc
{
    using json = nlohmann::json;

    /// The JSON-RPC 2.0 error codes.
    enum ErrorCode : int
    {
        ParseError = -32700,      ///< Not JSON.
        InvalidRequest = -32600,  ///< JSON, but not a request.
        MethodNotFound = -32601,
        InvalidParams = -32602,
        InternalError = -32603,
    };

    /// Thrown by a handler to answer with a specific error.
    struct Error : std::exception
    {
        int code = InternalError;
        std::string message;
        json data;
        Error(int c, std::string m, json d = nullptr) : code(c), message(std::move(m)), data(std::move(d)) {}
        [[nodiscard]] const char* what() const noexcept override { return message.c_str(); }
    };

    [[nodiscard]] inline json request(const std::string& method, json params, const int64_t id)
    {
        json r = {{"jsonrpc", "2.0"}, {"id", id}, {"method", method}};
        if (!params.is_null()) r["params"] = std::move(params);
        return r;
    }

    /// A request that wants no response.
    [[nodiscard]] inline json notification(const std::string& method, json params = nullptr)
    {
        json r = {{"jsonrpc", "2.0"}, {"method", method}};
        if (!params.is_null()) r["params"] = std::move(params);
        return r;
    }

    [[nodiscard]] inline json result(const json& id, json value)
    {
        return {{"jsonrpc", "2.0"}, {"id", id}, {"result", std::move(value)}};
    }

    [[nodiscard]] inline json error(const json& id, const int code, const std::string& message, json data = nullptr)
    {
        json e = {{"code", code}, {"message", message}};
        if (!data.is_null()) e["data"] = std::move(data);
        return {{"jsonrpc", "2.0"}, {"id", id}, {"error", std::move(e)}};
    }

    /// Text into JSON, or nothing when it is not JSON (never throws).
    [[nodiscard]] inline std::optional<json> parse(const std::string_view text)
    {
        json value = json::parse(text, nullptr, false);
        if (value.is_discarded()) return std::nullopt;
        return value;
    }

    /// A response (it has an id and a result or an error, and no method).
    [[nodiscard]] inline bool isResponse(const json& m)
    {
        return m.is_object() && m.contains("id") && !m.contains("method") && (m.contains("result") || m.contains("error"));
    }

    /// The methods one side answers.
    class RpcDispatcher
    {
    public:
        /// params (null when the request has none) -> the result. Throw rpc::Error to answer with one.
        using Handler = std::function<json(const json& params)>;

        /// Adds or replaces a method.
        void on(const std::string& method, Handler handler) { _methods[method] = std::move(handler); }
        void remove(const std::string& method) { _methods.erase(method); }
        [[nodiscard]] bool has(const std::string& method) const { return _methods.contains(method); }

        [[nodiscard]] std::vector<std::string> methods() const
        {
            std::vector<std::string> names;
            for (const auto& [name, _] : _methods) names.push_back(name);
            return names;
        }

        /// The response to one message (or a batch), or nothing when none is due: a
        /// notification, or a batch of them. Never throws.
        [[nodiscard]] std::optional<json> handle(const json& message) const
        {
            if (message.is_array()) {
                if (message.empty()) return error(nullptr, InvalidRequest, "empty batch");
                json responses = json::array();
                for (const auto& item : message) {
                    if (auto r = handleOne(item)) responses.push_back(std::move(*r));
                }
                if (responses.empty()) return std::nullopt;
                return responses;
            }
            return handleOne(message);
        }

        /// The same from text: a parse error is answered, as the specification asks.
        [[nodiscard]] std::optional<json> handleText(const std::string_view text) const
        {
            const auto message = parse(text);
            if (!message) return error(nullptr, ParseError, "not JSON");
            return handle(*message);
        }

    private:
        [[nodiscard]] std::optional<json> handleOne(const json& m) const
        {
            if (!m.is_object() || m.value("jsonrpc", "") != "2.0" || !m.contains("method") || !m["method"].is_string()) {
                const json id = m.is_object() && m.contains("id") ? m["id"] : json(nullptr);
                return error(id, InvalidRequest, "not a JSON-RPC 2.0 request");
            }
            const bool notify = !m.contains("id");
            const json id = notify ? json(nullptr) : m["id"];
            if (!notify && !(id.is_number_integer() || id.is_string() || id.is_null())) {
                return error(nullptr, InvalidRequest, "the id must be a number or a string");
            }
            const json params = m.contains("params") ? m["params"] : json(nullptr);
            if (!params.is_null() && !params.is_object() && !params.is_array()) {
                return notify ? std::nullopt : std::optional<json>(error(id, InvalidRequest, "params must be an object or an array"));
            }
            const auto it = _methods.find(m["method"].get<std::string>());
            if (it == _methods.end()) {
                if (notify) return std::nullopt;
                return error(id, MethodNotFound, "no method '" + m["method"].get<std::string>() + "'");
            }
            try {
                json value = it->second(params);
                if (notify) return std::nullopt;
                return result(id, std::move(value));
            } catch (const Error& e) {
                if (notify) return std::nullopt;
                return error(id, e.code, e.message, e.data);
            } catch (const json::exception& e) {   // a handler reading params of the wrong shape
                if (notify) return std::nullopt;
                return error(id, InvalidParams, e.what());
            } catch (const std::exception& e) {
                if (notify) return std::nullopt;
                return error(id, InternalError, e.what());
            }
        }

        std::map<std::string, Handler> _methods;
    };
}
