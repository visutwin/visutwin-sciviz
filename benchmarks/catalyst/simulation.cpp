// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The benchmark's simulation coupled by ParaView Catalyst 2 and its live link, for comparison.
// visutwin-insitu-benchmark --catalyst starts it, with viewer.py as the receiver.

#include <catalyst.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "benchmarkSolvers.h"
#include "insituBenchmarkShared.h"

using namespace bench;

namespace
{
    void check(const catalyst_status status, const char* call)
    {
        if (status != catalyst_status_ok) throw std::runtime_error(std::string(call) + " failed: " + std::to_string(status));
    }

    /// What the viewer asks for, as steering.xml carries it.
    struct Asked
    {
        double request = 0.0, value = 1.0, marker = 0.0;
        int control = 0;   // 1: start stepping, 2: stop
    };

    class Catalyst
    {
    public:
        explicit Catalyst(const Run& run)
        {
            const std::string here = VISUTWIN_BENCHMARK_DIR "/catalyst/";
            conduit_cpp::Node node;
            node["catalyst/proxies/steering"].set_string(here + "steering.xml");
            auto script = node["catalyst/scripts/pipeline"];
            script["filename"].set_string(here + "pipeline.py");
            for (const auto& arg : {run.channel, std::to_string(run.n), std::string(run.transport == "catalyst-slice" ? "slice" : "grid")}) {
                script["args"].append().set_string(arg);
            }
            node["catalyst_load/implementation"].set_string("paraview");
            node["catalyst_load/search_paths/paraview"].set_string(run.paraview + "/lib/catalyst");
            check(catalyst_initialize(conduit_cpp::c_node(&node)), "catalyst_initialize");
        }

        /// Hands the field over without a copy.
        void execute(const int step, Volume3D& field, const Asked& current)
        {
            conduit_cpp::Node node;
            node["catalyst/state/timestep"].set(step + 1);
            node["catalyst/state/time"].set(static_cast<double>(step + 1));

            auto grid = node["catalyst/channels/grid"];
            grid["type"].set_string("mesh");
            auto mesh = grid["data"];
            mesh["coordsets/coords/type"].set_string("uniform");
            mesh["coordsets/coords/dims/i"].set(field.dims[0]);
            mesh["coordsets/coords/dims/j"].set(field.dims[1]);
            mesh["coordsets/coords/dims/k"].set(field.dims[2]);
            mesh["topologies/mesh/type"].set_string("uniform");
            mesh["topologies/mesh/coordset"].set_string("coords");
            mesh["fields/field/association"].set_string("vertex");
            mesh["fields/field/topology"].set_string("mesh");
            mesh["fields/field/volume_dependent"].set_string("false");
            mesh["fields/field/values"].set_external(field.data.data(), field.data.size());
            // Catalyst does not tell which change a step contains: the simulation says it itself.
            mesh["state/fields/step"].set(step);
            mesh["state/fields/request"].set(static_cast<int>(current.request));

            auto steering = node["catalyst/channels/steerable"];
            steering["type"].set_string("mesh");
            auto point = steering["data"];
            point["coordsets/coords/type"].set_string("explicit");
            point["coordsets/coords/values/x"].set_float64_vector({current.request});
            point["coordsets/coords/values/y"].set_float64_vector({current.value});
            point["coordsets/coords/values/z"].set_float64_vector({current.marker});
            point["topologies/mesh/type"].set_string("unstructured");
            point["topologies/mesh/coordset"].set_string("coords");
            point["topologies/mesh/elements/shape"].set_string("point");
            point["topologies/mesh/elements/connectivity"].set_int32_vector({0});
            point["fields/control/association"].set_string("vertex");
            point["fields/control/topology"].set_string("mesh");
            point["fields/control/volume_dependent"].set_string("false");
            point["fields/control/values"].set_int32_vector({current.control});
            check(catalyst_execute(conduit_cpp::c_node(&node)), "catalyst_execute");
        }

        [[nodiscard]] Asked results(const Asked& current) const
        {
            conduit_cpp::Node node;
            check(catalyst_results(conduit_cpp::c_node(&node)), "catalyst_results");
            const std::string root = "catalyst/steerable/", at = root + "coordsets/coords/values/";
            if (!node.has_path(root + "fields/control/values") || !node.has_path(at + "x")) return current;
            return {node[at + "x"].to_double(), node[at + "y"].to_double(), node[at + "z"].to_double(),
                node[root + "fields/control/values"].to_int()};
        }

        /// Ends the live link too.
        void finalize()
        {
            conduit_cpp::Node node;
            check(catalyst_finalize(conduit_cpp::c_node(&node)), "catalyst_finalize");
        }
    };

    json simulate(const Run& run)
    {
        const auto solver = makeSolver(run);
        Catalyst catalyst(run);
        Asked current;
        // The link tries to connect at every step; the viewer says when it has everything.
        const int64_t deadline = now() + std::chrono::nanoseconds(kPatience).count();
        while (current.control != 1) {
            catalyst.execute(-1, *solver->field(), current);
            current = catalyst.results(current);
            if (now() > deadline) throw std::runtime_error("the viewer never got ready");
            std::this_thread::sleep_for(5ms);
        }

        json steps = json::array(), applied = json::array();
        const auto more = [&](const int step) { return run.requests > 0 ? current.control != 2 : step < run.warmup + run.steps; };
        for (int step = 0; more(step); ++step) {
            const int64_t begin = now();
            solver->advance(run.sweeps);
            const int64_t computed = now();
            catalyst.execute(step, *solver->field(), current);
            const int64_t executed = now();
            const Asked asked = catalyst.results(current);
            if (asked.request > current.request) {
                applied.push_back({static_cast<int>(asked.request), now(), step + 1});
                const int side = static_cast<int>(asked.marker);
                solver->steer(static_cast<float>(asked.value), side);
                if (run.scenario == "display") solver->setMarker(2.0f * static_cast<float>(side));
            }
            current = asked;
            const int64_t end = now();
            steps.push_back({step, begin, end - executed, computed - begin, 0, executed - computed, end - begin});
            if (now() > deadline + std::chrono::nanoseconds(kPatience).count()) throw std::runtime_error("the viewer never stopped the run");
        }
        const auto field = solver->field();
        if (!run.captures.empty()) {
            std::ofstream(run.captures + "/run" + std::to_string(run.id) + ".raw", std::ios::binary)
                .write(reinterpret_cast<const char*>(field->data.data()), static_cast<std::streamsize>(field->data.size() * sizeof(float)));
        }
        const auto count = static_cast<int64_t>(steps.size());
        json result = {{"steps", std::move(steps)}, {"checksum", solver->checksum()}, {"applied", std::move(applied)}, {"sent", count}};
        catalyst.finalize();
        return result;
    }
}

int main(const int argc, char** argv)
{
    if (argc != 5 || std::string(argv[1]) != "--role") {
        std::fprintf(stderr, "visutwin-insitu-benchmark starts this: --catalyst %s --paraview DIR\n", argv[0]);
        return 2;
    }
    return playRole("simulation", argv[3], argv[4], simulate);
}
