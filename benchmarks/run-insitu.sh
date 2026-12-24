#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
#
# Builds the in-situ benchmark in Release (preset core-release), runs it and summarizes it:
#   benchmarks/run-insitu.sh                   the whole plan
#   benchmarks/run-insitu.sh --quick           a check that it runs
# Other options go to visutwin-insitu-benchmark. RESULTS=dir overrides where the files go.

set -eu
cd "$(dirname "$0")/.."

cmake --preset core-release
cmake --build --preset core-release --target visutwin-insitu-benchmark

commit=$(git describe --always --dirty --abbrev=12)
# Identifies uncommitted sources, which the commit does not.
sources=$(cat viz/insitu/*.h benchmarks/insituBenchmark.cpp | shasum -a 256 | cut -d ' ' -f 1)
results=${RESULTS:-benchmarks/results/$(date +%Y-%m-%d)-$commit}

keepAwake=
if [ "$(uname)" = Darwin ]; then
    cpu=$(sysctl -n machdep.cpu.brand_string)
    model=$(sysctl -n hw.model)
    memory=$(($(sysctl -n hw.memsize) / 1073741824))
    os="macOS $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
    power="$(pmset -g batt | sed -n "s/.*'\(.*\)'.*/\1/p"), power mode $(pmset -g | awk '/powermode/ {print $2; exit}')"
    keepAwake="caffeinate -i"
else
    cpu=$(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo | head -n 1)
    model=$(uname -m)
    memory=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
    os=$(uname -sr)
    power=unknown
fi

failed=0
$keepAwake build-core-release/benchmarks/visutwin-insitu-benchmark --out "$results" \
    --env "commit=$commit" --env "sources_sha256=$sources" --env "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --env "cpu=$cpu" --env "model=$model" --env "memory_gib=$memory" --env "os=$os" --env "power=$power" "$@" || failed=$?
[ $failed -le 1 ] || exit $failed   # 1: some runs failed; more: it did not run
python3 benchmarks/summarize-insitu.py "$results"
echo "$results/summary.md"
exit $failed   # the summary lists the failed runs
