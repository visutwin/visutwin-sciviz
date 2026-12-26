#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
"""Summarizes the CSV files of visutwin-insitu-benchmark: summarize-insitu.py DIR writes DIR/summary.md.

Standard library only. Times in ms. Warm-up steps are left out throughout.
"""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def percentile(values, p):
    """Nearest rank: always a value that was measured."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def ms(ns):
    return f"{ns / 1e6:.2f}"


def table(out, header, body):
    out.append("| " + " | ".join(header) + " |")
    out.append("|" + "---|" * len(header))
    out.extend("| " + " | ".join(str(c) for c in row) + " |" for row in body)
    out.append("")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    runs = {r["run"]: r for r in rows(folder / "runs.csv")}
    steps = defaultdict(list)
    for s in rows(folder / "steps.csv"):
        if int(s["step"]) >= int(runs[s["run"]]["warmup"]):
            steps[s["run"]].append({k: int(v) for k, v in s.items()})

    groups = defaultdict(list)
    for r in runs.values():
        if r["status"] == "ok":
            key = (r["scenario"], int(r["n"]), int(r["sweeps"]), int(r["delay_ms"]), r["transport"])
            groups[key].append(r)

    def step_median(run, column):
        return median(s[column] for s in steps[run["run"]])

    def over_runs(group, column):
        """The median over the runs of each run's median step."""
        return median(step_median(r, column) for r in group)

    def counts(group):
        return [sum(int(r[c]) for r in group) for c in ("sent", "received", "dropped", "torn")]

    out = ["# In-situ coupling benchmark", ""]
    table(out, ["", ""], [(r["key"], r["value"]) for r in rows(folder / "environment.csv")])

    out += ["## Simulation overhead", "",
            "Medians over the repetitions of each run's median step, in ms. *Coupling* is the time measured inside the "
            "adaptor (answering requests, serialization, send). *Slowdown* is the whole step against the uncoupled run of "
            "the same repetition: median [min, max].", ""]
    body = []
    for key in sorted(k for k in groups if k[0] == "overhead"):
        _, n, sweeps, _, transport = key
        group = groups[key]
        baseline = {r["rep"]: step_median(r, "total_ns") for r in groups[("overhead", n, sweeps, 0, "none")]}
        slowdowns = [100 * (step_median(r, "total_ns") / baseline[r["rep"]] - 1) for r in group if r["rep"] in baseline]
        coupled = transport != "none"
        if coupled:
            coupling = median(median(s["poll_ns"] + s["serialize_ns"] + s["send_ns"] for s in steps[r["run"]]) for r in group)
        body.append([f"{n}³", sweeps, transport, len(group), ms(over_runs(group, "compute_ns")),
                     ms(over_runs(group, "serialize_ns")) if coupled else "", ms(over_runs(group, "send_ns")) if coupled else "",
                     ms(coupling) if coupled else "", ms(over_runs(group, "total_ns")),
                     f"{median(slowdowns):+.1f}% [{min(slowdowns):+.1f}, {max(slowdowns):+.1f}]" if coupled and slowdowns else "",
                     *(counts(group) if coupled else [""] * 4)])
    table(out, ["volume", "sweeps", "transport", "runs", "compute", "serialize", "send", "coupling", "step", "slowdown",
                "sent", "received", "dropped", "torn"], body)

    out += ["## Steering delay", "",
            "From sending the request to: *applied*, its handler ran in the simulation; *received*, the first snapshot of its "
            "revision left the transport; *stored*, that snapshot is decoded in the InSituDataStore. In ms, over all requests "
            "of all repetitions. *Steps* is the median of stored, in median steps.", ""]
    requests = defaultdict(list)
    for r in rows(folder / "steering.csv"):
        requests[r["run"]].append({k: int(v) for k, v in r.items()})
    body = []
    for key in sorted(k for k in groups if k[0] == "steering"):
        _, n, sweeps, _, transport = key
        all_requests = [q for r in groups[key] for q in requests[r["run"]]]
        step = over_runs(groups[key], "total_ns")
        cells = []
        for column in ("applied_ns", "delivered_ns", "stored_ns"):
            delays = [q[column] - q["sent_ns"] for q in all_requests]
            cells.append(" / ".join(ms(x) for x in (median(delays), percentile(delays, 95), max(delays))))
        stored = median(q["stored_ns"] - q["sent_ns"] for q in all_requests)
        body.append([f"{n}³", sweeps, transport, len(all_requests), ms(step), *cells, f"{stored / step:.2f}", *counts(groups[key])])
    table(out, ["volume", "sweeps", "transport", "requests", "step", "applied: median / p95 / max", "received: median / p95 / max",
                "stored: median / p95 / max", "steps", "sent", "received", "dropped", "torn"], body)

    display = sorted(k for k in groups if k[0] == "display")
    if display:
        frames = defaultdict(list)
        for f in rows(folder / "frames.csv"):
            frames[(f["run"], f["phase"])].append({k: int(v) for k, v in f.items() if k != "phase"})

        out += ["## Steering delay to the screen", "",
                "From sending the request to: *applied* and *stored*, as above; *submitted*, the first frame that shows its "
                "revision and reached the screen was handed to the GPU; *presented*, that frame was on the screen, as Metal "
                "reports it (the panel's own response comes on top). With Catalyst, *submitted* is when ParaView had finished "
                "drawing that frame, off screen. In ms, over all requests of all repetitions.", ""]
        body = []
        for key in display:
            _, n, sweeps, _, transport = key
            all_requests = [q for r in groups[key] for q in requests[r["run"]]]
            cells = []
            for column in ("applied_ns", "stored_ns", "submitted_ns", "presented_ns"):
                delays = [q[column] - q["sent_ns"] for q in all_requests if q[column] > 0]
                cells.append(" / ".join(ms(x) for x in (median(delays), percentile(delays, 95), max(delays))) if delays else "")
            body.append([f"{n}³", sweeps, transport, len(all_requests), ms(over_runs(groups[key], "total_ns")), *cells])
        table(out, ["volume", "sweeps", "transport", "requests", "step", "applied: median / p95 / max", "stored: median / p95 / max",
                    "submitted: median / p95 / max", "presented: median / p95 / max"], body)

        out += ["## Frame rate", "",
                "*Still*: the simulation is paused and the same volume is drawn. *Live*: snapshots arrive. *Interval* is the time "
                "between frames reaching the screen, in ms; *frames/s* is their number over the time they took; *updates/s* "
                "counts those showing a new snapshot; *not shown* are frames drawn that never reached the screen.", ""]
        body = []
        for key in display:
            _, n, sweeps, _, transport = key
            for phase in ("still", "live"):
                intervals, updates, lost = [], 0, 0
                for r in groups[key]:
                    drawn = frames[(r["run"], phase)]
                    shown = [f for f in drawn if f["presented_ns"] > 0]
                    lost += len(drawn) - len(shown)
                    for a, b in zip(shown, shown[1:]):
                        intervals.append(b["presented_ns"] - a["presented_ns"])
                        updates += b["step"] != a["step"]
                if not intervals:
                    continue
                seconds = sum(intervals) / 1e9
                body.append([f"{n}³", sweeps, transport, phase, len(intervals), f"{len(intervals) / seconds:.1f}", f"{updates / seconds:.1f}",
                             " / ".join(ms(x) for x in (median(intervals), percentile(intervals, 95), max(intervals))), lost])
        table(out, ["volume", "sweeps", "transport", "phase", "intervals", "frames/s", "updates/s", "interval: median / p95 / max",
                    "not shown"], body)

    out += ["## Slow receiver", "", "The receiver sleeps after each snapshot. In ms; *max* is the longest single step.", ""]
    body = []
    for key in sorted(k for k in groups if k[0] == "slow"):
        _, n, sweeps, delay, transport = key
        group = groups[key]
        longest = max(s["total_ns"] for r in group for s in steps[r["run"]])
        body.append([f"{n}³", sweeps, delay, transport, len(group), ms(over_runs(group, "compute_ns")), ms(over_runs(group, "send_ns")),
                     ms(over_runs(group, "total_ns")), ms(longest), *counts(group)])
    table(out, ["volume", "sweeps", "delay", "transport", "runs", "compute", "send", "step", "max", "sent", "received", "dropped",
                "torn"], body)

    out += ["## Skipped and failed runs", ""]
    missing = [r for r in runs.values() if r["status"] != "ok"]
    if missing:
        table(out, ["run", "scenario", "volume", "sweeps", "transport", "status", "reason"],
              [(r["run"], r["scenario"], r["n"] + "³", r["sweeps"], r["transport"], r["status"], r["reason"]) for r in missing])
    else:
        out += ["None.", ""]

    (folder / "summary.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
