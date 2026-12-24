# Benchmarks

## In-situ coupling (`visutwin-insitu-benchmark`)

What coupling costs a simulation, and how long a steering change takes to come back in a snapshot.
It links only `visutwin::viz-insitu`. One command builds it in Release, runs the whole plan
and writes the CSV files and `summary.md` to `benchmarks/results/<date>-<commit>/`:

```bash
benchmarks/run-insitu.sh
```

It needs `VCPKG_ROOT`, about 5 GiB of free memory for 512³, and a machine that is plugged in, awake
(lid open) and otherwise idle. `--quick` only checks that it runs; `--sizes`, `--sweeps`, `--reps`
and `--scenarios` narrow the plan. To summarize existing files again:
`python3 benchmarks/summarize-insitu.py DIR`.

Each run is a new pair of processes, a simulation and a receiver, over shared memory or TCP on
loopback. The simulation is a deterministic single-threaded 7-point diffusion solver on an n³ float
volume; its step cost is set by the number of sweeps per step, and every step is published.

| Scenario | Question |
|---|---|
| `overhead` | How much longer is a step than in the uncoupled run (`none`)? The three take turns within each repetition. The final fields are compared by checksum. |
| `steering` | How long from sending `setSource` until it is applied, until the first snapshot of its revision is received, and until that one is in the store? One request at a time, at a random phase of the step. |
| `slow` | What does a receiver that sleeps after each snapshot do to the simulation's steps? |

Over TCP a snapshot is written by a thread of the connection's own, so `send` is only the time to
queue it, and one still waiting when the next comes is dropped. What the writing thread takes from
the solver shows in `compute` and `step`.

| File | One row per |
|---|---|
| `environment.csv` | fact about the machine, compiler, build type, commit and sources |
| `runs.csv` | run: its settings, status, and snapshots sent, received, dropped (sent but never received) and torn (reads thrown away and tried again) |
| `steps.csv` | simulation step: answering requests, compute, serialization, send |
| `snapshots.csv` | snapshot received |
| `steering.csv` | steering request |

Times are `steady_clock` nanoseconds, one clock for all processes; each request checks that it was
sent, applied and answered in that order. The first `warmup` steps of a run are recorded, and left out of
the summary. A run that does not fit in memory or under the TCP message limit is `skipped`, with the
reason. A run during which the machine slept is repeated.

The receiver's 1 ms sleep between polls is part of what is measured, and limits how finely the delay
of small volumes can be resolved. Nothing here renders: the delay ends in the `InSituDataStore`.
