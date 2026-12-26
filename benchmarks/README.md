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
and `--scenarios` narrow the plan. `--display`, given first, runs the `display` scenario instead: it
needs macOS and the engine (Metal), and a display that is on. To summarize existing files again:
`python3 benchmarks/summarize-insitu.py DIR`.

Each run is a new pair of processes, a simulation and a receiver, over shared memory or TCP on
loopback. Every step is published. `--solver` chooses the simulation; both are deterministic, and
`--sweeps` sets the cost of a step:

- `diffusion` (default): a single-threaded 7-point solver on an n³ float volume.
- `flow`: air past a sphere, by lattice Boltzmann (D3Q19, two relaxation times) on all cores, or
  `--threads N`. It publishes the speed; steering changes the inflow and moves the sphere. It competes
  with the TCP sender and the receiver for cores, as a real simulation does. It needs 153 bytes a cell:
  about 20 GiB at 512³, on top of the copies.

`tests/latticeBoltzmannTests.cpp` checks the flow solver against exact flows and the published drag of
a sphere array. It is a realistic load, not a tool for aerodynamics: the sphere is made of whole
cells, and in this tunnel its drag comes out some 10 to 25 % above the usual correlation.

| Scenario | Question |
|---|---|
| `overhead` | How much longer is a step than in the uncoupled run (`none`)? The three take turns within each repetition. The final fields are compared by checksum. |
| `steering` | How long from sending `setSource` until it is applied, until the first snapshot of its revision is received, and until that one is in the store? One request at a time, at a random phase of the step. |
| `slow` | What does a receiver that sleeps after each snapshot do to the simulation's steps? |
| `display` | How long from sending `setSource` until a frame showing it is on the screen, and what do updates cost in frame rate? The receiver (`visutwin-insitu-benchmark-viewer`) draws the newest snapshot as a slice with vsync on. Volumes of 128 MiB and more are uploaded in the background, the previous one drawn meanwhile. |

Over TCP a snapshot is written by a thread of the connection's own, so `send` is only the time to
queue it, and one still waiting when the next comes is dropped. What the writing thread takes from
the solver shows in `compute` and `step`.

| File | One row per |
|---|---|
| `environment.csv` | fact about the machine, compiler, build type, commit and sources |
| `runs.csv` | run: its settings, status, and snapshots sent, received, dropped (sent but never received) and torn (reads thrown away and tried again) |
| `steps.csv` | simulation step: answering requests, compute, serialization, send |
| `snapshots.csv` | snapshot received |
| `steering.csv` | steering request; `frame_ns`, `submitted_ns` and `presented_ns` are 0 outside `display` |
| `frames.csv` | frame drawn in `display`: the snapshot it shows, when it was begun, submitted and presented (0: never), and its phase (`still`: simulation paused, `live`: snapshots arriving) |

Times are `steady_clock` nanoseconds, one clock for all processes; each request checks that it was
sent, applied and answered in that order. The first `warmup` steps of a run are recorded, and left out of
the summary. A run that does not fit in memory or under the TCP message limit is `skipped`, with the
reason. A run during which the machine slept is repeated.

The receiver's 1 ms sleep between polls is part of what is measured, and limits how finely the delay
of small volumes can be resolved. Outside `display` nothing renders: the delay ends in the
`InSituDataStore`.

`presented_ns` is `MTLDrawable.presentedTime`; the panel's own response is not in it. The window stays
on top: leave it uncovered, as macOS does not present a covered one. In `display` every request also
turns a block in the middle of the field black or white. `--check` captures the first frame of each
revision and fails the run unless the block has the right colour, so the revision a frame is counted
for is the one its pixels show. Capturing takes time: do not use the times of a checked run.

### Compared with ParaView Catalyst

`catalyst/` couples the same simulations by ParaView Catalyst 2 and its live link, on Linux. It needs
an unpacked ParaView binary (tried with 6.0.1, MPI, Linux) and the Catalyst library built from source
(2.0.0; the binary has no headers); with the latter on `CMAKE_PREFIX_PATH` the program
`visutwin-insitu-benchmark-catalyst` is built, and these options add it to the plan:

```bash
visutwin-insitu-benchmark --out DIR --solver flow --sizes 64,128,256 \
    --catalyst build/benchmarks/visutwin-insitu-benchmark-catalyst --paraview PARAVIEW_DIR
```

| Transport | What it does |
|---|---|
| `catalyst` | The whole volume goes to the viewer, as with `shm` and `tcp`. |
| `catalyst-slice` | The simulation cuts a slice, and only that goes to the viewer. |
| `catalyst-early` | As `catalyst`, but the viewer hands over a change at once. ParaView itself does so after the next step's data. Steering only. |

What to know when reading the numbers:

- At each step the simulation waits for the viewer's answer, so `send` includes the viewer. The
  viewer here polls without a pause; the ParaView application polls every 100 ms.
- Catalyst does not say which change a step contains. The simulation adds the number of the last
  request to the data itself.
- *received* and *stored* are one moment, when ParaView announces the new data. *poll* is the time to
  read the parameters back.
- `display` draws off screen, and *submitted* is when that frame was finished. It is not on a screen,
  so it does not compare with *presented* on macOS.
- `--check` also compares the last volume or slice that arrived with the simulation's.
