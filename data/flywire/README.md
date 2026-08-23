# FlyWire data (not in git)

Everything in this directory except this file is generated or downloaded, and is
ignored by git — the raw synapse export is ~300 MB and each preprocessed field
is ~256 MB. Regenerate what you need with the scripts in `tools/flywire/`.

## Synthetic (no download, ~seconds)

Fastest path to a running demo — FlyWire-shaped procedural data, no account or
download needed:

```bash
python3 tools/flywire/synthesize_synapses.py --count 200000 --out data/flywire/synapses_synthetic.csv
python3 tools/flywire/synapses_to_field.py --in data/flywire/synapses_synthetic.csv --out data/flywire/cx_field_128.vf3 --dim 128 --sigma 1.5
```

## Real FlyWire connectome

Put the Codex "Synapse Coordinates" export at
`data/flywire/raw/synapse_coordinates.csv.gz`, then:

```bash
python3 tools/flywire/synapses_to_field.py --in data/flywire/raw/synapse_coordinates.csv.gz --out data/flywire/whole_brain_256.vf3 --dim 256 --sigma 1.5
```

Central-complex crop:

```bash
python3 tools/flywire/synapses_to_field.py --in data/flywire/raw/synapse_coordinates.csv.gz --bbox-min 350000,200000,80000 --bbox-max 550000,350000,200000 --out data/flywire/cx_256.vf3 --dim 256 --sigma 1.5
```

Roughly 25 s per 256³ field on 34 M synapses.

## What the demo picks up

`visutwin-flywire` searches in preference order — `whole_brain_256.vf3`, then
`cx_256.vf3`, then `cx_field_128.vf3` — or takes a path as its first argument.

Fields carry two channels (`.vf3` v2): the flow **vector** field the streamlines
are traced through, and per-voxel synapse **density**, which the translucent
anatomical envelope is extracted from. Files written by an older version of the
preprocessor have no density channel and render without the envelope; the loader
says so at startup.
