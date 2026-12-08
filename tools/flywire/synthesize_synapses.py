#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
"""
synthesize_synapses.py — generate FlyWire-shaped synthetic synapse data.

Produces a CSV with the same columns as the FlyWire Codex synapse table so the
preprocessor pipeline (synapses_to_field.py) can be tested end-to-end without
requiring CAVE auth or a multi-GB download.

Output schema (matches FlyWire Codex `synapses` export):
    pre_root_id, post_root_id, pre_x, pre_y, pre_z, post_x, post_y, post_z, syn_count

The geometry mimics the *central complex* region: a roughly toroidal arrangement
of ~10 columnar neurons projecting through a ring (ellipsoid body), with
secondary tangential projections. This produces a vector field with a real
topology — vortex-like recirculation through the ring — so the streamline
pipeline has something interpretable to render. Coordinates are in nanometers
(EM space), matching FlyWire convention.

Spike-mode defaults: 200k synapses, ~12 neurons. Tunable via CLI.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# Approximate FlyWire EM space bounding box for the central complex (nm).
# Real CX bbox is ~(350,000, 200,000, 80,000) → (550,000, 350,000, 200,000).
CX_BBOX_MIN = np.array([350_000.0, 200_000.0,  80_000.0], dtype=np.float64)
CX_BBOX_MAX = np.array([550_000.0, 350_000.0, 200_000.0], dtype=np.float64)


@dataclass
class NeuronTemplate:
    """A single procedurally-generated neuron skeleton.

    The neuron is sampled as an ordered list of points along its axis. Synapses
    are placed on adjacent point pairs: pre = point[i], post = point[i+1].
    The directionality of (post - pre) defines the local 'flow' direction in
    the rasterized vector field.
    """
    root_id: int
    points: np.ndarray  # (N, 3) float64, in nm
    # Whether this neuron is columnar (radial through ring) or tangential.
    kind: str  # "columnar" | "tangential"


def make_columnar_neuron(root_id: int, theta: float, rng: np.random.Generator) -> NeuronTemplate:
    """A neuron projecting radially inward through the ring, then up.

    Geometry: starts at a point on a ring of radius R_outer in the XY plane
    centered on the CX bbox, sweeps inward to the center, then projects upward
    along Z. Adds Gaussian jitter so synapses don't all colocate.
    """
    center = (CX_BBOX_MIN + CX_BBOX_MAX) * 0.5
    extent = CX_BBOX_MAX - CX_BBOX_MIN
    r_outer = 0.40 * min(extent[0], extent[1])
    r_inner = 0.05 * min(extent[0], extent[1])

    # Radial inward sweep (XY plane), 40 samples
    n_radial = 40
    radii = np.linspace(r_outer, r_inner, n_radial)
    radial_pts = np.stack([
        center[0] + radii * math.cos(theta),
        center[1] + radii * math.sin(theta),
        np.full(n_radial, center[2] - 0.30 * extent[2]),
    ], axis=1)

    # Upward projection (Z axis), 40 samples
    n_up = 40
    up_pts = np.stack([
        np.full(n_up, center[0] + r_inner * math.cos(theta) * 0.3),
        np.full(n_up, center[1] + r_inner * math.sin(theta) * 0.3),
        np.linspace(center[2] - 0.30 * extent[2], center[2] + 0.30 * extent[2], n_up),
    ], axis=1)

    pts = np.concatenate([radial_pts, up_pts], axis=0)
    # Jitter: 1500 nm std (~typical neurite radius scale)
    pts += rng.normal(0.0, 1500.0, size=pts.shape)
    return NeuronTemplate(root_id=root_id, points=pts, kind="columnar")


def make_tangential_neuron(root_id: int, z_frac: float, rng: np.random.Generator) -> NeuronTemplate:
    """A neuron sweeping circumferentially around the ring at a given Z slice."""
    center = (CX_BBOX_MIN + CX_BBOX_MAX) * 0.5
    extent = CX_BBOX_MAX - CX_BBOX_MIN
    r = 0.25 * min(extent[0], extent[1])
    z = CX_BBOX_MIN[2] + z_frac * extent[2]

    n = 80
    thetas = np.linspace(0.0, 2.0 * math.pi, n)
    pts = np.stack([
        center[0] + r * np.cos(thetas),
        center[1] + r * np.sin(thetas),
        np.full(n, z),
    ], axis=1)
    pts += rng.normal(0.0, 2000.0, size=pts.shape)
    return NeuronTemplate(root_id=root_id, points=pts, kind="tangential")


def build_neurons(n_columnar: int, n_tangential: int, rng: np.random.Generator) -> list[NeuronTemplate]:
    neurons: list[NeuronTemplate] = []
    next_id = 720_575_940_000_000_000  # FlyWire-style 18-digit root_id

    for i in range(n_columnar):
        theta = 2.0 * math.pi * i / max(1, n_columnar)
        neurons.append(make_columnar_neuron(next_id + i, theta, rng))

    base = next_id + n_columnar
    for j in range(n_tangential):
        z_frac = (j + 0.5) / max(1, n_tangential)
        neurons.append(make_tangential_neuron(base + j, z_frac, rng))

    return neurons


def emit_synapses(
    neurons: list[NeuronTemplate],
    target_count: int,
    out_path: Path,
    rng: np.random.Generator,
) -> int:
    """Sample target_count synapses across the neurons and write CSV.

    Each synapse is a directed pair (pre → post) on a randomly chosen segment
    of a randomly chosen neuron. syn_count is sampled from a small Poisson so
    repeated contacts get higher weight.
    """
    if not neurons:
        raise ValueError("No neurons to sample from")

    weights = np.array([len(n.points) - 1 for n in neurons], dtype=np.float64)
    weights /= weights.sum()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "pre_root_id", "post_root_id",
            "pre_x", "pre_y", "pre_z",
            "post_x", "post_y", "post_z",
            "syn_count",
        ])

        # Sample in chunks for speed
        chunk = 50_000
        remaining = target_count
        while remaining > 0:
            n = min(chunk, remaining)
            neuron_idx = rng.choice(len(neurons), size=n, p=weights)
            for k in range(n):
                neu = neurons[neuron_idx[k]]
                seg_max = len(neu.points) - 1
                seg = rng.integers(0, seg_max)
                pre = neu.points[seg]
                post = neu.points[seg + 1]
                # Synapses connect to a partner neuron; for the synthetic field
                # what matters is the (pre, post) displacement, so we keep the
                # post position but assign a different root_id partner.
                partner_idx = (neuron_idx[k] + 1 + rng.integers(0, max(1, len(neurons) - 1))) % len(neurons)
                syn_count = int(rng.poisson(2.0)) + 1
                w.writerow([
                    neu.root_id,
                    neurons[partner_idx].root_id,
                    f"{pre[0]:.1f}", f"{pre[1]:.1f}", f"{pre[2]:.1f}",
                    f"{post[0]:.1f}", f"{post[1]:.1f}", f"{post[2]:.1f}",
                    syn_count,
                ])
                written += 1
            remaining -= n
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/flywire/synapses_synthetic.csv"),
                   help="Output CSV path (default: data/flywire/synapses_synthetic.csv)")
    p.add_argument("--count", type=int, default=200_000,
                   help="Number of synapses to generate (default: 200,000)")
    p.add_argument("--columnar", type=int, default=8, help="Columnar neuron count")
    p.add_argument("--tangential", type=int, default=4, help="Tangential neuron count")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    neurons = build_neurons(args.columnar, args.tangential, rng)
    print(f"[synthesize] {len(neurons)} neurons "
          f"({args.columnar} columnar, {args.tangential} tangential)", file=sys.stderr)

    written = emit_synapses(neurons, args.count, args.out, rng)
    print(f"[synthesize] wrote {written:,} synapses → {args.out}", file=sys.stderr)
    print(f"[synthesize] bbox (nm): "
          f"{CX_BBOX_MIN.tolist()} → {CX_BBOX_MAX.tolist()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
