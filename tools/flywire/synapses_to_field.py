#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
"""
synapses_to_field.py — rasterize a FlyWire synapse table into a 3D vector field.

Supports two input schemas, auto-detected from the CSV header:

  1. SYNTHETIC (from synthesize_synapses.py):
       pre_x,pre_y,pre_z,post_x,post_y,post_z,syn_count
     Each row has an explicit pre→post displacement. Direction is
     per-synapse; weight is syn_count.

  2. FLYWIRE CODEX (from codex.flywire.ai "Synapse Coordinates" export):
       pre_root_id,post_root_id,x,y,z
     Each row is ONE synaptic cleft at position (x,y,z). Rows share
     (pre_root_id, post_root_id) via forward-fill: continuation rows
     have blank root_ids and belong to the pair from the previous
     non-blank row. We derive direction per-synapse from per-neuron
     centroids (see below).

Direction derivation for FlyWire Codex:
    For each neuron N:
        pre_centroid(N)  = mean xyz of synapses where N is presynaptic
        post_centroid(N) = mean xyz of synapses where N is postsynaptic
    For neurons with many partners these are spatially distinct (axon
    terminal vs dendrite regions). For a synapse in connection (A, B)
    at position S:
        direction(S) = post_centroid(B) - pre_centroid(A)
    This gives the global flow direction "from A's output region to B's
    input region" at the synapse location.

Output: A binary `.vf3` file readable by viz/loaders/flywireFieldLoader.h.
See that header for the format spec.

Two channels are written (format v2):

  vector   the mean unit direction of synaptic communication per voxel.
           Magnitude is a coherence measure in [0,1], NOT a density — the
           per-voxel normalization divides the synapse count out.
  density  the summed synapse weight deposited per voxel, smoothed with the
           same kernel and normalized to [0,1]. This is the channel the
           renderer's anatomical envelope isosurface is extracted from.

Pass --no-density to write a vector-only file.

Usage:
    # Real FlyWire whole-brain, 256³ grid
    python3 synapses_to_field.py --in synapse_coordinates.csv.gz \
                                 --out whole_brain_256.vf3 --dim 256 --sigma 1.5

    # Crop to central complex
    python3 synapses_to_field.py --in synapse_coordinates.csv.gz \
                                 --bbox-min 350000,200000,80000 \
                                 --bbox-max 550000,350000,200000 \
                                 --out cx_256.vf3 --dim 256

    # Synthetic data (backwards compatible)
    python3 synapses_to_field.py --in synapses_synthetic.csv \
                                 --out cx_field_128.vf3 --dim 128
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


VF3_MAGIC = b"VF3D"
VF3_VERSION = 2
VF3_FLAG_HAS_DENSITY = 1 << 0


# ── schema detection ──────────────────────────────────────────────────────

SYNTHETIC_COLS = {"pre_x", "pre_y", "pre_z", "post_x", "post_y", "post_z"}
FLYWIRE_COLS = {"pre_root_id", "post_root_id", "x", "y", "z"}


def detect_schema(columns: set[str]) -> str:
    if SYNTHETIC_COLS.issubset(columns):
        return "synthetic"
    if FLYWIRE_COLS.issubset(columns):
        return "flywire"
    raise ValueError(
        f"Unrecognized schema. Columns: {sorted(columns)}\n"
        f"Expected either synthetic ({sorted(SYNTHETIC_COLS)}) "
        f"or FlyWire Codex ({sorted(FLYWIRE_COLS)})."
    )


# ── loading ────────────────────────────────────────────────────────────────


def load_synthetic(path: Path) -> tuple[pd.DataFrame, str]:
    t0 = time.time()
    df = pd.read_csv(
        path,
        usecols=list(SYNTHETIC_COLS | {"syn_count"}),
        dtype={
            "pre_x": np.float64, "pre_y": np.float64, "pre_z": np.float64,
            "post_x": np.float64, "post_y": np.float64, "post_z": np.float64,
            "syn_count": np.float32,
        },
    )
    print(f"[preprocess] loaded {len(df):,} synthetic synapses in {time.time()-t0:.2f}s",
          file=sys.stderr)
    return df, "synthetic"


def load_flywire(path: Path) -> tuple[pd.DataFrame, str]:
    """Load a FlyWire Codex synapse_coordinates.csv(.gz).

    Handles forward-fill encoding: continuation rows have blank
    pre_root_id/post_root_id and inherit from the previous non-blank row.
    """
    t0 = time.time()
    # Read root_ids as nullable int (Int64) so blanks survive as NA, then ffill.
    df = pd.read_csv(
        path,
        usecols=["pre_root_id", "post_root_id", "x", "y", "z"],
        dtype={
            "pre_root_id": "Int64",
            "post_root_id": "Int64",
            "x": np.float64, "y": np.float64, "z": np.float64,
        },
    )
    print(f"[preprocess] loaded {len(df):,} FlyWire rows in {time.time()-t0:.2f}s",
          file=sys.stderr)

    t0 = time.time()
    df[["pre_root_id", "post_root_id"]] = df[["pre_root_id", "post_root_id"]].ffill()
    n_before = len(df)
    df = df.dropna(subset=["pre_root_id", "post_root_id"]).copy()
    n_dropped = n_before - len(df)
    if n_dropped:
        print(f"[preprocess] dropped {n_dropped:,} rows with no pre/post "
              f"(file starts with a continuation row?)", file=sys.stderr)
    df["pre_root_id"] = df["pre_root_id"].astype(np.int64)
    df["post_root_id"] = df["post_root_id"].astype(np.int64)
    print(f"[preprocess] forward-fill + coerce in {time.time()-t0:.2f}s",
          file=sys.stderr)
    print(f"[preprocess] {df['pre_root_id'].nunique():,} unique pre-neurons, "
          f"{df['post_root_id'].nunique():,} unique post-neurons", file=sys.stderr)

    return df, "flywire"


def load_synapses(path: Path) -> tuple[pd.DataFrame, str]:
    # Peek at header to decide which loader to use.
    header_df = pd.read_csv(path, nrows=0)
    schema = detect_schema(set(header_df.columns))
    print(f"[preprocess] schema detected: {schema}", file=sys.stderr)
    if schema == "synthetic":
        return load_synthetic(path)
    return load_flywire(path)


# ── bbox filter ────────────────────────────────────────────────────────────


def apply_bbox(
    df: pd.DataFrame, schema: str, bmin: np.ndarray, bmax: np.ndarray
) -> pd.DataFrame:
    if schema == "synthetic":
        # Midpoint inside bbox.
        mx = 0.5 * (df["pre_x"] + df["post_x"])
        my = 0.5 * (df["pre_y"] + df["post_y"])
        mz = 0.5 * (df["pre_z"] + df["post_z"])
    else:  # flywire
        mx, my, mz = df["x"], df["y"], df["z"]

    mask = (
        (mx >= bmin[0]) & (mx <= bmax[0]) &
        (my >= bmin[1]) & (my <= bmax[1]) &
        (mz >= bmin[2]) & (mz <= bmax[2])
    )
    n_before = len(df)
    df = df.loc[mask].copy()
    print(f"[preprocess] bbox filter: {n_before:,} → {len(df):,} rows "
          f"({100.0 * len(df) / max(1, n_before):.1f}%)", file=sys.stderr)
    return df


# ── direction derivation ───────────────────────────────────────────────────


def extract_pos_dir_weight(
    df: pd.DataFrame, schema: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (positions, directions, weights), all shape (N, 3) or (N,).

    Positions are where to splat; directions are the local flow vector at
    that position; weights multiply the contribution.
    """
    if schema == "synthetic":
        pre = df[["pre_x", "pre_y", "pre_z"]].to_numpy(dtype=np.float64)
        post = df[["post_x", "post_y", "post_z"]].to_numpy(dtype=np.float64)
        positions = 0.5 * (pre + post)
        directions = post - pre
        weights = df["syn_count"].to_numpy(dtype=np.float32)
        return positions, directions, weights

    # FlyWire: derive direction per synapse from per-neuron centroids.
    t0 = time.time()
    pre_centroid = df.groupby("pre_root_id")[["x", "y", "z"]].mean()
    post_centroid = df.groupby("post_root_id")[["x", "y", "z"]].mean()
    print(f"[preprocess] per-neuron centroids computed in {time.time()-t0:.2f}s "
          f"({len(pre_centroid):,} pre, {len(post_centroid):,} post)",
          file=sys.stderr)

    t0 = time.time()
    src = pre_centroid.reindex(df["pre_root_id"].values).to_numpy(dtype=np.float64)
    dst = post_centroid.reindex(df["post_root_id"].values).to_numpy(dtype=np.float64)
    print(f"[preprocess] per-synapse centroid lookup in {time.time()-t0:.2f}s",
          file=sys.stderr)

    positions = df[["x", "y", "z"]].to_numpy(dtype=np.float64)

    # A neuron that appears only as pre (never as post) or vice versa will
    # have NaN on one side. Fall back to the synapse position itself, which
    # yields a zero-direction contribution (dropped by the normalization).
    nan_src = np.isnan(src).any(axis=1)
    nan_dst = np.isnan(dst).any(axis=1)
    if nan_src.any():
        src[nan_src] = positions[nan_src]
        print(f"[preprocess] {nan_src.sum():,} synapses with no post-centroid "
              f"for their pre-neuron (sensory-only?); using synapse position",
              file=sys.stderr)
    if nan_dst.any():
        dst[nan_dst] = positions[nan_dst]
        print(f"[preprocess] {nan_dst.sum():,} synapses with no post-centroid "
              f"for their post-neuron (motor-only?); using synapse position",
              file=sys.stderr)

    directions = dst - src
    weights = np.ones(len(df), dtype=np.float32)
    return positions, directions, weights


# ── bbox & rasterization ──────────────────────────────────────────────────


def compute_bbox(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bbox_min = positions.min(axis=0)
    bbox_max = positions.max(axis=0)
    span = bbox_max - bbox_min
    bbox_min -= 0.05 * span
    bbox_max += 0.05 * span
    return bbox_min, bbox_max


def rasterize(
    positions: np.ndarray,
    directions: np.ndarray,
    weights: np.ndarray,
    dims: tuple[int, int, int],
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    sigma_voxels: float,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Splat synapses into a direction field and a density field.

    Returns (field, raw_max_magnitude, density, raw_max_density).

    The two outputs answer different questions and must not be confused:

      field[z,y,x]   weighted MEAN UNIT DIRECTION of the synapses in that
                     voxel. Its magnitude is a *coherence* measure in [0,1]
                     (1 = every synapse there points the same way), and it
                     is explicitly density-free: the division by weight_map
                     below cancels the synapse count out. A lone isolated
                     synapse scores 1.0, a dense neuropil with mixed
                     directions scores ~0.2.

      density[z,y,x] summed synapse weight actually deposited in that voxel
                     — the real occupancy/density signal. This is what an
                     anatomical "how much tissue is here" envelope needs.
    """
    dx, dy, dz = dims
    span = bbox_max - bbox_min

    # Unit-direction × weight
    seg_len = np.linalg.norm(directions, axis=1, keepdims=True)
    seg_len = np.where(seg_len > 0.0, seg_len, 1.0)
    unit_dir = directions / seg_len
    weighted_vec = unit_dir * weights[:, None]

    vox = (positions - bbox_min) / span * np.array(
        [dx - 1, dy - 1, dz - 1], dtype=np.float64
    )
    ix0 = np.floor(vox).astype(np.int64)
    f = (vox - ix0).astype(np.float32)

    ix0[:, 0] = np.clip(ix0[:, 0], 0, dx - 2)
    ix0[:, 1] = np.clip(ix0[:, 1], 0, dy - 2)
    ix0[:, 2] = np.clip(ix0[:, 2], 0, dz - 2)
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]

    field = np.zeros((dz, dy, dx, 3), dtype=np.float32)
    weight_map = np.zeros((dz, dy, dx), dtype=np.float32)

    print(f"[preprocess] scattering {len(positions):,} synapses into "
          f"{dx}×{dy}×{dz} grid …", file=sys.stderr)
    t0 = time.time()
    for ox in (0, 1):
        wx = fx if ox == 1 else (1.0 - fx)
        for oy in (0, 1):
            wy = fy if oy == 1 else (1.0 - fy)
            for oz in (0, 1):
                wz = fz if oz == 1 else (1.0 - fz)
                w = (wx * wy * wz).astype(np.float32)
                tx = ix0[:, 0] + ox
                ty = ix0[:, 1] + oy
                tz = ix0[:, 2] + oz
                np.add.at(field, (tz, ty, tx, 0),
                          weighted_vec[:, 0].astype(np.float32) * w)
                np.add.at(field, (tz, ty, tx, 1),
                          weighted_vec[:, 1].astype(np.float32) * w)
                np.add.at(field, (tz, ty, tx, 2),
                          weighted_vec[:, 2].astype(np.float32) * w)
                np.add.at(weight_map, (tz, ty, tx), w * weights.astype(np.float32))
    print(f"[preprocess] scatter done in {time.time()-t0:.2f}s", file=sys.stderr)

    # Keep the splatted weight map BEFORE it is used as a divisor — it is the
    # synapse-density channel. Dividing the direction field by it is what makes
    # `field` a mean direction rather than a density-weighted sum, so density
    # has to be captured here or it is gone for good.
    density = weight_map.copy()

    safe_w = np.where(weight_map > 0.0, weight_map, 1.0)
    field /= safe_w[..., None]

    if sigma_voxels > 0.0:
        t0 = time.time()
        for c in range(3):
            field[..., c] = gaussian_filter(field[..., c], sigma=sigma_voxels, mode="nearest")
        # Smooth density with the same kernel so the two channels stay
        # registered and the extracted isosurface is not voxel-noisy.
        density = gaussian_filter(density, sigma=sigma_voxels, mode="nearest")
        print(f"[preprocess] gaussian σ={sigma_voxels} done in {time.time()-t0:.2f}s",
              file=sys.stderr)

    mag = np.linalg.norm(field, axis=-1)
    raw_max = float(mag.max())
    if raw_max > 0.0:
        field /= raw_max

    # Normalize density to [0,1] as well. Isovalues are picked by quantile
    # downstream, which is scale-invariant, but a bounded range keeps the
    # stored values interpretable and the float range sane.
    raw_max_density = float(density.max())
    if raw_max_density > 0.0:
        density /= raw_max_density

    occupied = float((density > 0.0).mean())
    print(f"[preprocess] density: raw max {raw_max_density:.4g} synapse-weight "
          f"per voxel, {100.0 * occupied:.1f}% of voxels occupied",
          file=sys.stderr)

    return field, raw_max, density.astype(np.float32), raw_max_density


def normalize_domain(bbox_min: np.ndarray, bbox_max: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    span = bbox_max - bbox_min
    longest = float(span.max())
    if longest <= 0.0:
        longest = 1.0
    s = 2.0 / longest
    half = 0.5 * span * s
    return -half.astype(np.float32), half.astype(np.float32)


def write_vf3(
    out_path: Path,
    field: np.ndarray,
    domain_min: np.ndarray,
    domain_max: np.ndarray,
    raw_max: float,
    density: np.ndarray | None = None,
    raw_max_density: float = 0.0,
) -> None:
    dz, dy, dx, _ = field.shape
    flags = VF3_FLAG_HAS_DENSITY if density is not None else 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(VF3_MAGIC)
        f.write(struct.pack("<I", VF3_VERSION))
        f.write(struct.pack("<iii", dx, dy, dz))
        f.write(struct.pack("<fff", *domain_min.astype(np.float32).tolist()))
        f.write(struct.pack("<fff", *domain_max.astype(np.float32).tolist()))
        f.write(struct.pack("<f", float(raw_max)))
        f.write(struct.pack("<I", flags))
        f.write(field.astype(np.float32).tobytes(order="C"))
        if density is not None:
            if density.shape != (dz, dy, dx):
                raise ValueError(
                    f"density shape {density.shape} != field shape {(dz, dy, dx)}")
            f.write(struct.pack("<f", float(raw_max_density)))
            f.write(density.astype(np.float32).tobytes(order="C"))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[preprocess] wrote {dx}×{dy}×{dz} vector field"
          f"{' + density channel' if density is not None else ''} "
          f"({size_mb:.1f} MB) → {out_path}", file=sys.stderr)


def parse_xyz(s: str) -> np.ndarray:
    parts = [float(x) for x in s.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"Expected 'x,y,z', got {s!r}")
    return np.array(parts, dtype=np.float64)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="in_path", type=Path, required=True,
                   help="Input synapse CSV (.csv or .csv.gz)")
    p.add_argument("--out", type=Path, required=True, help="Output .vf3 path")
    p.add_argument("--dim", type=int, default=128,
                   help="Grid dimension (uniform cube; default 128)")
    p.add_argument("--sigma", type=float, default=1.5,
                   help="Gaussian smoothing σ in voxels (default 1.5)")
    p.add_argument("--bbox-min", type=parse_xyz, default=None,
                   help="Filter synapses to bbox min (x,y,z in data coords)")
    p.add_argument("--bbox-max", type=parse_xyz, default=None,
                   help="Filter synapses to bbox max (x,y,z in data coords)")
    p.add_argument("--no-density", action="store_true",
                   help="Omit the synapse-density channel (writes a smaller "
                        "file; the density envelope overlay is then unavailable)")
    args = p.parse_args(argv)

    df, schema = load_synapses(args.in_path)

    if args.bbox_min is not None or args.bbox_max is not None:
        if args.bbox_min is None or args.bbox_max is None:
            raise SystemExit("--bbox-min and --bbox-max must both be given")
        df = apply_bbox(df, schema, args.bbox_min, args.bbox_max)
        if df.empty:
            raise SystemExit("bbox filter left zero synapses")

    positions, directions, weights = extract_pos_dir_weight(df, schema)
    print(f"[preprocess] positions range: x {positions[:,0].min():.0f}..{positions[:,0].max():.0f}, "
          f"y {positions[:,1].min():.0f}..{positions[:,1].max():.0f}, "
          f"z {positions[:,2].min():.0f}..{positions[:,2].max():.0f}", file=sys.stderr)

    bbox_min, bbox_max = compute_bbox(positions)
    print(f"[preprocess] bbox = {bbox_min.tolist()} → {bbox_max.tolist()}",
          file=sys.stderr)

    dims = (args.dim, args.dim, args.dim)
    field, raw_max, density, raw_max_density = rasterize(
        positions, directions, weights, dims, bbox_min, bbox_max, args.sigma)
    print(f"[preprocess] raw max ‖V‖ before normalization: {raw_max:.4g}",
          file=sys.stderr)

    dmin, dmax = normalize_domain(bbox_min, bbox_max)
    print(f"[preprocess] world domain = {dmin.tolist()} → {dmax.tolist()}",
          file=sys.stderr)

    write_vf3(args.out, field, dmin, dmax, raw_max,
              density=None if args.no_density else density,
              raw_max_density=raw_max_density)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
