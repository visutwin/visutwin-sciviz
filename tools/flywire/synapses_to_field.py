#!/usr/bin/env python3
"""
synapses_to_field.py — rasterize a FlyWire synapse table into a 3D vector field.

Input: CSV with columns (pre_x, pre_y, pre_z, post_x, post_y, post_z, syn_count).
       Same schema produced by `synthesize_synapses.py` and matching the FlyWire
       Codex `synapses` export. Real FlyWire data can be substituted directly.

Output: A binary `.vf3` file readable by viz/loaders/flywireFieldLoader.h. The
        format is intentionally trivial — a header followed by raw float32 Vec3
        voxel data in the same row-major (x fastest) order used by
        `vis::VectorField3D`.

Method:
    For each synapse i, treat the segment pre→post as a directed
    displacement weighted by syn_count. Splat (midpoint, syn_count·direction)
    into a 3D grid via trilinear scatter. After scattering all synapses,
    Gaussian-smooth the vector field (σ tunable, default 1.5 voxels) and
    rescale the magnitude so max ‖V‖ ≈ 1.0.

This produces a smooth, divergence-bearing flow field where the direction at
each voxel is the locally-weighted mean signal-flow direction implied by the
connectome geometry. It is a *visualization metaphor*, not a biophysical
model — it makes the connectome's spatial topology integrable by the
existing streamline tracer.

The output domain is normalized to [-1, 1]³ on the longest axis (others
scaled proportionally) so the field drops into the existing tornado-style
camera/scene without further tuning.

.vf3 binary layout (little-endian):
    char[4]   magic = "VF3D"
    uint32    version = 1
    int32     dimX
    int32     dimY
    int32     dimZ
    float32   domainMinX, domainMinY, domainMinZ
    float32   domainMaxX, domainMaxY, domainMaxZ
    float32   maxMagnitude        (pre-normalization, for diagnostics)
    uint32    reserved = 0
    float32   data[dimZ][dimY][dimX][3]   row-major; x varies fastest

Total header: 4 + 4 + 12 + 12 + 12 + 4 + 4 = 52 bytes.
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
VF3_VERSION = 1


def load_synapses(csv_path: Path) -> pd.DataFrame:
    t0 = time.time()
    df = pd.read_csv(
        csv_path,
        usecols=["pre_x", "pre_y", "pre_z", "post_x", "post_y", "post_z", "syn_count"],
        dtype={
            "pre_x": np.float64, "pre_y": np.float64, "pre_z": np.float64,
            "post_x": np.float64, "post_y": np.float64, "post_z": np.float64,
            "syn_count": np.float32,
        },
    )
    print(f"[preprocess] loaded {len(df):,} synapses in {time.time()-t0:.2f}s",
          file=sys.stderr)
    return df


def compute_bbox(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    pre = df[["pre_x", "pre_y", "pre_z"]].to_numpy()
    post = df[["post_x", "post_y", "post_z"]].to_numpy()
    all_pts = np.concatenate([pre, post], axis=0)
    bbox_min = all_pts.min(axis=0)
    bbox_max = all_pts.max(axis=0)
    # Pad 5% so points near the boundary still get full splat coverage
    span = bbox_max - bbox_min
    bbox_min -= 0.05 * span
    bbox_max += 0.05 * span
    return bbox_min, bbox_max


def rasterize(
    df: pd.DataFrame,
    dims: tuple[int, int, int],
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    sigma_voxels: float,
) -> tuple[np.ndarray, float]:
    """Scatter synapses into a 3D vector field, then smooth.

    Returns (field, raw_max_magnitude_before_normalization).
    field shape: (dimZ, dimY, dimX, 3), float32, normalized to max ‖V‖ ≈ 1.
    """
    dx, dy, dz = dims
    span = bbox_max - bbox_min

    pre = df[["pre_x", "pre_y", "pre_z"]].to_numpy()
    post = df[["post_x", "post_y", "post_z"]].to_numpy()
    syn_count = df["syn_count"].to_numpy(dtype=np.float32)

    midpoint = 0.5 * (pre + post)
    direction = post - pre
    # Normalize direction to unit, then weight by syn_count so synapse count
    # acts as a magnitude vote rather than a length-of-segment vote.
    seg_len = np.linalg.norm(direction, axis=1, keepdims=True)
    seg_len = np.where(seg_len > 0.0, seg_len, 1.0)
    unit_dir = direction / seg_len
    weighted_vec = unit_dir * syn_count[:, None]

    # Continuous voxel coordinates of midpoints
    vox = (midpoint - bbox_min) / span * (np.array([dx - 1, dy - 1, dz - 1], dtype=np.float64))
    ix0 = np.floor(vox).astype(np.int64)
    f = (vox - ix0).astype(np.float32)

    # Clip to valid trilinear range
    ix0[:, 0] = np.clip(ix0[:, 0], 0, dx - 2)
    ix0[:, 1] = np.clip(ix0[:, 1], 0, dy - 2)
    ix0[:, 2] = np.clip(ix0[:, 2], 0, dz - 2)
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]

    field = np.zeros((dz, dy, dx, 3), dtype=np.float32)
    weight = np.zeros((dz, dy, dx), dtype=np.float32)

    print(f"[preprocess] scattering into {dx}×{dy}×{dz} grid …", file=sys.stderr)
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
                # Vector contribution
                np.add.at(field, (tz, ty, tx, 0), weighted_vec[:, 0].astype(np.float32) * w)
                np.add.at(field, (tz, ty, tx, 1), weighted_vec[:, 1].astype(np.float32) * w)
                np.add.at(field, (tz, ty, tx, 2), weighted_vec[:, 2].astype(np.float32) * w)
                # Weight contribution (for normalization)
                np.add.at(weight, (tz, ty, tx), w * syn_count.astype(np.float32))
    print(f"[preprocess] scatter done in {time.time()-t0:.2f}s", file=sys.stderr)

    # Mean direction per voxel (avoids high-density regions dominating purely by count)
    safe_w = np.where(weight > 0.0, weight, 1.0)
    field /= safe_w[..., None]

    # Smooth — vector field is sparse, Gaussian blur fills gaps and yields
    # something integrable by an ODE tracer
    if sigma_voxels > 0.0:
        t0 = time.time()
        for c in range(3):
            field[..., c] = gaussian_filter(field[..., c], sigma=sigma_voxels, mode="nearest")
        print(f"[preprocess] gaussian σ={sigma_voxels} done in {time.time()-t0:.2f}s",
              file=sys.stderr)

    mag = np.linalg.norm(field, axis=-1)
    raw_max = float(mag.max())
    if raw_max > 0.0:
        field /= raw_max

    return field, raw_max


def normalize_domain(bbox_min: np.ndarray, bbox_max: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map physical bbox (nm) to engine world domain centered at origin.

    The longest axis spans [-1, 1]; shorter axes are scaled proportionally.
    """
    span = bbox_max - bbox_min
    longest = float(span.max())
    if longest <= 0.0:
        longest = 1.0
    # Scale factor: longest physical extent → 2.0 world units
    s = 2.0 / longest
    half = 0.5 * span * s
    return -half.astype(np.float32), half.astype(np.float32)


def write_vf3(
    out_path: Path,
    field: np.ndarray,
    domain_min: np.ndarray,
    domain_max: np.ndarray,
    raw_max: float,
) -> None:
    dz, dy, dx, _ = field.shape
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(VF3_MAGIC)
        f.write(struct.pack("<I", VF3_VERSION))
        f.write(struct.pack("<iii", dx, dy, dz))
        f.write(struct.pack("<fff", *domain_min.astype(np.float32).tolist()))
        f.write(struct.pack("<fff", *domain_max.astype(np.float32).tolist()))
        f.write(struct.pack("<f", float(raw_max)))
        f.write(struct.pack("<I", 0))
        # Field is (dz, dy, dx, 3); flatten in that order so x varies fastest,
        # exactly matching VectorField3D::index(x, y, z).
        f.write(field.astype(np.float32).tobytes(order="C"))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[preprocess] wrote {dx}×{dy}×{dz} vector field "
          f"({size_mb:.1f} MB) → {out_path}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="in_path", type=Path, required=True,
                   help="Input synapse CSV")
    p.add_argument("--out", type=Path, required=True, help="Output .vf3 path")
    p.add_argument("--dim", type=int, default=128,
                   help="Grid dimension (uniform cube; default 128)")
    p.add_argument("--sigma", type=float, default=1.5,
                   help="Gaussian smoothing σ in voxels (default 1.5)")
    args = p.parse_args(argv)

    df = load_synapses(args.in_path)
    bbox_min, bbox_max = compute_bbox(df)
    print(f"[preprocess] bbox (nm) = {bbox_min.tolist()} → {bbox_max.tolist()}",
          file=sys.stderr)

    dims = (args.dim, args.dim, args.dim)
    field, raw_max = rasterize(df, dims, bbox_min, bbox_max, args.sigma)
    print(f"[preprocess] raw max ‖V‖ before normalization: {raw_max:.4g}",
          file=sys.stderr)

    dmin, dmax = normalize_domain(bbox_min, bbox_max)
    print(f"[preprocess] world domain = {dmin.tolist()} → {dmax.tolist()}",
          file=sys.stderr)

    write_vf3(args.out, field, dmin, dmax, raw_max)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
