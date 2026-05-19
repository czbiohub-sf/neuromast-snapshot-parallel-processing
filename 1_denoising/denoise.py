"""
Step 1 — N2V denoising for a single (fov, timepoint).

Each worker processes one 3-D Z-stack (one FOV, one timepoint, all channels).
Multiple workers may run in parallel; they write to different timepoint slices
of the same per-FOV zarr without conflicting.

Usage:
    python 1_denoising/denoise.py \\
        --working_dir /path/to/experiment --fov 0 --timepoint 5

Input:  working_dir/raw.zarr
Output: working_dir/1_denoising/fov{fov}.zarr  (assembled by combine.py)
"""

import argparse
import sys
from glob import glob
from natsort import natsorted
from pathlib import Path

import numpy as np
import tensorflow as tf
from iohub.ngff import open_ome_zarr
from n2v.models import N2V

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.config_utils import load_config
from utils.zarr_utils import create_fov_zarr_if_needed, get_input_paths

# Allow TF to grow GPU memory incrementally (no-op on CPU-only TF).
for _gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_gpu, True)


def parse_args():
    p = argparse.ArgumentParser(description="N2V denoising — single (fov, timepoint)")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--fov",       type=int, required=True)
    p.add_argument("--timepoint", type=int, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    working_dir = Path(args.working_dir)
    cfg  = load_config(working_dir)
    data = cfg["data"]
    dcfg = cfg["denoising"]

    tmax = 1  # snapshot pipeline: always single timepoint
    if args.timepoint != 0:
        raise ValueError(f"--timepoint {args.timepoint} out of range: snapshot pipeline only supports t=0")

    input_paths = get_input_paths(working_dir / "raw.zarr")
    n_fovs = len(input_paths)
    if args.fov < 0 or args.fov >= n_fovs:
        raise ValueError(f"--fov {args.fov} out of range [0, {n_fovs - 1}]")

    fov = args.fov
    t   = args.timepoint
    Z, Y, X = data["z_slices"], data["y_pixels"], data["x_pixels"]
    C        = data["n_channels"]
    n_tiles  = tuple(dcfg["n_tiles"])

    # Per-FOV output zarr (created once; safe for concurrent workers)
    out_arr = create_fov_zarr_if_needed(
        fov_zarr_path  = working_dir / "1_denoising" / f"fov{fov}.zarr",
        tmax           = tmax,
        n_channels     = C,
        zyx_shape      = (Z, Y, X),
        dtype          = np.float32,
        channel_names  = data["channel_names"],
        voxel_size_zyx = data["voxel_size_zyx"],
    )

    # Load model
    pipeline_dir = Path(__file__).resolve().parents[1]
    model_dir = pipeline_dir / dcfg["model_dir"]
    model = N2V(config=None, name=model_dir.name, basedir=str(model_dir.parent))

    # Denoise all channels for this timepoint
    print(f"Denoising FOV {fov}  t={t}")
    with open_ome_zarr(input_paths[fov]) as src:
        for c in range(C):
            stack    = src.data[t, c]
            denoised = model.predict(stack, axes="ZYX", n_tiles=n_tiles)
            out_arr[t, c] = denoised
            print(f"  FOV {fov}  t={t}  c={c}  done")

    print(f"FOV {fov}  t={t}  denoising complete.")


if __name__ == "__main__":
    main()
