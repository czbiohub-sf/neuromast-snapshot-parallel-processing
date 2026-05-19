"""
Step 2 — ADMM deconvolution for a single (fov, timepoint).

Uses dexp.processing.deconvolution.admm_deconvolution with the same
parameters that were used to produce the training data for the
Cellpose model (rho=0.038, gamma=0.013, derivative=2).

Each Z-stack is processed independently — fully parallelisable over
both FOVs and timepoints.

Usage:
    python 2_deconvolution/dexp_deconvolve.py \\
        --working_dir /path/to/experiment --fov 0 --timepoint 5

Input:  working_dir/1_denoising/denoised.zarr
Output: working_dir/2_deconvolution/fov{fov}.zarr  (assembled by combine.py)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from iohub.ngff import open_ome_zarr
from dexp.processing.deconvolution import admm_deconvolution
from dexp.utils.backends import CupyBackend

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.config_utils import load_config
from utils.zarr_utils import create_fov_zarr_if_needed, get_input_paths


def parse_args():
    p = argparse.ArgumentParser(description="ADMM deconvolution — single (fov, timepoint)")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--fov",       type=int, required=True)
    p.add_argument("--timepoint", type=int, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    working_dir = Path(args.working_dir)
    cfg  = load_config(working_dir)
    data = cfg["data"]
    dcfg = cfg["deconvolution"]

    tmax = 1  # snapshot pipeline: always single timepoint
    if args.timepoint != 0:
        raise ValueError(f"--timepoint {args.timepoint} out of range: snapshot pipeline only supports t=0")

    input_paths = get_input_paths(working_dir / "1_denoising" / "denoised.zarr")
    n_fovs = len(input_paths)
    if args.fov < 0 or args.fov >= n_fovs:
        raise ValueError(f"--fov {args.fov} out of range [0, {n_fovs - 1}]")

    fov    = args.fov
    t      = args.timepoint
    Z, Y, X = data["z_slices"], data["y_pixels"], data["x_pixels"]
    C       = data["n_channels"]

    pipeline_dir = Path(__file__).resolve().parents[1]
    psf_green = np.load(pipeline_dir / dcfg["psf_green"])
    psf_red   = np.load(pipeline_dir / dcfg["psf_red"])

    out_arr = create_fov_zarr_if_needed(
        fov_zarr_path  = working_dir / "2_deconvolution" / f"fov{fov}.zarr",
        tmax           = tmax,
        n_channels     = C,
        zyx_shape      = (Z, Y, X),
        dtype          = np.float32,
        channel_names  = data["channel_names"],
        voxel_size_zyx = data["voxel_size_zyx"],
    )

    print(f"Deconvolving (ADMM) FOV {fov}  t={t}")
    with open_ome_zarr(input_paths[fov]) as src:
        for c, (psf, label) in enumerate([(psf_green, "green"), (psf_red, "red")]):
            raw = src.data[t, c].astype(np.float32)
            raw = (raw - raw.min()) / (raw.max() - raw.min() + 1e-10)

            with CupyBackend() as bkd:
                gpu = bkd.to_backend(raw)

                quantile = float(np.quantile(raw, 0.01))
                gpu = bkd.to_backend(np.clip(raw - quantile, 0, 1))
                gpu = gpu / (gpu.max() + 1e-10)

                decon = admm_deconvolution(gpu, psf, rho=0.038, gamma=0.013, derivative=2)
                out_arr[t, c] = bkd.to_numpy(decon)

            print(f"  FOV {fov}  t={t}  c={c} ({label})  done")

    print(f"FOV {fov}  t={t}  deconvolution complete.")


if __name__ == "__main__":
    main()
