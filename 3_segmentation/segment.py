"""
Step 3 — Cellpose membrane segmentation for a single (fov, timepoint).

Each Z-stack is processed independently — fully parallelisable over
both FOVs and timepoints.

Usage:
    python 3_segmentation/segment.py \\
        --working_dir /path/to/experiment --fov 0 --timepoint 5

Input:  working_dir/2_deconvolution/deconvolved.zarr
Output: working_dir/3_segmentation/fov{fov}.zarr  (assembled by combine.py)
"""

import argparse
import sys
from os.path import join
from pathlib import Path

import numpy as np
from iohub.ngff import open_ome_zarr
from skimage.exposure import rescale_intensity
from skimage.util import invert
from cellpose import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.config_utils import load_config
from utils.zarr_utils import create_fov_zarr_if_needed, get_input_paths


def parse_args():
    p = argparse.ArgumentParser(description="Cellpose segmentation — single (fov, timepoint)")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--fov",       type=int, required=True)
    p.add_argument("--timepoint", type=int, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    working_dir = Path(args.working_dir)
    cfg  = load_config(working_dir)
    data = cfg["data"]
    scfg = cfg["segmentation"]

    tmax = 1  # snapshot pipeline: always single timepoint
    if args.timepoint != 0:
        raise ValueError(f"--timepoint {args.timepoint} out of range: snapshot pipeline only supports t=0")

    input_paths = get_input_paths(working_dir / "2_deconvolution" / "deconvolved.zarr")
    n_fovs = len(input_paths)
    if args.fov < 0 or args.fov >= n_fovs:
        raise ValueError(f"--fov {args.fov} out of range [0, {n_fovs - 1}]")

    fov        = args.fov
    t          = args.timepoint
    Z, Y, X    = data["z_slices"], data["y_pixels"], data["x_pixels"]
    n_channels = scfg["n_channels"]

    out_arr = create_fov_zarr_if_needed(
        fov_zarr_path  = working_dir / "3_segmentation" / f"fov{fov}.zarr",
        tmax           = tmax,
        n_channels     = 1,          # segmentation output: single label channel
        zyx_shape      = (Z, Y, X),
        dtype          = np.uint16,
        channel_names  = ["labels"],
        voxel_size_zyx = data["voxel_size_zyx"],
    )

    # Load Cellpose model (once per worker process)
    pipeline_dir = Path(__file__).resolve().parents[1]
    model_path = pipeline_dir / scfg["model_dir"]
    model = models.CellposeModel(
        pretrained_model=join(str(model_path), scfg["model_name"]), gpu=True
    )

    # Channel ordering: [cytoplasm_ch, nucleus_ch]
    # ch1 = red (inverted mScarlet membrane), ch2 = green (GFP)
    cp_channels = [[1, 2]] if n_channels == 2 else [[1, 0]]

    print(f"Segmenting FOV {fov}  t={t}")
    combined = np.zeros((3, Z, Y, X), dtype=np.float32)

    with open_ome_zarr(input_paths[fov]) as src:
        combined[0] = rescale_intensity(src.data[t, 1], out_range="uint16")  # red (inverted)
        combined[0] = invert(combined[0].astype(np.uint16)).astype(np.float32)
        combined[1] = rescale_intensity(src.data[t, 0], out_range="uint16")  # green

    masks, _, _ = model.eval(
        combined,
        diameter           = scfg["diameter"],
        channels           = cp_channels,
        channel_axis       = 0,
        z_axis             = 1,
        cellprob_threshold = scfg["cellprob_threshold"],
        flow_threshold     = scfg["flow_threshold"],
        invert             = False,
        do_3D              = True,
        anisotropy         = scfg["anisotropy"],
    )

    out_arr[t, 0] = np.array(masks, dtype=np.uint16)
    print(f"  FOV {fov}  t={t}  unique labels: {len(np.unique(masks))}  done")


if __name__ == "__main__":
    main()
