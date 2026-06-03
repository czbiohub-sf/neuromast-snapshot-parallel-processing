"""
Step 0 — Convert raw NDTiff files to OME-Zarr and generate config.yml.

Usage:
    python 0_convert/convert_and_config.py \\
        --source_dir /path/to/raw/ndtiffs/ \\
        --working_dir /path/to/experiment/output/

After conversion, config.yml is written to working_dir with all experiment
metadata and default processing parameters.
"""

import argparse
import os
import subprocess
import sys
from glob import glob
from natsort import natsorted
from pathlib import Path

from iohub.ngff import open_ome_zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.config_utils import default_config, save_config


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert NDTiff to OME-Zarr and generate config.yml"
    )
    p.add_argument("--source_dir",  required=True, help="Path to raw NDTiff directory")
    p.add_argument("--working_dir", required=True, help="Output experiment directory")
    return p.parse_args()


def run_iohub_convert(source_dir: Path, output_zarr: Path) -> None:
    if output_zarr.exists():
        print(f"raw.zarr already exists at {output_zarr}, skipping conversion.")
        return
    print(f"Running iohub convert: {source_dir} -> {output_zarr}")
    env = os.environ.copy()
    # Prevent Dask from rechunking across Z boundaries when writing Zarr.
    # Default chunk-size (~128 MB) causes Z to be split with a non-divisible
    # chunk size, which risks data loss. 1 GB safely covers any iSim stack.
    env.setdefault("DASK_ARRAY__CHUNK_SIZE", str(1024 ** 3))
    subprocess.run(
        ["iohub", "convert", "--input", str(source_dir), "--output", str(output_zarr)],
        check=True,
        env=env,
    )


# iSim pixel sizes in µm — used as fallbacks when metadata keys are absent.
# Known hardware values for this instrument.
ISIM_XY_PIXEL_UM = 0.075
ISIM_Z_STEP_UM   = 0.25


def read_zarr_metadata(raw_zarr: Path) -> dict:
    position_paths = natsorted(glob(str(raw_zarr / "*/*/*")))
    if not position_paths:
        raise RuntimeError(f"No positions found in {raw_zarr}. Conversion may have failed.")
    with open_ome_zarr(position_paths[0]) as ds:
        T, C, Z, Y, X = ds.data.shape
        voxel_size_zyx = list(ds.scale[-3:])
        channel_names  = list(ds.channel_names)

    # Some acquisitions omit PixelSize_um / ZPosition_um_Intended from metadata;
    # iohub then writes 0.0 or 1.0 for scale. Substitute known iSim values.
    if voxel_size_zyx[1] == 0.0 or voxel_size_zyx[2] == 0.0:
        print(f"  Warning: XY pixel size missing from metadata, using known iSim value {ISIM_XY_PIXEL_UM} µm")
        voxel_size_zyx[1] = ISIM_XY_PIXEL_UM
        voxel_size_zyx[2] = ISIM_XY_PIXEL_UM
    if voxel_size_zyx[0] == 0.0 or voxel_size_zyx[0] == 1.0:
        print(f"  Warning: Z step size missing from metadata, using known iSim value {ISIM_Z_STEP_UM} µm")
        voxel_size_zyx[0] = ISIM_Z_STEP_UM

    return {
        "n_fovs":       len(position_paths),
        "n_channels":   C,
        "z_slices":     Z,
        "y_pixels":     Y,
        "x_pixels":     X,
        "voxel_size_zyx": voxel_size_zyx,
        "channel_names":  channel_names,
    }


def main():
    args = parse_args()
    source_dir  = Path(args.source_dir).resolve()
    working_dir = Path(args.working_dir).resolve()
    working_dir.mkdir(parents=True, exist_ok=True)

    raw_zarr = working_dir / "raw.zarr"
    run_iohub_convert(source_dir, raw_zarr)

    print("Reading metadata from raw.zarr ...")
    meta = read_zarr_metadata(raw_zarr)

    print(
        f"  FOVs: {meta['n_fovs']}  "
        f"C: {meta['n_channels']}  ZYX: {meta['z_slices']}×{meta['y_pixels']}×{meta['x_pixels']}"
    )
    print(f"  channels: {meta['channel_names']}  voxel_size_zyx: {meta['voxel_size_zyx']}")

    config = default_config(
        experiment_name=source_dir.name,
        source_dir=source_dir,
        working_dir=working_dir,
        **meta,
    )
    save_config(config, working_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()
