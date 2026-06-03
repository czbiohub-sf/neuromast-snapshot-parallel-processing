"""Zarr creation utilities for the iSim parallelization pipeline.

Each processing step (1–4) writes per-FOV intermediate zarrs as
single-position OME-NGFF plates:
    {step_dir}/fov{i}.zarr/0/0/0/0   shape (tmax, C, Z, Y, X)

Multiple (fov, timepoint) workers write to different t slices of the same
fov{i}.zarr concurrently.  Writes to different chunk indices (different t
values) are safe without locking because zarr v2 stores each chunk as a
separate file.  Only zarr *creation* requires a filelock.
"""

from pathlib import Path
from typing import List, Tuple

import numpy as np
from filelock import FileLock
from iohub import open_ome_zarr
from iohub.ngff import TransformationMeta


def create_fov_zarr_if_needed(
    fov_zarr_path: Path,
    tmax: int,
    n_channels: int,
    zyx_shape: Tuple[int, int, int],
    dtype: np.dtype,
    channel_names: List[str],
    voxel_size_zyx: Tuple[float, float, float],
):
    """Create fov{i}.zarr as a single-position OME-NGFF plate if it does not
    already exist (filelock-safe).

    Returns the position data array for writing.
    """
    lock_path = Path(str(fov_zarr_path) + ".lock")
    with FileLock(str(lock_path)):
        if not fov_zarr_path.exists():
            Z, Y, X = zyx_shape
            transform = TransformationMeta(
                type="scale", scale=(1.0, 1.0) + tuple(voxel_size_zyx)
            )
            with open_ome_zarr(
                fov_zarr_path, layout="hcs", mode="w",
                channel_names=channel_names,
            ) as store:
                pos = store.create_position("0", "0", "0")
                pos.create_zeros(
                    name="0",
                    shape=(tmax, n_channels, Z, Y, X),
                    chunks=(1, 1, Z, Y, X),
                    dtype=dtype,
                    transform=[transform],
                )
    with open_ome_zarr(str(fov_zarr_path / "0/0/0"), mode="r+") as pos:
        return pos.data


def get_input_paths(zarr_store: Path) -> list:
    """Return natsorted list of HCS position paths (row/col/field) from a zarr store."""
    from glob import glob
    from natsort import natsorted
    return natsorted([p for p in glob(str(zarr_store / "*/*/*")) if Path(p).is_dir()])
