"""Utilities for reading and writing per-experiment config.yml files."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml

CONFIG_FILENAME = "config.yml"


def load_config(working_dir: str | Path) -> dict:
    """Load config.yml from working_dir. Raises FileNotFoundError if absent."""
    path = Path(working_dir) / CONFIG_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"config.yml not found in {working_dir}. "
            "Run 0_convert/convert_and_config.py first."
        )
    with open(path) as f:
        return yaml.safe_load(f)


def save_config(config: dict, working_dir: str | Path) -> None:
    """Write config dict to working_dir/config.yml."""
    path = Path(working_dir) / CONFIG_FILENAME
    with open(path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    print(f"Config written to {path}")


def default_config(
    experiment_name: str,
    source_dir: str,
    working_dir: str,
    n_fovs: int,
    n_channels: int,
    z_slices: int,
    y_pixels: int,
    x_pixels: int,
    voxel_size_zyx: list,
    channel_names: list,
) -> dict:
    """Return a fully-populated config dict with processing defaults."""
    n_tiles = [2, 4, 4] if (y_pixels >= 1024 or x_pixels >= 1024) else [1, 2, 2]

    return {
        "experiment": {
            "name": experiment_name,
            "source_dir": str(source_dir),
            "working_dir": str(working_dir),
            "created": str(date.today()),
        },
        "data": {
            "n_fovs": n_fovs,
            "n_channels": n_channels,
            "z_slices": z_slices,
            "y_pixels": y_pixels,
            "x_pixels": x_pixels,
            "voxel_size_zyx": voxel_size_zyx,
            "channel_names": channel_names,
        },
        "denoising": {
            "model_dir": "1_denoising/model_3D_20231206",
            "n_tiles": n_tiles,
        },
        "deconvolution": {
            "psf_green": "2_deconvolution/PSFs/isim_psf_green.npy",
            "psf_red":   "2_deconvolution/PSFs/isim_psf_red.npy",
            "n_iter": 50,
        },
        "segmentation": {
            "model_name": "cellpose_myo6b_2Chan_2025_02_22",
            "model_dir":  "3_segmentation/models/",
            "n_channels": n_channels,
            "diameter": 60,
            "cellprob_threshold": 0.25,
            "flow_threshold": 0.8,
            "anisotropy": 5.0,
        },
    }
