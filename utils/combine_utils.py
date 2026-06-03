"""
QC and HCS assembly utilities shared by all combine.py scripts.

Each processing step writes per-FOV intermediate zarrs as single-position
OME-NGFF plates:
    {step_dir}/fov{i}.zarr/0/0/0/0   shape (tmax, C, Z, Y, X)

combine.py for each step:
  1. Calls qc_fov() on every fov*.zarr — samples timepoints for nonzero content.
  2. If all FOVs pass, calls assemble_hcs() to create the final HCS plate zarr.
  3. Removes per-FOV intermediates.
"""

import shutil
import sys
from glob import glob
from pathlib import Path
from typing import List, Tuple

import numpy as np
from iohub import open_ome_zarr
from iohub.ngff import TransformationMeta
from natsort import natsorted


# Fraction of timepoints to sample per FOV during QC.
# E.g. 0.1 = 10%, so 258 timepoints → 26 samples.
QC_SAMPLE_FRACTION = 0.10
QC_MIN_SAMPLE      = 3        # always check at least this many timepoints
QC_MIN_NONZERO     = 0.001    # at least 0.1% of voxels must be non-zero


def qc_fov(
    fov_zarr: Path,
    tmax: int,
    sample_fraction: float = QC_SAMPLE_FRACTION,
    min_sample: int = QC_MIN_SAMPLE,
    min_nonzero: float = QC_MIN_NONZERO,
) -> Tuple[bool, str]:
    """QC a single per-FOV zarr by sampling timepoints for nonzero content.

    Always includes t=0, t=tmax//2, t=tmax-1 plus additional evenly-spaced
    samples up to sample_fraction * tmax total checks.

    Returns (passed: bool, message: str).
    """
    if not fov_zarr.exists():
        return False, f"not found: {fov_zarr}"
    try:
        with open_ome_zarr(str(fov_zarr / "0/0/0"), mode="r") as pos:
            arr = pos.data
            if arr.shape[0] < tmax:
                return False, f"shape {arr.shape} has fewer timepoints than tmax={tmax}"

            n_sample = max(min_sample, int(tmax * sample_fraction))
            sample_set = {0, tmax // 2, tmax - 1}
            step = max(1, tmax // n_sample)
            sample_set.update(range(0, tmax, step))
            sample_ts = sorted(sample_set)[:n_sample]

            failed = set()
            for t in sample_ts:
                frame = arr[t, 0]
                frac = np.count_nonzero(frame) / frame.size
                if frac < min_nonzero:
                    failed.add(t)
    except Exception as exc:
        return False, f"cannot open zarr: {exc}"

    if failed:
        non_failed = [t for t in sample_ts if t not in failed]
        # Allow empty frames if they are all trailing (after the last non-empty sample).
        # Scattered empty frames in the middle of the timelapse are still a failure.
        if non_failed and min(failed) > max(non_failed):
            return True, (
                f"OK with trailing empty frames ({len(sample_ts)} sampled, "
                f"{len(failed)} empty at end: t={sorted(failed)})"
            )
        return False, (
            f"{len(failed)}/{len(sample_ts)} sampled timepoints below nonzero "
            f"threshold {min_nonzero}: t={sorted(failed)}"
        )
    return True, f"OK ({len(sample_ts)} timepoints sampled)"


def assemble_hcs(
    fov_zarr_paths: List[Path],
    hcs_position_paths: List[str],
    output_hcs_path: Path,
    channel_names: List[str],
    voxel_size_zyx: Tuple[float, float, float],
    tmax: int,
    dtype: np.dtype,
) -> None:
    """Create output_hcs_path as an HCS plate zarr and copy each fov*.zarr into it."""
    if output_hcs_path.exists():
        print(f"  WARNING: {output_hcs_path} already exists — overwriting.")
        shutil.rmtree(output_hcs_path)

    with open_ome_zarr(str(fov_zarr_paths[0] / "0/0/0"), mode="r") as ref_pos:
        _, C, Z, Y, X = ref_pos.data.shape
    output_shape = (tmax, len(channel_names), Z, Y, X)
    chunk_size   = (1, 1, Z, Y, X)

    transform = TransformationMeta(
        type="scale", scale=(1.0, 1.0) + tuple(voxel_size_zyx)
    )

    print(f"  Assembling → {output_hcs_path}")
    print(f"  shape={output_shape}  dtype={dtype}  chunks={chunk_size}")

    with open_ome_zarr(
        output_hcs_path, layout="hcs", mode="w", channel_names=channel_names
    ) as out_store:
        for fov_idx, (fov_zarr_path, hcs_path) in enumerate(
            zip(fov_zarr_paths, hcs_position_paths)
        ):
            parts   = Path(hcs_path).parts[-3:]
            pos     = out_store.create_position(*[str(p) for p in parts])
            out_arr = pos.create_zeros(
                name="0",
                shape=output_shape,
                chunks=chunk_size,
                dtype=dtype,
                transform=[transform],
            )
            print(f"  FOV {fov_idx}: {fov_zarr_path.name} → {'/'.join(parts)} ...",
                  flush=True)
            with open_ome_zarr(str(fov_zarr_path / "0/0/0"), mode="r") as src_pos:
                for t in range(tmax):
                    out_arr[t] = src_pos.data[t]
            print(f"    done.")

    print(f"  Assembly complete.")


def run_combine(
    working_dir: Path,
    step_dir_name: str,
    output_zarr_name: str,
    hcs_ref_glob: str,
    channel_names: List[str],
    dtype: np.dtype,
    cfg: dict,
    cleanup: bool = True,
    fov_glob: str = "fov*.zarr",
    min_nonzero: float = QC_MIN_NONZERO,
    force: bool = False,
) -> None:
    """Full combine workflow: QC all per-FOV zarrs, assemble HCS zarr, clean up.

    Exits with code 1 if any FOV fails QC so the pipeline halts before the
    next step starts.
    """
    data      = cfg["data"]
    tmax      = data.get("tmax", 1)  # snapshot pipeline: always 1
    step_dir  = working_dir / step_dir_name
    output_hcs = step_dir / output_zarr_name

    fov_zarrs = natsorted([p for p in step_dir.glob(fov_glob) if p.is_dir()])
    if not fov_zarrs:
        print(f"ERROR: no {fov_glob} found in {step_dir}")
        sys.exit(1)

    n_expected = data["n_fovs"]
    if len(fov_zarrs) != n_expected:
        print(f"ERROR: found {len(fov_zarrs)} FOV zarrs, expected {n_expected}")
        sys.exit(1)

    hcs_positions = natsorted([p for p in glob(str(working_dir / hcs_ref_glob)) if Path(p).is_dir()])
    if len(hcs_positions) != n_expected:
        print(f"ERROR: HCS ref glob matched {len(hcs_positions)}, expected {n_expected}")
        sys.exit(1)

    # ── QC ───────────────────────────────────────────────────────────────────
    print(f"\nQC: {step_dir_name} — {len(fov_zarrs)} FOVs  tmax={tmax}")
    failures = []
    for fov_idx, fov_zarr in enumerate(fov_zarrs):
        passed, msg = qc_fov(fov_zarr, tmax, min_nonzero=min_nonzero)
        status = "PASS" if passed else "FAIL"
        print(f"  FOV {fov_idx} ({fov_zarr.name}): {status}  {msg}")
        if not passed:
            failures.append((fov_idx, msg))

    if failures:
        if force:
            print(f"\nWARNING: {len(failures)} FOV(s) failed QC — proceeding anyway (--force).")
            for fov_idx, msg in failures:
                print(f"  FOV {fov_idx}: {msg}")
        else:
            print(f"\nERROR: {len(failures)} FOV(s) failed QC — aborting assembly.")
            for fov_idx, msg in failures:
                print(f"  FOV {fov_idx}: {msg}")
            sys.exit(1)

    # ── Assemble ─────────────────────────────────────────────────────────────
    print("\nAll FOVs passed QC. Assembling HCS zarr ...")
    assemble_hcs(
        fov_zarr_paths    = fov_zarrs,
        hcs_position_paths = hcs_positions,
        output_hcs_path   = output_hcs,
        channel_names     = channel_names,
        voxel_size_zyx    = tuple(data["voxel_size_zyx"]),
        tmax              = tmax,
        dtype             = dtype,
    )

    # ── Cleanup ───────────────────────────────────────────────────────────────
    if cleanup:
        print("\nRemoving per-FOV intermediate zarrs ...")
        for fov_zarr in fov_zarrs:
            shutil.rmtree(fov_zarr)
            lock = Path(str(fov_zarr) + ".lock")
            if lock.exists():
                lock.unlink()
            print(f"  Removed {fov_zarr.name}")

    print(f"\n{step_dir_name} combine complete → {output_hcs}\n")
