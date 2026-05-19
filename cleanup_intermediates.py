"""
Cleanup intermediate zarr stores after a completed pipeline run.

Deletes the three largest intermediate outputs that are no longer needed
once the pipeline has finished:
  - raw.zarr           (step 0 output — OME-Zarr of raw data)
  - 1_denoising/denoised.zarr   (step 1 combined output)
  - 3_segmentation/membrane_masks.zarr  (step 3 combined output)

These are safe to remove once step 3 (segmentation) has completed successfully.

Usage:
    python cleanup_intermediates.py --working_dir /path/to/experiment
    python cleanup_intermediates.py --working_dir /path/to/experiment --dry_run
    python cleanup_intermediates.py --working_dir /path/to/experiment --yes
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


TARGETS = [
    "raw.zarr",
    "1_denoising/denoised.zarr",
    "3_segmentation/membrane_masks.zarr",
]


def dir_size_gb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / 1e9


def parse_args():
    p = argparse.ArgumentParser(description="Delete intermediate zarr stores")
    p.add_argument("--working_dir", required=True,
                   help="Experiment working directory (contains config.yml)")
    p.add_argument("--dry_run", action="store_true",
                   help="Print what would be deleted without deleting anything")
    p.add_argument("--yes", action="store_true",
                   help="Skip confirmation prompt and delete immediately")
    return p.parse_args()


def main():
    args = parse_args()
    working_dir = Path(args.working_dir).resolve()

    if not (working_dir / "config.yml").exists():
        print(f"ERROR: config.yml not found in {working_dir}. "
              "Is this an iSim experiment directory?", file=sys.stderr)
        sys.exit(1)

    present = []
    for rel in TARGETS:
        p = working_dir / rel
        if p.exists():
            present.append(p)

    if not present:
        print("Nothing to delete — no intermediate zarr stores found.")
        return

    print(f"Working dir: {working_dir}\n")
    print("The following directories will be permanently deleted:\n")
    total_gb = 0.0
    for p in present:
        size_gb = dir_size_gb(p)
        total_gb += size_gb
        print(f"  {p.relative_to(working_dir):<50s}  {size_gb:6.1f} GB")
    print(f"\n  {'TOTAL':<50s}  {total_gb:6.1f} GB\n")

    if args.dry_run:
        print("Dry run — nothing deleted.")
        return

    if not args.yes:
        answer = input("Proceed? [y/N] ").strip().lower()
        if answer != "y":
            print("Aborted.")
            return

    for p in present:
        print(f"Deleting {p.relative_to(working_dir)} ...", end=" ", flush=True)
        shutil.rmtree(p)
        print("done.")

    print(f"\nFreed ~{total_gb:.1f} GB.")


if __name__ == "__main__":
    main()
