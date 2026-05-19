"""
iSim snapshot pipeline orchestrator.

Each step runs in its own conda environment (isim-convert, isim-denoise, etc.)
via `conda run`.  Steps 1–3 are parallelised over FOVs (single timepoint, t=0).
Every per-FOV step is gated by a QC-checked combine job before the next step starts.

Local usage:
    python run_pipeline.py --working_dir /path/to/experiment
    python run_pipeline.py --working_dir /path/to/experiment --workers 10
    python run_pipeline.py --working_dir /path/to/experiment --start_step 2 --end_step 3

SLURM usage:
    python run_pipeline.py --working_dir /path/to/experiment --mode slurm

Steps:
    0  convert_and_config    (single job)
    1  denoise               (fov array, then combine)
    2  deconvolve            (fov array, then combine)
    3  segment               (fov array, then combine)
"""

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

PIPELINE_DIR = Path(__file__).resolve().parent

COMBINE_ENV = "isim-combine"

# Per-FOV zarr glob pattern to clean for each step (relative to working_dir)
STEP_FOV_GLOB = {
    1: "1_denoising/fov*.zarr",
    2: "2_deconvolution/fov*.zarr",
    3: "3_segmentation/fov*.zarr",
}

# (py_script, sh_script, combine_py, combine_sh, env)
STEPS = {
    0: ("0_convert/convert_and_config.py", "0_convert/convert.sh",
        None, None,
        "isim-convert"),
    1: ("1_denoising/denoise.py",           "1_denoising/denoise.sh",
        "1_denoising/combine.py",           "1_denoising/combine.sh",
        "isim-denoise"),
    2: ("2_deconvolution/dexp_deconvolve.py", "2_deconvolution/dexp_deconvolve.sh",
        "2_deconvolution/combine.py",         "2_deconvolution/combine.sh",
        "isim-dexp-deconvolve"),
    3: ("3_segmentation/segment.py",        "3_segmentation/segment.sh",
        "3_segmentation/combine.py",         "3_segmentation/combine.sh",
        "isim-segment"),
}

STEP_NAMES = {
    0: "convert_and_config",
    1: "denoise",
    2: "deconvolve",
    3: "segment",
}


def clean_fov_zarrs(working_dir: Path, steps: list) -> None:
    """Delete stale per-FOV zarrs for the given steps before resubmitting."""
    to_delete = []
    for step in steps:
        if step not in STEP_FOV_GLOB:
            continue
        to_delete.extend(sorted(working_dir.glob(STEP_FOV_GLOB[step])))

    if not to_delete:
        print("Clean: no stale per-FOV zarrs found.")
        return

    print(f"Clean: removing {len(to_delete)} per-FOV zarr(s):")
    for p in to_delete:
        print(f"  {p.relative_to(working_dir)}")
        shutil.rmtree(p)
    print("Clean: done.\n")


def load_config(working_dir: Path) -> dict:
    cfg_path = working_dir / "config.yml"
    if not cfg_path.exists():
        return {}
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def _fovs_from_cfg(cfg: dict, fovs_override: list | None) -> list:
    """Return fovs from config, with optional FOV override."""
    if cfg and "data" in cfg:
        return fovs_override if fovs_override is not None else list(range(cfg["data"]["n_fovs"]))
    return fovs_override if fovs_override is not None else [0]


def conda_run(env: str, script: Path, extra_args: list) -> None:
    """Run a Python script inside a conda environment."""
    cmd = ["conda", "run", "-n", env, "python", str(script)] + extra_args
    subprocess.run(cmd, check=True)


def _run_fov_t(env: str, script: Path, working_dir: Path,
               fov: int, t: int) -> int:
    conda_run(env, script, ["--working_dir", str(working_dir),
                             "--fov", str(fov), "--timepoint", str(t)])
    return fov


def run_local(working_dir: Path, source_dir: Path | None, fovs: list,
              steps: list, workers: int = 1,
              fovs_override: list | None = None) -> None:
    for step in steps:
        py_script, _, combine_py, _, env = STEPS[step]
        script = PIPELINE_DIR / py_script
        name   = STEP_NAMES[step]

        # ── Step 0: single job ────────────────────────────────────────────────
        if step == 0:
            if source_dir is None:
                raise ValueError("--source_dir is required when running step 0")
            print(f"\n{'='*60}\nSTEP 0: {name}\n{'='*60}")
            conda_run(env, script, ["--source_dir",  str(source_dir),
                                    "--working_dir", str(working_dir)])
            cfg = load_config(working_dir)
            fovs = _fovs_from_cfg(cfg, fovs_override)

        # ── Steps 1–3: FOV parallelism (single timepoint t=0) ────────────────
        else:
            jobs = [(fov, 0) for fov in fovs]
            print(f"\n{'='*60}\nSTEP {step}: {name}  "
                  f"({len(jobs)} FOVs, {workers} workers)\n{'='*60}")
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_run_fov_t, env, script, working_dir, fov, 0): fov
                    for fov in fovs
                }
                for fut in as_completed(futures):
                    fov = futures[fut]
                    try:
                        fut.result()
                        print(f"  FOV {fov}  done.")
                    except subprocess.CalledProcessError as exc:
                        print(f"  FOV {fov}  FAILED: {exc}", file=sys.stderr)
                        raise

        # ── Combine (steps 1–3) ───────────────────────────────────────────────
        if combine_py is not None:
            combine_script = PIPELINE_DIR / combine_py
            print(f"\n--- Step {step} ({name}): combine (QC + assemble) ---")
            conda_run(COMBINE_ENV, combine_script, ["--working_dir", str(working_dir)])

        print(f"\nStep {step} ({name}) complete.")


def run_slurm(working_dir: Path, source_dir: Path | None,
              fovs: list, steps: list) -> None:
    n_fovs   = len(fovs)
    logs_dir = working_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    prev_job_id = None

    for step in steps:
        _, sh_script, _, combine_sh, env = STEPS[step]
        script = PIPELINE_DIR / sh_script
        name   = STEP_NAMES[step]

        dep = ["--dependency", f"afterok:{prev_job_id}"] if prev_job_id else []

        if step == 0:
            if source_dir is None:
                raise ValueError("--source_dir is required when running step 0")
            cmd = (["sbatch", "--chdir", str(working_dir),
                    f"--export=ALL,ISIM_SCRIPT_DIR={script.parent}"] + dep
                   + [str(script), str(source_dir), str(working_dir)])
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            prev_job_id = result.stdout.strip().split()[-1]
            print(f"Step {step} ({name})  Job ID: {prev_job_id}")

            remaining = [s for s in steps if s > 0]
            if remaining:
                dispatch_script = PIPELINE_DIR / "dispatch.sh"
                start, end = min(remaining), max(remaining)
                dispatch_cmd = (
                    ["sbatch", "--chdir", str(working_dir),
                     f"--export=ALL,ISIM_SCRIPT_DIR={PIPELINE_DIR}",
                     "--dependency", f"afterok:{prev_job_id}"]
                    + [str(dispatch_script), str(working_dir), str(start), str(end)]
                )
                result = subprocess.run(dispatch_cmd, check=True,
                                        capture_output=True, text=True)
                dispatch_job_id = result.stdout.strip().split()[-1]
                print(f"  Dispatcher Job ID: {dispatch_job_id}  "
                      f"(will submit steps {start}-{end} after config is written)")
                return

        else:
            # Steps 1–3: array over FOVs only (single timepoint, t=0 hardcoded in .sh)
            array_cmd = (["sbatch", f"--array=0-{n_fovs - 1}",
                           "--chdir", str(working_dir),
                           f"--export=ALL,ISIM_SCRIPT_DIR={script.parent}"] + dep
                          + [str(script), str(working_dir)])
            result = subprocess.run(array_cmd, check=True,
                                    capture_output=True, text=True)
            array_job_id = result.stdout.strip().split()[-1]
            print(f"Step {step} ({name})  Array Job ID: {array_job_id}  "
                  f"({n_fovs} tasks)")

            if combine_sh:
                combine_script = PIPELINE_DIR / combine_sh
                combine_cmd = (["sbatch", "--chdir", str(working_dir),
                                 f"--export=ALL,ISIM_SCRIPT_DIR={combine_script.parent}",
                                 "--dependency", f"afterok:{array_job_id}"]
                                + [str(combine_script), str(working_dir)])
                result = subprocess.run(combine_cmd, check=True,
                                        capture_output=True, text=True)
                prev_job_id = result.stdout.strip().split()[-1]
                print(f"  Combine Job ID: {prev_job_id}")
            else:
                prev_job_id = array_job_id

    print("\nAll steps submitted.  Monitor with: squeue -u $USER")


def parse_args():
    p = argparse.ArgumentParser(description="iSim snapshot pipeline orchestrator")
    p.add_argument("--working_dir", required=True)
    p.add_argument(
        "--source_dir", default=None,
        help="Raw NDTiff source directory. Required when start_step=0.",
    )
    p.add_argument("--mode", choices=["local", "slurm"], default="local")
    p.add_argument("--fovs", type=int, nargs="*", default=None)
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--end_step",   type=int, default=3)
    p.add_argument(
        "--workers", type=int, default=10,
        help="Local mode: max parallel tasks (default 10).",
    )
    p.add_argument(
        "--clean", action="store_true",
        help="Delete stale per-FOV zarrs for the steps being run before submitting. "
             "Use when restarting after a failed run to avoid stale/partial data.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    working_dir = Path(args.working_dir).resolve()
    source_dir  = Path(args.source_dir).resolve() if args.source_dir else None

    steps = list(range(args.start_step, args.end_step + 1))

    if 0 in steps and source_dir is None:
        print("ERROR: --source_dir is required when start_step=0", file=sys.stderr)
        sys.exit(1)

    cfg  = load_config(working_dir)
    fovs = _fovs_from_cfg(cfg, args.fovs)

    print(f"Working dir : {working_dir}")
    print(f"Source dir  : {source_dir or '(from config)'}")
    print(f"Mode        : {args.mode}")
    print(f"FOVs        : {fovs if cfg else '(determined after step 0)'}")
    print(f"Steps       : {[STEP_NAMES[s] for s in steps]}")

    if args.clean:
        clean_fov_zarrs(working_dir, steps)

    if args.mode == "local":
        run_local(working_dir, source_dir, fovs, steps,
                  workers=args.workers, fovs_override=args.fovs)
    else:
        run_slurm(working_dir, source_dir, fovs, steps)


if __name__ == "__main__":
    main()
