# neuromast-snapshot-parallel-processing

iSim single-timepoint image processing pipeline for zebrafish neuromast imaging at CZ Biohub. Converts raw MicroManager NDTiff acquisitions into denoised, deconvolved, and segmented OME-Zarr stores, parallelized over fields of view (FOVs).

## Pipeline overview

```
Raw NDTiff files
  └─ Step 0: convert_and_config   → raw.zarr + config.yml
  └─ Step 1: denoise (per FOV)    → combine → denoised.zarr
  └─ Step 2: deconvolve (per FOV) → combine → deconvolved.zarr
  └─ Step 3: segment (per FOV)    → combine → segmented.zarr
```

`config.yml` is written by Step 0 and drives all downstream steps (FOV count, channel names, voxel sizes). Steps 1–3 run as job arrays where each task processes one FOV independently, followed by a combine job that QC-checks and assembles per-FOV zarrs into a single HCS OME-Zarr store.

### Step details

| Step | Script | Env | Compute | Output |
|------|--------|-----|---------|--------|
| 0 — Convert | `0_convert/convert_and_config.py` | `isim-convert` | CPU | `raw.zarr`, `config.yml` |
| 1 — Denoise | `1_denoising/denoise.py` | `isim-denoise` | CPU | `denoised.zarr` |
| 2 — Deconvolve | `2_deconvolution/dexp_deconvolve.py` | `isim-dexp-deconvolve` | GPU | `deconvolved.zarr` |
| 3 — Segment | `3_segmentation/segment.py` | `isim-segment` | GPU (Cellpose) | `segmented.zarr` |

- **Denoising** uses a pre-trained Noise2Void (N2V) model (`1_denoising/model_3D_20231206/`) with TensorFlow CPU inference (avoids Blackwell/SM 12.0a compatibility issues with TF 2.21).
- **Deconvolution** uses ADMM deconvolution via `dexp` with PSF files in `2_deconvolution/PSFs/`.
- **Segmentation** uses Cellpose with custom-trained models in `3_segmentation/models/`.

---

## Environment setup

Each step runs in an isolated conda environment. Install all environments at once from the repo root:

```bash
bash install_environments.sh
```

To install into a custom directory (e.g. on HPC shared storage):

```bash
bash install_environments.sh --envs-dir /hpc/projects/jacobo_group/Allyson/envs
```

This installs the following environments:

| Environment | Step | Key dependencies |
|-------------|------|-----------------|
| `isim-convert` | Step 0 | iohub, ndtiff, pyyaml |
| `isim-denoise` | Step 1 | tensorflow-cpu 2.21, n2v, csbdeep |
| `isim-dexp-deconvolve` | Step 2 | cupy 13.0, dexp, scipy |
| `isim-segment` | Step 3 | cellpose 3.1, torch 2.0+, nvidia CUDA libs |
| `isim-combine` | Combine (all steps) | iohub, zarr, natsort |

> **Note:** `isim-dexp-deconvolve` is a clone of the shared `dexp` conda environment at `/hpc/user_apps/jacobo_group/conda_envs/dexp`. On HPC, prefer cloning directly:
> ```bash
> conda create --clone /hpc/user_apps/jacobo_group/conda_envs/dexp \
>     --prefix /path/to/envs/isim-dexp-deconvolve
> ```

Verify installation:

```bash
conda run -n isim-convert       python -c 'import iohub; print("convert OK")'
conda run -n isim-combine       python -c 'import iohub; print("combine OK")'
conda run -n isim-denoise       python -c 'import n2v; print("denoise OK")'
conda run -n isim-dexp-deconvolve python -c 'import cupy; print("deconvolve OK:", cupy.cuda.runtime.runtimeGetVersion())'
conda run -n isim-segment       python -c 'import cellpose; print("segment OK")'
```

---

## Running the pipeline

### Local mode (ThreadPoolExecutor)

Runs all steps sequentially, with FOVs for steps 1–3 parallelized across threads. Requires conda environments on `PATH`.

```bash
# Full pipeline (steps 0–3)
python run_pipeline.py \
    --working_dir /path/to/experiment \
    --source_dir  /path/to/raw/ndtiffs \
    --mode local \
    --workers 10

# Resume from a specific step (config.yml must exist from step 0)
python run_pipeline.py \
    --working_dir /path/to/experiment \
    --start_step 2 \
    --end_step 3 \
    --mode local

# Re-run after a partial failure (cleans stale per-FOV zarrs first)
python run_pipeline.py \
    --working_dir /path/to/experiment \
    --start_step 1 \
    --mode local \
    --clean
```

### SLURM mode (Bruno HPC)

`sbatch` only exists on the Bruno login node. Submit via SSH:

```bash
ssh allyson.ryan@login.bruno.czbiohub.org

python /path/to/neuromast-snapshot-parallel-processing/run_pipeline.py \
    --working_dir /hpc/projects/jacobo_group/Allyson/experiments/my_experiment \
    --source_dir  /hpc/projects/jacobo_group/Allyson/raw/my_ndtiffs \
    --mode slurm
```

#### What happens under the hood

1. **Step 0** is submitted as a single job (`0_convert/convert.sh`), which writes `raw.zarr` and `config.yml`.
2. **Dispatcher** (`dispatch.sh`) is submitted with `--dependency=afterok:<step0_job>`. Once Step 0 completes, it reads `config.yml` to determine the FOV count and re-invokes `run_pipeline.py --mode slurm` for steps 1–3.
3. **Steps 1–3** are each submitted as a SLURM job array (`--array=0-<N_FOVS-1>`), one task per FOV. Each step's array is gated on the previous step's combine job completing successfully (`--dependency=afterok`).
4. After each FOV array, a **combine job** assembles per-FOV zarrs into the final HCS OME-Zarr.

#### SLURM job chain

```
convert (single)
  └─ dispatch (single, afterok:convert)
       └─ denoise array (afterok:dispatch)
            └─ denoise_combine (afterok:denoise_array)
                 └─ deconvolve array (afterok:denoise_combine)
                      └─ deconvolve_combine (afterok:deconvolve_array)
                           └─ segment array (afterok:deconvolve_combine)
                                └─ segment_combine (afterok:segment_array)
```

#### SLURM resource summary

| Script | Partition | CPUs | Mem | Time | GPU |
|--------|-----------|------|-----|------|-----|
| `convert.sh` | `cpu` | 4 | 16 GB | 1 h | — |
| `dispatch.sh` | `cpu` | 1 | 4 GB | 15 min | — |
| `denoise.sh` | `cpu` | 4 | 32 GB | 2 h | — |
| `denoise/combine.sh` | `cpu` | 4 | 16 GB | 1 h | — |
| `dexp_deconvolve.sh` | `preempted` | 4 | 64 GB | 1 h | 1 |
| `deconvolve/combine.sh` | `cpu` | 4 | 16 GB | 1 h | — |
| `segment.sh` | `preempted` | 4 | 64 GB | 1 h | 1 |
| `segment/combine.sh` | `cpu` | 4 | 16 GB | 1 h | — |

GPU steps (deconvolution, segmentation) use the `preempted` partition for better cluster etiquette.

#### Monitoring jobs

```bash
squeue -u $USER
```

Logs are written to `<working_dir>/logs/`:
- `convert_<jobid>.out/err`
- `denoise_<arrayid>_<taskid>.out/err`
- `deconvolve_<arrayid>_<taskid>.out/err`
- `segment_<arrayid>_<taskid>.out/err`
- `dispatch_<jobid>.out/err`

---

## Running individual steps manually

Useful for debugging a single FOV or re-running a failed task.

```bash
# Step 0
conda activate isim-convert
python 0_convert/convert_and_config.py \
    --source_dir  /path/to/raw \
    --working_dir /path/to/experiment

# Step 1 — FOV 3
conda activate isim-denoise
python 1_denoising/denoise.py \
    --working_dir /path/to/experiment \
    --fov 3 --timepoint 0

# Step 2 — FOV 3
conda activate isim-dexp-deconvolve
python 2_deconvolution/dexp_deconvolve.py \
    --working_dir /path/to/experiment \
    --fov 3 --timepoint 0

# Step 3 — FOV 3
conda activate isim-segment
python 3_segmentation/segment.py \
    --working_dir /path/to/experiment \
    --fov 3 --timepoint 0

# Combine (any step) — run after all FOV tasks complete
conda activate isim-combine
python 1_denoising/combine.py --working_dir /path/to/experiment
```

---

## Repository structure

```
neuromast-snapshot-parallel-processing/
├── run_pipeline.py             # Pipeline orchestrator (local + SLURM)
├── dispatch.sh                 # SLURM dispatcher (reads config, submits steps 1–3)
├── install_environments.sh     # Installs all conda environments
├── cleanup_intermediates.py    # Removes per-FOV zarrs after successful combine
├── 0_convert/
│   ├── convert_and_config.py   # NDTiff → OME-Zarr + config.yml
│   └── convert.sh              # SLURM wrapper
├── 1_denoising/
│   ├── denoise.py              # N2V denoising (per FOV)
│   ├── denoise.sh              # SLURM wrapper (array)
│   ├── combine.py              # QC + assemble → denoised.zarr
│   ├── combine.sh              # SLURM wrapper
│   └── model_3D_20231206/      # Pre-trained N2V model weights
├── 2_deconvolution/
│   ├── dexp_deconvolve.py      # ADMM deconvolution (per FOV)
│   ├── dexp_deconvolve.sh      # SLURM wrapper (array, preempted GPU)
│   ├── combine.py              # QC + assemble → deconvolved.zarr
│   ├── combine.sh              # SLURM wrapper
│   └── PSFs/                   # Point spread functions (green, red channels)
├── 3_segmentation/
│   ├── segment.py              # Cellpose segmentation (per FOV)
│   ├── segment.sh              # SLURM wrapper (array, preempted GPU)
│   ├── combine.py              # QC + assemble → segmented.zarr
│   ├── combine.sh              # SLURM wrapper
│   └── models/                 # Custom Cellpose model weights
├── environments/               # Conda environment YML files
└── utils/
    ├── config_utils.py         # config.yml read/write helpers
    ├── zarr_utils.py           # OME-Zarr utilities
    └── combine_utils.py        # QC and HCS assembly helpers
```

---

## config.yml

Written by Step 0, consumed by all downstream steps. Key sections:

```yaml
data:
  experiment_name: <name>
  source_dir: /path/to/raw
  working_dir: /path/to/experiment
  n_fovs: <int>
  n_channels: <int>
  z_slices: <int>
  channel_names: [Channel1, Channel2]
  voxel_size_zyx: [0.25, 0.075, 0.075]  # µm; iSim defaults if absent from metadata
```

Denoising, deconvolution, and segmentation parameters are also stored in `config.yml` and can be edited before running downstream steps.

---

## HPC environment notes

- **Cluster:** Bruno (CZ Biohub SLURM cluster)
- **Login:** `allyson.ryan@login.bruno.czbiohub.org`
- **GPUs:** RTX 5090 (Blackwell, CUDA 12+)
- **`/hpc/` is mounted locally** — use `/hpc/...` paths directly for file operations; SSH is only needed for SLURM submission.
- The `isim-denoise` environment intentionally uses `tensorflow-cpu` to avoid TF 2.21 incompatibility with the RTX 5090 (SM 12.0a). GPU inference for N2V is not required given per-FOV volume sizes.
- GPU environments (`isim-dexp-deconvolve`, `isim-segment`) require CUDA activation scripts written by `install_environments.sh` to expose pip-installed NVIDIA libraries on `LD_LIBRARY_PATH`.
