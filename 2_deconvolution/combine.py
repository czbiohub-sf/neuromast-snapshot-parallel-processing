"""Step 2 combine — QC + assemble deconvolved HCS zarr."""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.config_utils import load_config
from utils.combine_utils import run_combine

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--working_dir", required=True)
    args = p.parse_args()
    working_dir = Path(args.working_dir)
    cfg = load_config(working_dir)
    run_combine(
        working_dir      = working_dir,
        step_dir_name    = "2_deconvolution",
        output_zarr_name = "deconvolved.zarr",
        hcs_ref_glob     = "1_denoising/denoised.zarr/*/*/*",
        channel_names    = cfg["data"]["channel_names"],
        dtype            = np.float32,
        cfg              = cfg,
    )

if __name__ == "__main__":
    main()
