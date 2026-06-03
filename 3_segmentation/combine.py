"""Step 3 combine — QC + assemble segmentation mask HCS zarr."""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.config_utils import load_config
from utils.combine_utils import run_combine

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--working_dir", required=True)
    p.add_argument("--force", action="store_true",
                   help="Proceed with assembly even if FOVs fail QC.")
    args = p.parse_args()
    working_dir = Path(args.working_dir)
    cfg = load_config(working_dir)
    run_combine(
        working_dir      = working_dir,
        step_dir_name    = "3_segmentation",
        output_zarr_name = "membrane_masks.zarr",
        hcs_ref_glob     = "2_deconvolution/deconvolved.zarr/*/*/*",
        channel_names    = ["labels"],
        dtype            = np.uint16,
        cfg              = cfg,
        min_nonzero      = 1e-5,  # segmentation masks are sparse; lower threshold than image data
        force            = args.force,
    )

if __name__ == "__main__":
    main()
