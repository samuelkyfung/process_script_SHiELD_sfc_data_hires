#!/usr/bin/env python3
"""
update_sfc_smooth.py
--------
Smooth selected sfc_data.nc variables from coarse "blocky" values up to the
fine target resolution, using block-center subsampling + linear
interpolation + Gaussian smoothing (same method as the original canopy
smoothing script).

Each variable can be smoothed over one of THREE domains, chosen per-variable via
--vars_opt:
    land   - interpolate over land cells only (slmsk != 0)
    ocean  - interpolate over ocean/water cells only (slmsk == 0)
    all    - interpolate over all cells

Regardless of domain, a few variables get a variable-specific override on
water cells after smoothing (matching the physical meaning of the field):
    canopy        -> water cells forced to 0
    smc, slc      -> water cells forced to 1

Examples
--------
    ./update_sfc_smooth.py \
        --sfc-file /path/to/sfc_data.vtype_stype_slmsk.nc \
        --out-file /path/to/sfc_data.vtype_stype_slmsk_canopy_soilinit_metinit.nc \
        --block-size 12 --sigma 12 \
        --vars_opt "canopy:land,stc:land,smc:land,slc:land,f10m:all,t2m:all,q2m:all,uustar:all,ffmm:all,tisfc:land"

"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import netCDF4 as nc
from scipy.interpolate import RegularGridInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter

# ---------------------------------------------------------------------
DOMAIN_CHOICES = ("land", "ocean", "all")
# ---------------------------------------------------------------------


def parse_args_fn():
    p = argparse.ArgumentParser(
        description="Smooth coarse-block sfc_data.nc variables to fine "
                     "resolution over a chosen land/ocean/all domain.")

    p.add_argument(
        "--sfc-file",
        required=True,
        type=Path,
        help="Path to the input sfc_data*.nc file (must already contain "
             "a valid slmsk field and the variables being smoothed). Used "
             "as the copy source when --out-file doesn't exist yet.")

    p.add_argument(
        "--out-file",
        type=Path,
        default=None,
        help="Path to write the updated file to. Defaults to "
             "<sfc-file stem>.smooth_updated.nc if not given.")

    p.add_argument(
        "--append",
        action="store_true",
        help="If --out-file already exists, edit it directly instead of "
             "re-copying from --sfc-file. Use this to chain onto the "
             "output of another update script, or to edit a file in "
             "place by setting --out-file equal to --sfc-file. No backup "
             "is made -- make sure you have one if needed before running.")

    p.add_argument(
        "--block-size", required=True, type=int,
        help="Coarse block size in fine-grid cells.")

    p.add_argument(
        "--sigma", type=float, default=None,
        help="Gaussian smoothing sigma. Defaults to --block-size if not given.")

    p.add_argument(
        "--vars_opt", required=True,
        help="Comma-separated var:domain pairs specifying exactly which "
             "variables to smooth and which domain each uses, e.g. "
             "'canopy:land,smc:land,f10m:all,tisfc:ocean'. domain must be "
             "one of land/ocean/all. This is the only source of "
             "variable/domain choices -- nothing is hardcoded.")

    return p.parse_args()


def parse_var_domain(spec):
    pairs = {}
    for pair in spec.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if ":" not in pair:
            sys.exit(f"ERROR: '--vars_opt' entry '{pair}' is not in var:domain "
                      f"format.")
        var, domain = pair.split(":", 1)
        var = var.strip()
        domain = domain.strip().lower()
        if domain not in DOMAIN_CHOICES:
            sys.exit(f"ERROR: invalid domain '{domain}' for var '{var}'. "
                      f"Must be one of {DOMAIN_CHOICES}.")
        pairs[var] = domain
    if not pairs:
        sys.exit("ERROR: '--vars_opt' did not contain any valid var:domain pairs.")
    return pairs


def blocky_to_fine(var, blocky_data, slmsk, domain, block_size=12, sigma=12.0):
    """Interpolate a coarse-block field up to the fine grid, restricted to
    the given domain ('land', 'ocean', or 'all')."""
    grid_2d_data = np.squeeze(blocky_data)
    grid_2d_data_org = grid_2d_data.copy()

    if domain == "land":
        in_domain = slmsk != 0
    elif domain == "ocean":
        in_domain = slmsk == 0
    else:  # "all"
        in_domain = np.ones_like(slmsk, dtype=bool)

    grid_2d_data = grid_2d_data.astype(np.float64)
    if domain != "all":
        grid_2d_data[~in_domain] = np.nan

    half_block = block_size // 2
    coarse_idx_y = np.arange(half_block, grid_2d_data.shape[-2], block_size)
    coarse_idx_x = np.arange(half_block, grid_2d_data.shape[-1], block_size)

    clean_coarse = grid_2d_data[np.ix_(coarse_idx_y, coarse_idx_x)]

    coarse_Y, coarse_X = np.meshgrid(coarse_idx_y, coarse_idx_x, indexing="ij")
    mask_valid = ~np.isnan(clean_coarse)

    if np.any(mask_valid):
        coarse_valid_coords = np.array([coarse_Y[mask_valid], coarse_X[mask_valid]]).T
        coarse_valid_values = clean_coarse[mask_valid]
        nearest_fill = NearestNDInterpolator(coarse_valid_coords, coarse_valid_values)
        clean_coarse_filled = np.where(mask_valid, clean_coarse, nearest_fill(coarse_Y, coarse_X))
    else:
        clean_coarse_filled = clean_coarse

    coarse_interp = RegularGridInterpolator(
        (coarse_idx_y, coarse_idx_x), clean_coarse_filled,
        method="linear", bounds_error=False, fill_value=None
    )

    fine_y = np.arange(grid_2d_data.shape[-2])
    fine_x = np.arange(grid_2d_data.shape[-1])
    fine_Y, fine_X = np.meshgrid(fine_y, fine_x, indexing="ij")

    smooth_high_res = coarse_interp((fine_Y, fine_X))
    smooth_high_res = gaussian_filter(smooth_high_res, sigma=sigma, mode="nearest")

    # Cells outside the chosen interpolation domain keep their original
    # (un-smoothed) value by default.
    if domain != "all":
        smooth_high_res[~in_domain] = grid_2d_data_org[~in_domain]

    # Variable-specific physical override on water cells, regardless of
    # which domain was used for the interpolation itself.
    if var == "canopy":
        smooth_high_res[slmsk == 0] = 0
    elif var in ("smc", "slc"):
        smooth_high_res[slmsk == 0] = 1

    # Bound values
    if var == "canopy":
        smooth_high_res = np.clip(smooth_high_res, 0.0, 0.5)
    elif var in ("smc", "slc"):
        smooth_high_res = np.clip(smooth_high_res, 0.0, 1.0)

    return smooth_high_res.reshape(blocky_data.shape)


def main():
    args = parse_args_fn()

    sfc_file = args.sfc_file
    if not sfc_file.exists():
        sys.exit(f"ERROR: input file not found: {sfc_file}")

    out_file = args.out_file if args.out_file else sfc_file.with_suffix(".smooth_updated.nc")
    same_file = out_file.resolve() == sfc_file.resolve()

    if args.append and out_file.exists():
        print(f"Appending update to existing file: {out_file}")
        target_file = out_file
    else:
        if args.append:
            print(f"--append given but {out_file} does not exist yet; "
                  f"creating it from {sfc_file}")
        if same_file:
            sys.exit(
                "ERROR: --out-file is the same as --sfc-file but the file "
                "doesn't exist for --append editing, and copying a file "
                "onto itself is unsafe. Either use --append with an "
                "existing --out-file, or point --out-file somewhere else."
            )
        print(f"Copying {sfc_file} -> {out_file}")
        shutil.copyfile(sfc_file, out_file)
        target_file = out_file

    sigma = args.sigma if args.sigma is not None else args.block_size
    var_domain = parse_var_domain(args.vars_opt)

    print("Opening", target_file)
    ds = nc.Dataset(target_file, "r+")

    if "slmsk" not in ds.variables:
        ds.close()
        sys.exit(f"ERROR: 'slmsk' variable not found in {target_file}")
    slmsk = np.squeeze(ds.variables["slmsk"][:])

    for var, domain in var_domain.items():
        if var not in ds.variables:
            print(f"WARNING: '{var}' not found in {target_file}, skipping.")
            continue

        blocky_data_raw = ds.variables[var][:]

        if blocky_data_raw.ndim == 4:
            nlev = blocky_data_raw.shape[1]
            for ilev in range(nlev):
                blocky_data = blocky_data_raw[:, ilev, :, :]
                smooth_high_res = blocky_to_fine(
                    var, blocky_data, slmsk, domain,
                    block_size=args.block_size, sigma=sigma)
                ds.variables[var][:, ilev, :, :] = smooth_high_res
        else:
            blocky_data = blocky_data_raw
            smooth_high_res = blocky_to_fine(
                var, blocky_data, slmsk, domain,
                block_size=args.block_size, sigma=sigma)
            ds.variables[var][:] = smooth_high_res

        print(f"Successfully smoothed '{var}' (domain={domain}) -> {target_file}")

    ds.close()
    print("Done.")
    print(f"Output processed in: {target_file}")


if __name__ == "__main__":
    main()
