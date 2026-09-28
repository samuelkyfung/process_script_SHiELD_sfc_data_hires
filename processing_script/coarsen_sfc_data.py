#!/usr/bin/env python3
"""
coarsen_sfc_data.py
--------
Coarsen selected sfc_data.nc variables into block_size x block_size blocks.
Methods supported: mean, majority
Optional mask variable can be used to excluded the grid from coarsening. 
e.g. if 'slmsk' is passed as --mask-var, for grid that slmsk == 0 will be skipped

Examples
--------
    ./coarsen_sfc_data.py \
        --sfc-file sfc_data.tile8.nc \
        --out-file sfc_data.coarsened5x5.tile8.nc \
        --vars_opt "zorl:mean,vtype:majority" \
        --block-size 5 \
        --mask-var slmsk

"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import netCDF4 as nc

# ---------------------------------------------------------------------
METHOD_CHOICES = ("mean", "majority")
# ---------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Coarsen sfc_data.nc variables and broadcast back to the original grid.")
    parser.add_argument("--sfc-file", required=True, type=Path,
                    help="Input sfc_data.nc file")
    parser.add_argument("--out-file", type=Path, default=None,
                    help="Output file name")
    parser.add_argument("--append", action="store_true",
                    help="If --append is set and --out-file already exists, update in place")
    parser.add_argument("--block-size", required=True, type=int,
                    help="Block size in grid cells (e.g. 5 for a 5x5 block).")
    parser.add_argument("--vars_opt", required=True,
                    help="Comma-separated var:method pairs, e.g. 'vtype:majority,stype:majority,zorl:mean'. Method must be 'mean' (continuous) or "
                         "'majority' (categorical).")
    parser.add_argument("--time-index", type=int, default=0,
                    help="Time index to read/write if variables have a leading time dimension")
    parser.add_argument("--mask-var", default=None,
                    help="Optional mask variable name (e.g. 'slmsk'). Cells where this variable == 0 are excluded and left unchanged")

    return parser.parse_args()


def var_methods_check(spec):
    pairs = {}
    for pair in spec.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if ":" not in pair:
            sys.exit(f"ERROR: '--vars_opt' entry '{pair}' is not in var:method format.")
        var, method = pair.split(":", 1)
        var, method = var.strip(), method.strip().lower()
        if method not in METHOD_CHOICES:
            sys.exit(f"ERROR: invalid method '{method}' for var '{var}'. Must be one of {METHOD_CHOICES}.")
        pairs[var] = method
    if not pairs:
        sys.exit("ERROR: '--vars_opt' did not contain any valid var:method pairs.")
    return pairs


def get_2d(var, time_index):
    if var.ndim == 3:
        return np.array(var[time_index, :, :])
    return np.array(var[:, :])


def set_2d(var, time_index, arr):
    if var.ndim == 3:
        var[time_index, :, :] = arr.astype(var.dtype)
    else:
        var[:, :] = arr.astype(var.dtype)


def coarsen_block(data, block_size, method, mask=None):
    ny, nx = data.shape
    out = data.astype(np.float64).copy()

    for y0 in range(0, ny, block_size):
        y1 = min(y0 + block_size, ny)
        for x0 in range(0, nx, block_size):
            x1 = min(x0 + block_size, nx)
            block = data[y0:y1, x0:x1]

            if mask is not None:
                mask_block = mask[y0:y1, x0:x1]
                valid = mask_block != 0
            else:
                valid = np.ones_like(block, dtype=bool)

            if not np.any(valid):
                continue  # no valid (e.g. land) cells in this block; leave as-is

            vals = block[valid]
            if method == "mean":
                agg = np.mean(vals)
            else:  # majority
                v, c = np.unique(vals, return_counts=True)
                agg = v[np.argmax(c)]

            sub_out = out[y0:y1, x0:x1]
            sub_out[valid] = agg
            out[y0:y1, x0:x1] = sub_out

    return out


def main():
    args = parse_args()

    sfc_file = args.sfc_file
    if not sfc_file.exists():
        sys.exit(f"ERROR: input file not found: {sfc_file}")

    out_file = args.out_file if args.out_file else sfc_file.with_suffix(".coarsened.nc")
    same_file = out_file.resolve() == sfc_file.resolve()

    if args.append:
        try:
            ds_out = nc.Dataset(args.out_file, "a")
            print(f"Appending update to existing file: {args.out_file}")
        except (FileNotFoundError, OSError):
            print(f"--append given but {args.out_file} does not exist yet; "
                  f"creating it from {args.sfc_file}")
            shutil.copyfile(args.sfc_file, args.out_file)
            ds_out = nc.Dataset(args.out_file, "a")
    else:
        print("Writing output: ", args.out_file)
        shutil.copyfile(args.sfc_file, args.out_file)
        ds_out = nc.Dataset(args.out_file, "a")


    var_methods = var_methods_check(args.vars_opt)

    mask = None
    if args.mask_var:
        if args.mask_var not in ds_out.variables:
            ds_out.close()
            sys.exit(f"ERROR: mask variable '{args.mask_var}' not found in {target_file}")
        mask = get_2d(ds_out.variables[args.mask_var], args.time_index)
        print(f"Using '{args.mask_var}' as mask: ({args.mask_var}==0) will be excluded and left unchanged.")

    for var, method in var_methods.items():
        if var not in ds_out.variables:
            print(f"WARNING: '{var}' not found in {target_file}, skipping.")
            continue

        vobj = ds_out.variables[var]
        data = get_2d(vobj, args.time_index)
        coarsened = coarsen_block(data, args.block_size, method, mask=mask)
        set_2d(vobj, args.time_index, coarsened)
        print(f"Coarsened '{var}' with {args.block_size}x{args.block_size} blocks (method={method})")

    ds_out.close()
    print(f"Done. Output file: {args.out_file}")


if __name__ == "__main__":
    main()
