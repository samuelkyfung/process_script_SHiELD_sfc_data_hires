#!/usr/bin/env python3
"""
update_sfc_zorl.py
--------
Update the zorl (surface roughness length) field of an sfc_data.nc file
based on the existing vtype field already present in that file.

Examples
--------
    ./update_sfc_zorl.py --sfc-file /path/to/sfc_data.nc \
                         --out-file /path/to/sfc_data.nc \
                         --append

--------
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import netCDF4 as nc

# ---------------------------------------------------------------------
N_CATEGORIES = 21  # MODIS 21-class vtype table size (indices 0..21)

# Surface roughness length (zorl) lookup by vtype category.
# NOTE: no entries for 0 (water/lake), 17, or 21 -
# those cells keep their ORIGINAL zorl value untouched.
ZORL_TABLE = {
    1: 108.9,
    2: 265.3,
    3: 85.4,
    4: 82.6,
    5: 80.0,
    6: 5.0,
    7: 3.0,
    8: 85.6,
    9: 85.6,
    10: 15.0,
    11: 4.0,
    12: 13.0,
    13: 100.0,
    14: 25.0,
    15: 1.1,
    16: 1.1,
    18: 7.6,
    19: 5.0,
    20: 3.0,
}
# ---------------------------------------------------------------------


def parse_args_fn():
    parser = argparse.ArgumentParser(description="Update zorl in sfc_data.nc from its existing vtype field")
    parser.add_argument("--sfc-file", required=True, type=Path,
                        help="Input sfc_data.nc file")
    parser.add_argument("--out-file", type=Path, default=None,
                        help="Output sfc_data.nc file. Default to "
                             "<sfc-file stem>.zorl_updated.nc if not given")
    parser.add_argument("--append", action="store_true", 
                        help="If --out-file same as --sfc-file, use --append flag "
                             "to edit sfc-file directly")

    return parser.parse_args()


def main():
    args = parse_args_fn()

    sfc_file = args.sfc_file
    if not sfc_file.exists():
        sys.exit(f"ERROR: input file not found: {sfc_file}")

    out_file = args.out_file if args.out_file else sfc_file.with_suffix(".zorl_updated.nc")

    same_file = out_file.resolve() == sfc_file.resolve()

    if args.append and out_file.exists():
        print(f"Appending update to existing file: {out_file}")
        target_file = out_file
    else:
        if args.append:
            print(f"--append given but {out_file} does not exist yet; "
                  f"creating it from {sfc_file}")
        if same_file:
            sys.exit("ERROR: --out-file is the same as --sfc-file but the consider use --append with "
                     "existing --out-file, or use a new --out-file")
        print(f"Copying {sfc_file} -> {out_file}")
        shutil.copyfile(sfc_file, out_file)
        target_file = out_file

    print("Opening", target_file)
    ds = nc.Dataset(target_file, "a")

    if "vtype" not in ds.variables:
        ds.close()
        sys.exit("ERROR: 'vtype' variable not found in input file.")
    if "zorl" not in ds.variables:
        ds.close()
        sys.exit("ERROR: 'zorl' variable not found in input file.")

    vtype_var = ds.variables["vtype"]
    zorl_var = ds.variables["zorl"]

    # vtype/zorl are typically shaped (time, yaxis_1, xaxis_1); take time index 0
    vtype = np.array(vtype_var[0, :, :], dtype=np.int64)
    zorl_orig = np.array(zorl_var[0, :, :], dtype=np.float64)

    # Build lookup table indexed
    max_idx = max(N_CATEGORIES, int(vtype.max()) if vtype.size else 0)
    lut = np.full(max_idx + 1, np.nan)
    for k, v in ZORL_TABLE.items():
        lut[k] = v

    # Clip vtype values to valid lookup range just in case of stray values
    vtype_clipped = np.clip(vtype, 0, max_idx)
    zorl_mapped = lut[vtype_clipped]

    have_map = ~np.isnan(zorl_mapped)
    n_mapped = int(have_map.sum())
    print(f"zorl: updating {n_mapped:,} cells from vtype table")

    zorl_final = np.where(have_map, zorl_mapped, zorl_orig)
    zorl_var[0, :, :] = zorl_final.astype(zorl_var.dtype)

    ds.close()
    print(f"Done. Output 'zorl' processed in: {target_file}")


if __name__ == "__main__":
    main()
