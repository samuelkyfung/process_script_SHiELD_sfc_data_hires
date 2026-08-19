#!/usr/bin/env python3
"""
update_sfc_slmsk.py
--------
Update the slmsk (land-sea mask) field of an sfc_data.nc file so that any
cell where vtype == 0 or stype == 0 (i.e. water, from the high-resolution
vtype/stype regridding) is also marked as water (slmsk = 0).

Examples
--------
    ./update_sfc_slmsk.py --sfc-file /path/to/sfc_data.vtype_stype.nc \
                          --out-file /path/to/sfc_data.vtype_stype.nc \
                          --append

"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import netCDF4 as nc

# ---------------------------------------------------------------------

def parse_args_fn():
    parser = argparse.ArgumentParser(description="Update slmsk in sfc_data.nc based on vtype/stype water points")

    parser.add_argument("--sfc-file", required=True, type=Path,
                        help="Input sfc_data.nc file")
    parser.add_argument("--out-file", type=Path, default=None,
                        help="Output sfc_data.nc file. Default to "
                             "<sfc-file stem>.slmsk_updated.nc if not given")
    parser.add_argument("--append", action="store_true", 
                        help="If --out-file same as --sfc-file, use --append flag "
                             "to edit sfc-file directly")
    return parser.parse_args()


def main():
    args = parse_args_fn()

    sfc_file = args.sfc_file
    if not sfc_file.exists():
        sys.exit(f"ERROR: input file not found: {sfc_file}")

    out_file = args.out_file if args.out_file else sfc_file.with_suffix(".slmsk_updated.nc")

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

    print("Opening", target_file)
    ds = nc.Dataset(target_file, "r+")

    for req in ("vtype", "stype", "slmsk"):
        if req not in ds.variables:
            ds.close()
            sys.exit(f"ERROR: '{req}' variable not found in {target_file}")

    vtype = ds.variables["vtype"][:]
    stype = ds.variables["stype"][:]
    slmsk = ds.variables["slmsk"][:]

    # Water points per vtype/stype, but slmsk currently says land (i.e. = 1)
    invalid_land_mask = ((vtype == 0) | (stype == 0)) & (slmsk != 0)
    count = int(np.sum(invalid_land_mask))
    print(f"Found {count:,} invalid land points (vtype/stype water but slmsk != 0).")

    if count > 0:
        slmsk[invalid_land_mask] = 0
        ds.variables['slmsk'][:] = slmsk
        print(f"Successfully updated land mask and saved to: {out_file}")
    else:
        print(f"No bad points found. {target_file} written without slmsk changes.")

    ds.close()
    print(f"Done. Output 'slmsk' processed in: {target_file}")


if __name__ == "__main__":
    main()
