#!/usr/bin/env python3
"""
update_sfc_data.py
--------
Generic regridder: update ANY variable in a regional sfc_data.nc from ANY
source NetCDF variable defined on a global/regular lat-lon grid, using a
selectable aggregation method.

MEMORY NOTE: for large source files (e.g. global 30-arcsecond datasets),
this script does NOT load the entire source array into memory. It first
computes the bounding box of the target (sfc_file) domain, then reads only
that bounding box (plus a small safety margin) directly from the source
NetCDF file on disk. This keeps memory usage proportional to your regional
domain size, not the global source file size.

Assumes the source lat/lon 1D coordinate arrays are monotonic (ascending
or descending) in the file, which is standard for virtually all global
lat-lon datasets. If they are NOT monotonic, the script falls back to a
full read with a warning. If your target domain straddles the antimeridian
/ 0-360 wrap point, the full longitude range is read (latitude is still
restricted), which is a conservative fallback.

Examples
--------
# Categorical landuse -> vtype, using majority vote, remapping water/lake
# categories (17, 21) to 0 after aggregation:

python ${update_sfc_data_script} \
    --sfc-file ${sfc_file} \
    --src-file ${modis_1km_vtype_nc} \
    --src-var landuse \
    --dst-var vtype \
    --method majority \
    --remap 17:0,21:0 \
    --out-file ${out_file}

"""

import argparse
import shutil
import sys
import time

import numpy as np
import netCDF4 as nc


# ---------------------------------------------------------------------
def half_spacing(arr, axis):
    """Half the local grid spacing along `axis`, same shape as arr, edges
    repeat the nearest interior spacing."""
    d = np.abs(np.diff(arr, axis=axis))
    if axis == 0:
        d = np.concatenate([d[:1], d], axis=0)
    else:
        d = np.concatenate([d[:, :1], d], axis=1)
    return d / 2.0


def parse_remap(spec):
    # for remapping based on remap
    # e.g. '17:0,21:0' -> {17: 0, 21: 0}
    if not spec:
        return {}
    mapping = {}
    for pair in spec.split(","):
        old, new = pair.split(":")
        mapping[float(old.strip())] = float(new.strip())
    return mapping


def get_fill_value(var, override=None):
    if override is not None:
        return override
    for attr in ("_FillValue", "missing_value"):
        if hasattr(var, attr):
            return float(getattr(var, attr))
    return None


def is_monotonic(arr):
    d = np.diff(arr)
    if np.all(d > 0):
        return "ascending"
    if np.all(d < 0):
        return "descending"
    return None


def bbox_index_range(coord_1d, order, val_min, val_max, pad=2):
    """Return (i0, i1) index range (Python slice, exclusive end) in the
    ORIGINAL file ordering that covers [val_min, val_max], with `pad`
    extra source pixels of safety margin on each side."""
    n = coord_1d.size
    if order == "ascending":
        i0 = np.searchsorted(coord_1d, val_min, side="left") - pad
        i1 = np.searchsorted(coord_1d, val_max, side="right") + pad
    else:  # descending: searchsorted needs an ascending view
        asc = coord_1d[::-1]
        j0 = np.searchsorted(asc, val_min, side="left") - pad
        j1 = np.searchsorted(asc, val_max, side="right") + pad
        # map ascending-view indices back to original descending indices
        i0 = n - j1
        i1 = n - j0
    i0 = max(i0, 0)
    i1 = min(i1, n)
    if i1 <= i0:
        i1 = min(i0 + 1, n)
    return i0, i1


# ---------------------------------------------------------------------
# Aggregation methods available for regridding data from dataset resolution
# to sfc_data.nc resolution
#
# Methods: majority, mean, min, max
# ---------------------------------------------------------------------
def agg_majority(block, fill_value, n_categories):
    vals = block.ravel()
    if fill_value is not None:
        vals = vals[vals != fill_value]
    if vals.size == 0:
        return np.nan
    counts = np.bincount(vals.astype(np.int64), minlength=n_categories + 1)
    counts[0] = 0  # category 0 is reserved for fill/no-data in most LU tables
    if counts.sum() == 0:
        return np.nan
    return float(np.argmax(counts))


def agg_mean(block, fill_value, **_):
    vals = block.ravel().astype(np.float64)
    if fill_value is not None:
        vals = vals[vals != fill_value]
    if vals.size == 0:
        return np.nan
    return float(vals.mean())


def agg_min(block, fill_value, **_):
    vals = block.ravel().astype(np.float64)
    if fill_value is not None:
        vals = vals[vals != fill_value]
    if vals.size == 0:
        return np.nan
    return float(vals.min())


def agg_max(block, fill_value, **_):
    vals = block.ravel().astype(np.float64)
    if fill_value is not None:
        vals = vals[vals != fill_value]
    if vals.size == 0:
        return np.nan
    return float(vals.max())


AGGREGATORS = {
    "majority": agg_majority,
    "mean": agg_mean,
    "min": agg_min,
    "max": agg_max,
}


def parse_args_fn():
    parser = argparse.ArgumentParser(
        description="Regrid a source NetCDF variable onto a regional "
                     "sfc_data.nc grid and update a target variable.")
    parser.add_argument("--sfc-file", required=True,
                         help="Path to the regional sfc_data.nc")
    parser.add_argument("--src-file", required=True,
                         help="Path to the source NetCDF file with regular lat lon grid")
    parser.add_argument("--src-var", required=True,
                         help="Variable name to read from the source file, e.g. 'landuse'")
    parser.add_argument("--src-lat-var", default="lat",
                         help="Name of the 1D latitude variable in the source file. Default: lat")
    parser.add_argument("--src-lon-var", default="lon",
                         help="Name of the 1D longitude variable in the source file. Default: lon")
    parser.add_argument("--dst-var", required=True,
                         help="Variable name to update in sfc_data.nc, e.g. 'vtype'")
    parser.add_argument("--out-file", required=True,
                         help="output file name, e.g. sfc_data_new.nc")
    parser.add_argument("--append", action="store_true",
                         help="If set and --out-file already exists, update it in place "
                              "instead of re-copying from --sfc-file. Use this to chain "
                              "multiple variable updates (e.g. vtype then zorl) into "
                              "the same output file across separate runs")
    parser.add_argument("--method", required=True,
                         choices=list(AGGREGATORS.keys()) + ["nearest"],
                         help="Aggregation method: 'majority' (for categorical data) "
                              "'mean', 'min', 'max' (for continuous fields) "
                              "or 'nearest' (single nearest source pixel, no aggregation)")
    parser.add_argument("--n-categories", type=int, default=None,
                         help="(majority method only) Number of categories. "
                              "Default: max(src data) + 1")
    parser.add_argument("--fill-value", type=float, default=None,
                         help="no-data value to ignore during aggregation in src-file")
    parser.add_argument("--remap", default=None,
                         help="Remapping src-file value to out-file value "
                              "e.g. '17:0,21:0' to remap categories 17 and 21 "
                              "to 0 after aggregation")
    return parser.parse_args()


# ---------------------------------------------------------------------
def main():
    args = parse_args_fn()

    # Load regional target grid
    ds_sfc = nc.Dataset(args.sfc_file, "r")
    geolon = ds_sfc.variables["geolon"][:].astype(np.float64)
    geolat = ds_sfc.variables["geolat"][:].astype(np.float64)
    ny, nx = geolon.shape
    ds_sfc.close()

    # ---- Open source file, but only read 1D coords + metadata first ----
    print("Reading source coordinates/metadata from", args.src_file)
    ds_src = nc.Dataset(args.src_file, "r")
    src_lat_full = ds_src.variables[args.src_lat_var][:].astype(np.float64)
    src_lon_full = ds_src.variables[args.src_lon_var][:].astype(np.float64)
    src_var_obj = ds_src.variables[args.src_var]
    fill_value = get_fill_value(src_var_obj, args.fill_value)

    lat_order = is_monotonic(src_lat_full)
    lon_order = is_monotonic(src_lon_full)

    if lat_order is None or lon_order is None:
        print("WARNING: source lat/lon are not monotonic; falling back to "
              "a full read (this may use a lot of memory).")
        src_data = src_var_obj[:]
        src_lat = src_lat_full
        src_lon = src_lon_full
        ds_src.close()

        if hasattr(src_data, "filled"):
            fv = fill_value if fill_value is not None else 255.0
            src_data = src_data.filled(fv)
            if fill_value is None:
                fill_value = fv

        if not np.all(np.diff(src_lon) > 0):
            order = np.argsort(src_lon)
            src_lon = src_lon[order]
            src_data = src_data[:, order]
        if src_lat[0] > src_lat[-1]:
            src_lat = src_lat[::-1]
            src_data = src_data[::-1, :]
    else:
        # Determine source lon convention (0-360 vs -180/180) from the
        # cheap 1D array, then adjust target lon to match.
        src_lon_0_360 = src_lon_full.min() >= -1e-6 and src_lon_full.max() > 180.0
        geolon_adj = geolon.copy()
        if src_lon_0_360:
            geolon_adj[geolon_adj < 0] += 360.0
        else:
            geolon_adj[geolon_adj > 180.0] -= 360.0

        dlat_src = abs(src_lat_full[1] - src_lat_full[0])
        dlon_src = abs(src_lon_full[1] - src_lon_full[0])

        dlon_half = half_spacing(geolon_adj, axis=1)
        dlat_half = half_spacing(geolat, axis=0)
        dlon_half = np.maximum(dlon_half, dlon_src)
        dlat_half = np.maximum(dlat_half, dlat_src)

        lat_min = float(np.min(geolat - dlat_half))
        lat_max = float(np.max(geolat + dlat_half))
        lon_min = float(np.min(geolon_adj - dlon_half))
        lon_max = float(np.max(geolon_adj + dlon_half))

        j0, j1 = bbox_index_range(src_lat_full, lat_order, lat_min, lat_max)

        if lon_min <= lon_max:
            i0, i1 = bbox_index_range(src_lon_full, lon_order, lon_min, lon_max)
        else:
            # target domain straddles the antimeridian/wrap point;
            # conservative fallback: read the full longitude range
            print("WARNING: target domain appears to straddle the lon wrap "
                  "point; reading full longitude range (latitude is still "
                  "restricted).")
            i0, i1 = 0, src_lon_full.size

        n_total = src_lat_full.size * src_lon_full.size
        n_subset = (j1 - j0) * (i1 - i0)
        print(f"Reading source subset rows[{j0}:{j1}] cols[{i0}:{i1}] "
              f"({n_subset:,} cells) instead of the full {n_total:,} cells "
              f"({100*n_subset/n_total:.2f}% of the source file).")

        src_data = src_var_obj[j0:j1, i0:i1]
        src_lat = src_lat_full[j0:j1]
        src_lon = src_lon_full[i0:i1]
        ds_src.close()

        if hasattr(src_data, "filled"):
            fv = fill_value if fill_value is not None else 255.0
            src_data = src_data.filled(fv)
            if fill_value is None:
                fill_value = fv

        # Normalize the (small) subset to ascending order for searchsorted
        if lon_order == "descending":
            src_lon = src_lon[::-1]
            src_data = src_data[:, ::-1]
        if lat_order == "descending":
            src_lat = src_lat[::-1]
            src_data = src_data[::-1, :]

    print(f"Source subset range: {np.nanmin(src_data):.3f} to "
          f"{np.nanmax(src_data):.3f}, fill_value={fill_value}")

    # Re-derive lon convention/adjustment against the (possibly subset) src_lon
    src_lon_0_360 = src_lon.min() >= -1e-6 and src_lon.max() > 180.0
    geolon_adj = geolon.copy()
    if src_lon_0_360:
        geolon_adj[geolon_adj < 0] += 360.0
    else:
        geolon_adj[geolon_adj > 180.0] -= 360.0

    nlat, nlon = src_data.shape
    dlat_src = abs(src_lat[1] - src_lat[0]) if nlat > 1 else 1.0
    dlon_src = abs(src_lon[1] - src_lon[0]) if nlon > 1 else 1.0

    n_categories = args.n_categories
    if args.method == "majority" and n_categories is None:
        valid = src_data[src_data != fill_value] if fill_value is not None else src_data
        n_categories = int(np.nanmax(valid))
        print(f"  Inferred n_categories={n_categories} from source data max")

    # Estimate each target cell's half-width/height in degrees
    dlon_half = half_spacing(geolon_adj, axis=1)
    dlat_half = half_spacing(geolat, axis=0)
    dlon_half = np.maximum(dlon_half, dlon_src)
    dlat_half = np.maximum(dlat_half, dlat_src)

    out = np.full((ny, nx), np.nan, dtype=np.float64)

    # Start regridding
    print(f"Regridding {ny} * {nx} = {ny*nx:,} target cells "
          f"(method={args.method}) ...")
    t0 = time.time()

    if args.method == "nearest":
        for j in range(ny):
            if j % 100 == 0:
                print(f"  row {j}/{ny}  ({time.time()-t0:.1f}s elapsed)", flush=True)
            lat_row = geolat[j, :]
            lon_row = geolon_adj[j, :]
            j_idx = np.clip(np.searchsorted(src_lat, lat_row), 0, nlat - 1)
            i_idx = np.clip(np.searchsorted(src_lon, lon_row), 0, nlon - 1)
            out[j, :] = src_data[j_idx, i_idx]
    else:
        aggregator = AGGREGATORS[args.method]
        for j in range(ny):
            if j % 100 == 0:
                print(f"  row {j}/{ny}  ({time.time()-t0:.1f}s elapsed)", flush=True)
            lat_row = geolat[j, :]
            lon_row = geolon_adj[j, :]
            dla_row = dlat_half[j, :]
            dlo_row = dlon_half[j, :]

            for i in range(nx):
                lon_c = lon_row[i]
                lat_c = lat_row[i]
                dlo = dlo_row[i]
                dla = dla_row[i]

                lon_min_c, lon_max_c = lon_c - dlo, lon_c + dlo
                lat_min_c, lat_max_c = lat_c - dla, lat_c + dla

                i0c = np.searchsorted(src_lon, lon_min_c, side="left")
                i1c = np.searchsorted(src_lon, lon_max_c, side="right")
                j0c = np.searchsorted(src_lat, lat_min_c, side="left")
                j1c = np.searchsorted(src_lat, lat_max_c, side="right")

                if i1c <= i0c:
                    i1c = i0c + 1
                if j1c <= j0c:
                    j1c = j0c + 1
                i0c = max(i0c, 0); i1c = min(i1c, nlon)
                j0c = max(j0c, 0); j1c = min(j1c, nlat)

                block = src_data[j0c:j1c, i0c:i1c]
                if block.size == 0:
                    jn = int(np.clip(np.searchsorted(src_lat, lat_c), 0, nlat - 1))
                    inn = int(np.clip(np.searchsorted(src_lon, lon_c), 0, nlon - 1))
                    out[j, i] = src_data[jn, inn]
                    continue

                val = aggregator(block, fill_value, n_categories=n_categories)
                out[j, i] = val

    print(f"Regridding finished in {time.time()-t0:.1f}s")

    # Optional value remapping on the final aggregated output
    remap = parse_remap(args.remap)
    if remap:
        for old_val, new_val in remap.items():
            mask = np.isclose(out, old_val)
            n = int(mask.sum())
            if n:
                print(f"Remapping {n:,} cells: {old_val} -> {new_val}")
                out[mask] = new_val

    # Write result into the target file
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

    if args.dst_var not in ds_out.variables:
        ds_out.close()
        sys.exit(f"ERROR: '{args.dst_var}' not found in {args.out_file}")

    dst = ds_out.variables[args.dst_var]

    # If src_file has nan value keep original destination value untouched
    orig = np.array(dst[:, :], dtype=np.float64)
    have_val = ~np.isnan(out)
    n_updated = int(have_val.sum())
    n_kept = int(out.size - n_updated)
    print(f"{args.dst_var}: updating {n_updated:,} cells, keeping original "
          f"value for {n_kept:,} cells with no valid source data")

    result = np.where(have_val, out, orig)

    dst[:, :] = result.astype(dst.dtype)

    ds_out.close()
    print(f"Done. Output {args.dst_var} processed in: {args.out_file}")


if __name__ == "__main__":
    main()
