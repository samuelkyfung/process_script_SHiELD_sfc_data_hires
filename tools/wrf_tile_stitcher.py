#!/usr/bin/env python3
"""
wrf_tile_stitcher.py
--------
Stitch a WRF/WPS binary geogrid static dataset into a single NetCDF file

First, download the WRF binary static data from:
    https://www2.mmm.ucar.edu/wrf/site/access_code/geog_data.html
e.g.
    wget https://www2.mmm.ucar.edu/wrf/src/wps_files/modis_landuse_20class_30s_with_lakes.tar.bz2
    tar -xvjf modis_landuse_20class_30s_with_lakes.tar.bz2
    wget https://www2.mmm.ucar.edu/wrf/src/wps_files/cglc_modis_lcz_global.tar.gz 
    tar -xvzf cglc_modis_lcz_global.tar.gz

Example
--------
    ./wrf_tile_stitcher.py --input-dir ${idir} --output-nc ${output_nc} --varname {varname}

Developed with AI assistance (Claude, Anthropic) for code generation and debugging.
"""

import os
import glob
import numpy as np
import netCDF4 as nc
import argparse
import re
import sys

# ---------------------------------------------------------------------
# Helper functions
def parse_bool(val, default=False):
    if val is None:
        return default
    return str(val).strip().lower() in ("yes", "true", "1")


def read_index(idir):
    index_config = {}
    with open(f"{idir}/index", "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                index_config[key] = val
    return index_config


def get_src_dtype(wordsize, signed, endian):
    base = "i" if signed else "u"
    endian_char = ">" if endian.startswith("big") else "<"
    return np.dtype(f"{base}{wordsize}").newbyteorder(endian_char)


def get_out_dtype(vtype, wordsize, signed):
    if vtype == "continuous":
        return "f4"
    if vtype == "categorical":
        base = "i" if signed else "u"
        size = {1: 1, 2: 2, 4: 4}[wordsize]
        return f"{base}{size}"
    sys.exit("ERROR: 'type' in index file must be 'categorical' or 'continuous'")


# ---------------------------------------------------------------------
def wrf_sticher(idir, output_filename, varname):
    odir = os.path.dirname(output_filename)
    if odir and not os.path.exists(odir):
        os.makedirs(odir)

    index_config = read_index(idir)

    # Required in index file
    if "type" not in index_config:
        sys.exit("ERROR: index file is missing required key 'type'.")

    vtype = index_config["type"].strip().lower()

    tile_x = int(index_config["tile_x"])
    tile_y = int(index_config["tile_y"])
    dx = float(index_config["dx"])
    dy = float(index_config["dy"])
    known_lat = float(index_config["known_lat"])
    known_lon = float(index_config["known_lon"])

    # Optional in index file, otherwise set as default
    wordsize      = int(index_config.get("wordsize", 1))
    signed        = parse_bool(index_config.get("signed"), default=False)
    endian        = index_config.get("endian", "big").strip().lower()
    scale_factor  = float(index_config.get("scale_factor", 1.0))
    tile_bdr      = int(index_config.get("tile_bdr", 0))
    tile_z        = int(index_config.get("tile_z", 1))
    row_order     = index_config.get("row_order", "bottom_top").strip().lower()
    known_x       = float(index_config.get("known_x", 1))
    known_y       = float(index_config.get("known_y", 1))
    projection    = index_config.get("projection", "regular_ll")
    description   = index_config.get("description", "")
    missing_value = index_config.get("missing_value")
    missing_value = float(missing_value) if missing_value is not None else None

    src_dtype = get_src_dtype(wordsize, signed, endian)
    out_dtype = get_out_dtype(vtype, wordsize, signed)
    big_endian = endian.startswith("big")

    print(f"Dataset: type={vtype} wordsize={wordsize} signed={signed} "
          f"endian={endian} scale_factor={scale_factor} tile_bdr={tile_bdr} "
          f"tile_z={tile_z} row_order={row_order} projection={projection}")

    # Keep files names with pattern of {#####}-{#####}.{#####}-{#####}
    #tile_files = sorted([os.path.basename(f) for f in glob.glob(os.path.join(idir, "*"))
    #                     if re.match(r"^\d{5}-\d{5}\.\d{5}-\d{5}$", os.path.basename(f))])
    tile_files = sorted([os.path.basename(f) for f in glob.glob(os.path.join(idir, "*")) if "index" not in f])
    if not tile_files:
        sys.exit("ERROR: no tile files {#####}-{#####}.{#####}-{#####} found in "+ f"{idir}")
    
    x_part, y_part = tile_files[-1].split(".", 1)
    print(x_part)
    global_x = int(x_part.split("-")[1])
    global_y = int(y_part.split("-")[1])

    # Coordinate arrays, accounting for known_x/known_y/row_order 
    lons = known_lon + (np.arange(1, global_x + 1) - known_x) * dx

    if row_order == "bottom_top": # row 1 is the southernmost row, reverse the order
        lats_s2n = known_lat + (np.arange(1, global_y + 1) - known_y) * dy
        lats = lats_s2n[::-1]
    else: # top_bottom: row 1 is the northernmost row
        lats = known_lat - (np.arange(1, global_y + 1) - known_y) * dy

    # Create the empty NetCDF layout 
    with nc.Dataset(output_filename, "w", format="NETCDF4") as outnc:
        outnc.createDimension("lat", global_y)
        outnc.createDimension("lon", global_x)
        if tile_z > 1:
            outnc.createDimension("lev", tile_z)
            var_dims = ("lev", "lat", "lon")
            chunksizes = (tile_z, tile_y, tile_x)
        else:
            var_dims = ("lat", "lon")
            chunksizes = (tile_y, tile_x)

        latitudes  = outnc.createVariable("lat", "f4", ("lat",))
        longitudes = outnc.createVariable("lon", "f4", ("lon",))

        create_kwargs = dict(zlib=True, complevel=4, chunksizes=chunksizes)
        if missing_value is not None:
            create_kwargs["fill_value"] = missing_value

        var = outnc.createVariable(varname, out_dtype, var_dims, **create_kwargs) # **create_kwargs brings create_kwargs dictionary as input parameters
        var.set_auto_maskandscale(False) # values computed with scale_factor and missing values applied, disable netCDF4's automatic CF scale/offset and mask handling to avoid double-applying

        outnc.description = description
        outnc.projection = projection

        latitudes.units = "degrees_north"
        longitudes.units = "degrees_east"

        # Pass index-file metadata through as variable attributes
        int_attrs = {"tile_x", "tile_y", "tile_z", "tile_bdr",
                             "wordsize", "category_min", "category_max"}
        float_attrs = {"dx", "dy", "known_lat", "known_lon",
                               "known_x", "known_y"}

        for attr, value in index_config.items():
            out_attr = attr
            
            try:
                if attr in int_attrs:
                    value = int(value)
                elif attr in float_attrs:
                    value = float(value)
                setattr(var, out_attr, value)
            except Exception:
                pass

        longitudes[:] = lons.astype("f4")
        latitudes[:] = lats.astype("f4")

        # Process files sequentially
        tile_files_full = [f for f in glob.glob(os.path.join(idir, "*")) if "index" not in f]
        print(f"Found {len(tile_files_full)} binary tiles. Stitching data...")

        core_y = tile_y
        core_x = tile_x
        raw_y = tile_y + 2 * tile_bdr
        raw_x = tile_x + 2 * tile_bdr
        n_elements = tile_z * raw_y * raw_x

        for tile_path in tile_files_full:
            filename = os.path.basename(tile_path)
            try:
                x_part, y_part = filename.split(".")
                x_start, x_end = map(int, x_part.split("-"))
                y_start, y_end = map(int, y_part.split("-"))
            except ValueError:
                continue

            with open(tile_path, "rb") as f:
                raw_bytes = f.read()

            flat = np.frombuffer(raw_bytes, dtype=src_dtype, count=n_elements)

            tile_data = flat.reshape((tile_z, raw_y, raw_x))

            # Process halo/overlap border
            if tile_bdr > 0:
                tile_data = tile_data[:, tile_bdr:tile_bdr + core_y, tile_bdr:tile_bdr + core_x]

            # Flip vertically only if the file stores south-to-north (bottom_top)
            if row_order == "bottom_top":
                tile_data = np.flip(tile_data, axis=1)

            # Decode to physical values
            values = tile_data.astype(np.float64)
            if missing_value is not None:
                valid = values != missing_value
            else:
                valid = np.ones_like(values, dtype=bool)
            if vtype == "continuous" and scale_factor != 1.0:
                values = np.where(valid, values * scale_factor, values)
            elif scale_factor != 1.0:
                values = np.where(valid, values * scale_factor, values)

            out_values = values.astype(var.dtype)

            x0, x1 = x_start - 1, x_end
            y0 = global_y - y_end
            y1 = global_y - (y_start - 1)

            if tile_z > 1:
                var[:, y0:y1, x0:x1] = out_values
            else:
                var[y0:y1, x0:x1] = out_values[0, :, :]

    print(f"\nSuccessfully created: '{output_filename}'")

def parse_args_fn():
    parser = argparse.ArgumentParser(description="Stich the Binary static data in WRF into netcdf")
    parser.add_argument("--input-dir", required=True, help="Directory of the WRF binary data")
    parser.add_argument("--output-nc", required=True, help="Output file name for the netcdf file")
    parser.add_argument("--varname", required=True, help="Variable name to represent this data")
    return parser.parse_args()


def main():
    args = parse_args_fn()

    wrf_sticher(args.input_dir, args.output_nc, args.varname)


if __name__ == "__main__":
    main()
