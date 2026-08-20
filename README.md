# shield_sfc_data_hires_update
Scripts to update sfc_data.nc file for high-resolution SHiELD simulations

## Summary
- `./tools/wrf_tile_stitcher.py`: Helper script for stiching WRF static binary data into NetCDF
- `./processing_script/update_sfc_data.py`: Generic regridder to update any variable in `sfc_data.nc` from source NetCDF file (higher resolution) on a global/regular lat-lon grid 
- `./processing_script/update_sfc_zorl.py`: Update the `zorl` (surface roughness length) in `sfc_data.nc` based on `vtype`. zorl mapping table currently hard coded in the script. 
- `./processing_script/update_sfc_slmsk.py`: Update the `slmsk` (land-sea mask) as 0 in `sfc_data.nc` based on `vtype` and `stype` == 0 (i.e. water). 
- `./processing_script/update_sfc_smooth.py`: Smooth selected variable in `sfc_data.nc` that with "blocky" pattern inherit from coarser resolution input. 
- `./sample_run_script.sh`: A sample run script to use above `update_*.py` for creating new `sfc_data.nc` for high-resolution SHiELD simulations


## Installation
1. Clone the directory
`git clone https://github.com/samuelkyfung/process_script_SHiELD_sfc_data_hires.git`

2. Install dependencies
`pip install -r requirements.txt`

## Usage
- The `sample_run_script.sh` can execute the `sfc_data.nc` update process
1. Edit following variables
	- `processing_script_path`: Directory of the `./processing_script` in the local machine
	- `sfc_data_path`: Directory that store the original and new `sfc_data.nc` created
	- `modis_1km_vtype_nc`: NetCDF file for 1 km MODIS land use land cover dataset to be used in the `update_sfc_data.py` for `vtype` update in Expt 1
	- `stago_1km_stype_nc`: NetCDF file for 1 km STATSGO top soil type dataset to be used in the `update_sfc_data.py` for `stype` update in Expt 2
	- `block`: Number of grids that values group into blocks ~ int(12 / {res_in_km}) to be used in `update_sfc_smooth.py` in Expt 3-5
2. Make the run_script as executable and run the script
	- `chmod +x sample_run_script.sh`
	- ./sample_run_script.sh



