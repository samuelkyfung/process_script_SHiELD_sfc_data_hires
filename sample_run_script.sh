#!/usr/bin/env bash

# Shell Run script to update the high resolution in sfc_data.nc

# Processing scripts
processing_script_path='/scratch/cimes/kf8430/process_script_SHiELD_sfc_data_hires/processing_script'
update_sfc_data_script="${processing_script_path}/update_sfc_data.py"
update_sfc_zorl_script="${processing_script_path}/update_sfc_zorl.py"
update_sfc_slmsk_script="${processing_script_path}/update_sfc_slmsk.py"
update_sfc_smooth_script="${processing_script_path}/update_sfc_smooth.py"

# Location of High resolution surface dataset
# For below datasets tools/wrf_tile_stitcher.py was used to stitch WRF static binary to nc files
modis_1km_vtype_nc='/scratch/cimes/kf8430/data_test/modis_landuse_20class_30s_with_lakes_nc/global_modis_21class_30s_fixed.nc'
stago_1km_stype_nc='/scratch/cimes/kf8430/data_test/statsgo_soiltype_top_16class_30s_nc/global_soiltype_top_16class_30s.nc'

# Location of all sfc_data.nc (original and new created by this script)
sfc_data_path='/scratch/cimes/kf8430/1km_sfc_data_newtest/'

# Some parameters for smoothing 
block='12' # Number of grids that values group into blocks ~ int(12 / {res_in_km})
sigma=${block} # sigma apply to the Gaussian smoothing (now taken same as ${block})

#---- Expt 1: Update vtype (together with zorl and slmsk) ----#
# Step 1: Update 1 km MODIS vtype (create new nc file)
sfc_file="${sfc_data_path}/sfc_data_org.nc"
out_file="${sfc_data_path}/sfc_data.vtype.nc"
# Categorical landuse -> vtype, using majority vote, remapping water/lake to 0
python ${update_sfc_data_script} \
    --sfc-file ${sfc_file} \
    --src-file ${modis_1km_vtype_nc} \
    --src-var landuse \
    --dst-var vtype \
    --method majority \
    --remap 17:0,21:0 \
    --out-file ${out_file}

# Step 2: Update zorl based on modis (in place update)
sfc_file="${sfc_data_path}/sfc_data.vtype.nc"
out_file="${sfc_data_path}/sfc_data.vtype.nc"
python /${update_sfc_zorl_script} \
        --sfc-file ${sfc_file} \
        --out-file ${out_file} \
        --append

# Step 3: Update slmsk based on new modis vtype (in place update)
sfc_file="${sfc_data_path}/sfc_data.vtype.nc"
out_file="${sfc_data_path}/sfc_data.vtype.nc"
python /${update_sfc_slmsk_script} \
        --sfc-file ${sfc_file} \
        --out-file ${out_file} \
        --append


#---- Expt 2: Update stype (together with slmsk) [based on Expt 1] ----#
# Step 1: Update 1 km STATGO stype (create new nc file)
sfc_file="${sfc_data_path}/sfc_data.vtype.nc"
out_file="${sfc_data_path}/sfc_data.vtype_stype.nc"
# Categorical soil type -> stype, using majority vote, remapping 14 water to 0, also 16 to 6
python /${update_sfc_data_script} \
    --sfc-file ${sfc_file} \
    --src-file ${stago_1km_stype_nc} \
    --src-var soiltype \
    --dst-var stype \
    --method majority \
    --remap 14:0,16:6 \
    --out-file ${out_file}

# Step 2: Update slmsk based on new statgo stype (in place update)
sfc_file="${sfc_data_path}/sfc_data.vtype_stype.nc"
out_file="${sfc_data_path}/sfc_data.vtype_stype.nc"
python /${update_sfc_slmsk_script} \
        --sfc-file ${sfc_file} \
        --out-file ${out_file} \
        --append


#---- Expt 3: Update smoothing in canopy [based on Expt 2] ----#
sfc_file="${sfc_data_path}/sfc_data.vtype_stype.nc"
out_file="${sfc_data_path}/sfc_data.vtype_stype_canopy.nc"
vars_opt="canopy:land"
python /${update_sfc_smooth_script} \
        --sfc-file ${sfc_file} \
        --out-file ${out_file} \
        --vars_opt ${vars_opt} \
        --block-size ${block} \
        --sigma ${sigma}


#---- Expt 4: Update smoothing in soil initial condition [based on Expt 3] ----#
sfc_file="${sfc_data_path}/sfc_data.vtype_stype_canopy.nc"
out_file="${sfc_data_path}/sfc_data.vtype_stype_canopy_soilinit.nc"
vars_opt="stc:land,smc:land,slc:land"
python /${update_sfc_smooth_script} \
        --sfc-file ${sfc_file} \
        --out-file ${out_file} \
        --vars_opt ${vars_opt} \
        --block-size ${block} \
        --sigma ${sigma}


#---- Expt 5: Update smoothing in met initial condition [based on Expt 4] ----#
sfc_file="${sfc_data_path}/sfc_data.vtype_stype_canopy_soilinit.nc"
out_file="${sfc_data_path}/sfc_data.vtype_stype_canopy_soilinit_metinit.nc"
vars_opt="f10m:all,t2m:all,q2m:all,uustar:all,ffmm:all,tisfc:land"
python /${update_sfc_smooth_script} \
        --sfc-file ${sfc_file} \
        --out-file ${out_file} \
        --vars_opt ${vars_opt} \
        --block-size ${block} \
        --sigma ${sigma}

