# Script to regrid the ocean heat content data
# Run this script from the directory where the script is, by typing on a terminal `bash regrid_ocean.sh`. You need to have cdo installed in your environment (`conda install cdo`).

GRIDPATH='../data/budget_grid.nc'
DATAPATH='../data/ocean_heat_content/ocean_heat_content.nc'
SAVEPATH='../data/ocean_heat_content/ocean_heat_content_regrid.nc'


cdo remapnn,$GRIDPATH $DATAPATH $SAVEPATH