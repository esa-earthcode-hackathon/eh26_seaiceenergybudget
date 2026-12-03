# Importers

from pathlib import Path

import re
import pandas as pd
import geopandas as gpd
import numpy as np
import rioxarray
import xarray as xr
import matplotlib.pyplot as plt
from dask import compute, delayed
from dask.diagnostics import ProgressBar
from rasterio.enums import Resampling
from rioxarray.merge import merge_arrays

def pull_collate_grid_era5(era5_dir='/home/benjaminrmellor/sibr/eh26_seaiceenergybudget/data/era5_arco/', npz_grid_fn="/home/benjaminrmellor/sibr/eh26_seaiceenergybudget/data/grids/Pathfinder_gs.npz"):
    import re
    import os
    import xarray as xr
    import pandas as pd

    # Pull Q_atmos

    # pattern = re.compile(r"budfields_(\d{8})--(\d{8})\.nc$")
    pattern  = re.compile(r'era5_fluxes_(\d{8})--(\d{8})\_grid.nc')

    fns = sorted(os.path.join(thermo_dir, n) for n in os.listdir(era5_dir) if pattern.search(n))

    starts = pd.to_datetime([pattern.search(f).group(1) for f in fns], format="%Y%m%d")
    ends = pd.to_datetime([pattern.search(f).group(2) for f in fns], format="%Y%m%d")

    # Produce large dataset, combine and do time coords

    ds = xr.open_mfdataset(
    fns,
    combine="nested",
    concat_dim="time",
    data_vars="minimal",   # variables without a time dimension (e.g. lat/lon) are not stacked
    coords="minimal",
    compat="override",
    )
    ds = ds.assign_coords(
    time=starts + (ends - starts) / 2,
    time_start=("time", starts),
    time_end=("time", ends),
    dt=("time", (ends - starts).total_seconds().to_numpy()),
    )

    # Locate using .npz grids

    grid = np.load(npz_grid_fn)
    # print(grid.files)  # find the lon/lat keys; also look for grid angles or cell spacings

    lon, lat = grid["lons"], grid["lats"]  # rename to whatever the keys are
    assert lon.shape == (ds.sizes["x"], ds.sizes["y"])

    ds = ds.assign_coords(lon=(("x", "y"), lon), lat=(("x", "y"), lat))
    return ds