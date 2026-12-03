"""Ocean heat content to depth D from Copernicus Marine (ARCO), on the budget grid.

Streams monthly potential temperature, integrates ρ c_p θ over the top D metres,
regrids onto the sea ice budget grid and writes, in data/ocean_heat_content/:

    ohc_<dataset>_<D>m_monthly.nc   heat content, J m-2, (time, x, y)
    dh_dt_<dataset>_<D>m.nc         tendency per budget window, W m-2, (time, x, y)

Budget windows run mid-month to mid-month, so a window's tendency is the
difference of the two monthly means it spans, divided by the window length.

Once per user:  copernicusmarine login
Then, from the repository root (after the notebook has written the grid file):
    python utils/ohc_cmems.py --dataset topaz --depth 100
"""

import argparse
import re
import time
from pathlib import Path

import copernicusmarine
import numpy as np
import pandas as pd
import xarray as xrz
import xesmf as xe
from dask.diagnostics import ProgressBar

REPO = Path(__file__).resolve().parents[1]
DATASETS = {
    "topaz": "cmems_mod_arc_phy_my_topaz4_P1M",        # Arctic reanalysis, monthly 3D
    "glorys": "cmems_mod_glo_phy_my_0.083deg_P1M-m",   # global 1/12°, monthly; much larger
}
RHO_SW, CP_SW = 1025.0, 3993.0   # kg m-3, J kg-1 K-1 (as Pollock et al., 2026)
BUDGET_PATTERN = re.compile(r"budfields_(\d{8})--(\d{8})\.nc$")

try:
    from aiohttp import ClientError
    RETRYABLE = (OSError, TimeoutError, ClientError)
except ImportError:
    RETRYABLE = (OSError, TimeoutError)


def budget_windows(budget_dir):
    """Window starts and ends parsed from budfields_YYYYMMDD--YYYYMMDD.nc names."""
    names = sorted(p.name for p in Path(budget_dir).iterdir() if BUDGET_PATTERN.search(p.name))
    if not names:
        raise FileNotFoundError(f"no budfields_*.nc in {budget_dir}")
    pairs = [BUDGET_PATTERN.search(n).groups() for n in names]
    start = pd.to_datetime([s for s, _ in pairs], format="%Y%m%d")
    end = pd.to_datetime([e for _, e in pairs], format="%Y%m%d")
    return start, end


def layer_weights(depth, d_max):
    """Thickness (m) of each level's layer above d_max; layer edges halfway between levels."""
    z = np.abs(np.asarray(depth, dtype=float))
    edges = np.concatenate([[0.0], 0.5 * (z[1:] + z[:-1]), [z[-1] + 0.5 * (z[-1] - z[-2])]])
    return np.clip(np.minimum(edges[1:], d_max) - edges[:-1], 0.0, None)


def heat_content(theta, d_max):
    """ρ c_p ∫θ dz over the top d_max metres in J m-2; to the seafloor where shallower."""
    w = xrz.DataArray(layer_weights(theta["depth"].values, d_max), dims="depth")
    ohc = RHO_SW * CP_SW * (theta * w).sum("depth", skipna=True)
    return ohc.where(theta.isel(depth=0).notnull())   # land stays NaN, not 0


def open_theta(dataset_id, start, end, d_max, south):
    """Lazy θ for the period, top 2·d_max metres, north of `south` where the grid is regular."""
    ds = copernicusmarine.open_dataset(
        dataset_id=dataset_id,
        variables=["thetao"],
        minimum_depth=0.0,
        maximum_depth=2 * d_max,
        start_datetime=f"{start:%Y-%m-01}",
        end_datetime=f"{end:%Y-%m-28}",
    )
    theta = ds["thetao"]
    if theta["latitude"].ndim == 1:
        theta = theta.sortby("latitude").sel(latitude=slice(south, 90))
    return theta


def _source_names(da):
    """Rename horizontal coordinates to lat/lon (and dims to j/i on curvilinear grids)."""
    if da["latitude"].ndim == 1:
        return da.rename({"latitude": "lat", "longitude": "lon"})
    ydim, xdim = da["latitude"].dims
    return da.rename({ydim: "j", xdim: "i", "latitude": "lat", "longitude": "lon"})


def make_regridder(theta, lon, lat, weights):
    """Bilinear xESMF regridder onto the budget grid; cells off the source grid are NaN."""
    src = _source_names(theta.isel(time=0, depth=0)).to_dataset(name="v")
    periodic = theta["longitude"].ndim == 1 and float(np.ptp(theta["longitude"].values)) > 359.0
    tgt = xrz.Dataset(coords={"lon": (("x", "y"), lon), "lat": (("x", "y"), lat)})
    return xe.Regridder(src, tgt, "bilinear", periodic=periodic, unmapped_to_nan=True,
                        filename=str(weights), reuse_weights=Path(weights).exists())


def load_with_retries(da, retries=5):
    """Compute a lazy array, retrying dropped connections."""
    for attempt in range(retries + 1):
        try:
            with ProgressBar():
                return da.load()
        except RETRYABLE as err:
            if attempt == retries:
                raise
            wait = 10 * 2**attempt
            print(f"{type(err).__name__}; retry {attempt + 1}/{retries} in {wait} s")
            time.sleep(wait)


def window_tendency(ohc, start, end):
    """(H at end month − H at start month) / Δt per window, W m-2; NaN where a month is missing."""
    h = ohc.assign_coords(time=ohc.time.dt.year.values * 12 + ohc.time.dt.month.values - 1)
    k0 = start.year * 12 + start.month - 1
    k1 = end.year * 12 + end.month - 1
    dt = (end - start).total_seconds().to_numpy()
    dh = (h.reindex(time=k1).values - h.reindex(time=k0).values) / dt[:, None, None]
    return xrz.DataArray(
        dh, dims=("time", "x", "y"),
        coords={"time": start + (end - start) / 2, "time_start": ("time", start),
                "time_end": ("time", end), "lon": ohc["lon"], "lat": ohc["lat"]},
        attrs={"units": "W m-2", "positive": "warming",
               "long_name": "heat-content tendency over the budget window"},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="topaz", help=f"one of {list(DATASETS)}, or a dataset ID")
    p.add_argument("--depth", type=float, default=100.0, help="integration depth D (m)")
    p.add_argument("--budget-dir", type=Path, default=REPO / "data" / "c2esa")
    p.add_argument("--grid", type=Path, default=REPO / "data" / "grid" / "budget_grid.npz")
    p.add_argument("--outdir", type=Path, default=REPO / "data" / "ocean_heat_content")
    a = p.parse_args()

    dataset_id = DATASETS.get(a.dataset, a.dataset)
    tag = f"{a.dataset}_{a.depth:g}m"
    a.outdir.mkdir(parents=True, exist_ok=True)

    grid = np.load(a.grid)
    lon, lat = grid["lon"].astype("float64"), grid["lat"].astype("float64")
    start, end = budget_windows(a.budget_dir)
    south = float(np.floor(np.nanmin(lat))) - 1.0

    theta = open_theta(dataset_id, start.min(), end.max(), a.depth, south)
    regridder = make_regridder(theta, lon, lat, a.outdir / f"weights_{a.dataset}_bilinear.nc")

    # One file per year: a dropped connection costs one year, and reruns skip finished years.
    yearly = []
    for year in range(start.min().year, end.max().year + 1):
        path = a.outdir / f"ohc_{tag}_{year}.nc"
        if not path.exists():
            theta_y = theta.sel(time=str(year))
            if theta_y.sizes["time"] == 0:
                print(f"{year}: not in {dataset_id}")
                continue
            print(f"{year}: integrating and regridding")
            ohc_y = load_with_retries(heat_content(theta_y, a.depth))
            ohc_y = regridder(_source_names(ohc_y)).assign_coords(lon=(("x", "y"), lon),
                                                                  lat=(("x", "y"), lat))
            tmp = path.with_suffix(".tmp")
            ohc_y.to_dataset(name="ohc").to_netcdf(tmp)
            tmp.rename(path)
        yearly.append(path)

    ohc = xrz.open_mfdataset(yearly, combine="by_coords", coords="minimal",
                             compat="override")["ohc"].load()
    ohc.attrs = {"units": "J m-2", "long_name": f"ocean heat content, top {a.depth:g} m",
                 "source": dataset_id, "reference_temperature": "0 degC"}
    ohc.to_dataset().to_netcdf(a.outdir / f"ohc_{tag}_monthly.nc")

    dh_dt = window_tendency(ohc, start, end)
    dh_dt.to_dataset(name="dh_dt").to_netcdf(a.outdir / f"dh_dt_{tag}.nc")
    print(f"wrote {a.outdir / f'dh_dt_{tag}.nc'}: {int(dh_dt.notnull().any(['x', 'y']).sum())} "
          f"of {dh_dt.sizes['time']} windows covered")


if __name__ == "__main__":
    main()