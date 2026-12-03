"""Assemble the column energy budget on the sea ice volume budget grid.

Column: ice plus ocean to the depth the heat content covers. All terms in
W m-2, positive into the column:

    Q_atm + F_ocn = Λ + ∂H/∂t,   Λ = −ρ_i λ Res / Δt   (positive for melt)

so F_ocn = ∂H/∂t − (Q_atm − Λ), and Q_atm − Λ is Pollock et al. (2026)'s
residual. Budget windows run mid-month to mid-month, so the heat-content
change over a window is the difference of the two monthly means it spans.
"""

import numpy as np
import xarray as xrz

RHO_I = 917.0         # kg m-3; replace with the thickness retrieval's density map if available
LAMBDA_F = 3.34e5     # J kg-1, latent heat of fusion
SECONDS_PER_DAY = 86400.0

# Unit strings accepted as J m-2 without a scale factor.
J_PER_M2 = {"J m-2", "J/m2", "J/m^2", "J m**-2", "J.m-2", "J m^-2"}


def _month_key(years, months):
    """Integer month index (year × 12 + month − 1); calendar-agnostic."""
    return np.asarray(years, dtype=int) * 12 + np.asarray(months, dtype=int) - 1


def window_bounds(epsilon):
    """Return time_start, time_end and dt (s) from the budget dataset."""
    missing = [c for c in ("time_start", "time_end") if c not in epsilon.coords]
    if missing:
        raise KeyError(f"epsilon lacks {missing}; assign them from the budfields filenames")
    start = epsilon["time_start"].astype("datetime64[ns]")
    end = epsilon["time_end"].astype("datetime64[ns]")
    dt = (end - start) / np.timedelta64(1, "s")
    return start, end, dt


def ohc_tendency(ohc, epsilon, var="ohc", scale=None):
    """Heat-content tendency over each budget window, on the OHC product's grid.

    Parameters
    ----------
    ohc : xrz.Dataset
        Monthly-mean heat content with a time axis (cftime or datetime64) and
        1D latitude, longitude. Monthly means are matched by year and month,
        so the calendar and time-of-day of the stamps do not matter.
    epsilon : xrz.Dataset
        Budget fields with time, time_start and time_end coordinates.
    var : str
        Heat-content variable.
    scale : float, optional
        Factor to J m-2. Inferred from the units attribute if omitted.

    Returns
    -------
    xrz.DataArray
        ∂H/∂t in W m-2, dims (time, latitude, longitude), on the budget's
        time axis. NaN for windows the product does not cover.
    """
    if scale is None:
        units = ohc[var].attrs.get("units", "").strip()
        if units not in J_PER_M2:
            raise ValueError(f"{var} units are {units!r}; pass `scale` to convert to J m-2")
        scale = 1.0

    key = _month_key(ohc["time"].dt.year.values, ohc["time"].dt.month.values)
    if np.unique(key).size != key.size:
        raise ValueError("more than one OHC field per month; is the product monthly?")
    h = ohc[var].assign_coords(mkey=("time", key)).swap_dims({"time": "mkey"}).drop_vars("time")

    start, end, dt = window_bounds(epsilon)
    k0 = _month_key(start.dt.year.values, start.dt.month.values)
    k1 = _month_key(end.dt.year.values, end.dt.month.values)

    def on_budget_time(keys):
        # reindex gives NaN for months outside the product's record.
        return h.reindex(mkey=keys).rename(mkey="time").assign_coords(time=epsilon["time"])

    dh_dt = (on_budget_time(k1) - on_budget_time(k0)) * scale / dt
    dh_dt.attrs = {"units": "W m-2", "positive": "into column",
                   "long_name": "heat-content tendency over the budget window"}
    return dh_dt


def to_budget_grid(da, regridder):
    """Regrid a (time, latitude, longitude) field onto the budget grid with an xESMF regridder."""
    return regridder(da.rename({"latitude": "lat", "longitude": "lon"}), keep_attrs=True)


def latent_term(epsilon, thermo_var, res_per="window", rho_i=RHO_I):
    """Λ = −ρ_i λ Res / Δt in W m-2, positive for melt.

    `res_per` gives the unit of Res: "window" (m per budget window), "day"
    (m day-1) or "second" (m s-1). `rho_i` may be a scalar or a DataArray.
    """
    res = epsilon[thermo_var]
    if res_per == "window":
        rate = res / window_bounds(epsilon)[2]
    elif res_per == "day":
        rate = res / SECONDS_PER_DAY
    elif res_per == "second":
        rate = res
    else:
        raise ValueError("res_per must be 'window', 'day' or 'second'")
    lam = -rho_i * LAMBDA_F * rate
    lam.attrs = {"units": "W m-2", "positive": "melt",
                 "long_name": "latent heat used by thermodynamic ice volume change"}
    return lam


def assemble_budget(epsilon, thermo_var, q_atm=None, dh_dt=None, res_per="window", rho_i=RHO_I):
    """Column energy budget on the budget grid.

    Parameters
    ----------
    epsilon : xrz.Dataset
        Budget fields with time, time_start and time_end.
    thermo_var : str
        Thermodynamic volume term (grid-cell mean, growth positive).
    q_atm : xrz.DataArray, optional
        Net surface heat flux, W m-2, positive downwards, on the budget grid and
        time axis (e.g. ERA5 window means after regridding).
    dh_dt : xrz.DataArray, optional
        Ocean heat-content tendency, W m-2, on the budget grid and time axis.

    Returns
    -------
    xrz.Dataset
        Lambda always; q_atm and residual (Q_atm − Λ) with q_atm; dh_dt with
        dh_dt; F_ocn = ∂H/∂t − (Q_atm − Λ) with both.
    """
    out = xrz.Dataset({"Lambda": latent_term(epsilon, thermo_var, res_per, rho_i)})
    if q_atm is not None:
        out["q_atm"] = q_atm.assign_coords(time=epsilon["time"])
        out["residual"] = out["q_atm"] - out["Lambda"]
        out["residual"].attrs = {"units": "W m-2", "long_name": "Q_atm − Λ (Pollock et al., 2026)"}
    if dh_dt is not None:
        out["dh_dt"] = dh_dt.assign_coords(time=epsilon["time"])
    if q_atm is not None and dh_dt is not None:
        out["F_ocn"] = out["dh_dt"] - out["residual"]
        out["F_ocn"].attrs = {"units": "W m-2", "positive": "into column",
                              "long_name": "implied ocean heat convergence (lateral and from below)"}
    return out