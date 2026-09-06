#!/usr/bin/env python3
"""Run WACCM-X falling-sphere retrievals outside the notebook.

This is the script equivalent of the WACCM-X ensemble cell in
notebooks/paper_notebooks/04_ensemble_and_batch_figures.ipynb.  It supports
PBS/qsub array jobs by retrieving exactly one profile from PBS_ARRAY_INDEX and
writing a per-profile checkpoint parquet.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import PchipInterpolator, griddata
from scipy.optimize import curve_fit


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from src.atmosphere import atmos_model_rho_and_T
    from src.inversion import get_wind_measurements
    from src.batch_inversion import retrieve_profile
    from src.rocket_loader import getSphereV0, ramSpheres
    from src.sphere import Spheresim
except Exception:
    from hailstorm.src.atmosphere import atmos_model_rho_and_T
    from hailstorm.src.inversion import get_wind_measurements
    from hailstorm.src.batch_inversion import retrieve_profile
    from hailstorm.src.rocket_loader import getSphereV0, ramSpheres
    from hailstorm.src.sphere import Spheresim


DEFAULT_T9_MOUNT = Path("/Volumes/T9")
DEFAULT_WACCM_FILE = DEFAULT_T9_MOUNT / (
    "Hailstorm/"
    "subset_regridded_f.cam6_4_090.FXHIST.ne120pg3_ne120pg3_mg17."
    "SolarEclipseBaseline_Apr2024_MrakMask.001.cam.h1i.2024-04-08-55740.nc"
)
DEFAULT_OUTPUT_ROOT = DEFAULT_T9_MOUNT / "Hailstorm/pyziemag_outputs/waccm-x_retrievals"
DEFAULT_FIGURE_ROOT = DEFAULT_T9_MOUNT / "Hailstorm/pyziemag_outputs/paper_figures/04_ensemble_batch"
DEFAULT_PAPER_FIG_DIR = (
    DEFAULT_T9_MOUNT
    / "Hailstorm/JGR_SP_ModernizingFallingSpheres_TheReturnOfTheFlyingSpheres/figures"
)

WACCM_DATETIME0 = datetime(2024, 4, 8, 15, 29, 0)
ENSEMBLE_OUTPUT_STEM = "RetrievedForEnsemble"
IDEAL_GAS_MEAN_MOLAR_MASS_KG_MOL = 0.0289644
DUMMY_RHO_REFERENCE_LAT_DEG = 67.53845
DUMMY_RHO_REFERENCE_LON_DEG = -147.0

TIME_DIM_CANDIDATES = ("time", "Time", "ntime", "date")
VERTICAL_DIM_CANDIDATES = ("lev", "ilev", "alt", "z", "level", "mid_lev")
ALTITUDE_VAR_CANDIDATES = ("Z3", "z3", "ZG", "zg", "altitude", "ALTITUDE", "z", "Z", "alt")
U_VAR_CANDIDATES = ("U", "u", "UU")
V_VAR_CANDIDATES = ("V", "v", "VV")
W_VAR_CANDIDATES = ("W", "w", "WVEL", "wvel")
RHO_VAR_CANDIDATES = ("RHO", "rho", "RHO_CLUBB", "rho_clubb", "DENS", "dens", "density")
EDENS_VAR_CANDIDATES = ("EDens", "edens", "EDENS", "Ne", "NE")
TEMP_VAR_CANDIDATES = ("T", "t", "Tn", "TN", "TEMP", "temp")

CB = {
    "black": "#000000",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
}
PAPER_RC = {
    "font.size": 11,
    "axes.titlesize": 10,
    "axes.labelsize": 11,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
}


def find_first_present(ds, candidates, label, required=True):
    mapping = {name.lower(): name for name in list(ds.variables) + list(ds.coords)}
    for candidate in candidates:
        found = mapping.get(candidate.lower())
        if found is not None:
            return found
    if required:
        raise KeyError(f"Could not find {label}. Tried: {candidates}")
    return None


def select_first_time(da):
    for dim in TIME_DIM_CANDIDATES:
        if dim in da.dims:
            return da.isel({dim: 0})
    return da


def detect_vertical_dim(*arrays):
    for arr in arrays:
        if arr is None:
            continue
        for dim in arr.dims:
            if dim in VERTICAL_DIM_CANDIDATES:
                return dim
    for arr in arrays:
        if arr is None:
            continue
        for dim in arr.dims:
            if arr.sizes[dim] > 20:
                return dim
    raise ValueError("Could not determine the vertical dimension for the WACCM-X profile arrays.")


def convert_altitude_to_km(values, units=""):
    arr = np.asarray(values, dtype=float)
    units_lower = str(units).lower()
    if "km" in units_lower:
        return arr
    if units_lower in ("m", "meter", "meters", "metre", "metres") or (
        "m" in units_lower and "km" not in units_lower
    ):
        return arr / 1000.0
    if np.nanmax(np.abs(arr)) > 2000.0:
        return arr / 1000.0
    return arr


def convert_speed_to_m_s(values, units="", var_name="wind"):
    arr = np.asarray(values, dtype=float)
    units_lower = str(units).lower().replace(" ", "")
    if "pa/s" in units_lower or "pascal" in units_lower:
        raise ValueError(
            f"{var_name} appears to be pressure velocity ({units}); "
            "this routine expects geometric vertical wind in m/s."
        )
    if "cm/s" in units_lower:
        return arr / 100.0
    return arr


def convert_density_to_kg_m3(values, units=""):
    arr = np.asarray(values, dtype=float)
    units_lower = str(units).lower().replace(" ", "")
    if "g/cm" in units_lower:
        return arr * 1000.0
    return arr


def convert_pressure_to_pa(values, units=""):
    arr = np.asarray(values, dtype=float)
    units_lower = str(units).lower().replace(" ", "")
    if units_lower in ("pa", "pascal", "pascals"):
        return arr
    if units_lower in ("hpa", "mb", "mbar", "millibar", "millibars"):
        return arr * 100.0
    if units_lower in ("kpa",):
        return arr * 1000.0
    if np.nanmax(arr) < 2000.0:
        return arr * 100.0
    return arr


def derive_density_from_pressure_and_temperature(pressure_values, temperature_values):
    pressure_pa = np.asarray(pressure_values, dtype=float)
    temperature_k = np.asarray(temperature_values, dtype=float)
    specific_gas_constant = 8.314462618 / IDEAL_GAS_MEAN_MOLAR_MASS_KG_MOL
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = pressure_pa / (specific_gas_constant * temperature_k)
    return np.asarray(rho, dtype=float)


def build_waccm_altitude_grid_km(max_alt_km=350.0):
    pieces = [np.arange(50.0, min(125.0, max_alt_km) + 0.1, 1.0)]
    if max_alt_km > 125.0:
        pieces.append(np.arange(127.5, min(150.0, max_alt_km) + 0.1, 2.5))
    if max_alt_km > 150.0:
        pieces.append(np.arange(155.0, min(200.0, max_alt_km) + 0.1, 5.0))
    if max_alt_km > 200.0:
        pieces.append(np.arange(210.0, max_alt_km + 0.1, 10.0))
    return np.unique(np.concatenate(pieces))


def build_dummy_density_profile(alt_km, lat_deg=None, lon_deg=None, when=None):
    lat_use = DUMMY_RHO_REFERENCE_LAT_DEG if lat_deg is None or not np.isfinite(lat_deg) else float(lat_deg)
    lon_use = DUMMY_RHO_REFERENCE_LON_DEG if lon_deg is None or not np.isfinite(lon_deg) else float(lon_deg)
    when_use = WACCM_DATETIME0 if when is None else when
    rho_vals = []
    temp_vals = []
    for h_km in np.asarray(alt_km, dtype=float):
        rho_i, temp_i = atmos_model_rho_and_T(when_use, float(h_km), lat_use, lon_use)
        rho_vals.append(float(rho_i))
        temp_vals.append(float(temp_i))
    return np.asarray(rho_vals, dtype=float), np.asarray(temp_vals, dtype=float)


def prepare_profile_dataframe(alt_km, u_m_s, v_m_s, w_m_s, rho_kg_m3, temp_k=None):
    data = pd.DataFrame(
        {
            "ALT": np.asarray(alt_km, dtype=float),
            "U": np.asarray(u_m_s, dtype=float),
            "V": np.asarray(v_m_s, dtype=float),
            "W": np.asarray(w_m_s, dtype=float),
            "RHO": np.asarray(rho_kg_m3, dtype=float),
        }
    )
    if temp_k is not None:
        data["T"] = np.asarray(temp_k, dtype=float)

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data[np.isfinite(data["ALT"])]
    data = data.groupby("ALT", as_index=False).mean(numeric_only=True).sort_values("ALT")
    data = data[(data["ALT"] >= 50.0) & (data["ALT"] <= 350.0)]
    data = data[np.isfinite(data["U"]) & np.isfinite(data["V"]) & np.isfinite(data["W"]) & np.isfinite(data["RHO"])]
    data = data[data["RHO"] > 0.0]
    if len(data) < 8:
        return None

    grid = build_waccm_altitude_grid_km(min(350.0, float(data["ALT"].max())))
    grid = grid[(grid >= float(data["ALT"].min())) & (grid <= float(data["ALT"].max()))]
    if grid.size < 8:
        return None

    def interp_linear(col):
        f = PchipInterpolator(data["ALT"].to_numpy(), data[col].to_numpy(), extrapolate=False)
        return f(grid)

    log_rho = np.log(np.clip(data["RHO"].to_numpy(), 1e-16, None))
    rho_interp = np.exp(PchipInterpolator(data["ALT"].to_numpy(), log_rho, extrapolate=False)(grid))

    out = pd.DataFrame(
        {
            "ALT": grid,
            "U": interp_linear("U"),
            "V": interp_linear("V"),
            "W": interp_linear("W"),
            "RHO": rho_interp,
        }
    )
    if "T" in data.columns:
        out["T"] = interp_linear("T")

    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    return out.reset_index(drop=True) if len(out) >= 8 else None


def profile_output_path(output_root, profile_number):
    profile_dir = Path(output_root) / "retrieval_profiles"
    return profile_dir / f"{ENSEMBLE_OUTPUT_STEM}_profile_{int(profile_number):06d}.parquet"


def profile_error_path(output_root, profile_number):
    profile_dir = Path(output_root) / "retrieval_profiles"
    return profile_dir / f"{ENSEMBLE_OUTPUT_STEM}_profile_{int(profile_number):06d}.error.txt"


def _select_profile_values(da, selection, vertical_dim):
    isel_kwargs = {dim: idx for dim, idx in selection.items() if dim in da.dims}
    selected = da.isel(isel_kwargs) if isel_kwargs else da
    if vertical_dim in selected.dims:
        selected = selected.transpose(vertical_dim, ...)
    return np.asarray(selected.values, dtype=float).reshape(-1)


def _select_coord_value(da, dim, selection):
    if dim not in selection:
        return None
    if dim in da.coords:
        return float(np.asarray(da.coords[dim].isel({dim: selection[dim]})).reshape(-1)[0])
    return None


def _open_profile_arrays(ds, density_source):
    u_name = find_first_present(ds, U_VAR_CANDIDATES, "zonal wind")
    v_name = find_first_present(ds, V_VAR_CANDIDATES, "meridional wind")
    w_name = find_first_present(ds, W_VAR_CANDIDATES, "vertical wind")
    alt_name = find_first_present(ds, ALTITUDE_VAR_CANDIDATES, "altitude")
    temp_name = find_first_present(ds, TEMP_VAR_CANDIDATES, "temperature", required=False)
    lev_name = find_first_present(ds, ("lev", "LEV", "pmid", "PMID", "pressure", "PRESSURE"), "pressure/level", required=False)
    edens_name = find_first_present(ds, EDENS_VAR_CANDIDATES, "electron density", required=False)
    rho_name = find_first_present(ds, RHO_VAR_CANDIDATES, "density", required=False)

    density_mode = density_source
    if density_mode == "auto":
        density_mode = "rho_var" if rho_name is not None else "dummy_msis"

    arrays = {
        "u_name": u_name,
        "v_name": v_name,
        "w_name": w_name,
        "alt_name": alt_name,
        "temp_name": temp_name,
        "lev_name": lev_name,
        "edens_name": edens_name,
        "rho_name": rho_name,
        "density_mode": density_mode,
        "u_da": select_first_time(ds[u_name]),
        "v_da": select_first_time(ds[v_name]),
        "w_da": select_first_time(ds[w_name]),
        "alt_da": select_first_time(ds[alt_name]),
        "temp_da": select_first_time(ds[temp_name]) if temp_name is not None else None,
        "lev_da": select_first_time(ds[lev_name]) if lev_name is not None else None,
        "edens_da": select_first_time(ds[edens_name]) if edens_name is not None else None,
        "rho_da": select_first_time(ds[rho_name]) if rho_name is not None else None,
    }
    arrays["vertical_dim"] = detect_vertical_dim(
        arrays["u_da"], arrays["v_da"], arrays["w_da"], arrays["rho_da"], arrays["alt_da"]
    )
    return arrays


def get_waccmx_profile_count(nc_path, density_source="auto"):
    with xr.open_dataset(nc_path, decode_times=False) as ds:
        arrays = _open_profile_arrays(ds, density_source)
        vertical_dim = arrays["vertical_dim"]
        profile_dims = [dim for dim in arrays["u_da"].dims if dim != vertical_dim]
        if not profile_dims:
            return 1
        return int(np.prod([arrays["u_da"].sizes[dim] for dim in profile_dims]))


def load_waccmx_profile(nc_path, profile_number, density_source="auto", verbose=True):
    nc_path = Path(nc_path)
    if not nc_path.exists():
        raise FileNotFoundError(f"WACCM-X file not found: {nc_path}")

    with xr.open_dataset(nc_path, decode_times=False) as ds:
        arrays = _open_profile_arrays(ds, density_source)
        vertical_dim = arrays["vertical_dim"]
        u_da = arrays["u_da"]
        profile_dims = [dim for dim in u_da.dims if dim != vertical_dim]
        profile_shape = tuple(u_da.sizes[dim] for dim in profile_dims)
        n_profiles_total = int(np.prod(profile_shape)) if profile_shape else 1
        profile_idx0 = int(profile_number) - 1
        if profile_idx0 < 0 or profile_idx0 >= n_profiles_total:
            raise ValueError(f"profile_number must be in 1..{n_profiles_total}, got {profile_number}")

        selection = {}
        if profile_dims:
            selection = dict(zip(profile_dims, np.unravel_index(profile_idx0, profile_shape, order="C")))

        if verbose:
            print(
                "Matched WACCM-X variables:",
                dict(
                    altitude=arrays["alt_name"],
                    U=arrays["u_name"],
                    V=arrays["v_name"],
                    W=arrays["w_name"],
                    RHO=arrays["rho_name"],
                    EDens=arrays["edens_name"],
                    lev=arrays["lev_name"],
                    T=arrays["temp_name"],
                    density_mode=arrays["density_mode"],
                    profile_dims=profile_dims,
                    profile_selection=selection,
                ),
            )

        alt_da = arrays["alt_da"]
        u_da = arrays["u_da"]
        v_da = arrays["v_da"]
        w_da = arrays["w_da"]
        temp_da = arrays["temp_da"]
        rho_da = arrays["rho_da"]
        lev_da = arrays["lev_da"]
        edens_da = arrays["edens_da"]

        alt_profile = convert_altitude_to_km(_select_profile_values(alt_da, selection, vertical_dim), alt_da.attrs.get("units", ""))
        u_profile = convert_speed_to_m_s(
            _select_profile_values(u_da, selection, vertical_dim), u_da.attrs.get("units", ""), arrays["u_name"]
        )
        v_profile = convert_speed_to_m_s(
            _select_profile_values(v_da, selection, vertical_dim), v_da.attrs.get("units", ""), arrays["v_name"]
        )
        w_profile = convert_speed_to_m_s(
            _select_profile_values(w_da, selection, vertical_dim), w_da.attrs.get("units", ""), arrays["w_name"]
        )
        temp_profile = _select_profile_values(temp_da, selection, vertical_dim) if temp_da is not None else None

        profile_lat = _select_coord_value(u_da, "lat", selection)
        profile_lon = _select_coord_value(u_da, "lon", selection)

        density_mode = arrays["density_mode"]
        if density_mode == "rho_var":
            rho_profile = convert_density_to_kg_m3(
                _select_profile_values(rho_da, selection, vertical_dim), rho_da.attrs.get("units", "")
            )
            temp_profile_for_df = temp_profile
        elif density_mode == "lev_t_ideal_gas":
            if lev_da is None or temp_da is None:
                raise ValueError('density_source="lev_t_ideal_gas" requires both lev and T in the file.')
            pressure_pa = convert_pressure_to_pa(
                _select_profile_values(lev_da, selection, vertical_dim), lev_da.attrs.get("units", "")
            )
            temp_profile_for_df = temp_profile
            rho_profile = derive_density_from_pressure_and_temperature(pressure_pa, temp_profile_for_df)
        elif density_mode == "edens":
            if edens_da is None:
                raise ValueError('density_source="edens" was requested, but EDens was not found in the file.')
            rho_profile = convert_density_to_kg_m3(
                _select_profile_values(edens_da, selection, vertical_dim), edens_da.attrs.get("units", "")
            )
            temp_profile_for_df = temp_profile
        elif density_mode == "dummy_msis":
            rho_profile, dummy_temp_profile = build_dummy_density_profile(
                alt_profile,
                lat_deg=profile_lat,
                lon_deg=profile_lon,
                when=WACCM_DATETIME0,
            )
            temp_profile_for_df = temp_profile if temp_profile is not None else dummy_temp_profile
        else:
            raise ValueError(f"Unsupported density_source: {density_source}")

        profile_df = prepare_profile_dataframe(
            alt_profile,
            u_profile,
            v_profile,
            w_profile,
            rho_profile,
            temp_k=temp_profile_for_df,
        )
        if profile_df is None:
            raise RuntimeError(f"WACCM-X profile {profile_number} did not contain enough valid points.")

        lat_text = "unknown" if profile_lat is None or not np.isfinite(profile_lat) else f"{profile_lat:.2f} deg"
        lon_text = "unknown" if profile_lon is None or not np.isfinite(profile_lon) else f"{profile_lon:.2f} deg"
        alt_min = float(profile_df["ALT"].min())
        alt_max = float(profile_df["ALT"].max())
        profile_df.attrs["source_label"] = nc_path.name
        profile_df.attrs["source_summary"] = (
            f"WACCM-X file {nc_path.name}, profile {int(profile_number)}/{n_profiles_total}, "
            f"lat={lat_text}, lon={lon_text}, covering {alt_min:.1f}-{alt_max:.1f} km"
        )
        return profile_df


def _nested_area_to_mass_ratios(n_spheres, radius_m=0.5):
    area = np.pi * radius_m ** 2
    fractions = [0.0, 1.0]
    level = 1
    while len(fractions) < int(n_spheres):
        denominator = 2 ** level
        fractions.extend(k / denominator for k in range(1, denominator, 2))
        level += 1
    fractions = np.asarray(fractions[:int(n_spheres)])
    return area - fractions * (area - area / 2.0)


def build_sphere_case_from_profile(profile_df, profile_number=None, n_spheres=4):
    z0_km = 350.0
    maxalt_km = 400.0
    landinglat = 67.53845

    _, _, _, _, _, fitlat, fitlon, fitalt = ramSpheres(
        z0_km,
        maxalt_km,
        landinglat=landinglat,
        upleg=False,
        plots=False,
    )

    area_to_mass = _nested_area_to_mass_ratios(n_spheres)
    masses = np.pi * 0.5 ** 2 / area_to_mass
    fraction = (area_to_mass.max() - area_to_mass) / (
        area_to_mass.max() - area_to_mass.min()
    )
    velocities = [
        getSphereV0(
            z0_km, maxalt_km, ramspeed_km_s=1.0,
            ej_speed_km_s=float(0.001 - 0.002 * value),
            landinglat=landinglat, upleg=False, fakeshiftlat=0.0,
            rotate_ramvec_upward_angle=0.0, spinfreq=0.0,
            dt_since_z0=0.0, payloadax_string="x",
        )
        for value in fraction
    ]
    sphereprops = [dict(M=float(mass), radius=0.5) for mass in masses]

    profile_label = profile_df.attrs.get("source_summary", "input profile")
    print(f"Profile {profile_number}: building forward model from {profile_label}")

    spheres = []
    for sphere_idx, (sphereprop, vel_enu0) in enumerate(zip(sphereprops, velocities), start=1):
        sph = Spheresim(
            fitalt[0],
            fitlat[0],
            fitlon[0],
            vel_enu0,
            WACCM_DATETIME0,
            timestep=0.1,
            tstart=0,
            tend=1200,
            min_gcaltitude_km=10,
            spheremass=sphereprop["M"],
            sphereradius=sphereprop["radius"],
            use_neutralwindfunc="get_neutral_wind",
            use_atmosmodelfunc="get_atmos_model_with_profile",
            neutralwindf_parmdict=dict(ensamble=profile_df, profile_blend_km=30.0),
            atmosmodelf_parmdict=dict(ensamble=profile_df, profile_blend_km=30.0),
            get_debug_vars=True,
            drag_model="all_regime",
            include_j2=True,
            verbose=False,
        )
        sphere_t0 = perf_counter()
        print(f"  Sphere {sphere_idx}/{n_spheres}: integrating trajectory...")
        sph.run(verbose=False)
        print(f"  Sphere {sphere_idx}/{n_spheres}: done in {perf_counter() - sphere_t0:.1f}s")
        spheres.append(sph)
    return spheres


def run_single_waccmx_retrieval(
    profile_df,
    profile_number=None,
    progress_every=100,
    wu_bounds=(-5.0, 5.0),
    position_uncertainty_m=0.2,
    navigation_seed=20260904,
    nav_savgol_window=11,
    n_spheres=4,
    relative_position_uncertainty_m=0.02,
):
    retrieval_t0 = perf_counter()
    spheres = build_sphere_case_from_profile(
        profile_df, profile_number=profile_number, n_spheres=n_spheres
    )
    for sphere_idx, sphere in enumerate(spheres):
        np.random.seed(int(navigation_seed) + int(sphere_idx))
        sphere.resample_result_and_calc_noisy_position(
            dt_new=0.01,
            npts_avg=11,
            uncertainty_m=float(relative_position_uncertainty_m),
            common_position_uncertainty_m=float(position_uncertainty_m),
            common_noise_seed=int(navigation_seed),
            relative_noise_seed=int(navigation_seed) + 1000 + sphere_idx,
            noise_model="ar1",
            noise_ar1_phi=0.95,
            differentiation_method="adaptive_savgol",
            savgol_window=int(nav_savgol_window),
            savgol_polyorder=3,
            derivative_stage="post_average",
        )
    print(f"Profile {profile_number}: starting default batch retrieval...")
    diag_df = retrieve_profile(
        spheres,
        altitudes_km=np.arange(350, 49, -2.5, dtype=float),
        retrieval_mode="batch",
        tracking_mode="differential",
        variable_mode="joint",
        drag_model="all_regime",
        rho_bounds=(1e-12, 1e-3),
        vertical_wind_bounds=tuple(wu_bounds),
    )
    print(f"Profile {profile_number}: retrieval finished in {perf_counter() - retrieval_t0:.1f}s")
    diag_df = diag_df.sort_values("alt_km").reset_index(drop=True)

    retalts = diag_df["alt_km"].to_numpy(dtype=float)
    retrhos = diag_df["retrieved_rho"].to_numpy(dtype=float)
    retu_s1 = diag_df["retrieved_wE_s1"].to_numpy(dtype=float)
    retv_s1 = diag_df["retrieved_wN_s1"].to_numpy(dtype=float)
    retu_s2 = diag_df["retrieved_wE_s2"].to_numpy(dtype=float)
    retv_s2 = diag_df["retrieved_wN_s2"].to_numpy(dtype=float)
    retzons = diag_df["retrieved_wE"].to_numpy(dtype=float)
    retmers = diag_df["retrieved_wN"].to_numpy(dtype=float)

    modelalt = np.asarray(spheres[0].result.h_km, dtype=float)
    modelzon = np.asarray(spheres[0].result.Uwind, dtype=float)
    modelmer = np.asarray(spheres[0].result.Vwind, dtype=float)
    modelrho = np.asarray(spheres[0].result.rho, dtype=float)
    modelw = np.asarray(spheres[0].result.Wwind, dtype=float)

    modelR = np.exp(griddata(modelalt, np.log(np.clip(modelrho, 1e-16, None)), retalts, method="linear"))
    modelU = griddata(modelalt, modelzon, retalts, method="linear")
    modelV = griddata(modelalt, modelmer, retalts, method="linear")
    modelW = griddata(modelalt, modelw, retalts, method="linear")

    truth_recon_u = []
    truth_recon_v = []
    for alt in retalts:
        t_i = int(np.nanargmin(np.abs(modelalt - alt)))
        row = spheres[0].result.iloc[t_i]
        _, u_i, v_i, _ = get_wind_measurements(spheres[0], t_i, float(row["rho"]), float(row["Wwind"]))
        truth_recon_u.append(float(u_i))
        truth_recon_v.append(float(v_i))
    truth_recon_u = np.asarray(truth_recon_u, dtype=float)
    truth_recon_v = np.asarray(truth_recon_v, dtype=float)

    below_330 = retalts < 330.0
    if np.any(below_330):
        print(
            "Below 330 km mean biases [m/s]: "
            f"U_ret-model={np.nanmean(retzons[below_330] - modelU[below_330]):.2f}, "
            f"V_ret-model={np.nanmean(retmers[below_330] - modelV[below_330]):.2f}, "
            f"U_truth_recon-model={np.nanmean(truth_recon_u[below_330] - modelU[below_330]):.2f}, "
            f"V_truth_recon-model={np.nanmean(truth_recon_v[below_330] - modelV[below_330]):.2f}, "
            f"W_ret-model={np.nanmean(diag_df['retrieved_wU'].to_numpy(dtype=float)[below_330] - modelW[below_330]):.2f}, "
            f"V_s2-s1={np.nanmean((retv_s2 - retv_s1)[below_330]):.2f}"
        )

    rho_dev = np.abs(modelR - retrhos)
    delta_wind = np.sqrt((modelU - retzons) ** 2 + (modelV - retmers) ** 2)

    return pd.DataFrame(
        {
            "ALT": retalts,
            "retrho": retrhos,
            "modelrho": modelR,
            "rhodev": rho_dev,
            "retU_s1": retu_s1,
            "retV_s1": retv_s1,
            "retU_s2": retu_s2,
            "retV_s2": retv_s2,
            "retU": retzons,
            "retV": retmers,
            "modelU": modelU,
            "modelV": modelV,
            "modelW": modelW,
            "truthReconU": truth_recon_u,
            "truthReconV": truth_recon_v,
            "deltaU": delta_wind,
        }
    )


def run_profile_number(args, profile_number):
    output_root = Path(args.output_root)
    profile_dir = output_root / "retrieval_profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)

    result_path = profile_output_path(output_root, profile_number)
    error_path = profile_error_path(output_root, profile_number)
    if result_path.exists() and not args.overwrite:
        print(f"Profile {profile_number}: cached retrieval exists, skipping: {result_path}")
        return result_path

    try:
        profile_df = load_waccmx_profile(args.waccm_file, profile_number, density_source=args.density_source)
        result_df = run_single_waccmx_retrieval(
            profile_df,
            profile_number=profile_number,
            progress_every=args.progress_every,
            wu_bounds=args.wu_bounds,
            position_uncertainty_m=args.position_uncertainty_m,
            navigation_seed=args.navigation_seed,
            nav_savgol_window=args.nav_savgol_window,
            n_spheres=args.n_spheres,
            relative_position_uncertainty_m=args.relative_position_uncertainty_m,
        )
        result_df["profile_index"] = int(profile_number)
        result_df.to_parquet(result_path, index=False)
        if error_path.exists():
            error_path.unlink()
        print(f"Profile {profile_number}: saved retrieval to {result_path}")
        return result_path
    except Exception as exc:
        error_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise
    finally:
        gc.collect()


def style_legend(legend):
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_alpha(0.8)
    frame.set_edgecolor("0.2")
    frame.set_linewidth(0.8)
    legend.set_frame_on(True)


def gaussian_with_baseline(z_km, baseline, amplitude, center_km, sigma_km):
    return baseline + amplitude * np.exp(-0.5 * ((z_km - center_km) / sigma_km) ** 2)


def fit_gaussian_profile(alt_km, values):
    alt_km = np.asarray(alt_km, dtype=float)
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(alt_km) & np.isfinite(values)
    alt_fit = alt_km[mask]
    val_fit = values[mask]
    if alt_fit.size < 6:
        return np.full_like(alt_km, np.nan)

    baseline0 = float(np.nanmean(val_fit))
    amplitude0 = float(max(np.nanmax(val_fit) - baseline0, 1e-6))
    center0 = float(alt_fit[np.nanargmax(val_fit)])
    sigma0 = 8.0
    bounds = ([0.0, 0.0, 50.0, 1.0], [100.0, 100.0, 300.0, 80.0])

    try:
        popt, _ = curve_fit(
            gaussian_with_baseline,
            alt_fit,
            val_fit,
            p0=[baseline0, amplitude0, center0, sigma0],
            bounds=bounds,
            maxfev=20000,
        )
        return gaussian_with_baseline(alt_km, *popt)
    except Exception:
        return np.full_like(alt_km, np.nan)


def make_waccmx_ensemble_figure(results_df, n_profiles, figure_root, paper_fig_dir, gaussian_fit=False):
    ensemble_mean = results_df.groupby("ALT", as_index=False).mean(numeric_only=True)
    gauss_fit = (
        fit_gaussian_profile(ensemble_mean["ALT"].to_numpy(), ensemble_mean["deltaU"].to_numpy())
        if gaussian_fit
        else None
    )
    mean_delta = float(np.nanmean(ensemble_mean["deltaU"]))

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.6), sharey=True)
        ax_a, ax_b, ax_c = axes
        ylim = (50, 350)

        rho_floor = 1e-16
        ret_log = np.log10(np.clip(ensemble_mean["retrho"].to_numpy(), rho_floor, None))
        model_log = np.log10(np.clip(ensemble_mean["modelrho"].to_numpy(), rho_floor, None))
        dev_log = np.log10(np.clip(ensemble_mean["rhodev"].to_numpy(), rho_floor, None))

        ax_a.plot(ret_log, ensemble_mean["ALT"], color=CB["blue"], lw=2.0, label=r"$\rho_{ret}$")
        ax_a.plot(model_log, ensemble_mean["ALT"], color=CB["vermillion"], lw=1.8, ls="--", label=r"$\rho_{mod}$")
        ax_a.plot(dev_log, ensemble_mean["ALT"], color=CB["black"], lw=1.5, label=r"$\delta$")
        ax_a.set_ylabel("Altitude [km]")
        ax_a.set_xlabel(r"Log$_{10}$(Density [kg m$^{-3}$])")
        ax_a.set_title("(a) Density Retrieval")
        style_legend(ax_a.legend(loc="upper right", handlelength=1.2, fancybox=False, frameon=True))

        ax_b.plot(ensemble_mean["retU"], ensemble_mean["ALT"], color=CB["blue"], lw=1.9, label=r"$u_{ret}$")
        ax_b.plot(ensemble_mean["modelU"], ensemble_mean["ALT"], color=CB["sky"], lw=1.8, ls="--", label=r"$u_{mod}$")
        ax_b.plot(ensemble_mean["retV"], ensemble_mean["ALT"], color=CB["green"], lw=1.9, label=r"$v_{ret}$")
        ax_b.plot(ensemble_mean["modelV"], ensemble_mean["ALT"], color=CB["orange"], lw=1.8, ls="--", label=r"$v_{mod}$")
        ax_b.set_xlim(-300, 300)
        ax_b.set_xlabel(r"Wind Speed [m s$^{-1}$]")
        ax_b.set_title("(b) Neutral Winds")
        style_legend(ax_b.legend(loc="upper right", handlelength=1.2, fancybox=False, frameon=True))

        ax_c.plot(ensemble_mean["deltaU"], ensemble_mean["ALT"], color=CB["black"], lw=1.8, label=r"$\delta U$")
        ax_c.axvline(
            mean_delta,
            color=CB["vermillion"],
            lw=1.8,
            label=rf"$|\delta U|$ = {mean_delta:.2f} m s$^{{-1}}$",
        )
        if gaussian_fit and gauss_fit is not None:
            ax_c.plot(gauss_fit, ensemble_mean["ALT"], color=CB["orange"], lw=1.7, ls="--", label="Gaussian fit")
        ax_c.set_xlim(0, max(25, float(np.nanmax(ensemble_mean["deltaU"]) * 1.15)))
        ax_c.set_xlabel(r"Wind Difference [m s$^{-1}$]")
        ax_c.set_title("(c) Wind Difference Summary")
        ax_c.text(
            1.04,
            0.5,
            f"{n_profiles} WACCM-X profiles",
            transform=ax_c.transAxes,
            ha="center",
            va="center",
            rotation=90,
            fontsize=8.5,
            clip_on=False,
            bbox=dict(facecolor="white", alpha=0.8),
        )
        style_legend(ax_c.legend(loc="upper right", handlelength=1.2, fancybox=False, frameon=True))

        for ax in axes:
            ax.grid(True, color="0.82", linewidth=0.8, alpha=0.85)
            ax.set_ylim(*ylim)

        fig.suptitle("Ensemble Retrieval Summary from WACCM-X Profiles", y=0.955, fontsize=12)
        fig.subplots_adjust(left=0.08, right=0.94, bottom=0.18, top=0.86, wspace=0.18)

        out_paths = [
            Path(figure_root) / f"{ENSEMBLE_OUTPUT_STEM}.png",
            Path(figure_root) / f"{ENSEMBLE_OUTPUT_STEM}.pdf",
            Path(paper_fig_dir) / f"{ENSEMBLE_OUTPUT_STEM}.png",
            Path(paper_fig_dir) / f"{ENSEMBLE_OUTPUT_STEM}.pdf",
        ]
        for path in out_paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=300, facecolor="white", edgecolor=None)
            print("Saved ensemble paper figure to:", path.resolve())
        plt.close(fig)


def aggregate_results(args):
    output_root = Path(args.output_root)
    profile_dir = output_root / "retrieval_profiles"
    paths = sorted(profile_dir.glob(f"{ENSEMBLE_OUTPUT_STEM}_profile_*.parquet"))
    if not paths:
        raise RuntimeError(f"No retrieval profile parquet files found in {profile_dir}")

    frames = []
    for path in paths:
        frame = pd.read_parquet(path)
        if "profile_index" not in frame.columns:
            profile_number = int(path.stem.rsplit("_", 1)[-1])
            frame["profile_index"] = profile_number
        frames.append(frame)
    results = pd.concat(frames, ignore_index=True)

    output_root.mkdir(parents=True, exist_ok=True)
    ensemble_results_path = output_root / f"{ENSEMBLE_OUTPUT_STEM}_ensemble_results.parquet"
    results.to_parquet(ensemble_results_path, index=False)
    print(f"Saved ensemble retrieval table to: {ensemble_results_path.resolve()}")

    if not args.no_figure:
        make_waccmx_ensemble_figure(
            results,
            n_profiles=len(paths),
            figure_root=args.figure_root,
            paper_fig_dir=args.paper_fig_dir,
            gaussian_fit=args.gaussian_fit,
        )


def parse_profile_list(value):
    out = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, stop = part.split("-", 1)
            out.extend(range(int(start), int(stop) + 1))
        else:
            out.append(int(part))
    return out


def profile_number_from_environment():
    for name in ("PBS_ARRAY_INDEX", "PBS_ARRAYID", "SGE_TASK_ID", "SLURM_ARRAY_TASK_ID"):
        value = os.environ.get(name)
        if value:
            return int(value)
    return None


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waccm-file", type=Path, default=DEFAULT_WACCM_FILE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--figure-root", type=Path, default=DEFAULT_FIGURE_ROOT)
    parser.add_argument("--paper-fig-dir", type=Path, default=DEFAULT_PAPER_FIG_DIR)
    parser.add_argument("--density-source", default="auto", choices=("auto", "rho_var", "dummy_msis", "lev_t_ideal_gas", "edens"))
    parser.add_argument("--profile-number", type=int, default=None)
    parser.add_argument("--profiles", default=None, help="Comma/range list, e.g. '1,2,10-20'.")
    parser.add_argument("--count", action="store_true", help="Print the number of available WACCM-X profiles and exit.")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate cached per-profile parquet files and make the ensemble figure.")
    parser.add_argument("--no-figure", action="store_true", help="With --aggregate, only write the combined parquet table.")
    parser.add_argument("--gaussian-fit", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--wu-bounds", nargs=2, type=float, default=(-5.0, 5.0), metavar=("MIN", "MAX"))
    parser.add_argument("--position-uncertainty-m", type=float, default=0.2)
    parser.add_argument("--relative-position-uncertainty-m", type=float, default=0.02)
    parser.add_argument("--n-spheres", type=int, default=4)
    parser.add_argument("--navigation-seed", type=int, default=20260904)
    parser.add_argument("--nav-savgol-window", type=int, default=11)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.count:
        print(get_waccmx_profile_count(args.waccm_file, density_source=args.density_source))
        return 0

    if args.aggregate:
        aggregate_results(args)
        return 0

    if args.profiles:
        profile_numbers = parse_profile_list(args.profiles)
    else:
        profile_number = args.profile_number if args.profile_number is not None else profile_number_from_environment()
        if profile_number is None:
            parser.error("provide --profile-number/--profiles or run inside a supported array-job environment")
        profile_numbers = [profile_number]

    for profile_number in profile_numbers:
        run_profile_number(args, profile_number)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
