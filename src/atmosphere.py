import numpy as np
import pandas as pd
from scipy.interpolate import griddata

from .constants import MMMass
from .geodesy import geod2geoc


try:
    import pyglow
except Exception:
    pyglow = None

try:
    import pyhwm
except Exception:
    pyhwm = None

try:
    import pyhwm2014
except Exception:
    pyhwm2014 = None


def _compute_synthetic_vertical_wind(Uwind, Vwind, h_km, scalingW=None, k=0.05):
    if scalingW is None:
        scalingW = 0.01

    if h_km < 5:
        return np.sqrt(Uwind ** 2.0 + Vwind ** 2.0) * np.sin(2 * np.pi * h_km * k) * scalingW + scalingW * h_km

    return np.sqrt(Uwind ** 2.0 + Vwind ** 2.0) * np.sin(2 * np.pi * h_km * k) * scalingW


def _smoothstep(x):
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _interp_profile_1d(h_prof, y_prof, h_km, method="linear"):
    h_prof = np.asarray(h_prof, dtype=float)
    y_prof = np.asarray(y_prof, dtype=float)
    ok = np.isfinite(h_prof) & np.isfinite(y_prof)
    h_prof = h_prof[ok]
    y_prof = y_prof[ok]
    if h_prof.size < 2:
        return np.nan

    # griddata works for 1D coordinates too, but may fail for cubic on sparse data.
    y = griddata(h_prof, y_prof, float(h_km), method=method)
    if y is None or not np.isfinite(y):
        y = griddata(h_prof, y_prof, float(h_km), method="linear")
    if y is None or not np.isfinite(y):
        # final fallback nearest neighbor
        y = y_prof[np.argmin(np.abs(h_prof - float(h_km)))]
    return float(y)


def _blend_profile_with_backend(h_km, h_prof, y_prof, y_backend, blend_km=25.0, interp_method="linear"):
    """
    Blend profile value with backend value around profile altitude bounds.

    Transition behavior:
    - Interior core: pure profile.
    - Boundary bands: smooth profile->backend blend across +/- blend_km around
      each profile edge.
    - Far outside: pure backend.
    """
    h_prof = np.asarray(h_prof, dtype=float)
    y_prof = np.asarray(y_prof, dtype=float)
    ok = np.isfinite(h_prof) & np.isfinite(y_prof)
    h_prof = h_prof[ok]
    y_prof = y_prof[ok]
    if h_prof.size < 2:
        return float(y_backend)

    h_min = float(np.min(h_prof))
    h_max = float(np.max(h_prof))
    blend_km = max(float(blend_km), 0.0)

    # No blending requested: profile inside bounds, backend outside bounds.
    if blend_km == 0.0:
        if h_min <= h_km <= h_max:
            return _interp_profile_1d(h_prof, y_prof, h_km, method=interp_method)
        return float(y_backend)

    if h_km < h_min - blend_km or h_km > h_max + blend_km:
        return float(y_backend)

    y_clamped = _interp_profile_1d(
        h_prof,
        y_prof,
        np.clip(float(h_km), h_min, h_max),
        method=interp_method,
    )

    # Interior core is pure profile.
    if (h_min + blend_km) <= h_km <= (h_max - blend_km):
        return float(y_clamped)

    # Lower boundary transition: [h_min - blend, h_min + blend]
    if h_km < (h_min + blend_km):
        t = (h_km - (h_min - blend_km)) / (2.0 * blend_km)  # 0..1
        w_profile = _smoothstep(t)
        return float(w_profile * y_clamped + (1.0 - w_profile) * float(y_backend))

    # Upper boundary transition: [h_max - blend, h_max + blend]
    t = ((h_max + blend_km) - h_km) / (2.0 * blend_km)  # 1..0 across band
    w_profile = _smoothstep(t)
    return float(w_profile * y_clamped + (1.0 - w_profile) * float(y_backend))


def _extract_uv_from_obj(obj):
    if obj is None:
        raise ValueError("No wind object returned")

    if isinstance(obj, dict):
        for u_key, v_key in (
            ("u", "v"),
            ("U", "V"),
            ("zonal", "meridional"),
            ("zonal_wind", "meridional_wind"),
        ):
            if u_key in obj and v_key in obj:
                return float(obj[u_key]), float(obj[v_key])

    if hasattr(obj, "u") and hasattr(obj, "v"):
        return float(obj.u), float(obj.v)

    if isinstance(obj, (tuple, list, np.ndarray)) and len(obj) >= 2:
        return float(obj[0]), float(obj[1])

    raise ValueError("Could not extract u/v winds from pyhwm output")


def _get_hwm_winds_from_pyhwm(T, h_km, gdlat, glon, ap=10.0):
    # Try pyhwm2014 HWM14 constructor API first (same pattern as winds_hwm.py).
    if pyhwm2014 is not None:
        hwm14_cls = getattr(pyhwm2014, "HWM14", None)
        if hwm14_cls is not None:
            try:
                year = int(T.year)
                day = int(T.timetuple().tm_yday)
                ut = float(T.hour + T.minute / 60.0 + T.second / 3600.0)

                h = hwm14_cls(
                    alt=float(h_km),
                    altlim=[float(h_km), float(h_km)],
                    altstp=1,
                    year=year,
                    day=day,
                    ut=ut,
                    glat=float(gdlat),
                    glon=float(glon),
                    ap=[-1, float(ap)],
                    option=1,
                    verbose=False,
                )

                # pyhwm2014 exposes Uwind/Vwind fields.
                u = float(np.ravel(h.Uwind)[0])
                v = float(np.ravel(h.Vwind)[0])
                return u, v
            except Exception:
                # Fall through to possible alternative pyhwm2014 wrappers.
                try:
                    model = hwm14_cls()
                    out = model.run(T, float(h_km), float(gdlat), float(glon))
                    return _extract_uv_from_obj(out)
                except Exception:
                    pass

    # Try pyhwm module-level API variants.
    if pyhwm is not None:
        for fn_name in ("hwm14", "hwm", "run"):
            fn = getattr(pyhwm, fn_name, None)
            if callable(fn):
                try:
                    out = fn(T, float(h_km), float(gdlat), float(glon))
                    return _extract_uv_from_obj(out)
                except Exception:
                    continue

    raise ImportError("No compatible pyhwm backend available")


def _get_backend_hwm_winds(T, h_km, gdlat, glon, scalingU=2.05, scalingV=1.25, scalingW=None, k=0.05, ap=10.0):
    """
    Get model winds from HWM backends (pyhwm preferred, pyglow fallback, else 0).
    Returns (Uwind, Vwind, Wwind) in geodetic ENU convention.
    """
    Uwind = 0.0
    Vwind = 0.0
    have_hwm = False

    # Primary wind backend: pyhwm/pyhwm2014.
    if pyhwm is not None or pyhwm2014 is not None:
        try:
            u_pyhwm, v_pyhwm = _get_hwm_winds_from_pyhwm(T, h_km, gdlat, glon, ap=ap)
            Uwind = u_pyhwm * scalingU
            Vwind = v_pyhwm * scalingV
            have_hwm = True
        except Exception:
            have_hwm = False

    # Fallback wind backend: pyglow.
    if (not have_hwm) and (pyglow is not None):
        try:
            pt = pyglow.Point(T, gdlat, glon, h_km)
            pt.run_hwm()
            Uwind = float(pt.u) * scalingU
            Vwind = float(pt.v) * scalingV
            have_hwm = True
        except Exception:
            have_hwm = False

    Wwind = _compute_synthetic_vertical_wind(Uwind, Vwind, h_km, scalingW=scalingW, k=k)
    return float(Uwind), float(Vwind), float(Wwind)


def _profile_local_offsets_km_s(T, gdlat, glon, reference_lat_deg=None,
                                reference_lon_deg=None, reference_time=None):
    """Return east/north offsets [km] and time offset [s] for profile gradients."""
    if reference_lat_deg is None or reference_lon_deg is None:
        east_km = north_km = 0.0
    else:
        north_km = (float(gdlat) - float(reference_lat_deg)) * 111.32
        east_km = (
            (float(glon) - float(reference_lon_deg))
            * 111.32
            * np.cos(np.deg2rad(float(reference_lat_deg)))
        )
    if reference_time is None:
        dt_s = 0.0
    else:
        dt_s = float((T - reference_time).total_seconds())
    return east_km, north_km, dt_s


def get_neutral_wind(
    T,
    h_km,
    gdlat,
    glon,
    scalingU=2.05,
    scalingV=1.25,
    scalingW=None,
    k=0.05,
    ensamble=None,
    ap=10.0,
    profile_blend_km=25.0,
    profile_interp_method="linear",
    reference_lat_deg=None,
    reference_lon_deg=None,
    reference_time=None,
    u_gradient_east_m_s_per_km=0.0,
    u_gradient_north_m_s_per_km=0.0,
    v_gradient_east_m_s_per_km=0.0,
    v_gradient_north_m_s_per_km=0.0,
    u_tendency_m_s2=0.0,
    v_tendency_m_s2=0.0,
):
    """
    Return neutral wind vector in spherical coords (r, theta, phi).
    """
    if isinstance(ensamble, pd.DataFrame):
        required = {"ALT", "U", "V", "W"}
        if required.issubset(set(ensamble.columns)):
            HProf = ensamble.ALT.values
            UProf = ensamble.U.values
            VProf = ensamble.V.values
            WProf = ensamble.W.values

            U_model, V_model, W_model = _get_backend_hwm_winds(
                T, h_km, gdlat, glon,
                scalingU=scalingU, scalingV=scalingV, scalingW=scalingW, k=k, ap=ap
            )

            Uwind = _blend_profile_with_backend(
                h_km, HProf, UProf, U_model,
                blend_km=profile_blend_km,
                interp_method=profile_interp_method,
            )
            Vwind = _blend_profile_with_backend(
                h_km, HProf, VProf, V_model,
                blend_km=profile_blend_km,
                interp_method=profile_interp_method,
            )
            Wwind = _blend_profile_with_backend(
                h_km, HProf, WProf, W_model,
                blend_km=profile_blend_km,
                interp_method=profile_interp_method,
            )
            east_km, north_km, dt_s = _profile_local_offsets_km_s(
                T, gdlat, glon, reference_lat_deg, reference_lon_deg, reference_time
            )
            Uwind += (
                float(u_gradient_east_m_s_per_km) * east_km
                + float(u_gradient_north_m_s_per_km) * north_km
                + float(u_tendency_m_s2) * dt_s
            )
            Vwind += (
                float(v_gradient_east_m_s_per_km) * east_km
                + float(v_gradient_north_m_s_per_km) * north_km
                + float(v_tendency_m_s2) * dt_s
            )

            _, _, v_theta, v_r = geod2geoc(gdlat, h_km, Vwind, -Wwind)
            return np.array([v_r, v_theta, Uwind]).reshape((1, 3))

    if ensamble == "SS_HWM":
        try:
            df = pd.read_pickle("SS_HWM_Profile.pkl")
            df.dropna(axis=0, how="any", inplace=True)
            HProf = df.alt.values
            UProf = df.u.values
            VProf = df.v.values
            WProf = df.w.values

            U_model, V_model, W_model = _get_backend_hwm_winds(
                T, h_km, gdlat, glon,
                scalingU=scalingU, scalingV=scalingV, scalingW=scalingW, k=k, ap=ap
            )

            Uwind = _blend_profile_with_backend(
                h_km, HProf, UProf, U_model,
                blend_km=profile_blend_km,
                interp_method=profile_interp_method,
            )
            Vwind = _blend_profile_with_backend(
                h_km, HProf, VProf, V_model,
                blend_km=profile_blend_km,
                interp_method=profile_interp_method,
            )
            Wwind = _blend_profile_with_backend(
                h_km, HProf, WProf, W_model,
                blend_km=profile_blend_km,
                interp_method=profile_interp_method,
            )
            _, _, v_theta, v_r = geod2geoc(gdlat, h_km, Vwind, -Wwind)
            return np.array([v_r, v_theta, Uwind]).reshape((1, 3))
        except Exception as exc:
            print(f"An error occurred: {exc}")
            print("Returning constant winds of [-40, 25, -15]")
            return np.array([[-40.0, 25.0, -15.0]])

    Uwind, Vwind, Wwind = _get_backend_hwm_winds(
        T, h_km, gdlat, glon,
        scalingU=scalingU, scalingV=scalingV, scalingW=scalingW, k=k, ap=ap
    )
    _, _, v_theta, v_r = geod2geoc(gdlat, h_km, Vwind, -Wwind)
    return np.array([v_r, v_theta, Uwind]).reshape((1, 3))


def use_constantwinds(T, h_km, gdlat, glon):
    return np.array([[-40.0, 25.0, -15.0]])


def dumb_atmos_massdens_and_temperature_model(T, h_km, gdlat, glon, h0_km=500, n0=1e13, H_km=50, kgmol=MMMass):
    """
    Get mass density and temperature at given height, geodetic latitude, lon.
    """
    k0_km = 0
    n0_mol = n0 / 6.02214076e23
    rho_atmos = MMMass * n0_mol * np.exp(-(h_km - k0_km) / H_km)
    T_atmos = 288.0

    return rho_atmos, T_atmos


try:
    from pymsis import msis

    def msis_atmos_statePYMSIS(T, h_km, gdlat, glon):
        """
        Return composition-aware atmospheric state from PyMSIS.

        PyMSIS output order:
        [mass_density, N2, O2, O, He, H, Ar, N, anomalous_O, NO, temperature]
        """
        result = msis.run(T, glon, gdlat, h_km, geomagnetic_activity=-1)
        vals = np.asarray(result).reshape(-1)
        if vals.size < 11:
            raise ValueError(f"Unexpected PyMSIS output size: {vals.size}")

        return {
            "rho": float(vals[0]),
            "Tn": float(vals[10]),
            "species_number_density": {
                "N2": float(vals[1]),
                "O2": float(vals[2]),
                "O": float(vals[3]),
                "He": float(vals[4]),
                "H": float(vals[5]),
                "Ar": float(vals[6]),
                "N": float(vals[7]),
                "anomalous_O": float(vals[8]),
                "NO": float(vals[9]),
            },
        }

    def msis_atmos_massdens_and_temperature_modelPYMSIS(T, h_km, gdlat, glon):
        state = msis_atmos_statePYMSIS(T, h_km, gdlat, glon)
        return [state["rho"], state["Tn"]]

    atmos_model_rho_and_T = msis_atmos_massdens_and_temperature_modelPYMSIS
except Exception:
    try:
        import msis2

        def msis_atmos_massdens_and_temperature_model(T, h_km, gdlat, glon):
            msisout = msis2.run(T, h_km, gdlat, glon)
            rho_atmos = msisout["Total"].values.flatten()[0] / 1000 * 1e6
            T_atmos = msisout["Tn"].values.flatten()[0]
            return rho_atmos, T_atmos

        atmos_model_rho_and_T = msis_atmos_massdens_and_temperature_model
    except Exception:
        print("Couldn't import pymsis or msis2 module! Using dumb atmospheric model ...")
        atmos_model_rho_and_T = dumb_atmos_massdens_and_temperature_model


# Save backend atmos model function before wrapping logic.
_atmos_backend_rho_and_T = atmos_model_rho_and_T


def get_atmos_model_with_profile(
    T,
    h_km,
    gdlat,
    glon,
    ensamble=None,
    profile_blend_km=25.0,
    profile_interp_method="linear",
    profile_rho_col_candidates=("RHO", "rho", "modelrho", "DENS", "dens"),
    profile_temp_col_candidates=("T", "TEMP", "Tn", "T_atmos", "temp"),
    reference_lat_deg=None,
    reference_lon_deg=None,
    reference_time=None,
    log_density_gradient_east_per_km=0.0,
    log_density_gradient_north_per_km=0.0,
    log_density_tendency_per_s=0.0,
):
    """
    Optional blended density/temperature model:
    - Uses ensemble/profile rho/T columns if present.
    - Smoothly blends to backend atmos model near/outside profile altitude range.
    """
    rho_model, T_model = _atmos_backend_rho_and_T(T, h_km, gdlat, glon)

    if not isinstance(ensamble, pd.DataFrame):
        return rho_model, T_model

    if "ALT" not in ensamble.columns:
        return rho_model, T_model

    h_prof = ensamble["ALT"].values

    rho_col = next((c for c in profile_rho_col_candidates if c in ensamble.columns), None)
    temp_col = next((c for c in profile_temp_col_candidates if c in ensamble.columns), None)

    if rho_col is not None:
        rho_prof = ensamble[rho_col].values
        # Some legacy pipelines store log(rho) in modelrho.
        if rho_col.lower() == "modelrho":
            rho_prof = np.exp(rho_prof)
        rho_out = _blend_profile_with_backend(
            h_km, h_prof, rho_prof, rho_model,
            blend_km=profile_blend_km,
            interp_method=profile_interp_method,
        )
    else:
        rho_out = rho_model

    if temp_col is not None:
        T_prof = ensamble[temp_col].values
        T_out = _blend_profile_with_backend(
            h_km, h_prof, T_prof, T_model,
            blend_km=profile_blend_km,
            interp_method=profile_interp_method,
        )
    else:
        T_out = T_model

    east_km, north_km, dt_s = _profile_local_offsets_km_s(
        T, gdlat, glon, reference_lat_deg, reference_lon_deg, reference_time
    )
    log_factor = (
        float(log_density_gradient_east_per_km) * east_km
        + float(log_density_gradient_north_per_km) * north_km
        + float(log_density_tendency_per_s) * dt_s
    )
    rho_out = float(rho_out) * float(np.exp(log_factor))
    return float(rho_out), float(T_out)
