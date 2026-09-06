#!/usr/bin/env python3
"""Run the end-to-end metric gate for the second-review hardening work.

This script intentionally writes tables, not paper figures. It scores the
observable-only inversion across navigation-noise seeds and systematic
aerodynamic truth/retrieval mismatches, while retaining invalid retrievals in
the detailed table so failures cannot silently disappear from headline means.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.batch_inversion import retrieve_profile
from src.rocket_loader import getSphereV0, ramSpheres
from src.sphere import Spheresim
from src.wind_profiles import build_winds_dictionary_from_tma_vel


DEFAULT_PROFILE = REPO_ROOT / "data/tma_wind_profiles/Po180126-0512-1.vel"
DEFAULT_OUTPUT = REPO_ROOT / "outputs/second_review_validation"
CHECKPOINT_TAG = "checkpoint/before-hardware-design-study-20260904"


def nominal_area_to_mass_ratios(n_spheres=4, radius_m=0.5):
    """Nested A/m design inside the submitted 1-kg/2-kg envelope.

    The ordering keeps the original endpoint pair first, then fills the
    interval by bisection.  Consequently an N+1 experiment contains every
    sphere in the N experiment and its marginal improvement is well defined.
    """
    n_spheres = int(n_spheres)
    if n_spheres < 2:
        raise ValueError("At least two spheres are required")
    area = np.pi * float(radius_m) ** 2
    fractions = [0.0, 1.0]
    level = 1
    while len(fractions) < n_spheres:
        denominator = 2 ** level
        fractions.extend(
            numerator / denominator
            for numerator in range(1, denominator, 2)
        )
        level += 1
    fractions = np.asarray(fractions[:n_spheres], dtype=float)
    return area / 1.0 - fractions * (area / 1.0 - area / 2.0)


def build_super_soaker_case(profile_path: Path, cda_scales=None,
                            apply_spatiotemporal_gradients=False,
                            n_spheres=4,
                            forward_timestep_s=0.1,
                            sphere_designs=None,
                            truth_drag_model="independent_truth",
                            truth_lift_coefficient=0.0,
                            truth_force_model="independent_truth",
                            vertical_wind_m_s=25.0,
                            profile_dataframe=None,
                            profile_blend_km=30.0):
    if profile_dataframe is None:
        winds = build_winds_dictionary_from_tma_vel(
            profile_path, max_w_m_s=5.0
        )["df"].copy()
        winds["W"] = float(vertical_wind_m_s)
    else:
        winds = pd.DataFrame(profile_dataframe).copy()
        required = {"ALT", "U", "V", "W"}
        missing = sorted(required - set(winds.columns))
        if missing:
            raise ValueError(f"profile_dataframe is missing columns: {missing}")
    z0_km, maxalt_km, landinglat = 350.0, 400.0, 67.53845
    _, _, _, _, _, fitlat, fitlon, fitalt = ramSpheres(
        z0_km, maxalt_km, landinglat=landinglat, upleg=False, plots=False
    )
    if sphere_designs is None:
        n_spheres = int(n_spheres)
        area_to_mass = (
            np.asarray([np.pi * 0.5 ** 2], dtype=float)
            if n_spheres == 1
            else nominal_area_to_mass_ratios(n_spheres=n_spheres)
        )
        masses = np.pi * 0.5 ** 2 / area_to_mass
        radii = np.full(n_spheres, 0.5, dtype=float)
    else:
        sphere_designs = list(sphere_designs)
        if len(sphere_designs) < 1:
            raise ValueError("sphere_designs must contain at least one sphere")
        n_spheres = len(sphere_designs)
        masses = np.asarray([
            float(design["mass_kg"]) for design in sphere_designs
        ])
        radii = np.asarray([
            float(design["radius_m"]) for design in sphere_designs
        ])
        if np.any(masses <= 0.0) or np.any(radii <= 0.0):
            raise ValueError("sphere masses and radii must be positive")
        area_to_mass = np.pi * radii ** 2 / masses
    spread = area_to_mass.max() - area_to_mass.min()
    normalized = (
        np.zeros_like(area_to_mass)
        if np.isclose(spread, 0.0)
        else (area_to_mass.max() - area_to_mass) / spread
    )
    ejection_speeds = 0.001 - 0.002 * normalized
    velocities = [
        getSphereV0(
            z0_km,
            maxalt_km,
            ramspeed_km_s=1.0,
            ej_speed_km_s=ej_speed,
            landinglat=landinglat,
            upleg=False,
            fakeshiftlat=0.0,
            rotate_ramvec_upward_angle=0.0,
            spinfreq=0.0,
            dt_since_z0=0.0,
            payloadax_string="x",
        )
        for ej_speed in ejection_speeds
    ]
    if cda_scales is None:
        cda_scales = np.ones(n_spheres, dtype=float)
    cda_scales = np.asarray(cda_scales, dtype=float).ravel()
    if cda_scales.size == 1:
        cda_scales = np.full(n_spheres, float(cda_scales[0]))
    if cda_scales.size != n_spheres:
        raise ValueError("cda_scales must be scalar or have one value per sphere")
    spheres = []
    gradient_reference = dict(
        reference_lat_deg=float(fitlat[0]),
        reference_lon_deg=float(fitlon[0]),
        reference_time=datetime(2017, 3, 2, 5, 47, 0),
    )
    wind_gradients = dict(
        # Controlled stress case: 10 m/s change across 1,000 km plus a
        # 12 m/s change over the 1,200 s simulation.
        u_gradient_east_m_s_per_km=0.01,
        v_gradient_north_m_s_per_km=-0.01,
        u_tendency_m_s2=0.01,
    ) if apply_spatiotemporal_gradients else {}
    density_gradients = dict(
        # Approximately 10% density change across 1,000 km and 12% over
        # 1,200 s, applied in log-density space to preserve positivity.
        log_density_gradient_east_per_km=1e-4,
        log_density_tendency_per_s=1e-4,
    ) if apply_spatiotemporal_gradients else {}
    for mass, radius, velocity, cda_scale in zip(
        masses, radii, velocities, cda_scales
    ):
        sphere = Spheresim(
            fitalt[0],
            fitlat[0],
            fitlon[0],
            velocity,
            datetime(2017, 3, 2, 5, 47, 0),
            timestep=float(forward_timestep_s),
            tstart=0,
            tend=1200,
            min_gcaltitude_km=10,
            spheremass=mass,
            sphereradius=float(radius),
            use_neutralwindfunc="get_neutral_wind",
            use_atmosmodelfunc="get_atmos_model_with_profile",
            neutralwindf_parmdict=dict(
                ensamble=winds,
                profile_blend_km=float(profile_blend_km),
                **gradient_reference,
                **wind_gradients,
            ),
            atmosmodelf_parmdict=dict(
                ensamble=winds,
                profile_blend_km=float(profile_blend_km),
                **gradient_reference,
                **density_gradients,
            ),
            get_debug_vars=True,
            drag_model=str(truth_drag_model),
            cda_scale_factor=float(cda_scale),
            include_j2=True,
            lift_coefficient=float(truth_lift_coefficient),
            force_model=str(truth_force_model),
            verbose=False,
        )
        sphere.run(verbose=False)
        spheres.append(sphere)
    return spheres


def apply_navigation_model(
    spheres,
    uncertainty_m,
    seed,
    savgol_window,
    tracking_mode="differential",
    relative_uncertainty_m=0.02,
    averaging_window_points=11,
    differentiation_method="adaptive_savgol",
):
    spheres = copy.deepcopy(spheres)
    for sphere_number, sphere in enumerate(spheres):
        differential = str(tracking_mode).strip().lower() == "differential"
        np.random.seed(int(seed) + sphere_number)
        sphere.resample_result_and_calc_noisy_position(
            dt_new=0.01,
            npts_avg=int(averaging_window_points),
            uncertainty_m=(
                float(relative_uncertainty_m) if differential else float(uncertainty_m)
            ),
            common_position_uncertainty_m=(
                float(uncertainty_m) if differential else 0.0
            ),
            common_noise_seed=(int(seed) if differential else None),
            relative_noise_seed=(int(seed) + 1000 + sphere_number),
            noise_model="ar1",
            noise_ar1_phi=0.95,
            differentiation_method=str(differentiation_method),
            savgol_window=int(savgol_window),
            savgol_polyorder=3,
            derivative_stage="post_average",
        )
    return spheres


def retrieve_and_score(
    spheres,
    altitudes_km,
    case_name,
    seed,
    uncertainty_m,
    cda_scales,
    include_j2_correction,
    retrieval_mode="batch",
    tracking_mode="differential",
    variable_mode="joint",
    retrieval_drag_model="all_regime",
    estimate_cda_scale=True,
    vertical_wind_mode="piecewise_zero",
    vertical_wind_cutoff_km=80.0,
):
    altitudes_km = np.asarray(altitudes_km, dtype=float)
    mode = str(vertical_wind_mode).strip().lower()
    if mode == "free":
        pieces = ((altitudes_km, None),)
    elif mode == "fixed_zero":
        pieces = ((altitudes_km, 0.0),)
    elif mode == "piecewise_zero":
        pieces = tuple(
            (piece, fixed_wu)
            for piece, fixed_wu in (
                (altitudes_km[altitudes_km < float(vertical_wind_cutoff_km)], None),
                (altitudes_km[altitudes_km >= float(vertical_wind_cutoff_km)], 0.0),
            )
            if len(piece)
        )
    else:
        raise ValueError(f"Unknown vertical_wind_mode: {vertical_wind_mode}")
    diag = pd.concat([
        retrieve_profile(
            spheres,
            altitudes_km=piece,
            retrieval_mode=retrieval_mode,
            tracking_mode=tracking_mode,
            variable_mode=variable_mode,
            drag_model=str(retrieval_drag_model),
            include_j2_correction=bool(include_j2_correction),
            rho_bounds=(1e-14, 1e-3),
            vertical_wind_bounds=(-100.0, 100.0),
            fixed_vertical_wind_m_s=fixed_wu,
            estimate_cda_scale=bool(estimate_cda_scale),
            max_nfev=500,
        )
        for piece, fixed_wu in pieces
    ], ignore_index=True).sort_values("alt_km", ascending=False).reset_index(drop=True)

    truth_rows = []
    for altitude in diag["alt_km"].to_numpy(float):
        sample_i = int(np.nanargmin(np.abs(spheres[0].result["h_km"].to_numpy() - altitude)))
        row = spheres[0].result.iloc[sample_i]
        truth_rows.append(
            {
                "truth_rho": float(row["rho"]),
                "truth_wE": float(row["Uwind"]),
                "truth_wN": float(row["Vwind"]),
                "truth_wU": float(row["Wwind"]),
            }
        )
    truth = pd.DataFrame(truth_rows)
    scored = pd.concat([diag.reset_index(drop=True), truth], axis=1)
    if "retrieved_wE" in scored:
        scored["retrieved_wE_mean"] = scored["retrieved_wE"]
        scored["retrieved_wN_mean"] = scored["retrieved_wN"]
    else:
        wind_e_columns = [name for name in scored if name.startswith("retrieved_wE_s")]
        wind_n_columns = [name for name in scored if name.startswith("retrieved_wN_s")]
        scored["retrieved_wE_mean"] = scored[wind_e_columns].mean(axis=1)
        scored["retrieved_wN_mean"] = scored[wind_n_columns].mean(axis=1)
    scored["density_abs_error_pct"] = 100.0 * np.abs(
        scored["retrieved_rho"] - scored["truth_rho"]
    ) / scored["truth_rho"]
    scored["horizontal_wind_vector_error_m_s"] = np.hypot(
        scored["retrieved_wE_mean"] - scored["truth_wE"],
        scored["retrieved_wN_mean"] - scored["truth_wN"],
    )
    scored["vertical_wind_abs_error_m_s"] = np.abs(
        scored["retrieved_wU"] - scored["truth_wU"]
    )
    scored["case"] = case_name
    scored["seed"] = int(seed)
    scored["position_uncertainty_m"] = float(uncertainty_m)
    scored["truth_cda_scale_s1"] = float(cda_scales[0])
    scored["truth_cda_scale_s2"] = float(cda_scales[1])
    for sphere_i, scale in enumerate(cda_scales, start=1):
        scored[f"truth_cda_scale_s{sphere_i}"] = float(scale)
    scored["truth_cda_scales"] = json.dumps(np.asarray(cda_scales, dtype=float).tolist())
    scored["retrieval_includes_j2_correction"] = bool(include_j2_correction)
    scored["retrieval_mode_requested"] = str(retrieval_mode)
    scored["tracking_mode_requested"] = str(tracking_mode)
    scored["variable_mode_requested"] = str(variable_mode)
    scored["truth_drag_model"] = str(
        spheres[0].initparms.get("drag_model", "not_recorded")
    )
    scored["retrieval_drag_model"] = str(retrieval_drag_model)
    scored["shared_drag_model_control"] = bool(
        scored["truth_drag_model"].iloc[0] == str(retrieval_drag_model)
    )
    scored["truth_lift_coefficient"] = float(
        spheres[0].initparms.get("lift_coefficient", 0.0)
    )
    scored["truth_force_model"] = str(
        spheres[0].initparms.get("force_model", "standard")
    )
    scored["shared_force_implementation_control"] = bool(
        scored["truth_force_model"].iloc[0] == "standard"
    )
    scored["cda_scale_estimation_requested"] = bool(estimate_cda_scale)
    scored["vertical_wind_policy"] = mode
    scored["vertical_wind_cutoff_km"] = float(vertical_wind_cutoff_km)
    scored["vertical_wind_target_role"] = np.where(
        scored["vertical_wind_fixed"].astype(bool),
        "assumed_zero_nuisance_parameter",
        "retrieved_diagnostic",
    )
    return scored


def finite_stat(series, function):
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return float(function(values)) if values.size else np.nan


def summarize_run(scored):
    cda_errors = []
    for sphere_i in range(1, int(scored["n_spheres"].iloc[0]) + 1):
        retrieved_name = f"retrieved_cda_scale_s{sphere_i}"
        truth_name = f"truth_cda_scale_s{sphere_i}"
        if retrieved_name in scored and truth_name in scored:
            cda_errors.append(abs(
                float(scored[retrieved_name].iloc[0])
                - float(scored[truth_name].iloc[0])
            ))
    valid = scored["scientific_validity_flag"].astype(bool)
    valid_subset = scored.loc[valid]
    free_vertical = scored.loc[~scored["vertical_wind_fixed"].astype(bool)]
    valid_free_vertical = free_vertical.loc[
        free_vertical["scientific_validity_flag"].astype(bool)
    ]
    return {
        "case": str(scored["case"].iloc[0]),
        "seed": int(scored["seed"].iloc[0]),
        "position_uncertainty_m": float(scored["position_uncertainty_m"].iloc[0]),
        "truth_cda_scale_s1": float(scored["truth_cda_scale_s1"].iloc[0]),
        "truth_cda_scale_s2": float(scored["truth_cda_scale_s2"].iloc[0]),
        "retrieval_includes_j2_correction": bool(
            scored["retrieval_includes_j2_correction"].iloc[0]
        ),
        "n_altitudes": int(len(scored)),
        "optimizer_success_fraction": float(scored["optimizer_success"].mean()),
        "density_median_abs_error_pct_all": finite_stat(scored["density_abs_error_pct"], np.median),
        "horizontal_wind_mean_vector_error_m_s_all": finite_stat(
            scored["horizontal_wind_vector_error_m_s"], np.mean
        ),
        "vertical_wind_rmse_m_s_all": float(
            np.sqrt(finite_stat(scored["vertical_wind_abs_error_m_s"] ** 2, np.mean))
        ),
        "vertical_wind_rmse_m_s_free_only": (
            float(np.sqrt(finite_stat(
                free_vertical["vertical_wind_abs_error_m_s"] ** 2, np.mean
            ))) if len(free_vertical) else np.nan
        ),
        "vertical_wind_fixed_fraction": float(
            scored["vertical_wind_fixed"].astype(bool).mean()
        ),
        "vertical_wind_scored_altitude_max_km": (
            float(free_vertical["alt_km"].max()) if len(free_vertical) else np.nan
        ),
        "n_spheres": int(scored["n_spheres"].iloc[0]),
        "n_pairs": int(scored["n_pairs"].iloc[0]),
        "retrieval_mode": str(scored["retrieval_mode_requested"].iloc[0]),
        "tracking_mode": str(scored["tracking_mode_requested"].iloc[0]),
        "variable_mode": str(scored["variable_mode_requested"].iloc[0]),
        "truth_drag_model": str(scored["truth_drag_model"].iloc[0]),
        "retrieval_drag_model": str(scored["retrieval_drag_model"].iloc[0]),
        "shared_drag_model_control": bool(
            scored["shared_drag_model_control"].iloc[0]
        ),
        "truth_lift_coefficient": float(
            scored["truth_lift_coefficient"].iloc[0]
        ),
        "truth_force_model": str(scored["truth_force_model"].iloc[0]),
        "shared_force_implementation_control": bool(
            scored["shared_force_implementation_control"].iloc[0]
        ),
        "navigation_accel_to_drag_median_s1": finite_stat(
            scored["nav_acceleration_to_drag_ratio_s1"], np.median
        ),
        "navigation_accel_to_drag_median_s2": finite_stat(
            scored["nav_acceleration_to_drag_ratio_s2"], np.median
        ),
        "j2_to_drag_median_s1": finite_stat(
            scored["deterministic_force_to_drag_ratio_s1"], np.median
        ),
        "j2_to_drag_median_s2": finite_stat(
            scored["deterministic_force_to_drag_ratio_s2"], np.median
        ),
        "vertical_resolution_median_km": finite_stat(
            scored[["nav_vertical_resolution_km_s1", "nav_vertical_resolution_km_s2"]].stack(),
            np.median,
        ),
        "pair_separation_horizontal_median_km": finite_stat(
            scored["pair_separation_horizontal_median_m"], np.median
        ) / 1000.0,
        "pair_sample_dt_median_s": finite_stat(scored["pair_sample_dt_median_s"], np.median),
        "regularization_fraction": finite_stat(scored["regularization_fraction"], np.median),
        "valid_fraction": finite_stat(
            scored["scientific_validity_flag"], np.mean
        ),
        "scientific_valid_fraction": finite_stat(
            scored["scientific_validity_flag"], np.mean
        ),
        "density_median_abs_error_pct_valid": (
            finite_stat(valid_subset["density_abs_error_pct"], np.median)
            if len(valid_subset) else np.nan
        ),
        "horizontal_wind_mean_vector_error_m_s_valid": (
            finite_stat(
                valid_subset["horizontal_wind_vector_error_m_s"], np.mean
            ) if len(valid_subset) else np.nan
        ),
        "vertical_wind_rmse_m_s_valid": (
            float(np.sqrt(finite_stat(
                valid_free_vertical["vertical_wind_abs_error_m_s"] ** 2, np.mean
            ))) if len(valid_free_vertical) else np.nan
        ),
        "jacobian_condition_number": finite_stat(
            scored["jacobian_condition_number"], np.median
        ),
        "jacobian_full_rank_fraction": finite_stat(
            scored["jacobian_full_rank"], np.mean
        ),
        "state_bound_fraction": finite_stat(
            scored["state_bound_fraction"], np.median
        ),
        "bound_fraction": finite_stat(
            scored["state_bound_fraction"], np.median
        ),
        "ill_conditioned_fraction": float(np.mean(
            (~scored["jacobian_full_rank"].astype(bool))
            | (~np.isfinite(scored["jacobian_condition_number"]))
            | (scored["jacobian_condition_number"] > 1.0e12)
        )),
        "prior_dominated_state_fraction": finite_stat(
            scored["prior_dominated_state_fraction"], np.median
        ),
        "density_posterior_relative_sigma_pct_median": finite_stat(
            scored["retrieved_rho_relative_sigma_pct"], np.median
        ),
        "horizontal_wind_posterior_sigma_m_s_median": finite_stat(
            np.hypot(
                scored["retrieved_wE_sigma_m_s"],
                scored["retrieved_wN_sigma_m_s"],
            ),
            np.median,
        ),
        "vertical_wind_posterior_sigma_m_s_median": finite_stat(
            scored["retrieved_wU_sigma_m_s"], np.median
        ),
        "cda_scale_estimation_requested": bool(
            scored["cda_scale_estimation_requested"].iloc[0]
        ),
        "cda_scale_mean_absolute_error": (
            float(np.mean(cda_errors)) if cda_errors else np.nan
        ),
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", default="20260904,20260905,20260906,20260907,20260908")
    parser.add_argument("--alt-min", type=float, default=50.0)
    parser.add_argument("--alt-max", type=float, default=350.0)
    parser.add_argument("--alt-step", type=float, default=2.5)
    parser.add_argument(
        "--altitude-grid", choices=("paper", "uniform"), default="paper",
        help="paper uses 2.5/5/10-km sampling from low to high altitude",
    )
    parser.add_argument("--position-uncertainty-m", type=float, default=0.2)
    parser.add_argument("--relative-position-uncertainty-m", type=float, default=0.02)
    parser.add_argument("--n-spheres", type=int, default=4)
    parser.add_argument("--savgol-window", type=int, default=11)
    parser.add_argument("--forward-timestep-s", type=float, default=0.1)
    parser.add_argument(
        "--cases", default="all",
        help="comma-separated case names, or 'all'",
    )
    parser.add_argument(
        "--truth-drag-model", default="independent_truth",
        choices=(
            "independent_truth", "independent_truth_specular",
            "independent_truth_accommodation_0p5",
            "independent_truth_diffuse", "independent_truth_hot_wall",
            "all_regime", "legacy",
        ),
        help="forward-model drag law; independent_truth is the default anti-inverse-crime path",
    )
    parser.add_argument(
        "--retrieval-drag-model", default="all_regime",
        choices=("all_regime", "legacy"),
    )
    parser.add_argument(
        "--vertical-wind-mode",
        choices=("piecewise_zero", "free", "fixed_zero"),
        default="piecewise_zero",
    )
    parser.add_argument("--vertical-wind-cutoff-km", type=float, default=80.0)
    parser.add_argument("--truth-profile-vertical-wind-m-s", type=float, default=0.0)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if args.altitude_grid == "paper":
        pieces = (
            np.arange(50.0, 125.0 + 0.1, 2.5),
            np.arange(130.0, 200.0 + 0.1, 5.0),
            np.arange(210.0, 350.0 + 0.1, 10.0),
        )
        altitudes = np.unique(np.concatenate(pieces))
        altitudes = altitudes[
            (altitudes >= float(args.alt_min)) & (altitudes <= float(args.alt_max))
        ]
        for endpoint in (float(args.alt_min), float(args.alt_max)):
            if not np.any(np.isclose(altitudes, endpoint)):
                altitudes = np.append(altitudes, endpoint)
        altitudes = np.sort(altitudes)[::-1]
    else:
        altitudes = np.arange(
            args.alt_max, args.alt_min - 0.5 * args.alt_step, -args.alt_step
        )
    cases = {
        "nominal": (
            np.ones(args.n_spheres), False, True,
            args.truth_drag_model, args.retrieval_drag_model, 0.0,
        ),
        "shared_model_control": (
            np.ones(args.n_spheres), False, True,
            args.retrieval_drag_model, args.retrieval_drag_model, 0.0,
        ),
        "full_shared_physics_control": (
            np.ones(args.n_spheres), False, True,
            args.retrieval_drag_model, args.retrieval_drag_model, 0.0,
        ),
        "common_cda_plus10pct": (
            np.full(args.n_spheres, 1.1), False, True,
            args.truth_drag_model, args.retrieval_drag_model, 0.0,
        ),
        "differential_cda_minus10_plus10pct": (
            np.linspace(0.9, 1.1, args.n_spheres), False, True,
            args.truth_drag_model, args.retrieval_drag_model, 0.0,
        ),
        "spatiotemporal_gradient": (
            np.ones(args.n_spheres), True, True,
            args.truth_drag_model, args.retrieval_drag_model, 0.0,
        ),
        "j2_omitted": (
            np.ones(args.n_spheres), False, False,
            args.truth_drag_model, args.retrieval_drag_model, 0.0,
        ),
        "accommodation_specular": (
            np.ones(args.n_spheres), False, True,
            "independent_truth_specular", args.retrieval_drag_model, 0.0,
        ),
        "accommodation_diffuse": (
            np.ones(args.n_spheres), False, True,
            "independent_truth_diffuse", args.retrieval_drag_model, 0.0,
        ),
        "surface_temperature_hot": (
            np.ones(args.n_spheres), False, True,
            "independent_truth_hot_wall", args.retrieval_drag_model, 0.0,
        ),
        "spin_lift_cl_0p02": (
            np.ones(args.n_spheres), False, True,
            args.truth_drag_model, args.retrieval_drag_model, 0.02,
        ),
    }
    if str(args.cases).strip().lower() != "all":
        requested = [name.strip() for name in args.cases.split(",") if name.strip()]
        unknown = sorted(set(requested) - set(cases))
        if unknown:
            raise ValueError(f"Unknown validation cases: {unknown}")
        cases = {name: cases[name] for name in requested}

    started = perf_counter()
    detail_frames = []
    summaries = []
    for case_name, (
        cda_scales, use_gradients, include_j2_correction,
        truth_drag_model, retrieval_drag_model, truth_lift_coefficient,
    ) in cases.items():
        base_spheres = build_super_soaker_case(
            args.profile,
            cda_scales=cda_scales,
            apply_spatiotemporal_gradients=use_gradients,
            n_spheres=args.n_spheres,
            forward_timestep_s=args.forward_timestep_s,
            truth_drag_model=truth_drag_model,
            truth_lift_coefficient=truth_lift_coefficient,
            truth_force_model=(
                "standard" if case_name == "full_shared_physics_control"
                else "independent_truth"
            ),
            vertical_wind_m_s=args.truth_profile_vertical_wind_m_s,
        )
        run_seeds = [seeds[0]] if args.position_uncertainty_m == 0.0 else seeds
        for seed in run_seeds:
            spheres = apply_navigation_model(
                base_spheres,
                uncertainty_m=args.position_uncertainty_m,
                seed=seed,
                savgol_window=args.savgol_window,
                relative_uncertainty_m=args.relative_position_uncertainty_m,
            )
            scored = retrieve_and_score(
                spheres,
                altitudes,
                case_name,
                seed,
                args.position_uncertainty_m,
                cda_scales,
                include_j2_correction,
                retrieval_drag_model=retrieval_drag_model,
                vertical_wind_mode=args.vertical_wind_mode,
                vertical_wind_cutoff_km=args.vertical_wind_cutoff_km,
            )
            detail_frames.append(scored)
            summary = summarize_run(scored)
            summaries.append(summary)
            print(json.dumps(summary, sort_keys=True), flush=True)

    details = pd.concat(detail_frames, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    details.to_csv(args.output_dir / "retrieval_metrics_by_altitude.csv", index=False)
    summary_df.to_csv(args.output_dir / "retrieval_metrics_by_run.csv", index=False)
    metadata = {
        "checkpoint_tag": CHECKPOINT_TAG,
        "profile": str(args.profile),
        "seeds": seeds,
        "altitudes_km": altitudes.tolist(),
        "position_uncertainty_m": float(args.position_uncertainty_m),
        "forward_timestep_s": float(args.forward_timestep_s),
        "cases": list(cases),
        "noise_model": "AR(1)",
        "noise_ar1_phi": 0.95,
        "input_sample_rate_hz": 100.0,
        "averaging_window_points": 11,
        "savgol_window_output_points": int(args.savgol_window),
        "navigation_acceleration_to_drag_gate": 0.25,
        "deterministic_force_to_drag_gate": 0.25,
        "truth_includes_j2": True,
        "nominal_retrieval_includes_j2": True,
        "default_truth_drag_model": str(args.truth_drag_model),
        "default_truth_force_model": "independent_truth",
        "retrieval_drag_model": str(args.retrieval_drag_model),
        "truth_profile_vertical_wind_m_s": args.truth_profile_vertical_wind_m_s,
        "vertical_wind_mode": args.vertical_wind_mode,
        "vertical_wind_cutoff_km": args.vertical_wind_cutoff_km,
        "vertical_wind_scoring_policy": (
            "The all-row value is retained for compatibility; free-only and valid "
            "vertical-wind metrics exclude fixed-zero rows above the cutoff."
        ),
        "science_targets_at_or_above_cutoff": [
            "neutral_density", "eastward_wind", "northward_wind"
        ],
        "shared_model_control_included": True,
        "cda_scale_estimation_default": True,
        "cda_scale_prior_sigma_fraction": 0.05,
        "posterior_approximation": "local Gauss-Newton from whitened data and priors",
        "elapsed_seconds": perf_counter() - started,
    }
    (args.output_dir / "validation_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
