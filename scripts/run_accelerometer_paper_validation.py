#!/usr/bin/env python3
"""Run the hardened paper OSSE with GNSS plus distributed accelerometers.

The default measurement path uses GNSS position for altitude, a correlated
0.02-m/s GNSS/INS velocity channel, and six distributed antipodal
accelerometer triads per sphere for non-gravitational specific force.  Truth
generation remains independently coded; shared-physics paths are explicit
controls.  GNSS-second-derivative and integrated-position hybrid paths are
retained as named comparisons.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_hardware_design_study import (
    inject_direct_velocity,
    inject_specific_force,
    score_retrieval,
    summarize,
)
from scripts.run_second_review_validation import (
    CHECKPOINT_TAG,
    DEFAULT_PROFILE,
    apply_navigation_model,
    build_super_soaker_case,
)
from src.wind_profiles import build_winds_dictionary_from_tma_vel


DEFAULT_OUTPUT = REPO_ROOT / "outputs/paper_accelerometer_validation_v5"


def build_paper_altitude_grid(alt_min=50.0, alt_max=350.0):
    """Full paper grid: 2.5 km low, 5 km middle, and 10 km high."""
    pieces = (
        np.arange(50.0, 125.0 + 0.1, 2.5),
        np.arange(130.0, 200.0 + 0.1, 5.0),
        np.arange(210.0, 350.0 + 0.1, 10.0),
    )
    grid = np.unique(np.concatenate(pieces))
    grid = grid[(grid >= float(alt_min)) & (grid <= float(alt_max))]
    for endpoint in (float(alt_min), float(alt_max)):
        if not np.any(np.isclose(grid, endpoint)):
            grid = np.append(grid, endpoint)
    return np.sort(grid)[::-1]


def parser():
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    out.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    out.add_argument(
        "--seeds", default="20260904,20260905,20260906,20260907,20260908"
    )
    out.add_argument("--alt-min", type=float, default=50.0)
    out.add_argument("--alt-max", type=float, default=350.0)
    out.add_argument("--alt-step", type=float, default=2.5)
    out.add_argument(
        "--altitude-grid", choices=("paper", "uniform"), default="paper",
        help="paper uses 2.5/5/10-km sampling from low to high altitude",
    )
    out.add_argument("--forward-timestep-s", type=float, default=0.1)
    out.add_argument("--n-spheres", type=int, default=4)
    out.add_argument("--n-triads", type=int, default=6)
    out.add_argument("--position-uncertainty-m", type=float, default=0.2)
    out.add_argument("--relative-position-uncertainty-m", type=float, default=0.02)
    out.add_argument("--velocity-uncertainty-m-s", type=float, default=0.02)
    out.add_argument("--calibrated-bias-sigma-ug", type=float, default=0.2)
    out.add_argument("--bias-prior-sigma-ug", type=float, default=0.05)
    out.add_argument(
        "--vertical-wind-mode",
        choices=("piecewise_zero", "free", "fixed_zero"),
        default="piecewise_zero",
        help="piecewise_zero retrieves w below the cutoff and fixes w=0 above it",
    )
    out.add_argument("--vertical-wind-cutoff-km", type=float, default=80.0)
    out.add_argument(
        "--truth-profile-vertical-wind-m-s", type=float, default=0.0,
        help="vertical wind assigned to TMA profiles lacking a measured W column",
    )
    out.add_argument("--cases", default="all")
    out.add_argument(
        "--skip-pathway-controls", action="store_true",
        help="Run only requested physical cases; omit nominal navigation/hybrid controls",
    )
    out.add_argument(
        "--pathway-controls",
        choices=("both", "navigation", "hybrid", "none"),
        default="both",
        help="Select optional nominal controls; legacy --skip-pathway-controls maps to none",
    )
    return out


def case_specs(n_spheres):
    ones = np.ones(int(n_spheres))
    return {
        "nominal": (ones, False, True, "independent_truth", "all_regime", 0.0,
                    "independent_truth"),
        "shared_model_control": (ones, False, True, "all_regime", "all_regime", 0.0,
                                 "independent_truth"),
        "full_shared_physics_control": (ones, False, True, "all_regime", "all_regime", 0.0,
                                        "standard"),
        "common_cda_plus10pct": (np.full(int(n_spheres), 1.1), False, True,
                                  "independent_truth", "all_regime", 0.0,
                                  "independent_truth"),
        "differential_cda_minus10_plus10pct": (
            np.linspace(0.9, 1.1, int(n_spheres)), False, True,
            "independent_truth", "all_regime", 0.0, "independent_truth",
        ),
        "spatiotemporal_gradient": (ones, True, True, "independent_truth",
                                    "all_regime", 0.0, "independent_truth"),
        "j2_omitted": (ones, False, False, "independent_truth", "all_regime", 0.0,
                       "independent_truth"),
        "accommodation_specular": (ones, False, True, "independent_truth_specular",
                                    "all_regime", 0.0, "independent_truth"),
        "accommodation_diffuse": (ones, False, True, "independent_truth_diffuse",
                                   "all_regime", 0.0, "independent_truth"),
        "surface_temperature_hot": (ones, False, True, "independent_truth_hot_wall",
                                    "all_regime", 0.0, "independent_truth"),
        "spin_lift_cl_0p02": (ones, False, True, "independent_truth", "all_regime",
                              0.02, "independent_truth"),
    }


def add_accelerometer_diagnostics(scored, spheres):
    sigma_ratios = []
    force_error_ratios = []
    for altitude in scored["alt_km"].to_numpy(float):
        altitude_sigmas = []
        altitude_errors = []
        for sphere in spheres:
            frame = sphere.result
            index = int(np.nanargmin(np.abs(frame["h_km"].to_numpy(float) - altitude)))
            row = frame.iloc[index]
            drag = row[["accel_dragE", "accel_dragN", "accel_dragU"]].to_numpy(float)
            buoy = row[[
                "accel_buoyancyE", "accel_buoyancyN", "accel_buoyancyU"
            ]].to_numpy(float)
            measured = row[[
                "specific_force_E", "specific_force_N", "specific_force_U"
            ]].to_numpy(float)
            drag_norm = max(np.linalg.norm(drag), np.finfo(float).tiny)
            altitude_sigmas.append(
                float(row["specific_force_sigma_m_s2"]) / drag_norm
            )
            altitude_errors.append(np.linalg.norm(measured - drag - buoy) / drag_norm)
        sigma_ratios.append(float(np.median(altitude_sigmas)))
        force_error_ratios.append(float(np.median(altitude_errors)))
    scored["accelerometer_reported_sigma_to_drag_median"] = sigma_ratios
    scored["accelerometer_realized_error_to_drag_median"] = force_error_ratios
    return scored


def score_with_vertical_wind_policy(
    spheres, altitudes, observable, include_j2, retrieval_drag_model,
    estimate_bias, bias_prior_sigma_ug, vertical_wind_mode="piecewise_zero",
    vertical_wind_cutoff_km=80.0,
):
    """Run one or two batch solves while fixing unidentifiable high-altitude w."""
    altitudes = np.asarray(altitudes, dtype=float)
    mode = str(vertical_wind_mode).strip().lower()
    if mode == "free":
        pieces = ((altitudes, None),)
    elif mode == "fixed_zero":
        pieces = ((altitudes, 0.0),)
    elif mode == "piecewise_zero":
        low = altitudes[altitudes < float(vertical_wind_cutoff_km)]
        high = altitudes[altitudes >= float(vertical_wind_cutoff_km)]
        pieces = tuple(
            (piece, fixed_wu)
            for piece, fixed_wu in ((low, None), (high, 0.0))
            if len(piece)
        )
    else:
        raise ValueError(f"Unknown vertical_wind_mode: {vertical_wind_mode}")
    frames = []
    for piece_altitudes, fixed_wu in pieces:
        frames.append(score_retrieval(
            spheres,
            piece_altitudes,
            observable,
            "differential",
            estimate_bias,
            accel_bias_prior_ug=bias_prior_sigma_ug,
            include_j2_correction=include_j2,
            retrieval_drag_model=retrieval_drag_model,
            fixed_vertical_wind_m_s=fixed_wu,
        ))
    scored = pd.concat(frames, ignore_index=True).sort_values(
        "alt_km", ascending=False
    ).reset_index(drop=True)
    scored["vertical_wind_policy"] = mode
    scored["vertical_wind_cutoff_km"] = float(vertical_wind_cutoff_km)
    scored["vertical_wind_target_role"] = np.where(
        scored["vertical_wind_fixed"].astype(bool),
        "assumed_zero_nuisance_parameter",
        "retrieved_diagnostic",
    )
    return scored


def run_retrieval(case_name, seed, spheres, altitudes, observable,
                  include_j2, retrieval_drag_model, estimate_bias,
                  bias_prior_sigma_ug, metadata,
                  vertical_wind_mode="piecewise_zero",
                  vertical_wind_cutoff_km=80.0):
    scored = score_with_vertical_wind_policy(
        spheres, altitudes, observable, include_j2, retrieval_drag_model,
        estimate_bias, bias_prior_sigma_ug,
        vertical_wind_mode=vertical_wind_mode,
        vertical_wind_cutoff_km=vertical_wind_cutoff_km,
    )
    scored = add_accelerometer_diagnostics(scored, spheres)
    scored["case"] = case_name
    scored["seed"] = int(seed)
    scored["measurement_path"] = metadata["measurement_path"]
    summary = summarize(case_name, seed, "nominal", scored, metadata)
    free_vertical = scored.loc[~scored["vertical_wind_fixed"].astype(bool)]
    summary["vertical_wind_rmse_m_s"] = (
        float(np.sqrt(np.nanmean(
            free_vertical["vertical_wind_abs_error_m_s"].to_numpy(float) ** 2
        ))) if len(free_vertical) else np.nan
    )
    summary["vertical_wind_posterior_sigma_m_s_median"] = (
        float(np.nanmedian(free_vertical["retrieved_wU_sigma_m_s"]))
        if len(free_vertical) else np.nan
    )
    summary["vertical_wind_fixed_fraction"] = float(
        scored["vertical_wind_fixed"].astype(bool).mean()
    )
    summary["vertical_wind_scored_altitude_max_km"] = (
        float(free_vertical["alt_km"].max()) if len(free_vertical) else np.nan
    )
    summary["accelerometer_reported_sigma_to_drag_median"] = float(np.nanmedian(
        scored["accelerometer_reported_sigma_to_drag_median"]
    ))
    summary["accelerometer_realized_error_to_drag_median"] = float(np.nanmedian(
        scored["accelerometer_realized_error_to_drag_median"]
    ))
    print(json.dumps(summary, sort_keys=True), flush=True)
    return scored, summary


def main(argv=None):
    args = parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    if args.altitude_grid == "paper":
        altitudes = build_paper_altitude_grid(args.alt_min, args.alt_max)
    else:
        altitudes = np.arange(
            args.alt_max, args.alt_min - 0.5 * args.alt_step, -args.alt_step
        )
    specs = case_specs(args.n_spheres)
    if str(args.cases).strip().lower() != "all":
        requested = [item.strip() for item in args.cases.split(",") if item.strip()]
        unknown = sorted(set(requested) - set(specs))
        if unknown:
            raise ValueError(f"Unknown cases: {unknown}")
        specs = {name: specs[name] for name in requested}

    started = perf_counter()
    details = []
    summaries = []
    for case_name, (
        cda_scales, gradients, include_j2, truth_drag, retrieval_drag,
        lift_coefficient, truth_force,
    ) in specs.items():
        base = build_super_soaker_case(
            args.profile,
            cda_scales=cda_scales,
            apply_spatiotemporal_gradients=gradients,
            n_spheres=args.n_spheres,
            forward_timestep_s=args.forward_timestep_s,
            truth_drag_model=truth_drag,
            truth_lift_coefficient=lift_coefficient,
            truth_force_model=truth_force,
            vertical_wind_m_s=args.truth_profile_vertical_wind_m_s,
        )
        for seed in seeds:
            navigation = apply_navigation_model(
                base,
                uncertainty_m=args.position_uncertainty_m,
                seed=seed,
                savgol_window=11,
                tracking_mode="differential",
                relative_uncertainty_m=args.relative_position_uncertainty_m,
                averaging_window_points=11,
                differentiation_method="adaptive_savgol",
            )
            direct_velocity = inject_direct_velocity(
                navigation,
                seed,
                velocity_sigma_m_s=args.velocity_uncertainty_m_s,
            )
            measured = inject_specific_force(
                direct_velocity,
                seed,
                n_triads=args.n_triads,
                calibrated_bias_sigma_ug=args.calibrated_bias_sigma_ug,
            )
            scored, summary = run_retrieval(
                case_name,
                seed,
                measured,
                altitudes,
                "acceleration",
                include_j2,
                retrieval_drag,
                True,
                args.bias_prior_sigma_ug,
                {
                    "measurement_path": "gnss_velocity_plus_distributed_accelerometers",
                    "n_triads": args.n_triads,
                    "velocity_sigma_m_s": args.velocity_uncertainty_m_s,
                    "relative_position_sigma_m": args.relative_position_uncertainty_m,
                    "calibrated_bias_sigma_ug": args.calibrated_bias_sigma_ug,
                    "vertical_wind_mode": args.vertical_wind_mode,
                    "vertical_wind_cutoff_km": args.vertical_wind_cutoff_km,
                },
                vertical_wind_mode=args.vertical_wind_mode,
                vertical_wind_cutoff_km=args.vertical_wind_cutoff_km,
            )
            details.append(scored)
            summaries.append(summary)

            if case_name == "nominal" and not args.skip_pathway_controls:
                controls = (
                    (
                        "nominal_accelerometer_nav_velocity_control",
                        inject_specific_force(
                            navigation, seed, n_triads=args.n_triads,
                            calibrated_bias_sigma_ug=args.calibrated_bias_sigma_ug,
                        ),
                        "acceleration", True,
                        "navigation_velocity_plus_distributed_accelerometers",
                    ),
                    (
                        "nominal_hybrid_control", measured, "hybrid", True,
                        "integrated_position_plus_gnss_velocity_plus_accelerometers",
                    ),
                )
                requested_controls = "none" if args.skip_pathway_controls else args.pathway_controls
                if requested_controls != "both":
                    wanted = {
                        "navigation": {"nominal_accelerometer_nav_velocity_control"},
                        "hybrid": {"nominal_hybrid_control"},
                        "none": set(),
                    }[requested_controls]
                    controls = tuple(item for item in controls if item[0] in wanted)
                for control_name, control_spheres, observable, estimate_bias, path in controls:
                    control_scored, control_summary = run_retrieval(
                        control_name, seed, control_spheres, altitudes, observable,
                        True, "all_regime", estimate_bias,
                        args.bias_prior_sigma_ug,
                        {
                            "measurement_path": path,
                            "n_triads": args.n_triads,
                            "velocity_sigma_m_s": args.velocity_uncertainty_m_s,
                            "relative_position_sigma_m": args.relative_position_uncertainty_m,
                            "calibrated_bias_sigma_ug": args.calibrated_bias_sigma_ug,
                            "vertical_wind_mode": args.vertical_wind_mode,
                            "vertical_wind_cutoff_km": args.vertical_wind_cutoff_km,
                        },
                        vertical_wind_mode=args.vertical_wind_mode,
                        vertical_wind_cutoff_km=args.vertical_wind_cutoff_km,
                    )
                    details.append(control_scored)
                    summaries.append(control_summary)

    details_frame = pd.concat(details, ignore_index=True)
    summaries_frame = pd.DataFrame(summaries)
    details_frame.to_csv(
        args.output_dir / "retrieval_metrics_by_altitude.csv", index=False
    )
    summaries_frame.to_csv(
        args.output_dir / "retrieval_metrics_by_run.csv", index=False
    )
    aggregate = summaries_frame.groupby("case", as_index=False).agg(
        n_runs=("seed", "count"),
        horizontal_wind_mean_error_m_s=("horizontal_wind_mean_error_m_s", "median"),
        density_median_abs_error_pct=("density_median_abs_error_pct", "median"),
        vertical_wind_rmse_m_s=("vertical_wind_rmse_m_s", "median"),
        scientific_valid_fraction=("scientific_valid_fraction", "mean"),
        horizontal_wind_posterior_sigma_m_s=(
            "horizontal_wind_posterior_sigma_m_s_median", "median"
        ),
        density_posterior_relative_sigma_pct=(
            "density_posterior_relative_sigma_pct_median", "median"
        ),
        accelerometer_reported_sigma_to_drag_median=(
            "accelerometer_reported_sigma_to_drag_median", "median"
        ),
        accelerometer_realized_error_to_drag_median=(
            "accelerometer_realized_error_to_drag_median", "median"
        ),
    )
    aggregate.to_csv(args.output_dir / "metrics_by_case.csv", index=False)
    metadata = {
        "checkpoint": CHECKPOINT_TAG,
        "profile": str(args.profile.resolve()),
        "tma_profile_top_km": float(
            build_winds_dictionary_from_tma_vel(args.profile)["df"]["ALT"].max()
        ),
        "profile_transition_note": (
            "OSSE truth blends from the measured TMA wind profile to the "
            "atmospheric-model backend across the configured 30-km boundary band"
        ),
        "truth_profile_vertical_wind_m_s": args.truth_profile_vertical_wind_m_s,
        "vertical_wind_mode": args.vertical_wind_mode,
        "vertical_wind_cutoff_km": args.vertical_wind_cutoff_km,
        "vertical_wind_scoring_policy": (
            "Vertical-wind error and posterior metrics include only freely retrieved "
            "rows below the cutoff; fixed-zero rows are not claimed as retrievals."
        ),
        "science_targets_at_or_above_cutoff": [
            "neutral_density", "eastward_wind", "northward_wind"
        ],
        "seeds": seeds,
        "altitudes_km": altitudes.tolist(),
        "cases": list(specs),
        "n_spheres": args.n_spheres,
        "n_triads_per_sphere": args.n_triads,
        "packaged_triad_mass_g_assumption": 50.0,
        "instrument_mass_per_sphere_g": 50.0 * args.n_triads,
        "position_uncertainty_m_per_axis": args.position_uncertainty_m,
        "relative_position_uncertainty_m_per_axis": args.relative_position_uncertainty_m,
        "velocity_uncertainty_m_s_per_axis": args.velocity_uncertainty_m_s,
        "accelerometer_noise_density_ug_sqrt_hz": 0.3,
        "calibrated_bias_sigma_ug": args.calibrated_bias_sigma_ug,
        "bias_prior_sigma_ug": args.bias_prior_sigma_ug,
        "accelerometer_sensor_model": "distributed_body_frame_antipodal_array",
        "default_measurement_path": "gnss_velocity_plus_distributed_accelerometers",
        "pathway_controls_included": not args.skip_pathway_controls,
        "elapsed_seconds": perf_counter() - started,
    }
    (args.output_dir / "validation_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
