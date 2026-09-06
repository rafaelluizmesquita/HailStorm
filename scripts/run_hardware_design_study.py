#!/usr/bin/env python3
"""Hardware-constrained A/m, GNSS, and accelerometer design trade study.

The experiment keeps truth generation and retrieval measurements separate.
Direct specific force is synthesized from the forward-model drag and buoyancy,
then corrupted by documented sensor noise plus explicitly labeled engineering
assumptions for residual bias, drift, scale factor, and attitude registration.
The inversion sees only the corrupted measurement and reconstructed GNSS state.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_second_review_validation import (
    DEFAULT_PROFILE,
    apply_navigation_model,
    build_super_soaker_case,
    retrieve_and_score,
)
from src.batch_inversion import (
    build_adaptive_altitude_knots,
    retrieve_profile,
    target_vertical_resolution_km,
)
from src.sensor_models import simulate_body_frame_accelerometer_array


G0 = 9.80665
DEFAULT_OUTPUT = REPO_ROOT / "outputs/hardware_design_study_v4"

# The nominal configuration exactly retains the submitted 1-m-diameter design.
NOMINAL_DESIGNS = [
    {"name": "N1", "radius_m": 0.5, "mass_kg": 1.0},
    {"name": "N2", "radius_m": 0.5, "mass_kg": 2.0},
    {"name": "N3", "radius_m": 0.5, "mass_kg": 4.0 / 3.0},
    {"name": "N4", "radius_m": 0.5, "mass_kg": 1.6},
]

# Conservative deployable envelope: the user-specified minimum diameter is
# 1.0 m, the upper diameter is 1.4 m, and total masses remain 1--2 kg.
CONSERVATIVE_DESIGNS = [
    {"name": "C1", "radius_m": 0.50, "mass_kg": 2.0},
    {"name": "C2", "radius_m": 0.56, "mass_kg": 1.75},
    {"name": "C3", "radius_m": 0.63, "mass_kg": 1.40},
    {"name": "C4", "radius_m": 0.70, "mass_kg": 1.0},
]

# Stretch but stated-feasible envelope: 1.0--2.0 m diameter, still 1--2 kg.
STRETCH_DESIGNS = [
    {"name": "S1", "radius_m": 0.50, "mass_kg": 2.0},
    {"name": "S2", "radius_m": 0.625, "mass_kg": 1.75},
    {"name": "S3", "radius_m": 0.80, "mass_kg": 1.40},
    {"name": "S4", "radius_m": 1.00, "mass_kg": 1.0},
]


def parser():
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    out.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    out.add_argument("--seeds", default="20260904,20260905,20260906")
    out.add_argument("--alt-min", type=float, default=100.0)
    out.add_argument("--alt-max", type=float, default=200.0)
    out.add_argument("--alt-step", type=float, default=2.5)
    out.add_argument("--forward-timestep-s", type=float, default=0.1)
    out.add_argument("--quick", action="store_true")
    out.add_argument("--include-trajectory-hybrid", action="store_true")
    return out


def design_frame(label, designs):
    rows = []
    for design in designs:
        radius = float(design["radius_m"])
        mass = float(design["mass_kg"])
        rows.append({
            "design_family": label,
            "sphere": design["name"],
            "diameter_m": 2.0 * radius,
            "mass_kg": mass,
            "area_m2": np.pi * radius ** 2,
            "area_to_mass_m2_kg": np.pi * radius ** 2 / mass,
        })
    result = pd.DataFrame(rows)
    result["am_spread_factor"] = (
        result.area_to_mass_m2_kg.max() / result.area_to_mass_m2_kg.min()
    )
    return result


def ecef_to_enu_matrix(latitude_deg, longitude_deg):
    lat = np.deg2rad(float(latitude_deg))
    lon = np.deg2rad(float(longitude_deg))
    slat, clat = np.sin(lat), np.cos(lat)
    slon, clon = np.sin(lon), np.cos(lon)
    return np.array([
        [-slon, clon, 0.0],
        [-slat * clon, -slat * slon, clat],
        [clat * clon, clat * slon, slat],
    ])


def ar1_unit_noise(n, phi, rng):
    innovations = rng.normal(size=(n, 3))
    values = np.zeros_like(innovations)
    values[0] = innovations[0]
    scale = np.sqrt(max(1.0 - float(phi) ** 2, np.finfo(float).eps))
    for i in range(1, n):
        values[i] = float(phi) * values[i - 1] + scale * innovations[i]
    return values


def inject_specific_force(
    spheres,
    seed,
    n_triads=6,
    noise_density_ug_sqrt_hz=0.3,
    calibrated_bias_sigma_ug=20.0,
    unmodeled_drift_sigma_ug=0.1,
    drift_correlation_s=20.0,
    scale_factor_sigma_ppm=500.0,
    attitude_sigma_deg=0.05,
    sensor_model="body_frame_array",
    installation_radius_m=0.2,
    spin_rate_hz=0.2,
    angular_acceleration_rad_s2=0.002,
    package_bias_sigma_ug=5.0,
):
    """Attach an attitude-registered, window-estimated specific-force channel.

    ``body_frame_array`` is the default and includes sphere rotation,
    distributed package locations, antipodal cancellation, package-specific
    errors, and attitude registration.  ``legacy_enu`` preserves the earlier
    center-of-mass ENU perturbation model for exact comparisons.
    """
    spheres = copy.deepcopy(spheres)
    n_triads = int(n_triads)
    for sphere_i, sphere in enumerate(spheres):
        frame = sphere.result
        rng = np.random.default_rng(int(seed) + 10000 + 97 * sphere_i)
        truth = (
            frame[["accel_dragE", "accel_dragN", "accel_dragU"]].to_numpy(float)
            + frame[["accel_buoyancyE", "accel_buoyancyN", "accel_buoyancyU"]].to_numpy(float)
        )
        vertical_speed = np.maximum(np.abs(frame["velU"].to_numpy(float)), 1.0)
        resolution_km = target_vertical_resolution_km(
            frame["h_km"].to_numpy(float)
        )
        window_s = np.maximum(1.0, 1000.0 * resolution_km / vertical_speed)
        noise_density = float(noise_density_ug_sqrt_hz) * 1.0e-6 * G0
        per_triad_white_sigma = noise_density / np.sqrt(2.0 * window_s)
        white_sigma = per_triad_white_sigma / np.sqrt(n_triads)

        # Static residual bias is generated in ECEF so the batch estimator can
        # identify it without using OSSE truth. Independent triads average down.
        bias_ecef = (
            rng.normal(size=3) * float(calibrated_bias_sigma_ug)
            * 1.0e-6 * G0 / np.sqrt(n_triads)
        )
        dt = float(np.nanmedian(np.diff(frame["t_elapsed"].to_numpy(float))))
        phi = np.exp(-dt / max(float(drift_correlation_s), dt))
        drift_ecef = ar1_unit_noise(len(frame), phi, rng)
        drift_ecef *= (
            float(unmodeled_drift_sigma_ug) * 1.0e-6 * G0 / np.sqrt(n_triads)
        )
        sensor_model_norm = str(sensor_model).strip().lower()
        if sensor_model_norm == "body_frame_array":
            measured, sensor_metadata = simulate_body_frame_accelerometer_array(
                truth,
                frame["t_elapsed"].to_numpy(float),
                rng,
                n_triads=n_triads,
                installation_radius_m=float(installation_radius_m),
                spin_rate_hz=float(spin_rate_hz),
                angular_acceleration_rad_s2=float(angular_acceleration_rad_s2),
                per_triad_bias_sigma_m_s2=(
                    float(package_bias_sigma_ug) * 1.0e-6 * G0
                ),
                per_triad_scale_sigma=float(scale_factor_sigma_ppm) * 1.0e-6,
                per_triad_misalignment_sigma_rad=np.deg2rad(
                    float(attitude_sigma_deg)
                ),
                effective_white_sigma_m_s2=per_triad_white_sigma,
                attitude_registration_sigma_rad=np.deg2rad(
                    float(attitude_sigma_deg)
                ),
            )
        elif sensor_model_norm == "legacy_enu":
            scale_error = rng.normal(
                scale=float(scale_factor_sigma_ppm) * 1.0e-6 / np.sqrt(n_triads),
                size=3,
            )
            attitude_error = rng.normal(
                scale=np.deg2rad(float(attitude_sigma_deg)), size=3
            )
            measured = truth * (1.0 + scale_error[None, :])
            measured += np.cross(
                np.broadcast_to(attitude_error, measured.shape), measured
            )
            measured += rng.normal(size=measured.shape) * white_sigma[:, None]
            sensor_metadata = {
                "sensor_model": "legacy_center_of_mass_enu",
                "rotational_acceleration_rms_m_s2": np.zeros(len(frame)),
            }
        else:
            raise ValueError("sensor_model must be 'body_frame_array' or 'legacy_enu'")
        for row_i, row in enumerate(frame.itertuples(index=False)):
            transform = ecef_to_enu_matrix(row.gdlat, row.glon)
            measured[row_i] += transform @ (bias_ecef + drift_ecef[row_i])
        frame[["specific_force_E", "specific_force_N", "specific_force_U"]] = measured
        combined_sigma = np.sqrt(
            white_sigma ** 2
            + (float(unmodeled_drift_sigma_ug) * 1.0e-6 * G0 / np.sqrt(n_triads)) ** 2
            + (float(package_bias_sigma_ug) * 1.0e-6 * G0 / np.sqrt(n_triads)) ** 2
            + (np.deg2rad(float(attitude_sigma_deg))
               * np.linalg.norm(truth, axis=1)) ** 2
            + (float(scale_factor_sigma_ppm) * 1.0e-6 / np.sqrt(n_triads)
               * np.linalg.norm(truth, axis=1)) ** 2
            + (
                sensor_metadata["rotational_acceleration_rms_m_s2"]
                * np.sqrt(
                    (float(scale_factor_sigma_ppm) * 1.0e-6) ** 2
                    + np.deg2rad(float(attitude_sigma_deg)) ** 2
                ) / np.sqrt(n_triads)
            ) ** 2
        )
        frame["specific_force_sigma_m_s2"] = combined_sigma
        frame["specific_force_window_s"] = window_s
        frame["specific_force_n_triads"] = n_triads
        frame["specific_force_sensor_model"] = sensor_metadata["sensor_model"]
        frame["specific_force_rotational_accel_rms_m_s2"] = sensor_metadata[
            "rotational_acceleration_rms_m_s2"
        ]
        frame["specific_force_installation_radius_m"] = float(
            installation_radius_m
        )
        frame["specific_force_spin_rate_hz"] = float(spin_rate_hz)
        sphere._specific_force_truth_bias_ecef = bias_ecef
    return spheres


def inject_direct_velocity(spheres, seed, velocity_sigma_m_s=0.02,
                           correlation_s=1.0):
    """Replace position-differenced velocity with a parameterized GNSS/INS channel."""
    spheres = copy.deepcopy(spheres)
    for sphere_i, sphere in enumerate(spheres):
        frame = sphere.result
        if sphere.result_old is None:
            raise KeyError("navigation model did not preserve the pre-noise trajectory")
        truth_frame = sphere.result_old
        rng = np.random.default_rng(int(seed) + 30000 + sphere_i)
        dt = float(np.nanmedian(np.diff(frame["t_elapsed"].to_numpy(float))))
        phi = np.exp(-dt / max(float(correlation_s), dt))
        noise = ar1_unit_noise(len(frame), phi, rng) * float(velocity_sigma_m_s)
        observed_time = frame["t_elapsed"].to_numpy(float)
        truth_time = truth_frame["t_elapsed"].to_numpy(float)
        truth = np.column_stack([
            np.interp(observed_time, truth_time, truth_frame[name].to_numpy(float))
            for name in ("velE", "velN", "velU")
        ])
        frame[["velE", "velN", "velU"]] = truth + noise
        frame["direct_velocity_sigma_m_s"] = float(velocity_sigma_m_s)
    return spheres


def score_retrieval(
    spheres,
    altitudes,
    observable,
    tracking_mode,
    estimate_bias,
    accel_bias_prior_ug=50.0,
    include_j2_correction=True,
    retrieval_drag_model="all_regime",
    fixed_vertical_wind_m_s=None,
    estimate_cda_scale=None,
    retrieval_mode="batch",
    rho_bounds=(1.0e-14, 1.0e-3),
):
    result = retrieve_profile(
        spheres,
        altitudes_km=altitudes,
        retrieval_mode=retrieval_mode,
        tracking_mode=tracking_mode,
        variable_mode="joint",
        batch_observable=observable,
        drag_model=retrieval_drag_model,
        include_j2_correction=bool(include_j2_correction),
        fixed_vertical_wind_m_s=fixed_vertical_wind_m_s,
        estimate_cda_scale=estimate_cda_scale,
        retain_common_mode=False,
        estimate_accelerometer_bias=bool(estimate_bias),
        accelerometer_bias_prior_sigma_m_s2=(
            float(accel_bias_prior_ug) * 1.0e-6 * G0
        ),
        accelerometer_bias_bound_m_s2=5.0e-3,
        rho_bounds=rho_bounds,
        vertical_wind_bounds=(-100.0, 100.0),
        max_nfev=300,
        robust_loss="linear",
        optimizer_ftol=1.0e-6,
        optimizer_xtol=1.0e-6,
        optimizer_gtol=1.0e-6,
    )
    truth_rows = []
    for altitude in result["alt_km"]:
        index = int(np.nanargmin(np.abs(
            spheres[0].result["h_km"].to_numpy(float) - altitude
        )))
        row = spheres[0].result.iloc[index]
        truth_rows.append({
            "truth_rho": float(row["rho"]),
            "truth_wE": float(row["Uwind"]),
            "truth_wN": float(row["Vwind"]),
            "truth_wU": float(row["Wwind"]),
        })
    scored = pd.concat([result.reset_index(drop=True), pd.DataFrame(truth_rows)], axis=1)
    scored["density_abs_error_pct"] = 100.0 * np.abs(
        scored.retrieved_rho - scored.truth_rho
    ) / scored.truth_rho
    scored["horizontal_wind_vector_error_m_s"] = np.hypot(
        scored.retrieved_wE - scored.truth_wE,
        scored.retrieved_wN - scored.truth_wN,
    )
    scored["vertical_wind_abs_error_m_s"] = np.abs(
        scored.retrieved_wU - scored.truth_wU
    )
    scored["truth_drag_model"] = str(
        spheres[0].initparms.get("drag_model", "not_recorded")
    )
    scored["shared_drag_model_control"] = (
        scored["truth_drag_model"] == scored["drag_model"]
    )
    scored["truth_force_model"] = str(
        spheres[0].initparms.get("force_model", "not_recorded")
    )
    scored["shared_force_implementation_control"] = (
        scored["truth_force_model"] == "standard"
    )
    return scored


def summarize(case, seed, design_label, scored, metadata):
    horizontal = scored.horizontal_wind_vector_error_m_s.to_numpy(float)
    density = scored.density_abs_error_pct.to_numpy(float)
    bands = {}
    for low, high in ((100, 150), (150, 200), (200, 250), (250, 300)):
        select = (scored.alt_km >= low) & (
            scored.alt_km <= high if high == 300 else scored.alt_km < high
        )
        bands[f"horizontal_mean_{low}_{high}_m_s"] = (
            float(np.mean(horizontal[select])) if np.any(select) else np.nan
        )
        bands[f"density_median_{low}_{high}_pct"] = (
            float(np.median(density[select])) if np.any(select) else np.nan
        )
    return {
        "case": case,
        "seed": int(seed),
        "design_family": design_label,
        "horizontal_wind_mean_error_m_s": float(np.mean(horizontal)),
        "horizontal_wind_median_error_m_s": float(np.median(horizontal)),
        "horizontal_wind_p95_error_m_s": float(np.percentile(horizontal, 95)),
        "density_median_abs_error_pct": float(np.median(density)),
        "density_p95_abs_error_pct": float(np.percentile(density, 95)),
        "vertical_wind_rmse_m_s": float(np.sqrt(np.mean(
            scored.vertical_wind_abs_error_m_s.to_numpy(float) ** 2
        ))),
        "optimizer_success_fraction": float(scored.optimizer_success.mean()),
        "scientific_valid_fraction": float(
            scored.scientific_validity_flag.astype(bool).mean()
        ),
        "density_posterior_relative_sigma_pct_median": float(np.nanmedian(
            scored.retrieved_rho_relative_sigma_pct
        )),
        "horizontal_wind_posterior_sigma_m_s_median": float(np.nanmedian(
            np.hypot(
                scored.retrieved_wE_sigma_m_s,
                scored.retrieved_wN_sigma_m_s,
            )
        )),
        "vertical_wind_posterior_sigma_m_s_median": float(np.nanmedian(
            scored.retrieved_wU_sigma_m_s
        )),
        "jacobian_full_rank": bool(scored.jacobian_full_rank.all()),
        "jacobian_condition_number": float(np.nanmedian(
            scored.jacobian_condition_number
        )),
        "prior_dominated_state_fraction": float(np.nanmedian(
            scored.prior_dominated_state_fraction
        )),
        "truth_drag_model": str(
            scored.get("truth_drag_model", pd.Series(["independent_truth"])).iloc[0]
        ),
        "retrieval_drag_model": str(scored.drag_model.iloc[0]),
        "truth_force_model": str(scored.truth_force_model.iloc[0]),
        "shared_drag_model_control": bool(
            scored.shared_drag_model_control.iloc[0]
        ),
        "shared_force_implementation_control": bool(
            scored.shared_force_implementation_control.iloc[0]
        ),
        **bands,
        **metadata,
    }


def plot_results(summary, details, sensor_sweep, output_dir):
    order = [
        name for name in (
            "current_baseline", "gnss_1mm_only", "gnss_0p1mm_only",
            "am_conservative_only", "am_stretch_only",
            "accelerometer_6_only", "accelerometer_6_calibrated",
            "legacy_center_of_mass_sensor_control",
            "full_shared_physics_accel_control",
            "direct_velocity_plus_accel",
            "am_plus_calibrated_accelerometer", "all_conservative",
            "all_stretch",
        ) if name in set(summary.case)
    ]
    grouped = summary.groupby("case", sort=False).agg(
        horizontal=("horizontal_wind_mean_error_m_s", "mean"),
        horizontal_std=("horizontal_wind_mean_error_m_s", "std"),
        density=("density_median_abs_error_pct", "mean"),
        density_std=("density_median_abs_error_pct", "std"),
    ).reindex(order)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(grouped))
    axes[0].bar(x, grouped.horizontal, yerr=grouped.horizontal_std.fillna(0))
    axes[0].set_ylabel("Mean horizontal-wind error [m/s]")
    axes[1].bar(x, grouped.density, yerr=grouped.density_std.fillna(0), color="#D55E00")
    axes[1].set_ylabel("Median density error [%]")
    for axis in axes:
        axis.set_yscale("log")
        axis.set_xticks(x, grouped.index, rotation=55, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Hardware option comparison (V4 independent truth)")
    fig.tight_layout()
    fig.savefig(output_dir / "Hardware_Option_Comparison_V4.png", dpi=220)
    fig.savefig(output_dir / "Hardware_Option_Comparison_V4.pdf")
    plt.close(fig)

    selected = [
        name for name in (
            "current_baseline", "gnss_0p1mm_only", "accelerometer_6_only",
            "accelerometer_6_calibrated", "direct_velocity_plus_accel",
            "legacy_center_of_mass_sensor_control",
            "full_shared_physics_accel_control",
            "all_conservative",
        ) if name in set(details.case)
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for name in selected:
        mean = details[details.case == name].groupby("alt_km").mean(numeric_only=True)
        axes[0].plot(mean.index, mean.horizontal_wind_vector_error_m_s, label=name)
        axes[1].plot(mean.index, mean.density_abs_error_pct, label=name)
    axes[0].set_ylabel("Horizontal-wind error [m/s]")
    axes[1].set_ylabel("Density error [%]")
    for axis in axes:
        axis.set_xlabel("Altitude [km]")
        axis.set_yscale("log")
        axis.grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Retrieval error versus altitude (V4 independent truth)")
    fig.tight_layout()
    fig.savefig(output_dir / "Altitude_Performance_V4.png", dpi=220)
    fig.savefig(output_dir / "Altitude_Performance_V4.pdf")
    plt.close(fig)

    if not sensor_sweep.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        group = sensor_sweep.groupby("n_triads").agg(
            horizontal=("horizontal_wind_mean_error_m_s", "mean"),
            horizontal_std=("horizontal_wind_mean_error_m_s", "std"),
            density=("density_median_abs_error_pct", "mean"),
            density_std=("density_median_abs_error_pct", "std"),
        )
        axes[0].errorbar(group.index, group.horizontal,
                         yerr=group.horizontal_std, marker="o", capsize=3)
        axes[1].errorbar(group.index, group.density,
                         yerr=group.density_std, marker="o", capsize=3,
                         color="#D55E00")
        axes[0].set_ylabel("Mean horizontal-wind error [m/s]")
        axes[1].set_ylabel("Median density error [%]")
        for axis in axes:
            axis.set_xlabel("Three-axis accelerometer packages per sphere")
            axis.grid(alpha=0.25)
        fig.suptitle("Accelerometer-array marginal value (V4 independent truth)")
        fig.tight_layout()
        fig.savefig(output_dir / "Accelerometer_Array_Scaling_V4.png", dpi=220)
        fig.savefig(output_dir / "Accelerometer_Array_Scaling_V4.pdf")
        plt.close(fig)


def main(argv=None):
    args = parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if args.quick:
        seeds = seeds[:1]
        args.alt_step = max(args.alt_step, 10.0)
    dense_altitudes = np.arange(
        args.alt_max, args.alt_min - 0.5 * args.alt_step, -args.alt_step
    )
    altitudes = build_adaptive_altitude_knots(dense_altitudes)[::-1]
    design_sets = {
        "nominal": NOMINAL_DESIGNS,
        "conservative": CONSERVATIVE_DESIGNS,
        "stretch": STRETCH_DESIGNS,
    }
    designs = pd.concat([
        design_frame(name, value) for name, value in design_sets.items()
    ], ignore_index=True)
    designs.to_csv(args.output_dir / "sphere_designs.csv", index=False)

    started = perf_counter()
    bases = {
        name: build_super_soaker_case(
            args.profile,
            sphere_designs=value,
            forward_timestep_s=args.forward_timestep_s,
        )
        for name, value in design_sets.items()
    }
    shared_physics_nominal_base = build_super_soaker_case(
        args.profile,
        sphere_designs=NOMINAL_DESIGNS,
        forward_timestep_s=args.forward_timestep_s,
        truth_drag_model="all_regime",
        truth_force_model="standard",
    )
    summaries, details, sensor_rows = [], [], []

    def run(case, seed, design_label, spheres, observable, tracking,
            estimate_bias, accel_bias_prior_ug=50.0, **metadata):
        scored = score_retrieval(
            spheres, altitudes, observable, tracking, estimate_bias,
            accel_bias_prior_ug=accel_bias_prior_ug,
        )
        scored["case"] = case
        scored["seed"] = seed
        scored["design_family"] = design_label
        details.append(scored)
        row = summarize(case, seed, design_label, scored, metadata)
        summaries.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
        return row

    for seed in seeds:
        observed = {}
        for label, base in bases.items():
            observed[(label, "20mm")] = apply_navigation_model(
                base, uncertainty_m=0.2, seed=seed, savgol_window=11,
                tracking_mode="differential", relative_uncertainty_m=0.02,
                averaging_window_points=11,
                differentiation_method="adaptive_savgol",
            )
        observed[("nominal", "1mm")] = apply_navigation_model(
            bases["nominal"], uncertainty_m=0.2, seed=seed, savgol_window=11,
            tracking_mode="differential", relative_uncertainty_m=0.001,
            averaging_window_points=11, differentiation_method="adaptive_savgol",
        )
        observed[("nominal", "0.1mm")] = apply_navigation_model(
            bases["nominal"], uncertainty_m=0.2, seed=seed, savgol_window=11,
            tracking_mode="differential", relative_uncertainty_m=0.0001,
            averaging_window_points=11, differentiation_method="adaptive_savgol",
        )
        shared_physics_observed = apply_navigation_model(
            shared_physics_nominal_base, uncertainty_m=0.2, seed=seed,
            savgol_window=11, tracking_mode="differential",
            relative_uncertainty_m=0.02, averaging_window_points=11,
            differentiation_method="adaptive_savgol",
        )

        run("current_baseline", seed, "nominal", observed[("nominal", "20mm")],
            "integrated_position", "differential", False,
            relative_gnss_mm=20.0, n_triads=0)
        run("gnss_1mm_only", seed, "nominal", observed[("nominal", "1mm")],
            "integrated_position", "differential", False,
            relative_gnss_mm=1.0, n_triads=0)
        run("gnss_0p1mm_only", seed, "nominal", observed[("nominal", "0.1mm")],
            "integrated_position", "differential", False,
            relative_gnss_mm=0.1, n_triads=0)
        run("am_conservative_only", seed, "conservative",
            observed[("conservative", "20mm")], "integrated_position",
            "differential", False, relative_gnss_mm=20.0, n_triads=0)
        run("am_stretch_only", seed, "stretch", observed[("stretch", "20mm")],
            "integrated_position", "differential", False,
            relative_gnss_mm=20.0, n_triads=0)

        nominal_accel6 = inject_specific_force(
            observed[("nominal", "20mm")], seed, n_triads=6
        )
        conservative_accel6 = inject_specific_force(
            observed[("conservative", "20mm")], seed, n_triads=6
        )
        stretch_accel6 = inject_specific_force(
            observed[("stretch", "20mm")], seed, n_triads=6
        )
        nominal_calibrated_accel6 = inject_specific_force(
            observed[("nominal", "20mm")], seed, n_triads=6,
            calibrated_bias_sigma_ug=0.2,
        )
        conservative_calibrated_accel6 = inject_specific_force(
            observed[("conservative", "20mm")], seed, n_triads=6,
            calibrated_bias_sigma_ug=0.2,
        )
        nominal_velocity_accel6 = inject_specific_force(
            inject_direct_velocity(observed[("nominal", "20mm")], seed),
            seed, n_triads=6, calibrated_bias_sigma_ug=0.2,
        )
        nominal_velocity_accel6_legacy_sensor = inject_specific_force(
            inject_direct_velocity(observed[("nominal", "20mm")], seed),
            seed, n_triads=6, calibrated_bias_sigma_ug=0.2,
            sensor_model="legacy_enu",
        )
        shared_physics_velocity_accel6 = inject_specific_force(
            inject_direct_velocity(shared_physics_observed, seed),
            seed, n_triads=6, calibrated_bias_sigma_ug=0.2,
        )
        conservative_velocity_accel6 = inject_specific_force(
            inject_direct_velocity(observed[("conservative", "20mm")], seed),
            seed, n_triads=6, calibrated_bias_sigma_ug=0.2,
        )
        stretch_velocity_accel6 = inject_specific_force(
            inject_direct_velocity(observed[("stretch", "20mm")], seed),
            seed, n_triads=6, calibrated_bias_sigma_ug=0.2,
        )
        run("accelerometer_6_only", seed, "nominal", nominal_accel6,
            "acceleration", "differential", True,
            relative_gnss_mm=20.0, n_triads=6)
        run("accelerometer_6_calibrated", seed, "nominal",
            nominal_calibrated_accel6, "acceleration", "differential", True,
            accel_bias_prior_ug=0.05, relative_gnss_mm=20.0, n_triads=6,
            calibrated_bias_sigma_ug=0.2)
        if args.include_trajectory_hybrid:
            run("hybrid_nominal", seed, "nominal", nominal_accel6,
                "hybrid", "differential", True,
                relative_gnss_mm=20.0, n_triads=6)
        run("direct_velocity_plus_accel", seed, "nominal",
            nominal_velocity_accel6, "acceleration", "differential", True,
            accel_bias_prior_ug=0.05, relative_gnss_mm=20.0,
            velocity_sigma_m_s=0.02, n_triads=6,
            calibrated_bias_sigma_ug=0.2)
        run("legacy_center_of_mass_sensor_control", seed, "nominal",
            nominal_velocity_accel6_legacy_sensor, "acceleration",
            "differential", True, accel_bias_prior_ug=0.05,
            relative_gnss_mm=20.0, velocity_sigma_m_s=0.02, n_triads=6,
            calibrated_bias_sigma_ug=0.2,
            sensor_model="legacy_center_of_mass_enu")
        run("full_shared_physics_accel_control", seed, "nominal",
            shared_physics_velocity_accel6, "acceleration", "differential",
            True, accel_bias_prior_ug=0.05, relative_gnss_mm=20.0,
            velocity_sigma_m_s=0.02, n_triads=6,
            calibrated_bias_sigma_ug=0.2,
            sensor_model="distributed_body_frame_antipodal_array")
        run("am_plus_accelerometer", seed, "conservative", conservative_accel6,
            "acceleration", "differential", True,
            relative_gnss_mm=20.0, n_triads=6)
        run("am_plus_calibrated_accelerometer", seed, "conservative",
            conservative_calibrated_accel6, "acceleration", "differential", True,
            accel_bias_prior_ug=0.05, relative_gnss_mm=20.0, n_triads=6,
            calibrated_bias_sigma_ug=0.2)
        run("all_conservative", seed, "conservative",
            conservative_velocity_accel6, "acceleration", "differential", True,
            accel_bias_prior_ug=0.05, relative_gnss_mm=20.0,
            velocity_sigma_m_s=0.02, n_triads=6,
            calibrated_bias_sigma_ug=0.2)
        run("all_stretch", seed, "stretch", stretch_velocity_accel6,
            "acceleration", "differential", True,
            accel_bias_prior_ug=0.05, relative_gnss_mm=20.0,
            velocity_sigma_m_s=0.02, n_triads=6,
            calibrated_bias_sigma_ug=0.2)

        for n_triads in (1, 2, 4, 6, 8):
            accel = inject_specific_force(
                inject_direct_velocity(
                    observed[("conservative", "20mm")], seed
                ), seed,
                n_triads=n_triads, calibrated_bias_sigma_ug=0.2,
            )
            row = run(
                f"sensor_count_{n_triads}", seed, "conservative", accel,
                "acceleration", "differential", True,
                accel_bias_prior_ug=0.05,
                relative_gnss_mm=20.0, velocity_sigma_m_s=0.02,
                n_triads=n_triads, calibrated_bias_sigma_ug=0.2,
            )
            sensor_rows.append(row)

    summary_df = pd.DataFrame(summaries)
    detail_df = pd.concat(details, ignore_index=True)
    sensor_df = pd.DataFrame(sensor_rows)
    summary_df.to_csv(args.output_dir / "comparison_by_case_and_seed.csv", index=False)
    detail_df.to_csv(args.output_dir / "metrics_by_altitude.csv", index=False)
    sensor_df.to_csv(args.output_dir / "accelerometer_count_sweep.csv", index=False)
    aggregate = summary_df.groupby("case", sort=False).agg(
        horizontal_wind_mean_error_m_s=("horizontal_wind_mean_error_m_s", "mean"),
        horizontal_wind_seed_std_m_s=("horizontal_wind_mean_error_m_s", "std"),
        density_median_abs_error_pct=("density_median_abs_error_pct", "mean"),
        density_seed_std_pct=("density_median_abs_error_pct", "std"),
        horizontal_wind_p95_error_m_s=("horizontal_wind_p95_error_m_s", "mean"),
        density_p95_abs_error_pct=("density_p95_abs_error_pct", "mean"),
        scientific_valid_fraction=("scientific_valid_fraction", "mean"),
        density_posterior_relative_sigma_pct=(
            "density_posterior_relative_sigma_pct_median", "mean"
        ),
        horizontal_wind_posterior_sigma_m_s=(
            "horizontal_wind_posterior_sigma_m_s_median", "mean"
        ),
        vertical_wind_posterior_sigma_m_s=(
            "vertical_wind_posterior_sigma_m_s_median", "mean"
        ),
    ).reset_index()
    baseline_h = float(aggregate.loc[
        aggregate.case == "current_baseline", "horizontal_wind_mean_error_m_s"
    ].iloc[0])
    baseline_rho = float(aggregate.loc[
        aggregate.case == "current_baseline", "density_median_abs_error_pct"
    ].iloc[0])
    aggregate["horizontal_improvement_vs_baseline_pct"] = (
        100.0 * (baseline_h - aggregate.horizontal_wind_mean_error_m_s) / baseline_h
    )
    aggregate["density_improvement_vs_baseline_pct"] = (
        100.0 * (baseline_rho - aggregate.density_median_abs_error_pct) / baseline_rho
    )
    aggregate.to_csv(args.output_dir / "comparison_aggregate.csv", index=False)
    plot_results(summary_df, detail_df, sensor_df, args.output_dir)

    hardware = pd.DataFrame([
        {
            "hardware_class": "VN-310E",
            "axes_per_unit": 3,
            "sensor_mass_g": 15.0,
            "noise_density_ug_sqrt_hz": 40.0,
            "bias_stability_ug": 10.0,
            "power_w": 1.6,
            "status": "current product; GNSS altitude/velocity limits exceeded by mission",
            "source": "VectorNav VN-310 product brief v12-0029-R3 (2024)",
        },
        {
            "hardware_class": "SiFlex SF1500-class bare sensor",
            "axes_per_unit": 1,
            "sensor_mass_g": 6.7,
            "noise_density_ug_sqrt_hz": 0.3,
            "bias_stability_ug": np.nan,
            "power_w": 0.14,
            "status": "performance demonstrator; legacy/discontinued and not flight-qualified",
            "source": "Colibrys SF1500S.A data sheet 30S.SF1500A.F.05.11",
        },
        {
            "hardware_class": "Honeywell Q-Flex QA-3000",
            "axes_per_unit": 1,
            "sensor_mass_g": 71.0,
            "noise_density_ug_sqrt_hz": np.nan,
            "bias_stability_ug": np.nan,
            "power_w": 0.48,
            "status": (
                "current hardware reference; <7 ug RMS over 0-10 Hz and "
                "<40 ug one-year repeatability, too heavy for a many-triad array"
            ),
            "source": "Honeywell Q-Flex QA-3000 brochure N61-2546-000-000",
        },
        {
            "hardware_class": "study packaged science triad",
            "axes_per_unit": 3,
            "sensor_mass_g": 50.0,
            "noise_density_ug_sqrt_hz": 0.3,
            "bias_stability_ug": np.nan,
            "power_w": 0.42,
            "status": "engineering allowance, not an identified flight product",
            "source": "three SF1500-class axes plus packaging allowance",
        },
    ])
    hardware.to_csv(args.output_dir / "hardware_evidence_and_assumptions.csv", index=False)
    metadata = {
        "profile": str(args.profile),
        "seeds": seeds,
        "altitudes_km": altitudes.tolist(),
        "elapsed_seconds": perf_counter() - started,
        "checkpoint": "checkpoint/before-hardware-design-study-20260904",
        "science_accelerometer_noise_source": "SF1500S.A datasheet: 0.3 ug_rms/sqrt(Hz)",
        "science_sensor_mass_source": "SF1500S.A datasheet: <6.7 g per single axis",
        "accelerometer_engineering_assumptions": {
            "packaged_triad_mass_g": 50.0,
            "loose_static_bias_sigma_ug_per_triad": 20.0,
            "calibrated_static_bias_sigma_ug_per_triad": 0.2,
            "calibrated_bias_prior_sigma_ug": 0.05,
            "unmodeled_drift_sigma_ug_per_triad": 0.1,
            "scale_factor_sigma_ppm_per_triad": 500.0,
            "attitude_registration_sigma_deg": 0.05,
            "window_estimate_is_unbiased": True,
            "default_sensor_model": "distributed body-frame antipodal array",
            "legacy_sensor_model": "center-of-mass ENU perturbation",
            "installation_radius_m": 0.2,
            "spin_rate_hz": 0.2,
            "angular_acceleration_rad_s2": 0.002,
            "per_package_bias_sigma_ug": 5.0,
        },
        "warning": (
            "SF1500-class values establish physical plausibility, not flight readiness. "
            "Thermal coefficient, popcorn noise, ADC, attitude, and qualification remain risks."
        ),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(aggregate.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
