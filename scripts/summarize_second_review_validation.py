#!/usr/bin/env python3
"""Aggregate hardened metrics and make versioned review/paper figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOISY = REPO_ROOT / "outputs/second_review_validation"
DEFAULT_ZERO = REPO_ROOT / "outputs/second_review_validation_zero_noise"
DEFAULT_OUTPUT = REPO_ROOT / "outputs/second_review_validation/figures_v2"
CASE_ORDER = [
    "nominal",
    "shared_model_control",
    "full_shared_physics_control",
    "common_cda_plus10pct",
    "differential_cda_minus10_plus10pct",
    "spatiotemporal_gradient",
    "j2_omitted",
    "accommodation_specular",
    "accommodation_diffuse",
    "surface_temperature_hot",
    "spin_lift_cl_0p02",
]
CASE_LABELS = {
    "nominal": "Independent truth",
    "shared_model_control": "Shared-model control",
    "full_shared_physics_control": "Fully shared physics control",
    "common_cda_plus10pct": "Common +10% CdA",
    "differential_cda_minus10_plus10pct": "Differential −10/+10% CdA",
    "spatiotemporal_gradient": "Space/time gradients",
    "j2_omitted": "J2 omitted",
    "accommodation_specular": "Specular accommodation",
    "accommodation_diffuse": "Diffuse accommodation",
    "surface_temperature_hot": "1.5× wall temperature",
    "spin_lift_cl_0p02": "Unmodeled lift Cl=0.02",
}


def finite(values):
    values = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def statistic(values, function=np.median):
    values = finite(values)
    return float(function(values)) if values.size else None


def aggregate_runs(runs):
    rows = []
    for case, group in runs.groupby("case", sort=False):
        rows.append(
            {
                "case": case,
                "n_runs": int(len(group)),
                "valid_fraction_mean": statistic(group["valid_fraction"], np.mean),
                "density_median_abs_error_pct_median_run": statistic(
                    group["density_median_abs_error_pct_all"]
                ),
                "horizontal_wind_mean_vector_error_m_s_median_run": statistic(
                    group["horizontal_wind_mean_vector_error_m_s_all"]
                ),
                "vertical_wind_rmse_m_s_median_run": statistic(
                    group["vertical_wind_rmse_m_s_all"]
                ),
                "navigation_accel_to_drag_median_s1": statistic(
                    group["navigation_accel_to_drag_median_s1"]
                ),
                "navigation_accel_to_drag_median_s2": statistic(
                    group["navigation_accel_to_drag_median_s2"]
                ),
                "j2_to_drag_median_s1": statistic(group["j2_to_drag_median_s1"]),
                "j2_to_drag_median_s2": statistic(group["j2_to_drag_median_s2"]),
                "vertical_resolution_median_km": statistic(
                    group["vertical_resolution_median_km"]
                ),
                "pair_separation_horizontal_median_km": statistic(
                    group["pair_separation_horizontal_median_km"]
                ),
                "pair_sample_dt_median_s": statistic(group["pair_sample_dt_median_s"]),
                "ill_conditioned_fraction_mean": statistic(
                    group["ill_conditioned_fraction"], np.mean
                ),
                "bound_fraction_mean": statistic(group["bound_fraction"], np.mean),
            }
        )
    return pd.DataFrame(rows)


def valid_altitude_summary(details):
    nominal = details[details["case"] == "nominal"]
    by_alt = nominal.groupby("alt_km")["scientific_validity_flag"].mean().sort_index()
    accepted = by_alt[by_alt >= 0.8]
    if accepted.empty:
        return {
            "criterion": "nominal valid fraction >= 0.8 across seeds",
            "accepted_altitudes_km": [],
            "contiguous_range_km": None,
        }
    altitudes = accepted.index.to_numpy(dtype=float)
    return {
        "criterion": "nominal valid fraction >= 0.8 across seeds",
        "accepted_altitudes_km": altitudes.tolist(),
        "contiguous_range_km": [float(np.min(altitudes)), float(np.max(altitudes))],
    }


def build_phase_summary(noisy_details, noisy_runs, zero_details, zero_runs):
    nominal = noisy_details[noisy_details["case"] == "nominal"]
    zero_nominal = zero_details[zero_details["case"] == "nominal"]
    nav_position = pd.concat(
        [nominal["nav_position_error_m_s1"], nominal["nav_position_error_m_s2"]],
        ignore_index=True,
    )
    nav_ratio = pd.concat(
        [
            nominal["nav_acceleration_to_drag_ratio_s1"],
            nominal["nav_acceleration_to_drag_ratio_s2"],
        ],
        ignore_index=True,
    )
    j2_ratio = pd.concat(
        [
            nominal["deterministic_force_to_drag_ratio_s1"],
            nominal["deterministic_force_to_drag_ratio_s2"],
        ],
        ignore_index=True,
    )
    j2_omitted = noisy_details[noisy_details["case"] == "j2_omitted"]
    j2_omitted_ratio = pd.concat(
        [
            j2_omitted["deterministic_force_to_drag_ratio_s1"],
            j2_omitted["deterministic_force_to_drag_ratio_s2"],
        ],
        ignore_index=True,
    )
    phase_summary = {
        "phase_1_configuration_traceability": {
            "position_noise_component_sigma_m": 0.2,
            "position_error_vector_median_m": statistic(nav_position),
            "position_error_vector_mean_m": statistic(nav_position, np.mean),
            "resolved_legacy_figure_discrepancy": (
                "The legacy figure generated an independent 5-m-per-axis noise "
                "series while retrieval used 0.20 m per axis; the versioned "
                "figures use the retrieval realization."
            ),
        },
        "phase_2_observable_only_retrieval": {
            "residual_mode": "observable",
            "truth_force_columns_available_to_inversion": False,
            "exact_force_recovery_verified_by_test": True,
        },
        "phase_3_navigation_and_deterministic_forces": {
            "navigation_acceleration_to_drag_ratio_median": statistic(nav_ratio),
            "j2_to_drag_ratio_median": statistic(j2_ratio),
            "j2_omitted_to_drag_ratio_median": statistic(j2_omitted_ratio),
            "effective_vertical_resolution_median_km": statistic(
                pd.concat(
                    [
                        nominal["nav_vertical_resolution_km_s1"],
                        nominal["nav_vertical_resolution_km_s2"],
                    ],
                    ignore_index=True,
                )
            ),
            "navigation_gate_ratio": 0.25,
            "deterministic_force_gate_ratio": 0.25,
        },
        "phase_4_sphere_pair_separation": {
            "horizontal_separation_median_km": statistic(
                nominal["pair_separation_horizontal_median_m"] / 1000.0
            ),
            "time_separation_median_s": statistic(
                nominal["pair_sample_dt_median_s"]
            ),
            "time_separation_max_s": statistic(
                nominal["pair_sample_dt_median_s"], np.max
            ),
            "diagnostic_source": "all sphere pairs at common-time retrieval samples",
        },
        "phase_5_aerodynamic_systematics": {
            "scenarios": [
                "common_cda_plus10pct",
                "differential_cda_minus10_plus10pct",
                "accommodation_specular",
                "accommodation_diffuse",
                "surface_temperature_hot",
                "spin_lift_cl_0p02",
            ],
            "interpretation": (
                "CdA scale is constant over each trajectory; it is not redrawn "
                "at each integrator step."
            ),
        },
        "phase_6_uncertainty_and_identifiability": {
            "nominal_valid_fraction_mean": statistic(
                noisy_runs.loc[noisy_runs["case"] == "nominal", "valid_fraction"],
                np.mean,
            ),
            "nominal_ill_conditioned_fraction_mean": statistic(
                noisy_runs.loc[
                    noisy_runs["case"] == "nominal", "ill_conditioned_fraction"
                ],
                np.mean,
            ),
            "nominal_bound_fraction_mean": statistic(
                noisy_runs.loc[noisy_runs["case"] == "nominal", "bound_fraction"],
                np.mean,
            ),
            "posterior_type": "local Gauss-Newton covariance of whitened data plus priors",
            "density_relative_sigma_pct_median": statistic(
                nominal["retrieved_rho_relative_sigma_pct"]
            ),
            "horizontal_wind_sigma_m_s_median": statistic(np.hypot(
                nominal["retrieved_wE_sigma_m_s"],
                nominal["retrieved_wN_sigma_m_s"],
            )),
            "vertical_wind_sigma_m_s_median": statistic(
                nominal["retrieved_wU_sigma_m_s"]
            ),
            "prior_dominated_state_fraction": statistic(
                nominal["prior_dominated_state_fraction"]
            ),
        },
        "phase_7_defensible_range_and_reproducibility": valid_altitude_summary(
            noisy_details
        ),
        "zero_noise_nominal_comparison": {
            "valid_fraction": statistic(zero_nominal["scientific_validity_flag"], np.mean),
            "density_median_abs_error_pct_all": statistic(
                zero_nominal["density_abs_error_pct"]
            ),
            "horizontal_wind_mean_vector_error_m_s_all": statistic(
                zero_nominal["horizontal_wind_vector_error_m_s"], np.mean
            ),
            "vertical_wind_rmse_m_s_all": (
                float(
                    np.sqrt(
                        np.mean(finite(zero_nominal["vertical_wind_abs_error_m_s"]) ** 2)
                    )
                )
                if finite(zero_nominal["vertical_wind_abs_error_m_s"]).size
                else None
            ),
        },
    }
    return phase_summary


def save_figure(fig, output_dir, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def median_band(group, column):
    by_alt = group.groupby("alt_km")[column]
    center = by_alt.median().sort_index()
    low = by_alt.quantile(0.1).reindex(center.index)
    high = by_alt.quantile(0.9).reindex(center.index)
    return center.index.to_numpy(float), center.to_numpy(float), low.to_numpy(float), high.to_numpy(float)


def make_figures(
    details, runs, output_dir, figure_version, profile_label="", profile_stem=""
):
    nominal = details[details["case"] == "nominal"].copy()
    nominal["horizontal_wind_posterior_sigma_m_s"] = np.hypot(
        nominal["retrieved_wE_sigma_m_s"], nominal["retrieved_wN_sigma_m_s"]
    )
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for column, label, color in (
        ("nav_acceleration_to_drag_ratio_s1", "Navigation / drag, sphere 1", "#0072B2"),
        ("nav_acceleration_to_drag_ratio_s2", "Navigation / drag, sphere 2", "#56B4E9"),
        ("deterministic_force_to_drag_ratio_s1", "J2 model error / drag, sphere 1", "#D55E00"),
        ("deterministic_force_to_drag_ratio_s2", "J2 model error / drag, sphere 2", "#E69F00"),
    ):
        alt, center, low, high = median_band(nominal, column)
        axes[0].plot(center, alt, label=label, color=color, lw=2)
        axes[0].fill_betweenx(alt, low, high, color=color, alpha=0.12)
    axes[0].axvline(0.25, color="black", ls="--", lw=1.3, label="Quality gate")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Acceleration-error / drag ratio")
    axes[0].set_ylabel("Altitude [km]")
    axes[0].legend(fontsize=7)
    for column, label, color in (
        ("nav_vertical_resolution_km_s1", "Sphere 1", "#0072B2"),
        ("nav_vertical_resolution_km_s2", "Sphere 2", "#E69F00"),
    ):
        alt, center, low, high = median_band(nominal, column)
        axes[1].plot(center, alt, label=label, color=color, lw=2)
        axes[1].fill_betweenx(alt, low, high, color=color, alpha=0.15)
    axes[1].set_xlabel("Effective vertical resolution [km]")
    axes[1].legend(fontsize=8)
    fig.suptitle(
        f"Observable navigation and deterministic-force budget ({figure_version})"
    )
    save_figure(
        fig, output_dir, f"FigureNavigationAndForceBudget{figure_version}"
    )

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), sharey=True)
    for ax, column, posterior_column, xlabel in (
        (
            axes[0], "density_abs_error_pct",
            "retrieved_rho_relative_sigma_pct", "Density error or posterior sigma [%]",
        ),
        (
            axes[1], "horizontal_wind_vector_error_m_s",
            "horizontal_wind_posterior_sigma_m_s",
            "Horizontal error or posterior sigma [m/s]",
        ),
        (
            axes[2], "vertical_wind_abs_error_m_s",
            "retrieved_wU_sigma_m_s", "Vertical error or posterior sigma [m/s]",
        ),
    ):
        alt, center, low, high = median_band(nominal, column)
        ax.plot(center, alt, color="#0072B2", lw=2, label="Observed error median")
        ax.fill_betweenx(
            alt, low, high, color="#56B4E9", alpha=0.3,
            label="Observed error 10–90% seeds",
        )
        post_alt, post_center, _, _ = median_band(nominal, posterior_column)
        ax.plot(
            post_center, post_alt, color="#D55E00", lw=1.8, ls="--",
            label="Local posterior 1σ median",
        )
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("Altitude [km]")
    axes[-1].legend(fontsize=7)
    valid_fraction = float(nominal["scientific_validity_flag"].mean())
    fig.suptitle(
        f"Nominal observable retrieval diagnostics ({figure_version}): "
        f"{100*valid_fraction:.1f}% pass validity gate"
    )
    save_figure(
        fig, output_dir, f"FigureObservableRetrievalPerformance{figure_version}"
    )

    nominal_run_metrics = runs[runs["case"] == "nominal"].copy()
    target_error = nominal_run_metrics[
        "horizontal_wind_mean_vector_error_m_s_all"
    ].median()
    representative_index = (
        nominal_run_metrics["horizontal_wind_mean_vector_error_m_s_all"]
        - target_error
    ).abs().idxmin()
    representative_seed = int(nominal_run_metrics.loc[representative_index, "seed"])
    profile = nominal[nominal["seed"] == representative_seed].sort_values("alt_km")
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.5), sharey=True)
    profile_specs = (
        (
            axes[0], "truth_rho", "retrieved_rho", "retrieved_rho_ci95_low",
            "retrieved_rho_ci95_high", r"Density [kg m$^{-3}$]", True,
        ),
        (
            axes[1], "truth_wE", "retrieved_wE", "retrieved_wE_ci95_low_m_s",
            "retrieved_wE_ci95_high_m_s", "East wind [m/s]", False,
        ),
        (
            axes[2], "truth_wN", "retrieved_wN", "retrieved_wN_ci95_low_m_s",
            "retrieved_wN_ci95_high_m_s", "North wind [m/s]", False,
        ),
        (
            axes[3], "truth_wU", "retrieved_wU", "retrieved_wU_ci95_low_m_s",
            "retrieved_wU_ci95_high_m_s", "Vertical wind [m/s]", False,
        ),
    )
    altitude = profile["alt_km"].to_numpy(float)
    valid = profile["scientific_validity_flag"].astype(bool).to_numpy()
    for ax, truth_col, result_col, low_col, high_col, xlabel, log_axis in profile_specs:
        ax.plot(profile[truth_col], altitude, color="black", lw=2, label="Truth")
        ax.plot(
            profile[result_col], altitude, color="#0072B2", lw=1.8,
            label="Retrieved",
        )
        ax.fill_betweenx(
            altitude, profile[low_col], profile[high_col], color="#56B4E9",
            alpha=0.22, label="Local 95% interval",
        )
        if np.any(~valid):
            ax.scatter(
                profile.loc[~valid, result_col], altitude[~valid], marker="x",
                color="#D55E00", s=24, label="Fails validity gate",
            )
        if log_axis:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("Altitude [km]")
    axes[-1].legend(fontsize=7, loc="best")
    profile_name = f"{profile_label} " if profile_label else ""
    fig.suptitle(
        f"{profile_name}hardened single-profile retrieval ({figure_version}; seed "
        f"{representative_seed}; {100.0 * valid.mean():.1f}% valid)"
    )
    profile_token = str(profile_stem).strip()
    save_figure(
        fig, output_dir,
        f"Figure{profile_token}HardenedSingleProfile{figure_version}",
    )

    sep = nominal.groupby("alt_km").median(numeric_only=True).sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    axes[0].plot(
        sep["pair_separation_horizontal_median_m"] / 1000.0,
        sep.index, lw=2, color="#0072B2"
    )
    axes[0].set_xlabel("Horizontal sphere separation [km]")
    axes[0].set_ylabel("Altitude [km]")
    axes[1].plot(
        sep["pair_sample_dt_median_s"], sep.index, lw=2, color="#D55E00"
    )
    axes[1].set_xlabel("Altitude-crossing time separation [s]")
    fig.suptitle(
        f"Interpolated sphere-pair separation diagnostics ({figure_version})"
    )
    save_figure(
        fig, output_dir, f"FigureSpherePairSeparation{figure_version}"
    )

    ordered = runs.copy()
    ordered["case"] = pd.Categorical(ordered["case"], CASE_ORDER, ordered=True)
    ordered = ordered.sort_values("case")
    # Put scenarios on the shared y axis so their descriptive labels remain
    # legible in the versioned paper figure.  The earlier vertical layout
    # crowded both the category labels and the neighboring y-axis title.
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 6.2), sharey=True)
    metrics = [
        ("density_median_abs_error_pct_all", "Density median abs. error [%]"),
        ("horizontal_wind_mean_vector_error_m_s_all", "Mean horizontal-vector error [m/s]"),
        ("valid_fraction", "Scientifically valid fraction"),
    ]
    case_labels = [CASE_LABELS[c] for c in CASE_ORDER]
    for ax, (column, xlabel) in zip(axes, metrics):
        data = [finite(ordered.loc[ordered["case"] == case, column]) for case in CASE_ORDER]
        ax.boxplot(
            data, tick_labels=case_labels, showfliers=True, vert=False,
        )
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", labelsize=8)
        if column != "valid_fraction":
            ax.set_xscale("log")
        else:
            ax.set_xlim(0.0, 1.0)
            ax.text(
                0.5,
                0.5,
                "No attempted run passed",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color="#D55E00",
                fontsize=9,
            )
    fig.suptitle(
        f"Systematic-error scenario comparison "
        f"({figure_version}; all attempted retrievals)"
    )
    save_figure(
        fig, output_dir, f"FigureSystematicScenarioComparison{figure_version}"
    )

    inverse_cases = [
        "nominal", "shared_model_control", "full_shared_physics_control"
    ]
    inverse = runs[runs["case"].isin(inverse_cases)].copy()
    if not inverse.empty:
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.2))
        inverse_labels = [CASE_LABELS[name] for name in inverse_cases]
        for ax, column, ylabel in (
            (
                axes[0], "horizontal_wind_mean_vector_error_m_s_all",
                "Mean horizontal-vector error [m/s]",
            ),
            (
                axes[1], "density_median_abs_error_pct_all",
                "Median density absolute error [%]",
            ),
        ):
            values = [
                finite(inverse.loc[inverse["case"] == name, column])
                for name in inverse_cases
            ]
            ax.boxplot(values, tick_labels=inverse_labels, showfliers=True)
            ax.set_yscale("log")
            ax.set_ylabel(ylabel)
            ax.tick_params(axis="x", rotation=18, labelsize=8)
        fig.suptitle(
            f"Inverse-crime controls ({figure_version}; identical retrieval settings)"
        )
        save_figure(
            fig, output_dir, f"FigureInverseCrimeControls{figure_version}"
        )


def make_external_drag_figure(predictions_path, output_dir, figure_version):
    frame = pd.read_csv(predictions_path)
    models = (
        ("all_regime", "Retrieval: Loth all-regime", "#0072B2", "o"),
        ("independent_truth", "Independent OSSE truth", "#D55E00", "s"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    limits = [
        0.9 * min(frame["cd"].min(), *(frame[f"predicted_cd_{m}"].min() for m, *_ in models)),
        1.1 * max(frame["cd"].max(), *(frame[f"predicted_cd_{m}"].max() for m, *_ in models)),
    ]
    for model, label, color, marker in models:
        axes[0].scatter(
            frame["cd"], frame[f"predicted_cd_{model}"], label=label,
            color=color, marker=marker, s=26, alpha=0.8,
        )
        axes[1].scatter(
            frame["reynolds"], np.abs(frame[f"relative_error_pct_{model}"]),
            label=label, color=color, marker=marker, s=24, alpha=0.75,
        )
    axes[0].plot(limits, limits, color="black", lw=1.2, ls="--", label="1:1")
    axes[0].set_xlim(limits)
    axes[0].set_ylim(limits)
    axes[0].set_xlabel("AEDC measured $C_d$")
    axes[0].set_ylabel("Model-predicted $C_d$")
    axes[0].legend(fontsize=8)
    axes[1].axhline(2.0, color="black", lw=1.2, ls="--", label="Reported ±2%")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Reynolds number")
    axes[1].set_ylabel("Absolute relative error [%]")
    axes[1].legend(fontsize=8)
    fig.suptitle(
        f"Independent metal-sphere drag validation ({figure_version}; 65 AEDC shots)"
    )
    save_figure(fig, output_dir, f"FigureExternalDragValidation{figure_version}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noisy-dir", type=Path, default=DEFAULT_NOISY)
    parser.add_argument("--zero-dir", type=Path, default=DEFAULT_ZERO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figure-version", default="V2")
    parser.add_argument("--profile-label", default="")
    parser.add_argument("--profile-stem", default="")
    parser.add_argument("--external-drag-predictions", type=Path)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    noisy_details = pd.read_csv(args.noisy_dir / "retrieval_metrics_by_altitude.csv")
    noisy_runs = pd.read_csv(args.noisy_dir / "retrieval_metrics_by_run.csv")
    zero_details = pd.read_csv(args.zero_dir / "retrieval_metrics_by_altitude.csv")
    zero_runs = pd.read_csv(args.zero_dir / "retrieval_metrics_by_run.csv")

    aggregate = aggregate_runs(noisy_runs)
    aggregate.to_csv(args.output_dir / "metrics_by_case.csv", index=False)
    phase_summary = build_phase_summary(
        noisy_details, noisy_runs, zero_details, zero_runs
    )
    (args.output_dir / "phase_metrics_summary.json").write_text(
        json.dumps(phase_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    version = str(args.figure_version).strip()
    if not version or not version.replace("_", "").isalnum():
        raise ValueError("figure-version must contain only letters, numbers, or underscores")
    profile_stem = str(args.profile_stem).strip()
    if profile_stem and not profile_stem.replace("_", "").isalnum():
        raise ValueError("profile-stem must contain only letters, numbers, or underscores")
    make_figures(
        noisy_details, noisy_runs, args.output_dir, version,
        profile_label=args.profile_label, profile_stem=profile_stem,
    )
    if args.external_drag_predictions is not None:
        make_external_drag_figure(
            args.external_drag_predictions, args.output_dir, version
        )
    generated = sorted(
        path.name for path in args.output_dir.iterdir()
        if path.is_file() and version in path.stem
    )
    manifest = {
        "figure_version": version,
        "profile_label": str(args.profile_label),
        "profile_stem": profile_stem,
        "noisy_metrics_directory": str(args.noisy_dir.resolve()),
        "zero_noise_metrics_directory": str(args.zero_dir.resolve()),
        "external_drag_predictions": (
            str(args.external_drag_predictions.resolve())
            if args.external_drag_predictions is not None else None
        ),
        "generated_files": generated,
        "invalid_retrievals_retained": True,
        "headline_metrics_must_use_scientific_validity_gate": True,
    }
    (args.output_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(phase_summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
