#!/usr/bin/env python3
"""Reproduce the paper figure set with the hardened accelerometer retrieval."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_hardware_design_study import inject_direct_velocity, inject_specific_force
from scripts.run_second_review_validation import apply_navigation_model, build_super_soaker_case
from src.batch_inversion import (
    _nearest_alt_index,
    _nearest_time_index,
    _prepare_sample,
    _sample_time,
    joint_force_residual,
)
from src.drag import DragCoeff, Mach, Reynolds
from src.wind_profiles import build_winds_dictionary_from_tma_vel


DEFAULT_SUPER = REPO_ROOT / "outputs/paper_accelerometer_validation_v5"
DEFAULT_AURORAL = REPO_ROOT / "outputs/paper_accelerometer_auroral_v5"
DEFAULT_GNSS = REPO_ROOT / "outputs/paper_second_review_v3/noisy"
DEFAULT_WACCM = REPO_ROOT / "outputs/waccm_accelerometer_subset_v5"
DEFAULT_HISTORICAL = REPO_ROOT / "outputs/historical_single_sphere_benchmark_v5"
DEFAULT_OUTPUT = DEFAULT_SUPER / "figures"
SUPER_PROFILE = REPO_ROOT / "data/tma_wind_profiles/Po180126-0512-1.vel"
AURORAL_PROFILE = REPO_ROOT / "data/tma_wind_profiles/Po170301-2044-1.vel"
CB = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "vermillion": "#D55E00", "sky": "#56B4E9", "purple": "#CC79A7",
    "black": "#000000",
}


def parser():
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--super-dir", type=Path, default=DEFAULT_SUPER)
    out.add_argument("--auroral-dir", type=Path, default=DEFAULT_AURORAL)
    out.add_argument("--gnss-dir", type=Path, default=DEFAULT_GNSS)
    out.add_argument("--waccm-dir", type=Path, default=DEFAULT_WACCM)
    out.add_argument("--historical-dir", type=Path, default=DEFAULT_HISTORICAL)
    out.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    out.add_argument("--version", default="V5")
    return out


def save(fig, output_dir, stem):
    fig.savefig(output_dir / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(output_dir / f"{stem}.pdf", facecolor="white")
    plt.close(fig)


def load_validation(directory):
    return (
        pd.read_csv(directory / "retrieval_metrics_by_altitude.csv"),
        pd.read_csv(directory / "retrieval_metrics_by_run.csv"),
    )


def tma_profile_top_km(path):
    """Return the highest measured TMA wind-profile altitude."""
    frame = build_winds_dictionary_from_tma_vel(path)["df"]
    return float(frame["ALT"].max())


def require_osse_coverage(details, label, required_top_km=200.0):
    """Fail figure generation rather than silently publishing a short OSSE."""
    top = float(details["alt_km"].max())
    if top + 1.0e-9 < float(required_top_km):
        raise ValueError(
            f"{label} OSSE ends at {top:g} km; at least {required_top_km:g} km is required"
        )


def write_altitude_band_metrics(super_details, auroral_details, waccm_dir,
                                historical_dir, output_dir,
                                plot_altitude_max_km=350.0):
    """Write the plotted error/validity metrics without hiding failed rows."""
    waccm = pd.read_csv(waccm_dir / "retrieval_metrics_by_altitude.csv")
    historical = pd.read_csv(
        historical_dir / "retrieval_metrics_by_altitude.csv"
    )
    sources = (
        ("Super Soaker", super_details[super_details["case"] == "nominal"]),
        ("Auroral Jets", auroral_details[auroral_details["case"] == "nominal"]),
        ("WACCM-X subset", waccm),
    )
    all_paper_bands = (
        (50.0, 80.0), (80.0, 100.0), (100.0, 150.0),
        (150.0, 200.0), (200.0, 250.0), (250.0, 300.0),
        (300.0, 350.0),
    )
    paper_bands = tuple(
        (low, min(high, float(plot_altitude_max_km)))
        for low, high in all_paper_bands
        if low < float(plot_altitude_max_km)
    )
    rows = []
    for label, frame in sources:
        for low, high in paper_bands:
            selected = frame[
                (frame["alt_km"] >= low)
                & (
                    frame["alt_km"] <= high
                    if high == float(plot_altitude_max_km)
                    else frame["alt_km"] < high
                )
            ]
            rows.append({
                "dataset": label,
                "case": "nominal",
                "altitude_min_km": low,
                "altitude_max_km": high,
                "n_rows": len(selected),
                "horizontal_wind_mean_error_m_s": float(
                    selected["horizontal_wind_vector_error_m_s"].mean()
                ),
                "density_median_abs_error_pct": float(
                    selected["density_abs_error_pct"].median()
                ),
                "scientific_valid_fraction": float(
                    selected["scientific_validity_flag"].mean()
                ),
            })
    for case in historical["case"].unique():
        case_frame = historical[historical["case"] == case]
        for low, high in ((40.0, 60.0), (60.0, 70.0), (70.0, 90.0),
                          (90.0, 100.0), (100.0, 150.0), (150.0, 200.0)):
            selected = case_frame[
                (case_frame["alt_km"] >= low)
                & (case_frame["alt_km"] <= high if high == 200.0 else case_frame["alt_km"] < high)
            ]
            rows.append({
                "dataset": "Historical benchmark OSSE",
                "case": case,
                "altitude_min_km": low,
                "altitude_max_km": high,
                "n_rows": len(selected),
                "horizontal_wind_mean_error_m_s": float(
                    selected["horizontal_wind_vector_error_m_s"].mean()
                ),
                "density_median_abs_error_pct": float(
                    selected["density_abs_error_pct"].median()
                ),
                "scientific_valid_fraction": float(
                    selected["scientific_validity_flag"].mean()
                ),
            })
    pd.DataFrame(rows).to_csv(output_dir / "altitude_band_metrics.csv", index=False)


def representative_seed(details, runs, case="nominal"):
    selected = runs[runs["case"] == case]
    target = selected["horizontal_wind_mean_error_m_s"].median()
    index = (selected["horizontal_wind_mean_error_m_s"] - target).abs().idxmin()
    seed = int(selected.loc[index, "seed"])
    return details[(details["case"] == case) & (details["seed"] == seed)].copy(), seed


def make_drag_figure(output_dir, version):
    reynolds = np.logspace(0, 12, 150)
    mach = np.linspace(0.05, 4.0, 100)
    rr, mm = np.meshgrid(reynolds, mach)
    cd = DragCoeff(rr, mm, model="all_regime")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    mesh = ax.pcolormesh(
        np.log10(rr), mm, cd, shading="auto", cmap="magma", norm=LogNorm(0.1, 10)
    )
    colorbar = fig.colorbar(mesh, ax=ax)
    colorbar.set_label(r"Retrieval-model $C_d$")
    ax.set_xlabel(r"$\log_{10}(Re)$")
    ax.set_ylabel("Mach number")
    ax.set_title(f"All-regime sphere drag used by retrieval ({version})")
    fig.tight_layout()
    save(fig, output_dir, f"Figure1_CoefficientOfDrag{version}")


def relative_speed(frame):
    velocity = frame[["velE", "velN", "velU"]].to_numpy(float)
    wind = frame[["Uwind", "Vwind", "Wwind"]].to_numpy(float)
    return np.linalg.norm(velocity - wind, axis=1) / 1000.0


def make_velocity_figure(output_dir, version):
    curves = []
    for label, profile, color in (
        ("Super Soaker", SUPER_PROFILE, CB["blue"]),
        ("Auroral Jets", AURORAL_PROFILE, CB["orange"]),
    ):
        sphere = build_super_soaker_case(
            profile, n_spheres=2, truth_drag_model="independent_truth"
        )[0]
        frame = sphere.result
        select = frame["t_elapsed"] <= 300.0
        curves.append((label, frame.loc[select], color))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for label, frame, color in curves:
        ax.plot(frame["t_elapsed"], relative_speed(frame), color=color, lw=2, label=label)
    ax.set_xlabel("Time elapsed [s]")
    ax.set_ylabel("Relative speed [km/s]")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    top = ax.twiny()
    reference = curves[0][1]
    ticks = np.linspace(0, 300, 7)
    altitude = np.interp(ticks, reference["t_elapsed"], reference["h_km"])
    top.set_xlim(ax.get_xlim())
    top.set_xticks(ticks, [f"{value:.0f}" for value in altitude])
    top.set_xlabel("Super Soaker sphere altitude [km]")
    ax.set_title(f"Relative sphere speed from independent forward model ({version})")
    fig.tight_layout()
    save(fig, output_dir, f"Figure2_RelativeVelocityVsTimeAndAltitude{version}")


def reconstruct_nominal_measurements(seed, vertical_wind_m_s=25.0):
    base = build_super_soaker_case(
        SUPER_PROFILE, n_spheres=4, truth_drag_model="independent_truth",
        truth_force_model="independent_truth",
        vertical_wind_m_s=float(vertical_wind_m_s),
    )
    nav = apply_navigation_model(
        base, uncertainty_m=0.2, seed=seed, savgol_window=11,
        tracking_mode="differential", relative_uncertainty_m=0.02,
        averaging_window_points=11, differentiation_method="adaptive_savgol",
    )
    return inject_specific_force(
        inject_direct_velocity(nav, seed, velocity_sigma_m_s=0.02),
        seed, n_triads=6, calibrated_bias_sigma_ug=0.2,
    )


def samples_at_common_time(spheres, altitude):
    crossings = [_nearest_alt_index(sphere, altitude) for sphere in spheres]
    common_time = float(np.median([
        _sample_time(sphere, index) for sphere, index in zip(spheres, crossings)
    ]))
    return [
        _prepare_sample(sphere, _nearest_time_index(sphere, common_time))
        for sphere in spheres
    ]


def make_target_figure(super_details, super_runs, output_dir, version):
    profile, seed = representative_seed(super_details, super_runs)
    spheres = reconstruct_nominal_measurements(seed)
    altitudes = [200.0, 150.0, 100.0]
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 7.0), sharex=False)
    for ax, altitude in zip(axes, altitudes):
        result = profile.iloc[int(np.nanargmin(np.abs(profile["alt_km"] - altitude)))]
        samples = samples_at_common_time(spheres, altitude)
        truth_row = spheres[0].result.iloc[
            _nearest_alt_index(spheres[0], altitude)
        ]
        truth_rho = float(truth_row["rho"])
        truth_wu = float(truth_row["Wwind"])
        rho_grid = np.logspace(np.log10(truth_rho) - 1.0, np.log10(truth_rho) + 1.0, 65)
        wu_grid = np.linspace(-100.0, 100.0, 65)
        objective = np.empty((len(wu_grid), len(rho_grid)))
        biases = np.array([
            [
                result.get(f"retrieved_accel_bias_ecef_{component}_s{i + 1}", 0.0)
                for component in ("x", "y", "z")
            ]
            for i in range(len(samples))
        ])
        cda_scales = np.array([
            result.get(f"retrieved_cda_scale_s{i + 1}", 1.0)
            for i in range(len(samples))
        ])
        for j, wu in enumerate(wu_grid):
            for i, rho in enumerate(rho_grid):
                wind = np.array([result["retrieved_wE"], result["retrieved_wN"], wu])
                residuals = []
                for sphere_i, sample in enumerate(samples):
                    raw = joint_force_residual(
                        sample, rho, wind, "all_regime", output_frame="ecef",
                        cda_scale=cda_scales[sphere_i],
                    ) - biases[sphere_i]
                    residuals.extend(raw / sample.specific_force_sigma_m_s2)
                objective[j, i] = np.sum(np.square(residuals))
        objective /= max(float(np.nanmin(objective)), np.finfo(float).tiny)
        mesh = ax.pcolormesh(
            rho_grid, wu_grid, objective, shading="auto", cmap="viridis",
            norm=LogNorm(1.0, max(10.0, float(np.nanpercentile(objective, 99)))),
        )
        ax.axvline(truth_rho, color="red", ls="--", lw=1.5, label="Truth")
        ax.axhline(truth_wu, color="red", ls="--", lw=1.5)
        ax.scatter(
            result["retrieved_rho"], result["retrieved_wU"], marker="o",
            facecolors="none", edgecolors="white", s=55, label="Batch retrieval",
        )
        ax.set_xscale("log")
        ax.set_ylabel(f"{altitude:.0f} km\n$w_U$ [m/s]")
        fig.colorbar(mesh, ax=ax, pad=0.015, label=r"$J/J_{min}$")
    axes[-1].set_xlabel(r"Density $\rho$ [kg m$^{-3}$]")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(
        f"Accelerometer likelihood slices with horizontal wind profiled ({version})"
    )
    fig.tight_layout()
    save(fig, output_dir, f"Figure3_TargetFunctionAltitudes{version}")


def make_profile_figure(
    details, runs, label, number, output_dir, version, tma_profile_path=None
):
    profile, seed = representative_seed(details, runs)
    profile = profile.sort_values("alt_km")
    altitude = profile["alt_km"].to_numpy(float)
    valid = profile["scientific_validity_flag"].astype(bool).to_numpy()
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 4.6), sharey=True)
    axes[0].plot(
        profile["accelerometer_realized_error_to_drag_median"], altitude,
        color=CB["vermillion"], lw=2,
    )
    axes[0].plot(
        profile["accelerometer_reported_sigma_to_drag_median"], altitude,
        color=CB["blue"], lw=1.8, ls="--",
    )
    axes[0].axvline(0.25, color="black", ls=":", label="25% force gate")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Accelerometer error / drag")
    axes[0].set_ylabel("Altitude [km]")
    axes[0].legend(["Realized", "Reported 1σ", "25% gate"], fontsize=7)

    axes[1].plot(profile["truth_rho"], altitude, color="black", lw=2, label="Truth")
    axes[1].plot(profile["retrieved_rho"], altitude, color=CB["blue"], lw=2, label="Retrieved")
    axes[1].fill_betweenx(
        altitude, profile["retrieved_rho_ci95_low"], profile["retrieved_rho_ci95_high"],
        color=CB["sky"], alpha=0.2,
    )
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"Density [kg m$^{-3}$]")
    axes[1].legend(fontsize=7)

    for truth, retrieved, color, component in (
        ("truth_wE", "retrieved_wE", CB["blue"], "East"),
        ("truth_wN", "retrieved_wN", CB["green"], "North"),
        ("truth_wU", "retrieved_wU", CB["orange"], "Vertical"),
    ):
        axes[2].plot(profile[truth], altitude, color=color, lw=1.5, ls="--")
        axes[2].plot(profile[retrieved], altitude, color=color, lw=2, label=component)
    axes[2].set_xlabel("Neutral wind [m/s]")
    axes[2].legend(fontsize=7)

    axes[3].plot(
        profile["horizontal_wind_vector_error_m_s"], altitude,
        color=CB["black"], lw=2, label="Observed error",
    )
    axes[3].plot(
        np.hypot(profile["retrieved_wE_sigma_m_s"], profile["retrieved_wN_sigma_m_s"]),
        altitude, color=CB["vermillion"], ls="--", lw=1.8, label="Posterior 1σ",
    )
    if np.any(~valid):
        axes[3].scatter(
            profile.loc[~valid, "horizontal_wind_vector_error_m_s"], altitude[~valid],
            marker="x", color=CB["vermillion"], s=22, label="Invalid",
        )
    axes[3].set_xscale("log")
    axes[3].set_xlabel("Horizontal-wind error [m/s]")
    axes[3].legend(fontsize=7)
    if tma_profile_path is not None:
        profile_top = tma_profile_top_km(tma_profile_path)
        for ax in axes:
            ax.axhline(profile_top, color="0.35", lw=1.0, ls=":")
        axes[0].text(
            0.03, profile_top + 1.0, f"TMA profile top: {profile_top:.0f} km",
            transform=axes[0].get_yaxis_transform(), color="0.25", fontsize=7,
            va="bottom",
        )
    for ax in axes:
        ax.set_ylim(float(np.nanmin(altitude)), float(np.nanmax(altitude)))
    fig.suptitle(
        f"{label} accelerometer-aided batch retrieval ({version}; seed {seed}; "
        f"{100 * valid.mean():.1f}% valid)"
    )
    fig.tight_layout()
    stem_label = label.replace(" ", "")
    save(fig, output_dir, f"Figure{number}_{stem_label}SingleProfileRetrieval{version}")


def make_ensemble_figure(waccm_dir, output_dir, version):
    detail = pd.read_csv(waccm_dir / "retrieval_metrics_by_altitude.csv")
    require_osse_coverage(detail, "WACCM-X subset")
    count = detail["profile_index"].nunique()
    valid_fraction = float(detail["scientific_validity_flag"].mean())
    grouped = detail.groupby("alt_km")
    altitude = np.sort(detail["alt_km"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.5), sharey=True)
    means = grouped[[
        "truth_rho", "retrieved_rho", "truth_wE", "retrieved_wE",
        "truth_wN", "retrieved_wN",
    ]].mean()
    axes[0].plot(means["truth_rho"], means.index, color="black", ls="--", label="Truth")
    axes[0].plot(means["retrieved_rho"], means.index, color=CB["blue"], label="Retrieved")
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"Density [kg m$^{-3}$]")
    axes[0].set_ylabel("Altitude [km]")
    axes[0].legend(fontsize=7)
    axes[1].plot(means["truth_wE"], means.index, color=CB["blue"], ls="--")
    axes[1].plot(means["retrieved_wE"], means.index, color=CB["blue"], label="East")
    axes[1].plot(means["truth_wN"], means.index, color=CB["green"], ls="--")
    axes[1].plot(means["retrieved_wN"], means.index, color=CB["green"], label="North")
    axes[1].set_xlabel("Neutral wind [m/s]")
    axes[1].legend(fontsize=7)
    error = grouped["horizontal_wind_vector_error_m_s"].agg(
        median="median", low=lambda x: np.quantile(x, 0.1), high=lambda x: np.quantile(x, 0.9)
    )
    axes[2].plot(error["median"], error.index, color="black", lw=2)
    axes[2].fill_betweenx(error.index, error["low"], error["high"], color="0.5", alpha=0.2)
    axes[2].set_xlabel("Horizontal-wind error [m/s]")
    axes[2].set_xscale("log")
    fig.suptitle(
        f"Hardened WACCM-X validation subset ({version}; {count} profiles; "
        f"{100 * valid_fraction:.1f}% valid; not global ensemble)"
    )
    fig.tight_layout()
    save(fig, output_dir, f"Figure6_EnsembleRetrieval{version}")


def make_navigation_figure(super_details, gnss_dir, output_dir, version):
    gnss = pd.read_csv(gnss_dir / "retrieval_metrics_by_altitude.csv")
    cases = [
        ("GNSS position only", gnss[gnss["case"] == "nominal"], CB["vermillion"]),
        ("GNSS velocity + accelerometers", super_details[super_details["case"] == "nominal"], CB["blue"]),
        ("Navigation velocity + accelerometers", super_details[
            super_details["case"] == "nominal_accelerometer_nav_velocity_control"
        ], CB["green"]),
        ("Integrated-position hybrid", super_details[
            super_details["case"] == "nominal_hybrid_control"
        ], CB["purple"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), sharey=True)
    for label, frame, color in cases:
        profile = frame.groupby("alt_km")[[
            "horizontal_wind_vector_error_m_s", "density_abs_error_pct"
        ]].median()
        axes[0].plot(profile["horizontal_wind_vector_error_m_s"], profile.index,
                     color=color, lw=2, label=label)
        axes[1].plot(profile["density_abs_error_pct"], profile.index,
                     color=color, lw=2, label=label)
    axes[0].set_xlabel("Horizontal-wind error [m/s]")
    axes[1].set_xlabel("Density absolute error [%]")
    axes[0].set_ylabel("Altitude [km]")
    for ax in axes:
        ax.set_xscale("log")
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=7)
    fig.suptitle(
        f"Navigation and accelerometer pathway comparison ({version}; invalid rows retained)"
    )
    fig.tight_layout()
    save(fig, output_dir, f"Figure7_IMU_GNSS_Improvement{version}")


def make_shape_figure(super_details, output_dir, version):
    cases = (
        ("Nominal sphere", "nominal", CB["green"]),
        ("Common +10% CdA", "common_cda_plus10pct", CB["purple"]),
        ("Differential −10/+10% CdA", "differential_cda_minus10_plus10pct", CB["orange"]),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), sharey=True)
    for label, case, color in cases:
        frame = super_details[super_details["case"] == case]
        profile = frame.groupby("alt_km")[[
            "horizontal_wind_vector_error_m_s", "density_abs_error_pct"
        ]].median()
        axes[0].plot(profile["horizontal_wind_vector_error_m_s"], profile.index,
                     color=color, lw=2, label=label)
        axes[1].plot(profile["density_abs_error_pct"], profile.index,
                     color=color, lw=2, label=label)
    axes[0].set_xlabel("Horizontal-wind error [m/s]")
    axes[1].set_xlabel("Density absolute error [%]")
    axes[0].set_ylabel("Altitude [km]")
    for ax in axes:
        ax.set_xscale("log")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    selected_cases = super_details[super_details["case"].isin([case for _, case, _ in cases])]
    valid_fraction = float(selected_cases["scientific_validity_flag"].mean())
    fig.suptitle(
        f"Persistent sphere-CdA sensitivity ({version}; five seeds; "
        f"{100 * valid_fraction:.1f}% valid)"
    )
    fig.tight_layout()
    save(fig, output_dir, f"Figure8_DeflationSensitivity{version}")


def main(argv=None):
    args = parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    super_details, super_runs = load_validation(args.super_dir)
    auroral_details, auroral_runs = load_validation(args.auroral_dir)
    require_osse_coverage(super_details, "Super Soaker")
    require_osse_coverage(auroral_details, "Auroral Jets")
    write_altitude_band_metrics(
        super_details, auroral_details, args.waccm_dir,
        args.historical_dir, args.output_dir,
    )
    make_drag_figure(args.output_dir, args.version)
    make_velocity_figure(args.output_dir, args.version)
    make_target_figure(super_details, super_runs, args.output_dir, args.version)
    make_profile_figure(
        super_details, super_runs, "Super Soaker", 4, args.output_dir, args.version,
        SUPER_PROFILE,
    )
    make_profile_figure(
        auroral_details, auroral_runs, "Auroral Jets", 5, args.output_dir, args.version,
        AURORAL_PROFILE,
    )
    make_ensemble_figure(args.waccm_dir, args.output_dir, args.version)
    make_navigation_figure(super_details, args.gnss_dir, args.output_dir, args.version)
    make_shape_figure(super_details, args.output_dir, args.version)
    historical_stem = f"FigureHistoricalSingleSphereBenchmark{args.version}"
    for suffix in ("png", "pdf"):
        source = args.historical_dir / f"{historical_stem}.{suffix}"
        if source.exists():
            shutil.copy2(
                source,
                args.output_dir / f"Figure9_HistoricalSingleSphereBenchmark{args.version}.{suffix}",
            )
    files = sorted(path.name for path in args.output_dir.glob(f"*{args.version}.*"))
    manifest = {
        "version": args.version,
        "measurement_path": "GNSS velocity plus six distributed accelerometer triads",
        "truth_model": "independent_truth",
        "retrieval_drag_model": "all_regime",
        "submitted_figures_overwritten": False,
        "waccm_ensemble_scope": "deterministic subset, not full global ensemble",
        "external_measurement_validation": "NASA SP-219 wind/density benchmarks",
        "osse_altitude_requirement_km": 200.0,
        "super_soaker_tma_profile_top_km": tma_profile_top_km(SUPER_PROFILE),
        "auroral_jets_tma_profile_top_km": tma_profile_top_km(AURORAL_PROFILE),
        "above_90_km_validation_scope": "OSSE only",
        "generated_files": files,
    }
    (args.output_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
