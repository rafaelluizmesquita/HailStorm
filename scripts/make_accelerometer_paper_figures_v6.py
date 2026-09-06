#!/usr/bin/env python3
"""Render full-range hardened results in the submitted-paper figure layouts."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np
import pandas as pd


# The submitted notebooks establish this style before their figure-specific
# rc_context blocks.  Retaining it is necessary for identical spines, grids,
# and tight-bounding-box dimensions.
plt.style.use("seaborn-v0_8-whitegrid")


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.make_accelerometer_paper_figures import (
    AURORAL_PROFILE,
    SUPER_PROFILE,
    load_validation,
    reconstruct_nominal_measurements,
    relative_speed,
    require_osse_coverage,
    samples_at_common_time,
    tma_profile_top_km,
    write_altitude_band_metrics,
)
from scripts.run_second_review_validation import build_super_soaker_case
from src.batch_inversion import _nearest_alt_index, joint_force_residual
from src.drag import DragCoeff


DEFAULT_SUPER = REPO_ROOT / "outputs/paper_accelerometer_validation_v6_full"
DEFAULT_AURORAL = REPO_ROOT / "outputs/paper_accelerometer_auroral_v6_full"
DEFAULT_GNSS = REPO_ROOT / "outputs/paper_second_review_v3/noisy"
DEFAULT_WACCM = REPO_ROOT / "outputs/waccm_accelerometer_subset_v6_full"
DEFAULT_HISTORICAL = REPO_ROOT / "outputs/historical_single_sphere_benchmark_v5"
DEFAULT_VERTICAL_WIND_CONTROL = (
    REPO_ROOT / "outputs/vertical_wind_policy_control_v6"
)
DEFAULT_REFERENCE = Path(os.environ.get(
    "HAILSTORM_REFERENCE_FIGURES",
    REPO_ROOT / "newfigures",
))
LEGACY_ACCELEROMETER_CONTROLS = REPO_ROOT / "outputs/paper_accelerometer_validation_v5"
DEFAULT_OUTPUT = REPO_ROOT / "outputs/paper_accelerometer_validation_v6/figures"
PLOT_ALTITUDE_MIN_KM = 50.0
PLOT_ALTITUDE_MAX_KM = 250.0
WIND_SUMMARY_BANDS_KM = (
    (50.0, 100.0),
    (100.0, 150.0),
    (150.0, 200.0),
    (200.0, 250.0),
)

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
SENSITIVITY_RC = {
    "font.size": 10.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
}
CB = {
    "black": "#000000",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}


def parser():
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--super-dir", type=Path, default=DEFAULT_SUPER)
    out.add_argument("--auroral-dir", type=Path, default=DEFAULT_AURORAL)
    out.add_argument("--gnss-dir", type=Path, default=DEFAULT_GNSS)
    out.add_argument("--waccm-dir", type=Path, default=DEFAULT_WACCM)
    out.add_argument("--historical-dir", type=Path, default=DEFAULT_HISTORICAL)
    out.add_argument(
        "--vertical-wind-control-dir", type=Path,
        default=DEFAULT_VERTICAL_WIND_CONTROL,
    )
    out.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE)
    out.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    out.add_argument("--version", default="V6")
    return out


def save(fig, output_dir, stem, *, tight=False):
    options = {"dpi": 300, "facecolor": "white", "edgecolor": None}
    if tight:
        options["bbox_inches"] = "tight"
    fig.savefig(output_dir / f"{stem}.png", **options)
    fig.savefig(output_dir / f"{stem}.pdf", facecolor="white", edgecolor=None,
                bbox_inches="tight" if tight else None)
    plt.close(fig)


def style_legend(legend, alpha=0.8):
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_alpha(alpha)
    frame.set_edgecolor("0.2" if alpha == 0.8 else "0.25")
    frame.set_linewidth(0.8)
    legend.set_frame_on(True)


def restrict_to_plot_altitudes(frame):
    return frame[
        (frame["alt_km"] >= PLOT_ALTITUDE_MIN_KM)
        & (frame["alt_km"] <= PLOT_ALTITUDE_MAX_KM)
    ].copy()


def wind_band_summary_text(altitude_km, wind_error_m_s):
    altitude = np.asarray(altitude_km, dtype=float)
    error = np.asarray(wind_error_m_s, dtype=float)
    lines = [r"Mean $|\delta U|$ [m s$^{-1}$]"]
    for low, high in WIND_SUMMARY_BANDS_KM:
        selected = (altitude >= low) & (
            altitude <= high if high == PLOT_ALTITUDE_MAX_KM else altitude < high
        ) & np.isfinite(error)
        value = float(np.mean(error[selected])) if np.any(selected) else np.nan
        lines.append(f"{low:.0f}–{high:.0f} km: {value:.2f}")
    return "\n".join(lines)


def add_wind_band_summary(ax, altitude_km, wind_error_m_s):
    ax.text(
        0.97,
        0.04,
        wind_band_summary_text(altitude_km, wind_error_m_s),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        linespacing=1.2,
        bbox={
            "boxstyle": "square,pad=0.35",
            "facecolor": "white",
            "edgecolor": "0.25",
            "linewidth": 0.7,
            "alpha": 0.9,
        },
        zorder=5,
    )


def representative_plot_seed(details, case="nominal"):
    displayed = restrict_to_plot_altitudes(details[details["case"] == case])
    scores = displayed.groupby("seed")[
        "horizontal_wind_vector_error_m_s"
    ].mean()
    target = float(scores.median())
    seed = int((scores - target).abs().idxmin())
    return displayed[displayed["seed"] == seed].copy(), seed


def set_size(width_pt, fraction=1.0, subplots=(1, 1)):
    inches_per_pt = 1 / 72.27
    golden_ratio = (5 ** 0.5 - 1) / 2
    width = width_pt * fraction * inches_per_pt
    return width, width * golden_ratio * (subplots[0] / subplots[1])


def make_drag_figure(output_dir, version):
    reynolds = np.logspace(-10, 6, num=200)
    mach = np.linspace(0, 6, 100)
    x, y = np.meshgrid(np.log(reynolds), mach)
    cd = DragCoeff(reynolds[None, :], mach[:, None], T=280, TW=280,
                   gamma=1.4, model="all_regime")
    cd = np.clip(cd, 0, 5)
    with plt.rc_context({
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
    }):
        fig, ax = plt.subplots(figsize=set_size(426.79135, fraction=0.5))
        pcm = ax.pcolormesh(
            x, y, cd, cmap="magma", norm=Normalize(vmin=1, vmax=np.nanmax(cd)),
            shading="auto",
        )
        ax.set_xlim(0, np.log(1e6))
        ax.set_ylim(0, 4)
        ax.set_xlabel("Log(Reynolds Number)", fontsize=9)
        ax.set_ylabel("Mach Number", fontsize=9)
        ax.set_title(r"Coefficient of Drag ($C_d$)", fontsize=9)
        colorbar = fig.colorbar(pcm, ax=ax)
        colorbar.set_label(r"$C_d$", fontsize=9)
        save(fig, output_dir, f"Figure1_CoefficientOfDrag{version}", tight=True)


def velocity_curve(profile):
    sphere = build_super_soaker_case(
        profile, n_spheres=2, truth_drag_model="independent_truth",
        truth_force_model="independent_truth",
    )[0]
    frame = sphere.result
    mask = np.isfinite(frame["t_elapsed"]) & np.isfinite(frame["h_km"])
    time = frame.loc[mask, "t_elapsed"].to_numpy(float)
    altitude = frame.loc[mask, "h_km"].to_numpy(float)
    speed = relative_speed(frame.loc[mask]).astype(float)
    t_plot = np.arange(0.0, 301.0, 1.0)
    return {
        "time": t_plot,
        "altitude": np.interp(t_plot, time, altitude),
        "speed": np.interp(t_plot, time, speed),
    }


def make_velocity_figure(output_dir, version):
    curves = [("SS", velocity_curve(SUPER_PROFILE), CB["blue"]),
              ("AJ", velocity_curve(AURORAL_PROFILE), CB["orange"])]
    ymax = max(2.5, 1.03 * max(np.nanmax(curve["speed"]) for _, curve, _ in curves))
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        handles = []
        for label, curve, color in curves:
            (line,) = ax.plot(curve["time"], curve["speed"], color=color, lw=2.4,
                              label=label, solid_capstyle="round")
            handles.append(line)
        ax.set_xlim(0, 300)
        ax.set_ylim(-0.03, ymax)
        ax.set_xlabel("Time Elapsed [s]")
        ax.set_ylabel("Relative Speed [km/s]")
        ax.set_title("Relative Sphere Speed vs Time and Altitude", pad=6)
        ax.grid(True, color="0.75", linewidth=1.2, alpha=0.9)
        top = ax.twiny()
        top.set_xlim(ax.get_xlim())
        ticks = np.arange(0, 301, 50, dtype=float)
        top.set_xticks(ticks)
        top.set_xticklabels([
            f"{np.interp(tick, curves[0][1]['time'], curves[0][1]['altitude']):.1f}"
            for tick in ticks
        ])
        top.set_xlabel("Altitude (km)", labelpad=10)
        formula = (
            r"$|\vec{v}_{rel}| = |\vec{v}_{sphere} - \vec{u}_{neutral}| = "
            r"\sqrt{(v_E-U)^2 + (v_N-V)^2 + (v_U-W)^2}$"
        )
        ax.text(0.03, 0.08, formula, transform=ax.transAxes, fontsize=10.5,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor="0.7", alpha=0.92))
        ax.legend(handles=handles, loc="upper right", frameon=False)
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.14, top=0.82)
        save(fig, output_dir, f"Figure2_RelativeVelocityVsTimeAndAltitude{version}")


def target_panel(spheres, result, altitude, rho_grid, wu_grid):
    samples = samples_at_common_time(spheres, altitude)
    biases = np.array([
        [result.get(f"retrieved_accel_bias_ecef_{axis}_s{i + 1}", 0.0)
         for axis in ("x", "y", "z")]
        for i in range(len(samples))
    ])
    scales = np.array([
        result.get(f"retrieved_cda_scale_s{i + 1}", 1.0)
        for i in range(len(samples))
    ])
    objective = np.empty((len(wu_grid), len(rho_grid)))
    for row, wu in enumerate(wu_grid):
        wind = np.array([result["retrieved_wE"], result["retrieved_wN"], wu])
        for column, rho in enumerate(rho_grid):
            residuals = []
            for sphere_i, sample in enumerate(samples):
                raw = joint_force_residual(
                    sample, rho, wind, "all_regime", output_frame="ecef",
                    cda_scale=scales[sphere_i],
                ) - biases[sphere_i]
                residuals.extend(raw / sample.specific_force_sigma_m_s2)
            objective[row, column] = np.sum(np.square(residuals))
    truth = spheres[0].result.iloc[_nearest_alt_index(spheres[0], altitude)]
    minimum = np.unravel_index(np.nanargmin(objective), objective.shape)
    return {
        "altitude": altitude,
        "objective": objective,
        "truth_rho": float(truth["rho"]),
        "truth_wu": float(truth["Wwind"]),
        "min_rho": float(rho_grid[minimum[1]]),
        "min_wu": float(wu_grid[minimum[0]]),
    }


def make_target_figure(details, runs, output_dir, version):
    profile, seed = representative_plot_seed(details)
    spheres = reconstruct_nominal_measurements(seed, vertical_wind_m_s=0.0)
    altitudes = [200.0, 150.0, 100.0]
    truth_rho = [
        float(spheres[0].result.iloc[_nearest_alt_index(spheres[0], altitude)]["rho"])
        for altitude in altitudes
    ]
    rho_grid = np.logspace(
        np.floor(np.log10(min(truth_rho))) - 1,
        np.ceil(np.log10(max(truth_rho))) + 1,
        150,
    )
    wu_grid = np.linspace(0.0, 30.0, 90)
    panels = []
    for altitude in altitudes:
        result = profile.iloc[int(np.nanargmin(np.abs(profile["alt_km"] - altitude)))]
        panels.append(target_panel(spheres, result, altitude, rho_grid, wu_grid))
    positive = np.concatenate([
        panel["objective"][np.isfinite(panel["objective"]) & (panel["objective"] > 0)]
        for panel in panels
    ])
    norm = LogNorm(vmin=max(float(np.nanmin(positive)), 1e-6),
                   vmax=float(np.nanmax(positive)))
    x, y = np.meshgrid(rho_grid, wu_grid)
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 6.0), sharex=True)
    for ax, panel in zip(axes, panels):
        pcm = ax.pcolormesh(x, y, panel["objective"], shading="auto",
                            cmap="viridis", norm=norm)
        ax.set_xscale("log")
        ax.set_ylim(0, 30)
        ax.set_ylabel(f"{panel['altitude']:.0f} km\n$w_U$ [m/s]")
        ax.axvline(panel["truth_rho"], color="red", ls="--", lw=2.0)
        ax.axhline(panel["truth_wu"], color="red", ls="--", lw=2.0)
        ax.plot(panel["min_rho"], panel["min_wu"], "o", color="red",
                mec="black", mew=0.6, ms=5)
        colorbar = fig.colorbar(pcm, ax=ax, pad=0.02)
        colorbar.set_label(r"$J(\rho, w_U)$")
        ax.grid(True, color="0.8", lw=0.6, alpha=0.7)
    axes[0].set_title(r"Minimization function [$J(\rho, w_U)$]")
    axes[-1].set_xlabel(r"$\rho$ [kg/m$^3$]")
    fig.tight_layout()
    save(fig, output_dir, f"Figure3_TargetFunctionAltitudes{version}", tight=True)


def position_error(profile):
    columns = [name for name in profile.columns if name.startswith("nav_position_error_m_s")]
    return profile[columns].median(axis=1).to_numpy(float)


def make_profile_figure(details, runs, mission, number, output_dir, version):
    profile, _ = representative_plot_seed(details)
    profile = profile.sort_values("alt_km")
    altitude = profile["alt_km"].to_numpy(float)
    displacement = position_error(profile)
    retrieved_rho = profile["retrieved_rho"].to_numpy(float)
    truth_rho = profile["truth_rho"].to_numpy(float)
    rho_deviation = np.abs(retrieved_rho - truth_rho)
    wind_error = profile["horizontal_wind_vector_error_m_s"].to_numpy(float)
    mean_position = float(np.nanmean(displacement))
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 4, figsize=(8.5, 3.9), sharey=True)
        ax_a, ax_b, ax_c, ax_d = axes
        ylim = (PLOT_ALTITUDE_MIN_KM, PLOT_ALTITUDE_MAX_KM)
        ax_a.plot(displacement, altitude, color=CB["black"], lw=1.7,
                  label=r"$\delta_{pos}$")
        ax_a.axvline(mean_position, color=CB["vermillion"], lw=1.8,
                     label=rf"$|\delta_{{pos}}|$ = {mean_position:.2f} m")
        ax_a.set_xlim(0, max(1.0, 1.15 * float(np.nanmax(displacement))))
        ax_a.set_ylabel("Altitude [km]")
        ax_a.set_xlabel("Displacement [m]")
        ax_a.set_title("(a) Deviation from True Trajectory")
        style_legend(ax_a.legend(loc="upper right", handlelength=1.2,
                                 fancybox=False, frameon=True))
        floor = 1e-16
        ax_b.plot(np.log10(np.clip(retrieved_rho, floor, None)), altitude,
                  color=CB["blue"], lw=2.0, label=r"$\rho_{ret}$")
        ax_b.plot(np.log10(np.clip(truth_rho, floor, None)), altitude,
                  color=CB["vermillion"], lw=1.8, ls="--", label=r"$\rho_{mod}$")
        ax_b.plot(np.log10(np.clip(rho_deviation, floor, None)), altitude,
                  color=CB["black"], lw=1.5, label=r"$\delta$")
        ax_b.set_xlabel(r"Log$_{10}$(Density [kg m$^{-3}$])")
        ax_b.set_title("(b) Density Retrieval")
        style_legend(ax_b.legend(loc="upper right", handlelength=1.2,
                                 fancybox=False, frameon=True))
        ax_c.plot(profile["retrieved_wE"], altitude, color=CB["blue"], lw=1.9,
                  label=r"$u_{ret}$")
        ax_c.plot(profile["truth_wE"], altitude, color=CB["sky"], lw=1.8,
                  ls="--", label=r"$u_{mod}$")
        ax_c.plot(profile["retrieved_wN"], altitude, color=CB["green"], lw=1.9,
                  label=r"$v_{ret}$")
        ax_c.plot(profile["truth_wN"], altitude, color=CB["orange"], lw=1.8,
                  ls="--", label=r"$v_{mod}$")
        ax_c.set_xlim(-300, 300)
        ax_c.set_xlabel(r"Wind Speed [m s$^{-1}$]")
        ax_c.set_title("(c) Neutral Winds")
        style_legend(ax_c.legend(loc="upper right", handlelength=1.2,
                                 fancybox=False, frameon=True))
        ax_d.plot(wind_error, altitude, color=CB["black"], lw=1.8,
                  label=r"$\delta U$")
        add_wind_band_summary(ax_d, altitude, wind_error)
        ax_d.set_xlim(0, max(25, 1.15 * float(np.nanmax(wind_error))))
        ax_d.set_xlabel(r"Wind Difference [m s$^{-1}$]")
        ax_d.set_title("(d) Wind Difference Summary")
        style_legend(ax_d.legend(loc="upper right", handlelength=1.2,
                                 fancybox=False, frameon=True))
        for ax in axes:
            ax.grid(True, color="0.82", linewidth=0.8, alpha=0.85)
            ax.set_ylim(*ylim)
        fig.suptitle(
            f"{mission} Single-Profile Retrieval with Position Uncertainty",
            y=0.955, fontsize=12,
        )
        fig.subplots_adjust(left=0.075, right=0.995, bottom=0.17, top=0.86,
                            wspace=0.18)
        stem_mission = mission.replace(" ", "")
        save(fig, output_dir,
             f"Figure{number}_{stem_mission}SingleProfileRetrieval{version}")


def make_ensemble_figure(waccm_dir, output_dir, version):
    detail = pd.read_csv(waccm_dir / "retrieval_metrics_by_altitude.csv")
    require_osse_coverage(detail, "WACCM-X subset")
    detail = restrict_to_plot_altitudes(detail)
    count = detail["profile_index"].nunique()
    grouped = detail.groupby("alt_km")
    mean = grouped[[
        "retrieved_rho", "truth_rho", "retrieved_wE", "truth_wE",
        "retrieved_wN", "truth_wN", "horizontal_wind_vector_error_m_s",
    ]].mean()
    altitude = mean.index.to_numpy(float)
    wind_error = mean["horizontal_wind_vector_error_m_s"].to_numpy(float)
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.6), sharey=True)
        ax_a, ax_b, ax_c = axes
        floor = 1e-16
        rho_dev = np.abs(mean["retrieved_rho"] - mean["truth_rho"])
        ax_a.plot(np.log10(np.clip(mean["retrieved_rho"], floor, None)), altitude,
                  color=CB["blue"], lw=2.0, label=r"$\rho_{ret}$")
        ax_a.plot(np.log10(np.clip(mean["truth_rho"], floor, None)), altitude,
                  color=CB["vermillion"], lw=1.8, ls="--", label=r"$\rho_{mod}$")
        ax_a.plot(np.log10(np.clip(rho_dev, floor, None)), altitude,
                  color=CB["black"], lw=1.5, label=r"$\delta$")
        ax_a.set_ylabel("Altitude [km]")
        ax_a.set_xlabel(r"Log$_{10}$(Density [kg m$^{-3}$])")
        ax_a.set_title("(a) Density Retrieval")
        style_legend(ax_a.legend(loc="upper right", handlelength=1.2,
                                 fancybox=False, frameon=True))
        ax_b.plot(mean["retrieved_wE"], altitude, color=CB["blue"], lw=1.9,
                  label=r"$u_{ret}$")
        ax_b.plot(mean["truth_wE"], altitude, color=CB["sky"], lw=1.8,
                  ls="--", label=r"$u_{mod}$")
        ax_b.plot(mean["retrieved_wN"], altitude, color=CB["green"], lw=1.9,
                  label=r"$v_{ret}$")
        ax_b.plot(mean["truth_wN"], altitude, color=CB["orange"], lw=1.8,
                  ls="--", label=r"$v_{mod}$")
        ax_b.set_xlim(-300, 300)
        ax_b.set_xlabel(r"Wind Speed [m s$^{-1}$]")
        ax_b.set_title("(b) Neutral Winds")
        style_legend(ax_b.legend(loc="upper right", handlelength=1.2,
                                 fancybox=False, frameon=True))
        ax_c.plot(wind_error, altitude, color=CB["black"], lw=1.8,
                  label=r"$\delta U$")
        add_wind_band_summary(ax_c, altitude, wind_error)
        ax_c.set_xlim(0, max(25, 1.15 * float(np.nanmax(wind_error))))
        ax_c.set_xlabel(r"Wind Difference [m s$^{-1}$]")
        ax_c.set_title("(c) Wind Difference Summary")
        ax_c.text(1.05, 0.5, f"{count} WACCM-X profiles", transform=ax_c.transAxes,
                  ha="center", va="center", rotation=90, fontsize=8.5,
                  clip_on=False, bbox=dict(facecolor="white", alpha=0.8))
        style_legend(ax_c.legend(loc="upper right", handlelength=1.2,
                                 fancybox=False, frameon=True))
        for ax in axes:
            ax.grid(True, color="0.82", linewidth=0.8, alpha=0.85)
            ax.set_ylim(PLOT_ALTITUDE_MIN_KM, PLOT_ALTITUDE_MAX_KM)
        fig.suptitle("Ensemble Retrieval Summary from WACCM-X Profiles",
                     y=0.955, fontsize=12)
        fig.subplots_adjust(left=0.08, right=0.94, bottom=0.18, top=0.86,
                            wspace=0.18)
        save(fig, output_dir, f"Figure6_EnsembleRetrieval{version}", tight=True)


def median_profile(frame):
    return frame.groupby("alt_km")[[
        "horizontal_wind_vector_error_m_s", "density_abs_error_pct",
    ]].median().reset_index()


def vertical_wind_control_summary(control_dir):
    """Load the matched 80--200-km free/fixed-w control for provenance."""
    rows = {}
    for mode in ("free", "fixed_zero"):
        frame = pd.read_csv(control_dir / mode / "retrieval_metrics_by_run.csv")
        if len(frame) != 1:
            raise ValueError(
                f"Expected one {mode} vertical-wind control run, found {len(frame)}"
            )
        row = frame.iloc[0]
        rows[mode] = {
            "seed": int(row["seed"]),
            "horizontal_wind_mean_error_m_s": float(
                row["horizontal_wind_mean_error_m_s"]
            ),
            "density_median_abs_error_pct": float(
                row["density_median_abs_error_pct"]
            ),
            "horizontal_wind_posterior_sigma_m_s": float(
                row["horizontal_wind_posterior_sigma_m_s_median"]
            ),
            "density_posterior_relative_sigma_pct": float(
                row["density_posterior_relative_sigma_pct_median"]
            ),
            "scientific_valid_fraction": float(row["scientific_valid_fraction"]),
        }
    free = rows["free"]
    fixed = rows["fixed_zero"]
    rows["relative_reduction_pct"] = {
        "horizontal_wind_mean_error": 100.0 * (
            free["horizontal_wind_mean_error_m_s"]
            - fixed["horizontal_wind_mean_error_m_s"]
        ) / free["horizontal_wind_mean_error_m_s"],
        "density_median_abs_error": 100.0 * (
            free["density_median_abs_error_pct"]
            - fixed["density_median_abs_error_pct"]
        ) / free["density_median_abs_error_pct"],
    }
    return rows


def make_navigation_figure(super_details, gnss_dir, output_dir, version):
    gnss = pd.read_csv(gnss_dir / "retrieval_metrics_by_altitude.csv")
    hybrid = super_details[super_details["case"] == "nominal_hybrid_control"]
    if hybrid.empty:
        legacy_controls = pd.read_csv(
            LEGACY_ACCELEROMETER_CONTROLS / "retrieval_metrics_by_altitude.csv"
        )
        hybrid = legacy_controls[
            legacy_controls["case"] == "nominal_hybrid_control"
        ]
    cases = [
        ("GNSS only", median_profile(gnss[gnss["case"] == "nominal"]),
         CB["vermillion"]),
        ("GNSS + IMU position proxy", median_profile(hybrid), CB["blue"]),
        ("Measured accel stress test", median_profile(super_details[
            super_details["case"] == "nominal"]), CB["green"]),
    ]
    with plt.rc_context(SENSITIVITY_RC):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), sharey=True)
        for label, profile, color in cases:
            profile = restrict_to_plot_altitudes(profile)
            axes[0].semilogx(
                np.clip(profile["horizontal_wind_vector_error_m_s"], 1e-3, None),
                profile["alt_km"], color=color, lw=2.0, label=label,
            )
            axes[1].semilogx(
                np.clip(profile["density_abs_error_pct"], 1e-3, None),
                profile["alt_km"], color=color, lw=2.0, label=label,
            )
        axes[0].set_xlabel(r"Horizontal wind error [m s$^{-1}$]")
        axes[0].set_ylabel("Altitude [km]")
        axes[0].set_title("(a) Wind Retrieval")
        axes[0].grid(True, alpha=0.25)
        style_legend(axes[0].legend(loc="best", fancybox=False, frameon=True),
                     alpha=0.9)
        axes[1].set_xlabel("Density absolute error [%]")
        axes[1].set_title("(b) Density Retrieval")
        axes[1].grid(True, which="both", alpha=0.25)
        axes[1].set_ylim(PLOT_ALTITUDE_MIN_KM, PLOT_ALTITUDE_MAX_KM)
        fig.suptitle("Super Soaker Navigation Error Budget Sensitivity", y=1.02)
        fig.tight_layout()
        save(fig, output_dir, f"Figure7_IMU_GNSS_Improvement{version}", tight=True)


def make_shape_figure(super_details, output_dir, version):
    cases = [
        ("Perfect sphere", "nominal", CB["green"]),
        ("10% CdA bias, sphere assumed", "common_cda_plus10pct", CB["purple"]),
    ]
    with plt.rc_context(SENSITIVITY_RC):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), sharey=True)
        for label, case, color in cases:
            profile = median_profile(super_details[super_details["case"] == case])
            profile = restrict_to_plot_altitudes(profile)
            axes[0].semilogx(
                np.clip(profile["horizontal_wind_vector_error_m_s"], 1e-3, None),
                profile["alt_km"], color=color, lw=2.0, label=label,
            )
            axes[1].semilogx(
                np.clip(profile["density_abs_error_pct"], 1e-3, None),
                profile["alt_km"], color=color, lw=2.0, label=label,
            )
        axes[0].set_xlabel(r"Horizontal wind error [m s$^{-1}$]")
        axes[0].set_ylabel("Altitude [km]")
        axes[0].set_title("(a) Wind Retrieval")
        axes[0].grid(True, alpha=0.25)
        style_legend(axes[0].legend(loc="best", fancybox=False, frameon=True),
                     alpha=0.9)
        axes[1].set_xlabel("Density absolute error [%]")
        axes[1].set_title("(b) Density Retrieval")
        axes[1].grid(True, which="both", alpha=0.25)
        axes[1].set_ylim(PLOT_ALTITUDE_MIN_KM, PLOT_ALTITUDE_MAX_KM)
        fig.suptitle("Super Soaker Shape-Assumption Sensitivity", y=1.02)
        fig.tight_layout()
        save(fig, output_dir, f"Figure8_DeflationSensitivity{version}", tight=True)


def main(argv=None):
    args = parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    super_details, super_runs = load_validation(args.super_dir)
    auroral_details, auroral_runs = load_validation(args.auroral_dir)
    require_osse_coverage(super_details, "Super Soaker")
    require_osse_coverage(auroral_details, "Auroral Jets")
    write_altitude_band_metrics(
        super_details,
        auroral_details,
        args.waccm_dir,
        args.historical_dir,
        args.output_dir,
        plot_altitude_max_km=PLOT_ALTITUDE_MAX_KM,
    )
    make_drag_figure(args.output_dir, args.version)
    make_velocity_figure(args.output_dir, args.version)
    make_target_figure(super_details, super_runs, args.output_dir, args.version)
    make_profile_figure(super_details, super_runs, "Super Soaker", 4,
                        args.output_dir, args.version)
    make_profile_figure(auroral_details, auroral_runs, "Auroral Jets", 5,
                        args.output_dir, args.version)
    make_ensemble_figure(args.waccm_dir, args.output_dir, args.version)
    make_navigation_figure(super_details, args.gnss_dir, args.output_dir,
                           args.version)
    make_shape_figure(super_details, args.output_dir, args.version)
    manifest = {
        "version": args.version,
        "reference_directory": str(
            args.reference_dir
        ),
        "reference_directory_modified": False,
        "layout_policy": "submitted figure layouts reproduced; only hardened results substituted",
        "measurement_path": "GNSS velocity plus six distributed accelerometer triads",
        "truth_drag_model": "independent_truth",
        "retrieval_drag_model": "all_regime",
        "osse_plot_altitude_min_km": 50.0,
        "osse_input_altitude_max_km": 350.0,
        "osse_plot_altitude_max_km": PLOT_ALTITUDE_MAX_KM,
        "display_axis_altitude_min_km": PLOT_ALTITUDE_MIN_KM,
        "display_axis_altitude_max_km": PLOT_ALTITUDE_MAX_KM,
        "plot_altitude_cap_rationale": (
            "Retrieval rows above 250 km remain in the archived OSSE tables but are "
            "omitted from publication figures because weak drag produces errors too "
            "large to be scientifically useful."
        ),
        "wind_difference_summary_bands_km": [
            [low, high] for low, high in WIND_SUMMARY_BANDS_KM
        ],
        "super_soaker_tma_profile_top_km": tma_profile_top_km(SUPER_PROFILE),
        "auroral_jets_tma_profile_top_km": tma_profile_top_km(AURORAL_PROFILE),
        "above_90_km_validation_scope": "OSSE only",
        "vertical_wind_policy": "retrieved below 80 km; fixed to 0 m/s at and above 80 km",
        "vertical_wind_claim_scope": (
            "Vertical wind is diagnostic only below 80 km and is not a retrieved "
            "science product at or above 80 km."
        ),
        "science_targets_at_or_above_80_km": [
            "neutral_density", "eastward_wind", "northward_wind"
        ],
        "super_soaker_auroral_jets_background": (
            "TMA horizontal winds within profile support, smoothly blended over "
            "30 km to HWM14 outside it; MSIS supplies density and temperature."
        ),
        "waccm_x_background": (
            "Native stored WACCM-X density and three-component winds over 50-350 km; "
            "no HWM14/MSIS edge fill."
        ),
        "figure7_coverage_note": (
            "Measured-accelerometer input spans 50-350 km and is displayed over "
            "50-250 km. GNSS-only and integrated-position hybrid controls are legacy "
            "100-200 km results because full-range trajectory-derived acceleration "
            "controls fail at the release boundary."
        ),
        "vertical_wind_policy_control": {
            "description": (
                "Matched one-seed 80-200 km control; all settings are identical "
                "except free versus fixed-zero vertical wind."
            ),
            "results": vertical_wind_control_summary(
                args.vertical_wind_control_dir
            ),
        },
        "scientific_validity_note": (
            "All rows are plotted, including rows failing posterior observability gates; "
            "see altitude_band_metrics.csv."
        ),
        "generated_files": sorted(
            path.name for path in args.output_dir.glob(f"*{args.version}.*")
        ),
    }
    (args.output_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
