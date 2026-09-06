#!/usr/bin/env python3
"""Benchmark single-sphere wind/density retrieval against NASA SP-219.

NASA SP-219 publishes measurement-level performance from 1968 Wallops
sphere/grenade and sphere/pitot comparisons but not the underlying radar
observations.  This script therefore reproduces the published *performance
benchmark* with an independent-truth OSSE; it does not claim raw-flight data
reprocessing.  Following the historical single-sphere reduction, vertical
wind is explicitly fixed to zero.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_hardware_design_study import (
    inject_direct_velocity,
    inject_specific_force,
    score_retrieval,
)
from scripts.run_second_review_validation import (
    DEFAULT_PROFILE,
    apply_navigation_model,
    build_super_soaker_case,
)


DEFAULT_BENCHMARK = (
    REPO_ROOT / "data/validation/nasa_sp219_falling_sphere_performance.csv"
)
DEFAULT_OUTPUT = REPO_ROOT / "outputs/historical_single_sphere_benchmark_v5"
COLORS = {
    "batch_accelerometer": "#0072B2",
    "pointwise_accelerometer": "#009E73",
    "batch_gnss_integrated_position": "#D55E00",
}
LABELS = {
    "batch_accelerometer": "Batch: GNSS velocity + accelerometers",
    "pointwise_accelerometer": "Pointwise: GNSS velocity + accelerometers",
    "batch_gnss_integrated_position": "Batch: GNSS position only",
}


def parser():
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    out.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    out.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    out.add_argument(
        "--seeds", default="20260904,20260905,20260906,20260907,20260908"
    )
    out.add_argument("--alt-min", type=float, default=40.0)
    out.add_argument("--alt-max", type=float, default=200.0)
    out.add_argument("--alt-step", type=float, default=2.5)
    out.add_argument("--n-triads", type=int, default=6)
    return out


def save(fig, output_dir, stem):
    fig.savefig(output_dir / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(output_dir / f"{stem}.pdf", facecolor="white")
    plt.close(fig)


def main(argv=None):
    args = parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    altitudes = np.arange(args.alt_max, args.alt_min - 0.5 * args.alt_step, -args.alt_step)
    benchmark = pd.read_csv(args.benchmark)
    base = build_super_soaker_case(
        args.profile,
        n_spheres=1,
        forward_timestep_s=0.1,
        truth_drag_model="independent_truth",
        truth_force_model="independent_truth",
        vertical_wind_m_s=0.0,
    )
    frames = []
    summaries = []
    for seed in seeds:
        navigation = apply_navigation_model(
            base,
            uncertainty_m=0.2,
            seed=seed,
            savgol_window=11,
            tracking_mode="absolute",
            relative_uncertainty_m=0.0,
            averaging_window_points=11,
            differentiation_method="adaptive_savgol",
        )
        measured = inject_specific_force(
            inject_direct_velocity(navigation, seed, velocity_sigma_m_s=0.02),
            seed,
            n_triads=args.n_triads,
            calibrated_bias_sigma_ug=0.2,
        )
        configurations = (
            ("batch_accelerometer", measured, "acceleration", "batch", True),
            ("pointwise_accelerometer", measured, "acceleration", "pointwise", False),
            (
                "batch_gnss_integrated_position", navigation,
                "integrated_position", "batch", False,
            ),
        )
        for name, spheres, observable, retrieval_mode, estimate_bias in configurations:
            scored = score_retrieval(
                spheres,
                altitudes,
                observable,
                "absolute",
                estimate_bias,
                accel_bias_prior_ug=0.05,
                fixed_vertical_wind_m_s=0.0,
                estimate_cda_scale=False,
                retrieval_mode=retrieval_mode,
                rho_bounds=(1.0e-14, 2.0e-2),
            )
            scored["case"] = name
            scored["seed"] = seed
            frames.append(scored)
            row = {
                "case": name,
                "seed": seed,
                "horizontal_wind_mean_error_m_s": float(
                    scored["horizontal_wind_vector_error_m_s"].mean()
                ),
                "density_median_abs_error_pct": float(
                    scored["density_abs_error_pct"].median()
                ),
                "scientific_valid_fraction": float(
                    scored["scientific_validity_flag"].mean()
                ),
                "vertical_wind_fixed_m_s": 0.0,
            }
            summaries.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)

    detail = pd.concat(frames, ignore_index=True)
    summary = pd.DataFrame(summaries)
    detail.to_csv(args.output_dir / "retrieval_metrics_by_altitude.csv", index=False)
    summary.to_csv(args.output_dir / "retrieval_metrics_by_run.csv", index=False)
    aggregate = summary.groupby("case", as_index=False).agg(
        n_runs=("seed", "count"),
        horizontal_wind_mean_error_m_s=("horizontal_wind_mean_error_m_s", "median"),
        density_median_abs_error_pct=("density_median_abs_error_pct", "median"),
        scientific_valid_fraction=("scientific_valid_fraction", "mean"),
    )
    aggregate.to_csv(args.output_dir / "metrics_by_case.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0), sharey=True)
    osse_only_floor_km = 90.0
    for axis, metric, xlabel in (
        (axes[0], "horizontal_wind_vector_error_m_s", "Horizontal-wind vector error [m/s]"),
        (axes[1], "density_abs_error_pct", "Density absolute error [%]"),
    ):
        for name in LABELS:
            if name not in set(detail["case"]):
                continue
            selected = detail[detail["case"] == name]
            profile = selected.groupby("alt_km")[metric].agg(
                median="median",
                low=lambda x: np.quantile(x, 0.1),
                high=lambda x: np.quantile(x, 0.9),
            )
            axis.plot(
                profile["median"], profile.index,
                color=COLORS[name], lw=2, label=LABELS[name],
            )
            axis.fill_betweenx(
                profile.index, profile["low"], profile["high"],
                color=COLORS[name], alpha=0.12,
            )
        benchmark_metric = (
            "horizontal_wind_difference" if metric.startswith("horizontal")
            else "density_absolute_difference"
        )
        published = benchmark[
            (benchmark["metric"] == benchmark_metric)
            & benchmark["experiment"].str.contains("1968 Wallops")
        ]
        for row_i, row in enumerate(published.itertuples(index=False)):
            center = 0.5 * (row.value_low + row.value_high)
            axis.plot(
                [center, center], [row.altitude_min_km, row.altitude_max_km],
                color="0.25", lw=4, alpha=0.55,
                label="NASA SP-219 flight benchmark" if row_i == 0 else None,
            )
            if row.value_high > row.value_low:
                axis.fill_betweenx(
                    [row.altitude_min_km, row.altitude_max_km],
                    row.value_low, row.value_high, color="0.55", alpha=0.2,
                )
        axis.set_xlabel(xlabel)
        axis.set_xscale("log")
        axis.grid(alpha=0.25)
        axis.axhline(osse_only_floor_km, color="0.3", lw=1.0, ls=":")
        axis.axhspan(
            osse_only_floor_km, float(np.max(altitudes)), color="#56B4E9", alpha=0.06
        )
        axis.set_ylim(float(np.min(altitudes)), float(np.max(altitudes)))
    axes[0].set_ylabel("Altitude [km]")
    axes[0].text(
        0.03, 0.965, "OSSE only above 90 km",
        transform=axes[0].transAxes, fontsize=8, color="#0072B2", va="top",
    )
    axes[1].legend(fontsize=7, loc="best")
    fig.suptitle(
        "Single-sphere retrieval with fixed vertical wind: "
        "OSSE versus NASA SP-219"
    )
    fig.tight_layout()
    save(fig, args.output_dir, "FigureHistoricalSingleSphereBenchmarkV5")

    metadata = {
        "source": "NASA SP-219, printed pages 230 and 294--300",
        "source_url": "https://ntrs.nasa.gov/citations/19700009265",
        "source_data_level": "published summary metrics; no raw radar observations",
        "vertical_wind_assumption_m_s": 0.0,
        "truth_drag_model": "independent_truth",
        "retrieval_drag_model": "all_regime",
        "n_spheres": 1,
        "n_accelerometer_triads": args.n_triads,
        "seeds": seeds,
        "altitudes_km": altitudes.tolist(),
        "measurement_benchmark_ceiling_km": osse_only_floor_km,
        "osse_only_range_km": [osse_only_floor_km, float(np.max(altitudes))],
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
