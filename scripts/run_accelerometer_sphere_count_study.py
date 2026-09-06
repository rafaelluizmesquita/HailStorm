#!/usr/bin/env python3
"""Quantify the marginal value of 2--10 calibrated, accelerometer-aided spheres."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_hardware_design_study import (
    DEFAULT_OUTPUT,
    inject_direct_velocity,
    inject_specific_force,
    score_retrieval,
)
from scripts.run_second_review_validation import (
    DEFAULT_PROFILE,
    apply_navigation_model,
    build_super_soaker_case,
    nominal_area_to_mass_ratios,
)
from src.batch_inversion import build_adaptive_altitude_knots, sphere_pair_count


def designs_for_count(n_spheres: int):
    area_to_mass = nominal_area_to_mass_ratios(n_spheres=n_spheres)
    area = np.pi * 0.5**2
    return [
        {"name": f"N{i + 1}", "radius_m": 0.5, "mass_kg": area / value}
        for i, value in enumerate(area_to_mass)
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", default="20260904,20260905,20260906")
    parser.add_argument("--min-spheres", type=int, default=2)
    parser.add_argument("--max-spheres", type=int, default=10)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    altitudes = build_adaptive_altitude_knots(np.arange(100.0, 252.5, 2.5))[::-1]
    rows = []
    for n_spheres in range(args.min_spheres, args.max_spheres + 1):
        designs = designs_for_count(n_spheres)
        base = build_super_soaker_case(
            args.profile, sphere_designs=designs, forward_timestep_s=0.1
        )
        for seed in seeds:
            nav = apply_navigation_model(
                base,
                uncertainty_m=0.2,
                seed=seed,
                savgol_window=11,
                tracking_mode="differential",
                relative_uncertainty_m=0.02,
                averaging_window_points=11,
                differentiation_method="adaptive_savgol",
            )
            measured = inject_specific_force(
                inject_direct_velocity(nav, seed),
                seed,
                n_triads=6,
                calibrated_bias_sigma_ug=0.2,
            )
            scored = score_retrieval(
                measured,
                altitudes,
                "acceleration",
                "absolute",
                True,
                accel_bias_prior_ug=0.05,
            )
            row = {
                "n_spheres": n_spheres,
                "n_pairs": sphere_pair_count(n_spheres),
                "n_independent_differential_modes": n_spheres - 1,
                "seed": seed,
                "horizontal_wind_mean_error_m_s": float(
                    scored.horizontal_wind_vector_error_m_s.mean()
                ),
                "density_median_abs_error_pct": float(
                    scored.density_abs_error_pct.median()
                ),
                "horizontal_wind_p95_error_m_s": float(
                    scored.horizontal_wind_vector_error_m_s.quantile(0.95)
                ),
                "optimizer_success_fraction": float(scored.optimizer_success.mean()),
                "total_sphere_mass_kg": float(sum(d["mass_kg"] for d in designs)),
                "area_to_mass_ratios_m2_kg": json.dumps(
                    [np.pi * d["radius_m"] ** 2 / d["mass_kg"] for d in designs]
                ),
            }
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    details = pd.DataFrame(rows)
    details.to_csv(args.output_dir / "sphere_count_by_seed.csv", index=False)
    summary = details.groupby("n_spheres", as_index=False).agg(
        n_pairs=("n_pairs", "first"),
        n_independent_differential_modes=("n_independent_differential_modes", "first"),
        horizontal_wind_mean_error_m_s=("horizontal_wind_mean_error_m_s", "mean"),
        horizontal_seed_std_m_s=("horizontal_wind_mean_error_m_s", "std"),
        density_median_abs_error_pct=("density_median_abs_error_pct", "mean"),
        density_seed_std_pct=("density_median_abs_error_pct", "std"),
        horizontal_wind_p95_error_m_s=("horizontal_wind_p95_error_m_s", "mean"),
        optimizer_success_fraction=("optimizer_success_fraction", "mean"),
        total_sphere_mass_kg=("total_sphere_mass_kg", "first"),
    )
    summary["horizontal_gain_from_previous_pct"] = 100.0 * (
        summary.horizontal_wind_mean_error_m_s.shift(1)
        - summary.horizontal_wind_mean_error_m_s
    ) / summary.horizontal_wind_mean_error_m_s.shift(1)
    summary["density_gain_from_previous_pct"] = 100.0 * (
        summary.density_median_abs_error_pct.shift(1)
        - summary.density_median_abs_error_pct
    ) / summary.density_median_abs_error_pct.shift(1)
    summary.to_csv(args.output_dir / "sphere_count_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    axes[0].errorbar(
        summary.n_spheres,
        summary.horizontal_wind_mean_error_m_s,
        yerr=summary.horizontal_seed_std_m_s,
        marker="o",
        capsize=3,
    )
    axes[1].errorbar(
        summary.n_spheres,
        summary.density_median_abs_error_pct,
        yerr=summary.density_seed_std_pct,
        marker="o",
        capsize=3,
        color="#D55E00",
    )
    axes[0].set_ylabel("Mean horizontal-wind error [m/s]")
    axes[1].set_ylabel("Median density error [%]")
    for axis in axes:
        axis.set_xlabel("Number of instrumented spheres")
        axis.grid(alpha=0.25)
    fig.suptitle("Accelerometer-aided sphere-count scaling (V3)")
    fig.tight_layout()
    fig.savefig(args.output_dir / "Sphere_Count_Scaling_V3.png", dpi=220)
    fig.savefig(args.output_dir / "Sphere_Count_Scaling_V3.pdf")
    plt.close(fig)
    print(summary.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
