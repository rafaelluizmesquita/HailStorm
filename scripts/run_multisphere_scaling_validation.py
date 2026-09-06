#!/usr/bin/env python3
"""Quantify the marginal retrieval value of each additional falling sphere."""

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

from scripts.run_second_review_validation import (
    DEFAULT_PROFILE,
    apply_navigation_model,
    build_super_soaker_case,
    nominal_area_to_mass_ratios,
    retrieve_and_score,
)
from src.batch_inversion import sphere_pair_count


DEFAULT_OUTPUT = REPO_ROOT / "outputs/multisphere_scaling_v2"


def parser():
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    out.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    out.add_argument("--max-spheres", type=int, default=10)
    out.add_argument("--seed", type=int, default=20260904)
    out.add_argument("--position-uncertainty-m", type=float, default=0.2)
    out.add_argument("--relative-position-uncertainty-m", type=float, default=0.02)
    out.add_argument("--alt-min", type=float, default=100.0)
    out.add_argument("--alt-max", type=float, default=200.0)
    out.add_argument("--alt-step", type=float, default=10.0)
    return out


def main(argv=None):
    args = parser().parse_args(argv)
    if args.max_spheres < 2:
        raise ValueError("--max-spheres must be at least 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    altitudes = np.arange(
        args.alt_max, args.alt_min - 0.5 * args.alt_step, -args.alt_step
    )
    base = build_super_soaker_case(
        args.profile,
        n_spheres=args.max_spheres,
        forward_timestep_s=0.1,
    )
    observed = apply_navigation_model(
        base,
        uncertainty_m=args.position_uncertainty_m,
        seed=args.seed,
        savgol_window=11,
        tracking_mode="differential",
        relative_uncertainty_m=args.relative_position_uncertainty_m,
        averaging_window_points=11,
        differentiation_method="adaptive_savgol",
    )

    summaries = []
    details = []
    previous_horizontal = np.nan
    previous_density = np.nan
    for n_spheres in range(2, args.max_spheres + 1):
        scored = retrieve_and_score(
            observed[:n_spheres],
            altitudes,
            "nominal",
            args.seed,
            args.position_uncertainty_m,
            np.ones(n_spheres),
            True,
            retrieval_mode="batch",
            tracking_mode="differential",
            variable_mode="joint",
        )
        scored["n_spheres_scaling"] = n_spheres
        details.append(scored)
        horizontal = float(scored["horizontal_wind_vector_error_m_s"].mean())
        density = float(scored["density_abs_error_pct"].median())
        vertical = float(np.sqrt(np.mean(scored["vertical_wind_abs_error_m_s"] ** 2)))
        summary = {
            "n_spheres": n_spheres,
            "n_pairs": sphere_pair_count(n_spheres),
            "n_independent_differential_modes": n_spheres - 1,
            "horizontal_wind_mean_vector_error_m_s": horizontal,
            "density_median_abs_error_pct": density,
            "vertical_wind_rmse_m_s": vertical,
            "horizontal_error_improvement_from_previous_pct": (
                100.0 * (previous_horizontal - horizontal) / previous_horizontal
                if np.isfinite(previous_horizontal) else np.nan
            ),
            "density_error_improvement_from_previous_pct": (
                100.0 * (previous_density - density) / previous_density
                if np.isfinite(previous_density) else np.nan
            ),
            "area_to_mass_ratios_m2_kg": nominal_area_to_mass_ratios(
                n_spheres
            ).tolist(),
        }
        summaries.append(summary)
        previous_horizontal, previous_density = horizontal, density
        print(json.dumps(summary, sort_keys=True), flush=True)

    summary_df = pd.DataFrame(summaries)
    detail_df = pd.concat(details, ignore_index=True)
    summary_df.to_csv(args.output_dir / "marginal_improvement_by_sphere.csv", index=False)
    detail_df.to_csv(args.output_dir / "metrics_by_altitude_and_sphere_count.csv", index=False)
    metadata = {
        "retrieval_mode": "batch",
        "tracking_mode": "differential",
        "variable_mode": "joint",
        "batch_observable": "integrated_position",
        "forward_timestep_s": 0.1,
        "position_uncertainty_common_m": args.position_uncertainty_m,
        "position_uncertainty_relative_m": args.relative_position_uncertainty_m,
        "seed": args.seed,
        "altitudes_km": altitudes.tolist(),
        "sphere_design_constraint": "A/m stays inside submitted 1-kg to 2-kg, 0.5-m-radius envelope",
        "pair_count_is_not_independent_sample_count": True,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    axes[0].plot(summary_df.n_spheres, summary_df.horizontal_wind_mean_vector_error_m_s,
                 marker="o")
    axes[0].set_ylabel("Mean horizontal error [m/s]")
    axes[1].plot(summary_df.n_spheres, summary_df.density_median_abs_error_pct,
                 marker="o", color="#D55E00")
    axes[1].set_ylabel("Median density error [%]")
    axes[2].plot(summary_df.n_spheres, summary_df.n_pairs, marker="o", label="all pairs")
    axes[2].plot(summary_df.n_spheres, summary_df.n_independent_differential_modes,
                 marker="s", label="independent modes")
    axes[2].set_ylabel("Tracking combinations")
    axes[2].legend(frameon=False)
    for axis in axes:
        axis.set_xlabel("Number of spheres")
        axis.grid(alpha=0.25)
    fig.suptitle("Multi-sphere marginal retrieval performance (V2)")
    fig.tight_layout()
    fig.savefig(args.output_dir / "Multisphere_Marginal_Improvement_V2.png", dpi=200)
    fig.savefig(args.output_dir / "Multisphere_Marginal_Improvement_V2.pdf")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
