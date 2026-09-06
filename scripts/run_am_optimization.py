#!/usr/bin/env python3
"""Fine, wide four-sphere A/m design study with explicit hardware envelopes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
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
)
from scripts.run_hardware_design_study import (
    DEFAULT_OUTPUT,
    inject_direct_velocity,
    inject_specific_force,
    score_retrieval,
)
from src.batch_inversion import build_adaptive_altitude_knots


NOMINAL_UPPER_AM = float(np.pi * 0.5**2)
DEFAULT_UPPER_AM = (
    float(np.pi * 0.4**2),
    NOMINAL_UPPER_AM,
    float(np.pi * 0.6**2),
    float(np.pi * 0.7**2),
    float(np.pi * 0.8**2),
    float(np.pi * 0.9**2),
    float(np.pi * 1.0**2),
)
DEFAULT_SPREADS = (
    1.10, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75,
    3.00, 3.25, 3.50, 3.75, 4.00, 4.25, 4.50, 4.75,
    5.00, 6.00, 8.00, 10.00, 12.00, 15.00, 20.00,
)


def _parse_floats(value):
    return tuple(float(item) for item in str(value).split(",") if item.strip())


def designs_for_range(min_am, max_am=NOMINAL_UPPER_AM):
    """Realize log-spaced A/m while preferring 1--2 kg total masses.

    Higher A/m than nominal is realized by growing the 1-kg sphere; lower A/m
    is realized by shrinking the 2-kg sphere. This exposes exactly where a
    sensitivity case leaves the submitted hardware envelope.
    """
    designs = []
    for i, target in enumerate(np.geomspace(float(min_am), float(max_am), 4), 1):
        if target > NOMINAL_UPPER_AM:
            mass = 1.0
            radius = np.sqrt(target * mass / np.pi)
        elif target < NOMINAL_UPPER_AM / 2.0:
            mass = 2.0
            radius = np.sqrt(target * mass / np.pi)
        else:
            radius = 0.5
            mass = np.pi * radius**2 / target
        designs.append({
            "name": f"O{i}",
            "radius_m": float(radius),
            "mass_kg": float(mass),
        })
    return designs


def _design_metadata(designs):
    diameters = np.asarray([2.0 * d["radius_m"] for d in designs], dtype=float)
    masses = np.asarray([d["mass_kg"] for d in designs], dtype=float)
    am_values = np.asarray([
        np.pi * d["radius_m"]**2 / d["mass_kg"] for d in designs
    ])
    submitted_feasible = bool(
        np.all((diameters >= 1.0 - 1.0e-9) & (diameters <= 1.0 + 1.0e-9))
        and np.all((masses >= 1.0 - 1.0e-9) & (masses <= 2.0 + 1.0e-9))
    )
    broad_conceivable = bool(
        np.all((diameters >= 1.0 - 1.0e-9) & (diameters <= 1.40 + 1.0e-9))
        and np.all((masses >= 1.0 - 1.0e-9) & (masses <= 2.0 + 1.0e-9))
    )
    stretch_conceivable = bool(
        np.all((diameters >= 1.0 - 1.0e-9) & (diameters <= 2.0 + 1.0e-9))
        and np.all((masses >= 1.0 - 1.0e-9) & (masses <= 2.0 + 1.0e-9))
    )
    return {
        "lower_am_m2_kg": float(am_values.min()),
        "upper_am_m2_kg": float(am_values.max()),
        "spread_factor": float(am_values.max() / am_values.min()),
        "submitted_hardware_feasible": submitted_feasible,
        "broad_hardware_conceivable": broad_conceivable,
        "stretch_hardware_conceivable": stretch_conceivable,
        "min_diameter_m": float(diameters.min()),
        "max_diameter_m": float(diameters.max()),
        "min_mass_kg": float(masses.min()),
        "max_mass_kg": float(masses.max()),
        "total_four_sphere_mass_kg": float(masses.sum()),
        "diameters_m": json.dumps(diameters.tolist()),
        "masses_kg": json.dumps(masses.tolist()),
        "am_values_m2_kg": json.dumps(am_values.tolist()),
    }


def _evaluate_design(task):
    profile, output_altitudes, upper_am, spread, seeds = task
    designs = designs_for_range(float(upper_am) / float(spread), float(upper_am))
    metadata = _design_metadata(designs)
    # Preserve the requested design-grid coordinates exactly. Recomputing the
    # ratio from floating-point geometry creates visually distinct values such
    # as 1.5 and 1.4999999999999998 when tracks are pivoted for plotting.
    metadata["upper_am_m2_kg"] = float(upper_am)
    metadata["spread_factor"] = float(spread)
    base = build_super_soaker_case(
        Path(profile), sphere_designs=designs, forward_timestep_s=0.1
    )
    rows = []
    for seed in seeds:
        nav = apply_navigation_model(
            base,
            uncertainty_m=0.2,
            seed=int(seed),
            savgol_window=11,
            tracking_mode="differential",
            relative_uncertainty_m=0.02,
            averaging_window_points=11,
            differentiation_method="adaptive_savgol",
        )
        observed = inject_specific_force(
            inject_direct_velocity(nav, int(seed)),
            int(seed),
            n_triads=6,
            calibrated_bias_sigma_ug=0.2,
        )
        scored = score_retrieval(
            observed,
            np.asarray(output_altitudes, dtype=float),
            "acceleration",
            "absolute",
            True,
            accel_bias_prior_ug=0.05,
        )
        primary = scored[(scored.alt_km >= 100.0) & (scored.alt_km <= 200.0)]
        upper = scored[(scored.alt_km > 200.0) & (scored.alt_km <= 250.0)]
        rows.append({
            **metadata,
            "seed": int(seed),
            "horizontal_mean_100_200_m_s": float(
                primary.horizontal_wind_vector_error_m_s.mean()
            ),
            "horizontal_p95_100_200_m_s": float(
                primary.horizontal_wind_vector_error_m_s.quantile(0.95)
            ),
            "density_median_100_200_pct": float(
                primary.density_abs_error_pct.median()
            ),
            "horizontal_mean_200_250_m_s": float(
                upper.horizontal_wind_vector_error_m_s.mean()
            ),
            "density_median_200_250_pct": float(
                upper.density_abs_error_pct.median()
            ),
            "optimizer_success_fraction": float(scored.optimizer_success.mean()),
        })
    return rows


def _plot(summary, details, output_dir):
    summary = summary.copy()
    details = details.copy()
    summary["spread_factor"] = summary.spread_factor.round(8)
    details["spread_factor"] = details.spread_factor.round(8)
    validation_paths = sorted(
        output_dir.glob("am_*validation*/am_optimization_summary.csv")
    )
    validation = (
        pd.concat((pd.read_csv(path) for path in validation_paths), ignore_index=True)
        if validation_paths else pd.DataFrame()
    )
    if not validation.empty:
        validation["spread_factor"] = validation.spread_factor.round(8)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))
    screening_seed = int(details.seed.min())
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, summary.upper_am_m2_kg.nunique()))
    for color, (upper_am, group) in zip(
        colors, summary.groupby("upper_am_m2_kg", sort=True)
    ):
        group = group.sort_values("spread_factor")
        upper_design = designs_for_range(
            float(upper_am) / float(group.spread_factor.iloc[0]), float(upper_am)
        )[-1]
        label = (
            f"upper A/m={upper_am:.3f} "
            f"({2.0 * upper_design['radius_m']:.1f}-m, "
            f"{upper_design['mass_kg']:.2g}-kg sphere)"
        )
        axes[0].plot(group.spread_factor, group.horizontal_mean_100_200_m_s,
                     marker="o", ms=3, color=color, label=label)
        axes[1].plot(group.spread_factor, group.density_median_100_200_pct,
                     marker="o", ms=3, color=color, label=label)
    nominal = summary[np.isclose(summary.upper_am_m2_kg, NOMINAL_UPPER_AM)].sort_values(
        "spread_factor"
    )
    axes[0].errorbar(
        nominal.spread_factor,
        nominal.horizontal_mean_100_200_m_s,
        yerr=nominal.horizontal_seed_std_100_200_m_s.fillna(0.0),
        color="black", linewidth=1.2, capsize=2, alpha=0.8,
        label="nominal upper A/m, three-seed mean",
    )
    if not validation.empty:
        validation = validation.sort_values(["upper_am_m2_kg", "spread_factor"])
        for axis, metric, uncertainty in (
            (axes[0], "horizontal_mean_100_200_m_s", "horizontal_seed_std_100_200_m_s"),
            (axes[1], "density_median_100_200_pct", "density_seed_std_100_200_pct"),
        ):
            axis.errorbar(
                validation.spread_factor,
                validation[metric],
                yerr=validation[uncertainty].fillna(0.0),
                linestyle="none", marker="D", ms=4.5, mfc="white", mec="black",
                ecolor="black", elinewidth=0.8, capsize=2, zorder=8,
                label="selected broad-envelope cases, three-seed mean",
            )
    axes[1].errorbar(
        nominal.spread_factor,
        nominal.density_median_100_200_pct,
        yerr=nominal.density_seed_std_100_200_pct.fillna(0.0),
        color="black", linewidth=1.2, capsize=2, alpha=0.8,
        label="nominal upper A/m, three-seed mean",
    )
    axes[0].set_ylabel("Mean horizontal-wind error [m/s]")
    axes[1].set_ylabel("Median density error [%]")
    for axis in axes:
        axis.axvspan(1.0, 2.0, color="#009E73", alpha=0.10,
                    label="1.0-m submitted-design spread range")
        axis.axvspan(2.0, 3.92, color="#E69F00", alpha=0.07,
                    label="additional 1.0--1.4-m practical range")
        axis.axvspan(3.92, 8.0, color="#56B4E9", alpha=0.06,
                    label="additional 1.4--2.0-m stretch range")
        axis.axvline(2.0, color="0.4", linestyle="--", linewidth=1)
        axis.axvline(3.92, color="0.5", linestyle=":", linewidth=1)
        axis.axvline(8.0, color="0.6", linestyle=":", linewidth=1)
        axis.set_xscale("log")
        axis.set_xlim(1.0, 20.5)
        axis.set_xticks([1, 1.5, 2, 3, 4, 5, 8, 10, 15, 20])
        axis.set_xticklabels(["1", "1.5", "2", "3", "4", "5", "8", "10", "15", "20"])
        axis.set_xlabel("A/m spread factor")
        axis.grid(alpha=0.25)
    fig.suptitle(
        f"Fine and wide A/m design sweep (other tracks use screening seed "
        f"{screening_seed}; V3)", y=0.99,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
        frameon=False, fontsize=6.5, ncol=4,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.79))
    fig.savefig(output_dir / "Area_to_Mass_Optimization_V3.png", dpi=240)
    fig.savefig(output_dir / "Area_to_Mass_Optimization_V3.pdf")
    plt.close(fig)

    screen = details[details.seed == screening_seed].copy()
    pivot_h = screen.pivot(
        index="upper_am_m2_kg", columns="spread_factor",
        values="horizontal_mean_100_200_m_s",
    ).sort_index()
    pivot_rho = screen.pivot(
        index="upper_am_m2_kg", columns="spread_factor",
        values="density_median_100_200_pct",
    ).sort_index()

    def cell_edges(centers, logarithmic=False):
        centers = np.asarray(centers, dtype=float)
        if centers.size == 1:
            if logarithmic:
                factor = np.sqrt(1.1)
                return np.asarray([centers[0] / factor, centers[0] * factor])
            half_width = max(0.05 * abs(centers[0]), 0.05)
            return np.asarray([centers[0] - half_width, centers[0] + half_width])
        if logarithmic:
            midpoints = np.sqrt(centers[:-1] * centers[1:])
            lower = centers[0]**2 / midpoints[0]
            upper = centers[-1]**2 / midpoints[-1]
        else:
            midpoints = 0.5 * (centers[:-1] + centers[1:])
            lower = centers[0] - (midpoints[0] - centers[0])
            upper = centers[-1] + (centers[-1] - midpoints[-1])
        return np.concatenate((
            [lower], midpoints, [upper],
        ))

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.5))
    for axis, pivot, label in (
        (axes[0], pivot_h, "Mean horizontal-wind error [m/s]"),
        (axes[1], pivot_rho, "Median density error [%]"),
    ):
        image = axis.pcolormesh(
            cell_edges(pivot.columns.to_numpy(float), logarithmic=True),
            cell_edges(pivot.index.to_numpy(float)),
            pivot.to_numpy(),
            shading="flat", cmap="viridis_r",
        )
        axis.set_xlabel("A/m spread factor")
        axis.set_ylabel("Upper A/m [m2/kg]")
        axis.set_xscale("log")
        axis.set_xlim(1.0, 20.5)
        axis.set_xticks([1, 1.5, 2, 3, 4, 5, 8, 10, 15, 20])
        axis.set_xticklabels(["1", "1.5", "2", "3", "4", "5", "8", "10", "15", "20"])
        if not validation.empty:
            axis.scatter(
                validation.spread_factor, validation.upper_am_m2_kg,
                marker="D", s=24, facecolors="none", edgecolors="black",
                linewidths=0.8, zorder=8,
            )
        fig.colorbar(image, ax=axis, label=label)
    fig.suptitle("A/m absolute-level and spread screening map (V3)")
    fig.tight_layout()
    fig.savefig(output_dir / "Area_to_Mass_Design_Map_V3.png", dpi=240)
    fig.savefig(output_dir / "Area_to_Mass_Design_Map_V3.pdf")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", default="20260904,20260905,20260906")
    parser.add_argument(
        "--upper-am-values",
        default=",".join(str(value) for value in DEFAULT_UPPER_AM),
    )
    parser.add_argument(
        "--spread-values",
        default=",".join(str(value) for value in DEFAULT_SPREADS),
    )
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument(
        "--validate-all-tracks", action="store_true",
        help="run every upper-A/m track across all requested seeds",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    upper_values = _parse_floats(args.upper_am_values)
    spreads = _parse_floats(args.spread_values)
    altitudes = tuple(
        build_adaptive_altitude_knots(np.arange(100.0, 252.5, 2.5))[::-1]
    )
    tasks = []
    for upper_am in upper_values:
        task_seeds = (
            seeds if args.validate_all_tracks
            or np.isclose(upper_am, NOMINAL_UPPER_AM) else seeds[:1]
        )
        for spread in spreads:
            tasks.append((str(args.profile), altitudes, upper_am, spread, task_seeds))

    rows = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futures = [pool.submit(_evaluate_design, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), 1):
            result = future.result()
            rows.extend(result)
            print(json.dumps({
                "completed_designs": completed,
                "total_designs": len(futures),
                "upper_am_m2_kg": result[0]["upper_am_m2_kg"],
                "spread_factor": result[0]["spread_factor"],
                "horizontal_mean_100_200_m_s": result[0][
                    "horizontal_mean_100_200_m_s"
                ],
            }, sort_keys=True), flush=True)

    details = pd.DataFrame(rows).sort_values(
        ["upper_am_m2_kg", "spread_factor", "seed"]
    )
    details.to_csv(args.output_dir / "am_optimization_by_seed.csv", index=False)
    summary = details.groupby(
        ["upper_am_m2_kg", "spread_factor"], as_index=False
    ).agg(
        lower_am_m2_kg=("lower_am_m2_kg", "first"),
        horizontal_mean_100_200_m_s=("horizontal_mean_100_200_m_s", "mean"),
        horizontal_seed_std_100_200_m_s=("horizontal_mean_100_200_m_s", "std"),
        horizontal_p95_100_200_m_s=("horizontal_p95_100_200_m_s", "mean"),
        density_median_100_200_pct=("density_median_100_200_pct", "mean"),
        density_seed_std_100_200_pct=("density_median_100_200_pct", "std"),
        horizontal_mean_200_250_m_s=("horizontal_mean_200_250_m_s", "mean"),
        density_median_200_250_pct=("density_median_200_250_pct", "mean"),
        optimizer_success_fraction=("optimizer_success_fraction", "mean"),
        submitted_hardware_feasible=("submitted_hardware_feasible", "first"),
        broad_hardware_conceivable=("broad_hardware_conceivable", "first"),
        stretch_hardware_conceivable=("stretch_hardware_conceivable", "first"),
        min_diameter_m=("min_diameter_m", "first"),
        max_diameter_m=("max_diameter_m", "first"),
        total_four_sphere_mass_kg=("total_four_sphere_mass_kg", "first"),
        diameters_m=("diameters_m", "first"),
        masses_kg=("masses_kg", "first"),
        am_values_m2_kg=("am_values_m2_kg", "first"),
        n_seeds=("seed", "count"),
    )
    feasible = summary.submitted_hardware_feasible
    summary["rank_submitted_feasible_wind"] = np.nan
    summary.loc[feasible, "rank_submitted_feasible_wind"] = summary.loc[
        feasible, "horizontal_mean_100_200_m_s"
    ].rank()
    summary.to_csv(args.output_dir / "am_optimization_summary.csv", index=False)
    _plot(summary, details, args.output_dir)
    print("\nBest submitted-envelope designs:")
    print(summary[feasible].nsmallest(10, "horizontal_mean_100_200_m_s").to_string(index=False))
    print("\nBest broad-envelope designs:")
    print(summary[summary.broad_hardware_conceivable].nsmallest(
        10, "horizontal_mean_100_200_m_s"
    ).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
