#!/usr/bin/env python3
"""Run a reproducible WACCM-X profile subset through the hardened OSSE.

The legacy paper ensemble contains more than one million profiles and cannot
be regenerated interactively.  This validation runner selects profile IDs
deterministically from one Parquet row group, uses only the stored atmospheric
truth columns, and reruns trajectories plus the GNSS/accelerometer retrieval.
The output is explicitly labeled a subset, never the full global ensemble.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_hardware_design_study import (
    inject_direct_velocity,
    inject_specific_force,
)
from scripts.run_second_review_validation import (
    apply_navigation_model,
    build_super_soaker_case,
)
from scripts.run_accelerometer_paper_validation import (
    build_paper_altitude_grid,
    score_with_vertical_wind_policy,
)


DEFAULT_INPUT = Path(os.environ.get(
    "HAILSTORM_WACCM_ENSEMBLE",
    REPO_ROOT / "data" / "RetrievedForEnsemble_ensemble_results.parquet",
))
DEFAULT_OUTPUT = REPO_ROOT / "outputs/waccm_accelerometer_subset_v5"


def parser():
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    out.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    out.add_argument("--n-profiles", type=int, default=12)
    out.add_argument("--row-group", type=int, default=0)
    out.add_argument("--seed", type=int, default=20260904)
    out.add_argument("--alt-min", type=float, default=50.0)
    out.add_argument("--alt-max", type=float, default=350.0)
    out.add_argument("--alt-step", type=float, default=5.0)
    out.add_argument(
        "--altitude-grid", choices=("paper", "uniform"), default="paper",
    )
    out.add_argument(
        "--vertical-wind-mode",
        choices=("piecewise_zero", "free", "fixed_zero"),
        default="piecewise_zero",
    )
    out.add_argument("--vertical-wind-cutoff-km", type=float, default=80.0)
    return out


def load_profiles(path, row_group, n_profiles):
    parquet = pq.ParquetFile(path)
    columns = ["profile_index", "ALT", "modelrho", "modelU", "modelV", "modelW"]
    frame = parquet.read_row_group(int(row_group), columns=columns).to_pandas()
    available = np.sort(frame["profile_index"].unique())
    count = min(int(n_profiles), len(available))
    positions = np.linspace(0, len(available) - 1, count).round().astype(int)
    selected_ids = available[positions]
    profiles = []
    for profile_id in selected_ids:
        selected = frame[frame["profile_index"] == profile_id].sort_values("ALT")
        profile = selected.rename(columns={
            "modelrho": "RHO", "modelU": "U", "modelV": "V", "modelW": "W",
        })[["ALT", "U", "V", "W", "RHO"]].reset_index(drop=True)
        profiles.append((int(profile_id), profile))
    return profiles


def main(argv=None):
    args = parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    profiles = load_profiles(args.input, args.row_group, args.n_profiles)
    if args.altitude_grid == "paper":
        altitudes = build_paper_altitude_grid(args.alt_min, args.alt_max)
    else:
        altitudes = np.arange(
            args.alt_max, args.alt_min - 0.5 * args.alt_step, -args.alt_step
        )
    frames = []
    summaries = []
    for run_i, (profile_id, profile) in enumerate(profiles):
        seed = int(args.seed) + run_i
        base = build_super_soaker_case(
            profile_path=Path("WACCM-X-profile"),
            n_spheres=4,
            forward_timestep_s=0.1,
            truth_drag_model="independent_truth",
            truth_force_model="independent_truth",
            profile_dataframe=profile,
            profile_blend_km=0.0,
        )
        navigation = apply_navigation_model(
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
            inject_direct_velocity(navigation, seed, velocity_sigma_m_s=0.02),
            seed,
            n_triads=6,
            calibrated_bias_sigma_ug=0.2,
        )
        scored = score_with_vertical_wind_policy(
            measured, altitudes, "acceleration", True, "all_regime", True, 0.05,
            vertical_wind_mode=args.vertical_wind_mode,
            vertical_wind_cutoff_km=args.vertical_wind_cutoff_km,
        )
        scored["profile_index"] = profile_id
        scored["seed"] = seed
        frames.append(scored)
        row = {
            "profile_index": profile_id,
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
        }
        summaries.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    detail = pd.concat(frames, ignore_index=True)
    summary = pd.DataFrame(summaries)
    detail.to_csv(args.output_dir / "retrieval_metrics_by_altitude.csv", index=False)
    summary.to_csv(args.output_dir / "retrieval_metrics_by_profile.csv", index=False)
    metadata = {
        "input": str(args.input),
        "source_row_group": args.row_group,
        "selected_profile_indices": [item[0] for item in profiles],
        "n_profiles": len(profiles),
        "selection": "evenly spaced profile IDs within the selected row group",
        "warning": "reproducible validation subset; not the full 1,038,235-profile ensemble",
        "measurement_path": "GNSS velocity plus six distributed accelerometer triads",
        "truth_drag_model": "independent_truth",
        "retrieval_drag_model": "all_regime",
        "profile_blend_km": 0.0,
        "altitude_grid_km": [float(value) for value in altitudes],
        "vertical_wind_mode": args.vertical_wind_mode,
        "vertical_wind_cutoff_km": args.vertical_wind_cutoff_km,
        "vertical_wind_truth_policy": (
            "Native WACCM-X modelW is retained as truth; retrieval fixes w_U=0 "
            "at and above the cutoff to test the approximation honestly."
        ),
        "science_targets_at_or_above_cutoff": [
            "neutral_density", "eastward_wind", "northward_wind"
        ],
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
