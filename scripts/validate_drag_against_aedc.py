#!/usr/bin/env python3
"""Compare selectable sphere-drag models with AEDC-TR-67-218 free-flight data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.drag import DragCoeff


DEFAULT_INPUT = REPO_ROOT / "data/validation/aedc_tr_67_218_sphere_drag.csv"
DEFAULT_OUTPUT = REPO_ROOT / "outputs/external_drag_validation"


def score_model(frame, model):
    predicted = np.asarray([
        DragCoeff(row.reynolds, row.mach, model=model)
        for row in frame.itertuples(index=False)
    ], dtype=float)
    error = predicted - frame["cd"].to_numpy(float)
    relative = error / frame["cd"].to_numpy(float)
    return predicted, {
        "model": model,
        "n_shots": int(len(frame)),
        "mean_bias_cd": float(np.mean(error)),
        "mae_cd": float(np.mean(np.abs(error))),
        "rmse_cd": float(np.sqrt(np.mean(error ** 2))),
        "median_abs_relative_error_pct": float(
            100.0 * np.median(np.abs(relative))
        ),
        "mean_abs_relative_error_pct": float(
            100.0 * np.mean(np.abs(relative))
        ),
        "p95_abs_relative_error_pct": float(
            100.0 * np.percentile(np.abs(relative), 95)
        ),
        "fraction_within_reported_2pct_measurement_error": float(
            np.mean(np.abs(relative) <= 0.02)
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.input)
    summaries = []
    for model in ("legacy", "all_regime", "independent_truth"):
        predicted, summary = score_model(frame, model)
        frame[f"predicted_cd_{model}"] = predicted
        frame[f"relative_error_pct_{model}"] = (
            100.0 * (predicted - frame["cd"]) / frame["cd"]
        )
        summaries.append(summary)
    frame.to_csv(args.output_dir / "aedc_predictions_by_shot.csv", index=False)
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(args.output_dir / "aedc_model_summary.csv", index=False)
    metadata = {
        "source_report": "AEDC-TR-67-218 / DTIC AD0660545",
        "source_url": "https://archive.org/details/DTIC_AD0660545",
        "reported_measurement_uncertainty_pct": 2.0,
        "mach_range": [float(frame.mach.min()), float(frame.mach.max())],
        "reynolds_range": [int(frame.reynolds.min()), int(frame.reynolds.max())],
        "scope_warning": (
            "These data do not cover hypersonic or free-molecular "
            "thermospheric conditions."
        ),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(summary_frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
