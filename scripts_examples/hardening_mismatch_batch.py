"""
Compact structural-mismatch batch analysis for scientific hardening.

This script runs a small matrix of truth/retrieval mismatch cases and outputs
altitude-binned performance metrics:
- bias
- RMSE
- p95 absolute error
- failure rate

It is intentionally lightweight and reuses the existing paper-analysis pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from scripts_examples.Hailstorm_paper_analysis import (
    get_sph_set,
    get_output_df,
    optimize_sphset_with_diagnostics,
)


@dataclass
class MismatchCase:
    name: str
    truth_drag_model: str = "legacy"
    retrieval_drag_model: str = "legacy"
    density_scale: float = 1.0
    temperature_bias_K: float = 0.0
    wind_u_scale: float = 1.0
    wind_v_scale: float = 1.0
    sphere_mass_scale: float = 1.0
    sphere_radius_scale: float = 1.0


def _apply_truth_perturbations(profile_df: pd.DataFrame, case: MismatchCase) -> pd.DataFrame:
    df = profile_df.copy()

    if "U" in df.columns:
        df["U"] = df["U"] * case.wind_u_scale
    if "V" in df.columns:
        df["V"] = df["V"] * case.wind_v_scale

    rho_cols = [c for c in ("RHO", "rho", "DENS", "dens") if c in df.columns]
    for c in rho_cols:
        df[c] = df[c] * case.density_scale

    temp_cols = [c for c in ("T", "TEMP", "Tn", "T_atmos", "temp") if c in df.columns]
    for c in temp_cols:
        df[c] = df[c] + case.temperature_bias_K

    return df


def _metrics_by_altitude(df_out: pd.DataFrame) -> pd.DataFrame:
    z = np.asarray(df_out["retreZ"], dtype=float)
    du = np.asarray(df_out["retreU"] - df_out["modelzon"], dtype=float)
    dv = np.asarray(df_out["retreV"] - df_out["modelmer"], dtype=float)
    drho = np.asarray(df_out["retreR"] - np.exp(df_out["modelrho"]), dtype=float)

    vec_err = np.sqrt(du ** 2 + dv ** 2)

    fail = np.zeros_like(z, dtype=float)
    if "optimizer_success" in df_out.columns:
        fail = np.maximum(fail, (~df_out["optimizer_success"].astype(bool)).astype(float).values)
    if "nonphysical_rho_flag" in df_out.columns:
        fail = np.maximum(fail, df_out["nonphysical_rho_flag"].astype(bool).astype(float).values)
    if "near_singular_denominator_flag" in df_out.columns:
        fail = np.maximum(fail, df_out["near_singular_denominator_flag"].astype(bool).astype(float).values)

    rows = []
    for alt in np.unique(z):
        m = z == alt
        err = vec_err[m]
        rhoerr = drho[m]
        failm = fail[m]
        rows.append(
            {
                "alt_km": float(alt),
                "wind_bias": float(np.nanmean(err)),
                "wind_rmse": float(np.sqrt(np.nanmean(err ** 2))),
                "wind_p95": float(np.nanpercentile(np.abs(err), 95)),
                "rho_bias": float(np.nanmean(rhoerr)),
                "rho_rmse": float(np.sqrt(np.nanmean(rhoerr ** 2))),
                "rho_p95": float(np.nanpercentile(np.abs(rhoerr), 95)),
                "failure_rate": float(np.nanmean(failm)),
            }
        )

    return pd.DataFrame(rows).sort_values("alt_km", ascending=False).reset_index(drop=True)


def run_case(profile_df: pd.DataFrame, case: MismatchCase, alt_of_release: Iterable[float] = (300.0,)) -> pd.DataFrame:
    truth_df = _apply_truth_perturbations(profile_df, case)

    samp_spheres = get_sph_set(
        df=truth_df,
        altofrelease=list(alt_of_release),
        maxalt=400.0,
        landinglat=67.5,
        drag_model=case.truth_drag_model,
        sphere_mass_scale=case.sphere_mass_scale,
        sphere_radius_scale=case.sphere_radius_scale,
    )

    retr_spheres, retr_diag_df = optimize_sphset_with_diagnostics(
        "get_neutral_wind",
        samp_spheres,
        drag_model=case.retrieval_drag_model,
    )

    df_out = get_output_df(samp_spheres=samp_spheres, retr_spheres=retr_spheres, retr_diag_df=retr_diag_df)
    metrics = _metrics_by_altitude(df_out)
    metrics["case"] = case.name
    return metrics


def run_mismatch_matrix(profile_df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    cases: List[MismatchCase] = [
        MismatchCase("matched_legacy", "legacy", "legacy"),
        MismatchCase("matched_all_regime", "all_regime", "all_regime"),
        MismatchCase("drag_mismatch_truth_all_retr_legacy", "all_regime", "legacy"),
        MismatchCase("drag_mismatch_truth_legacy_retr_all", "legacy", "all_regime"),
        MismatchCase("density_bias_plus20pct", density_scale=1.2),
        MismatchCase("temp_bias_plus50K", temperature_bias_K=50.0),
        MismatchCase("wind_perturb_uplus10_vminus10", wind_u_scale=1.1, wind_v_scale=0.9),
        MismatchCase("sphere_mass_radius_bias", sphere_mass_scale=1.1, sphere_radius_scale=0.95),
    ]

    all_rows = []
    for case in cases:
        print(f"Running case: {case.name}")
        m = run_case(profile_df, case)
        all_rows.append(m)

    out = pd.concat(all_rows, ignore_index=True)
    outdir.mkdir(parents=True, exist_ok=True)
    out.to_csv(outdir / "mismatch_metrics_by_altitude.csv", index=False)
    return out


if __name__ == "__main__":
    profile_path = Path("data/tma_wind_profiles/Po170301-2044-1.vel")
    if not profile_path.exists():
        raise FileNotFoundError(f"Missing profile file: {profile_path}")

    df = pd.read_csv(profile_path, delim_whitespace=True, skiprows=9, names=["ALT", "U", "V", "uerr", "verr"])
    df = df[(df != -9999.0).all(axis=1)].reset_index(drop=True)
    # Simple W profile placeholder to satisfy existing wind-profile API.
    if "W" not in df.columns:
        df["W"] = 0.0

    out = run_mismatch_matrix(df, Path("outputs/hardening_mismatch"))
    print(out.head())
