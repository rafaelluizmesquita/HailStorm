from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import re

import numpy as np
import pandas as pd


@dataclass
class TMAProfileMeta:
    site: str | None
    local_date: str | None
    local_time_hhmm: str | None
    ut_date: str | None
    ut_time_hhmm: str | None
    lon_deg: float | None
    lat_deg: float | None
    source_file: str


def _safe_float_from_line(line: str) -> float | None:
    token = line.strip().split()[0] if line.strip() else ""
    try:
        return float(token)
    except Exception:
        return None


def _normalize_tma_column_name(token: str) -> str:
    token_norm = token.strip().strip("#").upper()
    if token_norm.startswith("ALT"):
        return "ALT"
    if token_norm.startswith("U(") or token_norm == "U":
        return "U"
    if token_norm.startswith("V(") or token_norm == "V":
        return "V"
    if token_norm.startswith("W(") or token_norm == "W":
        return "W"
    token_norm = re.sub(r"[^A-Z0-9]+", "_", token_norm).strip("_")
    return token_norm or "EXTRA"


def _read_tma_vel_profile(path: str | Path, sentinel: float = -9999.0) -> tuple[TMAProfileMeta, pd.DataFrame]:
    """
    Read a TMA .vel profile into a DataFrame with columns ALT, U, V.

    The format usually has a small metadata header followed by:
    Alt(km) u(m/s) v(m/s) [optional extra columns]
    """
    p = Path(path)
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()

    # Metadata extraction is best-effort and not required for wind usage.
    site = lines[0].strip() if len(lines) > 0 else None
    local_date = lines[1].split("#")[0].strip() if len(lines) > 1 else None
    local_time = lines[2].split("#")[0].strip() if len(lines) > 2 else None
    ut_date = lines[3].split("#")[0].strip() if len(lines) > 3 else None
    ut_time = lines[4].split("#")[0].strip() if len(lines) > 4 else None
    lon = _safe_float_from_line(lines[5]) if len(lines) > 5 else None
    lat = _safe_float_from_line(lines[6]) if len(lines) > 6 else None

    # Find the first line that starts the table.
    header_idx = None
    for i, line in enumerate(lines):
        low = line.lower()
        if "alt" in low and "u(" in low and "v(" in low:
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Could not find data header in .vel file: {p}")

    header_tokens = lines[header_idx].strip().split()
    columns = []
    seen = {}
    for token in header_tokens:
        col = _normalize_tma_column_name(token)
        count = seen.get(col, 0)
        seen[col] = count + 1
        columns.append(col if count == 0 else f"{col}_{count + 1}")

    # Parse table rows: first three columns are altitude, u, v.
    records: list[list[float]] = []
    for line in lines[header_idx + 1 :]:
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 3:
            continue
        try:
            values = [float(part) for part in parts[: len(columns)]]
        except Exception:
            continue
        alt, u, v = values[0], values[1], values[2]
        if alt == sentinel or u == sentinel or v == sentinel:
            continue
        if len(values) < len(columns):
            values.extend([np.nan] * (len(columns) - len(values)))
        records.append(values)

    if not records:
        raise ValueError(f"No valid profile rows found in .vel file: {p}")

    df = pd.DataFrame(records, columns=columns).replace(sentinel, np.nan)
    df = df.sort_values("ALT").reset_index(drop=True)
    meta = TMAProfileMeta(
        site=site,
        local_date=local_date,
        local_time_hhmm=local_time,
        ut_date=ut_date,
        ut_time_hhmm=ut_time,
        lon_deg=lon,
        lat_deg=lat,
        source_file=str(p),
    )
    return meta, df


def _parameterize_w_from_shear(alt_km: np.ndarray, u: np.ndarray, v: np.ndarray, max_w_m_s: float = 5.0) -> np.ndarray:
    """
    Build vertical wind using shears du/dz and dv/dz (z in km).

    Rules requested by user:
    - |w| is capped so max(|w|) == max_w_m_s
    - sign(w) follows sign of strongest shear between u and v at each altitude
    """
    alt_km = np.asarray(alt_km, dtype=float)
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    if alt_km.size < 2:
        return np.zeros_like(alt_km, dtype=float)

    du_dz = np.gradient(u, alt_km)
    dv_dz = np.gradient(v, alt_km)
    shear_mag = np.hypot(du_dz, dv_dz)

    strongest = np.where(np.abs(du_dz) >= np.abs(dv_dz), du_dz, dv_dz)
    sign = np.sign(strongest)

    max_shear = float(np.nanmax(np.abs(shear_mag)))
    if not np.isfinite(max_shear) or max_shear <= 0.0:
        return np.zeros_like(alt_km, dtype=float)

    w = sign * (np.abs(shear_mag) / max_shear) * float(max_w_m_s)
    return np.asarray(w, dtype=float)


def build_winds_dictionary_from_tma_vel(
    path: str | Path,
    max_w_m_s: float = 5.0,
    w_column: str | None = None,
) -> dict[str, Any]:
    """
    Build a HailStorm-compatible wind dictionary from a TMA .vel file.

    Output keys:
    - ALT, U, V, W: numpy arrays
    - meta: dict with header/context fields
    - df: pandas DataFrame with ALT,U,V,W

    If vertical wind is missing (typical .vel), W is parameterized from shear.
    If `w_column` is provided and exists in parsed data, that column is used.
    """
    meta, df = _read_tma_vel_profile(path)

    w_fallback = _parameterize_w_from_shear(
        alt_km=df["ALT"].to_numpy(dtype=float),
        u=df["U"].to_numpy(dtype=float),
        v=df["V"].to_numpy(dtype=float),
        max_w_m_s=max_w_m_s,
    )
    if w_column is not None and w_column in df.columns:
        w_series = df[w_column].astype(float)
        w = np.where(np.isfinite(w_series.to_numpy(dtype=float)), w_series.to_numpy(dtype=float), w_fallback)
    else:
        # Typical .vel files do not include W; parameterize from shears.
        w = w_fallback
    df["W"] = w

    return {
        "ALT": df["ALT"].to_numpy(dtype=float),
        "U": df["U"].to_numpy(dtype=float),
        "V": df["V"].to_numpy(dtype=float),
        "W": df["W"].to_numpy(dtype=float),
        "meta": meta.__dict__,
        "df": df,
    }
