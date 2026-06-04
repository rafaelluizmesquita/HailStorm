from pathlib import Path

import numpy as np

from src.wind_profiles import build_winds_dictionary_from_tma_vel


def _write_profile(path: Path, header: str, rows: list[str]) -> None:
    text = "\n".join(
        [
            "Poker Flat",
            "2026-01-01",
            "0000",
            "2026-01-01",
            "0000",
            "212.0",
            "65.0",
            header,
            *rows,
        ]
    )
    path.write_text(text, encoding="utf-8")


def test_build_winds_dictionary_uses_explicit_w_column(tmp_path):
    profile = tmp_path / "sample.vel"
    _write_profile(
        profile,
        "Alt(km) u(m/s) v(m/s) w(m/s)",
        [
            "100 10 1 0.1",
            "110 20 2 0.2",
            "120 30 3 0.3",
        ],
    )

    out = build_winds_dictionary_from_tma_vel(profile, w_column="W")
    assert np.allclose(out["W"], np.array([0.1, 0.2, 0.3]))


def test_build_winds_dictionary_falls_back_to_parameterized_w(tmp_path):
    profile = tmp_path / "sample.vel"
    _write_profile(
        profile,
        "Alt(km) u(m/s) v(m/s)",
        [
            "100 10 1",
            "110 20 2",
            "120 40 3",
        ],
    )

    out = build_winds_dictionary_from_tma_vel(profile, max_w_m_s=5.0)
    assert "W" in out["df"].columns
    assert np.any(np.abs(out["W"]) > 0.0)
