from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from scripts import make_accelerometer_paper_figures_v6 as figures_v6
from scripts import run_accelerometer_paper_validation as paper_validation
from src.drag import calculate_dragaccel_vector
from src.gravity_buoyancy import j2_acceleration_spherical
from src.inversion import (
    compute_pair_sample_separation,
    diagnostics_df_to_legacy_sphset,
    retrieve_profile_with_diagnostics,
)
from src.sphere import Spheresim, calc_noisy_position, calc_vel_and_accel_from_ECEF_position


class MockSphere:
    def __init__(self, alt_shift=0.0, vel_shift=0.0):
        h = np.array([300.0, 290.0, 280.0, 270.0, 260.0])
        gdlat = np.array([65.0, 65.02, 65.04, 65.06, 65.08])
        glon = np.array([212.0, 212.03, 212.06, 212.09, 212.12])

        # Construct force components with non-singular Au.
        accel_gravityU = np.full_like(h, -9.2)
        accel_buoyancyU = np.full_like(h, 0.7)
        accel_dragU = np.full_like(h, -0.4)

        accel_gravityE = np.full_like(h, 0.02)
        accel_gravityN = np.full_like(h, -0.03)
        accel_buoyancyE = np.full_like(h, 0.01)
        accel_buoyancyN = np.full_like(h, 0.02)
        accel_dragE = np.full_like(h, -0.06)
        accel_dragN = np.full_like(h, 0.04)

        self.result = pd.DataFrame(
            {
                "h_km": h + alt_shift,
                "gdlat": gdlat,
                "glon": glon,
                "velE": np.full_like(h, 20.0 + vel_shift),
                "velN": np.full_like(h, -15.0 + vel_shift),
                "velU": np.full_like(h, -70.0),
                "accel_E": accel_buoyancyE + accel_dragE,
                "accel_N": accel_buoyancyN + accel_dragN,
                "accel_U": accel_buoyancyU + accel_dragU,
                "accel_dragE": accel_dragE,
                "accel_dragN": accel_dragN,
                "accel_dragU": accel_dragU,
                "accel_gravityE": accel_gravityE,
                "accel_gravityN": accel_gravityN,
                "accel_gravityU": accel_gravityU,
                "accel_buoyancyE": accel_buoyancyE,
                "accel_buoyancyN": accel_buoyancyN,
                "accel_buoyancyU": accel_buoyancyU,
                "accel_coriolisE": np.zeros_like(h),
                "accel_coriolisN": np.zeros_like(h),
                "accel_coriolisU": np.zeros_like(h),
                "T_atmos": np.full_like(h, 220.0),
                "T_sphere": np.full_like(h, 220.0),
                "t_elapsed": np.array([0.0, 2.0, 4.0, 6.0, 8.0]),
            },
            index=np.array([0.0, 2.0, 4.0, 6.0, 8.0]),
        )

        radius = 0.5
        self.initparms = {
            "sphere": {
                "mass": 1.0,
                "radius": radius,
                "A": np.pi * radius ** 2,
                "V": 4.0 / 3.0 * np.pi * radius ** 3,
                "d": 2.0 * radius,
            }
        }

    def get_gc_coords(self):
        r = (6371.0 + self.result["h_km"].values) * 1000.0
        gclat = self.result["gdlat"].values
        glon = self.result["glon"].values
        return r, gclat, glon


class DummySphereForNoise:
    def __init__(self):
        t = np.linspace(0.0, 10.0, 101)
        # Near-Earth ECEF-like coordinates in km.
        x = 6371.0 + 0.01 * t
        y = 0.02 * t
        z = 0.01 * t
        self.result = pd.DataFrame({"xecef": x, "yecef": y, "zecef": z}, index=t)
        self.result_old = None


def test_paper_vertical_wind_policy_fixes_only_rows_at_or_above_cutoff(monkeypatch):
    def fake_score_retrieval(
        spheres, altitudes, observable, tracking_mode, estimate_bias, **kwargs
    ):
        fixed = kwargs["fixed_vertical_wind_m_s"] is not None
        altitudes = np.asarray(altitudes, dtype=float)
        return pd.DataFrame({
            "alt_km": altitudes,
            "vertical_wind_fixed": np.full(len(altitudes), fixed),
        })

    monkeypatch.setattr(paper_validation, "score_retrieval", fake_score_retrieval)
    altitudes = np.array([100.0, 80.0, 77.5, 50.0])
    result = paper_validation.score_with_vertical_wind_policy(
        [], altitudes, "acceleration", True, "all_regime", True, 0.05,
    )

    fixed_by_altitude = result.set_index("alt_km")["vertical_wind_fixed"]
    assert fixed_by_altitude.loc[100.0]
    assert fixed_by_altitude.loc[80.0]
    assert not fixed_by_altitude.loc[77.5]
    assert not fixed_by_altitude.loc[50.0]
    assert set(result.loc[result["vertical_wind_fixed"], "vertical_wind_target_role"]) == {
        "assumed_zero_nuisance_parameter"
    }
    assert set(result.loc[~result["vertical_wind_fixed"], "vertical_wind_target_role"]) == {
        "retrieved_diagnostic"
    }

    legacy = paper_validation.score_with_vertical_wind_policy(
        [], altitudes, "acceleration", True, "all_regime", True, 0.05,
        vertical_wind_mode="free",
    )
    assert not legacy["vertical_wind_fixed"].any()


def test_wind_summary_uses_four_nonoverlapping_50_km_bands():
    altitude = np.array([50.0, 75.0, 100.0, 125.0, 150.0, 175.0,
                         200.0, 225.0, 250.0, 300.0])
    error = np.arange(1.0, 11.0)
    summary = figures_v6.wind_band_summary_text(altitude, error)

    assert "50–100 km: 1.50" in summary
    assert "100–150 km: 3.50" in summary
    assert "150–200 km: 5.50" in summary
    assert "200–250 km: 8.00" in summary
    assert "300" not in summary


def test_retrieval_diagnostics_and_conversion():
    sph0 = MockSphere(alt_shift=0.0, vel_shift=0.0)
    sph1 = MockSphere(alt_shift=0.3, vel_shift=1.0)

    diag = retrieve_profile_with_diagnostics(
        [sph0, sph1],
        altitudes_km=[290.0, 280.0],
        maxfev=400,
        drag_model="legacy",
        residual_mode="legacy",
    )

    expected = {
        "alt_km",
        "retrieved_rho",
        "retrieved_wU",
        "optimizer_success",
        "nonphysical_rho_flag",
        "near_singular_denominator_flag",
        "objective_value",
        "optimizer_nfev",
        "condition_number",
        "smallest_singular_value",
        "conditioning_class",
        "sample_dt_s",
        "separation_3d_m",
        "separation_horizontal_m",
        "separation_vertical_m",
        "drag_model",
    }
    assert expected.issubset(set(diag.columns))
    assert len(diag) == 2
    assert set(diag["conditioning_class"].dropna().unique()).issubset(
        {"well_conditioned", "marginal", "ill_conditioned"}
    )

    sphset = diagnostics_df_to_legacy_sphset(diag)
    assert sphset.shape == (2, 7)


def test_retrieval_diagnostics_log10_rho_returns_linear_density():
    sph0 = MockSphere(alt_shift=0.0, vel_shift=0.0)
    sph1 = MockSphere(alt_shift=0.3, vel_shift=1.0)

    diag_linear = retrieve_profile_with_diagnostics(
        [sph0, sph1],
        altitudes_km=[290.0],
        maxfev=400,
        drag_model="legacy",
        residual_mode="legacy",
        use_log10_rho=False,
    )
    diag_log = retrieve_profile_with_diagnostics(
        [sph0, sph1],
        altitudes_km=[290.0],
        maxfev=400,
        drag_model="legacy",
        residual_mode="legacy",
        use_log10_rho=True,
    )

    rho_linear = float(diag_linear.loc[0, "retrieved_rho"])
    rho_log = float(diag_log.loc[0, "retrieved_rho"])
    assert np.isfinite(rho_log)
    assert rho_log > 0.0
    ratio = rho_log / rho_linear
    assert 0.1 <= ratio <= 10.0


def test_retrieval_requires_exactly_two_spheres():
    sph0 = MockSphere(alt_shift=0.0, vel_shift=0.0)
    sph1 = MockSphere(alt_shift=0.3, vel_shift=1.0)
    sph2 = MockSphere(alt_shift=0.6, vel_shift=2.0)

    with pytest.raises(ValueError, match="exactly two spheres"):
        retrieve_profile_with_diagnostics(
            [sph0, sph1, sph2],
            altitudes_km=[290.0],
            maxfev=100,
        )


def test_pair_separation_is_computed():
    sph0 = MockSphere(alt_shift=0.0)
    sph1 = MockSphere(alt_shift=1.0)
    sep = compute_pair_sample_separation(sph0, 1, sph1, 1)
    assert sep["separation_3d_m"] > 0.0
    assert sep["separation_vertical_m"] > 0.0


def test_differentiation_methods_return_finite_arrays():
    dt = 0.02
    t = np.arange(0.0, 6.0, dt)
    x = (0.5 * 2.0 * t ** 2) / 1000.0
    y = (0.3 * t) / 1000.0
    z = (0.1 * np.sin(t)) / 1000.0
    pos = np.vstack([x, y, z])

    for method in ("gradient", "savgol", "rolling_gradient"):
        vel, acc = calc_vel_and_accel_from_ECEF_position(
            pos,
            dt,
            method=method,
            savgol_window=41,
            savgol_polyorder=3,
            rolling_window=31,
        )
        assert vel.shape == pos.shape
        assert acc.shape == pos.shape
        assert np.all(np.isfinite(vel))
        assert np.all(np.isfinite(acc))


def test_drag_model_switch_in_accel():
    out_legacy = calculate_dragaccel_vector(
        datetime(2018, 1, 1),
        r=6600e3,
        t=np.deg2rad(30.0),
        p=np.deg2rad(45.0),
        rdot=-120.0,
        tdot=0.0002,
        pdot=0.0001,
        rho_atmos=1e-6,
        T_atmos=800.0,
        T_sphere=800.0,
        v_neutr=np.array([0.0, 0.0, 0.0]),
        sphere={"A": np.pi * 0.5 ** 2, "d": 1.0, "mass": 1.0},
        drag_model="legacy",
    )
    out_all = calculate_dragaccel_vector(
        datetime(2018, 1, 1),
        r=6600e3,
        t=np.deg2rad(30.0),
        p=np.deg2rad(45.0),
        rdot=-120.0,
        tdot=0.0002,
        pdot=0.0001,
        rho_atmos=1e-6,
        T_atmos=800.0,
        T_sphere=800.0,
        v_neutr=np.array([0.0, 0.0, 0.0]),
        sphere={"A": np.pi * 0.5 ** 2, "d": 1.0, "mass": 1.0},
        drag_model="all_regime",
    )

    assert out_legacy.shape == out_all.shape
    assert np.all(np.isfinite(out_legacy))
    assert np.all(np.isfinite(out_all))


def test_parameterized_truth_lift_is_optional_and_transverse():
    common = dict(
        T=datetime(2018, 1, 1),
        r=6600e3,
        t=np.deg2rad(30.0),
        p=np.deg2rad(45.0),
        rdot=-120.0,
        tdot=0.0002,
        pdot=0.0001,
        rho_atmos=1e-6,
        T_atmos=800.0,
        T_sphere=800.0,
        v_neutr=np.array([0.0, 0.0, 0.0]),
        sphere={"A": np.pi * 0.5 ** 2, "d": 1.0, "mass": 1.0},
        drag_model="all_regime",
    )
    drag_only = calculate_dragaccel_vector(**common)
    with_lift = calculate_dragaccel_vector(
        **common, lift_coefficient=0.02, lift_axis_spherical=(0.0, 0.0, 1.0)
    )
    assert np.linalg.norm(with_lift - drag_only) > 0.0
    velocity = np.array([
        common["rdot"], common["r"] * common["tdot"],
        common["r"] * np.sin(common["t"]) * common["pdot"],
    ])
    assert abs(np.dot(with_lift - drag_only, velocity)) < 1.0e-10


def test_calc_noisy_position_corruption_options():
    sph = DummySphereForNoise()
    df = calc_noisy_position(
        sph,
        dt_new=0.1,
        uncertainty_m=3.0,
        add_vel_accel_ecef=False,
        add_vel_accel_enu=False,
        noise_model="ar1",
        anisotropy_xyz=(1.0, 2.0, 0.5),
        n_random_dropout_windows=2,
        dropout_duration_s=(0.4, 0.8),
        timestamp_jitter_std_s=0.01,
    )
    assert "t_observed_s" in df.columns
    assert len(df) < 101
    assert df[["x", "y", "z"]].notna().all().all()


def test_member_navigation_reconstruction_emits_error_and_resolution_metrics():
    sph = DummySphereForNoise()
    np.random.seed(17)
    Spheresim.resample_result_and_calc_noisy_position(
        sph,
        dt_new=0.02,
        npts_avg=5,
        uncertainty_m=0.2,
        differentiation_method="savgol",
        savgol_window=11,
        derivative_stage="post_average",
    )
    expected = {
        "nav_position_error_m",
        "nav_velocity_noise_error_m_s",
        "nav_acceleration_noise_error_m_s2",
        "nav_derivative_window_s",
        "nav_vertical_resolution_km",
    }
    assert expected.issubset(sph.result.columns)
    assert sph.result.attrs["navigation_reconstruction"]["derivative_stage"] == "post_average"
    assert np.nanmax(sph.result["nav_acceleration_noise_error_m_s2"]) > 0.0


def test_cda_uncertainty_is_systematic_and_step_independent():
    kwargs = dict(
        T=datetime(2018, 1, 1),
        r=6600e3,
        t=np.deg2rad(30.0),
        p=np.deg2rad(45.0),
        rdot=-120.0,
        tdot=0.0002,
        pdot=0.0001,
        rho_atmos=1e-6,
        T_atmos=800.0,
        T_sphere=800.0,
        v_neutr=np.array([0.0, 0.0, 0.0]),
        sphere={"A": np.pi * 0.5 ** 2, "d": 1.0, "mass": 1.0},
        drag_model="all_regime",
    )
    nominal = calculate_dragaccel_vector(**kwargs)
    biased_1 = calculate_dragaccel_vector(**kwargs, Cd_modified=True, cda_scale_factor=1.1)
    biased_2 = calculate_dragaccel_vector(**kwargs, Cd_modified=True, cda_scale_factor=1.1)
    np.testing.assert_allclose(biased_1, nominal * 1.1, rtol=1e-12, atol=0.0)
    np.testing.assert_array_equal(biased_1, biased_2)


def test_j2_truth_perturbation_has_expected_thermospheric_scale():
    acceleration = j2_acceleration_spherical(
        6371e3 + 300e3,
        np.deg2rad(30.0),
    )
    magnitude = np.linalg.norm(acceleration)
    assert 5e-3 < magnitude < 2.1e-2
    assert acceleration[2] == 0.0
