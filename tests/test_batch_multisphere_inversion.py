import numpy as np
import pytest

from src.batch_inversion import (
    build_adaptive_altitude_knots,
    retrieve_profile,
    sphere_pair_count,
    target_vertical_resolution_km,
)
from test_observable_inversion import ObservableSyntheticSphere, make_pair


def test_default_joint_batch_recovers_exact_synthetic_profile():
    spheres = make_pair()
    result = retrieve_profile(
        spheres,
        [150.0, 140.0, 130.0],
        tracking_mode="absolute",
        batch_observable="acceleration",
        drag_model="legacy",
        include_j2_correction=False,
        density_curvature_weight=0.0,
        wind_curvature_weight=0.0,
        vertical_wind_prior_weight=0.0,
        max_nfev=1000,
    )
    assert set(result["retrieval_mode"]) == {"batch"}
    assert set(result["variable_mode"]) == {"joint"}
    np.testing.assert_allclose(result["retrieved_rho"], 2.0e-7, rtol=2e-5)
    np.testing.assert_allclose(result["retrieved_wE"], 25.0, atol=2e-3)
    np.testing.assert_allclose(result["retrieved_wN"], -10.0, atol=2e-3)
    np.testing.assert_allclose(result["retrieved_wU"], 4.0, atol=2e-3)


def test_pointwise_and_staged_compatibility_paths_remain_available():
    spheres = make_pair()
    joint = retrieve_profile(
        spheres,
        [140.0],
        retrieval_mode="pointwise",
        tracking_mode="absolute",
        drag_model="legacy",
        include_j2_correction=False,
        max_nfev=500,
    )
    staged = retrieve_profile(
        spheres,
        [140.0],
        retrieval_mode="pointwise",
        variable_mode="staged",
        drag_model="legacy",
        residual_mode="observable",
        include_j2_correction=False,
        use_log10_rho=True,
        rho0_init=2.0e-7,
        wU0_init=4.0,
        rho_bounds=(1.0e-9, 1.0e-5),
        wU_bounds=(-50.0, 50.0),
        maxfev=1000,
    )
    assert np.isfinite(joint.loc[0, "retrieved_wE"])
    assert np.isfinite(staged.loc[0, "retrieved_wE_s1"])


def test_arbitrary_sphere_count_and_pair_accounting():
    spheres = [
        ObservableSyntheticSphere(1.0, 0.50, [80.0, -20.0, -180.0]),
        ObservableSyntheticSphere(1.2, 0.50, [70.0, 10.0, -175.0]),
        ObservableSyntheticSphere(1.5, 0.50, [65.0, 20.0, -170.0]),
        ObservableSyntheticSphere(2.0, 0.50, [60.0, 30.0, -165.0]),
    ]
    result = retrieve_profile(
        spheres,
        [140.0],
        retrieval_mode="pointwise",
        tracking_mode="differential",
        drag_model="legacy",
        include_j2_correction=False,
        max_nfev=1000,
    )
    assert result.loc[0, "n_spheres"] == 4
    assert result.loc[0, "n_pairs"] == 6
    assert result.loc[0, "n_independent_differential_modes"] == 3
    assert sphere_pair_count(10) == 45


def test_adaptive_resolution_schedule_preserves_low_altitude_shear_scale():
    assert target_vertical_resolution_km(100.0) == 2.5
    assert target_vertical_resolution_km(105.0) == 2.5
    assert target_vertical_resolution_km(200.0) == 20.0
    grid = np.arange(100.0, 200.1, 2.5)
    knots = build_adaptive_altitude_knots(grid)
    assert 100.0 in knots and 102.5 in knots and 105.0 in knots
    assert np.max(np.diff(knots)) <= 20.0


def test_batch_estimates_relative_cda_scales_and_reports_posterior():
    spheres = make_pair()
    truth_scales = (0.90, 1.10)
    for sphere, scale in zip(spheres, truth_scales):
        measured = []
        for sample_i in range(len(sphere.result)):
            from src.inversion import get_observable_force_terms

            terms = get_observable_force_terms(
                sphere,
                sample_i,
                rho=sphere.true_rho,
                wU=sphere.true_wind_enu[2],
                drag_model="legacy",
                include_j2_correction=False,
            )
            measured.append(
                terms["buoyancy_enu"] + scale * terms["trial_drag_enu"]
            )
        sphere.result[[
            "specific_force_E", "specific_force_N", "specific_force_U"
        ]] = np.asarray(measured)
        sphere.result["specific_force_sigma_m_s2"] = 1.0e-5

    result = retrieve_profile(
        spheres,
        [150.0, 140.0, 130.0],
        tracking_mode="absolute",
        batch_observable="acceleration",
        drag_model="legacy",
        include_j2_correction=False,
        density_curvature_weight=0.0,
        wind_curvature_weight=0.0,
        vertical_wind_prior_weight=0.0,
        cda_scale_prior_sigma_fraction=0.20,
        max_nfev=1500,
        robust_loss="linear",
    )
    assert result["cda_scale_estimated"].all()
    assert result["jacobian_state_count"].iloc[0] > 0
    assert np.isfinite(result["retrieved_rho_sigma"]).all()
    assert np.isfinite(result["retrieved_wE_sigma_m_s"]).all()
    retrieved_ratio = (
        result["retrieved_cda_scale_s2"].iloc[0]
        / result["retrieved_cda_scale_s1"].iloc[0]
    )
    assert retrieved_ratio == pytest.approx(truth_scales[1] / truth_scales[0], rel=0.08)


def test_pointwise_cda_estimation_is_explicitly_rejected():
    with pytest.raises(ValueError, match="requires retrieval_mode='batch'"):
        retrieve_profile(
            make_pair(),
            [140.0],
            retrieval_mode="pointwise",
            estimate_cda_scale=True,
        )


@pytest.mark.parametrize("retrieval_mode", ["pointwise", "batch"])
def test_single_sphere_fixed_vertical_wind_recovers_observable_state(
    retrieval_mode,
):
    sphere = make_pair()[0]
    result = retrieve_profile(
        [sphere],
        [150.0, 140.0, 130.0],
        retrieval_mode=retrieval_mode,
        tracking_mode="absolute",
        batch_observable="acceleration",
        fixed_vertical_wind_m_s=4.0,
        estimate_cda_scale=False,
        drag_model="legacy",
        include_j2_correction=False,
        density_curvature_weight=0.0,
        wind_curvature_weight=0.0,
        vertical_wind_prior_weight=0.0,
        max_nfev=1000,
        robust_loss="linear",
    )
    assert set(result["vertical_wind_fixed"]) == {True}
    assert set(result["n_spheres"]) == {1}
    np.testing.assert_allclose(result["retrieved_rho"], 2.0e-7, rtol=2e-5)
    np.testing.assert_allclose(result["retrieved_wE"], 25.0, atol=2e-3)
    np.testing.assert_allclose(result["retrieved_wN"], -10.0, atol=2e-3)
    np.testing.assert_allclose(result["retrieved_wU"], 4.0, atol=1e-12)
    np.testing.assert_allclose(result["retrieved_wU_sigma_m_s"], 0.0, atol=0.0)


def test_single_sphere_requires_explicit_vertical_wind_assumption():
    with pytest.raises(ValueError, match="requires fixed_vertical_wind_m_s"):
        retrieve_profile(
            [make_pair()[0]],
            [140.0],
            tracking_mode="absolute",
            batch_observable="acceleration",
        )
