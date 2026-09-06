import numpy as np

from src.sensor_models import (
    antipodal_sensor_locations,
    simulate_body_frame_accelerometer_array,
)


def test_sensor_locations_are_antipodal_and_within_sphere():
    locations = antipodal_sensor_locations(6, radius_m=0.2)
    np.testing.assert_allclose(locations[0::2], -locations[1::2])
    np.testing.assert_allclose(np.linalg.norm(locations, axis=1), 0.2)


def test_ideal_antipodal_array_cancels_rotation_and_recovers_force():
    times = np.linspace(0.0, 20.0, 101)
    truth = np.column_stack([
        np.full_like(times, 2.0e-5),
        np.full_like(times, -3.0e-5),
        np.full_like(times, 8.0e-5),
    ])
    measured, metadata = simulate_body_frame_accelerometer_array(
        truth,
        times,
        np.random.default_rng(4),
        n_triads=6,
        installation_radius_m=0.3,
        spin_rate_hz=1.0,
        angular_acceleration_rad_s2=0.2,
    )
    np.testing.assert_allclose(measured, truth, atol=2.0e-15)
    assert metadata["rotational_acceleration_rms_m_s2"].max() > 1.0


def test_body_array_errors_are_seeded_and_nonzero():
    times = np.arange(20.0)
    truth = np.tile([1.0e-4, 2.0e-4, -1.0e-4], (len(times), 1))
    kwargs = dict(
        n_triads=6,
        per_triad_bias_sigma_m_s2=1.0e-6,
        per_triad_scale_sigma=1.0e-3,
        per_triad_misalignment_sigma_rad=1.0e-3,
        effective_white_sigma_m_s2=1.0e-7,
        attitude_registration_sigma_rad=1.0e-3,
    )
    first, _ = simulate_body_frame_accelerometer_array(
        truth, times, np.random.default_rng(7), **kwargs
    )
    second, _ = simulate_body_frame_accelerometer_array(
        truth, times, np.random.default_rng(7), **kwargs
    )
    np.testing.assert_array_equal(first, second)
    assert np.max(np.abs(first - truth)) > 1.0e-8
