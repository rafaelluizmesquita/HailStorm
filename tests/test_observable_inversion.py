import copy

import numpy as np
import pandas as pd
import pytest

from src.constants import Omega
from src.drag import DragCoeff, Mach, Reynolds
from src.gravity_buoyancy import gravity_force
from src.inversion import (
    compute_observable_force_diagnostics,
    compute_pair_sample_separation,
    get_observable_force_terms,
    get_sphere_target_vector,
    retrieve_profile_with_diagnostics,
)


class ObservableSyntheticSphere:
    """Small equatorial truth case with no stored truth-force columns."""

    def __init__(self, mass, radius, velocity_enu, altitudes_km=(150.0, 140.0, 130.0)):
        self.true_rho = 2.0e-7
        self.true_wind_enu = np.array([25.0, -10.0, 4.0])
        self.velocity_enu = np.asarray(velocity_enu, dtype=float)
        sphere = {
            'mass': float(mass),
            'radius': float(radius),
            'A': np.pi * radius ** 2,
            'V': 4.0 / 3.0 * np.pi * radius ** 3,
            'd': 2.0 * radius,
        }
        self.initparms = {'sphere': sphere}

        rows = []
        for sample_i, altitude_km in enumerate(altitudes_km):
            # At geodetic lat/lon = 0, ENU axes map to ECEF as E=y, N=z, U=x.
            radius_m = 6378137.0 + float(altitude_km) * 1000.0
            velocity_ecef = np.array(
                [self.velocity_enu[2], self.velocity_enu[0], self.velocity_enu[1]],
                dtype=float,
            )
            omega = np.array([0.0, 0.0, Omega])
            position_ecef = np.array([radius_m, 0.0, 0.0])
            coriolis_ecef = -2.0 * np.cross(omega, velocity_ecef)
            centrifugal_ecef = -np.cross(omega, np.cross(omega, position_ecef))
            rotating_enu = np.array(
                [
                    coriolis_ecef[1] + centrifugal_ecef[1],
                    coriolis_ecef[2] + centrifugal_ecef[2],
                    coriolis_ecef[0] + centrifugal_ecef[0],
                ]
            )

            gravity_u = gravity_force(radius_m, sphere) / sphere['mass']
            gravity_enu = np.array([0.0, 0.0, gravity_u])
            buoyancy_enu = -(self.true_rho * sphere['V'] / sphere['mass']) * gravity_enu

            relative_velocity = self.velocity_enu - self.true_wind_enu
            relative_speed = np.linalg.norm(relative_velocity)
            temperature = 240.0
            reynolds = Reynolds(self.true_rho, relative_speed, sphere['d'], temperature)
            mach = Mach(relative_speed, temperature)
            cd = DragCoeff(
                reynolds,
                mach,
                T=temperature,
                TW=temperature,
                model='legacy',
            )
            drag_enu = (
                -self.true_rho
                * sphere['A']
                * cd
                * relative_speed
                / (2.0 * sphere['mass'])
                * relative_velocity
            )
            observed_accel = gravity_enu + rotating_enu + buoyancy_enu + drag_enu
            rows.append(
                {
                    'h_km': float(altitude_km),
                    'gdlat': 0.0,
                    'glon': 0.0,
                    'velE': self.velocity_enu[0],
                    'velN': self.velocity_enu[1],
                    'velU': self.velocity_enu[2],
                    'accel_E': observed_accel[0],
                    'accel_N': observed_accel[1],
                    'accel_U': observed_accel[2],
                    'T_atmos': temperature,
                    'T_sphere': temperature,
                    't_elapsed': float(sample_i),
                }
            )
        self.result = pd.DataFrame(rows, index=np.arange(len(rows), dtype=float))

    def get_gc_coords(self):
        radius_m = (6378137.0 + self.result['h_km'].to_numpy() * 1000.0)
        return radius_m, self.result['gdlat'].to_numpy(), self.result['glon'].to_numpy()


def make_pair():
    return [
        ObservableSyntheticSphere(1.0, 0.50, [80.0, -20.0, -180.0]),
        ObservableSyntheticSphere(0.62, 0.38, [60.0, 30.0, -165.0]),
    ]


def retrieve_one_level(spheres):
    return retrieve_profile_with_diagnostics(
        spheres,
        altitudes_km=[140.0],
        use_log10_rho=True,
        drag_model='legacy',
        residual_mode='observable',
        include_j2_correction=False,
        rho0_init=2.6e-7,
        wU0_init=1.0,
        multistart_wU_guesses=(-20.0, 0.0, 4.0, 20.0),
        rho_bounds=(1.0e-9, 1.0e-5),
        wU_bounds=(-50.0, 50.0),
        tol=1e-10,
        maxfev=3000,
    )


def test_observable_residual_is_zero_for_noiseless_truth_and_has_si_signs():
    sphere = make_pair()[0]
    truth = get_observable_force_terms(
        sphere,
        1,
        rho=sphere.true_rho,
        wU=sphere.true_wind_enu[2],
        drag_model='legacy',
        include_j2_correction=False,
    )
    np.testing.assert_allclose(truth['residual_enu'], 0.0, atol=2e-12)
    assert truth['gravity_enu'][2] < -9.0
    assert truth['coriolis_enu'][0] > 0.0
    assert truth['centrifugal_enu'][2] > 0.0
    assert np.linalg.norm(truth['trial_drag_enu']) < 1.0

    diag = compute_observable_force_diagnostics(
        sphere,
        1,
        sphere.true_rho,
        sphere.true_wind_enu[2],
        drag_model='legacy',
        include_j2_correction=False,
    )
    assert diag['gravity_accel_m_s2'] > diag['trial_drag_accel_m_s2']
    assert diag['residual_accel_m_s2'] < 2e-12


def test_observable_mode_does_not_read_truth_force_columns():
    sphere = make_pair()[0]
    baseline = get_sphere_target_vector(
        sphere, 1, drag_model='legacy', residual_mode='observable',
        include_j2_correction=False,
    )(sphere.true_rho, sphere.true_wind_enu[2])

    forbidden = [
        'accel_dragE', 'accel_dragN', 'accel_dragU',
        'accel_buoyancyE', 'accel_buoyancyN', 'accel_buoyancyU',
        'accel_gravityE', 'accel_gravityN', 'accel_gravityU',
        'accel_coriolisE', 'accel_coriolisN', 'accel_coriolisU',
        'rho', 'Uwind', 'Vwind', 'Wwind',
    ]
    for name in forbidden:
        sphere.result[name] = 1.0e30
    contaminated = get_sphere_target_vector(
        sphere, 1, drag_model='legacy', residual_mode='observable',
        include_j2_correction=False,
    )(sphere.true_rho, sphere.true_wind_enu[2])
    np.testing.assert_array_equal(contaminated, baseline)

    sphere.result = sphere.result.drop(columns=forbidden)
    after_drop = get_sphere_target_vector(
        sphere, 1, drag_model='legacy', residual_mode='observable',
        include_j2_correction=False,
    )(sphere.true_rho, sphere.true_wind_enu[2])
    np.testing.assert_array_equal(after_drop, baseline)
    with pytest.raises(KeyError):
        get_sphere_target_vector(
            sphere, 1, drag_model='legacy', residual_mode='legacy'
        )


def test_observable_mode_recovers_noiseless_density_and_vertical_wind():
    spheres = make_pair()
    result = retrieve_one_level(spheres).iloc[0]
    assert result['residual_mode'] == 'observable'
    assert np.isclose(result['retrieved_rho'], spheres[0].true_rho, rtol=2e-3)
    assert np.isclose(result['retrieved_wU'], spheres[0].true_wind_enu[2], atol=0.05)
    assert result['residual_accel_m_s2_s1'] < 1e-8
    assert result['residual_accel_m_s2_s2'] < 1e-8


def test_reconstructed_acceleration_error_changes_the_retrieval():
    clean = make_pair()
    noisy = copy.deepcopy(clean)
    # Deterministic acceleration errors stand in for a changed navigation-noise
    # realization after position differentiation.
    noisy[0].result.loc[:, 'accel_E'] += 8.0e-4
    noisy[0].result.loc[:, 'accel_U'] -= 5.0e-4
    noisy[1].result.loc[:, 'accel_N'] -= 7.0e-4
    noisy[1].result.loc[:, 'accel_U'] += 4.0e-4

    clean_result = retrieve_one_level(clean).iloc[0]
    noisy_result = retrieve_one_level(noisy).iloc[0]
    density_change = abs(noisy_result['retrieved_rho'] - clean_result['retrieved_rho'])
    vertical_wind_change = abs(noisy_result['retrieved_wU'] - clean_result['retrieved_wU'])
    assert density_change > 1.0e-10
    assert vertical_wind_change > 0.01


def test_pair_separation_interpolates_truth_altitude_crossing_times():
    spheres = make_pair()
    spheres[1].result.loc[:, 't_elapsed'] += 0.25
    spheres[1].result.loc[:, 'glon'] += 0.01

    separation = compute_pair_sample_separation(
        spheres[0], 1, spheres[1], 1, altitude_km=140.0
    )

    assert separation['separation_diagnostic_source'] == (
        'interpolated_truth_altitude_crossing'
    )
    assert np.isclose(separation['sample_dt_s'], 0.25)
    assert separation['separation_horizontal_m'] > 1000.0
    assert np.isclose(separation['separation_vertical_m'], 0.0)
