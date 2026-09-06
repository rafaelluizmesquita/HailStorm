from datetime import datetime

import numpy as np
import warnings

from src.drag import (
    DragCoeff,
    DragCoeffAllRegime,
    DragCoeffLegacy,
    Mach,
    calculate_dragaccel_vector,
    compare_drag_models,
    gamma_mixture_from_species,
)
from src.truth_physics import (
    free_molecular_sphere_drag_coefficient,
    independent_gravity_buoyancy_acceleration,
    independent_drag_lift_acceleration_spherical,
    independent_j2_acceleration_spherical,
    independent_sphere_drag_coefficient,
    truth_drag_model_metadata,
)
from src.gravity_buoyancy import (
    buoyancy_force,
    gravity_force,
    j2_acceleration_spherical,
)
from src.sphere import calculate_forces


def test_dragcoeff_default_is_all_regime():
    Re = np.array([0.5, 5.0, 50.0, 500.0, 5e4])
    M = np.array([0.2, 0.8, 1.0, 1.8, 3.0])
    cd_default = DragCoeff(Re, M)
    cd_all = DragCoeffAllRegime(Re, M)
    assert np.allclose(cd_default, cd_all, rtol=1e-12, atol=1e-12)


def test_all_regime_cd_is_finite_positive():
    Re = np.geomspace(1e-4, 1e6, 200)
    M = np.geomspace(1e-3, 8.0, 200)
    cd = DragCoeffAllRegime(Re, M, gamma=1.4)
    assert np.all(np.isfinite(cd))
    assert np.all(cd > 0.0)


def test_compare_helper_keys():
    out = compare_drag_models(Re=np.array([1.0, 100.0]), M=np.array([0.3, 2.0]), gamma=1.4)
    for k in ("Re", "M", "Kn", "Cd_legacy", "Cd_all_regime", "abs_diff", "rel_diff"):
        assert k in out


def test_legacy_smooth_reduces_mach1_jump():
    Re = 100.0
    m1 = 1.0 - 1e-6
    m2 = 1.0 + 1e-6

    cd_raw_1 = DragCoeffLegacy(Re, m1)
    cd_raw_2 = DragCoeffLegacy(Re, m2)
    jump_raw = np.abs(cd_raw_2 - cd_raw_1) / np.maximum(np.abs((cd_raw_1 + cd_raw_2) / 2.0), 1e-13)

    cd_s_1 = DragCoeff(Re, m1, model="legacy_smooth")
    cd_s_2 = DragCoeff(Re, m2, model="legacy_smooth")
    jump_s = np.abs(cd_s_2 - cd_s_1) / np.maximum(np.abs((cd_s_1 + cd_s_2) / 2.0), 1e-13)

    assert jump_s < jump_raw


def test_mixture_gamma_reasonable_bounds():
    species = {
        "N2": 6.0,
        "O2": 2.0,
        "O": 1.0,
        "He": 0.5,
        "H": 0.1,
        "Ar": 0.1,
        "N": 0.2,
        "NO": 0.8,
    }
    g = gamma_mixture_from_species(species)
    assert 1.39 <= g <= 1.667


def test_pure_monatomic_gamma_limit():
    species = {"O": 1.0}
    g = gamma_mixture_from_species(species)
    assert np.isclose(g, 5.0 / 3.0, rtol=1e-3, atol=1e-4)


def test_pure_diatomic_gamma_limit():
    species = {"N2": 1.0}
    g = gamma_mixture_from_species(species)
    assert np.isclose(g, 7.0 / 5.0, rtol=1e-3, atol=1e-4)


def test_mach_changes_with_composition():
    speed = 600.0
    T = 700.0

    mono = {"O": 1.0}
    di = {"N2": 1.0}

    M_mono = Mach(speed, T, species_number_density=mono)
    M_di = Mach(speed, T, species_number_density=di)
    assert np.isfinite(M_mono)
    assert np.isfinite(M_di)
    assert not np.isclose(M_mono, M_di)


def test_re45_transition_is_smooth():
    Re_zoom = np.linspace(35.0, 55.0, 801)
    M = np.full_like(Re_zoom, 1.2)
    cd = DragCoeffAllRegime(Re_zoom, M, gamma=1.4)

    # Continuity proxy near the center transition.
    i = np.argmin(np.abs(Re_zoom - 45.0))
    left = cd[i - 1]
    right = cd[i + 1]
    rel_jump = np.abs(right - left) / np.maximum(np.abs(cd[i]), 1e-13)
    assert rel_jump < 0.03


def test_legacy_drag_returns_real_finite_positive_values():
    Re = np.array([-1e-6, -1.0, 0.0, 1.0, 100.0, 1e6])
    M = np.array([-0.5, 0.0, 0.5, 1.0, 2.0, 4.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cd = DragCoeffLegacy(Re, M, T=700.0, TW=900.0)
    assert np.all(np.isfinite(cd))
    assert np.all(np.isreal(cd))
    assert np.all(cd > 0.0)


def test_drag_diagnostics_use_composition_aware_mach():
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
        return_drag_diagnostics=True,
    )

    _, diag_he = calculate_dragaccel_vector(species_number_density={"He": 1.0}, **common)
    _, diag_n2 = calculate_dragaccel_vector(species_number_density={"N2": 1.0}, **common)

    assert np.isfinite(diag_he["Mach"])
    assert np.isfinite(diag_n2["Mach"])
    assert not np.isclose(diag_he["Mach"], diag_n2["Mach"])


def test_independent_truth_drag_is_finite_and_not_identical_to_retrieval_model():
    re = np.geomspace(1.0e-4, 1.0e5, 40)
    mach = np.geomspace(0.05, 6.0, 40)
    truth = DragCoeff(re, mach, T=700.0, TW=500.0, model="independent_truth")
    retrieval = DragCoeff(re, mach, T=700.0, TW=500.0, model="all_regime")
    assert np.all(np.isfinite(truth))
    assert np.all(truth > 0.0)
    assert np.nanmax(np.abs(truth - retrieval) / retrieval) > 0.02


def test_truth_module_discloses_no_retrieval_import_and_accommodation_sensitivity():
    metadata = truth_drag_model_metadata()
    assert metadata["retrieval_code_imported"] is False
    diffuse = free_molecular_sphere_drag_coefficient(
        3.0, temperature_ratio=1.2, accommodation=1.0
    )
    specular_like = free_molecular_sphere_drag_coefficient(
        3.0, temperature_ratio=1.2, accommodation=0.0
    )
    assert diffuse > specular_like
    assert independent_sphere_drag_coefficient(1.0, 2.0) > 0.0


def test_truth_force_implementation_is_independent_but_physically_equivalent():
    sphere = {"mass": 1.7, "V": 0.52}
    radius = 6.55e6
    density = 3.0e-7
    gravity, buoyancy = independent_gravity_buoyancy_acceleration(
        radius, density, sphere["V"], sphere["mass"]
    )
    np.testing.assert_allclose(
        gravity, gravity_force(radius, sphere) / sphere["mass"], rtol=1e-14
    )
    np.testing.assert_allclose(
        buoyancy,
        buoyancy_force(radius, density, sphere) / sphere["mass"],
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        independent_j2_acceleration_spherical(radius, 0.8),
        j2_acceleration_spherical(radius, 0.8),
        rtol=1e-14,
    )


def test_independent_truth_aerodynamic_vector_is_finite_and_opposes_motion():
    velocity = np.array([-150.0, 800.0, 300.0])
    acceleration = independent_drag_lift_acceleration_spherical(
        velocity,
        [10.0, -20.0, 0.0],
        density_kg_m3=2.0e-8,
        temperature_atmos_k=700.0,
        temperature_wall_k=500.0,
        area_m2=np.pi * 0.5 ** 2,
        diameter_m=1.0,
        mass_kg=1.0,
    )
    assert np.all(np.isfinite(acceleration))
    assert np.dot(acceleration, velocity - np.array([10.0, -20.0, 0.0])) < 0.0


def test_shared_drag_control_uses_retrieval_drag_with_independent_forces():
    sphere = {
        "A": np.pi * 0.5 ** 2,
        "V": 4.0 / 3.0 * np.pi * 0.5 ** 3,
        "d": 1.0,
        "mass": 1.0,
    }

    def atmosphere(_time, _alt_km, _lat, _lon):
        return 2.0e-8, 700.0

    def wind(_time, _alt_km, _lat, _lon):
        return np.array([0.0, 0.0, 0.0])

    common = dict(
        T=datetime(2018, 1, 1), r=6.55e6, t=0.8, p=1.1,
        rdot=-300.0, tdot=8.0e-5, pdot=6.0e-5, sphere=sphere,
        atmosfunc=atmosphere, neutralwindfunc=wind, return_debug=True,
        include_j2=True, force_model="independent_truth",
    )
    independent = calculate_forces(
        **common, drag_model="independent_truth"
    )
    shared_drag = calculate_forces(**common, drag_model="all_regime")

    np.testing.assert_allclose(independent[0], shared_drag[0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(independent[1], shared_drag[1], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(independent[-1], shared_drag[-1], rtol=0.0, atol=0.0)
    assert not np.allclose(independent[2], shared_drag[2], rtol=1.0e-3, atol=0.0)
