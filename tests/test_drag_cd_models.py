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
