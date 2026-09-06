"""Independent truth-side physics for inverse-crime-resistant OSSEs.

This module deliberately does not import :mod:`src.drag`.  Its sphere drag
coefficient is assembled from a conventional continuum correlation and the
closed-form free-molecular diffuse-reflection limit.  It is not claimed to be
the final flight aerodynamic truth.  Its purpose is to keep synthetic data
generation mathematically and computationally distinct from the Loth-based
retrieval model so agreement cannot be guaranteed by shared code.

The continuum expression is the Schiller--Naumann form with a high-Reynolds
number correction.  The free-molecular expression follows the standard
speed-ratio solution used in rarefied-gas sphere analyses.  A Knudsen-number
bridge supplies a transparent mismatch model across regimes.
"""

from __future__ import annotations

from math import erf, exp, pi, sqrt

import numpy as np


SMALL = 1.0e-12
TRUTH_GRAVITATIONAL_PARAMETER_M3_S2 = 397803456512000.0
TRUTH_REFERENCE_RADIUS_M = 6371200.0
TRUTH_J2 = 1.08262668e-3


def independent_gravity_buoyancy_acceleration(
    radius_m, density_kg_m3, volume_m3, mass_kg
):
    """Independent radial central-gravity and buoyancy accelerations."""
    radius = max(float(radius_m), SMALL)
    gravity = -TRUTH_GRAVITATIONAL_PARAMETER_M3_S2 / radius ** 2
    buoyancy = -gravity * float(density_kg_m3) * float(volume_m3) / float(mass_kg)
    return float(gravity), float(buoyancy)


def independent_j2_acceleration_spherical(radius_m, colatitude_rad):
    """Truth-side J2 implementation independent of retrieval force code."""
    radius = max(float(radius_m), SMALL)
    theta = float(colatitude_rad)
    scale = (
        TRUTH_GRAVITATIONAL_PARAMETER_M3_S2 / radius ** 2
        * TRUTH_J2 * (TRUTH_REFERENCE_RADIUS_M / radius) ** 2
    )
    cosine = np.cos(theta)
    sine = np.sin(theta)
    return np.array([
        1.5 * scale * (3.0 * cosine ** 2 - 1.0),
        3.0 * scale * sine * cosine,
        0.0,
    ])


def independent_knudsen_number(reynolds, mach, gamma=1.4):
    """Return a kinetic-theory Knudsen proxy without using retrieval code."""
    re = max(abs(float(reynolds)), SMALL)
    ma = max(abs(float(mach)), SMALL)
    return sqrt(pi * max(float(gamma), SMALL) / 2.0) * ma / re


def continuum_sphere_drag_coefficient(reynolds, mach):
    """Independent continuum/compressible sphere correlation."""
    re = max(abs(float(reynolds)), SMALL)
    ma = max(abs(float(mach)), SMALL)
    cd_incompressible = (
        24.0 / re * (1.0 + 0.15 * re ** 0.687)
        + 0.42 / (1.0 + 42500.0 / re ** 1.16)
    )
    subsonic = cd_incompressible * (1.0 + 0.15 * min(ma, 1.0) ** 2)
    hypersonic = 0.9 + 0.34 / max(ma * ma, SMALL)
    supersonic_weight = 0.5 * (1.0 + np.tanh((ma - 1.2) / 0.25))
    return float((1.0 - supersonic_weight) * subsonic + supersonic_weight * hypersonic)


def free_molecular_sphere_drag_coefficient(
    mach,
    temperature_ratio=1.0,
    accommodation=0.9,
    gamma=1.4,
):
    """Free-molecular sphere drag for a finite molecular speed ratio.

    ``accommodation`` scales the diffuse thermal re-emission contribution;
    zero and one provide explicit specular-like and fully diffuse limits for
    sensitivity studies.
    """
    ma = max(abs(float(mach)), SMALL)
    speed_ratio = max(ma * sqrt(max(float(gamma), SMALL) / 2.0), 1.0e-5)
    s2 = speed_ratio * speed_ratio
    incident = (
        (2.0 * s2 + 1.0) * exp(-s2) / (sqrt(pi) * speed_ratio ** 3)
        + (4.0 * s2 * s2 + 4.0 * s2 - 1.0)
        * erf(speed_ratio) / (2.0 * s2 * s2)
    )
    alpha = float(np.clip(accommodation, 0.0, 1.0))
    thermal = (
        alpha * 2.0 * sqrt(pi) / (3.0 * speed_ratio)
        * sqrt(max(float(temperature_ratio), SMALL))
    )
    return float(incident + thermal)


def independent_sphere_drag_coefficient(
    reynolds,
    mach,
    temperature_atmos_k=288.16,
    temperature_wall_k=288.16,
    accommodation=0.9,
    gamma=1.4,
    transition_kn=0.1,
):
    """Return the independent composite truth-side sphere drag coefficient."""
    re = max(abs(float(reynolds)), SMALL)
    ma = max(abs(float(mach)), SMALL)
    temperature_ratio = max(float(temperature_wall_k), SMALL) / max(
        float(temperature_atmos_k), SMALL
    )
    continuum = continuum_sphere_drag_coefficient(re, ma)
    free_molecular = free_molecular_sphere_drag_coefficient(
        ma,
        temperature_ratio=temperature_ratio,
        accommodation=accommodation,
        gamma=gamma,
    )
    kn = independent_knudsen_number(re, ma, gamma=gamma)
    rarefied_weight = kn / (kn + max(float(transition_kn), SMALL))
    cd = (1.0 - rarefied_weight) * continuum + rarefied_weight * free_molecular
    return float(np.clip(cd, 0.05, 10.0))


def independent_drag_lift_acceleration_spherical(
    velocity_spherical_m_s,
    neutral_wind_spherical_m_s,
    density_kg_m3,
    temperature_atmos_k,
    temperature_wall_k,
    area_m2,
    diameter_m,
    mass_kg,
    cda_scale=1.0,
    accommodation=0.9,
    lift_coefficient=0.0,
    lift_axis_spherical=(0.0, 0.0, 1.0),
):
    """Independent truth-side aerodynamic acceleration.

    Reynolds number, Mach number, drag coefficient, and vector force are all
    evaluated here without importing retrieval-side thermodynamics or drag
    helpers.
    """
    velocity = np.asarray(velocity_spherical_m_s, dtype=float).reshape(3)
    wind = np.asarray(neutral_wind_spherical_m_s, dtype=float).reshape(3)
    relative = velocity - wind
    speed = max(float(np.linalg.norm(relative)), SMALL)
    temperature = max(float(temperature_atmos_k), SMALL)
    viscosity = 1.458e-6 * temperature ** 1.5 / (temperature + 110.4)
    reynolds = (
        float(density_kg_m3) * speed * float(diameter_m)
        / max(viscosity, SMALL)
    )
    gas_constant = 8.314462618
    molar_mass = 28.9647e-3
    gamma = 1.4
    sound_speed = np.sqrt(gamma * gas_constant * temperature / molar_mass)
    mach = speed / max(float(sound_speed), SMALL)
    cd = independent_sphere_drag_coefficient(
        reynolds,
        mach,
        temperature_atmos_k=temperature,
        temperature_wall_k=temperature_wall_k,
        accommodation=accommodation,
        gamma=gamma,
    )
    dynamic_scale = (
        0.5 * float(density_kg_m3) * float(area_m2) * speed ** 2
        / float(mass_kg)
    )
    acceleration = -(
        dynamic_scale * cd * float(cda_scale) * relative / speed
    )
    cl = float(lift_coefficient)
    if cl != 0.0:
        axis = np.asarray(lift_axis_spherical, dtype=float).reshape(3)
        axis /= max(float(np.linalg.norm(axis)), SMALL)
        direction = np.cross(axis, relative)
        direction /= max(float(np.linalg.norm(direction)), SMALL)
        acceleration += dynamic_scale * cl * direction
    return acceleration


def truth_drag_model_metadata():
    """Machine-readable disclosure for manifests and reviewer responses."""
    return {
        "name": "independent_composite",
        "retrieval_code_imported": False,
        "gravity_implementation": "independent literal-constant central plus J2",
        "continuum_component": "Schiller-Naumann plus high-Re correction",
        "rarefied_component": "finite-speed-ratio free-molecular sphere",
        "transition": "Kn/(Kn+0.1)",
        "default_accommodation": 0.9,
        "intended_use": "OSSE truth mismatch and sensitivity, not flight calibration",
    }
