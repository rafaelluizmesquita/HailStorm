"""Joint, multi-sphere neutral-atmosphere retrievals.

The public :func:`retrieve_profile` entry point defaults to a profile-batch,
four-variable inversion with a differential-tracking covariance model.  The
older altitude-local two-variable algorithms remain available through
``retrieval_mode='pointwise', variable_mode='staged'`` and
``retrieval_mode='batch', variable_mode='staged'``.

This module intentionally consumes only reconstructed position, velocity, and
acceleration through :func:`src.inversion.get_observable_force_terms`.  OSSE
truth density, wind, and stored force columns are used only by downstream
scoring code, never by the objective.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import optimize

from .drag import DragCoeff, Mach, Reynolds
from .inversion import (
    compute_navigation_osse_diagnostics,
    compute_observable_force_diagnostics,
    compute_pair_atmospheric_mismatch,
    compute_pair_sample_separation,
    get_observable_force_terms,
    retrieve_profile_regularized,
    retrieve_profile_with_diagnostics,
)


DEFAULT_MIN_RESOLUTION_KM = 2.5
DEFAULT_MAX_RESOLUTION_KM = 20.0
DEFAULT_RESOLUTION_LOW_ALT_KM = 105.0
DEFAULT_RESOLUTION_HIGH_ALT_KM = 200.0


def target_vertical_resolution_km(
    altitude_km,
    min_resolution_km=DEFAULT_MIN_RESOLUTION_KM,
    max_resolution_km=DEFAULT_MAX_RESOLUTION_KM,
    low_altitude_km=DEFAULT_RESOLUTION_LOW_ALT_KM,
    high_altitude_km=DEFAULT_RESOLUTION_HIGH_ALT_KM,
):
    """Altitude-dependent target resolution requested for the profile state."""
    altitude = np.asarray(altitude_km, dtype=float)
    fraction = (altitude - float(low_altitude_km)) / max(
        float(high_altitude_km) - float(low_altitude_km), np.finfo(float).eps
    )
    fraction = np.clip(fraction, 0.0, 1.0)
    result = float(min_resolution_km) + fraction * (
        float(max_resolution_km) - float(min_resolution_km)
    )
    return float(result) if result.ndim == 0 else result


def build_adaptive_altitude_knots(
    altitudes_km,
    min_resolution_km=DEFAULT_MIN_RESOLUTION_KM,
    max_resolution_km=DEFAULT_MAX_RESOLUTION_KM,
):
    """Build state knots with 2.5-km spacing low and <=20-km high."""
    altitudes = np.sort(np.unique(np.asarray(altitudes_km, dtype=float)))
    if altitudes.size == 0:
        raise ValueError("altitudes_km must contain at least one finite altitude")
    if not np.all(np.isfinite(altitudes)):
        raise ValueError("altitudes_km must be finite")
    if altitudes.size == 1:
        return altitudes.copy()

    low, high = float(altitudes[0]), float(altitudes[-1])
    knots = [low]
    while knots[-1] < high:
        step = target_vertical_resolution_km(
            knots[-1],
            min_resolution_km=min_resolution_km,
            max_resolution_km=max_resolution_km,
        )
        candidates = altitudes[altitudes >= knots[-1] + step - 1.0e-12]
        if candidates.size == 0:
            break
        candidate = float(candidates[0])
        if candidate >= high:
            break
        knots.append(candidate)
    if not np.isclose(knots[-1], high):
        knots.append(high)
    return np.asarray(knots, dtype=float)


def sphere_pair_count(n_spheres):
    n = int(n_spheres)
    if n < 1:
        raise ValueError("n_spheres must be positive")
    return n * (n - 1) // 2


@dataclass(frozen=True)
class _Sample:
    sphere: object
    sample_i: int
    velocity_enu: np.ndarray
    measured_non_grav_enu: np.ndarray
    gravity_enu: np.ndarray
    deterministic_enu: np.ndarray
    temperature_atmos_k: float
    temperature_sphere_k: float
    mass_kg: float
    area_m2: float
    volume_m3: float
    diameter_m: float
    enu_to_ecef: np.ndarray
    altitude_km: float
    measurement_source: str
    specific_force_sigma_m_s2: float


def _nearest_alt_index(sphere, altitude_km):
    return int(np.nanargmin(np.abs(
        sphere.result["h_km"].to_numpy(dtype=float) - float(altitude_km)
    )))


def _sample_time(sphere, sample_i):
    row = sphere.result.iloc[int(sample_i)]
    if "t_elapsed" in sphere.result.columns:
        return float(row["t_elapsed"])
    return float(sphere.result.index[int(sample_i)])


def _nearest_time_index(sphere, time_s):
    if "t_elapsed" in sphere.result.columns:
        time_values = sphere.result["t_elapsed"].to_numpy(dtype=float)
    else:
        time_values = np.asarray(sphere.result.index, dtype=float)
    return int(np.nanargmin(np.abs(time_values - float(time_s))))


def _prepare_sample(sphere, sample_i, include_j2_correction=True):
    terms = get_observable_force_terms(
        sphere,
        sample_i,
        include_j2_correction=include_j2_correction,
    )
    row = sphere.result.iloc[int(sample_i)]
    props = sphere.initparms["sphere"]
    latitude = np.deg2rad(float(row["gdlat"]))
    longitude = np.deg2rad(float(row["glon"]))
    slat, clat = np.sin(latitude), np.cos(latitude)
    slon, clon = np.sin(longitude), np.cos(longitude)
    ecef_to_enu = np.array([
        [-slon, clon, 0.0],
        [-slat * clon, -slat * slon, clat],
        [clat * clon, clat * slon, slat],
    ])
    direct_columns = (
        "specific_force_E", "specific_force_N", "specific_force_U"
    )
    if all(name in sphere.result.columns for name in direct_columns):
        measured_non_grav_enu = row[list(direct_columns)].to_numpy(dtype=float)
        measurement_source = "accelerometer_specific_force"
        specific_force_sigma = float(
            row.get("specific_force_sigma_m_s2", np.nan)
        )
    else:
        measured_non_grav_enu = np.asarray(
            terms["measured_non_grav_enu"], dtype=float
        )
        measurement_source = "navigation_derived_acceleration"
        specific_force_sigma = np.nan

    return _Sample(
        sphere=sphere,
        sample_i=int(sample_i),
        velocity_enu=np.asarray(terms["velocity_enu"], dtype=float),
        measured_non_grav_enu=measured_non_grav_enu,
        gravity_enu=np.asarray(terms["gravity_enu"], dtype=float),
        deterministic_enu=np.asarray(
            terms["gravity_enu"] + terms["rotating_frame_enu"], dtype=float
        ),
        temperature_atmos_k=float(row["T_atmos"]),
        temperature_sphere_k=float(row["T_sphere"]),
        mass_kg=float(props["mass"]),
        area_m2=float(props["A"]),
        volume_m3=float(props["V"]),
        diameter_m=float(props["d"]),
        enu_to_ecef=ecef_to_enu.T,
        altitude_km=float(row["h_km"]),
        measurement_source=measurement_source,
        specific_force_sigma_m_s2=specific_force_sigma,
    )


@dataclass(frozen=True)
class _IntegratedPositionSample:
    nodes: tuple
    quadrature_weights_s2: np.ndarray
    observed_second_difference_ecef_m: np.ndarray
    deterministic_integral_ecef_m: np.ndarray
    half_window_s: float


def joint_force_residual(sample, rho, wind_enu, drag_model="all_regime",
                         output_frame="enu", cda_scale=1.0):
    """Return observed minus modeled non-gravitational acceleration [m/s2]."""
    rho = float(rho)
    wind = np.asarray(wind_enu, dtype=float)
    relative_velocity = sample.velocity_enu - wind
    relative_speed = float(np.linalg.norm(relative_velocity))
    reynolds = Reynolds(
        rho, relative_speed, sample.diameter_m, sample.temperature_atmos_k
    )
    mach = Mach(relative_speed, sample.temperature_atmos_k)
    cd = float(DragCoeff(
        reynolds,
        mach,
        T=sample.temperature_atmos_k,
        TW=sample.temperature_sphere_k,
        model=drag_model,
    ))
    buoyancy = -(rho * sample.volume_m3 / sample.mass_kg) * sample.gravity_enu
    drag_scale = (
        rho * sample.area_m2 * cd * float(cda_scale) * relative_speed
        / (2.0 * sample.mass_kg)
    )
    trial_drag = -drag_scale * relative_velocity
    residual_enu = sample.measured_non_grav_enu - buoyancy - trial_drag
    if str(output_frame).strip().lower() == "ecef":
        return sample.enu_to_ecef @ residual_enu
    return residual_enu


def joint_modeled_non_grav_acceleration(sample, rho, wind_enu,
                                        drag_model="all_regime",
                                        output_frame="ecef", cda_scale=1.0):
    """Modeled buoyancy plus drag acceleration, without observed acceleration."""
    rho = float(rho)
    wind = np.asarray(wind_enu, dtype=float)
    relative_velocity = sample.velocity_enu - wind
    relative_speed = float(np.linalg.norm(relative_velocity))
    reynolds = Reynolds(
        rho, relative_speed, sample.diameter_m, sample.temperature_atmos_k
    )
    mach = Mach(relative_speed, sample.temperature_atmos_k)
    cd = float(DragCoeff(
        reynolds, mach, T=sample.temperature_atmos_k,
        TW=sample.temperature_sphere_k, model=drag_model,
    ))
    buoyancy = -(rho * sample.volume_m3 / sample.mass_kg) * sample.gravity_enu
    drag = -(
        rho * sample.area_m2 * cd * float(cda_scale) * relative_speed
        / (2.0 * sample.mass_kg)
    ) * relative_velocity
    modeled = buoyancy + drag
    return sample.enu_to_ecef @ modeled if output_frame == "ecef" else modeled


def _build_integrated_position_sample(sphere, center_i, half_window_points,
                                      include_j2_correction=True,
                                      quadrature_nodes=7):
    result = sphere.result
    center_i = int(center_i)
    half = int(max(2, half_window_points))
    half = min(half, center_i, len(result) - center_i - 1)
    if half < 2:
        raise ValueError("trajectory does not contain a complete batch window")
    candidate_indices = np.linspace(
        center_i - half, center_i + half, int(max(3, quadrature_nodes))
    )
    node_indices = np.unique(np.rint(candidate_indices).astype(int))
    times = (
        result["t_elapsed"].to_numpy(dtype=float)
        if "t_elapsed" in result.columns else np.asarray(result.index, dtype=float)
    )
    center_time = float(times[center_i])
    tau = times[node_indices] - center_time
    half_window_s = float(min(
        center_time - times[center_i - half],
        times[center_i + half] - center_time,
    ))
    kernel = np.maximum(half_window_s - np.abs(tau), 0.0)
    # Trapezoidal quadrature weights for integral kernel * acceleration dt.
    dt_weights = np.empty_like(tau)
    dt_weights[0] = 0.5 * (tau[1] - tau[0])
    dt_weights[-1] = 0.5 * (tau[-1] - tau[-2])
    if len(tau) > 2:
        dt_weights[1:-1] = 0.5 * (tau[2:] - tau[:-2])
    weights = kernel * dt_weights

    positions_m = 1000.0 * result[
        ["xecef", "yecef", "zecef"]
    ].to_numpy(dtype=float)
    observed = (
        positions_m[center_i + half]
        - 2.0 * positions_m[center_i]
        + positions_m[center_i - half]
    )
    nodes = tuple(
        _prepare_sample(
            sphere, int(sample_i), include_j2_correction=include_j2_correction
        )
        for sample_i in node_indices
    )
    deterministic = np.sum([
        weight * node.enu_to_ecef @ node.deterministic_enu
        for weight, node in zip(weights, nodes)
    ], axis=0)
    return _IntegratedPositionSample(
        nodes=nodes,
        quadrature_weights_s2=weights,
        observed_second_difference_ecef_m=observed,
        deterministic_integral_ecef_m=np.asarray(deterministic, dtype=float),
        half_window_s=half_window_s,
    )


def _tracking_whitener(
    n_spheres,
    tracking_mode,
    absolute_accel_sigma_m_s2,
    common_accel_sigma_m_s2,
    relative_accel_sigma_m_s2,
    retain_common_mode=False,
):
    mode = str(tracking_mode).strip().lower()
    n = int(n_spheres)
    if mode == "absolute":
        sigma = max(float(absolute_accel_sigma_m_s2), np.finfo(float).eps)
        return np.eye(n) / sigma
    elif mode == "differential":
        # Orthonormal Helmert contrasts span exactly the N-1 relative modes.
        # They are equivalent to all pair differences without treating the
        # N(N-1)/2 correlated pairs as independent observations.
        contrasts = np.zeros((n - 1, n), dtype=float)
        for row in range(n - 1):
            k = row + 1
            contrasts[row, :k] = 1.0 / np.sqrt(k * (k + 1.0))
            contrasts[row, k] = -k / np.sqrt(k * (k + 1.0))
        relative_sigma = max(
            float(relative_accel_sigma_m_s2), np.finfo(float).eps
        )
        transforms = [contrasts / relative_sigma]
        if retain_common_mode:
            common_sigma = np.sqrt(
                n * float(common_accel_sigma_m_s2) ** 2 + relative_sigma ** 2
            )
            transforms.append(
                np.ones((1, n), dtype=float) / np.sqrt(n) / common_sigma
            )
        return np.vstack(transforms)
    else:
        raise ValueError("tracking_mode must be 'differential' or 'absolute'")
    raise AssertionError("unreachable")


def _whiten_residual_matrix(residual_matrix, transform):
    # Rows are spheres and columns are vector components.  The transform
    # contains either absolute modes or N-1 orthonormal relative contrasts.
    return (transform @ np.asarray(residual_matrix, dtype=float)).ravel()


def _profile_initial_density(altitudes_km, rho_reference_100km=5.0e-7,
                             density_scale_height_km=13.0):
    altitude = np.asarray(altitudes_km, dtype=float)
    return float(rho_reference_100km) * np.exp(
        -(altitude - 100.0) / float(density_scale_height_km)
    )


def _interpolate_profile(knots, values, altitudes):
    return np.interp(np.asarray(altitudes, dtype=float), knots, values)


def _curvature_residual(values, knots, scale):
    values = np.asarray(values, dtype=float)
    if values.size < 3:
        return np.empty(0, dtype=float)
    slopes = np.diff(values) / np.diff(knots)
    dz = 0.5 * (np.diff(knots)[:-1] + np.diff(knots)[1:])
    return np.diff(slopes) * dz / float(scale)


def _linearized_posterior(optimizer, lower, upper):
    """Return a local Gauss--Newton posterior from the whitened Jacobian.

    The residual vector already includes measurement whitening and explicit
    priors, so ``(J.T J)^-1`` is the appropriate local covariance.  A
    pseudoinverse is intentional: rank and condition diagnostics disclose
    directions that remain weakly identified instead of making optimizer
    success stand in for identifiability.
    """
    jacobian = np.asarray(getattr(optimizer, "jac", np.empty((0, 0))), dtype=float)
    n_state = int(np.asarray(getattr(optimizer, "x", [])).size)
    if jacobian.ndim != 2 or jacobian.shape[1] != n_state or n_state == 0:
        return {
            "covariance": np.full((n_state, n_state), np.nan),
            "rank": 0,
            "condition_number": np.inf,
            "smallest_singular_value": np.nan,
            "largest_singular_value": np.nan,
            "bound_fraction": np.nan,
        }
    _, singular, right_vectors = np.linalg.svd(jacobian, full_matrices=False)
    tolerance = (
        np.finfo(float).eps * max(jacobian.shape) * singular[0]
        if singular.size else np.inf
    )
    rank = int(np.count_nonzero(singular > tolerance))
    smallest = float(singular[-1]) if singular.size else np.nan
    largest = float(singular[0]) if singular.size else np.nan
    condition = (
        float(largest / smallest)
        if singular.size and smallest > tolerance else np.inf
    )
    covariance_cutoff = 1.0e-12 * largest if np.isfinite(largest) else np.inf
    inverse_variance = np.zeros_like(singular)
    resolved = singular > covariance_cutoff
    inverse_standard = np.zeros_like(singular)
    inverse_standard[resolved] = 1.0 / np.maximum(
        singular[resolved], 1.0e-75
    )
    inverse_variance[resolved] = np.square(inverse_standard[resolved])
    covariance = np.zeros((n_state, n_state), dtype=float)
    # An explicit outer-product sum avoids platform BLAS warnings triggered
    # when resolved and truncated-null singular directions differ by hundreds
    # of orders of magnitude.
    for vector, weight in zip(right_vectors, inverse_variance):
        if weight > 0.0 and np.isfinite(weight):
            covariance += weight * np.outer(vector, vector)
    state = np.asarray(optimizer.x, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    span = np.maximum(upper - lower, np.finfo(float).eps)
    near_bound = ((state - lower) / span < 1.0e-5) | (
        (upper - state) / span < 1.0e-5
    )
    active_mask = np.asarray(
        getattr(optimizer, "active_mask", np.zeros(n_state)), dtype=int
    )
    return {
        "covariance": covariance,
        "rank": rank,
        "condition_number": condition,
        "smallest_singular_value": smallest,
        "largest_singular_value": largest,
        "bound_fraction": float(np.mean(near_bound | (active_mask != 0))),
    }


def _interpolation_matrix(knots, altitudes):
    """Linear map from knot values to requested altitude values."""
    knots = np.asarray(knots, dtype=float)
    altitudes = np.asarray(altitudes, dtype=float)
    matrix = np.zeros((len(altitudes), len(knots)), dtype=float)
    for row, altitude in enumerate(altitudes):
        if altitude <= knots[0]:
            matrix[row, 0] = 1.0
        elif altitude >= knots[-1]:
            matrix[row, -1] = 1.0
        else:
            right = int(np.searchsorted(knots, altitude, side="right"))
            left = right - 1
            fraction = (altitude - knots[left]) / (knots[right] - knots[left])
            matrix[row, left] = 1.0 - fraction
            matrix[row, right] = fraction
    return matrix


def _assemble_output(
    spheres,
    altitudes,
    rho,
    winds,
    samples_by_alt,
    optimizer,
    retrieval_mode,
    tracking_mode,
    variable_mode,
    knots,
    data_residual_norm,
    regularization_norm,
    include_j2_correction,
    drag_model,
    cda_scales=None,
    cda_scale_estimated=False,
    posterior=None,
):
    pair_indices = list(combinations(range(len(spheres)), 2))
    residual_frame = "ecef" if str(tracking_mode).lower() == "differential" else "enu"
    if cda_scales is None:
        cda_scales = np.ones(len(spheres), dtype=float)
    cda_scales = np.asarray(cda_scales, dtype=float)
    rows = []
    for altitude_i, altitude in enumerate(altitudes):
        raw = np.vstack([
            joint_force_residual(
                sample, rho[altitude_i], winds[altitude_i], drag_model,
                output_frame=residual_frame, cda_scale=cda_scales[sphere_i],
            )
            for sphere_i, sample in enumerate(samples_by_alt[altitude_i])
        ])
        pair_norms = [
            float(np.linalg.norm(raw[i] - raw[j])) for i, j in pair_indices
        ]
        row = {
            "alt_km": float(altitude),
            "retrieved_rho": float(rho[altitude_i]),
            "retrieved_wE": float(winds[altitude_i, 0]),
            "retrieved_wN": float(winds[altitude_i, 1]),
            "retrieved_wU": float(winds[altitude_i, 2]),
            "retrieval_mode": str(retrieval_mode),
            "tracking_mode": str(tracking_mode),
            "variable_mode": str(variable_mode),
            "n_spheres": int(len(spheres)),
            "n_pairs": int(len(pair_indices)),
            "n_independent_differential_modes": int(max(len(spheres) - 1, 0)),
            "adaptive_state_knot_count": int(len(knots)),
            "target_vertical_resolution_km": target_vertical_resolution_km(altitude),
            "absolute_force_residual_rms_m_s2": float(np.sqrt(np.mean(raw ** 2))),
            "pair_force_residual_rms_m_s2": (
                float(np.sqrt(np.mean(np.square(pair_norms)))) if pair_norms else np.nan
            ),
            "optimizer_success": bool(getattr(optimizer, "success", False)),
            "optimizer_status": int(getattr(optimizer, "status", -1)),
            "optimizer_message": str(getattr(optimizer, "message", "")),
            "optimizer_nfev": int(getattr(optimizer, "nfev", -1)),
            "objective_value": float(2.0 * getattr(optimizer, "cost", np.nan)),
            "data_residual_norm": float(data_residual_norm),
            "regularization_residual_norm": float(regularization_norm),
            "regularization_fraction": float(
                regularization_norm ** 2
                / max(data_residual_norm ** 2 + regularization_norm ** 2,
                      np.finfo(float).tiny)
            ),
            "drag_model": str(drag_model),
            "residual_mode": "observable_joint",
            "cda_scale_estimated": bool(cda_scale_estimated),
        }
        if posterior is not None:
            row.update({
                "posterior_approximation": "local_gauss_newton_whitened",
                "jacobian_rank": int(posterior["rank"]),
                "jacobian_state_count": int(posterior["state_count"]),
                "jacobian_full_rank": bool(
                    posterior["rank"] == posterior["state_count"]
                ),
                "jacobian_condition_number": float(
                    posterior["condition_number"]
                ),
                "jacobian_smallest_singular_value": float(
                    posterior["smallest_singular_value"]
                ),
                "state_bound_fraction": float(posterior["bound_fraction"]),
                "prior_dominated_state_fraction": float(
                    posterior["prior_dominated_state_fraction"]
                ),
                "retrieved_rho_sigma": float(posterior["rho_sigma"][altitude_i]),
                "retrieved_rho_relative_sigma_pct": float(
                    100.0 * posterior["rho_sigma"][altitude_i]
                    / max(rho[altitude_i], np.finfo(float).tiny)
                ),
                "retrieved_wE_sigma_m_s": float(
                    posterior["wind_sigma"][altitude_i, 0]
                ),
                "retrieved_wN_sigma_m_s": float(
                    posterior["wind_sigma"][altitude_i, 1]
                ),
                "retrieved_wU_sigma_m_s": float(
                    posterior["wind_sigma"][altitude_i, 2]
                ),
                "density_prior_information_fraction": float(
                    posterior["profile_prior_fraction"][altitude_i, 0]
                ),
                "wE_prior_information_fraction": float(
                    posterior["profile_prior_fraction"][altitude_i, 1]
                ),
                "wN_prior_information_fraction": float(
                    posterior["profile_prior_fraction"][altitude_i, 2]
                ),
                "wU_prior_information_fraction": float(
                    posterior["profile_prior_fraction"][altitude_i, 3]
                ),
            })
            row["retrieved_rho_ci95_low"] = max(
                0.0, row["retrieved_rho"] - 1.96 * row["retrieved_rho_sigma"]
            )
            row["retrieved_rho_ci95_high"] = (
                row["retrieved_rho"] + 1.96 * row["retrieved_rho_sigma"]
            )
            for component in ("E", "N", "U"):
                mean_name = f"retrieved_w{component}"
                sigma_name = f"retrieved_w{component}_sigma_m_s"
                row[f"retrieved_w{component}_ci95_low_m_s"] = (
                    row[mean_name] - 1.96 * row[sigma_name]
                )
                row[f"retrieved_w{component}_ci95_high_m_s"] = (
                    row[mean_name] + 1.96 * row[sigma_name]
                )
        for sphere_number, value in enumerate(cda_scales, start=1):
            row[f"retrieved_cda_scale_s{sphere_number}"] = float(value)
            if posterior is not None:
                row[f"retrieved_cda_scale_sigma_s{sphere_number}"] = float(
                    posterior["cda_scale_sigma"][sphere_number - 1]
                )
                row[f"cda_prior_information_fraction_s{sphere_number}"] = float(
                    posterior["cda_prior_fraction"][sphere_number - 1]
                )
        for sphere_number in range(len(spheres)):
            row[f"retrieved_wE_s{sphere_number + 1}"] = float(winds[altitude_i, 0])
            row[f"retrieved_wN_s{sphere_number + 1}"] = float(winds[altitude_i, 1])

        # Diagnostics may use OSSE truth after the retrieval has completed.
        nav_ratios = []
        deterministic_ratios = []
        for sphere_number, sample in enumerate(samples_by_alt[altitude_i], start=1):
            nav = compute_navigation_osse_diagnostics(
                sample.sphere,
                sample.sample_i,
                rho[altitude_i],
                winds[altitude_i, 2],
                drag_model=drag_model,
                include_j2_correction=include_j2_correction,
            )
            nav_ratios.append(nav["nav_acceleration_to_drag_ratio"])
            row.update({f"{name}_s{sphere_number}": value for name, value in nav.items()})
            force = compute_observable_force_diagnostics(
                sample.sphere,
                sample.sample_i,
                rho[altitude_i],
                winds[altitude_i, 2],
                drag_model=drag_model,
                include_j2_correction=include_j2_correction,
            )
            deterministic_ratios.append(
                force.get("deterministic_force_to_drag_ratio", np.nan)
            )
            row.update({f"{name}_s{sphere_number}": value for name, value in force.items()})
        row["navigation_accel_to_drag_ratio_max"] = (
            float(np.nanmax(nav_ratios)) if np.any(np.isfinite(nav_ratios)) else np.nan
        )
        row["deterministic_force_to_drag_ratio_max"] = (
            float(np.nanmax(deterministic_ratios))
            if np.any(np.isfinite(deterministic_ratios)) else np.nan
        )

        if len(spheres) >= 2:
            indices = [sample.sample_i for sample in samples_by_alt[altitude_i]]
            separations = [
                compute_pair_sample_separation(
                    spheres[i], indices[i], spheres[j], indices[j], altitude_km=altitude
                )
                for i, j in pair_indices
            ]
            row["pair_separation_horizontal_median_m"] = float(np.nanmedian([
                item["separation_horizontal_m"] for item in separations
            ]))
            row["pair_sample_dt_median_s"] = float(np.nanmedian([
                item["sample_dt_s"] for item in separations
            ]))
            mismatches = [
                compute_pair_atmospheric_mismatch(
                    spheres[i], indices[i], spheres[j], indices[j], altitude_km=altitude
                )
                for i, j in pair_indices
            ]
            density_mismatch = np.asarray([
                item["pair_truth_density_relative_difference"] for item in mismatches
            ], dtype=float)
            wind_mismatch = np.asarray([
                item["pair_truth_horizontal_wind_difference_m_s"] for item in mismatches
            ], dtype=float)
            row["pair_truth_density_relative_difference_max"] = (
                float(np.nanmax(density_mismatch))
                if np.any(np.isfinite(density_mismatch)) else np.nan
            )
            row["pair_truth_horizontal_wind_difference_max_m_s"] = (
                float(np.nanmax(wind_mismatch))
                if np.any(np.isfinite(wind_mismatch)) else np.nan
            )
        reasons = []
        if not row["optimizer_success"]:
            reasons.append("optimizer_failure")
        uses_navigation_acceleration = all(
            sample.measurement_source == "navigation_derived_acceleration"
            for sample in samples_by_alt[altitude_i]
        )
        if uses_navigation_acceleration and (
            not np.isfinite(row["navigation_accel_to_drag_ratio_max"])
            or row["navigation_accel_to_drag_ratio_max"] > 0.25
        ):
            reasons.append("navigation_acceleration_gt_25pct_drag")
        if (
            np.isfinite(row["deterministic_force_to_drag_ratio_max"])
            and row["deterministic_force_to_drag_ratio_max"] > 0.25
        ):
            reasons.append("deterministic_force_error_gt_25pct_drag")
        if posterior is not None:
            if not row["jacobian_full_rank"]:
                reasons.append("rank_deficient")
            if (
                not np.isfinite(row["jacobian_condition_number"])
                or row["jacobian_condition_number"] > 1.0e12
            ):
                reasons.append("ill_conditioned")
            if row["state_bound_fraction"] > 0.0:
                reasons.append("state_at_bound")
            if row["retrieved_rho_relative_sigma_pct"] > 50.0:
                reasons.append("density_sigma_gt_50pct")
            horizontal_sigma = np.hypot(
                row["retrieved_wE_sigma_m_s"], row["retrieved_wN_sigma_m_s"]
            )
            if horizontal_sigma > 20.0:
                reasons.append("horizontal_wind_sigma_gt_20mps")
            if row["retrieved_wU_sigma_m_s"] > 50.0:
                reasons.append("vertical_wind_sigma_gt_50mps")
            if max(
                row["density_prior_information_fraction"],
                row["wE_prior_information_fraction"],
                row["wN_prior_information_fraction"],
                row["wU_prior_information_fraction"],
            ) > 0.5:
                reasons.append("profile_prior_dominated")
        if row.get("pair_truth_density_relative_difference_max", 0.0) > 0.05:
            reasons.append("pair_density_mismatch_gt_5pct")
        if row.get("pair_truth_horizontal_wind_difference_max_m_s", 0.0) > 10.0:
            reasons.append("pair_wind_mismatch_gt_10mps")
        row["scientific_validity_flag"] = not reasons
        row["scientific_invalid_reasons"] = ";".join(reasons)
        rows.append(row)
    return pd.DataFrame(rows)


def retrieve_profile_joint(
    spheres,
    altitudes_km,
    retrieval_mode="batch",
    tracking_mode="differential",
    drag_model="all_regime",
    include_j2_correction=True,
    rho_bounds=(1.0e-14, 1.0e-3),
    horizontal_wind_bounds=(-500.0, 500.0),
    vertical_wind_bounds=(-100.0, 100.0),
    fixed_vertical_wind_m_s=None,
    initial_rho=None,
    initial_wind_enu=None,
    absolute_accel_sigma_m_s2=1.0e-2,
    common_accel_sigma_m_s2=1.0e-2,
    relative_accel_sigma_m_s2=1.0e-3,
    batch_observable="integrated_position",
    absolute_position_sigma_m=0.2,
    common_position_sigma_m=0.2,
    relative_position_sigma_m=0.02,
    retain_common_mode=False,
    accelerometer_sigma_m_s2=1.0e-6,
    estimate_accelerometer_bias=False,
    accelerometer_bias_prior_sigma_m_s2=1.0e-4,
    accelerometer_bias_bound_m_s2=1.0e-2,
    accelerometer_weight=1.0,
    gnss_weight=1.0,
    estimate_cda_scale=None,
    cda_scale_prior_sigma_fraction=0.05,
    cda_scale_bounds=(0.7, 1.3),
    min_resolution_km=DEFAULT_MIN_RESOLUTION_KM,
    max_resolution_km=DEFAULT_MAX_RESOLUTION_KM,
    density_curvature_weight=0.05,
    wind_curvature_weight=0.0,
    vertical_wind_prior_weight=0.01,
    vertical_wind_prior_sigma_m_s=50.0,
    max_nfev=500,
    robust_loss="soft_l1",
    optimizer_ftol=1.0e-8,
    optimizer_xtol=1.0e-8,
    optimizer_gtol=1.0e-8,
    verbose=0,
):
    """Retrieve density and wind from one or more instrumented spheres.

    A single sphere is accepted only when ``fixed_vertical_wind_m_s`` is
    supplied, leaving three atmospheric unknowns for its three-component
    specific-force observation.  The default multi-sphere pathway continues
    to retrieve all three wind components.
    """
    spheres = list(spheres)
    fixed_wu = (
        None if fixed_vertical_wind_m_s is None
        else float(fixed_vertical_wind_m_s)
    )
    if len(spheres) < 1:
        raise ValueError("joint retrieval requires at least one sphere")
    if len(spheres) == 1 and fixed_wu is None:
        raise ValueError(
            "single-sphere retrieval requires fixed_vertical_wind_m_s"
        )
    if len(spheres) == 1 and str(tracking_mode).strip().lower() == "differential":
        raise ValueError("single-sphere retrieval requires tracking_mode='absolute'")
    altitudes_input = np.asarray(altitudes_km, dtype=float).ravel()
    if altitudes_input.size == 0:
        raise ValueError("altitudes_km must not be empty")
    descending = bool(altitudes_input[0] > altitudes_input[-1])
    altitudes = np.sort(np.unique(altitudes_input))
    mode = str(retrieval_mode).strip().lower()
    if mode not in ("batch", "pointwise"):
        raise ValueError("retrieval_mode must be 'batch' or 'pointwise'")
    estimate_cda = (mode == "batch") if estimate_cda_scale is None else bool(
        estimate_cda_scale
    )
    if mode == "pointwise" and estimate_cda:
        raise ValueError(
            "CdA-scale estimation requires retrieval_mode='batch'; use "
            "estimate_cda_scale=False for the pointwise compatibility path"
        )
    cda_low, cda_high = map(float, cda_scale_bounds)
    if not (0.0 < cda_low < cda_high):
        raise ValueError("cda_scale_bounds must be positive and increasing")
    cda_prior_log_sigma = np.log1p(float(cda_scale_prior_sigma_fraction))
    if estimate_cda and cda_prior_log_sigma <= 0.0:
        raise ValueError("cda_scale_prior_sigma_fraction must be positive")

    samples_by_alt = []
    sample_indices_by_alt = []
    for altitude in altitudes:
        if str(tracking_mode).strip().lower() == "differential":
            crossing_indices = [
                _nearest_alt_index(sphere, altitude) for sphere in spheres
            ]
            common_time = float(np.median([
                _sample_time(sphere, sample_i)
                for sphere, sample_i in zip(spheres, crossing_indices)
            ]))
            sample_indices = [
                _nearest_time_index(sphere, common_time) for sphere in spheres
            ]
        else:
            sample_indices = [
                _nearest_alt_index(sphere, altitude) for sphere in spheres
            ]
        sample_indices_by_alt.append(sample_indices)
        samples_by_alt.append([
            _prepare_sample(
                sphere,
                sample_i,
                include_j2_correction=include_j2_correction,
            )
            for sphere, sample_i in zip(spheres, sample_indices)
        ])
    cholesky = _tracking_whitener(
        len(spheres),
        tracking_mode,
        absolute_accel_sigma_m_s2,
        common_accel_sigma_m_s2,
        relative_accel_sigma_m_s2,
        retain_common_mode=retain_common_mode,
    )
    position_cholesky = _tracking_whitener(
        len(spheres),
        tracking_mode,
        np.sqrt(6.0) * float(absolute_position_sigma_m),
        np.sqrt(6.0) * float(common_position_sigma_m),
        np.sqrt(6.0) * float(relative_position_sigma_m),
        retain_common_mode=retain_common_mode,
    )
    batch_observable_norm = str(batch_observable).strip().lower()
    if batch_observable_norm not in (
        "integrated_position", "acceleration", "hybrid"
    ):
        raise ValueError(
            "batch_observable must be 'integrated_position', 'acceleration', "
            "or 'hybrid'"
        )
    has_direct_specific_force = any(
        sample.measurement_source == "accelerometer_specific_force"
        for samples in samples_by_alt for sample in samples
    )
    if batch_observable_norm == "hybrid" and not has_direct_specific_force:
        raise ValueError(
            "batch_observable='hybrid' requires specific_force_E/N/U columns"
        )
    integrated_by_alt = None
    if mode == "batch" and batch_observable_norm in (
        "integrated_position", "hybrid"
    ):
        integrated_by_alt = []
        for altitude, centers, center_samples in zip(
            altitudes, sample_indices_by_alt, samples_by_alt
        ):
            median_vertical_speed = float(np.median([
                max(abs(sample.velocity_enu[2]), 1.0) for sample in center_samples
            ]))
            full_window_s = (
                target_vertical_resolution_km(
                    altitude,
                    min_resolution_km=min_resolution_km,
                    max_resolution_km=max_resolution_km,
                )
                * 1000.0 / median_vertical_speed
            )
            first_result = spheres[0].result
            first_times = (
                first_result["t_elapsed"].to_numpy(dtype=float)
                if "t_elapsed" in first_result.columns
                else np.asarray(first_result.index, dtype=float)
            )
            dt_output = float(np.nanmedian(np.diff(first_times)))
            half_points = max(2, int(np.rint(0.5 * full_window_s / dt_output)))
            integrated_by_alt.append([
                _build_integrated_position_sample(
                    sphere,
                    center_i,
                    half_points,
                    include_j2_correction=include_j2_correction,
                )
                for sphere, center_i in zip(spheres, centers)
            ])

    rho_low, rho_high = map(float, rho_bounds)
    wind_low, wind_high = map(float, horizontal_wind_bounds)
    w_low, w_high = map(float, vertical_wind_bounds)

    def whiten_force_residuals(raw, samples, bias_ecef=None):
        """Whiten direct specific force absolutely; navigation by tracking mode."""
        raw = np.asarray(raw, dtype=float)
        direct = all(
            sample.measurement_source == "accelerometer_specific_force"
            for sample in samples
        )
        if direct:
            if bias_ecef is not None:
                raw = raw - np.asarray(bias_ecef, dtype=float)
            sigmas = np.asarray([
                sample.specific_force_sigma_m_s2
                if np.isfinite(sample.specific_force_sigma_m_s2)
                and sample.specific_force_sigma_m_s2 > 0.0
                else float(accelerometer_sigma_m_s2)
                for sample in samples
            ])
            return (raw / sigmas[:, None]).ravel()
        return _whiten_residual_matrix(raw, cholesky)

    def initial_at(query_altitudes):
        if initial_rho is None:
            rho0 = _profile_initial_density(query_altitudes)
        else:
            supplied = np.asarray(initial_rho, dtype=float).ravel()
            rho0 = (
                np.full(len(query_altitudes), float(supplied[0]))
                if supplied.size == 1
                else np.interp(query_altitudes, altitudes, supplied)
            )
        if initial_wind_enu is None:
            wind0 = np.zeros((len(query_altitudes), 3), dtype=float)
        else:
            supplied = np.asarray(initial_wind_enu, dtype=float)
            if supplied.shape == (3,):
                wind0 = np.tile(supplied, (len(query_altitudes), 1))
            elif supplied.shape == (len(altitudes), 3):
                wind0 = np.column_stack([
                    np.interp(query_altitudes, altitudes, supplied[:, component])
                    for component in range(3)
                ])
            else:
                raise ValueError("initial_wind_enu must have shape (3,) or (n_altitudes, 3)")
        return np.clip(rho0, rho_low, rho_high), wind0

    if mode == "pointwise":
        if estimate_accelerometer_bias:
            raise ValueError(
                "accelerometer bias estimation requires retrieval_mode='batch'"
            )
        output_frames = []
        for altitude_i, altitude in enumerate(altitudes):
            rho0, wind0 = initial_at(np.asarray([altitude]))
            if fixed_wu is None:
                x0 = np.r_[np.log10(rho0[0]), wind0[0]]
                lower = np.array([np.log10(rho_low), wind_low, wind_low, w_low])
                upper = np.array([np.log10(rho_high), wind_high, wind_high, w_high])
            else:
                x0 = np.r_[np.log10(rho0[0]), wind0[0, :2]]
                lower = np.array([np.log10(rho_low), wind_low, wind_low])
                upper = np.array([np.log10(rho_high), wind_high, wind_high])

            def residual(x):
                direct = all(
                    sample.measurement_source == "accelerometer_specific_force"
                    for sample in samples_by_alt[altitude_i]
                )
                residual_frame = (
                    "ecef" if direct or str(tracking_mode).lower() == "differential"
                    else "enu"
                )
                trial_wind = (
                    x[1:4] if fixed_wu is None
                    else np.array([x[1], x[2], fixed_wu])
                )
                raw = np.vstack([
                    joint_force_residual(
                        sample, 10.0 ** x[0], trial_wind, drag_model,
                        output_frame=residual_frame,
                    )
                    for sample in samples_by_alt[altitude_i]
                ])
                return whiten_force_residuals(
                    raw, samples_by_alt[altitude_i]
                )

            opt = optimize.least_squares(
                residual,
                np.clip(x0, lower, upper),
                bounds=(lower, upper),
                x_scale="jac",
                loss=str(robust_loss),
                ftol=float(optimizer_ftol),
                xtol=float(optimizer_xtol),
                gtol=float(optimizer_gtol),
                max_nfev=int(max_nfev),
                verbose=int(verbose),
            )
            rho = np.asarray([10.0 ** opt.x[0]])
            winds = np.asarray([
                opt.x[1:4] if fixed_wu is None
                else np.array([opt.x[1], opt.x[2], fixed_wu])
            ])
            data_norm = float(np.linalg.norm(residual(opt.x)))
            posterior_raw = _linearized_posterior(opt, lower, upper)
            standard = np.sqrt(np.maximum(np.diag(posterior_raw["covariance"]), 0.0))
            wind_sigma = (
                standard[1:4]
                if fixed_wu is None
                else np.r_[standard[1:3], 0.0]
            )
            profile_prior_fraction = np.zeros((1, 4))
            posterior = {
                **posterior_raw,
                "state_count": len(opt.x),
                "rho_sigma": np.asarray([
                    np.log(10.0) * rho[0] * standard[0]
                ]),
                "wind_sigma": wind_sigma[None, :],
                "cda_scale_sigma": np.full(len(spheres), np.nan),
                "prior_dominated_state_fraction": 0.0,
                "profile_prior_fraction": profile_prior_fraction,
                "cda_prior_fraction": np.full(len(spheres), np.nan),
            }
            output_frames.append(_assemble_output(
                spheres, np.asarray([altitude]), rho, winds,
                [samples_by_alt[altitude_i]], opt, mode, tracking_mode, "joint",
                np.asarray([altitude]), data_norm, 0.0,
                include_j2_correction, drag_model,
                cda_scale_estimated=False, posterior=posterior,
            ))
        result = pd.concat(output_frames, ignore_index=True)
    else:
        knots = build_adaptive_altitude_knots(
            altitudes,
            min_resolution_km=min_resolution_km,
            max_resolution_km=max_resolution_km,
        )
        rho0, wind0 = initial_at(knots)
        n_knots = len(knots)
        estimate_bias = bool(
            estimate_accelerometer_bias and has_direct_specific_force
        )
        n_cda_values = len(spheres) if estimate_cda else 0
        n_bias_values = 3 * len(spheres) if estimate_bias else 0
        profile_initial = [np.log10(rho0), wind0[:, 0], wind0[:, 1]]
        profile_lower = [
            np.full(n_knots, np.log10(rho_low)),
            np.full(n_knots, wind_low),
            np.full(n_knots, wind_low),
        ]
        profile_upper = [
            np.full(n_knots, np.log10(rho_high)),
            np.full(n_knots, wind_high),
            np.full(n_knots, wind_high),
        ]
        if fixed_wu is None:
            profile_initial.append(wind0[:, 2])
            profile_lower.append(np.full(n_knots, w_low))
            profile_upper.append(np.full(n_knots, w_high))
        n_profile_components = len(profile_initial)
        x0 = np.concatenate([
            *profile_initial,
            np.zeros(n_cda_values, dtype=float),
            np.zeros(n_bias_values, dtype=float),
        ])
        lower = np.concatenate([
            *profile_lower,
            np.full(n_cda_values, np.log(cda_low)),
            np.full(n_bias_values, -float(accelerometer_bias_bound_m_s2)),
        ])
        upper = np.concatenate([
            *profile_upper,
            np.full(n_cda_values, np.log(cda_high)),
            np.full(n_bias_values, float(accelerometer_bias_bound_m_s2)),
        ])

        def split_state(x):
            profiles_raw = tuple(
                np.asarray(x[i * n_knots:(i + 1) * n_knots])
                for i in range(n_profile_components)
            )
            if fixed_wu is None:
                logrho_profile, we_profile, wn_profile, wu_profile = profiles_raw
            else:
                logrho_profile, we_profile, wn_profile = profiles_raw
                wu_profile = np.full(n_knots, fixed_wu, dtype=float)
            offset = n_profile_components * n_knots
            log_cda = (
                np.asarray(x[offset:offset + n_cda_values], dtype=float)
                if estimate_cda else np.zeros(len(spheres), dtype=float)
            )
            offset += n_cda_values
            biases = (
                np.asarray(x[offset:], dtype=float).reshape(len(spheres), 3)
                if estimate_bias else np.zeros((len(spheres), 3), dtype=float)
            )
            return (
                logrho_profile, we_profile, wn_profile, wu_profile,
                log_cda, biases,
            )

        def residual_parts(x):
            logrho_k, we_k, wn_k, wu_k, log_cda, biases_ecef = split_state(x)
            cda_scales = np.exp(log_cda)
            logrho = _interpolate_profile(knots, logrho_k, altitudes)
            winds = np.column_stack([
                _interpolate_profile(knots, we_k, altitudes),
                _interpolate_profile(knots, wn_k, altitudes),
                _interpolate_profile(knots, wu_k, altitudes),
            ])
            data = []
            residual_frame = (
                "ecef" if str(tracking_mode).lower() == "differential" else "enu"
            )
            if integrated_by_alt is not None:
                for integrated_samples in integrated_by_alt:
                    raw = []
                    for sphere_i, integrated in enumerate(integrated_samples):
                        modeled_non_grav = np.zeros(3, dtype=float)
                        for weight, node in zip(
                            integrated.quadrature_weights_s2, integrated.nodes
                        ):
                            node_logrho = float(np.interp(
                                node.altitude_km, knots, logrho_k
                            ))
                            node_wind = np.array([
                                np.interp(node.altitude_km, knots, we_k),
                                np.interp(node.altitude_km, knots, wn_k),
                                np.interp(node.altitude_km, knots, wu_k),
                            ])
                            modeled_non_grav += weight * joint_modeled_non_grav_acceleration(
                                node, 10.0 ** node_logrho, node_wind, drag_model,
                                output_frame="ecef", cda_scale=cda_scales[sphere_i],
                            )
                        predicted = (
                            integrated.deterministic_integral_ecef_m
                            + modeled_non_grav
                        )
                        raw.append(
                            integrated.observed_second_difference_ecef_m - predicted
                        )
                    data.append(
                        np.sqrt(float(gnss_weight))
                        * _whiten_residual_matrix(raw, position_cholesky)
                    )
            if integrated_by_alt is None or batch_observable_norm == "hybrid":
                for altitude_i, samples in enumerate(samples_by_alt):
                    direct = all(
                        sample.measurement_source == "accelerometer_specific_force"
                        for sample in samples
                    )
                    force_frame = "ecef" if direct else residual_frame
                    raw_rows = []
                    for sphere_i, sample in enumerate(samples):
                        sample_logrho = float(np.interp(
                            sample.altitude_km, knots, logrho_k
                        ))
                        sample_wind = np.array([
                            np.interp(sample.altitude_km, knots, we_k),
                            np.interp(sample.altitude_km, knots, wn_k),
                            np.interp(sample.altitude_km, knots, wu_k),
                        ])
                        raw_rows.append(joint_force_residual(
                            sample, 10.0 ** sample_logrho, sample_wind,
                            drag_model, output_frame=force_frame,
                            cda_scale=cda_scales[sphere_i],
                        ))
                    data.append(
                        np.sqrt(float(accelerometer_weight))
                        * whiten_force_residuals(
                            raw_rows, samples,
                            bias_ecef=biases_ecef if direct else None,
                        )
                    )
            regularization = []
            if density_curvature_weight > 0.0:
                regularization.extend(
                    np.sqrt(float(density_curvature_weight))
                    * _curvature_residual(logrho_k, knots, 0.5)
                )
            if wind_curvature_weight > 0.0:
                wind_components = [we_k, wn_k]
                if fixed_wu is None:
                    wind_components.append(wu_k)
                for component in wind_components:
                    regularization.extend(
                        np.sqrt(float(wind_curvature_weight))
                        * _curvature_residual(component, knots, 50.0)
                    )
            if fixed_wu is None and vertical_wind_prior_weight > 0.0:
                regularization.extend(
                    np.sqrt(float(vertical_wind_prior_weight))
                    * wu_k / float(vertical_wind_prior_sigma_m_s)
                )
            if estimate_bias and accelerometer_bias_prior_sigma_m_s2 > 0.0:
                regularization.extend(
                    biases_ecef.ravel()
                    / float(accelerometer_bias_prior_sigma_m_s2)
                )
            if estimate_cda:
                regularization.extend(log_cda / cda_prior_log_sigma)
            return np.concatenate(data), np.asarray(regularization, dtype=float)

        def residual(x):
            data, regularization = residual_parts(x)
            return np.r_[data, regularization]

        opt = optimize.least_squares(
            residual,
            np.clip(x0, lower, upper),
            bounds=(lower, upper),
            x_scale="jac",
            loss=str(robust_loss),
            ftol=float(optimizer_ftol),
            xtol=float(optimizer_xtol),
            gtol=float(optimizer_gtol),
            max_nfev=int(max_nfev),
            verbose=int(verbose),
        )
        logrho_k, we_k, wn_k, wu_k, log_cda, biases_ecef = split_state(opt.x)
        cda_scales = np.exp(log_cda)
        rho = 10.0 ** _interpolate_profile(knots, logrho_k, altitudes)
        winds = np.column_stack([
            _interpolate_profile(knots, we_k, altitudes),
            _interpolate_profile(knots, wn_k, altitudes),
            _interpolate_profile(knots, wu_k, altitudes),
        ])
        data, regularization = residual_parts(opt.x)
        posterior_raw = _linearized_posterior(opt, lower, upper)
        covariance = posterior_raw["covariance"]
        interpolation = _interpolation_matrix(knots, altitudes)
        profile_sigma = []
        jacobian = np.asarray(opt.jac, dtype=float)
        data_information = np.sum(jacobian[:len(data)] ** 2, axis=0)
        prior_information = np.sum(jacobian[len(data):] ** 2, axis=0)
        information_total = data_information + prior_information
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            prior_fraction_state = np.divide(
                prior_information,
                information_total,
                out=np.zeros_like(prior_information),
                where=information_total > np.finfo(float).tiny,
            )
        # An overflowed or non-finite information ratio is not evidence of a
        # data-constrained state.  Conservatively flag it as prior dominated
        # and keep the diagnostic bounded before altitude interpolation.
        prior_fraction_state = np.nan_to_num(
            prior_fraction_state, nan=1.0, posinf=1.0, neginf=0.0
        )
        prior_fraction_state = np.clip(prior_fraction_state, 0.0, 1.0)
        profile_prior_fraction = []
        for component_i in range(n_profile_components):
            profile_slice = slice(
                component_i * n_knots, (component_i + 1) * n_knots
            )
            component_cov = covariance[profile_slice, profile_slice]
            variance = np.einsum(
                "ij,jk,ik->i", interpolation, component_cov, interpolation
            )
            profile_sigma.append(np.sqrt(np.maximum(variance, 0.0)))
            profile_prior_fraction.append(
                np.sum(
                    interpolation
                    * prior_fraction_state[profile_slice][None, :],
                    axis=1,
                )
            )
        if fixed_wu is not None:
            profile_sigma.append(np.zeros(len(altitudes), dtype=float))
            profile_prior_fraction.append(np.zeros(len(altitudes), dtype=float))
        cda_sigma = np.full(len(spheres), np.nan)
        if estimate_cda:
            offset = n_profile_components * n_knots
            log_cda_sigma = np.sqrt(np.maximum(
                np.diag(covariance[offset:offset + n_cda_values,
                                   offset:offset + n_cda_values]),
                0.0,
            ))
            cda_sigma = cda_scales * log_cda_sigma
            cda_prior_fraction = prior_fraction_state[
                offset:offset + n_cda_values
            ]
        else:
            cda_prior_fraction = np.full(len(spheres), np.nan)
        posterior = {
            **posterior_raw,
            "state_count": len(opt.x),
            "rho_sigma": np.log(10.0) * rho * profile_sigma[0],
            "wind_sigma": np.column_stack(profile_sigma[1:4]),
            "cda_scale_sigma": cda_sigma,
            "prior_dominated_state_fraction": float(np.mean(
                prior_fraction_state > 0.5
            )),
            "profile_prior_fraction": np.column_stack(profile_prior_fraction),
            "cda_prior_fraction": cda_prior_fraction,
        }
        result = _assemble_output(
            spheres, altitudes, rho, winds, samples_by_alt, opt, mode,
            tracking_mode, "joint", knots, float(np.linalg.norm(data)),
            float(np.linalg.norm(regularization)), include_j2_correction, drag_model,
            cda_scales=cda_scales, cda_scale_estimated=estimate_cda,
            posterior=posterior,
        )
        result["batch_observable"] = batch_observable_norm
        result["vertical_wind_fixed"] = fixed_wu is not None
        result["fixed_vertical_wind_m_s"] = (
            fixed_wu if fixed_wu is not None else np.nan
        )
        result["measurement_source"] = (
            "accelerometer_specific_force"
            if has_direct_specific_force else "navigation_derived_acceleration"
        )
        result["accelerometer_bias_estimated"] = estimate_bias
        result["cda_scale_estimated"] = estimate_cda
        result["cda_scale_prior_sigma_fraction"] = (
            float(cda_scale_prior_sigma_fraction) if estimate_cda else np.nan
        )
        result["cda_scale_prior_type"] = (
            "independent_zero_mean_log_gaussian" if estimate_cda else "fixed_nominal"
        )
        for sphere_i, bias in enumerate(biases_ecef, start=1):
            for component, value in zip(("x", "y", "z"), bias):
                result[f"retrieved_accel_bias_ecef_{component}_s{sphere_i}"] = float(value)

    if "vertical_wind_fixed" not in result:
        result["vertical_wind_fixed"] = fixed_wu is not None
        result["fixed_vertical_wind_m_s"] = (
            fixed_wu if fixed_wu is not None else np.nan
        )
    if "batch_observable" not in result:
        result["batch_observable"] = "acceleration"
    if descending:
        result = result.sort_values("alt_km", ascending=False).reset_index(drop=True)
    return result


def retrieve_profile(
    spheres,
    altitudes_km,
    retrieval_mode="batch",
    tracking_mode="differential",
    variable_mode="joint",
    **kwargs,
):
    """Unified retrieval API with reversible legacy choices.

    Defaults
    --------
    - ``retrieval_mode='batch'``: jointly fit the altitude profile.
    - ``tracking_mode='differential'``: common/relative covariance whitening.
    - ``variable_mode='joint'``: retrieve rho, uE, uN, and uU directly.

    Set ``variable_mode='staged'`` to preserve the original rho/uU inversion
    followed by separate horizontal-wind reconstruction.  The staged methods
    intentionally retain their historical two-sphere limitation.
    """
    spheres = list(spheres)
    variables = str(variable_mode).strip().lower()
    mode = str(retrieval_mode).strip().lower()
    if variables == "joint":
        return retrieve_profile_joint(
            spheres,
            altitudes_km,
            retrieval_mode=mode,
            tracking_mode=tracking_mode,
            **kwargs,
        )
    if variables != "staged":
        raise ValueError("variable_mode must be 'joint' or 'staged'")
    if len(spheres) != 2:
        raise ValueError("staged compatibility retrieval requires exactly two spheres")
    # Tracking covariance is unavailable in the historical staged objective;
    # callers select it explicitly by asking for variable_mode='joint'.
    legacy_kwargs = dict(kwargs)
    for name in (
        "absolute_accel_sigma_m_s2", "common_accel_sigma_m_s2",
        "relative_accel_sigma_m_s2", "min_resolution_km",
        "batch_observable", "absolute_position_sigma_m",
        "common_position_sigma_m", "relative_position_sigma_m",
        "retain_common_mode", "accelerometer_sigma_m_s2",
        "estimate_accelerometer_bias", "accelerometer_bias_prior_sigma_m_s2",
        "accelerometer_bias_bound_m_s2", "accelerometer_weight", "gnss_weight",
        "estimate_cda_scale", "cda_scale_prior_sigma_fraction",
        "cda_scale_bounds",
        "robust_loss",
        "optimizer_ftol", "optimizer_xtol", "optimizer_gtol",
        "max_resolution_km", "density_curvature_weight",
        "wind_curvature_weight", "vertical_wind_prior_weight",
        "vertical_wind_prior_sigma_m_s", "max_nfev", "verbose",
        "horizontal_wind_bounds", "vertical_wind_bounds", "initial_wind_enu",
        "fixed_vertical_wind_m_s",
    ):
        legacy_kwargs.pop(name, None)
    if "vertical_wind_bounds" in kwargs and "wU_bounds" not in legacy_kwargs:
        legacy_kwargs["wU_bounds"] = kwargs["vertical_wind_bounds"]
    if mode == "pointwise":
        return retrieve_profile_with_diagnostics(
            spheres, altitudes_km=altitudes_km, **legacy_kwargs
        )
    if mode == "batch":
        return retrieve_profile_regularized(
            spheres, altitudes_km=altitudes_km, **legacy_kwargs
        )
    raise ValueError("retrieval_mode must be 'batch' or 'pointwise'")
