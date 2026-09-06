import numpy as np

from .constants import RE,g0
RE_m = RE*1000
J2_EARTH = 1.08262668e-3
def gravity_and_buoyancy_force(r,rho_atmos,sphere):
    """
    Radial component of gravitational acceleration given geocentric radius and atmospheric mass density

    r           : Geocentric radius                         [m]
    rho_atmos   : Atmospheric mass density             [kg/m^3]

    sphere      : Dicionary containing sphere properties, e.g.,
                  sphere['mass'] :  Sphere mass           [kg]
                  sphere['V']    : Sphere volume          [m^3]
    """

    # First term is buoyancy, which pushes sphere UP and out of atmosphere, and second is gravity, which pulls sphere DOWN
    # RM1: Need to generalize to include also the centrifugal acceleration in the radial direction.
    return g0 * (RE_m/r)**2 * (rho_atmos*sphere['V']-sphere['mass'])


def gravity_force(r,sphere):
    """
    Radial component of gravitational acceleration given geocentric radius

    r           : Geocentric radius                         [m]
    sphere      : Dicionary containing sphere properties, e.g.,
                  sphere['mass'] :  Sphere mass           [kg]
                  sphere['V']    : Sphere volume          [m^3]
    """
    return -g0 * (RE_m/r)**2 * sphere['mass']


def buoyancy_force(r,rho_atmos,sphere):
    """
    Radial component of acceleration due to buoyancy given geocentric radius and atmospheric mass density

    r           : Geocentric radius                         [m]
    rho_atmos   : Atmospheric mass density             [kg/m^3]

    sphere      : Dicionary containing sphere properties, e.g.,
                  sphere['mass'] :  Sphere mass           [kg]
                  sphere['V']    : Sphere volume          [m^3]
    """

    # NOTE: g0 is POSITIVE, so this force is POSITIVE in the radial (outward) direction
    return g0 * (RE_m/r)**2 * rho_atmos*sphere['V']


def j2_acceleration_spherical(r, theta, j2=J2_EARTH):
    """Return the Earth's J2 perturbation in (radial, colatitude, azimuth).

    Parameters are geocentric radius ``r`` [m] and colatitude ``theta`` [rad].
    The returned acceleration excludes the central monopole already supplied
    by :func:`gravity_force`. Positive colatitude points southward.
    """
    r = float(r)
    theta = float(theta)
    if not np.isfinite(r) or r <= 0.0:
        raise ValueError("r must be finite and positive")
    mu = float(g0) * float(RE_m) ** 2
    scale = mu / r ** 2 * float(j2) * (float(RE_m) / r) ** 2
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    radial = 1.5 * scale * (3.0 * cos_theta ** 2 - 1.0)
    colatitude = 3.0 * scale * sin_theta * cos_theta
    return np.array([radial, colatitude, 0.0], dtype=float)
