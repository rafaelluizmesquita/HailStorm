from .constants import RE,g0
RE_m = RE*1000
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

    # First term is buoyancy, which pushes sphere UP and out of atmosphere, and second is gravity, which pulls sphere DOWN
    return g0 * (RE_m/r)**2 * rho_atmos*sphere['V']
