from constants import RE,g0

def gravity_and_buoyancy_force(h_km,rho_atmos,sphere):
    """
    Radial component of gravitational acceleration given altitude

    h_km        : Altitude                             [km]
    rho_atmos   : Atmospheric mass density             [kg/m^3]

    sphere      : Dicionary containing sphere properties, e.g.,
                  sphere['M'] :  Sphere mass           [kg]
                  sphere['V'] : Sphere volume          [m^3]
    """

    # First term is buoyancy, which pushes sphere UP and out of atmosphere, and second is gravity, which pulls sphere DOWN
    # RM1: Need to generalize to include also the centrifugal acceleration in the radial direction.
    return g0 * (RE/(RE+h_km))**2 * (rho_atmos*sphere['V']-sphere['M'])
