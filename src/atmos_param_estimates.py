def get_Yuan2017_rhoestimate(m,a_dz,A,CD,V,vz):
    """
    Based on Eq (17c) in Yuan et al (2017)

    m: sphere mass (kg)
    a_dz: Upward component of the drag acceleration (m/s^2)
    A: Sphere cross-sectional area (m)
    CD: Drag coefficient
    V: Sphere speed in neutral wind reference frame (m/s)
    vz: Sphere speed in upward direction (m/s)
    """
    return 2* m * a_dz / (A * CD * V * (-vz))
