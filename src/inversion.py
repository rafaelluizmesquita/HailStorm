"""Some functions for creating target vectors and target functions that can be minimized to
get an estimate of vertical wind speed, à la Equation (7) in Wu et al (2020).

If you want to see these functions in action, refer to

scripts_examples/test_J_target_function.py
scripts_examples/test_full_J_target_function.py

or to

notebooks/optimization_rank1_wu2020_target_function.ipynb

S. M. Hatch and R. L. Mesquita
October 2022

REFERENCE
==========
Wu, Y. et al. (2020) ‘A Simulation Experiment to Retrieve the Atmospheric Density
and Three-Dimensional Wind Field by Double Falling Spheres’, Atmosphere, 11(12),
p. 1312. doi: 10.3390/atmos11121312.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from time import perf_counter
from scipy import optimize
from .gravity_buoyancy import gravity_force, buoyancy_force, j2_acceleration_spherical
from .drag import Reynolds, Mach, DragCoeff
from .geodesy import geodetic2geocentricXYZ
from .constants import Omega


def get_full_target_function(spheres, ks, t_is, retrieve_wU=False,
                             use_log10_rho=False, drag_model='all_regime',
                             residual_mode='observable',
                             include_j2_correction=True):
    """Create your very own version of Equation (7) in Wu et al (2020):

    J = J(rho, wU) = SUM_{i=1}^N (k_i J_i(rho, wU) / J_i(0, wU) ),

    where rho is atmospheric density [kg/m^3], wU is the upward component of
    the neutral wind [m/s], and SUM_{i=1}^N (k_i) = 1.

    The original Wu et al (2020) function uses two spheres, and ks = [k,1-k].


    Input
    ========

    spheres  : list of Spheresim objects containing member .result that is a
               pandas DataFrame

    ks       : List of weights with same length as "spheres" list. When the target
               function is created, each sphere is assigned a "k" weight.

    t_is     : List of indices, one for each Spheresim object in "spheres" list,
               used to grab data from each Spheresim object's member "result".
               (For example, the slice of data grabbed from the ith Spheresim
                object's result member is spheres[i].result[t_is[i]])


    Keywords
    ========

    use_log10_rho : If True, the outputted target function depends on
                    (log10(rho), wU) instead of (rho, wU).
                    When use_log10_rho == True, the target function varies
                    linearly with both input arguments, instead of varying
                    logarithmically with rho and linearly with wU.

    Output
    ========
    targetfunc : A function that takes a single tuple consisting of two parameters,
               rho and wU (or log10(rho) and wU, if use_log10_rho == True),
               as its argument. Minimizing targetfunc yields an estimate of rho and
               wU.

    """

    assert len(spheres) == len(ks) == len(t_is), "Must have equal numbers of spheres, weights, timestamps!"
    assert np.isclose(1., np.sum(ks)), "Sum of k values must be 1!"

    assert all([sph.result is not None for sph in
                spheres]), "To create target function, all Spheresim objects must have already been run! (i.e., Spheresim.run() )"

    targetfuncs = [
        get_sphere_target_function(
            spheres[i],
            t_is[i],
            drag_model=drag_model,
            residual_mode=residual_mode,
            include_j2_correction=include_j2_correction,
        )
        for i in range(len(spheres))
    ]

    if retrieve_wU:
        if use_log10_rho:
            def targetfunc(log10rhowU, targetfuncs=targetfuncs, ks=ks):
                """
                J = J(log10(rho), wU)
                """
                log10rho, wU = log10rhowU
                N = len(targetfuncs)
                summen = 0.
                for i in range(N):
                    # sphere = spheres[i]
                    k = ks[i]
                    t_i = t_is[i]
                    # summen += k * sphere.get_target_function(t_i)(rho,wU)
                    summen += k * targetfuncs[i](10 ** log10rho, wU)

                return summen
        else:
            def targetfunc(rhowU, targetfuncs=targetfuncs, ks=ks):
                """
                J = J(rho, wU)
                """
                rho, wU = rhowU
                N = len(targetfuncs)
                summen = 0.
                for i in range(N):
                    # sphere = spheres[i]
                    k = ks[i]
                    t_i = t_is[i]
                    # summen += k * sphere.get_target_function(t_i)(rho,wU)
                    summen += k * targetfuncs[i](rho, wU)

                return summen
    else:
        if use_log10_rho:
            def targetfunc(log10rho, wU, targetfuncs=targetfuncs, ks=ks):
                """
                J = J(log10(rho), wU)
                """
                # log10rho,wU = log10rhowU
                N = len(targetfuncs)
                summen = 0.
                for i in range(N):
                    # sphere = spheres[i]
                    k = ks[i]
                    t_i = t_is[i]
                    # summen += k * sphere.get_target_function(t_i)(rho,wU)
                    summen += k * targetfuncs[i](10 ** log10rho, wU)

                return summen
        else:
            def targetfunc(rho, wU, targetfuncs=targetfuncs, ks=ks):
                """
                J = J(rho, wU)
                """
                # rho,wU = rhowU
                N = len(targetfuncs)
                summen = 0.
                for i in range(N):
                    # sphere = spheres[i]
                    k = ks[i]
                    t_i = t_is[i]
                    # summen += k * sphere.get_target_function(t_i)(rho,wU)
                    summen += k * targetfuncs[i](rho, wU)

                return summen

    return targetfunc


def get_sphere_target_function(sphObj, t_i, drag_model='all_regime',
                               residual_mode='observable',
                               include_j2_correction=True):
    """Get the ith of N terms of target function

    J = J(rho, wU) = SUM_{i=1}^N (k_i J_i(rho, wU) / J_i(0, wU) ),

    where SUM_{i=1}^N (k_i) = 1.

    Inspired by Equation (7) of Wu et al (2020), for which N = 2, k_1 = k, k_2 = 1-k.

    By minimizing the function J one obtains an estimate of atmospheric mass density
    rho (in kg/m^3) and upward velocity wU (in m/s).

    To make the full target function J, you need to run something like the following:

    J = hailstorm.src.make_target_function(spheres,ks,t_is)

    """

    Jvecfunc = get_sphere_target_vector(
        sphObj,
        t_i,
        drag_model=drag_model,
        residual_mode=residual_mode,
        include_j2_correction=include_j2_correction,
    )

    J0mag = np.linalg.norm(Jvecfunc(0, 0))

    def Jfunc(rho, wU, J0mag=J0mag):
        return np.linalg.norm(Jvecfunc(rho, wU) / J0mag)

    return Jfunc


def _get_sphere_target_vector_legacy(sphObj, t_i, drag_model='all_regime'):
    """Get target vector for this (ith) sphere

    J_i = a_tot - a_gravity - a_coriolis - a_buoyancy(rho) - a_drag(rho,wU)

    To make the full target function J, you need to run something like the following:

    J = hailstorm.src.get_full_target_function(spheres,ks,t_is)



    """

    if sphObj.result is None:
        print("Simulation results not yet available! Execute Spheresim.run() first")
        return None

    dfslice = sphObj.result.iloc[t_i]

    # 2022/11/14 I have added 'accel_E', 'accel_N', and 'accel_U' to 'result' dataframe in sphere.py
    # accel_totE = dfslice[['accel_dragE','accel_gravityE','accel_buoyancyE','accel_coriolisE']].sum()
    # accel_totN = dfslice[['accel_dragN','accel_gravityN','accel_buoyancyN','accel_coriolisN']].sum()
    # accel_totU = dfslice[['accel_dragU','accel_gravityU','accel_buoyancyU','accel_coriolisU']].sum()

    accel_totE = dfslice['accel_E']
    accel_totN = dfslice['accel_N']
    accel_totU = dfslice['accel_U']

    # Sphere properties that we use
    V = sphObj.initparms['sphere']['V']  # volume, m^3
    # A = sphObj.initparms['sphere']['A']  # area, m^2
    m = sphObj.initparms['sphere']['mass']  # mass, kg

    vE, vN, vU = dfslice[['velE', 'velN', 'velU']]

    # Get r in geocentric coords for calculating buoyancy force
    r, gclat, glon = sphObj.get_gc_coords()
    r, gclat, glon = r[t_i], gclat[t_i], glon[t_i]

    # Put unit rhat vector in here to get gravity and buoyancy vectors (which only have an r component, to some approximation)
    # resolved into northward and upward components
    g = gravity_force(r, sphObj.initparms['sphere']) / m
    rhatENU = np.array([dfslice['accel_gravityE'], dfslice['accel_gravityN'], dfslice['accel_gravityU']]) / g

    # Form vector consisting only of buoyancy and drag forces
    # In the formulation of Wu et al (2020), which includes only four forces
    # (gravity, drag, buoyancy, coriolis),
    # this vector is equivalent to a_tot-a_gravity-a_coriolis
    accel_bd_E = dfslice['accel_buoyancyE'] + dfslice['accel_dragE']
    accel_bd_N = dfslice['accel_buoyancyN'] + dfslice['accel_dragN']
    accel_bd_U = dfslice['accel_buoyancyU'] + dfslice['accel_dragU']
    accel_bd_vec = np.array([accel_bd_E, accel_bd_N, accel_bd_U])

    # Get "b" vector (vector of coefficients for buoyancy force)
    # NEGATIVE sign because buoyancy for should point the OPPOSITE direction
    bE = -V * dfslice['accel_gravityE'] / m
    bN = -V * dfslice['accel_gravityN'] / m
    bU = -V * dfslice['accel_gravityU'] / m

    bvec = np.array([bE, bN, bU])

    ##############################
    # Now define Ae, An, Au as functions of rho
    def Ae(rho, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        # dfslice = kw['dfslice']
        # r = kw['r']
        # sphere = kw['sphere']
        accel_bd_E_num = dfslice['accel_buoyancyE'] + dfslice['accel_dragE']
        return accel_bd_E_num - buoyancy_force(r, rho, sphere) * rhatENU[
            0]  # Subtract only eastward component of buoyancy

    def An(rho, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        accel_bd_N_num = dfslice['accel_buoyancyN'] + dfslice['accel_dragN']
        return accel_bd_N_num - buoyancy_force(r, rho, sphere) * rhatENU[
            1]  # Subtract only northward component of buoyancy

    def Au(rho, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        accel_bd_U_num = dfslice['accel_buoyancyU'] + dfslice['accel_dragU']
        return accel_bd_U_num - buoyancy_force(r, rho, sphere) * rhatENU[
            2]  # Subtract only upward component of buoyancy

    ##############################
    # Define R functions, which are functions for getting relative velocity
    # For example, the relative eastward velocity (vE-wE) = RE * (vU-wU)
    def RE(rho, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        Aeval = Ae(rho,
                   dfslice=dfslice, r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)
        Auval = Au(rho,
                   dfslice=dfslice, r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)

        return Aeval / Auval

    def RN(rho, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        Anval = An(rho,
                   dfslice=dfslice, r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)
        Auval = Au(rho,
                   dfslice=dfslice, r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)

        return Anval / Auval

    def velrel(rho, wU, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        REval = RE(rho,
                   dfslice=dfslice,
                   r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)

        RNval = RN(rho,
                   dfslice=dfslice,
                   r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)

        vU = dfslice['velU']

        vrE = REval * (vU - wU)
        vrN = RNval * (vU - wU)
        vrU = vU - wU

        return np.array([vrE, vrN, vrU])

    def vrmag(rho, wU, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):

        return np.sqrt(np.sum(velrel(rho, wU, dfslice=dfslice, r=r, sphere=sphere, rhatENU=rhatENU) ** 2))

    def dragaccelcoeff(rho, wU, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'],
                       rhatENU=rhatENU):

        speedrel = vrmag(rho, wU, dfslice=dfslice, r=r, sphere=sphere, rhatENU=rhatENU)

        ReyN = Reynolds(rho, speedrel, sphere['d'], dfslice['T_atmos'])
        Ma = Mach(speedrel, dfslice['T_atmos'])

        Cd = DragCoeff(ReyN, Ma,
                       T=dfslice['T_atmos'],
                       TW=dfslice['T_sphere'],
                       model=drag_model)

        return sphere['A'] * Cd * speedrel / 2 / sphere['mass']

    def Jvecfunc(rho, wU, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU,
                 bvec=bvec, accel_bd_vec=accel_bd_vec):

        # breakpoint()
        l = dragaccelcoeff(rho, wU, dfslice=dfslice, r=r, sphere=sphere, rhatENU=rhatENU)

        vrel = velrel(rho, wU, dfslice=dfslice, r=r, sphere=sphere, rhatENU=rhatENU)

        #  If it is true that only four forces act on our sphere—gravity, buoyancy, coriolis, drag—
        #  then J = 0.
        # Here we take
        # J = accel_db_vec (= total accel - gravity - coriolis accel) - (trial buoyancy accel) - (trial drag accel)
        #
        # Why these choices for signs:
        # MINUS rho*bvec because we subtact buoyancy accel = rho*bvec, and bvec points in direction OPPOSITE gravity (as buoyancy force should)
        # PLUS rho*l*vrel because (drag accel) = - rho * l * vrel, so -(drag accel) = rho * l * vrel
        J = accel_bd_vec - rho * bvec + rho * l * vrel

        return J

    return Jvecfunc


def _enu_basis(gdlat_deg, glon_deg):
    """Return the matrix that rotates ECEF vectors into geodetic ENU."""
    lat = np.deg2rad(float(gdlat_deg))
    lon = np.deg2rad(float(glon_deg))
    slat, clat = np.sin(lat), np.cos(lat)
    slon, clon = np.sin(lon), np.cos(lon)
    return np.array(
        [
            [-slon, clon, 0.0],
            [-slat * clon, -slat * slon, clat],
            [clat * clon, clat * slon, slat],
        ],
        dtype=float,
    )


def get_observable_force_terms(sphObj, t_i, rho=None, wU=None,
                               drag_model='all_regime',
                               include_j2_correction=True):
    """Compute force/acceleration terms from observable state data.

    The only trajectory fields used are position (``h_km``, ``gdlat``,
    ``glon``), reconstructed velocity and acceleration, and temperatures used
    by the drag correlation. Stored forward-model density, wind, drag,
    buoyancy, gravity, and Coriolis columns are deliberately ignored.

    Parameters
    ----------
    sphObj : Spheresim-like object
        Must expose ``result`` and ``initparms['sphere']``.
    t_i : int
        Positional row index.
    rho, wU : float, optional
        Trial density [kg m^-3] and upward wind [m s^-1]. When both are
        supplied, trial buoyancy/drag and the inversion residual are returned.
    drag_model : str
        Drag coefficient model passed to :func:`DragCoeff`.

    Returns
    -------
    dict
        ENU vectors are accelerations in m s^-2. Position is in metres and
        velocity is in m s^-1.
    """
    if sphObj.result is None:
        raise ValueError("Simulation results not yet available! Execute Spheresim.run() first")

    required = {
        'h_km', 'gdlat', 'glon',
        'velE', 'velN', 'velU',
        'accel_E', 'accel_N', 'accel_U',
        'T_atmos', 'T_sphere',
    }
    missing = sorted(required.difference(sphObj.result.columns))
    if missing:
        raise KeyError(
            "observable residual requires reconstructed state columns; missing "
            + ", ".join(missing)
        )

    row = sphObj.result.iloc[t_i]
    sphere = sphObj.initparms['sphere']
    mass = float(sphere['mass'])
    if mass <= 0.0:
        raise ValueError("sphere mass must be positive")

    x_km, y_km, z_km = geodetic2geocentricXYZ(
        float(row['gdlat']), float(row['glon']), float(row['h_km'])
    )
    position_ecef = 1000.0 * np.array([x_km, y_km, z_km], dtype=float)
    radius_m = float(np.linalg.norm(position_ecef))
    if not np.isfinite(radius_m) or radius_m <= 0.0:
        raise ValueError("invalid reconstructed geocentric position")

    ecef_to_enu = _enu_basis(row['gdlat'], row['glon'])
    velocity_enu = row[['velE', 'velN', 'velU']].to_numpy(dtype=float)
    observed_accel_enu = row[['accel_E', 'accel_N', 'accel_U']].to_numpy(dtype=float)
    velocity_ecef = ecef_to_enu.T @ velocity_enu

    radial_hat_ecef = position_ecef / radius_m
    gravity_radial = gravity_force(radius_m, sphere) / mass
    gravity_ecef = gravity_radial * radial_hat_ecef
    central_gravity_enu = ecef_to_enu @ gravity_ecef

    theta = float(np.arccos(np.clip(position_ecef[2] / radius_m, -1.0, 1.0)))
    lon = float(np.arctan2(position_ecef[1], position_ecef[0]))
    j2_spherical = (
        j2_acceleration_spherical(radius_m, theta)
        if bool(include_j2_correction)
        else np.zeros(3, dtype=float)
    )
    radial_hat = np.array(
        [np.sin(theta) * np.cos(lon), np.sin(theta) * np.sin(lon), np.cos(theta)]
    )
    colatitude_hat = np.array(
        [np.cos(theta) * np.cos(lon), np.cos(theta) * np.sin(lon), -np.sin(theta)]
    )
    modeled_j2_ecef = j2_spherical[0] * radial_hat + j2_spherical[1] * colatitude_hat
    modeled_j2_enu = ecef_to_enu @ modeled_j2_ecef
    gravity_enu = central_gravity_enu + modeled_j2_enu

    omega_ecef = np.array([0.0, 0.0, float(Omega)], dtype=float)
    coriolis_ecef = -2.0 * np.cross(omega_ecef, velocity_ecef)
    centrifugal_ecef = -np.cross(omega_ecef, np.cross(omega_ecef, position_ecef))
    coriolis_enu = ecef_to_enu @ coriolis_ecef
    centrifugal_enu = ecef_to_enu @ centrifugal_ecef
    rotating_frame_enu = coriolis_enu + centrifugal_enu

    measured_non_grav_enu = observed_accel_enu - gravity_enu - rotating_frame_enu
    out = {
        'position_ecef_m': position_ecef,
        'radius_m': radius_m,
        'velocity_enu': velocity_enu,
        'velocity_ecef': velocity_ecef,
        'observed_accel_enu': observed_accel_enu,
        'central_gravity_enu': central_gravity_enu,
        'modeled_j2_enu': modeled_j2_enu,
        'gravity_enu': gravity_enu,
        'coriolis_enu': coriolis_enu,
        'centrifugal_enu': centrifugal_enu,
        'rotating_frame_enu': rotating_frame_enu,
        'measured_non_grav_enu': measured_non_grav_enu,
    }

    if rho is None and wU is None:
        return out
    if rho is None or wU is None:
        raise ValueError("rho and wU must either both be supplied or both omitted")

    rho = float(rho)
    wU = float(wU)
    # Buoyancy is opposite modeled gravity and scales as displaced mass / mass.
    buoyancy_enu = -(rho * float(sphere['V']) / mass) * gravity_enu
    inferred_drag_enu = measured_non_grav_enu - buoyancy_enu

    drag_u = float(inferred_drag_enu[2])
    if np.abs(drag_u) <= np.finfo(float).tiny:
        relative_velocity_enu = np.full(3, np.nan, dtype=float)
    else:
        relative_velocity_enu = inferred_drag_enu / drag_u * (velocity_enu[2] - wU)

    relative_speed = float(np.linalg.norm(relative_velocity_enu))
    reynolds = Reynolds(rho, relative_speed, sphere['d'], float(row['T_atmos']))
    mach = Mach(relative_speed, float(row['T_atmos']))
    cd = DragCoeff(
        reynolds,
        mach,
        T=float(row['T_atmos']),
        TW=float(row['T_sphere']),
        model=drag_model,
    )
    drag_scale = rho * float(sphere['A']) * float(cd) * relative_speed / (2.0 * mass)
    trial_drag_enu = -drag_scale * relative_velocity_enu
    residual_enu = inferred_drag_enu - trial_drag_enu

    out.update(
        {
            'trial_rho': rho,
            'trial_wU': wU,
            'buoyancy_enu': buoyancy_enu,
            'inferred_drag_enu': inferred_drag_enu,
            'relative_velocity_enu': relative_velocity_enu,
            'relative_speed_m_s': relative_speed,
            'reynolds_number': float(reynolds),
            'mach_number': float(mach),
            'drag_coefficient': float(cd),
            'trial_drag_enu': trial_drag_enu,
            'residual_enu': residual_enu,
        }
    )
    return out


def compute_observable_force_diagnostics(sphObj, t_i, rho, wU,
                                         drag_model='all_regime',
                                         include_j2_correction=True):
    """Return scalar, SI-unit diagnostics for one observable residual sample."""
    terms = get_observable_force_terms(
        sphObj,
        t_i,
        rho=rho,
        wU=wU,
        drag_model=drag_model,
        include_j2_correction=include_j2_correction,
    )

    def mag(name):
        return float(np.linalg.norm(np.asarray(terms[name], dtype=float)))

    drag_mag = mag('trial_drag_enu')
    denom = max(drag_mag, np.finfo(float).tiny)
    return {
        'observed_accel_m_s2': mag('observed_accel_enu'),
        'gravity_accel_m_s2': mag('gravity_enu'),
        'modeled_j2_accel_m_s2': mag('modeled_j2_enu'),
        'coriolis_accel_m_s2': mag('coriolis_enu'),
        'centrifugal_accel_m_s2': mag('centrifugal_enu'),
        'rotating_frame_accel_m_s2': mag('rotating_frame_enu'),
        'measured_non_grav_accel_m_s2': mag('measured_non_grav_enu'),
        'trial_buoyancy_accel_m_s2': mag('buoyancy_enu'),
        'inferred_drag_accel_m_s2': mag('inferred_drag_enu'),
        'trial_drag_accel_m_s2': drag_mag,
        'residual_accel_m_s2': mag('residual_enu'),
        'gravity_to_drag_ratio': mag('gravity_enu') / denom,
        'rotating_frame_to_drag_ratio': mag('rotating_frame_enu') / denom,
        'drag_coefficient': float(terms['drag_coefficient']),
        'relative_speed_m_s': float(terms['relative_speed_m_s']),
    }


def compute_navigation_osse_diagnostics(sphObj, t_i, rho, wU,
                                        drag_model='all_regime',
                                        include_j2_correction=True):
    """Score navigation reconstruction for an OSSE sample.

    Truth-force columns are used only here, after retrieval, to quantify total
    acceleration error. They are never passed into the observable residual.
    Returned values are NaN when a real-data or non-navigation fixture does not
    provide the corresponding validation fields.
    """
    row = sphObj.result.iloc[t_i]
    terms = get_observable_force_terms(
        sphObj, t_i, rho=rho, wU=wU, drag_model=drag_model,
        include_j2_correction=include_j2_correction,
    )
    out = {
        'nav_position_error_m': float(row.get('nav_position_error_m', np.nan)),
        'nav_velocity_noise_error_m_s': float(row.get('nav_velocity_noise_error_m_s', np.nan)),
        'nav_acceleration_noise_error_m_s2': float(row.get('nav_acceleration_noise_error_m_s2', np.nan)),
        'nav_derivative_window_s': float(row.get('nav_derivative_window_s', np.nan)),
        'nav_vertical_resolution_km': float(row.get('nav_vertical_resolution_km', np.nan)),
        'nav_total_acceleration_error_m_s2': np.nan,
        'nav_acceleration_to_drag_ratio': np.nan,
        'deterministic_force_model_error_m_s2': np.nan,
        'deterministic_force_to_drag_ratio': np.nan,
        'combined_acceleration_error_m_s2': np.nan,
        'combined_acceleration_to_drag_ratio': np.nan,
    }

    truth_drag_cols = ['accel_dragE', 'accel_dragN', 'accel_dragU']
    truth_buoy_cols = ['accel_buoyancyE', 'accel_buoyancyN', 'accel_buoyancyU']
    if all(col in sphObj.result.columns for col in truth_drag_cols + truth_buoy_cols):
        truth_drag = row[truth_drag_cols].to_numpy(dtype=float)
        truth_buoy = row[truth_buoy_cols].to_numpy(dtype=float)
        truth_j2_cols = ['accel_j2E', 'accel_j2N', 'accel_j2U']
        truth_j2 = (
            row[truth_j2_cols].to_numpy(dtype=float)
            if all(col in sphObj.result.columns for col in truth_j2_cols)
            else np.zeros(3, dtype=float)
        )
        expected_nominal_accel = (
            terms['gravity_enu']
            + terms['rotating_frame_enu']
            + truth_buoy
            + truth_drag
        )
        modeled_j2 = np.asarray(terms['modeled_j2_enu'], dtype=float)
        j2_model_error = truth_j2 - modeled_j2
        expected_truth_accel = expected_nominal_accel + j2_model_error
        navigation_error = float(
            np.linalg.norm(terms['observed_accel_enu'] - expected_truth_accel)
        )
        deterministic_error = float(np.linalg.norm(j2_model_error))
        combined_error = float(
            np.linalg.norm(terms['observed_accel_enu'] - expected_nominal_accel)
        )
        truth_drag_mag = float(np.linalg.norm(truth_drag))
        drag_denominator = max(truth_drag_mag, np.finfo(float).tiny)
        out['nav_total_acceleration_error_m_s2'] = navigation_error
        out['nav_acceleration_to_drag_ratio'] = navigation_error / drag_denominator
        out['deterministic_force_model_error_m_s2'] = deterministic_error
        out['deterministic_force_to_drag_ratio'] = deterministic_error / drag_denominator
        out['combined_acceleration_error_m_s2'] = combined_error
        out['combined_acceleration_to_drag_ratio'] = combined_error / drag_denominator
    elif np.isfinite(out['nav_acceleration_noise_error_m_s2']):
        trial_drag_mag = float(np.linalg.norm(terms['trial_drag_enu']))
        out['nav_acceleration_to_drag_ratio'] = (
            out['nav_acceleration_noise_error_m_s2']
            / max(trial_drag_mag, np.finfo(float).tiny)
        )
    return out


def get_sphere_target_vector(sphObj, t_i, drag_model='all_regime',
                             residual_mode='observable',
                             include_j2_correction=True):
    """Return one sphere's vector residual for density/wind inversion.

    ``observable`` (default) reconstructs every deterministic acceleration
    term from measured position and velocity. ``legacy`` preserves the former
    internally consistent OSSE residual, which reads stored truth-force
    columns and is retained only for comparison with historical results.
    """
    mode = str(residual_mode).strip().lower()
    if mode == 'legacy':
        return _get_sphere_target_vector_legacy(sphObj, t_i, drag_model=drag_model)
    if mode != 'observable':
        raise ValueError("residual_mode must be 'observable' or 'legacy'")

    def Jvecfunc(rho, wU):
        return get_observable_force_terms(
            sphObj,
            t_i,
            rho=rho,
            wU=wU,
            drag_model=drag_model,
            include_j2_correction=include_j2_correction,
        )['residual_enu']

    return Jvecfunc


def get_wind_measurements(sphObj, t_i, rho, wU, residual_mode='observable',
                          drag_model='all_regime', include_j2_correction=True):
    """
    Get the ith of N terms of winds from the proportionality relation

    Inspired by Wu et al (2020) and Spencer Hetch's notes.

    God willing and the creak don't rise, the function should return
    the horizontal wind measurements with the input of rho and wU!

    """
    mode = str(residual_mode).strip().lower()
    if mode == 'observable':
        terms = get_observable_force_terms(
            sphObj,
            t_i,
            rho=rho,
            wU=wU,
            drag_model=drag_model,
            include_j2_correction=include_j2_correction,
        )
        vrel = terms['relative_velocity_enu']
        velocity = terms['velocity_enu']
        wind_e = velocity[0] - vrel[0]
        wind_n = velocity[1] - vrel[1]
        return np.array([rho, wind_e, wind_n, wU], dtype=float)
    if mode != 'legacy':
        raise ValueError("residual_mode must be 'observable' or 'legacy'")

    ##############################
    # Rafael: I'm redefining some of these function that were already present in
    # the function get_target_function. I'm not sure I can just call them in here
    # so I'm redefining them. Getting the target function is a lot of the same as
    # calculating the proportionality relation...

    if sphObj.result is None:
        print("Simulation results not yet available! Execute Spheresim.run() first")
        return None

    dfslice = sphObj.result.iloc[t_i]

    accel_totE = dfslice['accel_E']
    accel_totN = dfslice['accel_N']
    accel_totU = dfslice['accel_U']

    # Sphere properties that we use
    V = sphObj.initparms['sphere']['V']  # volume, m^3
    # A = sphObj.initparms['sphere']['A']  # area, m^2
    m = sphObj.initparms['sphere']['mass']  # mass, kg

    vE, vN, vU = dfslice[['velE', 'velN', 'velU']]

    # Get r in geocentric coords for calculating buoyancy force
    r, gclat, glon = sphObj.get_gc_coords()
    r, gclat, glon = r[t_i], gclat[t_i], glon[t_i]

    # Put unit rhat vector in here to get gravity and buoyancy vectors (which only have an r component, to some approximation)
    # resolved into northward and upward components
    g = gravity_force(r, sphObj.initparms['sphere']) / m
    rhatENU = np.array([dfslice['accel_gravityE'], dfslice['accel_gravityN'], dfslice['accel_gravityU']]) / g

    # Form vector consisting only of buoyancy and drag forces
    # In the formulation of Wu et al (2020), which includes only four forces
    # (gravity, drag, buoyancy, coriolis),
    # this vector is equivalent to a_tot-a_gravity-a_coriolis
    accel_bd_E = dfslice['accel_buoyancyE'] + dfslice['accel_dragE']
    accel_bd_N = dfslice['accel_buoyancyN'] + dfslice['accel_dragN']
    accel_bd_U = dfslice['accel_buoyancyU'] + dfslice['accel_dragU']
    accel_bd_vec = np.array([accel_bd_E, accel_bd_N, accel_bd_U])

    # Get "b" vector (vector of coefficients for buoyancy force)
    # NEGATIVE sign because buoyancy for should point the OPPOSITE direction
    bE = -V * dfslice['accel_gravityE'] / m
    bN = -V * dfslice['accel_gravityN'] / m
    bU = -V * dfslice['accel_gravityU'] / m

    bvec = np.array([bE, bN, bU])

    ##############################
    # Now define Ae, An, Au as functions of rho
    def Ae(rho, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        # dfslice = kw['dfslice']
        # r = kw['r']
        # sphere = kw['sphere']
        accel_bd_E_num = dfslice['accel_buoyancyE'] + dfslice['accel_dragE']
        return accel_bd_E_num - buoyancy_force(r, rho, sphere) * rhatENU[
            0]  # Subtract only eastward component of buoyancy

    def An(rho, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        accel_bd_N_num = dfslice['accel_buoyancyN'] + dfslice['accel_dragN']
        return accel_bd_N_num - buoyancy_force(r, rho, sphere) * rhatENU[
            1]  # Subtract only northward component of buoyancy

    def Au(rho, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        accel_bd_U_num = dfslice['accel_buoyancyU'] + dfslice['accel_dragU']
        return accel_bd_U_num - buoyancy_force(r, rho, sphere) * rhatENU[
            2]  # Subtract only upward component of buoyancy

    ##############################
    # Define R functions, which are functions for getting relative velocity
    # For example, the relative eastward velocity (vE-wE) = RE * (vU-wU)
    def RE(rho, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        Aeval = Ae(rho,
                   dfslice=dfslice, r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)
        Auval = Au(rho,
                   dfslice=dfslice, r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)

        return Aeval / Auval

    def RN(rho, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        Anval = An(rho,
                   dfslice=dfslice, r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)
        Auval = Au(rho,
                   dfslice=dfslice, r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)

        return Anval / Auval

    def velrel(rho, wU, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU):
        REval = RE(rho,
                   dfslice=dfslice,
                   r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)

        RNval = RN(rho,
                   dfslice=dfslice,
                   r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)

        vU = dfslice['velU']

        vrE = REval * (vU - wU)
        vrN = RNval * (vU - wU)
        vrU = vU - wU

        return np.array([vrE, vrN, vrU])

    vrE, vrN, vrU = velrel(rho, wU, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU)

    wE, wN = vE - vrE, vN - vrN

    return np.array([rho, wE, wN, wU])


def _get_sphere_sample_terms(sphObj, t_i, rho,
                             residual_mode='observable',
                             drag_model='all_regime',
                             include_j2_correction=True):
    """
    Compute local A-vector terms used in proportionality relations.

    Scientifically:
    - Au appears in denominators RE=Ae/Au and RN=An/Au.
    - Small |Au| indicates potentially unstable retrieval geometry.
    """
    if sphObj.result is None:
        raise ValueError("Simulation results not yet available! Execute Spheresim.run() first")

    mode = str(residual_mode).strip().lower()
    if mode == 'observable':
        # wU changes the inferred relative-velocity magnitude, but not the
        # A-vector used by the proportionality relation and singularity check.
        terms = get_observable_force_terms(
            sphObj,
            t_i,
            rho=rho,
            wU=0.0,
            drag_model=drag_model,
            include_j2_correction=include_j2_correction,
        )
        accel_drag = np.asarray(terms['inferred_drag_enu'], dtype=float)
        sphere = sphObj.initparms['sphere']
        gravity = np.asarray(terms['gravity_enu'], dtype=float)
        bvec = -(float(sphere['V']) / float(sphere['mass'])) * gravity
        return {
            "Ae": float(accel_drag[0]),
            "An": float(accel_drag[1]),
            "Au": float(accel_drag[2]),
            "accel_bd_vec": np.asarray(terms['measured_non_grav_enu'], dtype=float),
            "bvec": bvec,
        }
    if mode != 'legacy':
        raise ValueError("residual_mode must be 'observable' or 'legacy'")

    dfslice = sphObj.result.iloc[t_i]
    sphere = sphObj.initparms['sphere']
    V = sphere['V']
    m = sphere['mass']

    r, gclat, glon = sphObj.get_gc_coords()
    r = r[t_i]

    g = gravity_force(r, sphere) / m
    g_safe = g if np.abs(g) > 1e-16 else np.sign(g) * 1e-16 + 1e-16
    rhatENU = np.array(
        [dfslice['accel_gravityE'], dfslice['accel_gravityN'], dfslice['accel_gravityU']]
    ) / g_safe

    accel_bd_E = dfslice['accel_buoyancyE'] + dfslice['accel_dragE']
    accel_bd_N = dfslice['accel_buoyancyN'] + dfslice['accel_dragN']
    accel_bd_U = dfslice['accel_buoyancyU'] + dfslice['accel_dragU']

    bE = -V * dfslice['accel_gravityE'] / m
    bN = -V * dfslice['accel_gravityN'] / m
    bU = -V * dfslice['accel_gravityU'] / m

    buoy = buoyancy_force(r, rho, sphere)
    Ae = accel_bd_E - buoy * rhatENU[0]
    An = accel_bd_N - buoy * rhatENU[1]
    Au = accel_bd_U - buoy * rhatENU[2]

    return {
        "Ae": float(Ae),
        "An": float(An),
        "Au": float(Au),
        "accel_bd_vec": np.array([accel_bd_E, accel_bd_N, accel_bd_U], dtype=float),
        "bvec": np.array([bE, bN, bU], dtype=float),
    }


def is_near_singular_denominator(Au, Ae, An, abs_tol=1e-6, rel_tol=1e-3):
    """
    Flag near-singular denominator in proportionality relation.

    We classify as near-singular when:
    |Au| <= max(abs_tol, rel_tol * scale), where scale = max(|Ae|,|An|,|Au|,1).
    """
    scale = max(np.abs(Ae), np.abs(An), np.abs(Au), 1.0)
    thresh = max(abs_tol, rel_tol * scale)
    return bool(np.abs(Au) <= thresh)


def _stack_target_vectors(spheres, t_is, rho, wU, drag_model='all_regime',
                          residual_mode='observable',
                          include_j2_correction=True):
    vecs = []
    for i, sph in enumerate(spheres):
        Jvec = get_sphere_target_vector(
            sph,
            t_is[i],
            drag_model=drag_model,
            residual_mode=residual_mode,
            include_j2_correction=include_j2_correction,
        )
        vecs.append(np.asarray(Jvec(rho, wU), dtype=float).ravel())
    return np.concatenate(vecs)


def compute_local_identifiability(
    spheres,
    t_is,
    rho,
    wU,
    drho=None,
    dwU=None,
    rel_step=1e-4,
    abs_step_rho=1e-14,
    abs_step_wU=1e-4,
    cond_good=1e5,
    cond_bad=1e8,
    smin_good=1e-5,
    smin_bad=1e-8,
    drag_model='all_regime',
    residual_mode='observable',
    include_j2_correction=True,
    use_log10_rho_jacobian=True,
    wU_scale_m_s=10.0,
):
    """
    Compute local numerical Jacobian and conditioning metrics at retrieval solution.

    Jacobian is built from stacked residual vectors of all spheres at a fixed altitude.
    """
    rho = float(rho)
    wU = float(wU)
    drho = max(abs_step_rho, rel_step * max(np.abs(rho), 1e-14)) if drho is None else float(np.abs(drho))
    dwU = max(abs_step_wU, rel_step * max(np.abs(wU), 1.0)) if dwU is None else float(np.abs(dwU))

    if use_log10_rho_jacobian and rho > 0.0:
        dlogrho = max(float(rel_step), 1e-6)
        f_p = _stack_target_vectors(
            spheres, t_is, rho * (10.0 ** dlogrho), wU,
            drag_model=drag_model, residual_mode=residual_mode,
            include_j2_correction=include_j2_correction,
        )
        f_m = _stack_target_vectors(
            spheres, t_is, rho * (10.0 ** -dlogrho), wU,
            drag_model=drag_model, residual_mode=residual_mode,
            include_j2_correction=include_j2_correction,
        )
        dfd_rho = (f_p - f_m) / (2.0 * dlogrho)
        rho_parameterization = 'log10_rho'
    else:
        f_p = _stack_target_vectors(
            spheres, t_is, rho + drho, wU,
            drag_model=drag_model, residual_mode=residual_mode,
            include_j2_correction=include_j2_correction,
        )
        if rho - drho > 0.0:
            f_m = _stack_target_vectors(
                spheres, t_is, rho - drho, wU,
                drag_model=drag_model, residual_mode=residual_mode,
                include_j2_correction=include_j2_correction,
            )
            dfd_rho = (f_p - f_m) / (2.0 * drho)
        else:
            f_0 = _stack_target_vectors(
                spheres, t_is, rho, wU,
                drag_model=drag_model, residual_mode=residual_mode,
                include_j2_correction=include_j2_correction,
            )
            dfd_rho = (f_p - f_0) / drho
        rho_parameterization = 'rho_kg_m3'

    f_p = _stack_target_vectors(
        spheres, t_is, rho, wU + dwU,
        drag_model=drag_model, residual_mode=residual_mode,
        include_j2_correction=include_j2_correction,
    )
    f_m = _stack_target_vectors(
        spheres, t_is, rho, wU - dwU,
        drag_model=drag_model, residual_mode=residual_mode,
        include_j2_correction=include_j2_correction,
    )
    dfd_wU = (f_p - f_m) / (2.0 * dwU) * float(wU_scale_m_s)

    J = np.column_stack([dfd_rho, dfd_wU])
    svals = np.linalg.svd(J, compute_uv=False)
    s_max = float(np.max(svals)) if svals.size else np.nan
    s_min = float(np.min(svals)) if svals.size else np.nan
    if not np.isfinite(s_max) or not np.isfinite(s_min) or s_min <= 0.0:
        cond = np.inf
    else:
        cond = float(s_max / s_min)

    if (not np.isfinite(cond)) or (cond >= cond_bad) or (s_min <= smin_bad):
        cls = "ill_conditioned"
    elif (cond >= cond_good) or (s_min <= smin_good):
        cls = "marginal"
    else:
        cls = "well_conditioned"

    return {
        "jacobian": J,
        "singular_values": svals,
        "condition_number": cond,
        "smallest_singular_value": s_min,
        "conditioning_class": cls,
        "rho_jacobian_parameterization": rho_parameterization,
        "wU_jacobian_scale_m_s": float(wU_scale_m_s),
    }


def _sample_time_seconds(sphObj, t_i):
    if sphObj.result is None:
        return np.nan
    row = sphObj.result.iloc[t_i]
    if 't_elapsed' in sphObj.result.columns:
        return float(row['t_elapsed'])
    try:
        return float(sphObj.result.index[t_i])
    except Exception:
        return np.nan


def _sample_time_seconds_from_result(result, sample_i):
    row = result.iloc[int(sample_i)]
    if 't_elapsed' in result.columns:
        return float(row['t_elapsed'])
    try:
        return float(result.index[int(sample_i)])
    except Exception:
        return np.nan


def _interpolate_truth_altitude_crossing(sphObj, altitude_km):
    """Interpolate a descending truth-trajectory crossing at one altitude.

    Navigation reconstruction intentionally downsamples the observable record,
    so nearest-sample timestamps can quantize a real sub-sample separation to
    zero. Separation diagnostics use ``result_old`` (when available) and
    interpolate the forward-model crossing. These truth values are diagnostic
    only and are never exposed to the inversion.
    """
    result_old = getattr(sphObj, 'result_old', None)
    result = result_old if result_old is not None else sphObj.result
    if result is None or len(result) == 0 or 'h_km' not in result.columns:
        return None

    altitude_km = float(altitude_km)
    h = result['h_km'].to_numpy(dtype=float)
    finite_pairs = np.isfinite(h[:-1]) & np.isfinite(h[1:])
    crosses = finite_pairs & ((h[:-1] - altitude_km) * (h[1:] - altitude_km) <= 0.0)
    descending = crosses & (h[1:] <= h[:-1])
    candidates = np.flatnonzero(descending)
    if candidates.size == 0:
        candidates = np.flatnonzero(crosses)

    if candidates.size == 0:
        sample_i = int(np.nanargmin(np.abs(h - altitude_km)))
        row = result.iloc[sample_i]
        values = {name: row[name] for name in result.columns}
        values['_sample_time_s'] = _sample_time_seconds_from_result(result, sample_i)
        return pd.Series(values)

    i0 = int(candidates[0])
    i1 = i0 + 1
    h0, h1 = float(h[i0]), float(h[i1])
    fraction = 0.0 if h1 == h0 else float((altitude_km - h0) / (h1 - h0))
    fraction = float(np.clip(fraction, 0.0, 1.0))
    values = {}
    for name in result.columns:
        try:
            value0 = float(result.iloc[i0][name])
            value1 = float(result.iloc[i1][name])
        except (TypeError, ValueError):
            continue
        values[name] = value0 + fraction * (value1 - value0)
    values['h_km'] = altitude_km
    time0 = _sample_time_seconds_from_result(result, i0)
    time1 = _sample_time_seconds_from_result(result, i1)
    values['_sample_time_s'] = time0 + fraction * (time1 - time0)
    return pd.Series(values)


def compute_pair_sample_separation(sph0, t0_i, sph1, t1_i, altitude_km=None):
    """
    Compute temporal and geometric separation between the two sphere samples.

    Returned metrics (SI):
    - dt_seconds
    - separation_3d_m
    - separation_horizontal_m
    - separation_vertical_m
    """
    if altitude_km is None:
        r0 = sph0.result.iloc[t0_i]
        r1 = sph1.result.iloc[t1_i]
        t0 = _sample_time_seconds(sph0, t0_i)
        t1 = _sample_time_seconds(sph1, t1_i)
        diagnostic_source = 'observable_nearest_sample'
    else:
        r0 = _interpolate_truth_altitude_crossing(sph0, altitude_km)
        r1 = _interpolate_truth_altitude_crossing(sph1, altitude_km)
        if r0 is None or r1 is None:
            return {
                'sample_t0_s': np.nan,
                'sample_t1_s': np.nan,
                'sample_dt_s': np.nan,
                'separation_3d_m': np.nan,
                'separation_horizontal_m': np.nan,
                'separation_vertical_m': np.nan,
                'separation_diagnostic_source': 'not_available',
            }
        t0, t1 = float(r0['_sample_time_s']), float(r1['_sample_time_s'])
        diagnostic_source = 'interpolated_truth_altitude_crossing'

    x0, y0, z0 = geodetic2geocentricXYZ(r0['gdlat'], r0['glon'], r0['h_km'])
    x1, y1, z1 = geodetic2geocentricXYZ(r1['gdlat'], r1['glon'], r1['h_km'])
    dx = (x1 - x0) * 1000.0
    dy = (y1 - y0) * 1000.0
    dz = (z1 - z0) * 1000.0
    sep_3d = float(np.sqrt(dx * dx + dy * dy + dz * dz))

    lat1 = np.deg2rad(float(r0['gdlat']))
    lon1 = np.deg2rad(float(r0['glon']))
    lat2 = np.deg2rad(float(r1['gdlat']))
    lon2 = np.deg2rad(float(r1['glon']))
    dlat = lat2 - lat1
    dlon = (lon2 - lon1 + np.pi) % (2.0 * np.pi) - np.pi
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(max(1.0 - a, 0.0)))
    r_earth_m = 6371000.0 + 0.5 * (float(r0['h_km']) + float(r1['h_km'])) * 1000.0
    sep_h = float(r_earth_m * c)

    sep_v = float(np.abs(float(r1['h_km']) - float(r0['h_km'])) * 1000.0)
    dt = float(np.abs(t1 - t0)) if (np.isfinite(t0) and np.isfinite(t1)) else np.nan

    return {
        "sample_t0_s": t0,
        "sample_t1_s": t1,
        "sample_dt_s": dt,
        "separation_3d_m": sep_3d,
        "separation_horizontal_m": sep_h,
        "separation_vertical_m": sep_v,
        "separation_diagnostic_source": diagnostic_source,
    }


def compute_pair_atmospheric_mismatch(sph0, t0_i, sph1, t1_i, altitude_km=None):
    """Quantify how different the two sampled OSSE atmospheres actually are."""
    if altitude_km is None:
        row0 = sph0.result.iloc[t0_i]
        row1 = sph1.result.iloc[t1_i]
    else:
        row0 = _interpolate_truth_altitude_crossing(sph0, altitude_km)
        row1 = _interpolate_truth_altitude_crossing(sph1, altitude_km)
        if row0 is None or row1 is None:
            row0, row1 = pd.Series(dtype=float), pd.Series(dtype=float)
    out = {
        'pair_truth_density_relative_difference': np.nan,
        'pair_truth_horizontal_wind_difference_m_s': np.nan,
        'pair_truth_vertical_wind_difference_m_s': np.nan,
        'pair_truth_temperature_difference_K': np.nan,
    }
    if 'rho' in row0.index and 'rho' in row1.index:
        rho0, rho1 = float(row0['rho']), float(row1['rho'])
        out['pair_truth_density_relative_difference'] = abs(rho1 - rho0) / max(
            0.5 * (abs(rho0) + abs(rho1)), np.finfo(float).tiny
        )
    if all(name in row0.index and name in row1.index for name in ('Uwind', 'Vwind')):
        out['pair_truth_horizontal_wind_difference_m_s'] = float(
            np.hypot(float(row1['Uwind']) - float(row0['Uwind']),
                     float(row1['Vwind']) - float(row0['Vwind']))
        )
    if 'Wwind' in row0.index and 'Wwind' in row1.index:
        out['pair_truth_vertical_wind_difference_m_s'] = abs(
            float(row1['Wwind']) - float(row0['Wwind'])
        )
    if 'T_atmos' in row0.index and 'T_atmos' in row1.index:
        out['pair_truth_temperature_difference_K'] = abs(
            float(row1['T_atmos']) - float(row0['T_atmos'])
        )
    return out


def _add_scientific_validity_flags(row, pair_density_relative_max=0.05,
                                   pair_horizontal_wind_difference_max_m_s=5.0):
    """Attach conservative, auditable validity flags to one retrieval row."""
    density_difference = row.get('pair_truth_density_relative_difference', np.nan)
    wind_difference = row.get('pair_truth_horizontal_wind_difference_m_s', np.nan)
    pair_available = bool(np.isfinite(density_difference) and np.isfinite(wind_difference))
    pair_pass = bool(
        pair_available
        and density_difference <= float(pair_density_relative_max)
        and wind_difference <= float(pair_horizontal_wind_difference_max_m_s)
    )
    row['pair_atmosphere_quality_flag'] = pair_pass
    row['pair_atmosphere_quality_class'] = (
        'pass' if pair_pass else ('fail' if pair_available else 'not_available')
    )
    row['pair_density_relative_max'] = float(pair_density_relative_max)
    row['pair_horizontal_wind_difference_max_m_s'] = float(
        pair_horizontal_wind_difference_max_m_s
    )

    reasons = []
    if not bool(row.get('optimizer_success', False)):
        reasons.append('optimizer')
    if bool(row.get('rho_at_bound', False)) or bool(row.get('wU_at_bound', False)):
        reasons.append('bound')
    if bool(row.get('near_singular_denominator_flag', False)):
        reasons.append('singular_geometry')
    if row.get('conditioning_class') == 'ill_conditioned':
        reasons.append('conditioning')
    if row.get('navigation_quality_class') != 'pass':
        reasons.append('navigation')
    if row.get('deterministic_force_quality_class') != 'pass':
        reasons.append('deterministic_force')
    if pair_available and not pair_pass:
        reasons.append('pair_atmosphere')
    if not pair_available:
        reasons.append('pair_atmosphere_not_evaluable')
    row['scientific_validity_flag'] = len(reasons) == 0
    row['scientific_invalid_reasons'] = ','.join(reasons)
    return row


def retrieve_profile_with_diagnostics(
    spheres,
    constornot='get_neutral_wind',
    altitudes_km=None,
    k=0.5,
    use_log10_rho=False,
    method='Nelder-Mead',
    tol=1e-3,
    maxfev=10000,
    rho_nonphysical_min=0.0,
    singular_abs_tol=1e-6,
    singular_rel_tol=1e-3,
    drag_model='all_regime',
    residual_mode='observable',
    include_j2_correction=True,
    navigation_accel_to_drag_max=0.25,
    deterministic_force_to_drag_max=0.25,
    pair_density_relative_max=0.05,
    pair_horizontal_wind_difference_max_m_s=5.0,
    warm_start=True,
    rho0_init=None,
    wU0_init=None,
    multistart_wU_guesses=None,
    rho_bounds=None,
    wU_bounds=None,
    progress=False,
    progress_every=25,
    progress_label=None,
):
    """
    Retrieve (rho, wU) by altitude and emit scientific diagnostics per retrieval point.

    New diagnostics include:
    - optimizer_success
    - nonphysical_rho_flag
    - near_singular_denominator_flag (Au close to zero)
    - objective_value
    - optimizer_nfev
    - local identifiability metrics from Jacobian SVD
    - sphere-pair temporal/spatial separation metrics
    """
    rho_floor = max(float(rho_nonphysical_min), 1e-14)

    def _linear_to_opt_rho(rho_value):
        rho_value = float(rho_value)
        if not np.isfinite(rho_value):
            return np.nan
        if use_log10_rho:
            return float(np.log10(max(rho_value, rho_floor)))
        return rho_value

    def _opt_to_linear_rho(rho_value):
        rho_value = float(rho_value)
        if not np.isfinite(rho_value):
            return np.nan
        if use_log10_rho:
            rho_linear = 10.0 ** rho_value
            return float(rho_linear) if np.isfinite(rho_linear) else np.nan
        return rho_value

    def _resolve_linear_bounds(user_bounds):
        if user_bounds is None:
            return (rho_floor, np.inf)
        low, high = tuple(user_bounds)
        low = rho_floor if low is None else float(low)
        high = np.inf if high is None else float(high)
        low = max(low, rho_floor)
        if np.isfinite(high) and high < low:
            low, high = high, low
            low = max(low, rho_floor)
        return (low, high)

    def _resolve_opt_bounds(linear_bounds):
        low, high = linear_bounds
        if not use_log10_rho:
            return linear_bounds
        high_opt = 0.0 if not np.isfinite(high) else float(np.log10(max(high, rho_floor)))
        low_opt = float(np.log10(max(low, rho_floor)))
        if high_opt < low_opt:
            high_opt = low_opt
        return (low_opt, high_opt)

    spheres = list(spheres)
    if len(spheres) != 2:
        raise ValueError("retrieve_profile_with_diagnostics requires exactly two spheres.")

    if altitudes_km is None:
        altitudes_km = np.arange(300, 40, -1)
    altitudes_km = np.asarray(altitudes_km, dtype=float)

    ks = [float(k), 1.0 - float(k)]
    rows = []
    default_rho0 = rho_floor if rho0_init is None else max(float(rho0_init), rho_floor)
    default_wU0 = (-40.0 if constornot == 'constant_winds' else 0.0) if wU0_init is None else float(wU0_init)
    rho0 = float(default_rho0)
    wU0 = float(default_wU0)
    rho_linear_bounds = _resolve_linear_bounds(rho_bounds)
    rho_opt_bounds = _resolve_opt_bounds(rho_linear_bounds)
    wU_bounds_use = (-np.inf, np.inf) if wU_bounds is None else tuple(wU_bounds)

    def _nearest_alt_index(sph, wantalt):
        checkem = np.argsort(np.abs(sph.result['h_km'].values - wantalt))
        return int(checkem[0])

    n_altitudes = int(len(altitudes_km))
    progress_every = max(int(progress_every), 1)
    label = "" if progress_label in (None, "") else f"{progress_label}: "
    retrieval_t0 = perf_counter()

    if progress:
        print(
            f"{label}starting retrieval across {n_altitudes} altitude levels "
            f"({float(altitudes_km[0]):.1f} to {float(altitudes_km[-1]):.1f} km)"
        )

    for idx, wantalt in enumerate(altitudes_km, start=1):
        alt_t0 = perf_counter()
        t_is = [_nearest_alt_index(sph, wantalt) for sph in spheres]
        Jfull = get_full_target_function(
            spheres,
            ks,
            t_is,
            retrieve_wU=True,
            use_log10_rho=use_log10_rho,
            drag_model=drag_model,
            residual_mode=residual_mode,
            include_j2_correction=include_j2_correction,
        )

        def _objective_penalty(x):
            if np.ndim(x) == 0 or len(x) < 2:
                return 1e30
            rho_opt = float(x[0])
            wU_opt = float(x[1])
            if not np.isfinite(rho_opt) or not np.isfinite(wU_opt):
                return 1e30
            rho_linear = _opt_to_linear_rho(rho_opt)
            if (not np.isfinite(rho_linear)) or (rho_linear <= rho_floor):
                return 1e30
            value = Jfull(np.asarray(x, dtype=float))
            if not np.isfinite(value):
                return 1e30
            return float(value)

        rho_seed = rho0 if warm_start else default_rho0
        wU_seed = wU0 if warm_start else default_wU0
        rho_seed_opt = _linear_to_opt_rho(rho_seed)
        if multistart_wU_guesses is None:
            start_points = [np.array([rho_seed_opt, wU_seed], dtype=float)]
        else:
            start_points = [
                np.array([rho_seed_opt, float(wu_guess)], dtype=float)
                for wu_guess in multistart_wU_guesses
            ]

        opt = None
        best_fun = np.inf
        bounds = [rho_opt_bounds, wU_bounds_use]
        sp_clipped = []
        for x0 in start_points:
            x = np.array(x0, dtype=float)
            x[0] = np.clip(x[0], rho_opt_bounds[0], rho_opt_bounds[1])
            x[1] = np.clip(x[1], wU_bounds_use[0], wU_bounds_use[1])
            sp_clipped.append(x)
        start_points = sp_clipped

        method_norm = str(method).lower()
        effective_method = "Powell" if method_norm in ("nelder-mead", "nm") else method
        for x0 in start_points:
            opt_i = optimize.minimize(
                _objective_penalty,
                x0,
                args=(),
                method=effective_method,
                tol=tol,
                options={'maxfev': int(maxfev)},
                bounds=bounds,
            )
            fun_i = float(getattr(opt_i, "fun", np.inf))
            if np.isfinite(fun_i) and fun_i < best_fun:
                best_fun = fun_i
                opt = opt_i

        if opt is None:
            # Fall back to first start-point result if all objective values were non-finite.
            opt = optimize.minimize(
                _objective_penalty,
                start_points[0],
                args=(),
                method=effective_method,
                tol=tol,
                options={'maxfev': int(maxfev)},
                bounds=bounds,
            )

        rho_opt_sol = float(opt.x[0]) if np.size(opt.x) >= 1 else np.nan
        wU_sol = float(opt.x[1]) if np.size(opt.x) >= 2 else np.nan
        rho_opt_sol = float(np.clip(rho_opt_sol, rho_opt_bounds[0], rho_opt_bounds[1])) if np.isfinite(rho_opt_sol) else np.nan
        rho_sol = _opt_to_linear_rho(rho_opt_sol)
        if np.isfinite(rho_sol):
            rho_sol = float(np.clip(rho_sol, rho_linear_bounds[0], rho_linear_bounds[1]))
        if np.isfinite(wU_sol):
            wU_sol = float(np.clip(wU_sol, wU_bounds_use[0], wU_bounds_use[1]))

        rho_at_bound = bool(
            np.isfinite(rho_sol) and (
                np.isclose(rho_sol, rho_linear_bounds[0], rtol=0.0, atol=1e-12)
                or (np.isfinite(rho_linear_bounds[1]) and np.isclose(rho_sol, rho_linear_bounds[1], rtol=0.0, atol=1e-12))
            )
        )
        wU_at_bound = False
        if np.isfinite(wU_sol):
            wU_at_bound = bool(
                np.isclose(wU_sol, wU_bounds_use[0], rtol=0.0, atol=1e-9)
                or (np.isfinite(wU_bounds_use[1]) and np.isclose(wU_sol, wU_bounds_use[1], rtol=0.0, atol=1e-9))
            )
        if np.isfinite(rho_sol):
            rho0 = rho_sol
        if np.isfinite(wU_sol):
            wU0 = wU_sol

        terms0 = _get_sphere_sample_terms(
            spheres[0], t_is[0], rho_sol,
            residual_mode=residual_mode, drag_model=drag_model,
            include_j2_correction=include_j2_correction,
        )
        terms1 = _get_sphere_sample_terms(
            spheres[1], t_is[1], rho_sol,
            residual_mode=residual_mode, drag_model=drag_model,
            include_j2_correction=include_j2_correction,
        )
        near_sing_0 = is_near_singular_denominator(
            terms0['Au'], terms0['Ae'], terms0['An'], abs_tol=singular_abs_tol, rel_tol=singular_rel_tol
        )
        near_sing_1 = is_near_singular_denominator(
            terms1['Au'], terms1['Ae'], terms1['An'], abs_tol=singular_abs_tol, rel_tol=singular_rel_tol
        )

        ident = compute_local_identifiability(
            spheres,
            t_is,
            rho_sol,
            wU_sol,
            drag_model=drag_model,
            residual_mode=residual_mode,
            include_j2_correction=include_j2_correction,
        )
        sep = compute_pair_sample_separation(
            spheres[0], t_is[0], spheres[1], t_is[1], altitude_km=wantalt
        )
        atmosphere_mismatch = compute_pair_atmospheric_mismatch(
            spheres[0], t_is[0], spheres[1], t_is[1], altitude_km=wantalt
        )

        rho_ret, wE0_1, wN0_1, wU_ret = get_wind_measurements(
            spheres[0], t_is[0], rho_sol, wU_sol,
            residual_mode=residual_mode, drag_model=drag_model,
            include_j2_correction=include_j2_correction,
        )
        _, wE0_2, wN0_2, _ = get_wind_measurements(
            spheres[1], t_is[1], rho_sol, wU_sol,
            residual_mode=residual_mode, drag_model=drag_model,
            include_j2_correction=include_j2_correction,
        )

        row = {
            "alt_km": float(wantalt),
            "retrieved_rho": float(rho_ret),
            "retrieved_wU": float(wU_ret),
            "retrieved_wE_s1": float(wE0_1),
            "retrieved_wN_s1": float(wN0_1),
            "retrieved_wE_s2": float(wE0_2),
            "retrieved_wN_s2": float(wN0_2),
            "optimizer_success": bool(getattr(opt, "success", False)),
            "optimizer_status": int(getattr(opt, "status", -1)),
            "optimizer_message": str(getattr(opt, "message", "")),
            "optimizer_nfev": int(getattr(opt, "nfev", -1)),
            "optimizer_njev": int(getattr(opt, "njev", -1)) if hasattr(opt, "njev") else -1,
            "objective_value": float(getattr(opt, "fun", np.nan)),
            "nonphysical_rho_flag": bool((not np.isfinite(rho_sol)) or (rho_sol <= rho_floor)),
            "near_singular_denominator_flag": bool(near_sing_0 or near_sing_1),
            "Au_s1": float(terms0['Au']),
            "Au_s2": float(terms1['Au']),
            "condition_number": float(ident["condition_number"]),
            "smallest_singular_value": float(ident["smallest_singular_value"]),
            "singular_values": ident["singular_values"].tolist(),
            "conditioning_class": ident["conditioning_class"],
            "drag_model": str(drag_model),
            "residual_mode": str(residual_mode),
            "warm_start_used": bool(warm_start),
            "initial_guess_rho": float(rho_seed),
            "initial_guess_wU": float(wU_seed),
            "multistart_n": int(len(start_points)),
            "rho_at_bound": bool(rho_at_bound),
            "wU_at_bound": bool(wU_at_bound),
        }
        if str(residual_mode).strip().lower() == 'observable':
            navigation_ratios = []
            deterministic_ratios = []
            for sphere_number, (sph, sample_i) in enumerate(zip(spheres, t_is), start=1):
                force_diag = compute_observable_force_diagnostics(
                    sph,
                    sample_i,
                    rho_sol,
                    wU_sol,
                    drag_model=drag_model,
                    include_j2_correction=include_j2_correction,
                )
                row.update({f"{name}_s{sphere_number}": value for name, value in force_diag.items()})
                forward_cda_scale = float(sph.initparms.get('cda_scale_factor', 1.0))
                row[f'forward_cda_scale_factor_s{sphere_number}'] = forward_cda_scale
                row[f'cda_systematic_density_floor_pct_s{sphere_number}'] = (
                    100.0 * abs(forward_cda_scale - 1.0)
                )
                nav_diag = compute_navigation_osse_diagnostics(
                    sph,
                    sample_i,
                    rho_sol,
                    wU_sol,
                    drag_model=drag_model,
                    include_j2_correction=include_j2_correction,
                )
                row.update({f"{name}_s{sphere_number}": value for name, value in nav_diag.items()})
                navigation_ratios.append(nav_diag['nav_acceleration_to_drag_ratio'])
                deterministic_ratios.append(nav_diag['deterministic_force_to_drag_ratio'])
            navigation_available = bool(np.all(np.isfinite(navigation_ratios)))
            navigation_pass = bool(
                navigation_available
                and np.all(np.asarray(navigation_ratios) <= float(navigation_accel_to_drag_max))
            )
            row['navigation_diagnostics_available'] = navigation_available
            row['navigation_quality_flag'] = navigation_pass
            row['navigation_quality_class'] = (
                'pass' if navigation_pass else ('fail' if navigation_available else 'not_available')
            )
            row['navigation_accel_to_drag_max'] = float(navigation_accel_to_drag_max)
            deterministic_available = bool(np.all(np.isfinite(deterministic_ratios)))
            deterministic_pass = bool(
                deterministic_available
                and np.all(
                    np.asarray(deterministic_ratios)
                    <= float(deterministic_force_to_drag_max)
                )
            )
            row['deterministic_force_diagnostics_available'] = deterministic_available
            row['deterministic_force_quality_flag'] = deterministic_pass
            row['deterministic_force_quality_class'] = (
                'pass' if deterministic_pass
                else ('fail' if deterministic_available else 'not_available')
            )
            row['deterministic_force_to_drag_max'] = float(
                deterministic_force_to_drag_max
            )
        row.update(sep)
        row.update(atmosphere_mismatch)
        _add_scientific_validity_flags(
            row,
            pair_density_relative_max=pair_density_relative_max,
            pair_horizontal_wind_difference_max_m_s=pair_horizontal_wind_difference_max_m_s,
        )
        rows.append(row)

        if progress and (
            idx == 1
            or idx == n_altitudes
            or (idx % progress_every) == 0
        ):
            elapsed_alt = perf_counter() - alt_t0
            elapsed_total = perf_counter() - retrieval_t0
            print(
                f"{label}retrieval {idx}/{n_altitudes}: alt={float(wantalt):.1f} km, "
                f"nfev={row['optimizer_nfev']}, obj={row['objective_value']:.3e}, "
                f"step={elapsed_alt:.1f}s, total={elapsed_total:.1f}s"
            )

    return pd.DataFrame(rows)


def _nearest_alt_index(sph, wantalt):
    checkem = np.argsort(np.abs(sph.result['h_km'].values - wantalt))
    return int(checkem[0])


def _as_profile_array(value, n, default, name):
    if value is None:
        return np.full(n, float(default), dtype=float)
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=float)
    arr = arr.ravel()
    if arr.size != n:
        raise ValueError(f"{name} must be scalar or length {n}; got length {arr.size}.")
    return arr.astype(float)


def _difference_matrix(n, order):
    order = int(order)
    if order not in (1, 2):
        raise ValueError("smooth_order must be 1 or 2.")
    if n <= order:
        return np.zeros((0, n), dtype=float)
    eye = np.eye(n)
    return np.diff(eye, n=order, axis=0)


def _roughness_norm(values, order=2):
    values = np.asarray(values, dtype=float).ravel()
    D = _difference_matrix(values.size, order)
    if D.size == 0:
        return 0.0
    return float(np.linalg.norm(D @ values))


def retrieve_profile_regularized(
    spheres,
    altitudes_km,
    k=0.5,
    drag_model='all_regime',
    residual_mode='observable',
    include_j2_correction=True,
    navigation_accel_to_drag_max=0.25,
    deterministic_force_to_drag_max=0.25,
    pair_density_relative_max=0.05,
    pair_horizontal_wind_difference_max_m_s=5.0,
    lambda_smooth=0.0,
    smooth_order=2,
    lambda_prior=0.0,
    wU_prior=0.0,
    wU_prior_sigma=None,
    use_log10_rho=True,
    rho_bounds=(1e-14, 1e-2),
    wU_bounds=(-250.0, 250.0),
    initial_rho=None,
    initial_wU=None,
    initialize_from_pointwise=True,
    pointwise_maxfev=1500,
    method='L-BFGS-B',
    maxiter=500,
    tol=1e-8,
    singular_abs_tol=1e-6,
    singular_rel_tol=1e-3,
    return_optimizer=False,
    progress=False,
):
    """
    Jointly retrieve density and vertical wind over an altitude profile.

    The state vector is [log10(rho_1), ..., log10(rho_n), wU_1, ..., wU_n]
    when ``use_log10_rho`` is True, and [rho_1, ..., rho_n, wU_1, ..., wU_n]
    otherwise. The objective is:

        mean(J_i(rho_i, wU_i)^2)
        + lambda_smooth * mean((D wU)^2)
        + lambda_prior * mean(((wU - wU_prior) / sigma_w)^2)

    where J_i is the existing altitude-local two-sphere target function and D is
    a first- or second-difference matrix along altitude.

    Returns a diagnostics DataFrame by default. Set ``return_optimizer=True`` to
    receive ``(df, scipy.optimize.OptimizeResult)``.
    """
    spheres = list(spheres)
    if len(spheres) != 2:
        raise ValueError("retrieve_profile_regularized currently requires exactly two spheres.")

    altitudes_km = np.asarray(altitudes_km, dtype=float).ravel()
    if altitudes_km.size == 0:
        raise ValueError("altitudes_km must contain at least one altitude.")
    n_alt = int(altitudes_km.size)

    rho_low, rho_high = tuple(rho_bounds)
    rho_low = 1e-14 if rho_low is None else float(rho_low)
    rho_high = np.inf if rho_high is None else float(rho_high)
    rho_low = max(rho_low, 1e-14)
    if np.isfinite(rho_high) and rho_high < rho_low:
        raise ValueError("rho_bounds upper bound must be >= lower bound.")

    wU_low, wU_high = tuple(wU_bounds)
    wU_low = -np.inf if wU_low is None else float(wU_low)
    wU_high = np.inf if wU_high is None else float(wU_high)
    if wU_high < wU_low:
        raise ValueError("wU_bounds upper bound must be >= lower bound.")

    if use_log10_rho:
        rho_opt_low = np.log10(rho_low)
        rho_opt_high = np.inf if not np.isfinite(rho_high) else np.log10(rho_high)
    else:
        rho_opt_low = rho_low
        rho_opt_high = rho_high

    ks = [float(k), 1.0 - float(k)]
    t_is_by_alt = [[_nearest_alt_index(sph, alt) for sph in spheres] for alt in altitudes_km]
    targetfuncs = [
        get_full_target_function(
            spheres,
            ks,
            t_is,
            retrieve_wU=True,
            use_log10_rho=use_log10_rho,
            drag_model=drag_model,
            residual_mode=residual_mode,
            include_j2_correction=include_j2_correction,
        )
        for t_is in t_is_by_alt
    ]

    if initialize_from_pointwise and (initial_rho is None or initial_wU is None):
        pointwise = retrieve_profile_with_diagnostics(
            spheres,
            altitudes_km=altitudes_km,
            k=k,
            use_log10_rho=use_log10_rho,
            drag_model=drag_model,
            residual_mode=residual_mode,
            include_j2_correction=include_j2_correction,
            maxfev=pointwise_maxfev,
            rho_bounds=(rho_low, rho_high),
            wU_bounds=(wU_low, wU_high),
            progress=progress,
            progress_label="pointwise init",
        )
        if initial_rho is None:
            initial_rho = pointwise["retrieved_rho"].to_numpy(dtype=float)
        if initial_wU is None:
            initial_wU = pointwise["retrieved_wU"].to_numpy(dtype=float)

    rho0 = _as_profile_array(initial_rho, n_alt, rho_low, "initial_rho")
    rho0 = np.clip(np.where(np.isfinite(rho0), rho0, rho_low), rho_low, rho_high)
    wU0 = _as_profile_array(initial_wU, n_alt, 0.0, "initial_wU")
    wU0 = np.clip(np.where(np.isfinite(wU0), wU0, 0.0), wU_low, wU_high)

    rho_state0 = np.log10(rho0) if use_log10_rho else rho0
    x0 = np.concatenate([rho_state0, wU0])
    bounds = [(rho_opt_low, rho_opt_high)] * n_alt + [(wU_low, wU_high)] * n_alt

    D = _difference_matrix(n_alt, smooth_order)
    wU_prior_arr = _as_profile_array(wU_prior, n_alt, 0.0, "wU_prior")
    sigma_arr = _as_profile_array(wU_prior_sigma, n_alt, 1.0, "wU_prior_sigma")
    sigma_arr = np.maximum(np.abs(sigma_arr), 1e-12)

    def _split_state(x):
        x = np.asarray(x, dtype=float)
        rho_state = x[:n_alt]
        wU = x[n_alt:]
        if use_log10_rho:
            rho = 10.0 ** rho_state
        else:
            rho = rho_state
        rho = np.clip(rho, rho_low, rho_high)
        wU = np.clip(wU, wU_low, wU_high)
        return rho, wU

    def _terms_from_state(x):
        rho, wU = _split_state(x)
        data_terms = np.empty(n_alt, dtype=float)
        for i, targetfunc in enumerate(targetfuncs):
            if use_log10_rho:
                state_i = np.array([np.log10(max(rho[i], rho_low)), wU[i]], dtype=float)
            else:
                state_i = np.array([rho[i], wU[i]], dtype=float)
            value = targetfunc(state_i)
            data_terms[i] = float(value) if np.isfinite(value) else 1e15
        data_misfit = float(np.mean(data_terms ** 2))

        if D.size and float(lambda_smooth) != 0.0:
            smooth_resid = D @ wU
            smooth_penalty = float(np.mean(smooth_resid ** 2))
        else:
            smooth_penalty = 0.0

        if float(lambda_prior) != 0.0:
            prior_resid = (wU - wU_prior_arr) / sigma_arr
            prior_penalty = float(np.mean(prior_resid ** 2))
        else:
            prior_penalty = 0.0

        objective = (
            data_misfit
            + float(lambda_smooth) * smooth_penalty
            + float(lambda_prior) * prior_penalty
        )
        if not np.isfinite(objective):
            objective = 1e30
        return objective, data_terms, data_misfit, smooth_penalty, prior_penalty

    def objective(x):
        return _terms_from_state(x)[0]

    opt = optimize.minimize(
        objective,
        x0,
        method=method,
        bounds=bounds,
        tol=tol,
        options={"maxiter": int(maxiter)},
    )

    objective_value, data_terms, data_misfit, smooth_penalty, prior_penalty = _terms_from_state(opt.x)
    rho_sol, wU_sol = _split_state(opt.x)
    rho_state_sol = np.log10(np.maximum(rho_sol, rho_low)) if use_log10_rho else rho_sol

    total_regularization = float(lambda_smooth) * smooth_penalty + float(lambda_prior) * prior_penalty
    total_positive = data_misfit + total_regularization
    regularization_fraction = (
        float(total_regularization / total_positive) if total_positive > 0.0 else 0.0
    )
    prior_weighted = float(lambda_prior) * prior_penalty
    prior_fraction = float(prior_weighted / total_positive) if total_positive > 0.0 else 0.0
    roughness = _roughness_norm(wU_sol, order=smooth_order)

    rows = []
    for i, alt in enumerate(altitudes_km):
        t_is = t_is_by_alt[i]
        terms0 = _get_sphere_sample_terms(
            spheres[0], t_is[0], rho_sol[i],
            residual_mode=residual_mode, drag_model=drag_model,
            include_j2_correction=include_j2_correction,
        )
        terms1 = _get_sphere_sample_terms(
            spheres[1], t_is[1], rho_sol[i],
            residual_mode=residual_mode, drag_model=drag_model,
            include_j2_correction=include_j2_correction,
        )
        near_sing_0 = is_near_singular_denominator(
            terms0['Au'], terms0['Ae'], terms0['An'],
            abs_tol=singular_abs_tol, rel_tol=singular_rel_tol,
        )
        near_sing_1 = is_near_singular_denominator(
            terms1['Au'], terms1['Ae'], terms1['An'],
            abs_tol=singular_abs_tol, rel_tol=singular_rel_tol,
        )
        ident = compute_local_identifiability(
            spheres,
            t_is,
            rho_sol[i],
            wU_sol[i],
            drag_model=drag_model,
            residual_mode=residual_mode,
            include_j2_correction=include_j2_correction,
        )
        sep = compute_pair_sample_separation(
            spheres[0], t_is[0], spheres[1], t_is[1], altitude_km=alt
        )
        atmosphere_mismatch = compute_pair_atmospheric_mismatch(
            spheres[0], t_is[0], spheres[1], t_is[1], altitude_km=alt
        )

        true_rho = np.nan
        true_wU = np.nan
        row0 = spheres[0].result.iloc[t_is[0]]
        if "rho" in spheres[0].result.columns:
            true_rho = float(row0["rho"])
        if "Wwind" in spheres[0].result.columns:
            true_wU = float(row0["Wwind"])

        prior_pull_sigma = float((wU_sol[i] - wU_prior_arr[i]) / sigma_arr[i])
        data_class = "data_constrained"
        if bool(near_sing_0 or near_sing_1) or ident["conditioning_class"] == "ill_conditioned":
            data_class = "weakly_constrained"
        if prior_fraction >= 0.5:
            data_class = "prior_dominated"

        row = {
            "alt_km": float(alt),
            "retrieved_rho": float(rho_sol[i]),
            "retrieved_log10_rho": float(rho_state_sol[i]) if use_log10_rho else np.nan,
            "retrieved_wU": float(wU_sol[i]),
            "true_rho": true_rho,
            "true_wU": true_wU,
            "data_misfit_term": float(data_terms[i]),
            "data_misfit_value": float(data_misfit),
            "smoothness_penalty_value": float(smooth_penalty),
            "prior_penalty_value": float(prior_penalty),
            "regularized_objective_value": float(objective_value),
            "regularization_fraction": float(regularization_fraction),
            "prior_fraction": float(prior_fraction),
            "wU_prior": float(wU_prior_arr[i]),
            "wU_prior_sigma": float(sigma_arr[i]),
            "wU_prior_pull_sigma": prior_pull_sigma,
            "wU_profile_roughness": float(roughness),
            "optimizer_success": bool(getattr(opt, "success", False)),
            "optimizer_status": int(getattr(opt, "status", -1)),
            "optimizer_message": str(getattr(opt, "message", "")),
            "optimizer_nfev": int(getattr(opt, "nfev", -1)),
            "objective_value": float(objective_value),
            "lambda_smooth": float(lambda_smooth),
            "smooth_order": int(smooth_order),
            "lambda_prior": float(lambda_prior),
            "drag_model": str(drag_model),
            "residual_mode": str(residual_mode),
            "near_singular_denominator_flag": bool(near_sing_0 or near_sing_1),
            "Au_s1": float(terms0['Au']),
            "Au_s2": float(terms1['Au']),
            "condition_number": float(ident["condition_number"]),
            "smallest_singular_value": float(ident["smallest_singular_value"]),
            "singular_values": ident["singular_values"].tolist(),
            "conditioning_class": ident["conditioning_class"],
            "constraint_class": data_class,
            "rho_at_bound": bool(
                np.isclose(rho_sol[i], rho_low, rtol=0.0, atol=1e-15)
                or (np.isfinite(rho_high) and np.isclose(rho_sol[i], rho_high, rtol=0.0, atol=1e-15))
            ),
            "wU_at_bound": bool(
                np.isclose(wU_sol[i], wU_low, rtol=0.0, atol=1e-9)
                or (np.isfinite(wU_high) and np.isclose(wU_sol[i], wU_high, rtol=0.0, atol=1e-9))
            ),
        }
        if str(residual_mode).strip().lower() == 'observable':
            navigation_ratios = []
            deterministic_ratios = []
            for sphere_number, (sph, sample_i) in enumerate(zip(spheres, t_is), start=1):
                force_diag = compute_observable_force_diagnostics(
                    sph,
                    sample_i,
                    rho_sol[i],
                    wU_sol[i],
                    drag_model=drag_model,
                    include_j2_correction=include_j2_correction,
                )
                row.update({f"{name}_s{sphere_number}": value for name, value in force_diag.items()})
                forward_cda_scale = float(sph.initparms.get('cda_scale_factor', 1.0))
                row[f'forward_cda_scale_factor_s{sphere_number}'] = forward_cda_scale
                row[f'cda_systematic_density_floor_pct_s{sphere_number}'] = (
                    100.0 * abs(forward_cda_scale - 1.0)
                )
                nav_diag = compute_navigation_osse_diagnostics(
                    sph,
                    sample_i,
                    rho_sol[i],
                    wU_sol[i],
                    drag_model=drag_model,
                    include_j2_correction=include_j2_correction,
                )
                row.update({f"{name}_s{sphere_number}": value for name, value in nav_diag.items()})
                navigation_ratios.append(nav_diag['nav_acceleration_to_drag_ratio'])
                deterministic_ratios.append(nav_diag['deterministic_force_to_drag_ratio'])
            navigation_available = bool(np.all(np.isfinite(navigation_ratios)))
            navigation_pass = bool(
                navigation_available
                and np.all(np.asarray(navigation_ratios) <= float(navigation_accel_to_drag_max))
            )
            row['navigation_diagnostics_available'] = navigation_available
            row['navigation_quality_flag'] = navigation_pass
            row['navigation_quality_class'] = (
                'pass' if navigation_pass else ('fail' if navigation_available else 'not_available')
            )
            row['navigation_accel_to_drag_max'] = float(navigation_accel_to_drag_max)
            deterministic_available = bool(np.all(np.isfinite(deterministic_ratios)))
            deterministic_pass = bool(
                deterministic_available
                and np.all(
                    np.asarray(deterministic_ratios)
                    <= float(deterministic_force_to_drag_max)
                )
            )
            row['deterministic_force_diagnostics_available'] = deterministic_available
            row['deterministic_force_quality_flag'] = deterministic_pass
            row['deterministic_force_quality_class'] = (
                'pass' if deterministic_pass
                else ('fail' if deterministic_available else 'not_available')
            )
            row['deterministic_force_to_drag_max'] = float(
                deterministic_force_to_drag_max
            )
        row.update(sep)
        row.update(atmosphere_mismatch)
        _add_scientific_validity_flags(
            row,
            pair_density_relative_max=pair_density_relative_max,
            pair_horizontal_wind_difference_max_m_s=pair_horizontal_wind_difference_max_m_s,
        )
        rows.append(row)

    out = pd.DataFrame(rows)
    if return_optimizer:
        return out, opt
    return out


def diagnostics_df_to_legacy_sphset(diag_df):
    """
    Convert diagnostics DataFrame to legacy sphset array format:
    [alt, rho, wE_s1, wN_s1, wE_s2, wN_s2, wU]
    """
    cols = [
        "alt_km",
        "retrieved_rho",
        "retrieved_wE_s1",
        "retrieved_wN_s1",
        "retrieved_wE_s2",
        "retrieved_wN_s2",
        "retrieved_wU",
    ]
    return diag_df[cols].to_numpy(dtype=float)
