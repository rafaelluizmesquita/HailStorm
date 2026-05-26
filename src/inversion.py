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
from .gravity_buoyancy import gravity_force, buoyancy_force
from .drag import Reynolds, Mach, DragCoeff
from .geodesy import geodetic2geocentricXYZ


def get_full_target_function(spheres, ks, t_is, retrieve_wU=False,
                             use_log10_rho=False, drag_model='all_regime'):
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

    targetfuncs = [get_sphere_target_function(spheres[i], t_is[i], drag_model=drag_model) for i in range(len(spheres))]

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


def get_sphere_target_function(sphObj, t_i, drag_model='all_regime'):
    """Get the ith of N terms of target function

    J = J(rho, wU) = SUM_{i=1}^N (k_i J_i(rho, wU) / J_i(0, wU) ),

    where SUM_{i=1}^N (k_i) = 1.

    Inspired by Equation (7) of Wu et al (2020), for which N = 2, k_1 = k, k_2 = 1-k.

    By minimizing the function J one obtains an estimate of atmospheric mass density
    rho (in kg/m^3) and upward velocity wU (in m/s).

    To make the full target function J, you need to run something like the following:

    J = hailstorm.src.make_target_function(spheres,ks,t_is)

    """

    Jvecfunc = get_sphere_target_vector(sphObj, t_i, drag_model=drag_model)

    J0mag = np.linalg.norm(Jvecfunc(0, 0))

    def Jfunc(rho, wU, J0mag=J0mag):
        return np.linalg.norm(Jvecfunc(rho, wU) / J0mag)

    return Jfunc


def get_sphere_target_vector(sphObj, t_i, drag_model='all_regime'):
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


def get_wind_measurements(sphObj, t_i, rho, wU):
    """
    Get the ith of N terms of winds from the proportionality relation

    Inspired by Wu et al (2020) and Spencer Hetch's notes.

    God willing and the creak don't rise, the function should return
    the horizontal wind measurements with the input of rho and wU!

    """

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


def _get_sphere_sample_terms(sphObj, t_i, rho):
    """
    Compute local A-vector terms used in proportionality relations.

    Scientifically:
    - Au appears in denominators RE=Ae/Au and RN=An/Au.
    - Small |Au| indicates potentially unstable retrieval geometry.
    """
    if sphObj.result is None:
        raise ValueError("Simulation results not yet available! Execute Spheresim.run() first")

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


def _stack_target_vectors(spheres, t_is, rho, wU, drag_model='all_regime'):
    vecs = []
    for i, sph in enumerate(spheres):
        Jvec = get_sphere_target_vector(sph, t_is[i], drag_model=drag_model)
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
    abs_step_rho=1e-10,
    abs_step_wU=1e-4,
    cond_good=1e5,
    cond_bad=1e8,
    smin_good=1e-5,
    smin_bad=1e-8,
    drag_model='all_regime',
):
    """
    Compute local numerical Jacobian and conditioning metrics at retrieval solution.

    Jacobian is built from stacked residual vectors of all spheres at a fixed altitude.
    """
    rho = float(rho)
    wU = float(wU)
    drho = max(abs_step_rho, rel_step * max(np.abs(rho), 1.0)) if drho is None else float(np.abs(drho))
    dwU = max(abs_step_wU, rel_step * max(np.abs(wU), 1.0)) if dwU is None else float(np.abs(dwU))

    f_p = _stack_target_vectors(spheres, t_is, rho + drho, wU, drag_model=drag_model)
    f_m = _stack_target_vectors(spheres, t_is, rho - drho, wU, drag_model=drag_model)
    dfd_rho = (f_p - f_m) / (2.0 * drho)

    f_p = _stack_target_vectors(spheres, t_is, rho, wU + dwU, drag_model=drag_model)
    f_m = _stack_target_vectors(spheres, t_is, rho, wU - dwU, drag_model=drag_model)
    dfd_wU = (f_p - f_m) / (2.0 * dwU)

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


def compute_pair_sample_separation(sph0, t0_i, sph1, t1_i):
    """
    Compute temporal and geometric separation between the two sphere samples.

    Returned metrics (SI):
    - dt_seconds
    - separation_3d_m
    - separation_horizontal_m
    - separation_vertical_m
    """
    r0 = sph0.result.iloc[t0_i]
    r1 = sph1.result.iloc[t1_i]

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
    t0 = _sample_time_seconds(sph0, t0_i)
    t1 = _sample_time_seconds(sph1, t1_i)
    dt = float(np.abs(t1 - t0)) if (np.isfinite(t0) and np.isfinite(t1)) else np.nan

    return {
        "sample_t0_s": t0,
        "sample_t1_s": t1,
        "sample_dt_s": dt,
        "separation_3d_m": sep_3d,
        "separation_horizontal_m": sep_h,
        "separation_vertical_m": sep_v,
    }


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

        terms0 = _get_sphere_sample_terms(spheres[0], t_is[0], rho_sol)
        terms1 = _get_sphere_sample_terms(spheres[1], t_is[1], rho_sol)
        near_sing_0 = is_near_singular_denominator(
            terms0['Au'], terms0['Ae'], terms0['An'], abs_tol=singular_abs_tol, rel_tol=singular_rel_tol
        )
        near_sing_1 = is_near_singular_denominator(
            terms1['Au'], terms1['Ae'], terms1['An'], abs_tol=singular_abs_tol, rel_tol=singular_rel_tol
        )

        ident = compute_local_identifiability(spheres, t_is, rho_sol, wU_sol, drag_model=drag_model)
        sep = compute_pair_sample_separation(spheres[0], t_is[0], spheres[1], t_is[1])

        rho_ret, wE0_1, wN0_1, wU_ret = get_wind_measurements(spheres[0], t_is[0], rho_sol, wU_sol)
        _, wE0_2, wN0_2, _ = get_wind_measurements(spheres[1], t_is[1], rho_sol, wU_sol)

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
            "warm_start_used": bool(warm_start),
            "initial_guess_rho": float(rho_seed),
            "initial_guess_wU": float(wU_seed),
            "multistart_n": int(len(start_points)),
            "rho_at_bound": bool(rho_at_bound),
            "wU_at_bound": bool(wU_at_bound),
        }
        row.update(sep)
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
