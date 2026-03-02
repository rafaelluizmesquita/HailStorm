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
from .gravity_buoyancy import gravity_force, buoyancy_force
from .drag import Reynolds, Mach, DragCoeff


def get_full_target_function(spheres, ks, t_is, retrieve_wU=False,
                             use_log10_rho=False, Cd_uncertainty=False):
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

    targetfuncs = [get_sphere_target_function(spheres[i], t_is[i], Cd_uncertainty) for i in range(len(spheres))]

    if retrieve_wU:
        if use_log10_rho:
            def targetfunc(log10rhowU, targetfuncs=targetfuncs, ks=ks, Cd_uncertainty=Cd_uncertainty):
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
                    summen += k * targetfuncs[i](10 ** log10rho, wU, Cd_uncertainty)

                return summen
        else:
            def targetfunc(rhowU, targetfuncs=targetfuncs, ks=ks, Cd_uncertainty=Cd_uncertainty):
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
                    summen += k * targetfuncs[i](rho, wU, Cd_uncertainty)

                return summen
    else:
        if use_log10_rho:
            def targetfunc(log10rho, wU, targetfuncs=targetfuncs, ks=ks, Cd_uncertainty=Cd_uncertainty):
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
                    summen += k * targetfuncs[i](10 ** log10rho, wU, Cd_uncertainty)

                return summen
        else:
            def targetfunc(rho, wU, targetfuncs=targetfuncs, ks=ks, Cd_uncertainty=Cd_uncertainty):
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
                    summen += k * targetfuncs[i](rho, wU, Cd_uncertainty)

                return summen

    return targetfunc


def get_sphere_target_function(sphObj, t_i, Cd_uncertainty=False):
    """Get the ith of N terms of target function

    J = J(rho, wU) = SUM_{i=1}^N (k_i J_i(rho, wU) / J_i(0, wU) ),

    where SUM_{i=1}^N (k_i) = 1.

    Inspired by Equation (7) of Wu et al (2020), for which N = 2, k_1 = k, k_2 = 1-k.

    By minimizing the function J one obtains an estimate of atmospheric mass density
    rho (in kg/m^3) and upward velocity wU (in m/s).

    To make the full target function J, you need to run something like the following:

    J = hailstorm.src.make_target_function(spheres,ks,t_is)

    """

    Jvecfunc = get_sphere_target_vector(sphObj, t_i, Cd_uncertainty=Cd_uncertainty)

    J0mag = np.linalg.norm(Jvecfunc(0, 0))

    def Jfunc(rho, wU, J0mag=J0mag, Cd_uncertainty=False):
        return np.linalg.norm(Jvecfunc(rho, wU, Cd_uncertainty=Cd_uncertainty) / J0mag)

    return Jfunc


def get_sphere_target_vector(sphObj, t_i, Cd_uncertainty=False):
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
                       rhatENU=rhatENU, Cd_uncertainty=False):

        speedrel = vrmag(rho, wU, dfslice=dfslice, r=r, sphere=sphere, rhatENU=rhatENU)

        ReyN = Reynolds(rho, speedrel, sphere['d'], dfslice['T_atmos'])
        Ma = Mach(speedrel, dfslice['T_atmos'])

        Cd = DragCoeff(ReyN, Ma,
                       T=dfslice['T_atmos'],
                       TW=dfslice['T_sphere'])
        if Cd_uncertainty:
            nCd = np.size(Cd)
            randomCd = np.random.uniform(0.5, 1.5, nCd)
            print('Random uncertainty on Cd active...')
            Cd = Cd * randomCd
        return sphere['A'] * Cd * speedrel / 2 / sphere['mass']

    def Jvecfunc(rho, wU, dfslice=dfslice, r=r, sphere=sphObj.initparms['sphere'], rhatENU=rhatENU,
                 bvec=bvec, accel_bd_vec=accel_bd_vec, Cd_uncertainty=False):

        # breakpoint()
        l = dragaccelcoeff(rho, wU, dfslice=dfslice, r=r, sphere=sphere, rhatENU=rhatENU, Cd_uncertainty=Cd_uncertainty)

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


def get_wind_measurements(sphObj, t_i, rho, wU, Cd_uncertainty = False):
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
