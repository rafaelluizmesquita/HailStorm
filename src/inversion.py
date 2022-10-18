import numpy as np
from .gravity_buoyancy import gravity_force,buoyancy_force
from .drag import calculate_dragaccel_vector,Reynolds,Mach,DragCoeff
from .geodesy import geoc2geod,geod2geoc,geodetic2geocentricXYZ,ECEFtoENUMatrix,geodetic2geocentriclat


def get_sphere_target_vector(sphObj,t_i):
    """Get target vector for this (ith) sphere

    J_i = a_tot - a_gravity - a_coriolis - a_buoyancy(rho) - a_drag(rho,wU)

    To make the full target function J, you need to run something like the following:

    J = hailstorm.src.get_full_target_function(spheres,ks,t_is)


    REFERENCE
    ==========
    Wu, Y. et al. (2020) ‘A Simulation Experiment to Retrieve the Atmospheric Density
    and Three-Dimensional Wind Field by Double Falling Spheres’, Atmosphere, 11(12),
    p. 1312. doi: 10.3390/atmos11121312.

    """

    if sphObj.result is None:
        print("Simulation results not yet available! Execute Spheresim.run() first")
        return None

    dfslice = sphObj.result.iloc[t_i]

    accel_totE = dfslice[['accel_dragE','accel_gravityE','accel_buoyancyE','accel_coriolisE']].sum()
    accel_totN = dfslice[['accel_dragN','accel_gravityN','accel_buoyancyN','accel_coriolisN']].sum()
    accel_totU = dfslice[['accel_dragU','accel_gravityU','accel_buoyancyU','accel_coriolisU']].sum()

    # Sphere properties that we use
    V = sphObj.initparms['sphere']['V']  # volume, m^3
    # A = sphObj.initparms['sphere']['A']  # area, m^2
    m = sphObj.initparms['sphere']['mass']  # mass, kg

    vE,vN,vU = dfslice[['velE','velN','velU']]

    # Get r in geocentric coords for calculating buoyancy force
    r,gclat,glon =  sphObj.get_gc_coords()
    r,gclat,glon = r[t_i],gclat[t_i],glon[t_i]

    # Put unit rhat vector in here to get gravity and buoyancy vectors (which only have an r component, to some approximation)
    # resolved into northward and upward components
    g = gravity_force(r,sphObj.initparms['sphere'])/m
    rhatENU = np.array([dfslice['accel_gravityE'],dfslice['accel_gravityN'],dfslice['accel_gravityU']])/g

    # Form vector consisting only of buoyancy and drag forces
    # In the formulation of Wu et al (2020), which includes only four forces
    # (gravity, drag, buoyancy, coriolis),
    #this vector is equivalent to a_tot-a_gravity-a_coriolis
    accel_bd_E = dfslice['accel_buoyancyE']+dfslice['accel_dragE']
    accel_bd_N = dfslice['accel_buoyancyN']+dfslice['accel_dragN']
    accel_bd_U = dfslice['accel_buoyancyU']+dfslice['accel_dragU']
    accel_bd_vec = np.array([accel_bd_E,accel_bd_N,accel_bd_U])

    # Get "b" vector (vector of coefficients for buoyancy force)
    bE = V*dfslice['accel_gravityE']/m
    bN = V*dfslice['accel_gravityN']/m
    bU = V*dfslice['accel_gravityU']/m

    bvec = np.array([bE,bN,bU])

    ##############################
    # Now define Ae, An, Au as functions of rho
    def Ae(rho,dfslice=dfslice,r=r,sphere=sphObj.initparms['sphere'],rhatENU=rhatENU):
        # dfslice = kw['dfslice']
        # r = kw['r']
        # sphere = kw['sphere']
        accel_bd_E_num = dfslice['accel_buoyancyE']+dfslice['accel_dragE']
        return accel_bd_E_num - buoyancy_force(r,rho,sphere)*rhatENU[0]  # Subtract only eastward component of buoyancy

    def An(rho,dfslice=dfslice,r=r,sphere=sphObj.initparms['sphere'],rhatENU=rhatENU):
        accel_bd_N_num = dfslice['accel_buoyancyN']+dfslice['accel_dragN']
        return accel_bd_N_num - buoyancy_force(r,rho,sphere)*rhatENU[1]  # Subtract only northward component of buoyancy

    def Au(rho,dfslice=dfslice,r=r,sphere=sphObj.initparms['sphere'],rhatENU=rhatENU):
        accel_bd_U_num = dfslice['accel_buoyancyU']+dfslice['accel_dragU']
        return accel_bd_U_num - buoyancy_force(r,rho,sphere)*rhatENU[2]  # Subtract only upward component of buoyancy

    ##############################
    # Define R functions, which are functions for getting relative velocity
    # For example, the relative eastward velocity (vE-wE) = RE * (vU-wU)
    def RE(rho,dfslice=dfslice,r=r,sphere=sphObj.initparms['sphere'],rhatENU=rhatENU):
        Aeval = Ae(rho,
                  dfslice=dfslice,r=r,
                  sphere=sphere,
                  rhatENU=rhatENU)
        Auval = Au(rho,
                   dfslice=dfslice,r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)

        return  Aeval / Auval
                  
    def RN(rho,dfslice=dfslice,r=r,sphere=sphObj.initparms['sphere'],rhatENU=rhatENU):
        Anval = An(rho,
                  dfslice=dfslice,r=r,
                  sphere=sphere,
                  rhatENU=rhatENU)
        Auval = Au(rho,
                   dfslice=dfslice,r=r,
                   sphere=sphere,
                   rhatENU=rhatENU)

        return  Anval / Auval


    def velrel(rho,wU,dfslice=dfslice,r=r,sphere=sphObj.initparms['sphere'],rhatENU=rhatENU):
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

        vrE = REval*(vU-wU)
        vrN = RNval*(vU-wU)
        vrU = vU-wU

        return np.array([vrE,vrN,vrU])

    def vrmag(rho,wU,dfslice=dfslice,r=r,sphere=sphObj.initparms['sphere'],rhatENU=rhatENU):

        return np.sqrt(np.sum(velrel(rho,wU,dfslice=dfslice,r=r,sphere=sphere,rhatENU=rhatENU)**2))

    def dragaccelcoeff(rho,wU,dfslice=dfslice,r=r,sphere=sphObj.initparms['sphere'],rhatENU=rhatENU):

        speedrel = vrmag(rho,wU,dfslice=dfslice,r=r,sphere=sphere,rhatENU=rhatENU)

        ReyN = Reynolds(rho,speedrel,sphere['d'],dfslice['T_atmos'])
        Ma = Mach(speedrel,dfslice['T_atmos'])

        Cd = DragCoeff(ReyN,Ma,
                       T=dfslice['T_atmos'],
                       TW=dfslice['T_sphere'])

    
        return sphere['A'] * Cd * speedrel / 2 / sphere['mass']


    def Jvecfunc(rho,wU,dfslice=dfslice,r=r,sphere=sphObj.initparms['sphere'],rhatENU=rhatENU,
                 bvec=bvec,accel_bd_vec=accel_bd_vec):

        # breakpoint()
        l = dragaccelcoeff(rho,wU,dfslice=dfslice,r=r,sphere=sphere,rhatENU=rhatENU)

        vrel = velrel(rho,wU,dfslice=dfslice,r=r,sphere=sphere,rhatENU=rhatENU)

        J = accel_bd_vec+rho*bvec+rho*l*vrel

        return J

    return Jvecfunc


def get_sphere_target_function(sphObj,t_i):
    """Get ith of N components of target function

    J = J(rho, wU) = SUM_{i=1}^N (k_i J_i(rho, wU) / J_i(0, wU) ),

    where SUM_{i=1}^N (k_i) = 1.

    Inspired by Equation (7) of Wu et al (2020), for which N = 2, k_1 = k, k_2 = 1-k.

    By minimizing the function J one obtains an estimate of atmospheric mass density
    rho (in kg/m^3) and upward velocity wU (in m/s).

    To make the full target function J, you need to run something like the following:

    J = hailstorm.src.make_target_function(spheres,ks,t_is)


    REFERENCE
    ==========
    Wu, Y. et al. (2020) ‘A Simulation Experiment to Retrieve the Atmospheric Density
    and Three-Dimensional Wind Field by Double Falling Spheres’, Atmosphere, 11(12),
    p. 1312. doi: 10.3390/atmos11121312.

    """

    Jvecfunc = get_sphere_target_vector(sphObj,t_i)

    J0mag = np.linalg.norm(Jvecfunc(0,0))

    def targfunc(rho,wU,J0mag=J0mag):
        return np.linalg.norm(Jvecfunc(rho,wU)/J0mag)

    return targfunc


def get_full_target_function(spheres,ks,t_is):

    assert len(spheres) == len(ks) == len(t_is),"Must have equal numbers of spheres, weights, timestamps!"
    assert np.isclose(1.,np.sum(ks)),"Sum of k values must be 1!"

    targfuncs = [get_sphere_target_function(spheres[i],t_is[i]) for i in range(len(spheres))]

    def targfunc(rho,wU,targfuncs=targfuncs,ks=ks):
        N = len(targfuncs)
        summen = 0.
        for i in range(N):
            # sphere = spheres[i]
            k = ks[i]
            t_i = t_is[i]
            # summen += k * sphere.get_target_function(t_i)(rho,wU)
            summen += k* targfuncs[i](rho,wU)
            
        return summen

    return targfunc

