import numpy as np
from datetime import datetime,timedelta
import pandas as pd

from gravity_buoyancy import gravity_and_buoyancy_force
from drag import calculate_dragaccel_vector
from atmosphere import atmos_model_rho_and_T,get_neutral_wind
from eqs_of_motion import frdotdot, ftdotdot, fpdotdot, frdot, ftdot, fpdot
from geodesy import geoc2geod,geod2geoc

from constants import RE,Omega  # Earth radius, rate of Earth's rotation
RE_m = RE*1000


class Spheresim(object):

    def __init__(self,alt_km0,gdlat0,glon0,
                vel_enu0,
                datetime0,
                timestep=0.5,
                tstart=0,
                tend=1000,
                spheremass=0.28,  #
                sphereradius=0.6,
                get_debug_vars=True,
                HWMparams=None,
                sunlightparams=None):
        """
        alt_km0       : Initial (geodetic) altitude [km]
        gdlat0        : Initial (geodetic) lat      [deg]
        glon0         : Initial lon (for longitude, geodlon == geoclon)
        vel_enu0      : Initial velocity in geodetic ENU coordinates [m/s]

        datetime0     : datetime obj (needed for external model calculations, e.g., MSIS, HWM)
        timestep      : Simulation timestep         [s]
        spheremass    : Sphere mass                 [kg]
        sphereradius  : Sphere radius               [m]

        """

        # gdlat, height, X, Z = geoc2geod(theta, r, B_th, B_r)

        assert alt_km0>0,"Initial altitude must be greater than zero!"
        assert len(vel_enu0)==3,"ENU velocity vector (in m/s) must have three elements!"

        sphere = dict(M=spheremass,
                      radius=sphereradius)
        sphere['V'] = 4/3*np.pi*sphere['radius']**3 # m^3
        sphere['A'] = np.pi*sphere['radius']**2 # m^2
        sphere['d'] = sphere['radius']*2

        h = timestep            # shorthand
        nsteps = int((tend-tstart)//h)+1

        self.initparms = dict(alt_km=alt_km0,
                              gdlat=gdlat0,
                              glon=glon0,
                              vel_enu=vel_enu0,
                              date=datetime0,
                              tstep=h,
                              tstart=tstart,
                              tend=tend,
                              nsteps=nsteps,
                              sphere=sphere,
                              HWMparams=HWMparams,
                              sunlightparams=sunlightparams,
                              get_debug_vars=get_debug_vars)

    def solve(self):

        parm = self.initparms
        N = parm['nsteps']
        h = parm['tstep']

        theta0, r0, vtheta0, vr0 = geod2geoc(parm['gdlat'], parm['alt_km'],
                                             parm['vel_enu'][1], -parm['vel_enu'][2])

        r0,t0,p0 = r0*1000,np.deg2rad(theta0),np.deg2rad(parm['glon'])
        # vr0,vt0,vp0 = parm['vel_enu'][2],-parm['vel_enu'][1],parm['vel_enu'][0]
        vr0,vt0,vp0 = vr0,vtheta0,parm['vel_enu'][0]

        DeltaTs = np.arange(parm['tstart'],parm['tend']+h,h)
        htd = timedelta(seconds=h)      # "h timedelta"
        htd2 = timedelta(seconds=h/2)      # "h timedelta half"

        datetimes = [parm['date']+htd*i for i in range(N)]

        # Make empty arrays to hold model output
        rarr,tarr,parr = np.zeros(N),np.zeros(N),np.zeros(N)
        rdotarr,tdotarr,pdotarr = np.zeros(N),np.zeros(N),np.zeros(N)
        rvelarr,tvelarr,pvelarr = np.zeros(N),np.zeros(N),np.zeros(N)

        if parm['get_debug_vars']:
            altarr = np.zeros(N)
            rhoarr = np.zeros(N)
            ######################## ADD WINDS HERE!
            T_atmosarr = np.zeros(N)
            T_spherearr = np.zeros(N)
            gravandbuoyarr = np.zeros(N)
            dragrarr = np.zeros(N)
            dragtarr = np.zeros(N)
            dragparr = np.zeros(N)

        # Load in initial values
        rarr[0] = r0
        tarr[0] = t0
        parr[0] = p0

        rdotarr[0] = vr0
        tdotarr[0] = vt0/r0
        pdotarr[0] = vp0/r0/np.sin(t0)

        kveccoeffs = np.array([1,2,2,1])

        ##################################################
        # MAIN LOOP
        i = 0
        while i < (N-1):

            if (i % 10) == 0:
                print(f"i = {i}, t = {i*h}")

            T = datetimes[i]
            dtsec = DeltaTs[i]
            r,t,p = rarr[i],tarr[i],parr[i]
            rdot,tdot,pdot = rdotarr[i],tdotarr[i],pdotarr[i]

            ####################
            # k1 vector
            rtpargs1 = (T,r,t,p,rdot,tdot,pdot)

            output1 = calculate_forces(*rtpargs1,parm['sphere'],
                                 return_debug=parm['get_debug_vars'],
                                 HWMparams=parm['HWMparams'],
                                 sunlightparams=parm['sunlightparams'])
            a_gravandbuoyancy_r1,a_drag_vec1 = output1[0:2]
            a_drag_r1,a_drag_t1,a_drag_p1 = a_drag_vec1

            if parm['get_debug_vars']:
                rhoarr[i],T_atmosarr[i],T_spherearr[i] = output1[2:5]
                gravandbuoyarr[i] = a_gravandbuoyancy_r1
                dragrarr[i],dragtarr[i],dragparr[i] = a_drag_r1,a_drag_t1,a_drag_p1

            k1vec = np.array([frdot(*rtpargs1),
                              ftdot(*rtpargs1),
                              fpdot(*rtpargs1),
                              frdotdot(*rtpargs1,a_drag_r1,a_gravandbuoyancy_r1,Omega=Omega),
                              ftdotdot(*rtpargs1,a_drag_t1,Omega=Omega),
                              fpdotdot(*rtpargs1,a_drag_p1,Omega=Omega)])

            ####################
            # k2 vector
            rtpargs2 = (T+htd2,
                        r+h*k1vec[0]/2,t+h*k1vec[1]/2,p+h*k1vec[2]/2,
                        rdot+h*k1vec[3]/2,tdot+h*k1vec[4]/2,pdot+h*k1vec[5]/2)

            output2 = calculate_forces(*rtpargs2,parm['sphere'],
                                 return_debug=False,
                                 HWMparams=parm['HWMparams'],
                                 sunlightparams=parm['sunlightparams'])
            a_gravandbuoyancy_r2,a_drag_vec2 = output2[0:2]
            a_drag_r2,a_drag_t2,a_drag_p2 = a_drag_vec2

            k2vec = np.array([frdot(*rtpargs2),
                              ftdot(*rtpargs2),
                              fpdot(*rtpargs2),
                              frdotdot(*rtpargs2,a_drag_r2,a_gravandbuoyancy_r2,Omega=Omega),
                              ftdotdot(*rtpargs2,a_drag_t2,Omega=Omega),
                              fpdotdot(*rtpargs2,a_drag_p2,Omega=Omega)])

            ####################
            # k3 vector
            rtpargs3 = (T+htd2,
                        r+h*k2vec[0]/2,t+h*k2vec[1]/2,p+h*k2vec[2]/2,
                        rdot+h*k2vec[3]/2,tdot+h*k2vec[4]/2,pdot+h*k2vec[5]/2)

            output3 = calculate_forces(*rtpargs3,parm['sphere'],
                                 return_debug=False,
                                 HWMparams=parm['HWMparams'],
                                 sunlightparams=parm['sunlightparams'])
            a_gravandbuoyancy_r3,a_drag_vec3 = output3[0:2]
            a_drag_r3,a_drag_t3,a_drag_p3 = a_drag_vec3

            k3vec = np.array([frdot(*rtpargs3),
                              ftdot(*rtpargs3),
                              fpdot(*rtpargs3),
                              frdotdot(*rtpargs3,a_drag_r3,a_gravandbuoyancy_r3,Omega=Omega),
                              ftdotdot(*rtpargs3,a_drag_t3,Omega=Omega),
                              fpdotdot(*rtpargs3,a_drag_p3,Omega=Omega)])

            ####################
            # k4 vector
            rtpargs4 = (T+htd,
                        r+h*k3vec[0],t+h*k3vec[1],p+h*k3vec[2],
                        rdot+h*k3vec[3],tdot+h*k3vec[4],pdot+h*k3vec[5])

            output4 = calculate_forces(*rtpargs4,parm['sphere'],
                                 return_debug=False,
                                 HWMparams=parm['HWMparams'],
                                 sunlightparams=parm['sunlightparams'])
            a_gravandbuoyancy_r4,a_drag_vec4 = output4[0:2]
            a_drag_r4,a_drag_t4,a_drag_p4 = a_drag_vec4

            k4vec = np.array([frdot(*rtpargs4),
                              ftdot(*rtpargs4),
                              fpdot(*rtpargs4),
                              frdotdot(*rtpargs4,a_drag_r4,a_gravandbuoyancy_r4,Omega=Omega),
                              ftdotdot(*rtpargs4,a_drag_t4,Omega=Omega),
                              fpdotdot(*rtpargs4,a_drag_p4,Omega=Omega)])


            ####################
            # Assemble 'em
            y = np.array([r,t,p,rdot,tdot,pdot])
            kvecs = np.vstack([k1vec,k2vec,k3vec,k4vec])
            rarr[i+1],tarr[i+1],parr[i+1],rdotarr[i+1],tdotarr[i+1],pdotarr[i+1] = y+np.sum(kvecs.T*kveccoeffs,axis=1)/6

            if rarr[i+1] <= RE_m:
                print(f"Crashed into earth after {dtsec:10.2f} seconds!")
                break

            i+= 1

        tstop = DeltaTs[i]

        # Calc gravity and such, if requested, for last timestep
        if parm['get_debug_vars']:
            rtpargsl = (datetimes[i],rarr[i],tarr[i],parr[i],rdotarr[i],tdotarr[i],pdotarr[i])

            outputl = calculate_forces(*rtpargsl,parm['sphere'],
                                 return_debug=parm['get_debug_vars'],
                                 HWMparams=parm['HWMparams'],
                                 sunlightparams=parm['sunlightparams'])
            a_gravandbuoyancy_rl,a_drag_vecl = outputl[0:2]
            a_drag_rl,a_drag_tl,a_drag_pl = a_drag_vecl

            rhoarr[i],T_atmosarr[i],T_spherearr[i] = outputl[2:5]
            gravandbuoyarr[i] = a_gravandbuoyancy_rl
            dragrarr[i],dragtarr[i],dragparr[i] = a_drag_rl,a_drag_tl,a_drag_pl

        # Calculate latitude longitude
        gclat,gclon = 90-np.rad2deg(tarr),np.rad2deg(parr)

        # Velocities in theta and phi direction
        tvel = rarr*tdotarr
        pvel = rarr*np.sin(tarr)*pdotarr

        # Convert geocentric to geodetic
        gdlat, h_km, velgd_N, velgd_D = geoc2geod(np.rad2deg(tarr), rarr/1000, tvel, rdotarr)
        _, _, draggd_N, draggd_D = geoc2geod(np.rad2deg(tarr), rarr/1000, dragtarr, dragrarr)
        _, _, gravbuoy_N, gravbuoy_D = geoc2geod(np.rad2deg(tarr), rarr/1000, rarr*0, gravandbuoyarr)

        # velgc_E = pvel
        # velgc_N = -tvel
        # velgc_U = rdotarr

        # Store results
        ifin = slice(None,i+1)
        result = dict(h_km=h_km[ifin],
                      gdlat=gdlat[ifin],
                      glon=gclon[ifin],
                      velE=pvel[ifin],
                      velN=velgd_N[ifin],
                      velU=-velgd_D[ifin])

        if parm['get_debug_vars']:
            result['rho'] = rhoarr[ifin]
            result['T_atmos'] = T_atmosarr[ifin]
            result['T_sphere'] = T_spherearr[ifin]
            result['accel_dragE'] = dragparr[ifin]
            result['accel_dragN'] = draggd_N[ifin]
            result['accel_dragU'] = -draggd_D[ifin]
            result['accel_gravandbuoyE'] = 0
            result['accel_gravandbuoyN'] = gravbuoy_N[ifin]
            result['accel_gravandbuoyU'] = -gravbuoy_D[ifin]
            # result['Uwind'] = Uwind[ifin]
            # result['Vwind'] = Vwind[ifin]
            # result['Wwind'] = Wwind[ifin]


        # Calculated distance and average speed
        x = rarr[ifin]*np.sin(tarr[ifin])*np.cos(parr[ifin])
        y = rarr[ifin]*np.sin(tarr[ifin])*np.sin(parr[ifin])
        z = rarr[ifin]*np.cos(tarr[ifin])
        kmtraveled = np.sum(np.sqrt(np.diff(x)**2+np.diff(y)**2+np.diff(z)**2))/1000
        avgspeed = kmtraveled/tstop

        print(f"Flight time      : {tstop:10.2f} s")
        print(f"Distance traveled: {kmtraveled:10.2f} km")
        print(f"Average speed    : {avgspeed:10.2f} km/s")

        self.result = pd.DataFrame(result,index=DeltaTs[ifin])


    def get_geod_velocity_vec(self):

        return np.vstack([self.result['velE'].values,
                          self.result['velN'].values,
                          self.result['velU'].values]).T


    def get_geod_dragaccel_vec(self):

        return np.vstack([self.result['accel_dragE'].values,
                          self.result['accel_dragN'].values,
                          self.result['accel_dragU'].values]).T


def calculate_sphere_temperature(T,r,t,p,rdot,tdot,pdot,v_neutr,rho_atmos,T_atmos,
                                 sunlightparams=None):

    # Implement effect of sunlight, ambient temperature, Newton cooling?? and stuff??
    #RM1: Investigate the effects of different colors/reflectiveness in the above scenarios.
    #RM2: The assumption below is often used.
    T_sphere = T_atmos

    return T_sphere


def calculate_forces(T,r,t,p,rdot,tdot,pdot,sphere,
               return_debug=False,
               HWMparams=None,
               sunlightparams=None):
    """
    HWMparams anticipates that someday we implement something like the Horizontal Wind Model
    sunlightparams anticipates that we implement the effects of sunlight on sphere temperature

    """

    # Height and geocentric lat/lon
    h_km = (r-RE_m)/1000
    gclat,gclon = 90-np.rad2deg(t),np.rad2deg(p)

    # Get atmospheric mass density and temperature
    rho_atmos,T_atmos = atmos_model_rho_and_T(T,h_km,gclat,gclon)

    # rho_atmos = 0.

    ####################
    # Gravity and buoyancy force
    a_gravandbuoyancy_r = gravity_and_buoyancy_force(h_km,rho_atmos,sphere)/sphere['M']

    ####################
    # Drag force

    # Get neutral wind

    gdlat,gdalt1,Xvec,Zvec = geoc2geod(gclat, r, 1,1) #All we need is the coordinate transformation,
    #                                                #so I'm setting it as B_t and B_r to (1,1)
    gdlon = gclon
    gdalt = h_km
    v_neutr = get_neutral_wind(T,r,gdlat,gdlon,gdalt,HWMparams=HWMparams)

    T_sphere = calculate_sphere_temperature(T,r,t,p,rdot,tdot,pdot,v_neutr,rho_atmos,T_atmos,
                                      sunlightparams=sunlightparams)

    a_drag_vec = calculate_dragaccel_vector(T,r,t,p,rdot,tdot,pdot,rho_atmos,T_atmos,T_sphere,v_neutr,sphere)

    if return_debug:
        return a_gravandbuoyancy_r,a_drag_vec,\
           rho_atmos,T_atmos,T_sphere,v_neutr
    else:
        return a_gravandbuoyancy_r,a_drag_vec
