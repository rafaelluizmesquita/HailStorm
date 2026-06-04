import numpy as np
from datetime import datetime,timedelta

try:
    from src.gravity_buoyancy import gravity_and_buoyancy_force
    from src.drag import calculate_dragaccel_vector
    from src.atmosphere import atmos_model_rho_and_T
    from src.sphere import calculate_sphere_temperature
    from src.constants import RE,Omega
except Exception:
    try:
        from hailstorm.src.gravity_buoyancy import gravity_and_buoyancy_force
        from hailstorm.src.drag import calculate_dragaccel_vector
        from hailstorm.src.atmosphere import atmos_model_rho_and_T
        from hailstorm.src.sphere import calculate_sphere_temperature
        from hailstorm.src.constants import RE,Omega
    except Exception:
        from HailStorm.src.gravity_buoyancy import gravity_and_buoyancy_force
        from HailStorm.src.drag import calculate_dragaccel_vector
        from HailStorm.src.atmosphere import atmos_model_rho_and_T
        from HailStorm.src.sphere import calculate_sphere_temperature
        from HailStorm.src.constants import RE,Omega
RE_m = RE*1000

# Omega = 0.
Omega = Omega

##TO DO:
# Consider rotating rocket position, velocity to geocentric coords?

##################################################
# Model initial conditions


datetime0 = datetime(2000,1,1,12,0,0)

# Length of simulation
t_start = 0
t_end = 60

# time step
h = 0.5                         # NOTE: time step in s!

# Initial position and velocity
r0,t0,p0 = (RE+100)*1000,np.pi/2,0,  # 100 km above earth, at Equator, 0° lon
vr0,vt0,vp0 = 0,-1000,0         # m/s
# vr0,vt0,vp0 = 0.,0.,0.         # m/s


# Sphere properties
sphere = dict(M = 1, # kg
              radius = .1)#m
sphere['mass'] = sphere['M']
sphere['V'] = 4/3*np.pi*sphere['radius']**3 # m^3
sphere['A'] = np.pi*sphere['radius']**2 # m^2
sphere['d'] = sphere['radius']*2

get_debug_vars = True


# USE_MSIS_IRI = True

HWMparams = None # Parameters for HWM model (if we ever implement it)
sunlightparams = None # Parameters for sunlight (for modeling how sunlight affects the sphere's temperature)

# if USE_MSIS_IRI:
    # try:
    #     import msis2
    #     # import iri2016
    # except:
    #     # print("Couldn't import msis2, iri2016 modules! Using dumb atmospheric models ...")
    #     print("Couldn't import msis2 module! Using dumb atmospheric model ...")

    # Use code like the following if you decide to use MSIS/IRI

    # Example msis2 usage
    # import numpy as np
    # import msis2
    # from datetime import datetime
    # datetime0 = datetime(2000,1,1,12,0,0)
    # glat,glon,z_km = 60.,80.,100.

    # altkmrange = (80,1001,5)
    # z_km = np.arange(*altkmrange)

    # msisout = msis2.run(datetime0,z_km,glat,glon) #geodetic latitude, longitude [deg]
    # # msisout['Total']  # 'Total' is 'Total mass density (g/cm3)' from msis_gtd8d.F90)
    # rho_atmos = msisout['Total'].values.flatten()[0] / 1000 * 1e6  # Total mass density in kg/m^3
    # T_atmos = msisout['Tn'].values.flatten()[0]

    # iritmp = iri2016.IRI(datetime0,z_km,glat,glon)
    # iritmp['ni'] = iritmp[iri_iondensities].to_array().sum('variable')  # Sum over all ion types to get ion density

##################################################
# Equations of motion

# In terms of Wikipedia article variables (https://en.wikipedia.org/wiki/Runge%E2%80%93Kutta_methods)
# yvector has to be [r,t,p,rdot,tdot,pdot]
# then dy/dT = f, with
# dy/dt vector is [rdot, tdot, pdot, rdotdot, tdotdot, pdotdot]
# f is [frdot,ftdot,fpdot,frdotdot,ftdotdot,fpdotdot]

def frdotdot(T,r,t,p,
             rdot,tdot,pdot,
             a_drag_r,a_gravandbuoyancy_r):

    rdotdot = a_drag_r + a_gravandbuoyancy_r + r * (tdot**2 + np.sin(t)**2 * (pdot+Omega)**2)

    return rdotdot

def ftdotdot(T,r,t,p,
             rdot,tdot,pdot,
             a_drag_t):

    tdotdot = a_drag_t/r -2*rdot*tdot/r + np.sin(t)*np.cos(t) * (pdot + Omega)**2

    return tdotdot


def fpdotdot(T,r,t,p,
             rdot,tdot,pdot,
             a_drag_p):

    pdotdot = a_drag_p/r/np.sin(t) -2 * (pdot+Omega) * (rdot/r + tdot/np.tan(t))

    return pdotdot


def frdot(T,r,t,p,
          rdot,tdot,pdot):
    return rdot

def ftdot(T,r,t,p,
          rdot,tdot,pdot):
    return tdot

def fpdot(T,r,t,p,
          rdot,tdot,pdot):
    return pdot

# Velocities in theta and phi direction
tvel = lambda r,t,p,rdot,tdot,pdot: r*tdot
pvel = lambda r,t,p,rdot,tdot,pdot: r*np.sin(t)*pdot

# Get n timesteps, list of datetimes
nsteps = int((t_end-t_start)//h)+2
DeltaTs = np.arange(t_start,t_end+h,h)
htd = timedelta(seconds=h)      # "h timedelta"
htd2 = timedelta(seconds=h/2)      # "h timedelta half"

datetimes = [datetime0+htd*i for i in range(nsteps)]

# Make empty arrays to hold model output
rarr,tarr,parr = np.zeros(nsteps),np.zeros(nsteps),np.zeros(nsteps)
rdotarr,tdotarr,pdotarr = np.zeros(nsteps),np.zeros(nsteps),np.zeros(nsteps)
rvelarr,tvelarr,pvelarr = np.zeros(nsteps),np.zeros(nsteps),np.zeros(nsteps)

if get_debug_vars:
    altarr = np.zeros(nsteps)
    rhoarr = np.zeros(nsteps)
    T_atmosarr = np.zeros(nsteps)
    T_spherearr = np.zeros(nsteps)
    gravandbuoyarr = np.zeros(nsteps)
    dragrarr = np.zeros(nsteps)
    dragtarr = np.zeros(nsteps)
    dragparr = np.zeros(nsteps)

# Load in initial values
rarr[0] = r0
tarr[0] = t0
parr[0] = p0

rdotarr[0] = vr0
tdotarr[0] = vt0/r0
pdotarr[0] = vp0/r0/np.sin(t0)

def get_neutral_wind(T,r,gclat,gclon,HWMparams=None):

    # Constant (zero) neutral wind for now
    v_neutr = np.array([0,0,0]).reshape((1,3))

    return v_neutr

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
    a_gravandbuoyancy_r = gravity_and_buoyancy_force(r,rho_atmos,sphere)/sphere['mass']

    ####################
    # Drag force

    # Get neutral wind
    v_neutr = get_neutral_wind(T,r,gclat,gclon,HWMparams=HWMparams)

    T_sphere = calculate_sphere_temperature(T,r,t,p,rdot,tdot,pdot,v_neutr,rho_atmos,T_atmos,
                                      sunlightparams=sunlightparams)

    a_drag_vec = calculate_dragaccel_vector(T,r,t,p,rdot,tdot,pdot,rho_atmos,T_atmos,T_sphere,v_neutr,sphere)

    if return_debug:
        return a_gravandbuoyancy_r,a_drag_vec,\
           rho_atmos,T_atmos,T_sphere,v_neutr
    else:
        return a_gravandbuoyancy_r,a_drag_vec


kveccoeffs = np.array([1,2,2,1])

# Example of how summing should work
# import numpy as np
# k1vec = np.array([1,2,3,4,5,6])*1
# k2vec = np.array([1,2,3,4,5,6])*2
# k3vec = np.array([1,2,3,4,5,6])*3
# k4vec = np.array([1,2,3,4,5,6])*4
# kvecs = np.vstack([k1vec,k2vec,k3vec,k4vec])
# kveccoeffs = np.array([1,2,2,1])
# r,t,p,rdot,tdot,pdot = 10,20,30,40,50,60
# y = np.array([r,t,p,rdot,tdot,pdot])
# yp1 = y+np.sum(kvecs.T*kveccoeffs,axis=1)/6

##################################################
# MAIN LOOP
i = 0
while i < (nsteps-1):

    if (i % 10) == 0:
        print(f"i = {i}")

    T = datetimes[i]
    dtsec = DeltaTs[i]
    r,t,p = rarr[i],tarr[i],parr[i]
    rdot,tdot,pdot = rdotarr[i],tdotarr[i],pdotarr[i]

    ####################
    # k1 vector
    rtpargs1 = (T,r,t,p,rdot,tdot,pdot)

    output1 = calculate_forces(*rtpargs1,sphere,
                         return_debug=get_debug_vars,
                         HWMparams=HWMparams,
                         sunlightparams=sunlightparams)
    a_gravandbuoyancy_r1,a_drag_vec1 = output1[0:2]
    a_drag_r1,a_drag_t1,a_drag_p1 = a_drag_vec1

    if get_debug_vars:
        rhoarr[i],T_atmosarr[i],T_spherearr[i] = output1[2:5]
        gravandbuoyarr[i] = a_gravandbuoyancy_r1
        dragrarr[i],dragtarr[i],dragparr[i] = a_drag_r1,a_drag_t1,a_drag_p1

    k1vec = np.array([frdot(*rtpargs1),
                      ftdot(*rtpargs1),
                      fpdot(*rtpargs1),
                      frdotdot(*rtpargs1,a_drag_r1,a_gravandbuoyancy_r1),
                      ftdotdot(*rtpargs1,a_drag_t1),
                      fpdotdot(*rtpargs1,a_drag_p1)])

    ####################
    # k2 vector
    rtpargs2 = (T+htd2,
                r+h*k1vec[0]/2,t+h*k1vec[1]/2,p+h*k1vec[2]/2,
                rdot+h*k1vec[3]/2,tdot+h*k1vec[4]/2,pdot+h*k1vec[5]/2)

    output2 = calculate_forces(*rtpargs2,sphere,
                         return_debug=False,
                         HWMparams=HWMparams,
                         sunlightparams=sunlightparams)
    a_gravandbuoyancy_r2,a_drag_vec2 = output2[0:2]
    a_drag_r2,a_drag_t2,a_drag_p2 = a_drag_vec2

    k2vec = np.array([frdot(*rtpargs2),
                      ftdot(*rtpargs2),
                      fpdot(*rtpargs2),
                      frdotdot(*rtpargs2,a_drag_r2,a_gravandbuoyancy_r2),
                      ftdotdot(*rtpargs2,a_drag_t2),
                      fpdotdot(*rtpargs2,a_drag_p2)])

    ####################
    # k3 vector
    rtpargs3 = (T+htd2,
                r+h*k2vec[0]/2,t+h*k2vec[1]/2,p+h*k2vec[2]/2,
                rdot+h*k2vec[3]/2,tdot+h*k2vec[4]/2,pdot+h*k2vec[5]/2)

    output3 = calculate_forces(*rtpargs3,sphere,
                         return_debug=False,
                         HWMparams=HWMparams,
                         sunlightparams=sunlightparams)
    a_gravandbuoyancy_r3,a_drag_vec3 = output3[0:2]
    a_drag_r3,a_drag_t3,a_drag_p3 = a_drag_vec3

    k3vec = np.array([frdot(*rtpargs3),
                      ftdot(*rtpargs3),
                      fpdot(*rtpargs3),
                      frdotdot(*rtpargs3,a_drag_r3,a_gravandbuoyancy_r3),
                      ftdotdot(*rtpargs3,a_drag_t3),
                      fpdotdot(*rtpargs3,a_drag_p3)])

    ####################
    # k4 vector
    rtpargs4 = (T+htd,
                r+h*k3vec[0],t+h*k3vec[1],p+h*k3vec[2],
                rdot+h*k3vec[3],tdot+h*k3vec[4],pdot+h*k3vec[5])

    output4 = calculate_forces(*rtpargs4,sphere,
                         return_debug=False,
                         HWMparams=HWMparams,
                         sunlightparams=sunlightparams)
    a_gravandbuoyancy_r4,a_drag_vec4 = output4[0:2]
    a_drag_r4,a_drag_t4,a_drag_p4 = a_drag_vec4

    k4vec = np.array([frdot(*rtpargs4),
                      ftdot(*rtpargs4),
                      fpdot(*rtpargs4),
                      frdotdot(*rtpargs4,a_drag_r4,a_gravandbuoyancy_r4),
                      ftdotdot(*rtpargs4,a_drag_t4),
                      fpdotdot(*rtpargs4,a_drag_p4)])


    ####################
    # Assemble 'em
    y = np.array([r,t,p,rdot,tdot,pdot])
    kvecs = np.vstack([k1vec,k2vec,k3vec,k4vec])
    rarr[i+1],tarr[i+1],parr[i+1],rdotarr[i+1],tdotarr[i+1],pdotarr[i+1] = y+np.sum(kvecs.T*kveccoeffs,axis=1)/6
    # kvecs = [k1vec,k2vec,k3vec,k4vec]
    # rarr[i+1] = r+h*sum([c*kvec[0] for c,kvec in zip(kveccoeffs,kvecs)])
    # tarr[i+1] = t+h*sum([c*kvec[1] for c,kvec in zip(kveccoeffs,kvecs)])
    # parr[i+1] = p+h*sum([c*kvec[2] for c,kvec in zip(kveccoeffs,kvecs)])
    # rdotarr[i+1] = rdot+h*sum([c*kvec[3] for c,kvec in zip(kveccoeffs,kvecs)])
    # tdotarr[i+1] = tdot+h*sum([c*kvec[4] for c,kvec in zip(kveccoeffs,kvecs)])
    # pdotarr[i+1] = pdot+h*sum([c*kvec[5] for c,kvec in zip(kveccoeffs,kvecs)])

    if rarr[i+1] <= RE_m:
        print("Crashed into earth after {dtsec[i+1]} seconds!")
        break

    i+= 1

tstop = DeltaTs[i-1]


# Calc gravity and such, if requested, for last timestep
if get_debug_vars:
    rtpargsl = (datetimes[i],rarr[i],tarr[i],parr[i],rdotarr[i],tdotarr[i],pdotarr[i])

    outputl = calculate_forces(*rtpargsl,sphere,
                         return_debug=get_debug_vars,
                         HWMparams=HWMparams,
                         sunlightparams=sunlightparams)
    a_gravandbuoyancy_rl,a_drag_vecl = outputl[0:2]
    a_drag_rl,a_drag_tl,a_drag_pl = a_drag_vecl

    if get_debug_vars:
        rhoarr[i],T_atmosarr[i],T_spherearr[i] = output1[2:5]
        gravandbuoyarr[i] = a_gravandbuoyancy_r1
        dragrarr[i],dragtarr[i],dragparr[i] = a_drag_r1,a_drag_t1,a_drag_p1


# Calculate latitude longitude
h_km = (rarr-RE*1000)/1000
gclat,gclon = 90-np.rad2deg(tarr),np.rad2deg(parr)

tvel = rarr*tdotarr
pvel = rarr*np.sin(tarr)*pdotarr

evel = pvel
nvel = -tvel
uvel = rdotarr

# Calculated distance and average speed
x = rarr*np.sin(tarr)*np.cos(parr)
y = rarr*np.sin(tarr)*np.sin(parr)
z = rarr*np.cos(tarr)
kmtraveled = np.sum(np.sqrt(np.diff(x)**2+np.diff(y)**2+np.diff(z)**2))/1000
avgspeed = kmtraveled/tstop


print(f"Flight time      : {tstop:10.2f} s")
print(f"Distance traveled: {kmtraveled:10.2f} km")
print(f"Average speed    : {avgspeed:10.2f} km/s")

vel_gc_enu = np.vstack([rarr*np.sin(tarr)*pdotarr,rarr*tdotarr,rdotarr]).T
drag_gc_enu = np.vstack([dragparr,-dragtarr,dragrarr]).T

breakpoint()


# Plot stuff!



########################################
# Klassikere
#from datetime import datetime, timedelta
#from hatch_python_utils.time_tools import mjd2000_to_datetime as mjd2dt
#from hatch_python_utils.time_tools import datetime_to_mjd2000 as dt2mjd

import importlib
import numpy as np
import pandas as pd

########################################
#Dirs

datadir = './data/'
plotdir = './figures/'

#datadir = '/SPENCEdata/Research/database/'
#plotdir = '/SPENCEdata/Research/sandbox_and_journals/plots/'

########################################
# MPL stuff
import matplotlib as mpl
import tkinter
mplBkgrnd = 'TkAgg'
mpl.use(mplBkgrnd)

########################################
# MPL opts

mpl.rcParams.update({'text.color': 'k'})
mpl.rcParams.update({'axes.labelcolor': 'k'})
mpl.rcParams.update({'xtick.color': 'k'})
mpl.rcParams.update({'ytick.color': 'k'})
mpl.rcParams.update({'font.size': 15})
mpl.rcParams.update({'font.family': 'sans-serif'})
mpl.rcParams.update({'font.sans-serif': 'Arial'})
mpl.rcParams.update({'text.usetex': False})

mpl.rcParams.update({'figure.figsize': [10.0, 8.0]})
# mpl.rcParams.update({'savefig.directory': plotdir})

import matplotlib.pyplot as plt

plt.plot(vel_gc_enu[:,1],h_km)
plt.savefig(plotdir+'velplot.png')
