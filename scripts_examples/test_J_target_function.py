import os 
import numpy as np
import pickle
import importlib
from datetime import datetime,timedelta

import matplotlib as mpl

import matplotlib.pyplot as plt
plt.ion()

from hailstorm.src.sphere import Spheresim,Spherecluster
from hailstorm.src.rocket_loader import ramSpheres
import hailstorm.src.inversion
importlib.reload(hailstorm.src.inversion)
from hailstorm.src.inversion import get_sphere_target_vector,get_sphere_target_function,get_full_target_function

lataltc,latlonc,rlat,rlon,ralt,fitlat,fitlon,fitalt = ramSpheres(250,500, upleg = False)

datetime0 = datetime(2017,3,2,5,47,0)   # Needed for external model calculations (e.g., MSIS, HWM)

alt_km0,gdlat0,glon0 = 200,65.1256,212.5081  # Poker Flat
vel_enu0 = [0,0,0]            # m/s

# Length of simulation and timestep (in seconds!)
tstart,tend,h = 0,600.,1.

# Datum sphere, Wu et al (2020) [http://dx.doi.org/10.3390/atmos11121312]
sphere = dict(M = 0.28, # kg
              radius = .6)#m

get_debug_vars = True
    
HWMparams = None # Parameters for HWM model (if we ever implement it)
sunlightparams = None # Parameters for sunlight (for modeling how sunlight affects the sphere's temperature)

sph = Spheresim(alt_km0,gdlat0,glon0,
                     vel_enu0,
                     datetime0,
                     timestep=h,
                     tstart=tstart,
                     tend=tend,
                     spheremass=sphere['M'],
                     sphereradius=sphere['radius'],
                     get_debug_vars=True)


# Solve equations of motion
sph.run()

# Get geodetic velocity vector
vel_gd_enu = sph.get_geod_velocity_vec()

# Plot stuff!
res = sph.result

wantalt = 120
checkem = np.argsort(np.abs(res['h_km'].values-wantalt))

t_i = checkem[0]
J = get_sphere_target_function(sph,t_i)
# J0mag = np.linalg.norm(J(0,0))
realrho = sph.result.iloc[t_i]['rho']
realwU = sph.result.iloc[t_i]['Wwind']

print(J(realrho,realwU))

fig,ax = plt.subplots(1,1,figsize=(9,5))
rhovals = np.logspace(-10,-6,1001)
Jvals = np.vectorize(lambda rhovals: J(rhovals,realwU))(rhovals)

ax.plot(rhovals,Jvals)
ax.axvline(realrho,label=r"$\rho_{\mathrm{true}}$",color='gray',linestyle='--')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r"$\rho$ [kg/m$^3$]")
ax.set_ylabel(r"$J(\rho,w_U)$")

ax.legend()
plt.tight_layout()
