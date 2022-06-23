#!/usr/bin/env python
# coding: utf-8

# In[4]:

import numpy as np
from datetime import datetime,timedelta
from hailstorm.src.sphere import Spheresim

##TO DO:
# Consider rotating rocket position, velocity to geocentric coords?

##################################################
# Model initial conditions

datetime0 = datetime(2017,3,2,5,47,0)   # Needed for external model calculations (e.g., MSIS, HWM)

alt_km0,gdlat0,glon0 = 200,0,0
vel_enu0 = [0,0,0]            # m/s

# Length of simulation and timestep (in seconds!)
tstart,tend,h = 0,600.,1.

# Datum sphere, Wu et al (2020) [http://dx.doi.org/10.3390/atmos11121312]
sphere = dict(M = 0.28, # kg
              radius = .6)#m

get_debug_vars = True
    
HWMparams = None # Parameters for HWM model (if we ever implement it)
sunlightparams = None # Parameters for sunlight (for modeling how sunlight affects the sphere's temperature)

datumsph = Spheresim(alt_km0,gdlat0,glon0,
                     vel_enu0,
                     datetime0,
                     timestep=h,
                     tstart=tstart,
                     tend=tend,
                     spheremass=sphere['M'],
                     sphereradius=sphere['radius'],
                     get_debug_vars=True)


# Solve equations of motion
datumsph.solve()

# Get geodetic velocity vector
vel_gd_enu = datumsph.get_geod_velocity_vec()

# Plot stuff!
res = datumsph.result

########################################
#Dirs

datadir = './data/'
plotdir = './figures/'

########################################
# MPL stuff
import matplotlib as mpl
import tkinter
mplBkgrnd = 'TkAgg'
mpl.use(mplBkgrnd)

########################################
# MPL opts

# mpl.rcParams.update({'text.color': 'k'})
# mpl.rcParams.update({'axes.labelcolor': 'k'})
# mpl.rcParams.update({'xtick.color': 'k'})
# mpl.rcParams.update({'ytick.color': 'k'})
# mpl.rcParams.update({'font.size': 15})
# mpl.rcParams.update({'font.family': 'sans-serif'})
# mpl.rcParams.update({'font.sans-serif': 'Arial'})
# mpl.rcParams.update({'text.usetex': False})

# mpl.rcParams.update({'figure.figsize': [10.0, 8.0]})
# mpl.rcParams.update({'savefig.directory': plotdir})

import matplotlib.pyplot as plt

plt.ion()

fig,ax = plt.subplots(1,1)

# velocity plot
enulabels = ['East','North','Up']
for i in range(2):
    ax.plot(np.abs(vel_gd_enu[:,i]),res.h_km,label=enulabels[i])
ax.legend()
plt.show()
fig,ax = plt.subplots(1,1)

ax.plot(res.h_km)
ax.set_ylabel("Altitude [km]")
ax.set_xlabel("Time elapsed [s]")
ax.set_title(f"Mass: {sphere['M']:.2f} kg, Radius: {sphere['radius']:.2f}")


plt.show()

