#If it's okay with you guys I will leave the synopsis of sphere's wind test here:
#•Initial guess for the spheres:
#•Weight: 0.5 and 1 kg.
#•Diameter: 6 inches
#•Altitude of release: at apogee = 300 km
#•Initial velocity of the sphere: 0 (at rest) and 1000 m/s in the ram direction of the rocket (probably purely north)

#Test:
#•How much would different wind profiles move a falling sphere per km altitude andhow would
# the timing work out (how many seconds apart from each other the spheres at different weights hit 125 km, for example)?
#••apply a purely zonal (and meridional for a second set of profiles) wind with the velocities of 1/10/100 m/s
#•••2x (one set with 0.5 km and another with 1 kg sphere) the following resulting profiles
#   (sphere position: latitude, longitude, altitude, time):
#••••1x profile -> wind = 0, initial velocity = 0
#••••1x profile -> wind = 0, initial velocity = 1000 m/s
#••••3x profiles -> wind = 1/10/100 m/s, initial velocity = 0
#••••3x profiles -> wind = 1/10/100 m/s, initial velocity = 1000 m/s

import numpy as np
from datetime import datetime,timedelta
from hailstorm.src.sphere import Spheresim,Spherecluster
from hailstorm.src.rocket_loader import ramSpheres

lataltc,latlonc,rlat,rlon,ralt,fitlat,fitlon,fitalt = ramSpheres(250,500, upleg = False)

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
