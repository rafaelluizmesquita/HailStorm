import os 
import numpy as np
import pickle
import importlib
from datetime import datetime,timedelta

import matplotlib as mpl

import matplotlib.pyplot as plt
plt.ion()

import hailstorm.src.sphere
importlib.reload(hailstorm.src.sphere)
from hailstorm.src.sphere import Spheresim,Spherecluster,calc_noisy_position,calc_vel_and_accel_from_ECEF_position
from hailstorm.src.rocket_loader import ramSpheres

lataltc,latlonc,rlat,rlon,ralt,fitlat,fitlon,fitalt = ramSpheres(250,500, upleg = False)

datetime0 = datetime(2017,3,2,5,47,0)   # Needed for external model calculations (e.g., MSIS, HWM)

alt_km0,gdlat0,glon0 = 200,65.1256,212.5081  # Poker Flat
vel_enu0 = [0.,0.,0.]            # m/s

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


# Get noisy position,velocity, acceleration
dt_new = 0.01                   # 100 Hz
uncertainty_m = 50.
window_npts = 101

dt_new = 0.04                   # 25 Hz
uncertainty_m = 5.
window_npts = 26
df = calc_noisy_position(sph,dt_new,uncertainty_m=uncertainty_m)


# Plot noisiness
cols_n = ['x','y','z',
          'h_km','gdlat','glon',
          'velE','velN','velU',
          'accel_E','accel_N','accel_U']
cols = ['xecef','yecef','zecef',
        'h_km','gdlat','glon',
        'velE','velN','velU',
        'accel_E','accel_N','accel_U']
labels = ['$x_{\mathrm{ECEF}}$ [km]','$y_{\mathrm{ECEF}}$ [km]','$z_{\mathrm{ECEF}}$ [km]',
          'Height [km]','Geod lat [deg]','Lon [deg]',
          '$v_E$ [m/s]','$v_N$ [m/s]','$v_U$ [m/s]',
          '$a_E$ [km/s$^2$]','$a_N$ [km/s$^2$]','$a_U$ [km/s$^2$]',
]
          

# Make rolling-window dataframe
dfr = df.rolling(window_npts,center=True).mean().iloc[::int(1/dt_new)]

dtr = dfr.index[1]-dfr.index[0]
velvrenu,accvrenu = calc_vel_and_accel_from_ECEF_position(dfr[['x','y','z']].values.T,dtr,
                                                          geod=True)

# breakpoint()
dfr['velE'],dfr['velN'],dfr['velU'] = velvrenu
dfr['accel_E'],dfr['accel_N'],dfr['accel_U'] = accvrenu

# Decide how much 
tshow_min = 0.
tshow_max = 150.

# Time indices
tn = df.index.values
ts = dfr.index.values
t = sph.result.index.values

# indices
tn_i = (tn >= tshow_min) & (tn <= tshow_max)
ts_i = (ts >= tshow_min) & (ts <= tshow_max)
t_i = (t >= tshow_min) & (t <= tshow_max)

# kw_noise = dict(linestyle='-',
#                 color='C0',
#                 zorder=0,
#                 linewidth=2.5,
#                 label='Noise')
# kw_smooth = dict(linestyle='-',
#                  color='C1',
#                  zorder=1,
#                  linewidth=2,
#                  label=f"{window_npts}-pt ctr'd mean")
# kw_sim = dict(linestyle='-',
#               linewidth=1,
#               color='lightgray',
#               zorder=2,
#               label='Truth')

kw_noise = dict(linestyle='-',
                color='C0',
                zorder=0,
                linewidth=2.5,
                label='Noise')
kw_smooth = dict(linestyle='-',
                 color='C1',
                 zorder=2,
                 linewidth=1,
                 label=f"{window_npts}-pt ctr'd mean",
                 alpha=0.5)
kw_sim = dict(linestyle='-',
              linewidth=4,
              color='lightgray',
              zorder=1,
              label='Truth')

title = f'{1./dt_new:.0f}-Hz sampling with {uncertainty_m:.0f}-m position uncertainty, {window_npts}-pt smoothing'

fig,axes = plt.subplots(4,3,figsize=(16,11),sharex=True)
axes = axes.flatten()
fig.suptitle(title)
for iax,ax in enumerate(axes):


    col_n = cols_n[iax]
    col = cols[iax]
    lab = labels[iax]

    xn = df[col_n].values
    xs = dfr[col_n].values
    x = sph.result[col].values

    if iax <= 5:
        ax.plot(tn[tn_i],xn[tn_i],**kw_noise)
    ax.plot(ts[ts_i],xs[ts_i],**kw_smooth)
    ax.plot(t[t_i],x[t_i],**kw_sim)

    ax.set_ylabel(lab)

    if iax > 2:
        ax.set_xlabel("Time since release [s]")

    if iax == 0:
        ax.legend()

plt.tight_layout()
