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

# alt_km0s,gdlat0s,glon0s = [200,202],[0,0.05],[0,0.05]
alt_km0s,gdlat0s,glon0s = [200,202],[65.1256,65.1756],[212.5081,212.5581]  # Poker Flat

vel_enu0s = [[0,0,0],[0,0,0]]            # m/s

# Length of simulation and timestep (in seconds!)
tstart,tend,h = 0,600.,0.2

# Datum sphere, Wu et al (2020) [http://dx.doi.org/10.3390/atmos11121312]
sphereprops = [dict(M = 0.28, # kg
                radius = .6),#m
           dict(M = 0.8, # kg
                radius = .3)]

get_debug_vars = True
    
HWMparams = None # Parameters for HWM model (if we ever implement it)
sunlightparams = None # Parameters for sunlight (for modeling how sunlight affects the sphere's temperature)


use_constant_neutral_wind = True #Specify neutral wind function, if you like
if use_constant_neutral_wind:
    def constantneutralwindfunc(T,h_km,gdlat,glon):    
        v_neutr = np.array([-20.,100.,200.])
        return v_neutr
    use_neutralwindfunc = constantneutralwindfunc

    neutralwindf_parmdict = dict()

else:

    use_neutralwindfunc = 'get_neutral_wind'
    # neutralwindf_parmdict = dict(scalingU = 2.05,scalingV = 1.25, scalingW = 0.005, k = 0.1)
    neutralwindf_parmdict = dict()

nsph = len(alt_km0s)
sphs = []
for i in range(nsph):

    alt_km0 = alt_km0s[i]
    gdlat0 = gdlat0s[i]
    glon0 = glon0s[i]
    vel_enu0 = vel_enu0s[i]
    sphereprop = sphereprops[i]

    sph = Spheresim(alt_km0,gdlat0,glon0,
                    vel_enu0,
                    datetime0,
                    timestep=h,
                    tstart=tstart,
                    tend=tend,
                    spheremass=sphereprop['M'],
                    sphereradius=sphereprop['radius'],
                    get_debug_vars=True,
                    use_neutralwindfunc=use_neutralwindfunc,
                    neutralwindf_parmdict=neutralwindf_parmdict,
    )
    

    # Solve equations of motion
    sph.run()

    sphs.append(sph)

# Select desired altitude
wantalt = 120

# select spheres
# sphs = [sphlist[0],sphlist[1]]

# Select weight for each sphere
k = 0.5
ks = [k,1-k]

def get_time_index_for_altitude(sph,wantalt):

    checkem = np.argsort(np.abs(sph.result['h_km'].values-wantalt))

    return checkem[0]

# Get time index for each sphere 
t_is = [get_time_index_for_altitude(sph,wantalt) for sph in sphs]

# Get the "solution" for each sphere
realrho1 = sphs[0].result.iloc[t_is[0]]['rho']
realwU1 = sphs[0].result.iloc[t_is[0]]['Wwind']

realrho2 = sphs[1].result.iloc[t_is[1]]['rho']
realwU2 = sphs[1].result.iloc[t_is[1]]['Wwind']


########################################
## Make target function J = J(rho, wU), and plot

Jfull = get_full_target_function(sphs,ks,t_is,use_log10_rho=False)

print("How small is Jfull if we use rho1, wU1?", Jfull(realrho1,realwU1))
print("How small is Jfull if we use rho2, wU2?",Jfull(realrho2,realwU2))

# Plot stuff!
fig,ax = plt.subplots(1,1,figsize=(9,5))
rhovals = np.logspace(-10,-6,1001)
# Jvals = np.vectorize(lambda rhovals: Jfull(rhovals,realwU1))(rhovals)
Jvals = np.array([Jfull(rhoval,realwU1) for rhoval in rhovals])

ax.plot(rhovals,Jvals)
ax.axvline(realrho1,label=r"$\rho_{1,\mathrm{true}}$",color='gray',linestyle='--')
ax.axvline(realrho2,label=r"$\rho_{2,\mathrm{true}}$",color='gray',linestyle='--')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r"$\rho$ [kg/m$^3$]")
ax.set_ylabel(r"$J(\rho,w_U)$")

ax.legend()
plt.tight_layout()


########################################
## Alternative: Make target function J = J(log10(rho), wU), and plot
# a) J(log10(rho), wU_true) as 1D line plot
# b) J(log10(rho), wU) as full 2D contour plot

Jalt = get_full_target_function(sphs,ks,t_is,use_log10_rho=True)

print("How small is Jalt if we use rho1, wU1?", Jalt(np.log10(realrho1),realwU1))
print("How small is Jalt if we use rho2, wU2?",Jalt(np.log10(realrho2),realwU2))

# Plot stuff!
fig,ax = plt.subplots(1,1,figsize=(9,5))
log10rhovals = np.linspace(-10,-6,1001)
# Jvals = np.vectorize(lambda log10rhovals: Jalt(log10rhovals,realwU1))(rhovals)
Jvals = np.array([Jalt(log10rhoval,realwU1) for log10rhoval in log10rhovals])

ax.plot(log10rhovals,Jvals)
ax.axvline(np.log10(realrho1),label=r"$\rho_{1,\mathrm{true}}$",color='gray',linestyle='--')
ax.axvline(np.log10(realrho2),label=r"$\rho_{2,\mathrm{true}}$",color='gray',linestyle='--')
# ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r"Log$_{10}\left(\rho\right)$ [kg/m$^3$]")
ax.set_ylabel(r"$J(\mathrm{log}_{10}(\rho), w_U)$")

ax.legend()
plt.tight_layout()

## Plot 2D map of J target function
# log10rhovals = np.linspace(-10,-6,1001)
# wUvals = np.linspace(-50.,50.,1001)
log10rhovals = np.linspace(-10,-6,201)
wUvals = np.linspace(-50.,50.,201)

Jaltv = np.vectorize(lambda log10rhoval,wU: Jalt(log10rhoval,wU))
X,Y = np.meshgrid(log10rhovals,wUvals,indexing='ij')
JJJ = Jaltv(X.ravel(),Y.ravel())
JJJ = JJJ.reshape(X.shape)

import matplotlib.colors as colors
fig,ax = plt.subplots(1,1,figsize=(9,5))
Jplot = ax.pcolormesh(X,Y,JJJ, norm=colors.LogNorm(vmin=JJJ.min(), vmax=JJJ.max()))
fig.colorbar(Jplot, ax=ax, extend='max')
ax.set_ylabel("Vertical wind [m/s]")
ax.set_xlabel(r"Log$_{10}\left(\rho\right)$ [kg/m$^3$]")
# ax.set_yscale('log')
#         ax.set_ylim(1e-7,1e-6)
ax.grid()

## Show where the minima are!
inds = np.argsort(JJJ.ravel())

for ii,i in enumerate(inds):
    print(f"{ii:08d} {i:08d} {JJJ.ravel()[i]:12.5g} {X.ravel()[i]:12.5g}  {Y.ravel()[i]:12.5g}")

    if ii > 100:
        break




########################################
## Now make target function J = J(log10(rho), wU) using the same sphere TWICE

Jalt = get_full_target_function([sphs[0],sphs[0]],[ks[0],ks[0]],[t_is[0],t_is[0]],use_log10_rho=True)

print("How small is Jalt if we use rho1, wU1?", Jalt(np.log10(realrho1),realwU1))
print("How small is Jalt if we use rho2, wU2?",Jalt(np.log10(realrho2),realwU2))

# Plot stuff!
fig,ax = plt.subplots(1,1,figsize=(9,5))
log10rhovals = np.linspace(-10,-6,1001)
# Jvals = np.vectorize(lambda log10rhovals: Jalt(log10rhovals,realwU1))(rhovals)
Jvals = np.array([Jalt(log10rhoval,realwU1) for log10rhoval in log10rhovals])

ax.plot(log10rhovals,Jvals)
ax.axvline(np.log10(realrho1),label=r"$\rho_{1,\mathrm{true}}$",color='gray',linestyle='--')
ax.axvline(np.log10(realrho1),label=r"$\rho_{2,\mathrm{true}}$",color='gray',linestyle='--')
# ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r"Log$_{10}\left(\rho\right)$ [kg/m$^3$]")
ax.set_ylabel(r"$J(\mathrm{log}_{10}(\rho), w_U)$")

ax.legend()
plt.tight_layout()


## Plot 2D stuff
log10rhovals = np.linspace(-10,-6,201)
wUvals = np.linspace(-50.,50.,201)

Jaltv = np.vectorize(lambda log10rhoval,wU: Jalt(log10rhoval,wU))
X,Y = np.meshgrid(log10rhovals,wUvals,indexing='ij')
JJJ = Jaltv(X.ravel(),Y.ravel())
JJJ = JJJ.reshape(X.shape)

import matplotlib.colors as colors
fig,ax = plt.subplots(1,1,figsize=(9,5))
Jplot = ax.pcolormesh(X,Y,JJJ, norm=colors.LogNorm(vmin=JJJ.min(), vmax=JJJ.max()))
cb = fig.colorbar(Jplot, ax=ax, extend='max')
# ax.set_yscale('log')
#         ax.set_ylim(1e-7,1e-6)
ax.grid()


ax.set_ylabel("Vertical wind [m/s]")
ax.set_xlabel(r"Log$_{10}\left(\rho\right)$ [kg/m$^3$]")
cb.set_label(r"$J(\mathrm{log}_{10}(\rho), w_U)$")
