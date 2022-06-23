import numpy as np
from datetime import datetime,timedelta

from hailstorm.src.sphere import Spheresim,Spherecluster
from hailstorm.src.rocket_loader import load_attitude_data
from hailstorm.src.rocket_loader import ramSpheres,get_ram_unitvec_ENU

##################################################
########################################
# MPL stuff
import matplotlib as mpl
# import tkinter
# mplBkgrnd = 'TkAgg'
# mpl.use(mplBkgrnd)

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

plt.ion()

from hailstorm.src.plotting import plot_comparison_of_spheres,plot_rho_vs_rhoest_yuan2017
# from hailstorm.src.plotting import trajectoryplot_sphere,trajectoryplot_cart,plot_payload_basis_vectors

inches2meter = 2.54/100

##################################################
# Get rocket "trajectory" and ram unit vector in ENU coordinates

z0,maxalt = 250,300
lataltc,latlonc,rlat,rlon,ralt,fitlat,fitlon,fitalt = ramSpheres(z0,maxalt,upleg=False,plots=False)
ramvecENU = get_ram_unitvec_ENU(fitlat,fitlon,fitalt)[0,:]

##################################################
# Setup triple-sphere simulation

datetime0 = datetime(2017,3,2,5,47,0)   # Needed for external model calculations (e.g., MSIS, HWM)

timestep = 0.5
tstart,tend = 0,2500
min_gcaltitude_km = 70

sph0_initparms = dict(datetime0=datetime0,
                      alt_km0 = fitalt[0],
                      gdlat0 = fitlat[0],
                      glon0 = fitlon[0],
                      spherespeed = 0, # speed in ram direction, km/s
                      ramvecENU = ramvecENU,
                      use_constant_neutral_wind = True,
                      constant_neutralwindvec_ENU = np.array([0,10,0]),
                      spheremass = 0.1,  # kg
                      sphereradius = 10.*inches2meter,
)                 

sph1_initparms = dict(datetime0=datetime0,
                      alt_km0 = fitalt[0],
                      gdlat0 = fitlat[0],
                      glon0 = fitlon[0],
                      spherespeed = 0, # speed in ram direction, km/s
                      ramvecENU = ramvecENU,
                      use_constant_neutral_wind = True,
                      constant_neutralwindvec_ENU = np.array([0,1,0]),
                      spheremass = 0.1,  # kg
                      sphereradius = 10.*inches2meter,
)                 

sph2_initparms = dict(datetime0=datetime0,
                      alt_km0 = fitalt[0],
                      gdlat0 = fitlat[0],
                      glon0 = fitlon[0],
                      spherespeed = 0, # speed in ram direction, km/s
                      ramvecENU = ramvecENU,
                      use_constant_neutral_wind = True,
                      constant_neutralwindvec_ENU = np.array([0,100,0]),
                      spheremass = 0.1,  # kg
                      sphereradius = 10.*inches2meter,
)                 

sph_initparmslist = [sph0_initparms,sph1_initparms,sph2_initparms]
nsph = len(sph_initparmslist)

sphlist = []
for i,sph_initparms in enumerate(sph_initparmslist):
    print(f"Sphere #{i}")

    use_constant_neutral_wind = sph_initparms['use_constant_neutral_wind']
    constant_neutralwindvec_ENU = sph_initparms['constant_neutralwindvec_ENU']

    alt_km0 = sph_initparms['alt_km0']
    gdlat0 = sph_initparms['gdlat0']
    glon0 = sph_initparms['glon0']
    vel_enu0 = sph_initparms['ramvecENU']*sph_initparms['spherespeed']
    datetime0 = sph_initparms['datetime0']
    constant_neutralwindvec_ENU = sph_initparms['constant_neutralwindvec_ENU']
    mass = sph_initparms['spheremass']
    radius = sph_initparms['sphereradius']

    if use_constant_neutral_wind:
        print("Using constant neutral wind with zonal, meridional, and vertical velocities of {:.2f}, {:.2f}, and {:.2f} m/s".format(*constant_neutralwindvec_ENU))
        def neutralwindfunc(T,h_km,gdlat,glon,constant_neutralwindvec_ENU=constant_neutralwindvec_ENU):
            return constant_neutralwindvec_ENU
        neutralwindf_parmdict = dict()

    else:
        print("Using default neutral wind func (which is HWM + Rafael mods, as long as pyglow can be imported)")
        neutralwindfunc = "get_neutral_wind"
        neutralwindf_parmdict = dict(scalingU = 2.05,scalingV = 1.25, scalingW = 0.005, k = 0.1)

    sph = Spheresim(alt_km0,gdlat0,glon0,vel_enu0,datetime0,
                    timestep=timestep,
                    tstart=tstart,
                    tend=tend,
                    min_gcaltitude_km=min_gcaltitude_km,
                    spheremass=mass,
                    sphereradius=radius,
                    use_neutralwindfunc=neutralwindfunc,
                    neutralwindf_parmdict=neutralwindf_parmdict,
    )
                 
    sphlist.append(sph)
                 
for sph in sphlist:
    sph.run()
    sph.get_ecef_coordinates()

sph0,sph1,sph2 = sphlist

# Simulation results/atmosphere and neutral wind params are stored in a dataframe "sph.result"
df0 = sph0.result
df1 = sph1.result
df2 = sph2.result

# dictionary of sim results as interpolation functions of altitude
fdicts = [sph.get_results_as_function_of_altitude() for sph in sphlist]
f0 = sph0.get_results_as_function_of_altitude()
f1 = sph1.get_results_as_function_of_altitude()
f2 = sph2.get_results_as_function_of_altitude()

##################################################
# Plots!!

alts = np.arange(90,250,2.5)

figsize = (14,8)

# Configure lines for each sphere
sph1kw = dict(color='black',lw=1,label=r'Sphere 1')
sph2kw = dict(color='gray',lw=5,ls='-',label=r'Sphere 2',alpha=0.5)
sph3kw = dict(color='blue',lw=7,ls=':',label=r'Sphere 3',alpha=0.5)
sphkws = [sph1kw,sph2kw,sph3kw]

# spheretitlestr = lambda sph: f"Mass, radius, windvec: "\
#     f"{sph.initparms['sphere']['mass']:.2f} kg, {sph.initparms['sphere']['radius']:.2f} m, "\
#     f"<{sph._neutralwindf(datetime0,-99.,-99.,-99.)[0]:.0f},"\
#     f" {sph._neutralwindf(datetime0,-99.,-99.,-99.)[1]:.0f},"\
#     f" {sph._neutralwindf(datetime0,-99.,-99.,-99.)[2]:.0f}> m/s"
spheretitlestr = lambda sph: f"Mass/Area, windvec: "\
    f"{sph.initparms['sphere']['mass']/sph.initparms['sphere']['radius']:.2f} kg/m², "\
    f"<{sph._neutralwindf(datetime0,-99.,-99.,-99.)[0]:.0f},"\
    f" {sph._neutralwindf(datetime0,-99.,-99.,-99.)[1]:.0f},"\
    f" {sph._neutralwindf(datetime0,-99.,-99.,-99.)[2]:.0f}> m/s"

figcomparison_title = "Sphere 1 "+spheretitlestr(sph0)+'\nSphere 2 '+spheretitlestr(sph1)+'\nSphere 3 '+spheretitlestr(sph2)

subplots_adjust_kw = dict(left=0.08,bottom=0.1,right=0.95,wspace=0.3,hspace=0.1)

# What are we going to plot?

# displacement of spheres in ENU coordinates
# displacement_vectors = [sph.get_displacement_vector_ENU_between_altitudes(alts) for sph in sphlist]
displacement_vector0 = sph0.get_displacement_vector_ENU_between_altitudes(alts)
displacement_vector1 = sph1.get_displacement_vector_ENU_between_altitudes(alts)
displacement_vector2 = sph2.get_displacement_vector_ENU_between_altitudes(alts)

# horizdisps_m = [np.sqrt(np.sum(dv[:,:2]**2,axis=1))*1000 for dv in displacement_vectors]
horizdisp0_m = np.sqrt(np.sum(displacement_vector0[:,:2]**2,axis=1))*1000
horizdisp1_m = np.sqrt(np.sum(displacement_vector1[:,:2]**2,axis=1))*1000
horizdisp2_m = np.sqrt(np.sum(displacement_vector2[:,:2]**2,axis=1))*1000

# Altitude vs time elapsed since release
# t_elapseds = [fdicts[i]['t_elapsed'](alts) for i in range(nsph)]
dt0 = f0['t_elapsed'](alts)
dt1 = f1['t_elapsed'](alts)
dt2 = f2['t_elapsed'](alts)

xvals0 = [horizdisp0_m,dt0]
yvals0 = [alts[:-1],alts]
xvals1 = [horizdisp1_m,dt1]
yvals1 = [alts[:-1],alts]
xvals2 = [horizdisp2_m,dt2]
yvals2 = [alts[:-1],alts]
xlabels = [f"Horiz. disp. for Δalt={np.diff(alts)[0]} km [m]","Time elapsed [s]"]
ylabels = ["Altitude [km]","Altitude [km]"]
npanels = len(xlabels)

fig,axes = plt.subplots(1,npanels,figsize=figsize,sharey=True)
fig.suptitle(figcomparison_title)

for i,(ax,x0,x1,x2,y0,y1,y2,xlabel,ylabel) in enumerate(zip(axes,xvals0,xvals1,xvals2,yvals0,yvals1,yvals2,xlabels,ylabels)):
    ax.plot(x0,y0,**sph1kw)
    ax.plot(x1,y1,**sph2kw)
    ax.plot(x2,y2,**sph3kw)

    ax.set_xlabel(xlabel)
    if i == 0:
        ax.set_ylabel(ylabel)
        ax.legend()

    _ = ax.spines['right'].set_visible(False)
    _ = ax.spines['top'].set_visible(False)

plt.subplots_adjust(**subplots_adjust_kw)

##############################
# Acceleration

# What are we going to plot?

dragEs = [fdicts[i]['accel_dragE'](alts) for i in range(nsph)]
dragNs = [fdicts[i]['accel_dragN'](alts) for i in range(nsph)]
dragUs = [fdicts[i]['accel_dragU'](alts) for i in range(nsph)]

drags = [dragEs,dragNs,dragUs]

npanels = 3

xvals0 = [drags[i][0] for i in range(npanels)]
xvals1 = [drags[i][1] for i in range(npanels)]
xvals2 = [drags[i][2] for i in range(npanels)]
yvals0 = [alts,alts,alts]
yvals1 = [alts,alts,alts]
yvals2 = [alts,alts,alts]
xlabels = ["Eastward drag [m/s²]","Northward drag [m/s²]","Upward drag [m/s²]"]
ylabels = ["Altitude [km]","Altitude [km]","Altitude [km]"]
npanels = len(xlabels)

fig,axes = plt.subplots(1,npanels,figsize=figsize,sharey=True)
fig.suptitle(figcomparison_title)

absx = True

for i,(ax,x0,x1,x2,y0,y1,y2,xlabel,ylabel) in enumerate(zip(axes,xvals0,xvals1,xvals2,yvals0,yvals1,yvals2,xlabels,ylabels)):
    ax.plot(np.abs(x0) if absx else x0,y0,**sph1kw)
    ax.plot(np.abs(x1) if absx else x1,y1,**sph2kw)
    ax.plot(np.abs(x2) if absx else x2,y2,**sph3kw)

    ax.set_xlabel(xlabel)
    if i == 0:
        ax.set_ylabel(ylabel)
        ax.legend()

    _ = ax.spines['right'].set_visible(False)
    _ = ax.spines['top'].set_visible(False)

    if absx:
        ax.set_xscale('log')

    ax.grid()

plt.subplots_adjust(**subplots_adjust_kw)
