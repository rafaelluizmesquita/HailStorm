import numpy as np
from datetime import datetime,timedelta

from hailstorm.src.sphere import Spheresim,Spherecluster
from hailstorm.src.rocket_loader import load_attitude_data

##################################################
# Setup spheres

datetime0 = datetime(2016, 12, 25, 17, 10, 0)

df = load_attitude_data(tlaunch=datetime0)
df = df.dropna()

ts_flight = df.index.values
ts_alt_km = df['alt_m'].values/1000
ts_gdlat = df['gdlat'].values
ts_glon = df['glon'].values
spheresdict = dict(mass=[0.3,0.3,0.3,0.4,0.4,0.5],
                   radius=[0.6,0.6,0.5,0.5,0.4,0.6],
                   T_release=[500,510,520,530,540,550],
                   eject_speed=[100]*6,
                   payload_angle=[0,0,90,90,180,180])
spheresdict = dict(mass=[0.3]*12,
                   radius=[0.6,0.6,0.5,0.5]*3,
                   T_release=[340]*4+[540]*4+[740]*4,
                   eject_speed=[100]*12,
                   payload_angle=[0,90,180,270]*3)

# spheresdict = dict(mass=[0.3,0.3,0.3],
#                    radius=[0.6,0.6,0.5],
#                    T_release=[500,510,520],
#                    eject_speed=[20,20,20],
#                    payload_angle=[0,90,180])

# spheresdict = dict(mass=[0.3],
#                    radius=[0.6],
#                    T_release=[500])
DCM = df[['a11','a12','a13','a21','a22','a23','a31','a32','a33']].values
DCM = DCM.reshape((DCM.shape[0],3,3))




timestep = 0.5

sphclust = Spherecluster(ts_flight,ts_alt_km,
                         ts_gdlat,ts_glon,spheresdict,
                         datetime0,
                         ts_DCM=DCM,
                         timestep=timestep,
                         max_flight_time=3000)


sphclust.print_sphere_ic_summary()

sphclust.run()

##################################################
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

plt.ion()

from hailstorm.src.plotting import trajectoryplot_sphere,trajectoryplot_cart,plot_payload_basis_vectors

icenter = np.argmin(np.abs(spheresdict['T_release'][0]-ts_flight))
trajectoryplot_sphere(sphclust,ts_gdlat[icenter],ts_glon[icenter],dlat=20,dlon=50)
trajectoryplot_cart(sphclust)
plot_payload_basis_vectors(sphclust)
