import numpy as np
from .geodesy import geodetic2geocentricXYZ
import matplotlib as mpl
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from .constants import RE

def sphpoints(gclat,gclon,dlat=10,dlon=10):
    dlathaslen = hasattr(dlat,'__len__')
    dlonhaslen = hasattr(dlon,'__len__')

    if not dlathaslen:
        minlat,maxlat = gclat-dlat/2,gclat+dlat/2
    else:
        minlat,maxlat = gclat-dlat[0],gclat+dlat[1]
    minclat,maxclat = 90-maxlat,90-minlat

    if not dlonhaslen:
        minlon,maxlon = gclon-dlon/2,gclon+dlon/2
    else:
        minlon,maxlon = gclon-dlon[0],gclon+dlon[1]
        
    sphclat = np.deg2rad(np.linspace(minclat,maxclat,100))
    sphlon = np.deg2rad(np.linspace(minlon,maxlon,100))

    x = RE * np.outer(np.cos(sphlon), np.sin(sphclat))
    y = RE * np.outer(np.sin(sphlon), np.sin(sphclat))
    z = RE * np.outer(np.ones(np.size(sphlon)), np.cos(sphclat))

    return x,y,z

# Sphereplot
def trajectoryplot_sphere(sphclust,glat_center,glon_center,dlat=10,dlon=10):

    surfx,surfy,surfz = sphpoints(glat_center,glon_center,dlat=dlat,dlon=dlon)

    nSpheres = len(sphclust.spheres)
    xl,yl,zl = [],[],[]
    for i in range(nSpheres):
        sph = sphclust.spheres[i]

        # Get points in geod coordinates
        h_km,gdlat,glon = sph.get_gd_coords()

        # To Cartesian ECEF
        x,y,z = geodetic2geocentricXYZ(gdlat, glon, h_km)
        
        xl.append(x)
        yl.append(y)
        zl.append(z)

    # Get rocket trajectory in ECEF
    htr, gdlattr, glontr = sphclust.get_trajectory_geod()
    xtr,ytr,ztr = geodetic2geocentricXYZ(gdlattr, glontr, htr)

    ##############################
    # plot!
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(surfx,surfy,surfz,color='orange')

    # Plot rocket trajectory
    ax.plot(xtr,ytr,ztr,color='black',linestyle=':')

    # Plot sphere trajectories
    for i in range(len(xl)):
        ax.scatter(xl[i][0],yl[i][0],zl[i][0],marker='o')
        ax.plot(xl[i],yl[i],zl[i])

    ax.set_xlabel('$x_{\mathrm{ECEF}}$ [km]')
    ax.set_ylabel('$y_{\mathrm{ECEF}}$ [km]')
    ax.set_zlabel('$z_{\mathrm{ECEF}}$ [km]')


def trajectoryplot_cart(sphclust):

    nSpheres = len(sphclust.spheres)
    xl,yl,zl = [],[],[]
    for i in range(nSpheres):
        sph = sphclust.spheres[i]

        # Get points in geod coordinates
        h_km,gdlat,glon = sph.get_gd_coords()

        # To Cartesian ECEF
        x,y,z = gdlat, glon, h_km
        
        xl.append(x)
        yl.append(y)
        zl.append(z)

    # Get rocket trajectory in ECEF
    htr, gdlattr, glontr = sphclust.get_trajectory_geod()
    xtr,ytr,ztr = gdlattr, glontr, htr

    ##############################
    # plot!
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    # Plot rocket trajectory
    ax.plot(xtr,ytr,ztr,color='black',linestyle=':')

    # Plot sphere trajectories
    for i in range(len(xl)):
        ax.scatter(xl[i][0],yl[i][0],zl[i][0],marker='o')
        ax.plot(xl[i],yl[i],zl[i])

    ax.set_xlabel('Lat (gd) [deg]')
    ax.set_ylabel('Lon [deg]')
    ax.set_zlabel('Altitude [km]')


def plot_payload_basis_vectors(sphclust):

    xaxis,yaxis,zaxis = sphclust.get_payloadframe_vectors()

    fig,axes = plt.subplots(1,3)
    ax = axes[0]
    ax.plot(xaxis[:,0],label='x axis, E')
    ax.plot(xaxis[:,1],label='x axis, N')
    ax.plot(xaxis[:,2],label='x axis, U')
    ax.legend()

    ax = axes[1]
    ax.plot(yaxis[:,0],label='y axis, E')
    ax.plot(yaxis[:,1],label='y axis, N')
    ax.plot(yaxis[:,2],label='y axis, U')
    
    ax = axes[2]
    ax.plot(zaxis[:,0],label='z axis, E')
    ax.plot(zaxis[:,1],label='z axis, N')
    ax.plot(zaxis[:,2],label='z axis, U')


def plot_comparison_of_spheres(ax,sph0,sph1,xname,yname,
                               sph1kw=dict(color='black',lw=1,label=r'Sphere 1'),
                               sph2kw=dict(color='gray',lw=3,ls='--',label=r'Sphere 2'),
                               xlabel=None,
                               ylabel=None,
                               absx=False,
                               absy=False,
                               zorders=[10,0],
):

    if xname == 'index':
        x1 = sph0.result.index
        x2 = sph1.result.index
    else:
        x1 = sph0.result[xname]
        x2 = sph1.result[xname]

    if yname == 'index':
        y1 = sph0.result.index
        y2 = sph1.result.index
    else:
        y1 = sph0.result[yname]
        y2 = sph1.result[yname]

    if xlabel is None:
        xlabel = xname
    if ylabel is None:
        ylabel = yname

    if absx:
        x1,x2 = np.abs(x1),np.abs(x2)
        xlabel = 'Abs ' + xlabel

    if absy:
        y1,y2 = np.abs(y1),np.abs(y2)
        ylabel = 'Abs ' + ylabel


    l1 = ax.plot(x1,y1,**sph1kw,zorder=zorders[0])
    l2 = ax.plot(x2,y2,**sph2kw,zorder=zorders[1])

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    return l1,l2


def plot_rho_vs_rhoest_yuan2017(ax,sph,
                                rhokw=dict(color='black',lw=1,label=r'$\rho$'),
                                rhoestkw=dict(color='red',lw=4,ls=':',label=r'$\rho_{\mathrm{est}}$',alpha=0.6),
):

    rho = sph.result['rho']
    rhoest = sph.get_rho_estimate()
    rhol = ax.plot(rho,sph.result['h_km'].values,**rhokw)
    rhoestl = ax.plot(rho,sph.result['h_km'].values,**rhoestkw)

    return rhol,rhoestl

