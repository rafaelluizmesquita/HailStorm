import glob
import numpy as np
import netCDF4 as nc
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.stats import norm
from scipy.optimize import curve_fit
import pyglow
import os
import scipy
from matplotlib.colors import Normalize

import sys
sys.stderr = sys.stdout

if sys.platform == 'linux' or sys.platform == 'linux2':
    # Linux system:
    hailstormdir = "/disks/dsrg1/Hailstorm/"
    hailstormdirsrc = "/disks/dsrg1/Hailstorm/Hailstorm/src/"
elif sys.platform == 'darwin':
    # MacOS system:
    hailstormdir = "/Users/mesqur1/Documents/GitHub/"
    hailstormdirsrc = "/Users/mesqur1/Documents/GitHub/Hailstorm/src/"
else:
    #TODO: SAME AS WINDOWS FOLDER STRUCTURE AS BEFORE. RAISE ERROR
    hailstormdir = "/Users/mesqur1/Documents/GitHub/"
    hailstormdirsrc = "/Users/mesqur1/Documents/GitHub/Hailstorm/src/"

if hailstormdir not in sys.path:
    sys.path.append(hailstormdir)
if hailstormdirsrc not in sys.path:
    sys.path.append(hailstormdirsrc)

from hailstorm.src.drag import calculate_dragaccel_vector, Reynolds, Mach, DragCoeff


def read_UVW():

    if sys.platform == 'linux' or sys.platform == 'linux2':
        #Linux system:
        defaulf_folderpath = '/disks/dsrg1/Hailstorm/UVW_PKLs/'
    elif sys.platform == 'darwin':
        #MacOS system:
        defaulf_folderpath = '/Volumes/T7 Shield/WX/'
    else:
        #Other system, probably windows?
        #TODO: fix this for repo raise error if running in windows:
        defaulf_folderpath = '/Users/mesqur1/Desktop/WX/UVW_PKLs/'


    # Loop through the file names
    Wnc = nc.Dataset(defaulf_folderpath+'W_2005-08-24-21600.nc', "r")
    Unc = nc.Dataset(defaulf_folderpath+'U_2005-08-24-21600.nc', "r")
    Vnc = nc.Dataset(defaulf_folderpath+'V_2005-08-24-21600.nc', "r")

    LAT = Wnc['lat'][:]
    LON = Wnc['lon'][:]
    ALT = Wnc['alt'][:]

    W = Wnc['W'][:]
    V = Vnc['V'][:]
    U = Unc['U'][:]

    return LON, LAT, ALT, U, V, W


def set_size(width, fraction=1, subplots=(1, 1)):
    """Set figure dimensions to avoid scaling in LaTeX.

    Parameters:
    - width: Document textwidth or columnwidth in pts
    - fraction: Fraction of the width which you wish the figure to occupy
    - subplots: Number of rows and columns in the subplot grid (default (1, 1))

    Returns:
    - fig_dim: Tuple containing the dimensions (width, height) in inches
    """
    # Width of the figure
    fig_width_pt = width * fraction

    # Convert from pt to inches
    inches_per_pt = 1 / 72.27

    # Golden ratio to set aesthetic figure height
    golden_ratio = (5 ** 0.5 - 1) / 2

    # Figure width in inches
    fig_width_in = fig_width_pt * inches_per_pt

    # Figure height in inches
    fig_height_in = fig_width_in * golden_ratio * (subplots[0] / subplots[1])

    return fig_width_in, fig_height_in


def univ_plot():
    plt.rcParams.update({
        'font.size': 10,  # Set font size for text
        'axes.labelsize': 10,  # Set font size for axis labels
        'axes.titlesize': 12,  # Set font size for plot title
        'lines.linewidth': 2,  # Set line width
        'xtick.labelsize': 10,  # Set font size for x-axis ticks
        'ytick.labelsize': 10  # Set font size for y-axis ticks
    })


def create_figure(textwidth=1, subplots=(1, 1), **kwargs):
    # Define the textwidth or columnwidth of your LaTeX document in pts
    textwidth_pt = 426.79135  # Adjust this value according to your LaTeX document
    # Adjust universal size of plot elements

    # Set the figure size using the set_size routine
    fig_size = set_size(textwidth_pt,
                        fraction=textwidth,
                        subplots=subplots)

    # Create a figure with the specified size
    return plt.subplots(nrows=subplots[0], ncols=subplots[1], figsize=fig_size, **kwargs)


def ensemble_plots():
    if sys.platform == 'linux' or sys.platform == 'linux2':
        #Linux system:
        folder_path = '/disks/dsrg1/Hailstorm/hailstone_pickle_files/'
        winds_path = '/disks/dsrg1/Hailstorm/UVW_PKLs/'
        plot_path = '/disks/dsrg1/Hailstorm/figures/paperFigures/'
    elif sys.platform == 'darwin':
        #MacOS system:
        folder_path = '/Volumes/T7 Shield/WX/OutputHailstones/hailstone_pickle_files/'
        winds_path = '/Volumes/T7 Shield/WX/UVW_PKLs/'
        plot_path = '/Users/mesqur1/Documents/Science/Papers&Abstracts/Hailstorm/'
    else:
        #Other system, probably windows?
        #TODO: fix this for repo raise error if running in windows:
        folder_path = '/Users/mesqur1/Desktop/WX/UVW_PKLs/'
        winds_path = '/Volumes/T7 Shield/WX/UVW_PKLs/'
        plot_path = '/disks/dsrg1/Hailstorm/figures/paperFigures/'
    # Specify the folder path
    # Use glob to get a sorted list of all pickle files in the folder
    ens_files = np.sort(glob.glob(folder_path + '*.pkl'))
    print(f'This will be an ensemble with {np.size(ens_files)} files!')

    windsNC = True

    LON, LAT, ALT, U, V, W = read_UVW()
    print('Done reading the NetCDF files!')


    # Initialize empty DataFrames to store ensemble data
    ensemble_mean_list = []

    # Loop through ensemble files and store dataframes in a list

    modelprofiles = []
    for file_path in ens_files:
        df_ret = pd.read_pickle(file_path)
        if windsNC:
            uvw_name = file_path.split('__')[-1].split('.pkl')[0].split('_')
            lonprobe = float(uvw_name[1])
            latprobe = float(uvw_name[-1])
            i_lon = np.where(LON == lonprobe)[0][0]
            i_lat = np.where(LAT == latprobe)[0][0]

            u = U[:, i_lat, i_lon]
            v = V[:, i_lat, i_lon]
            w = W[:, i_lat, i_lon]

            # Create a Pandas DataFrame
            data_dict = {
                'U': u,
                'V': v,
                'W': w,
                'ALT': ALT
            }
            df_mod = pd.DataFrame(data_dict)
        else:
            df_mod = pd.read_pickle(winds_path + 'UVW_' + file_path.split('__')[-1])

        df_ret['modelmer'] = griddata(df_mod.ALT, df_mod.V, df_ret.retreZ)
        df_ret['modelzon'] = griddata(df_mod.ALT, df_mod.U, df_ret.retreZ)
        df_ret['modelver'] = griddata(df_mod.ALT, df_mod.W, df_ret.retreZ)

        ensemble_mean_list.append(df_ret)

    plt.plot(df_ret.modelyecef, df_ret.retreZ)
    plt.show()

    # Concatenate all dataframes along a new axis (3D concatenation)
    # axis=0 indicates that we concatenate along the rows
    ensemble_mean_3d = pd.concat(ensemble_mean_list, axis=0, ignore_index=True)

    # Calculate mean and standard deviation across the files for each altitude (retreZ)
    ensemble_mean = ensemble_mean_3d.groupby('retreZ').mean().reset_index()
    ensemble_std = ensemble_mean_3d.groupby('retreZ').std().reset_index()

    # Your original plotting code with modifications for the ensemble
    fig, ax = plt.subplots(1, 3, figsize=(10, 4), sharey=True)

    # Plotting code for the first subplot
    ax[0].plot(ensemble_mean['retreR'], ensemble_mean['retreZ'], color='black', label=r'$\rho_{ret}$')
    ax[0].plot(np.abs(np.exp(ensemble_mean['modelrho']) - ensemble_mean['retreR']), ensemble_mean['retreZ'],
               color='red', label='Residual')
    ax[0].set_xscale('log')
    ax[0].set_ylim([40, 300])
    # ax[0].set_xlim([1e-13, 1e-1])
    ax[0].legend(loc='best', handlelength=1)
    ax[0].set_ylabel('Altitude [km]')
    ax[0].set_xlabel(r'Density [kg m$^{-3}$]')
    ax[0].set_title(r'Retrieved $\rho_{ret}$')

    # Plotting code for the second subplot
    ax[1].plot(ensemble_mean['modelzon'], ensemble_mean['retreZ'], color='blue', label=r'$u_{mod}$')
    ax[1].plot(ensemble_mean['retreU'], ensemble_mean['retreZ'], color='cyan', label=r'$u_{ret}$')
    ax[1].plot(ensemble_mean['modelmer'], ensemble_mean['retreZ'], color='red', label=r'$v_{mod}$')
    ax[1].plot(ensemble_mean['retreV'], ensemble_mean['retreZ'], color='orange', label=r'$v_{ret}$')
    ax[1].set_xlim(-300, 300)
    ax[1].set_title(r'Winds $\vec{U} = (u,v)$')
    ax[1].set_xlabel(r'Winds velocity [ms$^{-1}$]')
    ax[1].legend(loc='best', handlelength=1)

    ###########
    # Fit a Gaussian distribution to mean_dev
    def gaussian(x, amplitude, mean, stddev):
        return amplitude * np.exp(-((x - mean) / stddev) ** 2 / 2)

    mean_dev = (1 / np.sqrt(2)) * ((ensemble_mean['modelzon'] - ensemble_mean['retreU']) ** 2 + \
                                   (ensemble_mean['modelmer'] - ensemble_mean['retreV']) ** 2) ** .5
    popt, _ = curve_fit(gaussian,
                        ensemble_mean['retreZ'],
                        mean_dev,
                        p0=[1, np.mean(ensemble_mean['retreZ']),
                            np.std(ensemble_mean['retreZ'])])

    # Plotting code for the third subplot
    ax[2].plot(mean_dev, ensemble_mean['retreZ'], color='blue',
               label=r'$|U_{mod}-U_{ret}|$' + '\n=%2.2f m/s' % (np.nanmean(mean_dev)))
    ax[2].plot(gaussian(ensemble_mean['retreZ'], *popt), ensemble_mean['retreZ'], color='red',
               label='Gaussian Fit\nAmplitude=%2.2f\nMean=%2.2f\nStdDev=%2.2f' % tuple(popt))

    ax[2].set_xlim(0, 40)
    ax[2].set_title('Error\n Deviation from model', fontsize=10)
    ax[2].set_xlabel(r'Residual winds [ms$^{-1}$]')
    ax[2].legend(loc='best', handlelength=1, fontsize=7)

    # Add text to the bottom right of ax[2]
    text = f"Estimated with {np.size(ens_files)} WACCM-X profiles"
    ax[2].text(1.05, .5, text, ha='center', va='center',rotation = -90, transform=ax[2].transAxes)

    # Add grid to all subplots
    for a in ax:
        a.grid()

    # Adjust subplot spacing
    plt.subplots_adjust(wspace=0.0, hspace=0.0)

    # Save or show the plot
    plt.savefig(plot_path+'Retrieved.png', dpi=300, format='png',
                bbox_inches='tight', pad_inches=0, facecolor='white', edgecolor=None)
    plt.show()


def drag_plot(add_modified_plot=False):
    if sys.platform == 'linux' or sys.platform == 'linux2':
        #Linux system:
        plot_path = '/disks/dsrg1/Hailstorm/figures/paperFigures/'
    elif sys.platform == 'darwin':
        #MacOS system:
        plot_path = '/Users/mesqur1/Documents/Science/Papers&Abstracts/Hailstorm/'
    else:
        #Other system, probably windows?
        #TODO: fix this for repo raise error if running in windows:
        plot_path = '/disks/dsrg1/Hailstorm/figures/paperFigures/'

    MachNumber = np.linspace(0, 6, 100)
    ReynoldsNumber = np.logspace(-10, 6, num=200)
    X, Y = np.meshgrid(np.log(ReynoldsNumber), MachNumber)  # Switched X and Y
    CoefficientOfDrag = np.zeros_like(X)

    for i in range(np.shape(CoefficientOfDrag)[1]):
        for j in range(np.shape(CoefficientOfDrag)[0]):
            CoefficientOfDrag[j, i] = DragCoeff(ReynoldsNumber[i], MachNumber[j], T=280, TW=280)

    # Clip values above 5 to ensure they are capped at 5
    Z = np.clip(CoefficientOfDrag, 0, 5)

    nCd = Z.shape
    randomCd = np.random.uniform(0.5, 1.5, nCd)
    # print('Random uncertainty on Cd active...')
    Z_mod = Z * randomCd

    # Set up linear normalization for the colorbar
    norm = Normalize(vmin=1, vmax=np.nanmax(Z))
    if add_modified_plot:
        # Set up linear normalization for the colorbar
        norm_mod = Normalize(vmin=1, vmax=np.nanmax(Z_mod))

        # Create a figure with two subplots
        fig, ax = create_figure(textwidth=0.5, subplots=(2, 1), sharex=True)

        # Plotting with 'magma' colormap and linear normalization for Z
        pcm1 = ax[0].pcolormesh(X, Y, Z, cmap='magma', norm=norm)
        ax[0].set_xlim(0, np.log(1e6))  # Adjusted the limits for X-axis
        ax[0].set_ylim(0, 4)
        ax[0].set_ylabel('Mach Number', fontsize=9)
        ax[0].set_title('Coefficient of Drag ($C_d$)', fontsize=9)

        # Plotting with 'magma' colormap and linear normalization for Z_mod
        pcm2 = ax[1].pcolormesh(X, Y, Z_mod, cmap='magma', norm=norm_mod)
        ax[1].set_xlim(0, np.log(1e6))  # Adjusted the limits for X-axis
        ax[1].set_ylim(0, 4)
        ax[1].set_xlabel('Log(Reynolds Number)', fontsize=9)
        ax[1].set_ylabel('Mach Number', fontsize=9)

        # Adding colorbar for Z
        cbar1 = fig.colorbar(pcm1, ax=ax[0])
        cbar1.set_label(r'$C_d$', fontsize=9)

        # Adding colorbar for Z_mod
        cbar2 = fig.colorbar(pcm2, ax=ax[1])
        cbar2.set_label(r'Modified $C_d$', fontsize=9)

        # Adjust subplot spacing
        plt.savefig(plot_path+'CoeffDrag_Mod.png', dpi=300,
                    format='png', facecolor='white', edgecolor=None)
    else:
        # Create a figure with one subplot
        fig, ax = create_figure(textwidth=0.5, subplots=(1, 1))

        # Plotting with 'magma' colormap and linear normalization for Z
        pcm = ax.pcolormesh(X, Y, Z, cmap='magma', norm=norm)
        ax.set_xlim(0, np.log(1e6))  # Adjusted the limits for X-axis
        ax.set_ylim(0, 4)
        ax.set_xlabel('Log(Reynolds Number)', fontsize=9)
        ax.set_ylabel('Mach Number', fontsize=9)
        ax.set_title('Coefficient of Drag ($C_d$)', fontsize=9)

        # Adding colorbar for Z
        cbar = fig.colorbar(pcm, ax=ax)
        cbar.set_label(r'$C_d$', fontsize=9)

        # Save the figure as Coeff_Drag_NoMod.png
        plt.savefig(plot_path+'CoeffDrag_NoMod.png', dpi=300,
                    bbox_inches='tight', format='png', facecolor='white', edgecolor=None)

    plt.show()


# Example usage

# drag_plot(add_modified_plot = False)
# drag_plot(add_modified_plot = True)

ensemble_plots()

# Example usage
