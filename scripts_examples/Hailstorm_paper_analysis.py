
import argparse

def read_nth_pickle(arg, folder_path):
    # Use glob to get all pickle files in the folder
    pickle_files = np.sort(glob.glob(os.path.join(folder_path, '*.pkl')))

    # Check if arg is within the valid range
    if arg < 0 or arg >= len(pickle_files):
        raise ValueError("Invalid value of arg. It should be within the range [0, {}]".format(len(pickle_files) - 1))

    # Read the argth pickle file into a DataFrame
    nth_df = pd.read_pickle(pickle_files[arg])

    return nth_df, pickle_files[arg]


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

import warnings
# Suppress all warnings
warnings.filterwarnings("ignore")

import pandas as pd
import os
import glob
import numpy as np

import importlib
from datetime import datetime,timedelta

from scipy import integrate, optimize
from scipy.interpolate import griddata

import matplotlib.pyplot as plt
print('Hey Ryan', flush = True)
try:
    from src.sphere import Spheresim, Spherecluster, calc_noisy_position
    from src.rocket_loader import ramSpheres, rocketTrajSim, getSphereV0
    import src.inversion
    importlib.reload(src.inversion)
    from src.inversion import get_sphere_target_vector, get_sphere_target_function, get_full_target_function, \
        get_wind_measurements, retrieve_profile_with_diagnostics, diagnostics_df_to_legacy_sphset
except ImportError:
    # Handle ImportError or ModuleNotFoundError
    from HailStorm.src.sphere import Spheresim, Spherecluster, calc_noisy_position
    from HailStorm.src.rocket_loader import ramSpheres, rocketTrajSim, getSphereV0
    import HailStorm.src.inversion
    importlib.reload(HailStorm.src.inversion)
    from HailStorm.src.inversion import get_sphere_target_vector, get_sphere_target_function, get_full_target_function, \
        get_wind_measurements, retrieve_profile_with_diagnostics, diagnostics_df_to_legacy_sphset
    
def set_size(width, fraction=1):
    """Set figure dimensions to avoid scaling in LaTeX.

    Parameters
    ----------
    width: float
            Document textwidth or columnwidth in pts
    fraction: float, optional
            Fraction of the width which you wish the figure to occupy

    Returns
    -------
    fig_dim: tuple
            Dimensions of figure in inches
    """
    # Width of figure (in pts)
    fig_width_pt = width * fraction

    # Convert from pt to inches
    inches_per_pt = 1 / 72.27

    # Golden ratio to set aesthetic figure height
    # https://disq.us/p/2940ij3
    golden_ratio = (5**.5 - 1) / 2

    # Figure width in inches
    fig_width_in = fig_width_pt * inches_per_pt
    # Figure height in inches
    fig_height_in = fig_width_in * golden_ratio

    fig_dim = (fig_width_in, fig_height_in)

    return fig_dim

# def read_super_soaker(index = 0):
#     # Define the file path and list of files
#     supersoakerfile = '/Users/mesqur1/Desktop/Programs/AdvectionPaper/TMA_Profiles_NEW/'
#     supersoakerfiles = ['Po180126-1412-1.vel',
#                         'Po180126-1416-1.vel',
#                         'Po180126-1449-1.vel',
#                         'Po180126-1452-1.vel']
#
#     # Check if the input index is valid
#     if 0 <= index <= 3:
#         filename = supersoakerfiles[index]
#     else:
#         print("Invalid index. Defaulting to index 0.")
#         filename = supersoakerfiles[0]
#
#     # Define the header rows to skip
#     skiprows = 9  # Skip the first 9 rows
#
#     # Read the file into a DataFrame, specifying column names
#     df = pd.read_csv(supersoakerfile + filename, sep=r'\s+', header=None, skiprows=skiprows,
#                      names=['Alt(km)', 'u(m/s)', 'v(m/s)', 'uerr(m/s)', 'verr(m/s)'])
#
#     # Drop rows where any value is -9999.0
#     df = df[(df != -9999.0).all(1)]
#
#     # Reset the index of the resulting DataFrame
#     df.reset_index(drop=True, inplace=True)
#
#     return df
def Wprof_calc(altitude):
    # Define the parameters
    min_altitude = np.min(altitude)
    max_altitude = np.max(altitude)
    amplitude = (max_altitude - min_altitude) / 2
    mean_altitude = (max_altitude + min_altitude) / 2
    wavelength = (max_altitude - min_altitude) / 3  # 3 full wave periods

    # Create the sinusoidal function
    w = amplitude * np.sin(2 * np.pi / wavelength * (altitude - mean_altitude)) + (amplitude + min_altitude)

    return w
def get_now():
    # Get the current date and time
    current_datetime = datetime.now()

    # Format the datetime as a string
    formatted_datetime = current_datetime.strftime("%Y-%m-%d %H:%M:%S")

    # Print the formatted datetime
    return formatted_datetime
def loadSpheres(z0,maxalt,upleg = True, plots = False,uncertainty_m = 10.,window_npts = 101,
                ej_speed_km_s = .0025, useRam = True,samplingrate = 100,
                constantOrNot = 'constant_winds', diags = False,landinglat = 67.53845,
                ensambleq = False, datetime0 = datetime(2017,3,2,5,47,0),
                drag_model='all_regime',
                differentiation_method='gradient',
                noise_model='ar1',
                noise_ar1_phi=0.95,
                anisotropy_xyz=(1.0, 1.0, 1.0),
                dropout_windows=None,
                timestamp_jitter_std_s=0.0,
                sphere_mass_scale=1.0,
                sphere_radius_scale=1.0):

    lataltc,latlonc,rlat,rlon,ralt,fitlat,fitlon,fitalt = ramSpheres(z0,maxalt,landinglat = landinglat,
                                                                     upleg = upleg, plots = plots)
    
    print('Loading Spheres',get_now(), flush = True)


    if useRam:
        print('Using ram vel',get_now(), flush = True)
        alt_km0s,gdlat0s,glon0s = [fitalt[0],fitalt[0]],[fitlat[0],fitlat[0]],[fitlon[0],fitlon[0]]
        ramspeed_km_s = 1.
        v01 = getSphereV0(z0,maxalt,
                ramspeed_km_s=ramspeed_km_s,
                ej_speed_km_s=ej_speed_km_s,
                landinglat = landinglat,
                upleg=True,
                fakeshiftlat=0.,
                rotate_ramvec_upward_angle=0.,
                spinfreq=0.,
                dt_since_z0=0.,
                payloadax_string='x')#getSphereV0(fitlat,fitlon,fitalt,vel_enu0s[0],rocram = 1000)

        v02 = getSphereV0(z0,maxalt,
                ramspeed_km_s=ramspeed_km_s,
                ej_speed_km_s=-ej_speed_km_s,
                landinglat = landinglat,
                upleg=True,
                fakeshiftlat=0.,
                rotate_ramvec_upward_angle=0.,
                spinfreq=0.,
                dt_since_z0=0.,
                payloadax_string='x')

#         vel_enu0s = [np.array([10,0,0]),-np.array([10,0,0])]
#         v01_old = getSphereV0_old(fitlat,fitlon,fitalt,vel_enu0s[0],rocram = 1000)
#         v02_old = getSphereV0_old(fitlat,fitlon,fitalt,vel_enu0s[1],rocram = 1000)
#         vel_enu0s_old = [v01_old,v02_old]
        vel_enu0s = [v01,v02]
    else:
        alt_km0s,gdlat0s,glon0s = [200,202],[0,0.05],[0,0.05]

#     print('old',vel_enu0s_old)

#     print('new',vel_enu0s)
    # Length of simulation and timestep (in seconds!)
    tstart,tend,h = 0,1200.,1.

    # Datum sphere, Wu et al (2020) [http://dx.doi.org/10.3390/atmos11121312]
    sphereprops = [dict(M = 1., # kg
                    radius = .5),#m
               dict(M = 2., # kg
                    radius = .5)]
    for sp in sphereprops:
        sp['M'] = float(sp['M']) * float(sphere_mass_scale)
        sp['radius'] = float(sp['radius']) * float(sphere_radius_scale)

    get_debug_vars = True

    HWMparams = None # Parameters for HWM model (if we ever implement it)
    sunlightparams = None # Parameters for sunlight (for modeling how sunlight affects the sphere's temperature)
    print(f'alt_km0s = {alt_km0s}',get_now(), flush = True)
    nsph = len(alt_km0s)
    sphs = []
    for i in range(nsph):
        alt_km0 = alt_km0s[i]
        gdlat0 = gdlat0s[i]
        glon0 = glon0s[i]
        vel_enu0 = vel_enu0s[i]
        sphereprop = sphereprops[i]

        if (isinstance(ensambleq, pd.DataFrame)):
            ensamble = ensambleq
        elif (ensambleq == 'SS_HWM'):
            ensamble = ensambleq
        # elif ensambleq:
        #     df = read_super_soaker(index = 0)
        #
        #     UProf = df['u(m/s)'].values#        v(m/s)  uerr(m/s)  verr(m/s)
        #     Vprof = df['v(m/s)'].values
        #     Hprof = df['Alt(km)'].values
        #     Wprof = Wprof_calc(Hprof)
        #     ensamble = [UProf, Vprof, Wprof, Hprof]
        else:
            ensamble = None

        sph = Spheresim(alt_km0,gdlat0,glon0,
                        vel_enu0,
                        datetime0,
                        timestep=h,
                        tstart=tstart,
                        min_gcaltitude_km = 10,
                        tend=tend,
                        use_neutralwindfunc=constantOrNot,#get_neutral_wind or constant_winds
                        use_atmosmodelfunc='get_atmos_model_with_profile',
                        spheremass=sphereprop['M'],
                        sphereradius=sphereprop['radius'],
                        get_debug_vars=True,
                        neutralwindf_parmdict=dict(ensamble=ensamble, profile_blend_km=30.0),
                        atmosmodelf_parmdict=dict(ensamble=ensamble, profile_blend_km=30.0),
                        forward_model = True,
                        Cd_modified = True,
                        drag_model = drag_model)
        # Solve equations of motion
        sph.run()
        # Get noisy position,velocity, acceleration

        dt_new = 1./samplingrate #default sampling rate for the position is 300 Hz

        sph.resample_result_and_calc_noisy_position(
            dt_new,
            window_npts,
            uncertainty_m=uncertainty_m,
            differentiation_method=differentiation_method,
            noise_model=noise_model,
            noise_ar1_phi=noise_ar1_phi,
            anisotropy_xyz=anisotropy_xyz,
            dropout_windows=dropout_windows,
            timestamp_jitter_std_s=timestamp_jitter_std_s,
        )

        sphs.append(sph)
    if diags:
        print(sph.result.columns)
        plt.plot(sph.result.Wwind,sph.result.h_km, label = 'Wwind - Vertical')
        plt.plot(sph.result.Uwind,sph.result.h_km, label = 'Uwind - Zonal')
        plt.plot(sph.result.Vwind,sph.result.h_km, label = 'Vwind - Meridional')

        plt.title('Defining winds as - neutralwindfunc(T,h_km,gdlat,glon) ')
        plt.xlabel('Wind [m/s]')
        plt.ylabel('Altitude [km]')
        plt.legend()
        plt.ylim(0,200)

        if sys.platform == 'linux' or sys.platform == 'linux2':
            # Linux system:
            diagoutpath = "/disks/dsrg1/Hailstorm/figures/diag/"
        elif sys.platform == 'darwin':
            # MacOS system:
            diagoutpath = "/Users/mesqur1/Desktop/FIGURES/low/"
        else:
            # TODO: SAME AS WINDOWS FOLDER STRUCTURE AS BEFORE. RAISE ERROR
            diagoutpath = "/Users/mesqur1/Desktop/FIGURES/low/"

        plt.savefig(diagoutpath+'/WindsFunc_'+constantOrNot+'.png',
                    bbox_to_anchor = 'tight',
                    format='png',
                    facecolor='white', edgecolor=None)
        plt.show()
    return sphs

def get_sph_set(df,
               altofrelease = [220, 240, 260, 280, 300, 310, 320, 330, 340, 350],
               maxalt=400.,  # km apogee altitude
               # upleg = True,  # to release in the upleg
               # plots = False,  # to make diagnostic plots
               landinglat = 67.5,
               **load_kwargs):

    ensamble = df
    spheres = []
    for z0 in altofrelease:
        # lataltc, latlonc, rlat, rlon, ralt, fitlat, fitlon, fitalt = ramSpheres(z0,
        #                                                                         maxalt,
        #                                                                         landinglat=landinglat,
        #                                                                         upleg=upleg,
        #                                                                         plots=plots)
        # sphvel = np.array([10, 0, 0])  # m/s

        sphs = loadSpheres(z0, maxalt, upleg=True, plots=False, uncertainty_m=50., window_npts=101,
                           ej_speed_km_s=.0025, useRam=True, samplingrate=100,
                           constantOrNot='get_neutral_wind', diags=False, landinglat=landinglat,
                           ensambleq=ensamble, datetime0=datetime(2018, 1, 26, 5, 49, 0),
                           **load_kwargs)

        spheres.append(sphs)
    return np.array(spheres)

def optimize_sphset_with_diagnostics(constornot, spheres, drag_model='all_regime'):
    """
    Retrieval pipeline with per-altitude diagnostics.

    Returns
    -------
    tuple
        (legacy_sphset_array, diagnostics_dataframe)
    """
    sphset = []
    diag_frames = []
    spheres = np.array(spheres)
    for i in range(np.shape(spheres)[0]):
        try:
            sph0 = spheres[i, 0]
            sph1 = spheres[i, 1]
        except:
            sph0 = spheres[0]
            sph1 = spheres[1]

        diag_df = retrieve_profile_with_diagnostics(
            [sph0, sph1],
            constornot=constornot,
            altitudes_km=np.arange(300, 40, -1),
            k=0.5,
            use_log10_rho=False,
            method='Nelder-Mead',
            tol=1e-3,
            maxfev=10000,
            drag_model=drag_model,
        )
        diag_df["release_idx"] = int(i)
        diag_frames.append(diag_df)
        sphset.append(diagnostics_df_to_legacy_sphset(diag_df))

    return np.array(sphset), pd.concat(diag_frames, axis=0, ignore_index=True)


def optimize_sphset(constornot, spheres, drag_model='all_regime'):
    """
    Legacy-compatible retrieval API. Returns only sphset array.
    """
    sphset, _ = optimize_sphset_with_diagnostics(constornot, spheres, drag_model=drag_model)
    return sphset


def optimize_sphset_diagnostics_only(constornot, spheres, drag_model='all_regime'):
    """
    Convenience API to access only diagnostics DataFrame.
    """
    _, diag_df = optimize_sphset_with_diagnostics(constornot, spheres, drag_model=drag_model)
    return diag_df


def _legacy_optimize_sphset_reference(constornot, spheres):
    """
    Preserved legacy implementation for reference and regression checks.
    """
    sphset = []
    spheres = np.array(spheres)
    for i in range(np.shape(spheres)[0]):
        try:
            sph0 = spheres[i, 0]
            sph1 = spheres[i, 1]
        except:
            sph0 = spheres[0]
            sph1 = spheres[1]

        sphs = [sph0, sph1]
        sphsetaux = []

        for wantalt in np.arange(300, 40, -1):
            k = 0.5
            ks = [k, 1 - k]

            def get_time_index_for_altitude(sph, wantalt):
                checkem = np.argsort(np.abs(sph.result['h_km'].values - wantalt))
                return checkem[0]

            t_is = [get_time_index_for_altitude(sph, wantalt) for sph in sphs]

            rho0 = 0
            wU0 = -40 if constornot == 'constant_winds' else 0

            Jfull = get_full_target_function(sphs, ks, t_is, retrieve_wU=True, use_log10_rho=False)

            A = optimize.minimize(Jfull, np.array([rho0, wU0]), args=(), method='Nelder-Mead', tol=1e-3, options={'maxfev': 10000})
            rho0, wU0 = A.x[0], A.x[1]

            rho0, wE0_1, wN0_1, wU0 = get_wind_measurements(sph0, t_is[0], rho0, wU0)
            rho0, wE0_2, wN0_2, wU0 = get_wind_measurements(sph1, t_is[1], rho0, wU0)

            sphsetaux.append([wantalt, rho0, wE0_1, wN0_1, wE0_2, wN0_2, wU0])

        sphset.append(sphsetaux)
    return np.array(sphset)

def get_output_df(samp_spheres, retr_spheres, retr_diag_df=None):

    try:
        modelalt = np.array(samp_spheres[0, 1].result.h_km)
        modelzon = np.array(samp_spheres[0, 1].result.velE)
        modelmer = np.array(samp_spheres[0, 1].result.velN)
        modelver = np.array(samp_spheres[0, 1].result.velU)
        modelrho = np.array(samp_spheres[0, 1].result.rho)
        modelT_atmos = np.array(samp_spheres[0, 1].result.T_atmos)
        modelT_sphere = np.array(samp_spheres[0, 1].result.T_sphere)
        modelaccel_E = np.array(samp_spheres[0, 1].result.accel_E)
        modelaccel_N = np.array(samp_spheres[0, 1].result.accel_N)
        modelaccel_U = np.array(samp_spheres[0, 1].result.accel_U)
        modelaccel_dragE = np.array(samp_spheres[0, 1].result.accel_dragE)
        modelaccel_dragN = np.array(samp_spheres[0, 1].result.accel_dragN)
        modelaccel_dragU = np.array(samp_spheres[0, 1].result.accel_dragU)
        modelaccel_gravityE = np.array(samp_spheres[0, 1].result.accel_gravityE)
        modelaccel_gravityN = np.array(samp_spheres[0, 1].result.accel_gravityN)
        modelaccel_gravityU = np.array(samp_spheres[0, 1].result.accel_gravityU)
        modelaccel_buoyancyE = np.array(samp_spheres[0, 1].result.accel_buoyancyE)
        modelaccel_buoyancyN = np.array(samp_spheres[0, 1].result.accel_buoyancyN)
        modelaccel_buoyancyU = np.array(samp_spheres[0, 1].result.accel_buoyancyU)
        modelaccel_coriolisE = np.array(samp_spheres[0, 1].result.accel_coriolisE)
        modelaccel_coriolisN = np.array(samp_spheres[0, 1].result.accel_coriolisN)
        modelaccel_coriolisU = np.array(samp_spheres[0, 1].result.accel_coriolisU)
        modelxecef = np.array(samp_spheres[0, 1].result.xecef)
        modelyecef = np.array(samp_spheres[0, 1].result.yecef)
        modelzecef = np.array(samp_spheres[0, 1].result.zecef)
    except:
        modelalt = np.array(samp_spheres[0].result.h_km)
        modelzon = np.array(samp_spheres[0].result.velE)
        modelmer = np.array(samp_spheres[0].result.velN)
        modelver = np.array(samp_spheres[0].result.velU)
        modelrho = np.array(samp_spheres[0].result.rho)
        modelT_atmos = np.array(samp_spheres[0].result.T_atmos)
        modelT_sphere = np.array(samp_spheres[0].result.T_sphere)
        modelaccel_E = np.array(samp_spheres[0].result.accel_E)
        modelaccel_N = np.array(samp_spheres[0].result.accel_N)
        modelaccel_U = np.array(samp_spheres[0].result.accel_U)
        modelaccel_dragE = np.array(samp_spheres[0].result.accel_dragE)
        modelaccel_dragN = np.array(samp_spheres[0].result.accel_dragN)
        modelaccel_dragU = np.array(samp_spheres[0].result.accel_dragU)
        modelaccel_gravityE = np.array(samp_spheres[0].result.accel_gravityE)
        modelaccel_gravityN = np.array(samp_spheres[0].result.accel_gravityN)
        modelaccel_gravityU = np.array(samp_spheres[0].result.accel_gravityU)
        modelaccel_buoyancyE = np.array(samp_spheres[0].result.accel_buoyancyE)
        modelaccel_buoyancyN = np.array(samp_spheres[0].result.accel_buoyancyN)
        modelaccel_buoyancyU = np.array(samp_spheres[0].result.accel_buoyancyU)
        modelaccel_coriolisE = np.array(samp_spheres[0].result.accel_coriolisE)
        modelaccel_coriolisN = np.array(samp_spheres[0].result.accel_coriolisN)
        modelaccel_coriolisU = np.array(samp_spheres[0].result.accel_coriolisU)
        modelxecef = np.array(samp_spheres[0].result.xecef)
        modelyecef = np.array(samp_spheres[0].result.yecef)
        modelzecef = np.array(samp_spheres[0].result.zecef)

    modelalt_short = modelalt[np.where(modelalt < 300)[0]]

    retreZ = np.array(retr_spheres)[0, :, 0]
    retreR = np.array(retr_spheres)[0, :, 1]
    retreU = np.array(retr_spheres)[0, :, 2]
    retreV = np.array(retr_spheres)[0, :, 3]
    retreU0= np.array(retr_spheres)[0, :, 4]
    retreV0= np.array(retr_spheres)[0, :, 5]
    retreW = np.array(retr_spheres)[0, :, 6]

    # List of variables
    variables = [
        'modelzon', 'modelmer', 'modelver',
        'modelrho', 'modelT_atmos', 'modelT_sphere', 'modelaccel_E',
        'modelaccel_N', 'modelaccel_U', 'modelaccel_dragE', 'modelaccel_dragN',
        'modelaccel_dragU', 'modelaccel_gravityE', 'modelaccel_gravityN',
        'modelaccel_gravityU', 'modelaccel_buoyancyE', 'modelaccel_buoyancyN',
        'modelaccel_buoyancyU', 'modelaccel_coriolisE', 'modelaccel_coriolisN',
        'modelaccel_coriolisU', 'modelxecef', 'modelyecef', 'modelzecef',
    ]
    # List of strings to check against
    retrieved_variables = ['retreZ', 'retreR', 'retreU', 'retreV', 'retreU0', 'retreV0', 'retreW']
    # Initialize a dictionary to store the results
    model_griddata = {}
    for var in retrieved_variables:
        model_griddata[var] = locals()[var]

    # Perform griddata for each variable
    for var in variables:
        # Get the original data
        original_data = locals()[var]
        original_data = original_data[np.where(modelalt < 300)[0]]

        # Perform griddata for modelrho in log format
        if var in retrieved_variables:
            model_griddata[var] = original_data
        elif var == 'modelrho':
            model_griddata[var] = griddata(modelalt_short, np.log(original_data), retreZ, method='linear')
        else:
            model_griddata[var] = griddata(modelalt_short, original_data, retreZ, method='linear')

    # Convert to DataFrame
    df_model_output = pd.DataFrame({var: model_griddata[var] for var in (retrieved_variables + variables)})

    if retr_diag_df is not None and len(retr_diag_df) > 0:
        diag_df = retr_diag_df.copy()
        if "release_idx" in diag_df.columns:
            diag_df = diag_df[diag_df["release_idx"] == 0].copy()
        merge_cols = [
            "alt_km",
            "optimizer_success",
            "optimizer_status",
            "optimizer_message",
            "optimizer_nfev",
            "optimizer_njev",
            "objective_value",
            "nonphysical_rho_flag",
            "near_singular_denominator_flag",
            "Au_s1",
            "Au_s2",
            "condition_number",
            "smallest_singular_value",
            "conditioning_class",
            "sample_t0_s",
            "sample_t1_s",
            "sample_dt_s",
            "separation_3d_m",
            "separation_horizontal_m",
            "separation_vertical_m",
        ]
        keep_cols = [c for c in merge_cols if c in diag_df.columns]
        if "alt_km" in keep_cols:
            diag_df = diag_df[keep_cols].rename(columns={"alt_km": "retreZ"})
            df_model_output = df_model_output.merge(diag_df, on="retreZ", how="left")

    return df_model_output

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read DataFrame from the argth pickle file.")
    parser.add_argument("--nth_min", default=0,
                        type=int, help="Index of the first pickle file to read")
    parser.add_argument("--nth_max", default=10,
                        type=int, help="Index of the last pickle file to read")
    if sys.platform == 'linux' or sys.platform == 'linux2':
        #Linux system:
        defaulf_folderpath = '/disks/dsrg1/Hailstorm/UVW_PKLs/'
        defaulf_outputpath = '/disks/dsrg1/Hailstorm/hailstone_pickle_files/'
    elif sys.platform == 'darwin':
        #MacOS system:
        defaulf_folderpath = '/Users/mesqur1/Desktop/WX/UVW_PKLs/'
        defaulf_outputpath = '/Users/mesqur1/Desktop/WX/OutputHailstones/'
    else:
        #Other system, probably windows?
        #TODO: fix this for repo raise error if running in windows:
        defaulf_folderpath = '/Users/mesqur1/Desktop/WX/UVW_PKLs/'
        defaulf_outputpath = '/Users/mesqur1/Desktop/WX/OutputHailstones/'

    parser.add_argument("--folder_path", default=defaulf_folderpath,
                        help="Path to the folder containing pickle files")
    parser.add_argument("--output_path", default=defaulf_outputpath,
                        help="Output folder to save Hailstone pickle files")

    args = parser.parse_args()
    alt_of_release = [300]
    max_alt = 400
    print(args.nth_min,args.nth_max,get_now(), flush = True)
    for i in range(args.nth_min,args.nth_max):
        print(f'Doing {i}-th neutral wind profile from WX!',get_now(), flush = True)

        nth_df, pickle_file = read_nth_pickle(i, args.folder_path)
        output_file = 'Hailstone_'+pickle_file.split('UVW')[-1]
        output_fold = args.output_path
        fulloutput = output_fold+output_file
        if os.path.exists(fulloutput):
            print(f"The file '{fulloutput}' exists. Skipped!", flush = True)
        else:
            # Check if the folder exists
            if not os.path.exists(output_fold):
                # Create the folder if it doesn't exist
                os.makedirs(output_fold)
                print(f"Folder '{output_fold}' created.",get_now(), flush = True)
            print(f"The file '{fulloutput}' Doesn't exist. Working on it!", flush = True)
            samp_spheres = get_sph_set(df = nth_df,altofrelease = alt_of_release,maxalt=max_alt)
            constornot = 'get_neutral_wind'
            retr_spheres, retr_diag_df = optimize_sphset_with_diagnostics(constornot, samp_spheres)
    
            df_model_output = get_output_df(samp_spheres=samp_spheres,
                                        retr_spheres=retr_spheres,
                                        retr_diag_df=retr_diag_df)

            df_model_output.to_pickle(fulloutput)
            print(f'Done with {i}-th neutral wind profile from WX!',get_now(), flush = True)
