import numpy as np
from datetime import datetime,timedelta
import pandas as pd
from scipy.signal import savgol_filter

from .gravity_buoyancy import gravity_force,buoyancy_force,j2_acceleration_spherical
from .drag import calculate_dragaccel_vector,Reynolds,Mach,DragCoeff
from .atmosphere import atmos_model_rho_and_T, get_neutral_wind, use_constantwinds, get_atmos_model_with_profile, _atmos_backend_rho_and_T

havepurehwmfunc = False
try:
    from .atmosphere import get_neutral_wind_purehwm
    havepurehwmfunc = True
except:
    # print("Couldn't get 'get_neutral_wind_purehwm'!")
    pass
from .eqs_of_motion import frdotdot, ftdotdot, fpdotdot, frdot, ftdot, fpdot, centrifugal_coriolis
from .geodesy import geoc2geod,geod2geoc,geodetic2geocentricXYZ,ECEFtoENUMatrix,geodetic2geocentriclat,ECEF2geodetic

from .vectors import vecmag
from .param_estimates import get_Yuan2017_rhoestimate

from .constants import RE,Omega  # Earth radius, rate of Earth's rotation
RE_m = RE*1000

DEFAULT_TSTEP = 0.2
DO_DEBUG_PRINT = False


def _summarize_profile_source(profile_source):
    summary = profile_source.attrs.get('source_summary')
    if summary:
        return str(summary)

    parts = []
    label = profile_source.attrs.get('source_label')
    if label:
        parts.append(str(label))

    if 'ALT' in profile_source.columns and len(profile_source) > 0:
        alt_vals = profile_source['ALT'].to_numpy(dtype=float)
        parts.append(f"alt {np.nanmin(alt_vals):.1f}-{np.nanmax(alt_vals):.1f} km")

    parts.append(f"{len(profile_source)} rows")
    return ', '.join(parts)


def _summarize_density_backend():
    name = getattr(_atmos_backend_rho_and_T, '__name__', '').lower()
    if 'msis' in name:
        return 'MSIS density/temperature'
    if 'dumb' in name:
        return 'fallback density/temperature model'
    return 'backend density/temperature model'


def _summarize_profile_backend_usage(wind_profile_source, atmos_profile_source):
    source_summary = _summarize_profile_source(wind_profile_source)
    if isinstance(atmos_profile_source, pd.DataFrame):
        return (
            f"Using file-based winds and density from {source_summary}; "
            f"blending to HWM winds and {_summarize_density_backend()} near/outside that altitude range"
        )
    return (
        f"Using file-based winds from {source_summary}; "
        f"blending to HWM winds near/outside that altitude range"
    )

class Spheresim(object):

    def __init__(self,alt_km0,gdlat0,glon0,
                 vel_enu0,
                 datetime0,
                 timestep=DEFAULT_TSTEP,
                 tstart=0,
                 tend=1000,
                 min_gcaltitude_km=30,
                 spheremass=0.28,  #
                 sphereradius=0.6,
                 use_neutralwindfunc='get_neutral_wind',
                 use_atmosmodelfunc='atmos_model_rho_and_T',
                 # neutralwindf_parmdict=dict(scalingU = 2.05,scalingV = 1.25, scalingW = 0.005, k = 0.1),
                 neutralwindf_parmdict=None,
                 atmosmodelf_parmdict=None,
                 get_debug_vars=True,
                 HWMparams=None,
                 sunlightparams=None,
                 forward_model = True,
                 Cd_modified = False,
                 cda_scale_factor=1.0,
                 include_j2=False,
                 drag_model='all_regime',
                 lift_coefficient=0.0,
                 lift_axis_spherical=(0.0, 0.0, 1.0),
                 force_model='standard',
                 verbose=True):
        """
        Simulate motion of a sphere in geocentric (r, theta, phi) coordinates, including centrifugal and Coriolis forces

        The simulation is performed via execution of member function Spheresim.run()

        Output is given in ENU (geodetic) coordinates (although see member functions get_gc_coords, get_ecef_coordinates, get_gd_coords, etc.)

        alt_km0       : Initial (geodetic) altitude [km]
        gdlat0        : Initial (geodetic) lat      [deg]
        glon0         : Initial lon (NOTE: geodlon == geoclon == geoglon)
        vel_enu0      : Initial velocity in geodetic ENU coordinates [m/s]

        datetime0     : datetime obj (needed for external model calculations, e.g., MSIS, HWM)
        timestep      : Simulation timestep         [s]
        spheremass    : Sphere mass                 [kg]
        sphereradius  : Sphere radius               [m]

        min_gcaltitude_km : Altitude (actually height above assumed spherical Earth) at which to stop simulation
        """

        # gdlat, height, X, Z = geoc2geod(theta, r, B_th, B_r)

        assert alt_km0>0,"Initial altitude must be greater than zero!"
        assert len(vel_enu0)==3,"ENU velocity vector (in m/s) must have three elements!"

        sphere = dict(mass=spheremass,
                      radius=sphereradius)
        sphere['V'] = 4/3*np.pi*sphere['radius']**3 # m^3
        sphere['A'] = np.pi*sphere['radius']**2 # m^2
        sphere['d'] = sphere['radius']*2

        h = timestep            # shorthand
        nsteps = int((tend-tstart)//h)+1

        self.result = None      # This gets created after we call self.run()
        self.result_old = None      # This gets created after we call self.resample_result_and_calc__noisy_position()
        self._altfuncs = None
        self._verbose = bool(verbose)

        if neutralwindf_parmdict is None:
            neutralwindf_parmdict = {}
        if atmosmodelf_parmdict is None:
            atmosmodelf_parmdict = {}

        if callable(use_neutralwindfunc):
            if self._verbose:
                print("Using custom neutral wind function ...")
            self._neutralwindf = use_neutralwindfunc
        elif (use_neutralwindfunc == 'constant_winds'):
            self._neutralwindf = use_constantwinds
        elif (use_neutralwindfunc == 'get_neutral_wind') or (use_neutralwindfunc is None):
            profile_source = neutralwindf_parmdict.get('ensamble')
            atmos_profile_source = atmosmodelf_parmdict.get('ensamble')
            if self._verbose:
                if isinstance(profile_source, pd.DataFrame):
                    print(_summarize_profile_backend_usage(profile_source, atmos_profile_source))
                elif profile_source == "SS_HWM":
                    print("Using SS_HWM profile-blended neutral wind")
                else:
                    print("Using HWM + Rafael's mods for neutral wind")
            self._neutralwindf = get_neutral_wind
        # if (use_neutralwindfunc == 'get_neutral_wind_purehwm') and havepurehwmfunc:
        #     print("Using pure HWM for neutral wind!")
        #     self._neutralwindf = get_neutral_wind_purehwm
        # else:
        #     print("Using modified HWM for neutral wind!")
        # self._neutralwindf = get_neutral_wind

        if callable(use_atmosmodelfunc):
            self._atmosmodelf = use_atmosmodelfunc
        elif (use_atmosmodelfunc == 'get_atmos_model_with_profile'):
            self._atmosmodelf = get_atmos_model_with_profile
        elif (use_atmosmodelfunc == 'atmos_model_rho_and_T') or (use_atmosmodelfunc is None):
            self._atmosmodelf = atmos_model_rho_and_T
        else:
            self._atmosmodelf = atmos_model_rho_and_T

        self._neutralwindf_parmdict = neutralwindf_parmdict
        self._atmosmodelf_parmdict = atmosmodelf_parmdict


        self.initparms = dict(alt_km=alt_km0,
                              gdlat=gdlat0,
                              glon=glon0,
                              vel_enu=vel_enu0,
                              date=datetime0,
                              tstep=h,
                              tstart=tstart,
                              tend=tend,
                              min_gcaltitude_km=min_gcaltitude_km,
                              nsteps=nsteps,
                              sphere=sphere,
                              sunlightparams=sunlightparams,
                              get_debug_vars=get_debug_vars,
                              forward_model = forward_model,
                              Cd_modified = Cd_modified,
                              cda_scale_factor=float(cda_scale_factor),
                              include_j2=bool(include_j2),
                              drag_model = drag_model,
                              lift_coefficient=float(lift_coefficient),
                              lift_axis_spherical=tuple(lift_axis_spherical),
                              force_model=str(force_model))

    def solve(self):

        print("Spheresim.solve() is deprecated! Use Spheresim.run() instead")
        self.run()

    def run(self, verbose=None):
        verbose = self._verbose if verbose is None else bool(verbose)

        parm = self.initparms
        N = parm['nsteps']
        h = parm['tstep']
        min_gcaltitude_m = parm['min_gcaltitude_km']*1000
        get_debug = parm['get_debug_vars']

        get_neutral_windf = lambda T,h_km,gdlat,glon: self._neutralwindf(T,h_km,gdlat,glon,**self._neutralwindf_parmdict)
        get_atmos_modelf = lambda T,h_km,gdlat,glon: self._atmosmodelf(T,h_km,gdlat,glon,**self._atmosmodelf_parmdict)



        # Convert initial (geodetic) lat, altitude, and velocity components to geocentric
        theta0, r0_km, vtheta0, vr0 = geod2geoc(parm['gdlat'], parm['alt_km'],
                                             parm['vel_enu'][1], -parm['vel_enu'][2])

        r0,t0,p0 = r0_km*1000,np.deg2rad(theta0),np.deg2rad(parm['glon'])
        # vr0,vt0,vp0 = parm['vel_enu'][2],-parm['vel_enu'][1],parm['vel_enu'][0]
        vr0,vt0,vp0 = vr0,vtheta0,parm['vel_enu'][0]

        DeltaTs = np.arange(parm['tstart'],parm['tend']+h,h)
        htd = timedelta(seconds=h)      # "h timedelta"
        htd2 = timedelta(seconds=h/2)      # "h timedelta half"

        datetimes = [parm['date']+htd*i for i in range(N)]

        # Make empty arrays to hold model output
        rarr,tarr,parr = np.zeros(N),np.zeros(N),np.zeros(N)
        rdotarr,tdotarr,pdotarr = np.zeros(N),np.zeros(N),np.zeros(N)
        rvelarr,tvelarr,pvelarr = np.zeros(N),np.zeros(N),np.zeros(N)

        if get_debug:
            altarr = np.zeros(N)
            rhoarr = np.zeros(N)
            vneutr_sph_arr = np.zeros((N,3))
            T_atmosarr = np.zeros(N)
            T_spherearr = np.zeros(N)
            gravarr = np.zeros(N)
            buoyarr = np.zeros(N)
            dragrarr = np.zeros(N)
            dragtarr = np.zeros(N)
            dragparr = np.zeros(N)
            ccrarr = np.zeros(N)  # 'cc' = 'centrifugal, coriolis'
            cctarr = np.zeros(N)
            ccparr = np.zeros(N)
            j2rarr = np.zeros(N)
            j2tarr = np.zeros(N)
            j2parr = np.zeros(N)

        # Load in initial values
        rarr[0] = r0
        tarr[0] = t0
        parr[0] = p0

        rdotarr[0] = vr0
        tdotarr[0] = vt0/r0
        pdotarr[0] = vp0/r0/np.sin(t0)

        if DO_DEBUG_PRINT:
            print("rarr[0],tarr[0],parr[0],rdotarr[0],tdotarr[0],pdotarr[0]:")
            print(rarr[0],tarr[0],parr[0],rdotarr[0],tdotarr[0],pdotarr[0])

        kveccoeffs = np.array([1.,2.,2.,1.])

        # breakpoint()

        ##################################################
        # MAIN LOOP
        i = 0
        while i < (N-1):

            if verbose and (i % 100) == 0:
                print(f"i = {i}, t = {i*h}")

            T = datetimes[i]
            dtsec = DeltaTs[i]
            r,t,p = rarr[i],tarr[i],parr[i]
            rdot,tdot,pdot = rdotarr[i],tdotarr[i],pdotarr[i]


            ####################
            # k1 vector
            rtpargs1 = (T,r,t,p,rdot,tdot,pdot)

            output1 = calculate_forces(*rtpargs1,parm['sphere'],
                                       get_atmos_modelf,
                                       get_neutral_windf,
                                       return_debug=get_debug,
                                       sunlightparams=parm['sunlightparams'],
                                       Cd_modified=parm['Cd_modified'],
                                       cda_scale_factor=parm.get('cda_scale_factor', 1.0),
                                       include_j2=parm.get('include_j2', False),
                                       drag_model=parm.get('drag_model', 'legacy'),
                                       lift_coefficient=parm.get('lift_coefficient', 0.0),
                                       lift_axis_spherical=parm.get('lift_axis_spherical', (0.0, 0.0, 1.0)),
                                       force_model=parm.get('force_model', 'standard'))#,
                                       # wind_func_parms = self._neutralwindf_parmdict)
            a_gravity_r1,a_buoyancy_r1,a_drag_vec1 = output1[0:3]
            a_drag_r1,a_drag_t1,a_drag_p1 = a_drag_vec1
            a_j2_r1,a_j2_t1,a_j2_p1 = output1[7]

            if get_debug:
                rhoarr[i],T_atmosarr[i],T_spherearr[i],vneutr_sph_arr[i,:] = output1[3:7]
                gravarr[i] = a_gravity_r1
                buoyarr[i] = a_buoyancy_r1
                dragrarr[i],dragtarr[i],dragparr[i] = a_drag_r1,a_drag_t1,a_drag_p1
                j2rarr[i],j2tarr[i],j2parr[i] = a_j2_r1,a_j2_t1,a_j2_p1

                ccrarr[i],cctarr[i],ccparr[i] = centrifugal_coriolis(*rtpargs1)

            a_gravandbuoyancy_r1 = a_gravity_r1+a_buoyancy_r1
            k1vec = np.array([frdot(*rtpargs1),
                              ftdot(*rtpargs1),
                              fpdot(*rtpargs1),
                              frdotdot(*rtpargs1,a_drag_r1+a_j2_r1,a_gravandbuoyancy_r1,Omega=Omega),
                              ftdotdot(*rtpargs1,a_drag_t1+a_j2_t1,Omega=Omega),
                              fpdotdot(*rtpargs1,a_drag_p1+a_j2_p1,Omega=Omega)])

            ####################
            # k2 vector
            rtpargs2 = (T+htd2,
                        r+h*k1vec[0]/2,t+h*k1vec[1]/2,p+h*k1vec[2]/2,
                        rdot+h*k1vec[3]/2,tdot+h*k1vec[4]/2,pdot+h*k1vec[5]/2)
            if i == 0 and DO_DEBUG_PRINT:
                print("rtpargs2:")
                print(rtpargs2)
            output2 = calculate_forces(*rtpargs2,parm['sphere'],
                                       get_atmos_modelf,
                                       get_neutral_windf,
                                       return_debug=False,
                                       sunlightparams=parm['sunlightparams'],
                                       Cd_modified=parm['Cd_modified'],
                                       cda_scale_factor=parm.get('cda_scale_factor', 1.0),
                                       include_j2=parm.get('include_j2', False),
                                       drag_model=parm.get('drag_model', 'legacy'),
                                       lift_coefficient=parm.get('lift_coefficient', 0.0),
                                       lift_axis_spherical=parm.get('lift_axis_spherical', (0.0, 0.0, 1.0)),
                                       force_model=parm.get('force_model', 'standard'))
            #
            # output2 = calculate_forces(*rtpargs1,parm['sphere'],
            #                            get_neutral_windf,
            #                            return_debug=False,
            #                            sunlightparams=parm['sunlightparams'],
            #                            wind_func_parms = self._neutralwindf_parmdict)
            a_gravity_r2,a_buoyancy_r2,a_drag_vec2 = output2[0:3]
            a_j2_r2,a_j2_t2,a_j2_p2 = output2[3]
            a_gravandbuoyancy_r2 = a_gravity_r2+a_buoyancy_r2
            a_drag_r2,a_drag_t2,a_drag_p2 = a_drag_vec2

            k2vec = np.array([frdot(*rtpargs2),
                              ftdot(*rtpargs2),
                              fpdot(*rtpargs2),
                              frdotdot(*rtpargs2,a_drag_r2+a_j2_r2,a_gravandbuoyancy_r2,Omega=Omega),
                              ftdotdot(*rtpargs2,a_drag_t2+a_j2_t2,Omega=Omega),
                              fpdotdot(*rtpargs2,a_drag_p2+a_j2_p2,Omega=Omega)])

            ####################
            # k3 vector
            rtpargs3 = (T+htd2,
                        r+h*k2vec[0]/2,t+h*k2vec[1]/2,p+h*k2vec[2]/2,
                        rdot+h*k2vec[3]/2,tdot+h*k2vec[4]/2,pdot+h*k2vec[5]/2)
            if i == 0 and DO_DEBUG_PRINT:
                print("rtpargs3:")
                print(rtpargs3)

            output3 = calculate_forces(*rtpargs3,parm['sphere'],
                                       get_atmos_modelf,
                                       get_neutral_windf,
                                       return_debug=False,
                                       sunlightparams=parm['sunlightparams'],
                                       Cd_modified=parm['Cd_modified'],
                                       cda_scale_factor=parm.get('cda_scale_factor', 1.0),
                                       include_j2=parm.get('include_j2', False),
                                       drag_model=parm.get('drag_model', 'legacy'),
                                       lift_coefficient=parm.get('lift_coefficient', 0.0),
                                       lift_axis_spherical=parm.get('lift_axis_spherical', (0.0, 0.0, 1.0)),
                                       force_model=parm.get('force_model', 'standard'))

            # output3 = calculate_forces(*rtpargs1,parm['sphere'],
            #                            get_neutral_windf,
            #                            return_debug=False,
            #                            sunlightparams=parm['sunlightparams'],
            #                            wind_func_parms = self._neutralwindf_parmdict)

            a_gravity_r3,a_buoyancy_r3,a_drag_vec3 = output3[0:3]
            a_j2_r3,a_j2_t3,a_j2_p3 = output3[3]
            a_gravandbuoyancy_r3 = a_gravity_r3+a_buoyancy_r3
            a_drag_r3,a_drag_t3,a_drag_p3 = a_drag_vec3

            k3vec = np.array([frdot(*rtpargs3),
                              ftdot(*rtpargs3),
                              fpdot(*rtpargs3),
                              frdotdot(*rtpargs3,a_drag_r3+a_j2_r3,a_gravandbuoyancy_r3,Omega=Omega),
                              ftdotdot(*rtpargs3,a_drag_t3+a_j2_t3,Omega=Omega),
                              fpdotdot(*rtpargs3,a_drag_p3+a_j2_p3,Omega=Omega)])

            ####################
            # k4 vector
            rtpargs4 = (T+htd,
                        r+h*k3vec[0],t+h*k3vec[1],p+h*k3vec[2],
                        rdot+h*k3vec[3],tdot+h*k3vec[4],pdot+h*k3vec[5])

            if i == 0 and DO_DEBUG_PRINT:
                print("rtpargs4:")
                print(rtpargs4)
            output4 = calculate_forces(*rtpargs4,parm['sphere'],
                                       get_atmos_modelf,
                                       get_neutral_windf,
                                       return_debug=False,
                                       sunlightparams=parm['sunlightparams'],
                                       Cd_modified=parm['Cd_modified'],
                                       cda_scale_factor=parm.get('cda_scale_factor', 1.0),
                                       include_j2=parm.get('include_j2', False),
                                       drag_model=parm.get('drag_model', 'legacy'),
                                       lift_coefficient=parm.get('lift_coefficient', 0.0),
                                       lift_axis_spherical=parm.get('lift_axis_spherical', (0.0, 0.0, 1.0)),
                                       force_model=parm.get('force_model', 'standard'))

            # output4 = calculate_forces(*rtpargs1,parm['sphere'],
            #                            get_neutral_windf,
            #                            return_debug=False,
            #                            sunlightparams=parm['sunlightparams'],
            #                            wind_func_parms = self._neutralwindf_parmdict)

            a_gravity_r4,a_buoyancy_r4,a_drag_vec4 = output4[0:3]
            a_j2_r4,a_j2_t4,a_j2_p4 = output4[3]
            a_gravandbuoyancy_r4 = a_gravity_r4+a_buoyancy_r4
            a_drag_r4,a_drag_t4,a_drag_p4 = a_drag_vec4

            k4vec = np.array([frdot(*rtpargs4),
                              ftdot(*rtpargs4),
                              fpdot(*rtpargs4),
                              frdotdot(*rtpargs4,a_drag_r4+a_j2_r4,a_gravandbuoyancy_r4,Omega=Omega),
                              ftdotdot(*rtpargs4,a_drag_t4+a_j2_t4,Omega=Omega),
                              fpdotdot(*rtpargs4,a_drag_p4+a_j2_p4,Omega=Omega)])


            ####################
            # Assemble 'em
            y = np.array([r,t,p,rdot,tdot,pdot])
            kvecs = np.vstack([k1vec,k2vec,k3vec,k4vec])
            rarr[i+1],tarr[i+1],parr[i+1],rdotarr[i+1],tdotarr[i+1],pdotarr[i+1] = y+np.sum(kvecs.T*kveccoeffs,axis=1)/6.*h

            if i == 0 and DO_DEBUG_PRINT:
                print(f"rarr[{i+1}],tarr[{i+1}],parr[{i+1}],rdotarr[{i+1}],tdotarr[{i+1}],pdotarr[{i+1}]:")
                print(rarr[i+1],tarr[i+1],parr[i+1],rdotarr[i+1],tdotarr[i+1],pdotarr[i+1])
                breakpoint()

            if rarr[i+1] <= (RE_m+min_gcaltitude_m):
                # print(f"Crashed into earth {dtsec-DeltaTs[0]:10.2f} s after ejection!")
                if verbose:
                    print(f"Reached {min_gcaltitude_m/1000:.1f}-km altitude {dtsec-DeltaTs[0]:10.2f} s after ejection!")

                break

            i+= 1

        tstop = DeltaTs[i]

        # Calc gravity and such, if requested, for last timestep
        if get_debug:
            rtpargsl = (datetimes[i],rarr[i],tarr[i],parr[i],rdotarr[i],tdotarr[i],pdotarr[i])

            outputl = calculate_forces(*rtpargsl,parm['sphere'],
                                       get_atmos_modelf,
                                       get_neutral_windf,
                                       return_debug=get_debug,
                                       sunlightparams=parm['sunlightparams'],
                                       Cd_modified=parm['Cd_modified'],
                                       cda_scale_factor=parm.get('cda_scale_factor', 1.0),
                                       include_j2=parm.get('include_j2', False),
                                       drag_model=parm.get('drag_model', 'legacy'),
                                       lift_coefficient=parm.get('lift_coefficient', 0.0),
                                       lift_axis_spherical=parm.get('lift_axis_spherical', (0.0, 0.0, 1.0)),
                                       force_model=parm.get('force_model', 'standard'))

            # outputl = calculate_forces(*rtpargs1,parm['sphere'],
            #                            get_neutral_windf,
            #                            return_debug=get_debug,
            #                            sunlightparams=parm['sunlightparams'],
            #                            wind_func_parms = self._neutralwindf_parmdict)

            a_gravity_rl,a_buoyancy_rl,a_drag_vecl = outputl[0:3]
            # a_gravandbuoyancy_rl = a_gravity_rl+a_buoyancy_rl
            a_drag_rl,a_drag_tl,a_drag_pl = a_drag_vecl
            a_j2_rl,a_j2_tl,a_j2_pl = outputl[7]

            ccrarr[i],cctarr[i],ccparr[i] = centrifugal_coriolis(*rtpargsl)

            rhoarr[i],T_atmosarr[i],T_spherearr[i],vneutr_sph_arr[i,:] = outputl[3:7]
            gravarr[i] = a_gravity_rl
            buoyarr[i] = a_buoyancy_rl
            dragrarr[i],dragtarr[i],dragparr[i] = a_drag_rl,a_drag_tl,a_drag_pl
            j2rarr[i],j2tarr[i],j2parr[i] = a_j2_rl,a_j2_tl,a_j2_pl

        # Exclude unused preallocated tail rows before coordinate conversion.
        # Passing their zero radii into geodesy produced avoidable divide-by-zero
        # warnings even though those rows were later discarded.
        ifin = slice(None,i+1)
        rarr_km = rarr[ifin]/1000
        tarr_deg = np.rad2deg(tarr[ifin])

        # Calculate latitude longitude
        gclat,gclon = 90-tarr_deg,np.rad2deg(parr)

        # Velocities in theta and phi direction
        tvel = rarr[ifin]*tdotarr[ifin]
        pvel = rarr[ifin]*np.sin(tarr[ifin])*pdotarr[ifin]

        # Convert geocentric to geodetic
        gdlat, h_km, velgd_N, velgd_D = geoc2geod(
            tarr_deg, rarr_km, tvel, rdotarr[ifin]
        )
        _, _, draggd_N, draggd_D = geoc2geod(tarr_deg, rarr_km, dragtarr[ifin], dragrarr[ifin])
        _, _, j2gd_N, j2gd_D = geoc2geod(tarr_deg, rarr_km, j2tarr[ifin], j2rarr[ifin])
        _, _, grav_N, grav_D = geoc2geod(tarr_deg, rarr_km, rarr[ifin]*0, gravarr[ifin])
        _, _, buoy_N, buoy_D = geoc2geod(tarr_deg, rarr_km, rarr[ifin]*0, buoyarr[ifin])
        _, _, vneutr_gd_N, vneutr_gd_D = geoc2geod(tarr_deg, rarr_km, vneutr_sph_arr[ifin,1], vneutr_sph_arr[ifin,0])

        _, _, cc_gd_N, cc_gd_D = geoc2geod(tarr_deg, rarr_km, cctarr[ifin], ccrarr[ifin])

        # For reference, velocity components in geocentric coords:
        # velgc_E = pvel
        # velgc_N = -tvel
        # velgc_U = rdotarr

        # Store results
        result = dict(t_elapsed=DeltaTs[ifin],
                      h_km=h_km[ifin],  # km
                      gdlat=gdlat[ifin],  # deg, geodetic coords
                      glon=gclon[ifin],   # deg, geographic coords (longitude is the same in geodetic and geocentric coords)
                      velE=pvel[ifin],    # m/s
                      velN=velgd_N[ifin],  # m/s
                      velU=-velgd_D[ifin])  # m/s

        self.result = pd.DataFrame(result,index=DeltaTs[ifin])

        if get_debug:
            self.result['rho'] = rhoarr[ifin]  # kg/m3
            self.result['T_atmos'] = T_atmosarr[ifin]  # K
            self.result['T_sphere'] = T_spherearr[ifin]  # K

            self.result['accel_dragE'] = dragparr[ifin]  # m/s^2
            self.result['accel_dragN'] = draggd_N[ifin]  # m/s^2
            self.result['accel_dragU'] = -draggd_D[ifin]  # m/s^2

            self.result['accel_j2E'] = j2parr[ifin]  # m/s^2
            self.result['accel_j2N'] = j2gd_N[ifin]  # m/s^2
            self.result['accel_j2U'] = -j2gd_D[ifin]  # m/s^2

            self.result['accel_gravityE'] = 0         # m/s^2
            self.result['accel_gravityN'] = grav_N[ifin]  # m/s^2
            self.result['accel_gravityU'] = -grav_D[ifin]  # m/s^2

            self.result['accel_buoyancyE'] = 0         # m/s^2
            self.result['accel_buoyancyN'] = buoy_N[ifin]  # m/s^2
            self.result['accel_buoyancyU'] = -buoy_D[ifin]  # m/s^2

            # NOTE: Coriolis PLUS centrifugal!!! (I think!)
            self.result['accel_coriolisE'] = ccparr[ifin]         # m/s^2
            self.result['accel_coriolisN'] = cc_gd_N[ifin]  # m/s^2
            self.result['accel_coriolisU'] = -cc_gd_D[ifin]  # m/s^2

            self.result['accel_E'] = self.result[['accel_dragE','accel_gravityE','accel_buoyancyE','accel_coriolisE','accel_j2E']].sum(axis=1)
            self.result['accel_N'] = self.result[['accel_dragN','accel_gravityN','accel_buoyancyN','accel_coriolisN','accel_j2N']].sum(axis=1)
            self.result['accel_U'] = self.result[['accel_dragU','accel_gravityU','accel_buoyancyU','accel_coriolisU','accel_j2U']].sum(axis=1)

            self.result['Uwind'] = vneutr_sph_arr[ifin,2]          # Eastward wind, m/s
            self.result['Vwind'] = vneutr_gd_N[ifin]               # Northward wind, m/s
            self.result['Wwind'] = -vneutr_gd_D[ifin]              # Upward wind, m/s

            # Reorder columns for niceness' sake
            cols = ['t_elapsed','h_km','gdlat','glon',
                    'velE','velN','velU',
                    'Uwind','Vwind','Wwind',
                    'rho','T_atmos','T_sphere',
                    'accel_E','accel_N','accel_U',
                    'accel_dragE','accel_dragN','accel_dragU',
                    'accel_gravityE','accel_gravityN','accel_gravityU',
                    'accel_buoyancyE','accel_buoyancyN','accel_buoyancyU',
                    'accel_coriolisE','accel_coriolisN','accel_coriolisU',
                    'accel_j2E','accel_j2N','accel_j2U']
            self.result = self.result[cols]

        # Calculated distance and average speed
        x = rarr[ifin]*np.sin(tarr[ifin])*np.cos(parr[ifin])
        y = rarr[ifin]*np.sin(tarr[ifin])*np.sin(parr[ifin])
        z = rarr[ifin]*np.cos(tarr[ifin])
        kmtraveled = np.sum(np.sqrt(np.diff(x)**2+np.diff(y)**2+np.diff(z)**2))/1000
        avgspeed = kmtraveled/(tstop-parm['tstart'])

        if verbose:
            print(f"Flight time      : {tstop-parm['tstart']:10.2f} s")
            print(f"Distance traveled: {kmtraveled:10.2f} km")
            print(f"Average speed    : {avgspeed:10.4f} km/s")

    def get_geod_velocity_vec(self):

        return np.vstack([self.result['velE'].values,
                          self.result['velN'].values,
                          self.result['velU'].values]).T

    def get_geod_relative_velocity_vec(self):
        """
        Get the velocity of the sphere in the reference frame of the neutral wind
        """

        return np.vstack([self.result['velE'].values-self.result['Uwind'].values,
                          self.result['velN'].values-self.result['Vwind'].values,
                          self.result['velU'].values-self.result['Wwind'].values]).T

    def get_geod_dragaccel_vec(self):

        return np.vstack([self.result['accel_dragE'].values,
                          self.result['accel_dragN'].values,
                          self.result['accel_dragU'].values]).T

    def get_dragcoeff(self):
        """
        Get the sphere drag coefficient
        """

        rho_atmos = self.result['rho'].values

        speedrel = vecmag(self.get_geod_relative_velocity_vec())
        sphere = self.initparms['sphere']
        T_atmos = self.result['T_atmos'].values
        T_sphere = self.result['T_sphere'].values

        ReyN = Reynolds(rho_atmos,speedrel,sphere['d'],T_atmos)
        Ma = Mach(speedrel,T_atmos)

        # Cd = DragCoeff(ReyN,Ma,
        #                T=T_atmos,
        #                TW=T_sphere)

        Cd = np.array([DragCoeff(Rey,M,T=Ta,TW=Ts) for Rey,M,Ta,Ts in zip(ReyN,Ma,T_atmos,T_sphere)])

        return Cd

    def get_ecef_coordinates(self):
        if 'xecef' in self.result.columns:
            print("Already calculated ECEF coordinates; check sphere.result[['xecef','yecef','zecef']]")
            return

        res = self.result
        gdlat,glon,alt = res['gdlat'],res['glon'],res['h_km']
        x,y,z = geodetic2geocentricXYZ(gdlat,glon,alt)

        self.result['xecef'] = x
        self.result['yecef'] = y
        self.result['zecef'] = z

    def get_rho_estimate(self):
        sphere = self.initparms['sphere']
        m = sphere['mass']
        A = sphere['A']
        a_dz = self.result['accel_dragU'].values
        CD = self.get_dragcoeff()
        V = vecmag(self.get_geod_relative_velocity_vec())
        vz = self.result['velU'].values

        return get_Yuan2017_rhoestimate(m,a_dz,A,CD,V,vz)

    def get_gd_coords(self):

        gdlat = self.result['gdlat'].values
        glon = self.result['glon'].values
        h_km = self.result['h_km'].values

        return h_km,gdlat,glon

    def get_gc_coords(self):
        """
        Returns r,gclat,glon
        """

        gdlat = self.result['gdlat'].values
        glon = self.result['glon'].values
        h_km = self.result['h_km'].values

        theta, r0_km, _, _ = geod2geoc(gdlat, h_km,
                                       0*gdlat, 0*gdlat)

        return r0_km*1000,90.-theta,glon

    def get_results_as_function_of_altitude(self):
        """
        # Make functions that let us plot various quantities as functions of altitude
        """
        if self._altfuncs is not None:
            return self._altfuncs

        if self.result is None:
            print("Simulation results not yet available! Execute Spheresim.run() first")
            return dict()

        df = self.result

        assert len(np.where(np.diff(df['h_km']) > 0)[0]) == 0,"Altitude is not monotonic! Can't make dictionary of interpolation functions ..."

        from scipy.interpolate import interp1d

        cols = list(df.columns)
        cols.remove('h_km')
        x = df['h_km'].values

        interpfuncs = dict()
        for yname in cols:
            y = df[yname].values
            f = interp1d(x,y)
            interpfuncs[yname] = f

        # Also do time elapsed

        self._altfuncs = interpfuncs

        return interpfuncs

    def get_displacement_vector_ECEF_between_altitudes(self,alts):

        altfuncs = self.get_results_as_function_of_altitude()

        x,y,z = altfuncs['xecef'](alts),altfuncs['yecef'](alts),altfuncs['zecef'](alts)
        gdlat = altfuncs['gdlat'](alts)
        glon = altfuncs['glon'](alts)

        dx,dy,dz = np.diff(x),np.diff(y),np.diff(z)
        ds = np.sqrt(dx**2+dy**2+dz**2)
        displacementvecECEF = np.vstack([dx,dy,dz])

        return displacementvecECEF

    def get_displacement_vector_ENU_between_altitudes(self,alts):

        altfuncs = self.get_results_as_function_of_altitude()

        displacementvecECEF = self.get_displacement_vector_ECEF_between_altitudes(alts)

        glon = altfuncs['glon'](alts)
        gdlat = altfuncs['gdlat'](alts)
        gclat = geodetic2geocentriclat(gdlat)
        ECEFtoENU = ECEFtoENUMatrix(glon, gclat)
        displacementvecENU = []
        displacementvecENU = np.vstack([ECEFtoENU[:,:,i]@displacementvecECEF[:,i].flatten() for i in range(len(alts)-1)])

        return displacementvecENU

    def resample_result_and_calc_noisy_position(self,
                                                dt_new,
                                                npts_avg,
                                                uncertainty_m=1.,
                                                common_position_uncertainty_m=0.0,
                                                common_noise_seed=None,
                                                relative_noise_seed=None,
                                                differentiation_method='gradient',
                                                noise_model='ar1',
                                                noise_ar1_phi=0.95,
                                                anisotropy_xyz=(1.0, 1.0, 1.0),
                                                dropout_windows=None,
                                                n_random_dropout_windows=0,
                                                dropout_duration_s=(0.5, 3.0),
                                                timestamp_jitter_std_s=0.0,
                                                timestamp_jitter_apply_to_index=False,
                                                savgol_window=11,
                                                savgol_polyorder=3,
                                                rolling_window=11,
                                                derivative_stage='post_average'):
        """Spheresim.resample_result_and_calc_noisy_position()

        Input
        ========

        dt_new  : Desired time resolution [s]
        npts_avg: Number of points for averaging away noise

        Keywords
        ========

        uncertainty_m : Independent (sphere-relative) component-wise position
                        uncertainty [m].

        common_position_uncertainty_m : Component-wise position uncertainty
                        shared by every sphere that is processed with the same
                        ``common_noise_seed`` [m].  This supports differential
                        carrier-phase/range tracking OSSEs without pretending
                        the common and relative navigation modes are
                        independent.

        derivative_stage : ``'pre_average'`` computes velocity/acceleration at
                           the native resampled cadence and then averages those
                           estimates. ``'post_average'`` preserves the former
                           behavior of differentiating the downsampled position.

        Output
        ========

        None! Just changes stuff

        """

        try:
            from scipy.interpolate import interp1d
        except:
            print("Couldn't interpolate scipy.interpolate.interp1d! Returning ...")
            return None

        # Make sure we have ecef coords
        if 'xecef' not in self.result.columns:
            self.get_ecef_coordinates()

        self.result_old = self.result.copy()
        res = self.result

        uncertainty_km = uncertainty_m/1000.
        common_uncertainty_km = common_position_uncertainty_m/1000.

        t = res.index

        # 'h' stands for 'high-res'
        th = np.arange(t[0],t[-1]+dt_new,dt_new)
        res = res.reindex(t.union(th)).interpolate('index').reindex(th)
        nmeas = len(th)

        # x = res['xecef'].values
        # y = res['yecef'].values
        # z = res['zecef'].values

        # xf = interp1d(t,x)
        # yf = interp1d(t,y)
        # zf = interp1d(t,z)

        # 'h' stands for 'high-res'
        # xh = xf(th)
        # yh = yf(th)
        # zh = zf(th)
        xh,yh,zh = res['xecef'].values,res['yecef'].values,res['zecef'].values
        truth_posv = np.vstack([xh, yh, zh])
        res['_nav_truth_xecef'] = truth_posv[0]
        res['_nav_truth_yecef'] = truth_posv[1]
        res['_nav_truth_zecef'] = truth_posv[2]

        noisev = _generate_position_noise_km(
            nmeas=nmeas,
            uncertainty_km=uncertainty_km,
            noise_model=noise_model,
            noise_ar1_phi=noise_ar1_phi,
            anisotropy_xyz=anisotropy_xyz,
            rng=(
                np.random.default_rng(int(relative_noise_seed))
                if relative_noise_seed is not None else None
            ),
        )
        if common_uncertainty_km > 0.0:
            common_noisev = _generate_position_noise_km(
                nmeas=nmeas,
                uncertainty_km=common_uncertainty_km,
                noise_model=noise_model,
                noise_ar1_phi=noise_ar1_phi,
                anisotropy_xyz=anisotropy_xyz,
                rng=(
                    np.random.default_rng(int(common_noise_seed))
                    if common_noise_seed is not None else None
                ),
            )
            noisev = noisev + common_noisev

        # 'n' means 'noisy'
        # rn = np.stack([xh,yh,zh])+noisev
        xn = xh+noisev[0,:]
        yn = yh+noisev[1,:]
        zn = zh+noisev[2,:]

        hn, latn, lonn = ECEF2geodetic(xn, yn, zn, degrees = True)

        # Make dataframe for storing results
        # df = pd.DataFrame(index=th)

        # df = df.set_index(th)
        res['xecef'] = xn
        res['yecef'] = yn
        res['zecef'] = zn

        res['h_km'] = hn
        res['gdlat'] = latn
        res['glon'] = lonn

        # Optional timestamp jitter (preserves default behavior unless enabled).
        if timestamp_jitter_std_s > 0:
            tjit = th + np.random.normal(scale=float(timestamp_jitter_std_s), size=len(th))
            if timestamp_jitter_apply_to_index:
                # Keep index monotonic and unique for downstream interpolation.
                tjit = np.maximum.accumulate(tjit)
                tjit += np.arange(tjit.size) * 1e-9
                res.index = tjit
            else:
                res['t_observed_s'] = tjit

        windows = _resolve_dropout_windows(
            th=res.index.values,
            dropout_windows=dropout_windows,
            n_random_dropout_windows=n_random_dropout_windows,
            dropout_duration_s=dropout_duration_s,
        )
        if windows:
            valid = np.ones(len(res), dtype=bool)
            for t0, t1 in windows:
                valid &= ~((res.index.values >= float(t0)) & (res.index.values <= float(t1)))
            res = res.loc[valid]

        # if add_vel_accel_ecef or add_vel_accel_enu:
        posv = res[['xecef','yecef','zecef']].values.T
        truth_posv = res[
            ['_nav_truth_xecef', '_nav_truth_yecef', '_nav_truth_zecef']
        ].to_numpy(dtype=float).T
        vel_v, acc_v = calc_vel_and_accel_from_ECEF_position(
            posv,
            dt_new,
            method=differentiation_method,
            savgol_window=savgol_window,
            savgol_polyorder=savgol_polyorder,
            rolling_window=rolling_window,
        )

        #     if add_vel_accel_ecef:
        #         df['vx'] = vel_v[0]
        #         df['vy'] = vel_v[1]
        #         df['vz'] = vel_v[2]
        #         df['ax'] = acc_v[0]
        #         df['ay'] = acc_v[1]
        #         df['az'] = acc_v[2]

        #     if add_vel_accel_enu:

        vel_v_enu = ecefvec_to_geodvec(posv,vel_v)
        acc_v_enu = ecefvec_to_geodvec(posv,acc_v)
        truth_vel_v, truth_acc_v = calc_vel_and_accel_from_ECEF_position(
            truth_posv,
            dt_new,
            method=differentiation_method,
            savgol_window=savgol_window,
            savgol_polyorder=savgol_polyorder,
            rolling_window=rolling_window,
        )
        truth_vel_enu = ecefvec_to_geodvec(truth_posv, truth_vel_v)
        truth_acc_enu = ecefvec_to_geodvec(truth_posv, truth_acc_v)

        res['velE'] = vel_v_enu[0]
        res['velN'] = vel_v_enu[1]
        res['velU'] = vel_v_enu[2]
        res['accel_E'] = acc_v_enu[0]
        res['accel_N'] = acc_v_enu[1]
        res['accel_U'] = acc_v_enu[2]
        # OSSE-only navigation diagnostics. These columns are never consumed by
        # the observable inversion; they quantify corruption against the
        # noiseless trajectory passed through the same estimator.
        res['_nav_truth_xecef'] = truth_posv[0]
        res['_nav_truth_yecef'] = truth_posv[1]
        res['_nav_truth_zecef'] = truth_posv[2]
        res['_nav_truth_velE'] = truth_vel_enu[0]
        res['_nav_truth_velN'] = truth_vel_enu[1]
        res['_nav_truth_velU'] = truth_vel_enu[2]
        res['_nav_truth_accel_E'] = truth_acc_enu[0]
        res['_nav_truth_accel_N'] = truth_acc_enu[1]
        res['_nav_truth_accel_U'] = truth_acc_enu[2]

        derivative_stage_norm = str(derivative_stage).strip().lower()
        if derivative_stage_norm not in ('pre_average', 'post_average'):
            raise ValueError("derivative_stage must be 'pre_average' or 'post_average'")

        # dfr = df.rolling(npts_avg,center=True).mean().iloc[::int(1/dt_new)]
        print("Calculating %i-point average of %2.2f-Hz resampled DataFrame"%(npts_avg,1./dt_new))
        res = res.rolling(npts_avg,center=True).mean().iloc[::npts_avg]

        dt_avg = res.index[1]-res.index[0]
        adaptive_window_points = None
        if derivative_stage_norm == 'post_average':
            print("Calculating velocity and acceleration from resampled, noised, and averaged position")
            if str(differentiation_method).lower() in ('adaptive_savgol', 'adaptive'):
                vel_ecef, acc_ecef, adaptive_window_points = (
                    calc_adaptive_savgol_from_ECEF_position(
                        res[['xecef','yecef','zecef']].values.T,
                        dt_avg,
                        res['h_km'].to_numpy(dtype=float),
                        savgol_polyorder=savgol_polyorder,
                    )
                )
                pos_ecef = res[['xecef','yecef','zecef']].values.T
                velvrenu = ecefvec_to_geodvec(pos_ecef, vel_ecef)
                accvrenu = ecefvec_to_geodvec(pos_ecef, acc_ecef)
            else:
                velvrenu,accvrenu = calc_vel_and_accel_from_ECEF_position(res[['xecef','yecef','zecef']].values.T,
                                                                          dt_avg,
                                                                          geod=True,
                                                                          method=differentiation_method,
                                                                          savgol_window=savgol_window,
                                                                          savgol_polyorder=savgol_polyorder,
                                                                          rolling_window=rolling_window)

            res['velE'],res['velN'],res['velU'] = velvrenu
            res['accel_E'],res['accel_N'],res['accel_U'] = accvrenu

            truth_pos_avg = res[
                ['_nav_truth_xecef', '_nav_truth_yecef', '_nav_truth_zecef']
            ].to_numpy(dtype=float).T
            if adaptive_window_points is not None:
                truth_vel_ecef, truth_acc_ecef, _ = calc_adaptive_savgol_from_ECEF_position(
                    truth_pos_avg,
                    dt_avg,
                    res['h_km'].to_numpy(dtype=float),
                    savgol_polyorder=savgol_polyorder,
                    window_points=adaptive_window_points,
                )
                truth_vel_avg = ecefvec_to_geodvec(truth_pos_avg, truth_vel_ecef)
                truth_acc_avg = ecefvec_to_geodvec(truth_pos_avg, truth_acc_ecef)
            else:
                truth_vel_avg, truth_acc_avg = calc_vel_and_accel_from_ECEF_position(
                    truth_pos_avg,
                    dt_avg,
                    geod=True,
                    method=differentiation_method,
                    savgol_window=savgol_window,
                    savgol_polyorder=savgol_polyorder,
                    rolling_window=rolling_window,
                )
            res['_nav_truth_velE'],res['_nav_truth_velN'],res['_nav_truth_velU'] = truth_vel_avg
            res['_nav_truth_accel_E'],res['_nav_truth_accel_N'],res['_nav_truth_accel_U'] = truth_acc_avg

        if adaptive_window_points is not None:
            derivative_window_points = adaptive_window_points
        elif str(differentiation_method).lower() in ('savgol', 'savitzky_golay', 'savitzky-golay'):
            derivative_window_points = int(max(5, savgol_window))
            if derivative_window_points % 2 == 0:
                derivative_window_points += 1
        elif str(differentiation_method).lower() in ('rolling_gradient', 'rolling'):
            derivative_window_points = int(max(1, rolling_window))
        else:
            derivative_window_points = 3
        derivative_dt = float(dt_new if derivative_stage_norm == 'pre_average' else dt_avg)
        truth_pos_out = res[
            ['_nav_truth_xecef', '_nav_truth_yecef', '_nav_truth_zecef']
        ].to_numpy(dtype=float)
        observed_pos_out = res[['xecef', 'yecef', 'zecef']].to_numpy(dtype=float)
        res['nav_position_error_m'] = 1000.0 * np.linalg.norm(
            observed_pos_out - truth_pos_out,
            axis=1,
        )
        res['nav_velocity_noise_error_m_s'] = np.linalg.norm(
            res[['velE', 'velN', 'velU']].to_numpy(dtype=float)
            - res[['_nav_truth_velE', '_nav_truth_velN', '_nav_truth_velU']].to_numpy(dtype=float),
            axis=1,
        )
        res['nav_acceleration_noise_error_m_s2'] = np.linalg.norm(
            res[['accel_E', 'accel_N', 'accel_U']].to_numpy(dtype=float)
            - res[['_nav_truth_accel_E', '_nav_truth_accel_N', '_nav_truth_accel_U']].to_numpy(dtype=float),
            axis=1,
        )
        derivative_window_seconds = np.asarray(derivative_window_points) * derivative_dt
        res['nav_derivative_window_s'] = derivative_window_seconds
        res['nav_vertical_resolution_km'] = (
            np.abs(res['velU'].to_numpy(dtype=float))
            * derivative_window_seconds
            / 1000.0
        )
        private_nav_columns = [col for col in res.columns if col.startswith('_nav_truth_')]
        res = res.drop(columns=private_nav_columns)
        res.attrs['navigation_reconstruction'] = {
            'position_uncertainty_m': float(
                np.hypot(uncertainty_m, common_position_uncertainty_m)
            ),
            'relative_position_uncertainty_m': float(uncertainty_m),
            'common_position_uncertainty_m': float(common_position_uncertainty_m),
            'common_noise_seed': common_noise_seed,
            'relative_noise_seed': relative_noise_seed,
            'noise_model': str(noise_model),
            'noise_ar1_phi': float(noise_ar1_phi),
            'input_sample_interval_s': float(dt_new),
            'averaging_window_points': int(npts_avg),
            'output_sample_interval_s': float(dt_avg),
            'differentiation_method': str(differentiation_method),
            'derivative_stage': derivative_stage_norm,
            'derivative_window_points': (
                int(derivative_window_points)
                if np.ndim(derivative_window_points) == 0
                else 'altitude_adaptive'
            ),
            'derivative_window_seconds_median': float(
                np.nanmedian(derivative_window_seconds)
            ),
            'savgol_polyorder': int(savgol_polyorder),
        }
        finite_nav = np.isfinite(res['nav_acceleration_noise_error_m_s2'].to_numpy(dtype=float))
        if np.any(finite_nav):
            nav_accel = res.loc[finite_nav, 'nav_acceleration_noise_error_m_s2'].to_numpy(dtype=float)
            res.attrs['navigation_reconstruction']['acceleration_noise_rms_m_s2'] = float(
                np.sqrt(np.mean(nav_accel ** 2))
            )
            res.attrs['navigation_reconstruction']['acceleration_noise_median_m_s2'] = float(
                np.median(nav_accel)
            )

        self.result = res

        # return df

    def print_ic_summary(self):
        parm = self.initparms
        startdt = parm['date']+timedelta(seconds=parm['tstart'])
        maxdt = parm['date']+timedelta(seconds=parm['tend'])

        startdtstr,maxdtstr = map(lambda x: x.strftime("%Y-%m-%d %H:%M:%S"), (startdt,maxdt))
        print("Sphere properties")
        print("-----------------")
        print(f"Mass   : {parm['sphere']['mass']:5.3f} kg")
        print(f"Radius : {parm['sphere']['radius']:5.3f} m")
        print("")
        print("Initial conditions")
        print("------------------")
        print("tstart, tmax            : {:20s}, {:20s}".format(startdtstr,maxdtstr))
        print("Initial alt, gdlat, glon: {:6.2f} {:6.2f} {:6.2f}".format(parm['alt_km'],
                                                                         parm['gdlat'],
                                                                         parm['glon']))
        print("Initial velocity (ENU)  : {:6.2f} {:6.2f} {:6.2f}".format(*parm['vel_enu']))


class Spherecluster(object):

    def __init__(self,ts_flight,ts_alt_km,ts_gdlat,ts_glon,spheresdict,datetime0,
                 ts_DCM=None,
                 timestep=DEFAULT_TSTEP,
                 max_flight_time=2000,
                 # use_neutralwindfunc='get_neutral_wind',
                 neutralwindf_parmdict=None):

        """
        INPUT
        =====
        ts_flight       : Elapsed time since launch                   [s]
        ts_alt_km       : Rocket altitude time series                 [km]
        ts_gdlat        : Rocket geodetic latitude time series        [deg]
        ts_glon         : Rocket          longitude time series       [deg]
        spheresdict     : Dictionary containing keys
                           'mass'           : List of each sphere's mass   [kg]
                           'radius'         : List of each sphere's radius [m]
                           'T_release'      : List of times (rel. to launch) at which to release spheres [s]
                           'eject_speed'    : Contribution to sphere speed from ejection [m/s]
                           'payload_angle'  : Angle in payload y-z plane   [deg]

        DCM (optional): 3x3 direction cosine matrix time series, gives transformation from payload coordinates to geodetic ENU
        timestep        : Timestep to use for stepping Runge-Kutta algorithm [s]
        max_flight_time : Maximum amount of time that any sphere can be airborne [s]

        # EXAMPLE
        spheresdict = dict(mass=[0.3,0.3,0.3,0.4,0.4,0.5],
                           radius=[0.6,0.6,0.5,0.5,0.4,0.6],
                           T_release=[500,505,510,515,520,525],
                           eject_speed=[20,20,20],
                           payload_angle=[0,90,180])
        """

        if neutralwindf_parmdict is None:
            neutralwindf_parmdict = {}

        self.nSpheres = len(spheresdict['mass'])
        self.tstep = timestep
        self.spheres = []       # Initiate list that holds Spheresim objects
        self.DCM = ts_DCM
        self.have_payload_enu_vectors = False

        # Safety check to make sure user gives equal # of parameters for each sphere
        for key,item in spheresdict.items():
            assert len(item) == self.nSpheres,f"Length of '{key}' in spheresdict ({len(item)}) doesn't match length of 'mass' ({self.nSpheres})!"

        self.t0 = datetime0
        self.trajectory = pd.DataFrame({'alt_km':ts_alt_km,
                                        'gdlat':ts_gdlat,
                                        'glon':ts_glon},
                                       index=ts_flight)

        # Calculate velocity of rocket in geodetic ENU coordinates
        vel_gd_enu = get_rocket_velocity(ts_flight,ts_alt_km,ts_gdlat,ts_glon)


        # Make individual sphere dictionaries
        sphdict_list = []
        for i in range(self.nSpheres):
            tmpdict = {key:item[i] for key,item in spheresdict.items()}
            sphdict_list.append(tmpdict)


        if self.DCM is not None:
            payx,payy,payz = self.get_payloadframe_vectors()


        # Get initial conditions from rocket stuff
        for i in range(self.nSpheres):
            sphM = sphdict_list[i]['mass']
            sphRadius = sphdict_list[i]['radius']
            sphAngle = sphdict_list[i]['payload_angle']
            ejSpeed = sphdict_list[i]['eject_speed']

            T_release = spheresdict['T_release'][i]
            # get index for nearest ts_flight
            i_flight = np.argmin(np.abs(T_release-ts_flight))

            alt_km0 = ts_alt_km[i_flight]
            gdlat0 = ts_gdlat[i_flight]
            glon0 = ts_glon[i_flight]
            tstart = ts_flight[i_flight]
            tend = tstart+max_flight_time

            vel_enu0 = vel_gd_enu[i_flight,:].ravel()

            # Add contribution from sphere ejection
            vel_enu_ejection = self._get_ejection_vel_vector(i_flight,ejSpeed,sphAngle)

            vel_enu0 = vel_enu0+vel_enu_ejection

            tmpsphere = Spheresim(
                alt_km0,
                gdlat0, glon0,
                vel_enu0, self.t0,
                timestep=self.tstep,
                tstart=tstart,
                tend=tend,
                spheremass=sphM,
                sphereradius=sphRadius,
                get_debug_vars=True,
                # use_neutralwindfunc=use_neutralwindfunc,
                neutralwindf_parmdict=neutralwindf_parmdict,
            )

            self.spheres.append(tmpsphere)

    def run(self,print_input_summary=True):

        print(f"Running simulation for {self.nSpheres} spheres ...")
        for i in range(self.nSpheres):
            sph = self.spheres[i]

            if print_input_summary:
                parm = sph.initparms
                startdt = parm['date']+timedelta(seconds=parm['tstart'])
                maxdt = parm['date']+timedelta(seconds=parm['tend'])

                startdtstr,maxdtstr = map(lambda x: x.strftime("%Y-%m-%d %H:%M:%S"), (startdt,maxdt))
                print(f"Sphere #{i}")
                print("tstart, tmax            : {:20s}, {:20s}".format(startdtstr,maxdtstr))
                print("Initial alt, gdlat, glon: {:6.2f} {:6.2f} {:6.2f}".format(parm['alt_km'],
                                                                                 parm['gdlat'],
                                                                                 parm['glon']))
                print("Initial velocity (ENU)  : {:6.2f} {:6.2f} {:6.2f}".format(*parm['vel_enu']))

            sph.solve()

    def print_sphere_ic_summary(self):
        """
        Print summary of initial conditions for each sphere
        """
        for i in range(self.nSpheres):

            sph = self.spheres[i]

            print("##########################")
            print(f"Sphere #{i}")
            sph.print_ic_summary()
            print("")

    def _get_ejection_vel_vector(self,i_flight,speed,payload_angle):

        if self.have_payload_enu_vectors:

            y = self.payloadvectors_enu['y'][i_flight,:]
            z = self.payloadvectors_enu['z'][i_flight,:]
            arad = np.deg2rad(payload_angle)

            return speed*(y*np.cos(arad)+z*np.sin(arad))

        else:
            return np.array([0,0,0])

    def get_trajectory_geod(self):
        tr = self.trajectory
        return tr['alt_km'].values,tr['gdlat'].values,tr['glon'].values

    def get_payloadframe_vectors(self):
        """
        payload frame basis vectors in terms of ENU basis vectors are assumed to be columns of the DCM matrix
        """

        if self.DCM is None:
            print("No DCM was provided! Can't return payload frame vectors")

            return np.nan,np.nan,np.nan

        DCM = self.DCM

        xaxis = np.vstack([DCM[:,0,0],DCM[:,1,0],DCM[:,2,0]]).T
        yaxis = np.vstack([DCM[:,0,1],DCM[:,1,1],DCM[:,2,1]]).T
        zaxis = np.vstack([DCM[:,0,2],DCM[:,1,2],DCM[:,2,2]]).T

        xaxis = xaxis/np.sqrt(np.sum(xaxis**2,axis=1))[:,np.newaxis]
        yaxis = yaxis/np.sqrt(np.sum(yaxis**2,axis=1))[:,np.newaxis]
        zaxis = zaxis/np.sqrt(np.sum(zaxis**2,axis=1))[:,np.newaxis]

        self.have_payload_enu_vectors = True

        self.payloadvectors_enu = dict(x=xaxis,
                                       y=yaxis,
                                       z=zaxis)

        return xaxis,yaxis,zaxis


def calculate_sphere_temperature(T,r,t,p,rdot,tdot,pdot,v_neutr,rho_atmos,T_atmos,
                                 sunlightparams=None):

    # Implement effect of sunlight, ambient temperature, Newton cooling?? and stuff??
    #RM1: Investigate the effects of different colors/reflectiveness in the above scenarios.
    #RM2: The assumption below is often used.
    T_sphere = T_atmos

    return T_sphere


def calculate_forces(T,r,t,p,rdot,tdot,pdot,sphere,
                     atmosfunc,
                     neutralwindfunc,
                     return_debug=False,
                     sunlightparams=None,
                     Cd_modified=False,
                     cda_scale_factor=1.0,
                     include_j2=False,
                     drag_model='all_regime',
                     lift_coefficient=0.0,
                     lift_axis_spherical=(0.0, 0.0, 1.0),
                     force_model='standard'):
    """
    sunlightparams anticipates that we implement the effects of sunlight on sphere temperature

    """

    # geocentric lat/lon
    gclat,glon = 90-np.rad2deg(t),np.rad2deg(p)

    # To geodetic
    gdlat,h_km,_,_ = geoc2geod(90-gclat, r/1000, 0, 0) #All we need is the coordinate transformation,
    #                                                #so set (B_t, B_r) to (0,0)

    # Get atmospheric mass density and temperature
    rho_atmos,T_atmos = atmosfunc(T,h_km,gdlat,glon)

    ####################
    # Gravity and buoyancy force
    force_model_norm = str(force_model).strip().lower()
    drag_model_norm = str(drag_model).strip().lower()
    if force_model_norm == 'independent_truth':
        from .truth_physics import (
            independent_gravity_buoyancy_acceleration,
            independent_j2_acceleration_spherical,
        )
        a_gravity_r, a_buoyancy_r = independent_gravity_buoyancy_acceleration(
            r, rho_atmos, sphere['V'], sphere['mass']
        )
        a_j2_vec = (
            independent_j2_acceleration_spherical(r, t)
            if bool(include_j2) else np.zeros(3, dtype=float)
        )
    else:
        a_gravity_r = gravity_force(r,sphere)/sphere['mass']
        a_buoyancy_r = buoyancy_force(r,rho_atmos,sphere)/sphere['mass']
        a_j2_vec = (
            j2_acceleration_spherical(r, t)
            if bool(include_j2)
            else np.zeros(3, dtype=float)
        )

    ####################
    # Drag force

    # Get neutral wind
    # v_neutr = get_neutral_wind(T,h_km,gdlat,glon)
    # v_neutr = neutralwindfunc(T,h_km,gdlat,glon)
    v_neutr = neutralwindfunc(T,h_km,gdlat,glon)

    T_sphere = calculate_sphere_temperature(T,r,t,p,rdot,tdot,pdot,v_neutr,rho_atmos,T_atmos,
                                      sunlightparams=sunlightparams)

    if drag_model_norm.startswith('independent_truth'):
        from .truth_physics import independent_drag_lift_acceleration_spherical
        accommodation_by_model = {
            'independent_truth_specular': 0.0,
            'independent_truth_accommodation_0p5': 0.5,
            'independent_truth_diffuse': 1.0,
        }
        model_norm = drag_model_norm
        truth_wall_temperature = (
            1.5 * T_sphere
            if model_norm == 'independent_truth_hot_wall' else T_sphere
        )
        a_drag_vec = independent_drag_lift_acceleration_spherical(
            (rdot, r * tdot, r * np.sin(t) * pdot),
            v_neutr,
            rho_atmos,
            T_atmos,
            truth_wall_temperature,
            sphere['A'],
            sphere['d'],
            sphere['mass'],
            cda_scale=cda_scale_factor,
            accommodation=accommodation_by_model.get(model_norm, 0.9),
            lift_coefficient=lift_coefficient,
            lift_axis_spherical=lift_axis_spherical,
        )
    else:
        a_drag_vec = calculate_dragaccel_vector(T,r,t,p,rdot,tdot,pdot,
                                                rho_atmos,T_atmos,T_sphere,v_neutr,sphere,
                                                Cd_modified=Cd_modified,
                                                cda_scale_factor=cda_scale_factor,
                                                drag_model=drag_model,
                                                lift_coefficient=lift_coefficient,
                                                lift_axis_spherical=lift_axis_spherical)


    if return_debug:
        return a_gravity_r,a_buoyancy_r,a_drag_vec,\
           rho_atmos,T_atmos,T_sphere,v_neutr,a_j2_vec
    else:
        return a_gravity_r,a_buoyancy_r,a_drag_vec,a_j2_vec


def get_rocket_velocity(ts_flight,ts_alt_km,ts_gdlat,ts_glon):
    """
    Given rocket trajectory, return velocity in geodetic ENU coordinates
    """

    # First convert to geocentric coords
    theta, r0_km, _, _ = geod2geoc(ts_gdlat, ts_alt_km,
                                   0*ts_gdlat, 0*ts_gdlat)

    cost = np.cos(np.deg2rad(theta))
    sint = np.sin(np.deg2rad(theta))

    cosp = np.cos(np.deg2rad(ts_glon))
    sinp = np.sin(np.deg2rad(ts_glon))

    # Coordinates to ECEF Cartesian (divide by 1000 to get meters)
    x, y, z = geodetic2geocentricXYZ(ts_gdlat, ts_glon, ts_alt_km,
                                     returnR=False,
                                     degrees=True)
    x, y, z = x*1000, y*1000, z*1000

    # Position differences in ECEF
    dx, dy, dz, dt = map(np.diff, (x, y, z, ts_flight))
    dx, dy, dz, dt = map(lambda x: np.insert(x,len(x),x[-1]), (dx,dy,dz,dt))

    # velxyz = np.zeros((len(ts_alt_km),3))

    # Velocity in ECEF coordinates
    vx,vy,vz = dx/dt,dy/dt,dz/dt

    # Transform vel to spherical coordinates
    velr = vx*sint*cosp+vy*sint*sinp+vz*cost
    velt = vx*cost*cosp+vy*cost*sinp-vz*sint
    velp = -vx*sinp+vy*cosp

    theta0, r0_km, vtheta0, vr0 = geod2geoc(ts_gdlat, ts_alt_km,
                                            0*ts_gdlat, 0*ts_gdlat)

    # Spherical back to geodetic
    gdlat,h_km,vel_gd_N,vel_gd_D = geoc2geod(theta, r0_km, velt, velr)

    return np.vstack([velp,vel_gd_N,-vel_gd_D]).T


def calc_noisy_position(sph,dt_new,uncertainty_m=1.,
                        add_vel_accel_ecef=True,
                        add_vel_accel_enu=True,
                        differentiation_method='gradient',
                        noise_model='ar1',
                        noise_ar1_phi=0.95,
                        anisotropy_xyz=(1.0, 1.0, 1.0),
                        dropout_windows=None,
                        n_random_dropout_windows=0,
                        dropout_duration_s=(0.5, 3.0),
                        timestamp_jitter_std_s=0.0,
                        timestamp_jitter_apply_to_index=False,
                        savgol_window=11,
                        savgol_polyorder=3,
                        rolling_window=11):
    """calc_noisy_position(sph)

    Input
    ========

    sphere  : Spheresim object containing member .result that is a
               pandas DataFrame

    dt_new  : Desired time resolution [s]

    Keywords
    ========

    uncertainty_m : Position uncertainty to add to each position vector [m]

    Output
    ========

    df: A pandas DataFrame object containing the following columns
    ['x', 'y', 'z', 'h_km', 'gdlat', 'glon']

    """

    try:
        from scipy.interpolate import interp1d
    except:
        print("Couldn't interpolate scipy.interpolate.interp1d! Returning ...")
        return None

    # Make sure we have ecef coords
    if 'xecef' not in sph.result.columns:
        sph.get_ecef_coordinates()

    res = sph.result

    uncertainty_km = uncertainty_m/1000.

    x = res['xecef'].values
    y = res['yecef'].values
    z = res['zecef'].values
    t = res.index.values

    xf = interp1d(t, x)
    yf = interp1d(t, y)
    zf = interp1d(t, z)

    # 'h' stands for 'high-res'
    # Use a floor-based step count to avoid floating-point overshoot above t[-1].
    nsteps_new = int(np.floor((t[-1] - t[0]) / dt_new)) + 1
    th = t[0] + np.arange(nsteps_new) * dt_new
    nmeas = len(th)
    xh = xf(th)
    yh = yf(th)
    zh = zf(th)

    noisev = _generate_position_noise_km(
        nmeas=nmeas,
        uncertainty_km=uncertainty_km,
        noise_model=noise_model,
        noise_ar1_phi=noise_ar1_phi,
        anisotropy_xyz=anisotropy_xyz,
    )

    # 'n' means 'noisy'
    # rn = np.stack([xh,yh,zh])+noisev
    xn = xh+noisev[0,:]
    yn = yh+noisev[1,:]
    zn = zh+noisev[2,:]

    hn, latn, lonn = ECEF2geodetic(xn, yn, zn, degrees = True)

    # Make dataframe for storing results
    df = pd.DataFrame(index=th)

    # df = df.set_index(th)
    df['x'] = xn
    df['y'] = yn
    df['z'] = zn

    df['h_km'] = hn
    df['gdlat'] = latn
    df['glon'] = lonn

    if timestamp_jitter_std_s > 0:
        tjit = th + np.random.normal(scale=float(timestamp_jitter_std_s), size=len(th))
        if timestamp_jitter_apply_to_index:
            tjit = np.maximum.accumulate(tjit)
            tjit += np.arange(tjit.size) * 1e-9
            df.index = tjit
        else:
            df['t_observed_s'] = tjit

    windows = _resolve_dropout_windows(
        th=df.index.values,
        dropout_windows=dropout_windows,
        n_random_dropout_windows=n_random_dropout_windows,
        dropout_duration_s=dropout_duration_s,
    )
    if windows:
        valid = np.ones(len(df), dtype=bool)
        for t0, t1 in windows:
            valid &= ~((df.index.values >= float(t0)) & (df.index.values <= float(t1)))
        df = df.loc[valid]

    if add_vel_accel_ecef or add_vel_accel_enu:
        posv = df[['x','y','z']].values.T
        vel_v, acc_v = calc_vel_and_accel_from_ECEF_position(
            posv,
            dt_new,
            method=differentiation_method,
            savgol_window=savgol_window,
            savgol_polyorder=savgol_polyorder,
            rolling_window=rolling_window,
        )

        if add_vel_accel_ecef:
            df['vx'] = vel_v[0]
            df['vy'] = vel_v[1]
            df['vz'] = vel_v[2]
            df['ax'] = acc_v[0]
            df['ay'] = acc_v[1]
            df['az'] = acc_v[2]

        if add_vel_accel_enu:

            vel_v_enu = ecefvec_to_geodvec(posv,vel_v)
            acc_v_enu = ecefvec_to_geodvec(posv,acc_v)

            df['velE'] = vel_v_enu[0]
            df['velN'] = vel_v_enu[1]
            df['velU'] = vel_v_enu[2]
            df['accel_E'] = acc_v_enu[0]
            df['accel_N'] = acc_v_enu[1]
            df['accel_U'] = acc_v_enu[2]

    return df


def _generate_position_noise_km(
    nmeas,
    uncertainty_km,
    noise_model='ar1',
    noise_ar1_phi=0.95,
    anisotropy_xyz=(1.0, 1.0, 1.0),
    rng=None,
):
    """
    Generate position noise [km] for synthetic navigation corruption.
    """
    model = str(noise_model).lower()
    random = np.random if rng is None else rng
    anis = np.asarray(anisotropy_xyz, dtype=float).ravel()
    if anis.size != 3:
        anis = np.array([1.0, 1.0, 1.0], dtype=float)
    anis = np.maximum(anis, 1e-12)

    if model in ('legacy', 'white', 'gaussian'):
        noisev = random.uniform(low=-1.0,high=1.0,size=(3,nmeas))
        noisev = noisev / np.sqrt(np.sum(noisev**2,axis=0))
        noisev *= random.normal(scale=uncertainty_km,size=nmeas)
        return noisev

    if model in ('ar1', 'correlated', 'ar_1'):
        phi = float(np.clip(noise_ar1_phi, -0.999, 0.999))
        sig = uncertainty_km * anis
        innov_sig = sig * np.sqrt(1.0 - phi**2)
        noisev = np.zeros((3, nmeas), dtype=float)
        noisev[:, 0] = random.normal(scale=sig, size=3)
        for i in range(1, nmeas):
            noisev[:, i] = phi * noisev[:, i - 1] + random.normal(scale=innov_sig, size=3)
        return noisev

    raise ValueError(f"Unsupported noise model '{noise_model}'.")


def _resolve_dropout_windows(th, dropout_windows=None, n_random_dropout_windows=0, dropout_duration_s=(0.5, 3.0)):
    windows = []
    if dropout_windows:
        windows.extend([(float(a), float(b)) for a, b in dropout_windows])

    nrand = int(max(0, n_random_dropout_windows))
    if nrand <= 0 or len(th) < 2:
        return windows

    tmin = float(np.min(th))
    tmax = float(np.max(th))
    dmin, dmax = float(dropout_duration_s[0]), float(dropout_duration_s[1])
    if dmin > dmax:
        dmin, dmax = dmax, dmin
    dmin = max(1e-6, dmin)
    dmax = max(dmin, dmax)

    for _ in range(nrand):
        dur = np.random.uniform(dmin, dmax)
        t0 = np.random.uniform(tmin, max(tmin, tmax - dur))
        t1 = min(t0 + dur, tmax)
        windows.append((t0, t1))

    return windows


def calc_vel_and_accel_from_ECEF_position(posv,dt,
                                          geod=False,
                                          method='gradient',
                                          savgol_window=11,
                                          savgol_polyorder=3,
                                          rolling_window=11):
    """calc_vel_and_accel_from_ECEF_position(sph)

    Calculate velocity and acceleration given ECEF position vector.

    This is done using np.gradient, which computes (see documentation) "second
    order accurate central differences in the interior points and either first
    or second order accurate one-sides (forward or backwards) differences at the
    boundaries."

    NOTE: This assumes that the sampling rate is constant for all measurements in posv!

    Input
    ========

    posv  : Position vector in ECEF coordinates, (shape 3,N) [km]

    Output
    ========

    A tuple: (vel_v_enu, acc_v_enu)

    these are the velocity and acceleration vectors in ENU (geodetic) coordinates

    """

    # Get geocentric coordinates

    r_km = np.sqrt(np.sum(posv**2,axis=0))
    theta = np.arctan2(np.sqrt(np.sum(posv[:2]**2,axis=0)),posv[2])
    phi = np.arctan2(posv[1],posv[0])

    cost = np.cos(theta)
    sint = np.sin(theta)

    cosp = np.cos(phi)
    sinp = np.sin(phi)

    pos_m = posv * 1000.0
    method_norm = str(method).lower()

    if method_norm in ('gradient', 'np_gradient'):
        vel_v = np.gradient(pos_m,dt,axis=1)
        acc_v = np.gradient(vel_v,dt,axis=1)
    elif method_norm in ('savgol', 'savitzky_golay', 'savitzky-golay',
                         'adaptive_savgol', 'adaptive'):
        n = pos_m.shape[1]
        win = int(max(5, savgol_window))
        if (win % 2) == 0:
            win += 1
        win = min(win, n if (n % 2 == 1) else max(1, n - 1))
        if win < 5:
            vel_v = np.gradient(pos_m,dt,axis=1)
            acc_v = np.gradient(vel_v,dt,axis=1)
        else:
            poly = int(max(1, min(savgol_polyorder, win - 2)))
            vel_v = savgol_filter(pos_m, window_length=win, polyorder=poly, deriv=1, delta=dt, axis=1, mode='interp')
            acc_v = savgol_filter(pos_m, window_length=win, polyorder=poly, deriv=2, delta=dt, axis=1, mode='interp')
    elif method_norm in ('rolling_gradient', 'rolling'):
        win = int(max(1, rolling_window))
        pos_sm = np.empty_like(pos_m)
        for i in range(pos_m.shape[0]):
            pos_sm[i] = pd.Series(pos_m[i]).rolling(win, center=True, min_periods=1).mean().values
        vel_v = np.gradient(pos_sm,dt,axis=1)
        acc_v = np.gradient(vel_v,dt,axis=1)
    else:
        raise ValueError(f"Unsupported differentiation method '{method}'.")

    if geod:
        vel_v_enu = ecefvec_to_geodvec(posv,vel_v)
        acc_v_enu = ecefvec_to_geodvec(posv,acc_v)

        return vel_v_enu, acc_v_enu

    return vel_v, acc_v


def calc_adaptive_savgol_from_ECEF_position(
    posv,
    dt,
    altitude_km,
    savgol_polyorder=3,
    min_resolution_km=2.5,
    max_resolution_km=20.0,
    low_altitude_km=105.0,
    high_altitude_km=200.0,
    window_points=None,
):
    """Differentiate position with an altitude-dependent physical window.

    The requested window corresponds to 2.5 km at and below 105 km and grows
    linearly to 20 km at 200 km.  The window is derived from reconstructed
    vertical speed, never from OSSE truth.  Returning the selected point count
    makes the actual resolution auditable at every sample.
    """
    posv = np.asarray(posv, dtype=float)
    altitude = np.asarray(altitude_km, dtype=float)
    if posv.ndim != 2 or posv.shape[0] != 3 or posv.shape[1] != altitude.size:
        raise ValueError("posv must have shape (3,N) matching altitude_km")
    n = altitude.size
    if n < 5:
        vel, acc = calc_vel_and_accel_from_ECEF_position(posv, dt, method='gradient')
        return vel, acc, np.full(n, 3, dtype=int)

    if window_points is None:
        preliminary_velocity = np.gradient(posv * 1000.0, float(dt), axis=1)
        preliminary_enu = ecefvec_to_geodvec(posv, preliminary_velocity)
        vertical_speed = np.maximum(np.abs(preliminary_enu[2]), 1.0)
        fraction = np.clip(
            (altitude - float(low_altitude_km))
            / max(float(high_altitude_km) - float(low_altitude_km), 1.0e-12),
            0.0,
            1.0,
        )
        resolution_km = float(min_resolution_km) + fraction * (
            float(max_resolution_km) - float(min_resolution_km)
        )
        desired_seconds = resolution_km * 1000.0 / vertical_speed
        desired_seconds = np.where(
            np.isfinite(desired_seconds), desired_seconds, float(dt) * n
        )
        selected = np.rint(desired_seconds / float(dt)).astype(int)
    else:
        selected = np.asarray(window_points, dtype=int).copy()
        if selected.shape != (n,):
            raise ValueError("window_points must have shape (N,)")

    maximum = n if n % 2 == 1 else n - 1
    selected = np.clip(selected, 5, maximum)
    selected += (selected % 2 == 0).astype(int)
    selected = np.minimum(selected, maximum)

    pos_m = posv * 1000.0
    velocity = np.empty_like(pos_m)
    acceleration = np.empty_like(pos_m)
    for win in np.unique(selected):
        poly = int(max(1, min(int(savgol_polyorder), int(win) - 2)))
        vel_for_window = savgol_filter(
            pos_m, window_length=int(win), polyorder=poly, deriv=1,
            delta=float(dt), axis=1, mode='interp'
        )
        accel_for_window = savgol_filter(
            pos_m, window_length=int(win), polyorder=poly, deriv=2,
            delta=float(dt), axis=1, mode='interp'
        )
        mask = selected == win
        velocity[:, mask] = vel_for_window[:, mask]
        acceleration[:, mask] = accel_for_window[:, mask]
    return velocity, acceleration, selected

    # vx,vy,vz = vel_v
    # ax,ay,az = acc_v

    # Transform vel to spherical coordinates
    # vr = vx*sint*cosp+vy*sint*sinp+vz*cost
    # vt = vx*cost*cosp+vy*cost*sinp-vz*sint
    # vp = -vx*sinp+vy*cosp

    # # Transform accel to spherical coordinates
    # ar = ax*sint*cosp+ay*sint*sinp+az*cost
    # at = ax*cost*cosp+ay*cost*sinp-az*sint
    # ap = -ax*sinp+ay*cosp

    # # Spherical vel to geodetic
    # gdlat,h_km,v_gd_N,v_gd_D = geoc2geod(np.rad2deg(theta), r_km, vt, vr)

    # # Spherical vel to geodetic
    # gdlat,h_km,a_gd_N,a_gd_D = geoc2geod(np.rad2deg(theta), r_km, at, ar)

    # vel_v_enu = np.vstack([vp,v_gd_N,-v_gd_D]).T
    # acc_v_enu = np.vstack([ap,a_gd_N,-a_gd_D]).T

    # return vel_v_enu, acc_v_enu


def ecefvec_to_geodvec(posecef,vececef):
    """
    Shape of posecef and vececef must be (3,N)
    """

    posv = posecef

    # Geocentric coords
    r_km = np.sqrt(np.sum(posv**2,axis=0))
    theta = np.arctan2(np.sqrt(np.sum(posv[:2]**2,axis=0)),posv[2])
    phi = np.arctan2(posv[1],posv[0])

    # triglets
    cost = np.cos(theta)
    sint = np.sin(theta)

    cosp = np.cos(phi)
    sinp = np.sin(phi)

    vx,vy,vz = vececef

    # Transform vel to spherical coordinates
    vr = vx*sint*cosp+vy*sint*sinp+vz*cost
    vt = vx*cost*cosp+vy*cost*sinp-vz*sint
    vp = -vx*sinp+vy*cosp

    # Spherical vel to geodetic
    gdlat,h_km,v_gd_N,v_gd_D = geoc2geod(np.rad2deg(theta), r_km, vt, vr)
    v_enu = np.vstack([vp,v_gd_N,-v_gd_D])

    return v_enu
