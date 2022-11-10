import numpy as np
from .constants import MMMass
from .geodesy import geod2geoc

#Change: HWM needs the altitude to fetch the wind.
try:
    import pyglow

    def get_neutral_wind(T,h_km,gdlat,glon,scalingU = 2.05,scalingV = 1.25, scalingW = 0.05, k = 0.05):
        """
        This function generates a 1x3 wind vector, fetched from HWM/Pyglow:
        - Inputs:
            - T: datetime object, specifies when to run model
            - r: geocentric altitude + earth Radius (???)
            - gdlat: geodetic latitude [deg]
            - glon: geographic longitude (NOTE! For longitude, there is no difference between geodetic and geocentric)
            - h_km : geodetic altitude [km]
            (optional):
            - scalingU: Scaling factor for the zonal winds (set to 2.05 by default)
            - scalingV: Scaling factor for the meridional winds (set to 1.25 by default)
            - scalingW: Scaling factor for the vertical winds (set to 0.005 by default)
            - k: wavenumber for altitude oscillation of the vertical wind profile (set to 0.1 by default)

        - Ouputs:
            - v_neutr: Neutral wind vector (in (radius,theta,phi) coordinates, NOT geocentric or geodetic!!!)


        # The U,V,W components referenced below are
            - u: zonal winds
            - v: merid winds
            - w: vertical winds:
                here calculated as: scaleW*((u**2+v**2)**.5)*sin(k*h_km), where k = 0.1 km^{-1}
        - ToDo:
            - Need to
        """

        pt = pyglow.Point(T,gdlat,glon,h_km)#dt, lat, lon, alt)
        pt.run_hwm()
        Uwind = pt.u*scalingU
        Vwind = pt.v*scalingV
        Wwind = np.sqrt(Uwind**2.+Vwind**2.)*np.sin(2*np.pi*h_km*k)*scalingW

        # Transform wind vector to geocentric coordinates
        _, _, v_theta, v_r = geod2geoc(gdlat, h_km, Vwind, -Wwind)

        # Now organize into spherical coordinates (r,theta,phi)
        v_neutr = np.array([v_r,v_theta,Uwind]).reshape((1,3))

        return v_neutr

    def use_constantwinds(T,h_km,gdlat,glon):
        v_neutr = [-40,25,-15]
        return v_neutr

    # def get_neutral_wind_purehwm(T,h_km,gdlat,glon,scalingU = 1,scalingV = 1, scalingW = 1, k = 0.0):
    #     """
    #     This function generates a 1x3 wind vector, fetched from HWM/Pyglow:
    #     - Inputs:
    #         - T: datetime object, specifies when to run model
    #         - r: geocentric altitude + earth Radius (???)
    #         - gdlat: geodetic latitude [deg]
    #         - glon: geographic longitude (NOTE! For longitude, there is no difference between geodetic and geocentric)
    #         - h_km : geodetic altitude [km]
    #         (optional):
    #         - scalingU: Scaling factor for the zonal winds (set to 2.05 by default)
    #         - scalingV: Scaling factor for the meridional winds (set to 1.25 by default)
    #         - scalingW: Scaling factor for the vertical winds (set to 0.005 by default)
    #         - k: wavenumber for altitude oscillation of the vertical wind profile (set to 0.1 by default)

    #     - Ouputs:
    #         - v_neutr: Neutral wind vector (in (radius,theta,phi) coordinates, NOT geocentric or geodetic!!!)


    #     # The U,V,W components referenced below are
    #         - u: zonal winds
    #         - v: merid winds
    #         - w: vertical winds:
    #             here calculated as: scaleW*((u**2+v**2)**.5)*sin(k*h_km), where k = 0.1 km^{-1}
    #     - ToDo:
    #         - Need to
    #     """

    #     pt = pyglow.Point(T,gdlat,glon,h_km)#dt, lat, lon, alt)
    #     pt.run_hwm()
    #     Uwind = pt.u*scalingU
    #     Vwind = pt.v*scalingV
    #     # Wwind = ((Uwind**2.+Vwind**2.)**.5)*np.sin(h_km*k)*scalingW
    #     Wwind = 0

    #     # Transform wind vector to geocentric coordinates
    #     _, _, v_theta, v_r = geod2geoc(gdlat, h_km, Vwind, -Wwind)

    #     # Now organize into spherical coordinates (r,theta,phi)
    #     v_neutr = np.array([v_r,v_theta,Uwind]).reshape((1,3))

    #     return v_neutr

except:

    print("Couldn't import pyglow! Using neutral wind == 0 ...")

    def get_neutral_wind(T,r,gdlat,glon,h_km,scalingU = 2.05,scalingV = 1.25):
        # Constant (zero) neutral wind for now
        v_neutr = np.array([0,0,0]).reshape((1,3))

        return v_neutr


try:
    import pyglow

    def msis_atmos_massdens_and_temperature_modelPYGLOW(T,h_km,gdlat,glon):
        pt = pyglow.Point(T,gdlat,glon,h_km)#dt, lat, lon, alt)
        pt.run_msis()
        return [pt.rho*1e3,pt.Tn_msis] #g/cm3 and K, 1e3 to transform into kg/m3

    atmos_model_rho_and_T = msis_atmos_massdens_and_temperature_modelPYGLOW

except:

    try:
        print("Couldn't import pyglow module! Trying msis2 ...")

        import msis2

        def msis_atmos_massdens_and_temperature_model(T,h_km,gdlat,glon):
            msisout = msis2.run(T,h_km,gdlat,glon) #geodetic latitude, longitude [deg]
            # msisout['Total']  # 'Total' is 'Total mass density (g/cm3)' from msis_gtd8d.F90)
            rho_atmos = msisout['Total'].values.flatten()[0] / 1000 * 1e6  # Total mass density in kg/m^3
            T_atmos = msisout['Tn'].values.flatten()[0]

            return rho_atmos,T_atmos
        atmos_model_rho_and_T = msis_atmos_massdens_and_temperature_model

    except:
        print("Couldn't import msis2 module! Using dumb atmospheric model ...")
        def dumb_atmos_massdens_and_temperature_model(T,h_km,gdlat,glon,h0_km=500,n0=1e13,H_km=50,kgmol=MMMass):
            """
            Get mass density and temperature at given height, geodetic latitude, lon

            n0 : Number density
            """
            k0_km = 0
            n0_mol    = n0/6.02214076e23
            rho_atmos = MMMass*n0_mol * np.exp(-(h_km-k0_km)/H_km)
            T_atmos   = 288.

            return rho_atmos,T_atmos

        atmos_model_rho_and_T = dumb_atmos_massdens_and_temperature_model
