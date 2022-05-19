from constants import MMMass
import numpy as np

#Change: HWM needs the altitude to fetch the wind.
try:
    import pyglow
    def get_neutral_wind(T,r,gdlat,gdlon,gdalt,scalingU = 2.05,scalingV = 1.25, scalingW = 0.005, k = 0.1, HWMparams=None):
        """
        This function generates a 1x3 wind vector, fetched from HWM/Pyglow:
        - Inputs:
            - T: datetime (should always be 2017-03-02 05:47:00 for the right launch conditions from MSIS/HWM)
            - r: geocentric altitude + earth Radius (???)
            - gdlat: geodetic latitude
            - gdlon: gd longitude for consistency
            - gdalt: geodetic altitude
            (optional):
            - scalingU: Scaling factor for the zonal winds (set to 2.05 by default)
            - scalingV: Scaling factor for the meridional winds (set to 1.25 by default)
            - scalingW: Scaling factor for the vertical winds (set to 0.005 by default)
            - k: wavenumber for altitude oscillation of the vertical wind profile (set to 0.1 by default)
            - HWMparams: None (???)

        - Ouputs:
            - v_neutr: neutral wind array with scaled [u,v,w]
                 - u: zonal winds
                 - v: merid winds
                 - w: vertical winds:
                    here calculated as: scaleW*((u**2+v**2)**.5)*sin(k*gdalt), where k = 0.1 km^{-1}
        - ToDo:
            - Need to
        """

        pt = pyglow.Point(T,gdlat,gdlon,gdalt)#dt, lat, lon, alt)
        pt.run_hwm()
        Uwind = pt.u*scalingU
        Vwind = pt.v*scalingV
        Wwind = ((Uwind**2.+Vwind**2.)**.5)*np.sin(gdalt*k)*scalingW

        v_neutr = np.array([Uwind,Vwind,Wwind]).reshape((1,3))
        return v_neutr
except:
    def get_neutral_wind(T,r,gdlat,gdlon,gdalt,scalingU = 2.05,scalingV = 1.25,HWMparams=None):
        # Constant (zero) neutral wind for now
        v_neutr = np.array([0,0,0]).reshape((1,3))

        return v_neutr


try:
    import msis2

    def msis_atmos_massdens_and_temperature_model(T,h_km,gdlat,gdlon):
        msisout = msis2.run(T,h_km,gdlat,gdlon) #geodetic latitude, longitude [deg]
        # msisout['Total']  # 'Total' is 'Total mass density (g/cm3)' from msis_gtd8d.F90)
        rho_atmos = msisout['Total'].values.flatten()[0] / 1000 * 1e6  # Total mass density in kg/m^3
        T_atmos = msisout['Tn'].values.flatten()[0]

        return rho_atmos,T_atmos
    atmos_model_rho_and_T = msis_atmos_massdens_and_temperature_model

except:
    print("Couldn't import msis2 module! Trying pyglow ...")
    try:
        import pyglow

        def msis_atmos_massdens_and_temperature_modelPYGLOW(T,h_km,gdlat,gdlon):
            pt = pyglow.Point(T,gdlat,gdlon,h_km)#dt, lat, lon, alt)
            pt.run_msis()
            return [pt.rho*1e3,pt.Tn_msis] #g/cm3 and K, 1e3 to transform into kg/m3

        atmos_model_rho_and_T = msis_atmos_massdens_and_temperature_modelPYGLOW

    except:
        print("Couldn't import pyglow module! Using dumb atmospheric model ...")
        def dumb_atmos_massdens_and_temperature_model(T,h_km,gdlat,gdlon,h0_km=500,n0=1e13,H_km=50,kgmol=MMMass):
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
