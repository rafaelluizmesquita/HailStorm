from constants import MMMass
import numpy as np

def get_neutral_wind(T,r,gclat,gclon,HWMparams=None):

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
