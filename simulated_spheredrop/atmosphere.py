from constants import MMMass
import numpy as np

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
    print("Couldn't import msis2 module! Using dumb atmospheric model ...")
    def dumb_atmos_massdens_and_temperature_model(T,h_km,gdlat,gdlon,h0_km=500,n0=1e13,H_km=50,kgmol=MMMass):
        """
        Get mass density and temperature at given height, geodetic latitude, lon
    
        n0 : Number density
        """
        n0_mol    = n0/6.02214076e23
        rho_atmos = MMMass*n0_mol * np.exp(-(h_km-k0_km)/H_km)
        T_atmos   = 288.
    
        return rho_atmos,T_atmos
    
    atmos_model_rho_and_T = dumb_atmos_massdens_and_temperature_model

