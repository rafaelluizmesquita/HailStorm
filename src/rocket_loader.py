import numpy as np
import pandas as pd
from datetime import datetime,timedelta
import os
from .geodesy import geodetic2geocentricXYZ,ECEFtoENUMatrix

def load_attitude_data(tlaunch=datetime(2016, 12, 25, 17, 10, 0)):

    # csvDir = '../data/'
    csvFile = os.path.join(os.path.dirname(__file__),'../data/attitudedata.csv')

    # attSol = pd.read_csv(csvDir+csvFile, skiprows=0)
    attSol = pd.read_csv(csvFile, skiprows=0)

    oldTimeCol = 'time'
    newTimeCol = 'Time'

    cols = attSol.columns.tolist()
    cols = [colName.lstrip(' ') for colName in cols]

    cols[0] = newTimeCol
    attSol.columns = cols

    # Get utc, put at front
    utc = np.array([tlaunch+timedelta(0, tVal)
                    for tVal in attSol[newTimeCol].values])

    attSol['utc'] = utc
    cols = attSol.columns.tolist()
    cols = cols[-1:] + cols[:-1]
    attSol = attSol[cols].copy()

    # attSol.set_index(utc, inplace=True)
    # attSol.index.name = 'utc'

    attSol.set_index(newTimeCol, inplace=True)

    drop_duplicates =True
    if drop_duplicates:
        dupeInds = np.where(attSol.index.duplicated())[0]
        if dupeInds.size > 0:
            print("Dropping dupes ...")
            attSol = attSol.loc[~attSol.index.duplicated(keep='first')]

    return attSol


def rocketTrajSim(maxalt = 200, landinglat = None, plots = False):
    """
    Rocket trajectory simulation for the Poker Flat Research Range.

    - Input:
        - maxalt (optional - 200 km is the default): Maximum altitude to be reached by the rocket
        - plots (optional - True as default): Set False for no trajectory plots
    - Ouput:
        - track: list composed of [lat,lon,alt]
    """

    pokerlat,finallat = 65.12658,67.53845

    if landinglat is None:
        landinglat = finallat

    kmax = maxalt/200.
    lataltc = np.array([-1.37515111e+02,  1.82434570e+04, -6.04867546e+05])*kmax
    latlonc = np.array([ 2.65716457e-02, -3.53467587e+00, -2.99812684e+01])

    x = np.arange(np.min(pokerlat),np.max(finallat)+1e-5,1e-4)

    if plots:
        import matplotlib.pyplot as plt
        plt.plot(x,np.polyval(lataltc,x))
        plt.show()
        plt.plot(x,np.polyval(latlonc,x))
        plt.show()
        plt.plot(np.polyval(lataltc,x),np.polyval(latlonc,x))
        plt.show()
    lon,alt = np.polyval(latlonc,x), np.polyval(lataltc,x)

    # Scale latitudes so that rocket touches down at landinglat instead of finallat
    lat = np.linspace(pokerlat,landinglat,len(x))

    return np.array([lat,lon,alt])


def ramSpheres(z0,maxalt,landinglat = 67.53845, upleg = True, plots = False):
    """
    Uses rocketSim() (see above) to find the trajectory and estimate the ram direction of the spheres.
    - Input:
        - z0: Altitude of the release (km)
        - maxalt: Intended apogee for the rocket (km)
        - upleg (optional, True by default): If set to False, the spheres are released at z0 in the downleg.
        - landinglat: Latitude of landing for the rocket trajectory. Defaults to 67.53845N
        - plots (optional, False by default): If set to True, it will produce one 3D plot of the rocket and
                                              ram direction of spheres

    - Output:
        - lataltc: The angle formed by the ram direction in the lat/alt plane (radians).
        - latlonc: The angle formed by the ram direction in the lat/lon plane (radians).
        - rlat: Array with rocket latitude (degrees).
        - rlon: Array with rocket longitude (degrees).
        - ralt: Array with rocket altitude (km).
        - fitlat: Array with latitude of tangent line at the point of release (degrees).
        - fitlon: Array with longitude of tangent line at the point of release (degrees).
        - fitalt: Array with altitude of tangent line at the point of release (km).
    - Example:
        - If we want to get the ram direction of a sphere released at 250 km on the downleg of a rocket
        with apogee of 500 km:
            lataltc,latlonc,rlat,rlon,ralt,fitlat,fitlon,fitalt = ramSpheres(250,500, upleg = False)
    """

    test = maxalt - z0
    if test < 0:
        raise Exception('Apogee (maxalt) must be larger than altitude of release (z0)',\
                        'Try the following syntax: findDir(z0,maxalt)')
    else:
        rlat,rlon,ralt = rocketTrajSim(maxalt, landinglat=landinglat, plots = False)

        if upleg:
            ind0 = np.where(ralt>z0)[0][0]
        else:
            ind0 = np.where(ralt>z0)[0][-1]

        lataltc = np.polyfit(rlat[ind0-1:ind0+2], ralt[ind0-1:ind0+2], 1)
        lataltp = np.polyval(lataltc,rlat)
        latlonc = np.polyfit(rlat[ind0-1:ind0+2], rlon[ind0-1:ind0+2], 1)
        latlonp = np.polyval(latlonc,rlat)

        fitlat = np.linspace(rlat[ind0],np.max(rlat),100)
        fitlon = np.polyval(latlonc,fitlat)
        fitalt = np.polyval(lataltc,fitlat)


        if plots:
            import matplotlib.pyplot as plt
            fig = plt.figure()
            # ax = plt.Axes3D(fig)
            ax = fig.add_subplot(projection='3d')
            ax.plot(rlon,rlat,ralt, color = 'blue')
            ax.plot(fitlon,fitlat,fitalt, color = 'red')
            widthlat = np.max(fitlat)-np.min(fitlat)
            ax.set_xlim(np.min(fitlon)-(widthlat*.5),np.min(fitlon)+(widthlat*.5))
            ax.set_xlabel(r'Latitude ($^\circ$)')
            ax.set_ylabel(r'Longitude ($^\circ$)')
            ax.set_zlabel('Altitude (km)')
            plt.show()

        return [lataltc,latlonc,rlat,rlon,ralt,fitlat,fitlon,fitalt]


def get_ram_unitvec_ENU(lats,lons,alts):
    x,y,z = geodetic2geocentricXYZ(lats, lons, alts, returnR = False, degrees = True)
    dx,dy,dz = np.diff(x),np.diff(y),np.diff(z)

    # ds = np.sqrt(dx**2+dy**2+dz**2)
    ramvecECEF = np.vstack([dx,dy,dz])
    ramvecECEF = ramvecECEF/np.sqrt(np.sum(ramvecECEF**2,axis=0))

    ECEFtoENU = ECEFtoENUMatrix(lons, lats)
    ramvecENU = []
    ramvecENU = np.vstack([ECEFtoENU[:,:,i]@ramvecECEF[:,i].flatten() for i in range(len(lons)-1)])
    return ramvecENU


# def getSphereV0(lats,lons,alts,sphvel,rocram = 1000):
#     '''
#     User can use this function to get the initial velocity of the sphere given the ram
#     velocity of the rocket and a certain velocity of ejection of the sphere.

#     - Input:
#         - lats: array with at least 2 latitudes that define the ram direction of rocket
#         - lons: array with at least 2 longitudes that define the ram direction of rocket
#         - alts: array with at least 2 altitudes that define the ram direction of rocket
#         - sphvel: ejection velocity vector for the sphere in m/s
#         - rocram (optional): ram velocity of the rocket in m/s (default is 1000 m/s)

#     - Output:
#         - sphvecvel: Array with the initial velocity of a sphere released at array
#         [lats[0],lons[0],alts[0]] with rocram and sphvel velocity.

#     - Note:
#         - Needs 'geopy' module to calculate the distances between latitude longitude
#         points
#     '''
#     try:
#         from geopy.distance import distance
#         from geopy.point import Point
#     except:
#         print('Must have geopy module installed!')

#     a = Point(lats[0], lons[0], alts[0])
#     b = Point(lats[0], lons[1], alts[0])
#     dX = distance(a, b).m

#     a = Point(lats[0], lons[0], alts[0])
#     b = Point(lats[1], lons[0], alts[0])
#     dY = distance(a, b).m

#     dZ = 1000*np.abs(alts[0]-alts[1])

#     v = [dX,dY,dZ]
#     v_hat = v / np.linalg.norm(v)

#     sphvecvel = rocram*v_hat+sphvel
#     return sphvecvel
# from hailstorm.src.rocket_loader import getSphereV0
# z0 = 50
# maxalt = 400
# getSphereV0(z0,maxalt)

def getSphereV0(z0,maxalt,
                ramspeed_km_s=1.0,
                ej_speed_km_s=0.01,
                landinglat = 67.53845,
                upleg=True,
                fakeshiftlat=0.,
                rotate_ramvec_upward_angle=0.,
                spinfreq=0.,
                dt_since_z0=0.,
                payloadax_string='x',
                rocket_spinaxis__alt_for_fixing=None,
                rocket_spinaxis__upleg=None):

    # If no altitude provided for calculating rocket spin axis, just use the altitude where
    # the user wants to drop the sphere (i.e., variable 'z0')
    if rocket_spinaxis__alt_for_fixing is None:
        rocket_spinaxis__alt_for_fixing = z0

    # If no specification of whether to calculate spin axis on upleg or downleg, just use what the user specifies
    # for the sphere drop (i.e., variable 'upleg')
    if rocket_spinaxis__upleg is None:
        rocket_spinaxis__upleg = upleg

    ##################################################
    # Get rocket "trajectory" and ram unit vector in ENU coordinates

    # The point here is to get a vector that points mostly up, and is tangent to the trajectory at lower altitudes

    # z0,maxalt = 50,300
    lataltc,latlonc,rlat,rlon,ralt,fitlat,fitlon,fitalt = ramSpheres(rocket_spinaxis__alt_for_fixing,maxalt,
                                                                     landinglat = landinglat,
                                                                     upleg=rocket_spinaxis__upleg,
                                                                     plots=False)

    if not np.isclose(fakeshiftlat,0.):
        print(f"Shifting latitude of rocket trajectory by {fakeshiftlat}°")
    fitlat += fakeshiftlat

    x,y,z = geodetic2geocentricXYZ(fitlat, fitlon, fitalt, returnR = False, degrees = True)
    dx,dy,dz = np.diff(x),np.diff(y),np.diff(z)

    ds = np.sqrt(dx**2+dy**2+dz**2)
    ramvecECEF = np.vstack([dx,dy,dz])
    ramvecECEF = ramvecECEF/np.sqrt(np.sum(ramvecECEF**2,axis=0))

    ECEFtoENU = ECEFtoENUMatrix(fitlon, fitlat)
    ramvecENU = ECEFtoENU[:,:,0]@ramvecECEF[:,0].flatten()

    # rotate ramvec upward
    def rotate_ENUvec_upward(enuvec,theta):
        e,n,u = enuvec
        p = np.sqrt(e**2+n**2)  # perp component

        tr = np.deg2rad(theta)

        pnew = p*np.cos(tr)-u*np.sin(tr)
        unew = p*np.sin(tr)+u*np.cos(tr)

        enew = pnew/np.sqrt((n/e)**2+1)*np.sign(e)
        nnew = n/e*enew

        return np.array([enew,nnew,unew])

    spinaxisvecENU = rotate_ENUvec_upward(ramvecENU,rotate_ramvec_upward_angle)
    spinaxisvecECEF = ECEFtoENU[:,:,0].T@spinaxisvecENU
    tmpxaxisECEF = np.cross(np.array([0,1,0]),spinaxisvecECEF)
    tmpyaxisECEF = np.cross(spinaxisvecECEF,tmpxaxisECEF)

    payloadxECEF =  tmpxaxisECEF*np.cos(2*np.pi*spinfreq*dt_since_z0)+tmpyaxisECEF*np.sin(2*np.pi*spinfreq*dt_since_z0)
    payloadyECEF = -tmpxaxisECEF*np.sin(2*np.pi*spinfreq*dt_since_z0)+tmpyaxisECEF*np.cos(2*np.pi*spinfreq*dt_since_z0)
    payloadxENU = ECEFtoENU[:,:,0]@payloadxECEF
    payloadyENU = ECEFtoENU[:,:,0]@payloadyECEF

    if payloadax_string == 'y':
        payloadvecENU = payloadyENU
    elif payloadax_string == 'x':
        payloadvecENU = payloadxENU
    elif payloadax_string == '-y':
        payloadvecENU = -payloadyENU
    elif payloadax_string == '-x':
        payloadvecENU = -payloadxENU
    else:
        raise ValueError(
            "Unsupported payloadax_string. Use one of: 'x', 'y', '-x', '-y'. "
            f"Got: {payloadax_string!r}"
        )


    # Now get initial lat/lon for sphere
    lataltc,latlonc,rlat,rlon,ralt,fitlat,fitlon,fitalt = ramSpheres(z0,maxalt,
                                                                     landinglat = landinglat,
                                                                     upleg=upleg,
                                                                     plots=False)

    fitlat += fakeshiftlat

    ramvecENU = get_ram_unitvec_ENU(fitlat,fitlon,fitalt)[0,:]

    ##################################################
    # Set up sphere simulation

    spheret0velvecENU = (ramvecENU*ramspeed_km_s+payloadvecENU*ej_speed_km_s)*1000  # convert to m/s
    # spherespeed = np.linalg.norm(spheret0velvecENU)
    # spheret0velunitvecENU = spheret0velvecENU/spherespeed

    return spheret0velvecENU
