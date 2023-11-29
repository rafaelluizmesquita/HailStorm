import numpy as np
from .constants import Rgas, MMMass
from .vectors import calc_velocity_vec,vecmag
SMALL = 1e-13
from scipy.interpolate import interp1d

# The ratio of heat capacities of dry air
# From https://www.engineeringtoolbox.com/specific-heat-ratio-d_602.html
# 1st column: Temperature in degrees Celsius
# 2nd column: Cp/Cv
heatcapratios = np.array([(-40 ,1.401),
                          (-20 ,1.401),
                          (0   ,1.401),
                          (5   ,1.401),
                          (10  ,1.401),
                          (15  ,1.401),
                          (20  ,1.401),
                          (25  ,1.401),
                          (30  ,1.400),
                          (40  ,1.400),
                          (50  ,1.400),
                          (60  ,1.399),
                          (70  ,1.399),
                          (80  ,1.399),
                          (90  ,1.398),
                          (100 ,1.397),
                          (200 ,1.390),
                          (300 ,1.379),
                          (400 ,1.368),
                          (500 ,1.357),
                          (1000,1.321)])

gammaratio_dryair = interp1d(heatcapratios[:,0]+273.15,  # Convert °C to K
                             heatcapratios[:,1],
                             fill_value='extrapolate')


def Reynolds(rho_atmos,speedrel,d,T_atmos):
    """
    The celebrated and dimensionless Reynolds number!

    INPUTS
    ======
    rho_atmos   : Atmospheric mass density          [kg/m^3]
    speedrel    : Sphere speed rel. to atmos. winds [m/s   ]
    d           : Sphere diameter                   [m     ]
    T_atmos     : Air temperature                   [K     ]

    OUTPUT
    =======
    ReyN        : Reynolds number
    """


    mu = 1.458e-6 * T_atmos**(1.5)/(T_atmos+110.4) #dynamic viscosity
    ReyN = rho_atmos * speedrel * d / mu

    return ReyN+SMALL


def Mach(speedrel,T_atmos):
    """
    The celebrated and dimensionless Mach number (ratio of flow velocity to speed of sound)!

    INPUTS
    ======
    speedrel    : Sphere speed rel. to atmos. winds [m/s      ]
    gamma       : Ratio of specific heat            [dim.-less]
    T_atmos     : Air temperature                   [K        ]

    OUTPUT
    =======
    Ma          : Mach number
    """

    Ma = speedrel/np.sqrt(gammaratio_dryair(T_atmos)*Rgas*T_atmos/MMMass)

    return Ma


def DragCoeff(ReyN,M,T = 288.16, TW = 288.16):
    '''
    Input:
        - ReyN: Reynolds number
        - M: Mach number (velocity of the object divided by the speed of sound at that
            altitude range)
        - T: Air temperature;
        - TW: Temperature of the sphere (K).
    Output:
        - CD: Drag coefficient.
    Note:
        - To assume isothermal conditions, suppress T & TW.

    '''
    A0,A1,A2,A3,A4,A5 = 1.371,2.460e-4,-6.436e-7,5.2e-10,-1.796e-13,2.182e-17

    gamma = A0+A1*T+A2*T**2.+A3*T**3.+A4*T**4.+A5*T**5.

    S = M*(gamma/2)**.5
    CD = np.array(np.shape(ReyN))

    Tratio = TW/T

    if M <= 1.:
        CD = 24.*(ReyN +S*(4.33+((3.65-1.53*Tratio)/(1+0.353*Tratio))*np.exp(-.0247*ReyN/S)))**-1 +\
        np.exp(-0.5*M/(ReyN**.5))*(((4.5+0.38*(0.3*ReyN+0.48*ReyN**.5))/(1+0.03*ReyN+0.48*ReyN**.5))+\
        0.1*M**2.+0.2*M**8.)+(1-np.exp(-M/ReyN))*0.6*M
    elif M>1 and M<1.75:
        C175 = (0.9+0.34/(1.75**2) +1.86*((1.75/ReyN)**.5)*(2+(2./S**2. +\
                         1.058*((Tratio)**.5)/S - 1./(S**4))))/(1+1.86*(1.75/ReyN)**.5)
        C100 = 24.*(ReyN +S*(4.33+((3.65-1.53*Tratio)/(1+0.353*Tratio))*np.exp(-.0247*ReyN/S)))**-1 +\
        np.exp(-0.5/(ReyN**.5))*(((4.5+0.38*(0.3*ReyN+0.48*ReyN**.5))/(1+0.03*ReyN+0.48*ReyN**.5))+\
        0.1*M**2.+0.2**8.)+(1-np.exp(-1./ReyN))*0.6
        CD = C100 + (4./3.)*(M-1.)*(C175-C100)
    else:
        CD = (0.9+0.34/(M**2) +1.86*((M/ReyN)**.5)*(2+(2./S**2. + 1.058*((Tratio)**.5)/S -\
            1./(S**4))))/(1+1.86*(M/ReyN)**.5)

    return CD


def dragforce_vector(rho_atmos,A,Cd,vvec_rel):
    """
    Drag force vector

    INPUTS
    ======
    rho_atmos   : Atmospheric mass density             [kg/m^3]
    velrel      : Sphere velocity rel. to atmos. winds [m/s   ]
                  Shape should be [N,3], with N the number of measurements!
    A           : Sphere cross-sectional area          [m^2   ]
    Cd          : Drag coefficient

    OUTPUT
    =======
    drag        : Drag force vector                    [N     ]
    """

    return -rho_atmos*A*Cd*vecmag(vvec_rel)*vvec_rel/2


def calculate_dragaccel_vector(T,r,t,p,rdot,tdot,pdot,rho_atmos,T_atmos,T_sphere,v_neutr,sphere, Cd_modified = False):
    """
    INPUTS
    ============================

    T          : datetime object
    r          : radius                   [m]
    t          : colatitude               [rad]
    p          : longitude                [rad]
    rdot       : derivative of r wrt time [m/s]
    tdot       : derivative of t wrt time [rad/s]
    pdot       : derivative of p wrt time [rad/s]
    rho_atmos  : Mass density             [kg/m^3]
    T_atmos    : Atmospheric temperature  [K]
    T_sphere   : Sphere temperature       [K]
    v_neutr    : Neutral wind vector (in (radius,theta,phi) coordinates, NOT geocentric or geodetic!!!)
    sphere     : dictionary-like containing sphere properties (mass, radius) in SI units

    OUTPUT
    ======
    a_drag_vec : drag acceleration vector [m/s**2] in spherical coordinates (r,theta,phi)

    """

    # velocity vector
    vvec = calc_velocity_vec(T,r,t,p,rdot,tdot,pdot)

    # velocity relative to neutral winds
    vvec_rel = vvec-v_neutr

    # speed relative to neutral winds
    speedrel = vecmag(vvec_rel)[0]

    # Get Reynolds, Mach, drag coeff
    ReyN = Reynolds(rho_atmos,speedrel,sphere['d'],T_atmos)
    Ma = Mach(speedrel,T_atmos)

    Cd = DragCoeff(ReyN,Ma,
                   T=T_atmos,
                   TW=T_sphere)

    if Cd_modified:
        nCd = np.size(Cd)
        randomCd = np.random.uniform(0.5, 1.5, nCd)
        #print('Random uncertainty on Cd active...')
        Cd = Cd * randomCd

    a_drag_vec = dragforce_vector(rho_atmos,sphere['A'],Cd,vvec_rel)/sphere['mass']

    return a_drag_vec.ravel()
