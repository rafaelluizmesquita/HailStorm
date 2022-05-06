import numpy as np
from scipy.interpolate import interp1d
##TO DO:
# Code up air drag force
# Code up all equations of motion
# Consider rotating rocket position, velocity to geocentric coords?

Rgas = 8.314463 #J/K/mol
MMMass = 0.02897 #kg/mol, mean molar mass for dry air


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

def DragCoeff(RE,M,T = 288.16, TW = 288.16):
    '''
    Input:
        - RE: Reynolds number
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
    CD = np.array(np.shape(RE))
    
    if M <= 1.:
        CD = 24.*(RE +S*(4.33+((3.65-1.53*TW/T)/(1+0.353*TW/T))*np.exp(-.0247*RE/S)))**-1 +\
        np.exp(-0.5*M/(RE**.5))*(((4.5+0.38*(0.3*RE+0.48*RE**.5))/(1+0.03*RE+0.48*RE**.5))+\
        0.1*M**2.+0.2*M**8.)+(1-np.exp(-M/RE))*0.6*M
    elif M>1 and M<1.75:
        C175 = (0.9+0.34/(1.75**2) +1.86*((1.75/RE)**.5)*(2+(2./S**2. +\
                         1.058*((TW/T)**.5)/S - 1./(S**4))))/(1+1.86*(1.75/RE)**.5)
        C100 = 24.*(RE +S*(4.33+((3.65-1.53*TW/T)/(1+0.353*TW/T))*np.exp(-.0247*RE/S)))**-1 +\
        np.exp(-0.5/(RE**.5))*(((4.5+0.38*(0.3*RE+0.48*RE**.5))/(1+0.03*RE+0.48*RE**.5))+\
        0.1*M**2.+0.2**8.)+(1-np.exp(-1./RE))*0.6
        CD = C100 + (4./3.)*(M-1.)*(C175-C100)
    else:
        CD = (0.9+0.34/(M**2) +1.86*((M/RE)**.5)*(2+(2./S**2. + 1.058*((TW/T)**.5)/S -\
            1./(S**4))))/(1+1.86*(M/RE)**.5)
        
    return CD


def Reynolds(rho,v_rel,d,T_atmos):
    """
    The celebrated and dimensionless Reynolds number!

    INPUTS
    ======
    rho         : Atmospheric mass density          [kg/m^3]
    v_rel       : Sphere speed rel. to atmos. winds [m/s   ]
    d           : Sphere diameter                   [m     ]
    T_atmos     : Air temperature                   [K     ]

    OUTPUT
    =======
    ReyN        : Reynolds number 
    """
    

    mu = 1.458e-6 * T_atmos**(1.5)/(T_atmos+110.4)
    ReyN = rho * v_rel * L / mu
    return ReyN


def Mach(v_rel,gamma,T_atmos):
    """
    The celebrated and dimensionless Mach number (ratio of flow velocity to speed of sound)!

    INPUTS
    ======
    v_rel       : Sphere speed rel. to atmos. winds [m/s      ]
    gamma       : Ratio of specific heat            [dim.-less]
    T_atmos     : Air temperature                   [K        ]

    OUTPUT
    =======
    Ma          : Mach number 
    """
    
    Ma = v_rel/np.sqrt(gammaratio_dryair(T_atmos)*Rgas*T_atmos/MMMass)
    return Ma

    
