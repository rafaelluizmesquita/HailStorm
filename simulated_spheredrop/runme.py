import numpy as np
from scipy.interpolate import interp1d
##TO DO:
# Code up air drag force
# Code up all equations of motion
# Consider rotating rocket position, velocity to geocentric coords?

Rgas = 8.314463 #J/K/mol
MMMass = 0.02897 #kg/mol, mean molar mass for dry air
RE = 6371.2 # km # Geomagnetic reference radius
g0 = 9.8 #Gravitational acceleration at Earth's surface
Omega = 2*np.pi/(60*60*24)      # Earth's rotation, rad/s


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

#Vector functions
def dotprod(a,b):
    """
    dp = dotprod(a,b)

    Assuming a and b are arrays of N three-dimensional vectors 
    (i.e., they have shape (N, 3)), return an array of N values.

    Each value corresponding to the dot products of a pair of vectors in a and b.

    SMH
    Birkeland Centre for Space Science
    2020-10-02
    """

    return np.einsum('ij,ij->i',a,b)


def crossprod(a,b):
    """
    As in dotprod, here we assume that the vectors themselves 
    are indexed by the zeroth axis (i.e., rows), and the vector 
    components by the first axis (i.e., columns).
    """
    return np.cross(a,b,axis=1)


def vecmag(a):
    return np.sqrt(dotprod(a,a))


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
    
    if M <= 1.:
        CD = 24.*(ReyN +S*(4.33+((3.65-1.53*TW/T)/(1+0.353*TW/T))*np.exp(-.0247*ReyN/S)))**-1 +\
        np.exp(-0.5*M/(ReyN**.5))*(((4.5+0.38*(0.3*ReyN+0.48*ReyN**.5))/(1+0.03*ReyN+0.48*ReyN**.5))+\
        0.1*M**2.+0.2*M**8.)+(1-np.exp(-M/ReyN))*0.6*M
    elif M>1 and M<1.75:
        C175 = (0.9+0.34/(1.75**2) +1.86*((1.75/ReyN)**.5)*(2+(2./S**2. +\
                         1.058*((TW/T)**.5)/S - 1./(S**4))))/(1+1.86*(1.75/ReyN)**.5)
        C100 = 24.*(ReyN +S*(4.33+((3.65-1.53*TW/T)/(1+0.353*TW/T))*np.exp(-.0247*ReyN/S)))**-1 +\
        np.exp(-0.5/(ReyN**.5))*(((4.5+0.38*(0.3*ReyN+0.48*ReyN**.5))/(1+0.03*ReyN+0.48*ReyN**.5))+\
        0.1*M**2.+0.2**8.)+(1-np.exp(-1./ReyN))*0.6
        CD = C100 + (4./3.)*(M-1.)*(C175-C100)
    else:
        CD = (0.9+0.34/(M**2) +1.86*((M/ReyN)**.5)*(2+(2./S**2. + 1.058*((TW/T)**.5)/S -\
            1./(S**4))))/(1+1.86*(M/ReyN)**.5)
        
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
    ReyN = rho * v_rel * d / mu
    return ReyN


def Mach(v_rel,T_atmos):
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

    
def dragforce_vector(rho,A,Cd,velrel):
    """
    Drag force vector

    INPUTS
    ======
    rho         : Atmospheric mass density             [kg/m^3]
    velrel      : Sphere velocity rel. to atmos. winds [m/s   ]
                  Shape should be [N,3], with N meas!
    A           : Sphere cross-sectional area          [m^2   ]
    Cd          : Drag coefficient
                                                       
    OUTPUT                                             
    =======                                            
    drag        : Drag force vector                    [N     ]
    """

    return rho*A*Cd*vecmag(velrel)*velrel/2


def gravity_and_buoyancy_force(Msphere,Vsphere,h_km,rho):
    """
    Radial component of gravitational acceleration given altitude

    Msphere     : Sphere mass                          [kg]
    Vsphere     : Sphere volume                        [m^3]
    h_km        : Altitude                             [km]
    rho         : Atmospheric mass density             [kg/m^3]
    """

    # First term is buoyancy, which pushes sphere UP and out of atmosphere, and second is gravity, which pulls sphere DOWN
    return g0 * (RE/(RE+h_km))**2 * (rho*Vsphere-Msphere)

def gravity_accel(h_km):
    """
    Radial component of gravitational acceleration given altitude

    h_km       : Altitude                             [km]
    """

    return -g0 * (RE/(RE+h_km))**2


def atmosdens_model(h_km,h0_km=500,n0=1e13,H_km=50,kgmol=MMMass):
    """
    Get mass density at given altitude

    n0 : Number density
    """
    n0_mol = n0/6.02214076e23
    return MMMass*n0_mol * np.exp(-(h_km-k0_km)/H_km)


def frdotdot(T,r,t,p,
             rdot,tdot,pdot,
             a_drag_r,a_gravandbuoyancy_r):

    rdotdot = a_drag_r + a_gravandbuoyancy_r + r * (tdot**2 + np.sin(t)**2 * (pdot+Omega))

    return rdotdot

def ftdotdot(T,r,t,p,
             rdot,tdot,pdot,
             a_drag_t):

    tdotdot = a_drag_t/r -2*rdot*tdot/r + np.sin(t)*np.cos(t) * (pdot + Omega)**2

    return tdotdot


def fpdotdot(T,r,t,p,
             rdot,tdot,pdot,
             a_drag_p):

    pdotdot = a_drag_p/r/np.sin(t) -2 * (pdot+Omega) * (rdot/r + tdot/np.tan(t))

    return pdotdot

def frdot(T,r,t,p,
          rdot,tdot,pdot):
    return rdot

def ftdot(T,r,t,p,
          rdot,tdot,pdot):
    return tdot

def fpdot(T,r,t,p,
          rdot,tdot,pdot):
    return pdot

# Velocities in theta and phi direction
tvel = lambda r,t,p,rdot,tdot,pdot: r*tdot
pvel = lambda r,t,p,rdot,tdot,pdot: r*np.sin(t)*pdot


    nsteps = int((t_end-t0)//h)+2

    ts = np.arange(t0,t_end+h,h)


# yvector has to be [r,t,p,rdot,tdot,pdot]
# then dy/dT = f, with
# dy/dt vector is [rdot, tdot, pdot, rdotdot, tdotdot, pdotdot]
# f is [frdot,ftdot,fpdot,frdotdot,ftdotdot,fpdotdot]



r0,t0,p0 = (RE+100)*1000,np.pi/2,0
vr0,vt0,vp0 = 0,1000,0         # m/s


t0 = 0
t_end = 100
h = 0.1                         # NOTE: time step in s!

nsteps = int((t_end-t0)//h)+2
Ts = np.arange(t0,t_end+h,h)
# nsteps = 1000

rarr,tarr,parr = np.zeros(nsteps),np.zeros(nsteps),np.zeros(nsteps)
rdotarr,tdotarr,pdotarr = np.zeros(nsteps),np.zeros(nsteps),np.zeros(nsteps)
rvelarr,tvelarr,pvelarr = np.zeros(nsteps),np.zeros(nsteps),np.zeros(nsteps)
altarr = np.zeros(nsteps)
rhoarr = np.zeros(nsteps)

rarr[0] = r0
tarr[0] = t0
parr[0] = p0

rdotarr[0] = vr0
tdotarr[0] = vt0/r0
pdotarr[0] = vp0/r0/np.sin(t0)

altarr[0] = (rarr[0]-RE)/1000
rhoarr[0] = atmosdens_model(h_km)

Msphere = 1                     # kg
sphradius = .1                  # m
Vsphere = 4/3*np.pi*sphradius**3      # m^3
Asphere = np.pi*sphradius**2    # m^2
dSphere = sphradius*2

v_neutr = np.array([0,0,0]).reshape((1,3))
T_atmos = 288.                   # K

def calc_velocity_vec(T,r,t,p,rdot,tdot,pdot):
    return np.array([rdot,r*tdot,r*np.sin(t)*pdot]).reshape((1,3))


i = 0
while i < nsteps:

    T = Ts[i]
    r,t,p = rarr[i],tarr[i],parr[i]
    rdot,tdot,pdot = rdotarr[i],tdotarr[i],pdotarr[i]

    h_km = altarr[i]
    rho = rhoarr[i]

    # Get neutral wind speed, atmospheric temperature HERE
    T_atmos = T_atmos
    v_neutr = v_neutr
    T_sphere = T_atmos          # Assume sphere is in thermal equilibrium

    # velocity vector
    vvec = calc_velocity_vec(T,r,t,p,rdot,tdot,pdot)

    # velocity relative to neutral winds
    v_rel = vvec-v_neutr

    # Get Reynolds, Mach, drag coeff
    ReyN = Reynolds(rho,v_rel,dSphere,T_atmos):
    Ma = Mach(v_rel,T_atmos)
    Cd = DragCoeff(ReyN,Ma,
                   T=T_atmos,
                   TW=T_atmos):

    a_drag_vec = dragforce_vector(rho,Asphere,Cd,v_rel)/Msphere

    a_drag_r,a_drag_t,a_drag_p = a_drag_vec

    # Get gravity
    a_gravandbuoyancy_r = gravity_and_buoyancy_force(Msphere,Vsphere,h_km,rho)

    rtpargs1 = (T,r,t,p,rdot,tdot,pdot)
    k1vec = np.array([frdot(*rtpargs1),
                      ftdot(*rtpargs1),
                      fpdot(*rtpargs1),
                      frdotdot(*rtpargs1,a_drag_r,a_gravandbuoyancy_r),
                      ftdotdot(*rtpargs1,a_drag_t),
                      fpdotdot(*rtpargs1,a_drag_p)])
    rtpargs2 = (T+h/2,r+h*k1vec[0]/2,t+h*k1vec[1]/2,p+h*k1vec[2]/2,
                rdot+h*k1vec[3]/2,tdot+h*k1vec[4]/2,pdot+h*k1vec[5]/2)
    # NEED TO ALSO UPDATE DRAGFORCE VECTOR AND 
    k2vec = np.array(

    k1vec = [


    i+= 1
