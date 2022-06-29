import numpy as np
from .constants import RE,Omega  # rate of Earth's rotation
"""
Equations of motion for an object in a rotating frame of reference, 
subject to forces of gravity, buoyancy, and drag

# In terms of Wikipedia article variables (https://en.wikipedia.org/wiki/Runge%E2%80%93Kutta_methods)
# yvector has to be [r,t,p,rdot,tdot,pdot]
# then dy/dT = f, with
# dy/dt vector is [rdot, tdot, pdot, rdotdot, tdotdot, pdotdot]
# f is [frdot,ftdot,fpdot,frdotdot,ftdotdot,fpdotdot]

In each function,
T   : Datetime
r   : radius                    [m]
t   : theta/colatitude          [rad]
p   : phi/longitude             [rad]
rdot: Time derivative of radius [m/s]
tdot: Time derivative of colat  [rad/s]
pdot: Time derivative of lon    [rad/s]

"""

def frdotdot(T,r,t,p,
             rdot,tdot,pdot,
             a_drag_r,a_gravandbuoyancy_r,
             Omega=Omega):

    rdotdot = a_drag_r + a_gravandbuoyancy_r + r * (tdot**2 + np.sin(t)**2 * (pdot+Omega)**2)

    return rdotdot


def ftdotdot(T,r,t,p,
             rdot,tdot,pdot,
             a_drag_t,
             Omega=Omega):

    tdotdot = a_drag_t/r -2*rdot*tdot/r + np.sin(t)*np.cos(t) * (pdot + Omega)**2

    return tdotdot


def fpdotdot(T,r,t,p,
             rdot,tdot,pdot,
             a_drag_p,
             Omega=Omega):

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


def centrifugal_coriolis(T,r,t,p,
                         rdot,tdot,pdot,
                         Omega=Omega):

    rdotdot = r * np.sin(t)**2 * (2*Omega*pdot+Omega**2)
    tdotdot = np.sin(t)*np.cos(t) * (2*Omega*pdot+Omega**2)
    pdotdot = -2 * Omega * (rdot/r + tdot/np.tan(t))

    return np.array([rdotdot,tdotdot,pdotdot])
