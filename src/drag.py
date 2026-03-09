import numpy as np
from scipy.special import erf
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


# Species molar masses [kg/mol] for composition-aware thermodynamics.
SPECIES_MOLAR_MASS = {
    "N2": 28.0134e-3,
    "O2": 31.9988e-3,
    "O": 15.999e-3,
    "He": 4.002602e-3,
    "H": 1.00784e-3,
    "Ar": 39.948e-3,
    "N": 14.0067e-3,
    "NO": 30.0061e-3,
}

MONOATOMIC_SPECIES = {"O", "He", "H", "Ar", "N"}
DIATOMIC_SPECIES = {"N2", "O2", "NO"}


def msis_species_to_mixture_properties(species_number_density):
    """
    Convert PyMSIS species number densities to mixture thermodynamic properties.

    Uses a first-order model:
    - monatomic species: cp=(5/2)R_i, cv=(3/2)R_i
    - diatomic species:  cp=(7/2)R_i, cv=(5/2)R_i
    """
    if species_number_density is None:
        raise ValueError("species_number_density must be provided")

    n = {}
    for sp in SPECIES_MOLAR_MASS:
        n[sp] = max(float(species_number_density.get(sp, 0.0)), 0.0)

    n_tot = sum(n.values())
    n_tot_safe = max(n_tot, SMALL)

    # Mole fractions
    x = {sp: n[sp] / n_tot_safe for sp in SPECIES_MOLAR_MASS}

    # Mean molecular mass
    M_mix = sum(x[sp] * SPECIES_MOLAR_MASS[sp] for sp in SPECIES_MOLAR_MASS)
    M_mix_safe = max(M_mix, SMALL)

    # Mass fractions
    Y = {sp: x[sp] * SPECIES_MOLAR_MASS[sp] / M_mix_safe for sp in SPECIES_MOLAR_MASS}

    # Species cp/cv via simple mono/diatomic model
    cp_i = {}
    cv_i = {}
    for sp, Mi in SPECIES_MOLAR_MASS.items():
        Ri = Rgas / Mi
        if sp in MONOATOMIC_SPECIES:
            cp_i[sp] = 2.5 * Ri
            cv_i[sp] = 1.5 * Ri
        elif sp in DIATOMIC_SPECIES:
            cp_i[sp] = 3.5 * Ri
            cv_i[sp] = 2.5 * Ri
        else:
            raise ValueError(f"Unhandled species '{sp}'")

    cp_mix = sum(Y[sp] * cp_i[sp] for sp in SPECIES_MOLAR_MASS)
    R_mix = Rgas / M_mix_safe
    cv_mix = cp_mix - R_mix
    gamma_mix = cp_mix / max(cv_mix, SMALL)

    return {
        "x": x,
        "Y": Y,
        "M_mix": M_mix,
        "R_mix": R_mix,
        "cp_mix": cp_mix,
        "cv_mix": cv_mix,
        "gamma_mix": gamma_mix,
    }


def gamma_mixture_from_species(species_number_density):
    return msis_species_to_mixture_properties(species_number_density)["gamma_mix"]


def mean_molecular_mass_from_species(species_number_density):
    return msis_species_to_mixture_properties(species_number_density)["M_mix"]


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


def Mach(speedrel, T_atmos, gamma=None, Mmix=None, species_number_density=None):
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

    if species_number_density is not None:
        mix = msis_species_to_mixture_properties(species_number_density)
        gamma_use = mix["gamma_mix"]
        Mmix_use = mix["M_mix"]
    elif (gamma is not None) and (Mmix is not None):
        gamma_use = gamma
        Mmix_use = Mmix
    else:
        gamma_use = gammaratio_dryair(T_atmos)
        Mmix_use = MMMass

    Ma = speedrel/np.sqrt(np.maximum(gamma_use, SMALL) * Rgas * T_atmos / np.maximum(Mmix_use, SMALL))

    return Ma


def _dragcoeff_legacy_scalar(ReyN, M, T=288.16, TW=288.16):
    """
    Scalar legacy drag coefficient implementation preserved verbatim.
    """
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


def DragCoeffLegacy(ReyN,M,T = 288.16, TW = 288.16):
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
    ReyN_arr = np.asarray(ReyN, dtype=float)
    M_arr = np.asarray(M, dtype=float)
    T_arr = np.asarray(T, dtype=float)
    TW_arr = np.asarray(TW, dtype=float)

    ReyN_b, M_b, T_b, TW_b = np.broadcast_arrays(ReyN_arr, M_arr, T_arr, TW_arr)
    out = np.empty_like(ReyN_b, dtype=float)

    for idx in np.ndindex(ReyN_b.shape):
        out[idx] = _dragcoeff_legacy_scalar(
            float(ReyN_b[idx]),
            float(M_b[idx]),
            float(T_b[idx]),
            float(TW_b[idx]),
        )

    return out.item() if out.shape == () else out


def SpeedRatio(M, gamma):
    """Most-probable-speed ratio S used in free-molecular drag relations."""
    M = np.asarray(M, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    return M * np.sqrt(np.maximum(gamma, SMALL) / 2.0)


def Knudsen(ReyN, M, gamma=None, T_atmos=288.16, method="mach_re", species_number_density=None):
    """
    Estimate Knudsen number.

    Default method follows:
      Kn = sqrt(gamma*pi/2) * M / Re
    """
    ReyN = np.asarray(ReyN, dtype=float)
    M = np.asarray(M, dtype=float)

    if gamma is None:
        if species_number_density is not None:
            gamma = gamma_mixture_from_species(species_number_density)
        else:
            gamma = gammaratio_dryair(T_atmos)
    gamma = np.asarray(gamma, dtype=float)

    if method != "mach_re":
        raise ValueError(f"Unsupported knudsen method '{method}'. Use 'mach_re'.")

    Re_safe = np.maximum(np.abs(ReyN), SMALL)
    Kn = np.sqrt(np.maximum(gamma, SMALL) * np.pi / 2.0) * np.abs(M) / Re_safe
    return np.maximum(Kn, SMALL)


def DragCoeffAllRegime(ReyN, M, T=288.16, TW=288.16, kn_method="mach_re", gamma=None):
    """
    Loth et al. (2021)-style all-regime sphere Cd model.
    """
    ReyN = np.asarray(ReyN, dtype=float)
    M = np.asarray(M, dtype=float)

    ReyN, M = np.broadcast_arrays(ReyN, M)
    Re = np.maximum(np.abs(ReyN), SMALL)
    M_safe = np.maximum(M, SMALL)

    if gamma is None:
        gamma = gammaratio_dryair(T)
    gamma = np.asarray(gamma, dtype=float)
    gamma = np.broadcast_to(gamma, Re.shape)

    Kn = Knudsen(Re, M, gamma=gamma, method=kn_method)

    # Branch 1: compression-dominated (Re > 45)
    CM = np.where(
        M < 1.5,
        1.65 + 0.65 * np.tanh(4.0 * M - 3.4),
        2.18 - 0.13 * np.tanh(0.9 * M - 2.7),
    )
    GM = np.where(
        M < 0.8,
        166.0 * M**3 + 3.29 * M**2 - 10.9 * M + 20.0,
        5.0 + 40.0 * M_safe**(-3),
    )
    HM = np.where(
        M < 1.0,
        0.0239 * M**3 + 0.212 * M**2 - 0.074 * M + 1.0,
        0.93 + 1.0 / (3.5 + M**5),
    )
    Cd_comp = (24.0 / Re) * (1.0 + 0.15 * Re**0.687) * HM + (
        0.42 * CM
    ) / (1.0 + 42500.0 / (Re ** (1.16 * CM)) + GM / (Re**0.5))

    # Branch 2: rarefaction-dominated (Re <= 45)
    fKn = 1.0 / (1.0 + Kn * (2.514 + 0.8 * np.exp(-0.55 / np.maximum(Kn, SMALL))))
    Cd_kn_re = (24.0 / Re) * (1.0 + 0.15 * Re**0.687) * fKn

    s = SpeedRatio(M, gamma)
    s_safe = np.maximum(s, SMALL)
    Cd_fm = (
        ((1.0 + 2.0 * s_safe**2) * np.exp(-s_safe**2)) / (s_safe**3 * np.sqrt(np.pi))
        + ((4.0 * s_safe**4 + 4.0 * s_safe**2 - 1.0) * erf(s_safe)) / (2.0 * s_safe**4)
        + 2.0 / (3.0 * s_safe) * np.sqrt(np.pi)
    )

    JM = np.where(
        M <= 1.0,
        2.26 - 0.1 / M_safe + 0.14 / (M_safe**3),
        1.6 + 0.25 / M_safe + 0.11 / (M_safe**2) + 0.44 / (M_safe**3),
    )
    Cd_fm_re = Cd_fm / (1.0 + ((Cd_fm / np.maximum(JM, SMALL)) - 1.0) * np.sqrt(Re / 45.0))
    Cd_rare = (Cd_kn_re + M**4 * Cd_fm_re) / (1.0 + M**4)

    Cd_all = np.where(Re > 45.0, Cd_comp, Cd_rare)
    Cd_all = np.maximum(np.where(np.isfinite(Cd_all), Cd_all, SMALL), SMALL)
    return Cd_all.item() if Cd_all.shape == () else Cd_all


def DragCoeff(ReyN, M, T=288.16, TW=288.16, model="legacy", kn_method="mach_re", gamma=None):
    """
    Backward-compatible drag coefficient API.
    Default model is legacy and preserves old behavior.
    """
    model_norm = str(model).strip().lower()
    if model_norm == "legacy":
        return DragCoeffLegacy(ReyN, M, T=T, TW=TW)
    if model_norm in ("all_regime", "all-regime", "rarefaction", "rarefaction_aware"):
        return DragCoeffAllRegime(ReyN, M, T=T, TW=TW, kn_method=kn_method, gamma=gamma)
    raise ValueError(f"Unsupported drag model '{model}'. Use 'legacy' or 'all_regime'.")


def compare_drag_models(Re, M, gamma=1.4):
    """
    Tiny helper to compare legacy and all-regime Cd models.
    """
    Re = np.asarray(Re, dtype=float)
    M = np.asarray(M, dtype=float)
    gamma = np.asarray(gamma, dtype=float)

    Re, M, gamma = np.broadcast_arrays(Re, M, gamma)
    Kn = Knudsen(Re, M, gamma=gamma, method="mach_re")

    Cd_legacy = DragCoeffLegacy(Re, M)
    Cd_all = DragCoeffAllRegime(Re, M, gamma=gamma)

    abs_diff = np.abs(Cd_all - Cd_legacy)
    rel_diff = abs_diff / np.maximum(np.abs(Cd_legacy), SMALL)

    return dict(
        Re=Re,
        M=M,
        Kn=Kn,
        Cd_legacy=Cd_legacy,
        Cd_all_regime=Cd_all,
        abs_diff=abs_diff,
        rel_diff=rel_diff,
    )
    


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
