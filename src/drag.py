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

    T_safe = max(np.abs(float(T_atmos)), SMALL)
    d_safe = max(np.abs(float(d)), SMALL)
    speed_safe = np.abs(float(speedrel))
    rho_safe = np.abs(float(rho_atmos))

    mu = 1.458e-6 * T_safe**(1.5)/(T_safe+110.4) #dynamic viscosity
    ReyN = rho_safe * speed_safe * d_safe / max(mu, SMALL)

    return max(ReyN, SMALL)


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
    Re = max(np.abs(float(ReyN)), SMALL)
    M = max(np.abs(float(M)), SMALL)
    T = max(np.abs(float(T)), SMALL)
    TW = max(np.abs(float(TW)), SMALL)

    A0,A1,A2,A3,A4,A5 = 1.371,2.460e-4,-6.436e-7,5.2e-10,-1.796e-13,2.182e-17

    gamma = A0+A1*T+A2*T**2.+A3*T**3.+A4*T**4.+A5*T**5.
    gamma = max(gamma, SMALL)

    S = M*(gamma/2)**.5
    S = max(S, SMALL)
    CD = SMALL

    Tratio = TW/T

    if M <= 1.:
        CD = 24.*(Re +S*(4.33+((3.65-1.53*Tratio)/(1+0.353*Tratio))*np.exp(-.0247*Re/S)))**-1 +\
        np.exp(-0.5*M/(Re**.5))*(((4.5+0.38*(0.3*Re+0.48*Re**.5))/(1+0.03*Re+0.48*Re**.5))+\
        0.1*M**2.+0.2*M**8.)+(1-np.exp(-M/Re))*0.6*M
    elif M>1 and M<1.75:
        C175 = (0.9+0.34/(1.75**2) +1.86*((1.75/Re)**.5)*(2+(2./S**2. +\
                         1.058*((Tratio)**.5)/S - 1./(S**4))))/(1+1.86*(1.75/Re)**.5)
        C100 = 24.*(Re +S*(4.33+((3.65-1.53*Tratio)/(1+0.353*Tratio))*np.exp(-.0247*Re/S)))**-1 +\
        np.exp(-0.5/(Re**.5))*(((4.5+0.38*(0.3*Re+0.48*Re**.5))/(1+0.03*Re+0.48*Re**.5))+\
        0.1*M**2.+0.2**8.)+(1-np.exp(-1./Re))*0.6
        CD = C100 + (4./3.)*(M-1.)*(C175-C100)
    else:
        CD = (0.9+0.34/(M**2) +1.86*((M/Re)**.5)*(2+(2./S**2. + 1.058*((Tratio)**.5)/S -\
            1./(S**4))))/(1+1.86*(M/Re)**.5)

    if not np.isfinite(CD):
        return SMALL
    return max(float(np.real(CD)), SMALL)


def DragCoeffLegacy(
    ReyN,
    M,
    T=288.16,
    TW=288.16,
    smooth_transitions=False,
    m1_delta_log10=0.03,
    m175_delta_log10=0.05,
):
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

    if not smooth_transitions:
        out = np.empty_like(ReyN_b, dtype=float)
        for idx in np.ndindex(ReyN_b.shape):
            out[idx] = _dragcoeff_legacy_scalar(
                float(ReyN_b[idx]),
                float(M_b[idx]),
                float(T_b[idx]),
                float(TW_b[idx]),
            )
        return out.item() if out.shape == () else out

    # Smoothed legacy branch for visualization and stable transitions.
    Re = np.maximum(np.abs(ReyN_b), SMALL)
    Mv = M_b
    M_safe = np.maximum(np.abs(Mv), SMALL)
    T_safe = np.maximum(T_b, SMALL)

    A0,A1,A2,A3,A4,A5 = 1.371,2.460e-4,-6.436e-7,5.2e-10,-1.796e-13,2.182e-17
    gamma = A0 + A1*T_safe + A2*T_safe**2 + A3*T_safe**3 + A4*T_safe**4 + A5*T_safe**5
    S = np.maximum(Mv * np.sqrt(np.maximum(gamma, SMALL) / 2.0), SMALL)
    Tratio = np.maximum(TW_b / T_safe, SMALL)

    cd_lo = 24.0 * (
        Re + S * (4.33 + ((3.65 - 1.53 * Tratio) / (1.0 + 0.353 * Tratio)) * np.exp(-0.0247 * Re / S))
    ) ** -1 + np.exp(-0.5 * Mv / np.sqrt(Re)) * (
        ((4.5 + 0.38 * (0.3 * Re + 0.48 * np.sqrt(Re))) / (1.0 + 0.03 * Re + 0.48 * np.sqrt(Re)))
        + 0.1 * Mv**2
        + 0.2 * Mv**8
    ) + (1.0 - np.exp(-Mv / Re)) * 0.6 * Mv

    C175 = (
        0.9 + 0.34 / (1.75**2) + 1.86 * np.sqrt(1.75 / Re) * (2.0 + (2.0 / S**2 + 1.058 * np.sqrt(Tratio) / S - 1.0 / S**4))
    ) / (1.0 + 1.86 * np.sqrt(1.75 / Re))
    C100 = 24.0 * (
        Re + S * (4.33 + ((3.65 - 1.53 * Tratio) / (1.0 + 0.353 * Tratio)) * np.exp(-0.0247 * Re / S))
    ) ** -1 + np.exp(-0.5 / np.sqrt(Re)) * (
        ((4.5 + 0.38 * (0.3 * Re + 0.48 * np.sqrt(Re))) / (1.0 + 0.03 * Re + 0.48 * np.sqrt(Re)))
        + 0.1 * Mv**2
        + 0.2**8
    ) + (1.0 - np.exp(-1.0 / Re)) * 0.6
    cd_mid = C100 + (4.0 / 3.0) * (Mv - 1.0) * (C175 - C100)

    cd_hi = (
        0.9 + 0.34 / np.maximum(M_safe**2, SMALL)
        + 1.86 * np.sqrt(M_safe / Re) * (2.0 + (2.0 / S**2 + 1.058 * np.sqrt(Tratio) / S - 1.0 / S**4))
    ) / (1.0 + 1.86 * np.sqrt(M_safe / Re))

    cd_lm = _compact_log_linear_blend(cd_lo, cd_mid, M_safe, x0=1.0, delta_log10=m1_delta_log10)
    cd = _compact_log_linear_blend(cd_lm, cd_hi, M_safe, x0=1.75, delta_log10=m175_delta_log10)
    cd = np.maximum(np.where(np.isfinite(cd), cd, SMALL), SMALL)
    return cd.item() if cd.shape == () else cd


def SpeedRatio(M, gamma):
    """Most-probable-speed ratio S used in free-molecular drag relations."""
    M = np.asarray(M, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    return M * np.sqrt(np.maximum(gamma, SMALL) / 2.0)

def _smooth_blend(low_val, high_val, x, x0, width):
    """
    Smoothly blend low/high branch values around x0 using tanh weight.
    """
    w = 0.5 * (1.0 + np.tanh((x - x0) / max(width, SMALL)))
    return (1.0 - w) * low_val + w * high_val

def _compact_log_linear_blend(low_val, high_val, x, x0, delta_log10):
    """
    Compact linear blend in log10-space:
    - 100% low branch for x <= x0/10^delta
    - 100% high branch for x >= x0*10^delta
    - linear blend in-between
    """
    x = np.asarray(x, dtype=float)
    lx = np.log10(np.maximum(x, SMALL))
    l0 = np.log10(max(float(x0), SMALL))
    dl = max(float(delta_log10), SMALL)
    t = (lx - (l0 - dl)) / (2.0 * dl)
    w = np.clip(t, 0.0, 1.0)
    return (1.0 - w) * low_val + w * high_val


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
    CM_lo = 1.65 + 0.65 * np.tanh(4.0 * M - 3.4)
    CM_hi = 2.18 - 0.13 * np.tanh(0.9 * M - 2.7)
    CM = _smooth_blend(CM_lo, CM_hi, M, x0=1.5, width=0.05)

    GM_lo = 166.0 * M**3 + 3.29 * M**2 - 10.9 * M + 20.0
    GM_hi = 5.0 + 40.0 * M_safe**(-3)
    GM = _smooth_blend(GM_lo, GM_hi, M, x0=0.8, width=0.04)

    HM_lo = 0.0239 * M**3 + 0.212 * M**2 - 0.074 * M + 1.0
    HM_hi = 0.93 + 1.0 / (3.5 + M**5)
    HM = _smooth_blend(HM_lo, HM_hi, M, x0=1.0, width=0.04)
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

    JM_lo = 2.26 - 0.1 / M_safe + 0.14 / (M_safe**3)
    JM_hi = 1.6 + 0.25 / M_safe + 0.11 / (M_safe**2) + 0.44 / (M_safe**3)
    JM = _smooth_blend(JM_lo, JM_hi, M, x0=1.0, width=0.04)
    Cd_fm_re = Cd_fm / (1.0 + ((Cd_fm / np.maximum(JM, SMALL)) - 1.0) * np.sqrt(Re / 45.0))
    Cd_rare = (Cd_kn_re + M**4 * Cd_fm_re) / (1.0 + M**4)

    # Smooth transition around Re=45 to avoid a hard regime discontinuity.
    # Blend band is defined in log(Re) space for scale invariance.
    Re0 = 45.0
    blend_halfwidth_log10 = 0.075  # ~ +/-18% around Re0
    x = (np.log10(Re) - np.log10(Re0)) / blend_halfwidth_log10
    w = 0.5 * (1.0 + np.tanh(x))  # 0->rare branch, 1->compression branch

    Cd_all = (1.0 - w) * Cd_rare + w * Cd_comp
    Cd_all = np.maximum(np.where(np.isfinite(Cd_all), Cd_all, SMALL), SMALL)
    return Cd_all.item() if Cd_all.shape == () else Cd_all


def DragCoeff(
    ReyN,
    M,
    T=288.16,
    TW=288.16,
    model="all_regime",
    kn_method="mach_re",
    gamma=None,
    legacy_smooth=False,
    legacy_m1_delta_log10=0.03,
    legacy_m175_delta_log10=0.05,
    legacy_m1_width=None,
    legacy_m175_width=None,
):
    """
    Drag coefficient API with selectable model.
    Default model is all_regime; legacy remains available.
    """
    # Backward-compatible aliases from earlier smoothing parameter names.
    if legacy_m1_width is not None:
        legacy_m1_delta_log10 = legacy_m1_width
    if legacy_m175_width is not None:
        legacy_m175_delta_log10 = legacy_m175_width

    model_norm = str(model).strip().lower()
    if model_norm == "legacy":
        return DragCoeffLegacy(
            ReyN,
            M,
            T=T,
            TW=TW,
            smooth_transitions=legacy_smooth,
            m1_delta_log10=legacy_m1_delta_log10,
            m175_delta_log10=legacy_m175_delta_log10,
        )
    if model_norm in ("legacy_smooth", "legacy-smooth"):
        return DragCoeffLegacy(
            ReyN,
            M,
            T=T,
            TW=TW,
            smooth_transitions=True,
            m1_delta_log10=legacy_m1_delta_log10,
            m175_delta_log10=legacy_m175_delta_log10,
        )
    if model_norm in ("all_regime", "all-regime", "rarefaction", "rarefaction_aware"):
        return DragCoeffAllRegime(ReyN, M, T=T, TW=TW, kn_method=kn_method, gamma=gamma)
    independent_variants = {
        "independent_truth": 0.9,
        "independent-truth": 0.9,
        "independent_composite": 0.9,
        "independent_truth_specular": 0.0,
        "independent_truth_accommodation_0p5": 0.5,
        "independent_truth_diffuse": 1.0,
        "independent_truth_hot_wall": 0.9,
    }
    if model_norm in independent_variants:
        # Imported only at dispatch time.  The truth implementation itself
        # deliberately imports nothing from this retrieval-side module.
        from .truth_physics import independent_sphere_drag_coefficient

        re_values, mach_values = np.broadcast_arrays(
            np.asarray(ReyN, dtype=float), np.asarray(M, dtype=float)
        )
        values = np.empty(re_values.shape, dtype=float)
        for index in np.ndindex(re_values.shape):
            values[index] = independent_sphere_drag_coefficient(
                re_values[index], mach_values[index],
                temperature_atmos_k=T,
                temperature_wall_k=(
                    1.5 * np.asarray(TW).flat[0]
                    if model_norm == "independent_truth_hot_wall" else TW
                ),
                accommodation=independent_variants[model_norm],
                gamma=1.4 if gamma is None else float(np.asarray(gamma).flat[0]),
            )
        return values.item() if values.shape == () else values
    raise ValueError(
        f"Unsupported drag model '{model}'. Use 'legacy', 'all_regime', "
        "or an 'independent_truth' variant."
    )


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


def calculate_dragaccel_vector(
    T,
    r,
    t,
    p,
    rdot,
    tdot,
    pdot,
    rho_atmos,
    T_atmos,
    T_sphere,
    v_neutr,
    sphere,
    Cd_modified=False,
    cda_scale_factor=1.0,
    drag_model="all_regime",
    return_drag_diagnostics=False,
    kn_method="mach_re",
    gamma=None,
    species_number_density=None,
    lift_coefficient=0.0,
    lift_axis_spherical=(0.0, 0.0, 1.0),
):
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
    mix_props = msis_species_to_mixture_properties(species_number_density) if species_number_density is not None else None
    gamma_use = float(gamma) if gamma is not None else (mix_props["gamma_mix"] if mix_props is not None else None)
    Mmix_use = mix_props["M_mix"] if mix_props is not None else None
    if Mmix_use is not None:
        Ma = Mach(speedrel, T_atmos, gamma=gamma_use, Mmix=Mmix_use)
    else:
        Ma = Mach(speedrel, T_atmos, gamma=gamma_use)

    Cd = DragCoeff(
        ReyN,
        Ma,
        T=T_atmos,
        TW=T_sphere,
        model=drag_model,
        kn_method=kn_method,
        gamma=gamma_use,
    )

    # Aerodynamic uncertainty must be systematic over a trajectory (or follow
    # an explicitly supplied correlated process). Redrawing an independent
    # multiplier at every integrator call makes the error average away and
    # makes results depend on the numerical step size. ``Cd_modified`` remains
    # a compatibility flag but no longer triggers per-step randomness.
    cda_scale_factor = float(cda_scale_factor)
    if not np.isfinite(cda_scale_factor) or cda_scale_factor <= 0.0:
        raise ValueError("cda_scale_factor must be finite and positive")
    Cd = Cd * cda_scale_factor

    a_drag_vec = dragforce_vector(rho_atmos,sphere['A'],Cd,vvec_rel)/sphere['mass']
    lift_coefficient = float(lift_coefficient)
    if lift_coefficient != 0.0:
        axis = np.asarray(lift_axis_spherical, dtype=float).reshape(3)
        axis /= max(float(np.linalg.norm(axis)), SMALL)
        lift_direction = np.cross(axis, np.asarray(vvec_rel, dtype=float).reshape(3))
        lift_direction /= max(float(np.linalg.norm(lift_direction)), SMALL)
        lift_magnitude = (
            0.5 * float(rho_atmos) * float(sphere['A'])
            * lift_coefficient * float(speedrel) ** 2 / float(sphere['mass'])
        )
        a_drag_vec = np.asarray(a_drag_vec, dtype=float).reshape(3) + (
            lift_magnitude * lift_direction
        )

    if not return_drag_diagnostics:
        return a_drag_vec.ravel()

    gamma_diag = gamma_use if gamma_use is not None else gammaratio_dryair(T_atmos)
    kn = Knudsen(ReyN, Ma, gamma=gamma_diag, T_atmos=T_atmos, method=kn_method)
    diag = {
        "drag_model": str(drag_model),
        "Re": np.asarray(ReyN).squeeze(),
        "Mach": np.asarray(Ma).squeeze(),
        "Kn": np.asarray(kn).squeeze(),
        "gamma": np.asarray(gamma_diag).squeeze(),
        "Cd": np.asarray(Cd).squeeze(),
        "Cl_truth_stress": lift_coefficient,
    }
    return a_drag_vec.ravel(), diag
