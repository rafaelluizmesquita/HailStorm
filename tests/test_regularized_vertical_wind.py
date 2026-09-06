import numpy as np
import pandas as pd

from src.drag import DragCoeff, Mach, Reynolds
from src.gravity_buoyancy import gravity_force
from src.inversion import retrieve_profile_regularized


class ForceConsistentSphere:
    def __init__(
        self,
        altitudes_km,
        rho_profile,
        wU_profile,
        radius=0.5,
        mass=1.0,
        horizontal_ratios=(0.25, -0.15),
        alt_shift=0.0,
        time_shift=0.0,
    ):
        h = np.asarray(altitudes_km, dtype=float) + float(alt_shift)
        rho = np.asarray(rho_profile, dtype=float)
        wU = np.asarray(wU_profile, dtype=float)
        t = np.arange(h.size, dtype=float) * 5.0 + float(time_shift)

        sphere = {
            "mass": float(mass),
            "radius": float(radius),
            "A": np.pi * radius ** 2,
            "V": 4.0 / 3.0 * np.pi * radius ** 3,
            "d": 2.0 * radius,
        }

        velU = -78.0 - 0.08 * (h - np.mean(h))
        vrU = velU - wU
        vrE = float(horizontal_ratios[0]) * vrU
        vrN = float(horizontal_ratios[1]) * vrU
        speed = np.sqrt(vrE ** 2 + vrN ** 2 + vrU ** 2)

        T_atmos = np.full_like(h, 240.0)
        T_sphere = np.full_like(h, 245.0)

        accel_drag = np.empty((h.size, 3), dtype=float)
        accel_buoy = np.empty((h.size, 3), dtype=float)
        accel_gravity = np.empty((h.size, 3), dtype=float)
        for i, alt in enumerate(h):
            r = (6371.0 + alt) * 1000.0
            g = gravity_force(r, sphere) / sphere["mass"]
            rhat = np.array([0.0, 0.0, 1.0])
            accel_gravity[i] = g * rhat
            bvec = -sphere["V"] * accel_gravity[i] / sphere["mass"]
            accel_buoy[i] = rho[i] * bvec

            reynolds = Reynolds(rho[i], speed[i], sphere["d"], T_atmos[i])
            mach = Mach(speed[i], T_atmos[i])
            cd = DragCoeff(reynolds, mach, T=T_atmos[i], TW=T_sphere[i], model="legacy")
            coeff = sphere["A"] * cd * speed[i] / (2.0 * sphere["mass"])
            accel_drag[i] = -rho[i] * coeff * np.array([vrE[i], vrN[i], vrU[i]])

        accel_bd = accel_buoy + accel_drag
        self.result = pd.DataFrame(
            {
                "h_km": h,
                "gdlat": 65.0 + 0.01 * np.arange(h.size),
                "glon": 212.0 + 0.01 * np.arange(h.size),
                "velE": vrE,
                "velN": vrN,
                "velU": velU,
                "accel_E": accel_bd[:, 0],
                "accel_N": accel_bd[:, 1],
                "accel_U": accel_bd[:, 2],
                "accel_dragE": accel_drag[:, 0],
                "accel_dragN": accel_drag[:, 1],
                "accel_dragU": accel_drag[:, 2],
                "accel_gravityE": accel_gravity[:, 0],
                "accel_gravityN": accel_gravity[:, 1],
                "accel_gravityU": accel_gravity[:, 2],
                "accel_buoyancyE": accel_buoy[:, 0],
                "accel_buoyancyN": accel_buoy[:, 1],
                "accel_buoyancyU": accel_buoy[:, 2],
                "accel_coriolisE": np.zeros_like(h),
                "accel_coriolisN": np.zeros_like(h),
                "accel_coriolisU": np.zeros_like(h),
                "T_atmos": T_atmos,
                "T_sphere": T_sphere,
                "rho": rho,
                "Wwind": wU,
                "t_elapsed": t,
            },
            index=t,
        )
        self.initparms = {"sphere": sphere}

    def get_gc_coords(self):
        r = (6371.0 + self.result["h_km"].values) * 1000.0
        gclat = self.result["gdlat"].values
        glon = self.result["glon"].values
        return r, gclat, glon


def _synthetic_spheres(altitudes_km, wU_profile):
    altitudes_km = np.asarray(altitudes_km, dtype=float)
    rho = 3.0e-7 * np.exp(-(altitudes_km - 105.0) / 27.0)
    return [
        ForceConsistentSphere(
            altitudes_km,
            rho,
            wU_profile,
            radius=0.50,
            mass=1.00,
            horizontal_ratios=(0.28, -0.16),
        ),
        ForceConsistentSphere(
            altitudes_km,
            rho,
            wU_profile,
            radius=0.36,
            mass=0.72,
            horizontal_ratios=(-0.18, 0.22),
            alt_shift=0.05,
            time_shift=1.0,
        ),
    ], rho


def test_regularized_profile_output_shape_and_bounds():
    altitudes = np.array([135.0, 125.0, 115.0, 105.0])
    true_wU = np.array([0.0, 4.0, 5.0, 2.0])
    spheres, rho = _synthetic_spheres(altitudes, true_wU)

    diag = retrieve_profile_regularized(
        spheres,
        altitudes,
        drag_model="legacy",
        residual_mode="legacy",
        lambda_prior=0.5,
        wU_prior=0.0,
        wU_bounds=(-3.0, 3.0),
        initial_rho=rho,
        initial_wU=np.full(altitudes.size, 20.0),
        initialize_from_pointwise=False,
        maxiter=80,
    )

    expected = {
        "alt_km",
        "retrieved_rho",
        "retrieved_wU",
        "data_misfit_value",
        "smoothness_penalty_value",
        "prior_penalty_value",
        "condition_number",
        "smallest_singular_value",
        "near_singular_denominator_flag",
        "constraint_class",
    }
    assert expected.issubset(diag.columns)
    assert len(diag) == len(altitudes)
    assert np.all(diag["retrieved_wU"].between(-3.0, 3.0))


def test_regularization_reduces_vertical_wind_roughness():
    altitudes = np.array([150.0, 140.0, 130.0, 120.0, 110.0, 100.0])
    rough_wU = np.array([0.0, 35.0, -30.0, 38.0, -25.0, 5.0])
    spheres, rho = _synthetic_spheres(altitudes, rough_wU)

    free = retrieve_profile_regularized(
        spheres,
        altitudes,
        drag_model="legacy",
        residual_mode="legacy",
        lambda_smooth=0.0,
        initial_rho=rho,
        initial_wU=rough_wU,
        initialize_from_pointwise=False,
        maxiter=80,
    )
    smooth = retrieve_profile_regularized(
        spheres,
        altitudes,
        drag_model="legacy",
        residual_mode="legacy",
        lambda_smooth=0.05,
        initial_rho=rho,
        initial_wU=rough_wU,
        initialize_from_pointwise=False,
        maxiter=120,
    )

    assert smooth["wU_profile_roughness"].iloc[0] < free["wU_profile_roughness"].iloc[0]


def test_synthetic_smooth_vertical_wind_recovery():
    altitudes = np.linspace(150.0, 95.0, 7)
    true_wU = 5.0 * np.sin((altitudes - 95.0) / 55.0 * np.pi)
    spheres, rho = _synthetic_spheres(altitudes, true_wU)

    diag = retrieve_profile_regularized(
        spheres,
        altitudes,
        drag_model="legacy",
        residual_mode="legacy",
        lambda_smooth=1e-5,
        initial_rho=rho * 1.05,
        initial_wU=true_wU + 0.25,
        initialize_from_pointwise=False,
        maxiter=120,
    )

    rmse = np.sqrt(np.mean((diag["retrieved_wU"].to_numpy() - true_wU) ** 2))
    assert rmse < 1.0
