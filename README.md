# HailStorm

HailStorm is research software for simulating instrumented falling-sphere
trajectories and retrieving neutral density and winds from multiple spheres.
The current workflow was hardened in response to peer review of *On the
modernization of the falling spheres technique to measure neutral winds in the
thermosphere*. It supports end-to-end observing system simulation experiments
(OSSEs), navigation and accelerometer error models, joint multi-sphere batch
inversion, uncertainty diagnostics, hardware trade studies, and reproducible
paper figures.

> [!IMPORTANT]
> This is evolving research code, not flight-qualified navigation or retrieval
> software. A converged optimizer is not by itself evidence of a scientifically
> valid result. Inspect the uncertainty, conditioning, bounds, sphere-pair
> mismatch, and `scientific_validity_flag` fields before interpreting a run.

## Scientific workflow

```mermaid
flowchart LR
    A[Atmosphere<br/>TMA + HWM/MSIS or WACCM-X] --> B[Independent truth physics]
    B --> C[Multi-sphere trajectory OSSE]
    C --> D[GNSS and accelerometer sensor models]
    D --> E[Batch differential joint inversion]
    E --> F[Posterior and validity diagnostics]
    F --> G[Tables, metrics, and paper figures]
```

The synthetic truth and retrieval paths are deliberately distinct. Truth-side
gravity, J2, drag, rarefied-flow bridging, accommodation, wall-temperature,
and lift perturbations live in `src/truth_physics.py`; the retrieval uses the
selectable drag correlations in `src/drag.py`. Shared-model runs remain
available as explicit controls. This separation reduces the OSSE "inverse
crime," but it does not replace empirical calibration or flight validation.

## Implemented capabilities

- Multi-sphere trajectory simulation with gravity, J2, rotating-frame,
  buoyancy, drag, and optional truth-side lift terms.
- Joint retrieval of density and eastward, northward, and vertical wind from
  any supported number of spheres.
- Default profile-batch inversion with differential tracking covariance;
  pointwise, staged, and absolute-tracking pathways remain available for
  controlled comparisons.
- GNSS position and velocity errors with common-mode and relative components.
- Distributed body-frame accelerometer arrays with noise, residual bias,
  drift, scale-factor, and attitude-registration errors.
- Independent truth/retrieval aerodynamics and systematic-error cases for
  `CdA`, accommodation, sphere temperature, J2 omission, lift, and
  spatiotemporal atmospheric mismatch.
- Altitude-dependent state resolution, local posterior approximations,
  Jacobian rank and condition diagnostics, bound flags, and scientific
  validity gates.
- TMA-profile, WACCM-X subset, external drag-data, historical performance,
  sphere-count, and hardware-design studies.
- A single renderer for the complete V6 paper figure set.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/` | Trajectory physics, atmosphere models, sensors, inversion, and diagnostics |
| `scripts/` | Reproducible validation, design-study, ensemble, and figure entry points |
| `tests/` | Data-independent regression and scientific-behavior tests |
| `data/tma_wind_profiles/` | Versioned TMA wind profiles, including Super Soaker and Auroral Jets |
| `notebooks/` | Exploratory and legacy analysis notebooks; scripts are the reproducible path |
| `legacy_notebooks/` | Preserved historical notebooks |
| `scripts_examples/` | Older usage examples |
| `outputs/` | Local generated results; intentionally ignored by git |

## Installation

Run the repository directly from its root; it is not currently distributed as
an installable Python package. Python 3.10 or newer is recommended.

```bash
git clone https://github.com/rafaelluizmesquita/HailStorm.git
cd HailStorm
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy matplotlib xarray pyarrow netCDF4 pymsis pytest
```

HWM winds outside a measured TMA profile require one compatible optional
backend: `pyhwm`, `pyhwm2014`, or the HWM interface supplied by `pyglow`.
Availability and build requirements vary by platform. If none is installed,
the atmosphere module warns and falls back to zero model wind; do not use that
fallback for a production science run.

Jupyter is optional and needed only for the notebooks:

```bash
python -m pip install jupyterlab
```

## Verify the checkout

Compile the source and scripts, then run the data-independent test suite:

```bash
python -m py_compile src/*.py scripts/*.py
python -m pytest -q
```

## Hardened defaults

| Setting | Default | Rationale |
| --- | --- | --- |
| Retrieval | Batch, joint | Uses profile-wide information and retrieves density plus all wind components together |
| Tracking | Differential | Retains common-mode uncertainty while exploiting better relative sphere tracking |
| Sphere count | 4 | Provides six sphere pairs while preserving arbitrary-count support |
| Sphere envelope | 1 m diameter, 1--2 kg | Gives nested nominal `A/m` values from 0.785 to 0.393 m² kg⁻¹ |
| Accelerometers | 6 antipodal triads per sphere | Averages coherent specific force while modeling body-frame errors |
| Truth physics | Independent implementation | Prevents exact reuse of retrieval drag and force code in the nominal OSSE |
| Retrieval drag | All-regime sphere correlation | Covers continuum through rarefied-flow conditions |
| Vertical wind | Free below 80 km; fixed to zero at and above 80 km | Avoids claiming a poorly identified high-altitude product |
| GNSS position uncertainty | 0.20 m per axis, with 0.02 m relative component | Separates common and inter-sphere navigation errors |
| GNSS/INS velocity uncertainty | 0.02 m s⁻¹ per axis | Used with accelerometer specific force in the nominal measurement path |
| Retrieval grid | 2.5 km near/below 105 km, increasing to 20 km by 200 km | Preserves low-altitude shear while stabilizing the weak high-altitude signal |

The nominal four-sphere `A/m` sequence is nested so adding a sphere preserves
the preceding design. Larger sphere diameters and wider hardware envelopes are
explored by the design scripts rather than silently substituted into the paper
baseline.

## Quick smoke run

This one-seed, 100--150 km run checks the nominal accelerometer-aided pathway
without paying the cost of the full paper experiment:

```bash
python scripts/run_accelerometer_paper_validation.py \
  --profile data/tma_wind_profiles/Po180126-0512-1.vel \
  --output-dir outputs/smoke_accelerometer \
  --seeds 20260904 \
  --alt-min 100 --alt-max 150 \
  --altitude-grid uniform --alt-step 10 \
  --cases nominal --skip-pathway-controls
```

The output directory contains:

| File | Contents |
| --- | --- |
| `retrieval_metrics_by_altitude.csv` | Retrieved values, truth errors, posterior diagnostics, pair mismatch, and validity flags by altitude |
| `retrieval_metrics_by_run.csv` | Per-seed summary metrics |
| `metrics_by_case.csv` | Cross-seed medians and valid fractions grouped by physical case |
| `validation_metadata.json` | Configuration, inputs, seeds, sensor assumptions, and run provenance |

Use `python scripts/run_accelerometer_paper_validation.py --help` to inspect
all cases and controls. The unified Python API is
`src.batch_inversion.retrieve_profile`; set `retrieval_mode`, `tracking_mode`,
or `variable_mode` explicitly when testing the retained pointwise, absolute,
or staged compatibility paths.

## Script guide

| Script | Use |
| --- | --- |
| `run_accelerometer_paper_validation.py` | Nominal GNSS/accelerometer OSSE, systematic cases, and pathway controls |
| `make_accelerometer_paper_figures_v6.py` | Render the full V6 paper figure set from completed result tables |
| `run_second_review_validation.py` | Navigation-derived observable validation and independent/shared-physics controls |
| `summarize_second_review_validation.py` | Aggregate second-review metrics and diagnostic plots |
| `run_hardware_design_study.py` | Compare GNSS, accelerometer, hybrid, calibration, and hardware configurations |
| `run_am_optimization.py` | Fine, wide `A/m` optimization within explicit size and mass envelopes |
| `run_accelerometer_sphere_count_study.py` | Accelerometer-aided marginal improvement from 2--10 spheres |
| `run_multisphere_scaling_validation.py` | General multi-sphere pair-count and retrieval scaling study |
| `run_waccm_accelerometer_subset.py` | Deterministic native-field WACCM-X profile subset through the hardened OSSE |
| `run_waccmx_retrievals.py` | Legacy/full WACCM-X profile execution, including PBS array-job support |
| `run_historical_single_sphere_benchmark.py` | Independent-truth OSSE comparison with published NASA SP-219 performance |
| `validate_drag_against_aedc.py` | Compare selectable drag models with AEDC free-flight sphere-drag data |

All scripts provide `--help`. Give each experiment a distinct `--output-dir`
so controls and full runs cannot overwrite one another.

## Hardware and ensemble studies

For a fast hardware trade-space check, use:

```bash
python scripts/run_hardware_design_study.py \
  --quick \
  --output-dir outputs/hardware_design_quick
```

The `A/m` and sphere-count studies are intentionally separate: the former asks
which physically buildable area-to-mass spread is most useful, while the latter
reports the marginal retrieval gain from each additional sphere. Do not infer
hardware feasibility from `A/m` alone; evaluate diameter, structural mass,
instrument allocation, deployment, calibration, and tracking together.

The complete legacy WACCM-X archive is large and is not stored in this
repository. For routine verification, use the deterministic subset runner
described below. Use `run_waccmx_retrievals.py` only when the required native
WACCM-X inputs and compute resources are available.

## Reproduce the paper figures

Run every command in this section from the repository root. Generated tables
and figures are written beneath `outputs/`, which is intentionally ignored by
git.

The V6 workflow uses four spheres, six distributed accelerometer triads per
sphere, differential tracking, batch retrieval, independent truth physics,
and the piecewise vertical-wind policy. Retrieval figures display 50--250 km;
underlying OSSE tables retain results through 350 km so excluded weak-signal
altitudes remain auditable.

### Supply local inputs

The Super Soaker and Auroral Jets TMA profiles are versioned in
`data/tma_wind_profiles/`. TMA winds are blended into an available HWM backend
across the profile boundary, while MSIS supplies density and temperature.
WACCM-X experiments use their stored native atmospheric fields instead.

The following large or third-party inputs stay outside git:

- A WACCM-X retrieval Parquet file containing `profile_index`, `ALT`,
  `modelrho`, `modelU`, `modelV`, and `modelW`.
- The NASA SP-219 performance-benchmark CSV used by the historical comparison.
- Optionally, the submitted `newfigures` directory, used only as a provenance
  and layout reference.

Point the scripts to those local inputs:

```bash
export HAILSTORM_WACCM_ENSEMBLE=/absolute/path/to/RetrievedForEnsemble_ensemble_results.parquet
export HAILSTORM_NASA_SP219_BENCHMARK=/absolute/path/to/nasa_sp219_falling_sphere_performance.csv
export HAILSTORM_REFERENCE_FIGURES=/absolute/path/to/newfigures
```

### Generate figure-input tables

These are full scientific runs and can take substantial time. Unless
overridden, the paper validation uses seeds
`20260904,20260905,20260906,20260907,20260908`.

```bash
# Super Soaker nominal retrieval and common +10% CdA sensitivity.
python scripts/run_accelerometer_paper_validation.py \
  --profile data/tma_wind_profiles/Po180126-0512-1.vel \
  --output-dir outputs/paper_accelerometer_validation_v6_full \
  --cases nominal,common_cda_plus10pct \
  --skip-pathway-controls

# Auroral Jets nominal retrieval.
python scripts/run_accelerometer_paper_validation.py \
  --profile data/tma_wind_profiles/Po170301-2044-1.vel \
  --output-dir outputs/paper_accelerometer_auroral_v6_full \
  --cases nominal \
  --skip-pathway-controls

# Stable 100--200 km hybrid control used in the navigation comparison.
python scripts/run_accelerometer_paper_validation.py \
  --profile data/tma_wind_profiles/Po180126-0512-1.vel \
  --output-dir outputs/paper_accelerometer_validation_v5 \
  --alt-min 100 --alt-max 200 --altitude-grid uniform \
  --cases nominal --pathway-controls hybrid

# GNSS-position-only control over its stable 100--200 km range.
python scripts/run_second_review_validation.py \
  --profile data/tma_wind_profiles/Po180126-0512-1.vel \
  --output-dir outputs/paper_second_review_v3/noisy \
  --alt-min 100 --alt-max 200 --altitude-grid uniform \
  --cases nominal

# Deterministic 12-profile native WACCM-X subset.
python scripts/run_waccm_accelerometer_subset.py \
  --input "$HAILSTORM_WACCM_ENSEMBLE" \
  --output-dir outputs/waccm_accelerometer_subset_v6_full \
  --n-profiles 12

# Historical single-sphere performance benchmark.
python scripts/run_historical_single_sphere_benchmark.py \
  --benchmark "$HAILSTORM_NASA_SP219_BENCHMARK" \
  --output-dir outputs/historical_single_sphere_benchmark_v5

# Matched vertical-wind policy controls.
python scripts/run_accelerometer_paper_validation.py \
  --output-dir outputs/vertical_wind_policy_control_v6/free \
  --seeds 20260904 --alt-min 80 --alt-max 200 \
  --cases nominal --skip-pathway-controls \
  --vertical-wind-mode free

python scripts/run_accelerometer_paper_validation.py \
  --output-dir outputs/vertical_wind_policy_control_v6/fixed_zero \
  --seeds 20260904 --alt-min 80 --alt-max 200 \
  --cases nominal --skip-pathway-controls \
  --vertical-wind-mode fixed_zero
```

The WACCM-X command is a deterministic 12-profile validation subset, not the
million-profile legacy ensemble. The historical runner reproduces a published
performance benchmark with an independent-truth OSSE and fixed-zero vertical
wind; it does not reprocess the unavailable raw radar observations.

### Render Figures 1--8

After the default input directories above exist, generate every V6 PNG and PDF
with one command:

```bash
python scripts/make_accelerometer_paper_figures_v6.py
```

The figures, altitude-band metrics, and provenance manifest are written to:

```text
outputs/paper_accelerometer_validation_v6/figures/
```

To use non-default table locations:

```bash
python scripts/make_accelerometer_paper_figures_v6.py \
  --super-dir /path/to/super-soaker-results \
  --auroral-dir /path/to/auroral-jets-results \
  --gnss-dir /path/to/gnss-control \
  --waccm-dir /path/to/waccm-results \
  --historical-dir /path/to/historical-results \
  --vertical-wind-control-dir /path/to/vertical-wind-controls \
  --output-dir /path/to/rendered-figures
```

The renderer never modifies `HAILSTORM_REFERENCE_FIGURES`; it records that
directory only in the output provenance manifest.

## Data and artifact policy

Version control contains code, tests, and the small TMA profile collection.
Generated OSSE tables, plots, PDFs, JSON results, downloaded validation data,
large Parquet/NetCDF inputs, and local caches belong outside commits and pull
requests. The `.gitignore` enforces this for `outputs/` and `data/validation/`.

For a published result, archive the exact external inputs and generated tables
in a citable data repository, and record their checksums, software commit,
seeds, command line, and environment. A local output directory is not a data
availability solution.

## Scientific limitations

- Retrieval quality is governed by the drag signal relative to navigation,
  accelerometer, aerodynamic, and atmospheric-mismatch errors. Results above
  250 km are retained for auditing but are not presented as useful paper
  performance under the modeled hardware.
- Differential tracking helps only when sphere-pair separation, crossing-time
  offsets, and atmospheric gradients are sufficiently small. These quantities
  are diagnosed rather than assumed to vanish.
- Density is inseparable from uncertainty in calibrated `CdA/m`; percent-level
  density claims require correspondingly strong aerodynamic and geometric
  calibration.
- The high-altitude vertical wind is fixed by policy, not measured. Density
  and horizontal winds are the science targets at and above 80 km.
- The distributed-accelerometer model uses documented specifications plus
  explicit engineering assumptions. It is a design study, not proof that a
  flight assembly will achieve those errors.
- Independent synthetic physics reduces shared-code bias but is still an OSSE.
  AEDC drag comparisons and NASA SP-219 performance provide external context,
  not end-to-end validation of the proposed thermospheric instrument.
- Ensemble rows or atmospheric columns are not automatically statistically
  independent. Report the sampling design and uncertainty, not only a large
  row count.

## Paper context and references

The implementation and review-response experiments are grounded in prior
falling-sphere work and modern all-regime sphere aerodynamics, including:

- Loth et al. (2021), “Supersonic and hypersonic drag coefficients for a
  sphere,” *AIAA Journal*, <https://doi.org/10.2514/1.J060153>.
- Wu et al. (2020), “A simulation experiment to retrieve the atmospheric
  density and three-dimensional wind field by double falling spheres,”
  *Atmosphere*, <https://doi.org/10.3390/atmos11121312>.
- Yuan et al. (2017), “Atmosphere density measurements using GPS data from
  rigid falling spheres,” *Atmospheric Measurement Techniques Discussions*,
  <https://doi.org/10.5194/amt-2017-91>.
- Ge et al. (2019), “The study of in situ wind and gravity wave determination
  by the first passive falling-sphere experiment in China's northwest region,”
  *Journal of Atmospheric and Solar-Terrestrial Physics*,
  <https://doi.org/10.1016/j.jastp.2018.11.015>.
- Luers and Soltes (1971), *Optimum radars and filters for the passive sphere
  system*, NASA CR-111952,
  <https://ntrs.nasa.gov/citations/19720004440>.

Please cite the associated manuscript and the archived software/data release
when using these results in published work.
