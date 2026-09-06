# HailStorm

This repository contains the simulations and retrieval tools for the Hail
Storm campaign.

## Dependencies

One must successfully load the following modules:

- pyglow
- numpy
- matplotlib
- ...

The hardened paper workflow also uses `pandas`, `scipy`, `pyarrow`, and
`pymsis`. Install an HWM14-compatible backend (`pyhwm2014` or the HWM support
provided by `pyglow`) when model winds are required outside a measured TMA
profile.

## Reproducing the paper figures

Run every command below from the repository root. Generated tables and figures
are written under `outputs/`, which is intentionally git-ignored.

The V6 paper workflow defaults to four spheres, six distributed accelerometer
triads per sphere, differential tracking, batch retrieval, an independently
implemented truth model, and a piecewise vertical-wind policy. Vertical wind is
retrieved below 80 km and fixed to zero at and above 80 km. Retrieval figures
display 50--250 km even though the OSSE tables retain results through 350 km.

### Local inputs

The Super Soaker and Auroral Jets TMA profiles are versioned in
`data/tma_wind_profiles/`. The following large or third-party inputs are kept
outside git and must be supplied locally:

- a WACCM-X retrieval Parquet file containing `profile_index`, `ALT`,
  `modelrho`, `modelU`, `modelV`, and `modelW`;
- the NASA SP-219 falling-sphere performance benchmark CSV used by the
  historical comparison;
- optionally, the submitted `newfigures` directory used only as a provenance
  reference.

Set paths for the local inputs:

```bash
export HAILSTORM_WACCM_ENSEMBLE=/absolute/path/to/RetrievedForEnsemble_ensemble_results.parquet
export HAILSTORM_NASA_SP219_BENCHMARK=/absolute/path/to/nasa_sp219_falling_sphere_performance.csv
export HAILSTORM_REFERENCE_FIGURES=/absolute/path/to/newfigures
```

### Generate the figure-input tables

These are full scientific runs and can take substantial time. The default seed
set is `20260904,20260905,20260906,20260907,20260908`.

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

### Render Figures 1--8

After the default input directories above exist, generate all V6 PNG and PDF
files with one command:

```bash
python scripts/make_accelerometer_paper_figures_v6.py
```

The rendered products, altitude-band metrics, and provenance manifest are
written to:

```text
outputs/paper_accelerometer_validation_v6/figures/
```

Use the renderer options to point at non-default table locations:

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

The renderer never modifies `HAILSTORM_REFERENCE_FIGURES`; that directory is
recorded only in the output manifest.

## Current assumptions and limitations

- The default experiment uses four spheres with different area-to-mass ratios,
  although the joint retrieval supports arbitrary sphere counts.
- Differential retrieval assumes the spheres sample a sufficiently similar
  atmosphere at a common altitude. Pair separation, crossing-time offsets, and
  truth-atmosphere mismatch are reported rather than assumed away.
- Vertical wind is not treated as an observable science product at or above
  80 km; it is fixed to zero there by the default paper configuration.
- The independent truth physics reduces the OSSE inverse crime but is not a
  substitute for flight calibration of `CdA/m`.
- WACCM-X paper results are a deterministic 12-profile validation subset, not
  the complete million-profile legacy ensemble.
- Retrieval rows above 250 km remain available in output tables but are omitted
  from the paper figures because the drag signal is too weak for useful wind
  performance under the modeled hardware assumptions.
