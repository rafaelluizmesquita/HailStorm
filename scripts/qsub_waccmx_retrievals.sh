#!/usr/bin/env bash
set -euo pipefail

# Submit WACCM-X retrievals as a PBS/qsub array job.
#
# Defaults:
#   - One array task per WACCM-X profile.
#   - At most 400 tasks running at once.
#   - Each task writes one checkpoint parquet under OUTPUT_ROOT/retrieval_profiles.
#
# Example:
#   scripts/qsub_waccmx_retrievals.sh
#   PROFILE_RANGE=1-1000 scripts/qsub_waccmx_retrievals.sh
#   MAX_CONCURRENT=200 WALLTIME=08:00:00 scripts/qsub_waccmx_retrievals.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON="${PYTHON:-python}"
WACCM_FILE="${WACCM_FILE:-/Volumes/T9/Hailstorm/subset_regridded_f.cam6_4_090.FXHIST.ne120pg3_ne120pg3_mg17.SolarEclipseBaseline_Apr2024_MrakMask.001.cam.h1i.2024-04-08-55740.nc}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/Volumes/T9/Hailstorm/pyziemag_outputs/waccm-x_retrievals}"
MAX_CONCURRENT="${MAX_CONCURRENT:-400}"
WALLTIME="${WALLTIME:-04:00:00}"
MEM="${MEM:-8gb}"
NCPUS="${NCPUS:-1}"
PROGRESS_EVERY="${PROGRESS_EVERY:-100}"
DENSITY_SOURCE="${DENSITY_SOURCE:-auto}"

mkdir -p "${OUTPUT_ROOT}/qsub_logs"

if [[ -z "${PROFILE_RANGE:-}" ]]; then
    PROFILE_COUNT="$("${PYTHON}" "${REPO_DIR}/scripts/run_waccmx_retrievals.py" \
        --count \
        --waccm-file "${WACCM_FILE}" \
        --density-source "${DENSITY_SOURCE}")"
    PROFILE_RANGE="1-${PROFILE_COUNT}"
fi

PBS_SCRIPT="$(mktemp "${TMPDIR:-/tmp}/waccmx_retrievals.XXXXXX.pbs")"
cat > "${PBS_SCRIPT}" <<PBS
#!/usr/bin/env bash
#PBS -N waccmx_ret
#PBS -l select=1:ncpus=${NCPUS}:mem=${MEM}
#PBS -l walltime=${WALLTIME}
#PBS -o ${OUTPUT_ROOT}/qsub_logs
#PBS -e ${OUTPUT_ROOT}/qsub_logs

set -euo pipefail

REPO_DIR="${REPO_DIR}"
PYTHON="${PYTHON}"
WACCM_FILE="${WACCM_FILE}"
OUTPUT_ROOT="${OUTPUT_ROOT}"
PROGRESS_EVERY="${PROGRESS_EVERY}"
DENSITY_SOURCE="${DENSITY_SOURCE}"

cd "\${REPO_DIR}"

PROFILE_NUMBER="\${PBS_ARRAY_INDEX:-\${PBS_ARRAYID:-}}"
if [[ -z "\${PROFILE_NUMBER}" ]]; then
    echo "PBS_ARRAY_INDEX/PBS_ARRAYID is not set" >&2
    exit 2
fi

"\${PYTHON}" "\${REPO_DIR}/scripts/run_waccmx_retrievals.py" \\
    --profile-number "\${PROFILE_NUMBER}" \\
    --waccm-file "\${WACCM_FILE}" \\
    --output-root "\${OUTPUT_ROOT}" \\
    --density-source "\${DENSITY_SOURCE}" \\
    --progress-every "\${PROGRESS_EVERY}"
PBS

JOB_ID="$(qsub -J "${PROFILE_RANGE}%${MAX_CONCURRENT}" "${PBS_SCRIPT}")"
echo "Submitted ${JOB_ID}"
echo "Profile range: ${PROFILE_RANGE}"
echo "Max concurrent jobs: ${MAX_CONCURRENT}"
echo "Output root: ${OUTPUT_ROOT}"
echo "PBS script: ${PBS_SCRIPT}"
echo
echo "After the array finishes, aggregate with:"
echo "  ${PYTHON} ${REPO_DIR}/scripts/run_waccmx_retrievals.py --aggregate --output-root ${OUTPUT_ROOT}"
