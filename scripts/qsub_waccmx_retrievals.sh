#!/usr/bin/env bash
set -euo pipefail

# Submit WACCM-X retrievals as a qsub array job.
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
#   MAX_ARRAY_TASKS=75000 QSUB_ARRAY_STYLE=sge scripts/qsub_waccmx_retrievals.sh
#   QSUB_ARRAY_STYLE=sge scripts/qsub_waccmx_retrievals.sh
#   QSUB_ARRAY_STYLE=torque_percent scripts/qsub_waccmx_retrievals.sh
#   QSUB_ARRAY_STYLE=pbspro scripts/qsub_waccmx_retrievals.sh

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
QSUB_ARRAY_STYLE="${QSUB_ARRAY_STYLE:-torque}"
MAX_ARRAY_TASKS="${MAX_ARRAY_TASKS:-75000}"

mkdir -p "${OUTPUT_ROOT}/qsub_logs"

if [[ -z "${PROFILE_RANGE:-}" ]]; then
    PROFILE_COUNT="$("${PYTHON}" "${REPO_DIR}/scripts/run_waccmx_retrievals.py" \
        --count \
        --waccm-file "${WACCM_FILE}" \
        --density-source "${DENSITY_SOURCE}")"
    PROFILE_RANGE="1-${PROFILE_COUNT}"
fi

parse_profile_range() {
    local range="$1"
    if [[ "${range}" =~ ^([0-9]+)$ ]]; then
        RANGE_START="${BASH_REMATCH[1]}"
        RANGE_END="${BASH_REMATCH[1]}"
        RANGE_STEP=1
    elif [[ "${range}" =~ ^([0-9]+)-([0-9]+)$ ]]; then
        RANGE_START="${BASH_REMATCH[1]}"
        RANGE_END="${BASH_REMATCH[2]}"
        RANGE_STEP=1
    elif [[ "${range}" =~ ^([0-9]+)-([0-9]+):([0-9]+)$ ]]; then
        RANGE_START="${BASH_REMATCH[1]}"
        RANGE_END="${BASH_REMATCH[2]}"
        RANGE_STEP="${BASH_REMATCH[3]}"
    else
        echo "Unsupported PROFILE_RANGE='${range}'. Use START-END, START-END:STEP, or a single integer." >&2
        exit 2
    fi

    if (( RANGE_STEP != 1 )); then
        echo "Automatic chunking currently requires PROFILE_RANGE step=1; got '${range}'." >&2
        exit 2
    fi
    if (( RANGE_START > RANGE_END )); then
        echo "PROFILE_RANGE start must be <= end; got '${range}'." >&2
        exit 2
    fi
}

build_chunks() {
    local start="$1"
    local end="$2"
    local chunk_size="$3"
    CHUNK_RANGES=()

    local chunk_start="${start}"
    local chunk_end
    while (( chunk_start <= end )); do
        chunk_end=$((chunk_start + chunk_size - 1))
        if (( chunk_end > end )); then
            chunk_end="${end}"
        fi
        CHUNK_RANGES+=("${chunk_start}-${chunk_end}")
        chunk_start=$((chunk_end + 1))
    done
}

JOB_SCRIPT="$(mktemp "${TMPDIR:-/tmp}/waccmx_retrievals.XXXXXX.qsub")"
cat > "${JOB_SCRIPT}" <<QSUB
#!/usr/bin/env bash
#PBS -N waccmx_ret
#PBS -l select=1:ncpus=${NCPUS}:mem=${MEM}
#PBS -l walltime=${WALLTIME}
#PBS -o ${OUTPUT_ROOT}/qsub_logs
#PBS -e ${OUTPUT_ROOT}/qsub_logs
#$ -S /bin/bash
#$ -N waccmx_ret
#$ -cwd
#$ -o ${OUTPUT_ROOT}/qsub_logs
#$ -e ${OUTPUT_ROOT}/qsub_logs

set -euo pipefail

REPO_DIR="${REPO_DIR}"
PYTHON="${PYTHON}"
WACCM_FILE="${WACCM_FILE}"
OUTPUT_ROOT="${OUTPUT_ROOT}"
PROGRESS_EVERY="${PROGRESS_EVERY}"
DENSITY_SOURCE="${DENSITY_SOURCE}"

cd "\${REPO_DIR}"

PROFILE_NUMBER="\${PBS_ARRAY_INDEX:-\${PBS_ARRAYID:-\${SGE_TASK_ID:-}}}"
if [[ -z "\${PROFILE_NUMBER}" ]]; then
    echo "PBS_ARRAY_INDEX/PBS_ARRAYID/SGE_TASK_ID is not set" >&2
    exit 2
fi

"\${PYTHON}" "\${REPO_DIR}/scripts/run_waccmx_retrievals.py" \\
    --profile-number "\${PROFILE_NUMBER}" \\
    --waccm-file "\${WACCM_FILE}" \\
    --output-root "\${OUTPUT_ROOT}" \\
    --density-source "\${DENSITY_SOURCE}" \\
    --progress-every "\${PROGRESS_EVERY}"
QSUB

submit_range() {
    local profile_range="$1"
    local max_concurrent="$2"
    local job_id

    case "${QSUB_ARRAY_STYLE}" in
        sge|gridengine|sun_grid_engine)
            job_id="$(qsub -S /bin/bash -t "${profile_range}" -tc "${max_concurrent}" -o "${OUTPUT_ROOT}/qsub_logs" -e "${OUTPUT_ROOT}/qsub_logs" "${JOB_SCRIPT}")"
            ;;
        torque|pbs|pbs_torque)
            job_id="$(qsub -t "${profile_range}" "${JOB_SCRIPT}")"
            ;;
        torque_percent|pbs_percent|pbs_torque_percent)
            job_id="$(qsub -t "${profile_range}%${max_concurrent}" "${JOB_SCRIPT}")"
            ;;
        pbspro|pbs_pro)
            job_id="$(qsub -J "${profile_range}%${max_concurrent}" "${JOB_SCRIPT}")"
            ;;
        *)
            echo "Unsupported QSUB_ARRAY_STYLE='${QSUB_ARRAY_STYLE}'. Use 'sge', 'torque', 'torque_percent', or 'pbspro'." >&2
            exit 2
            ;;
    esac
    echo "${job_id}"
}

parse_profile_range "${PROFILE_RANGE}"
build_chunks "${RANGE_START}" "${RANGE_END}" "${MAX_ARRAY_TASKS}"

CHUNK_COUNT="${#CHUNK_RANGES[@]}"
CHUNK_MAX_CONCURRENT="${MAX_CONCURRENT}"
if (( CHUNK_COUNT > 1 )); then
    CHUNK_MAX_CONCURRENT=$((MAX_CONCURRENT / CHUNK_COUNT))
    if (( CHUNK_MAX_CONCURRENT < 1 )); then
        CHUNK_MAX_CONCURRENT=1
    fi
fi

JOB_IDS=()
for chunk_range in "${CHUNK_RANGES[@]}"; do
    echo "Submitting profile range ${chunk_range} with max concurrent ${CHUNK_MAX_CONCURRENT}"
    JOB_IDS+=("$(submit_range "${chunk_range}" "${CHUNK_MAX_CONCURRENT}")")
done

echo "Submitted job ids:"
printf '  %s\n' "${JOB_IDS[@]}"
echo "Profile range: ${PROFILE_RANGE}"
echo "Max concurrent jobs: ${MAX_CONCURRENT}"
echo "Submitted chunks: ${CHUNK_COUNT}"
echo "Max array tasks per chunk: ${MAX_ARRAY_TASKS}"
echo "Max concurrent jobs per chunk: ${CHUNK_MAX_CONCURRENT}"
echo "qsub array style: ${QSUB_ARRAY_STYLE}"
echo "Output root: ${OUTPUT_ROOT}"
echo "qsub script: ${JOB_SCRIPT}"
echo
echo "After the array finishes, aggregate with:"
echo "  ${PYTHON} ${REPO_DIR}/scripts/run_waccmx_retrievals.py --aggregate --output-root ${OUTPUT_ROOT}"
