#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

source ../Isaac_uv_template/.venv/bin/activate

export PYTHONPATH="${ROOT_DIR}/source/whole_body_tracking:/media/toshiba/0cdff634-bd85-46c3-83cf-00ffcd926da2/ppa_ws/booster_assets/src:/media/toshiba/0cdff634-bd85-46c3-83cf-00ffcd926da2/ppa_ws/Isaac_uv_template/.venv/lib/python3.11/site-packages/isaaclab/source/isaaclab_tasks:${PYTHONPATH:-}"

MOTION_PATH="${MOTION_PATH:-motions/k1}"
NUM_ENVS="${NUM_ENVS:-2048}"
RUN_NAME_PREFIX="${RUN_NAME_PREFIX:-k1_paper}"
DEVICE="${DEVICE:-}"
SEED="${SEED:-}"
MAX_ITERATIONS="${MAX_ITERATIONS:-}"
LOGGER="${LOGGER:-}"
LOG_PROJECT_NAME="${LOG_PROJECT_NAME:-}"

COMMON_ARGS=(
    python scripts/rsl_rl/train_multi.py
    --motion_path "${MOTION_PATH}"
    --num_envs "${NUM_ENVS}"
    --headless
)

if [[ -n "${DEVICE}" ]]; then
    COMMON_ARGS+=(--device "${DEVICE}")
fi

if [[ -n "${SEED}" ]]; then
    COMMON_ARGS+=(--seed "${SEED}")
fi

if [[ -n "${MAX_ITERATIONS}" ]]; then
    COMMON_ARGS+=(--max_iterations "${MAX_ITERATIONS}")
fi

if [[ -n "${LOGGER}" ]]; then
    COMMON_ARGS+=(--logger "${LOGGER}")
fi

if [[ -n "${LOG_PROJECT_NAME}" ]]; then
    COMMON_ARGS+=(--log_project_name "${LOG_PROJECT_NAME}")
fi

latest_run_name() {
    local pattern="$1"
    local latest
    latest="$(find logs/rsl_rl/k1_flat -mindepth 1 -maxdepth 1 -type d -name "${pattern}" -printf '%T@ %f\n' 2>/dev/null | sort -nr | head -n 1 | awk '{print $2}')"
    if [[ -z "${latest}" ]]; then
        echo "Failed to locate run matching pattern '${pattern}'." >&2
        exit 1
    fi
    printf '%s\n' "${latest}"
}

run_stage() {
    local task="$1"
    local run_name="$2"
    shift 2

    echo "==> ${task} (${run_name})"
    "${COMMON_ARGS[@]}" --task "${task}" --run_name "${run_name}" "$@"
}

STAGE1_RUN_NAME="${RUN_NAME_PREFIX}_stage1_terrain"
STAGE2_RUN_NAME="${RUN_NAME_PREFIX}_stage2_destination"
STAGE3_RUN_NAME="${RUN_NAME_PREFIX}_stage3_moving"

run_stage "Tracking-Terrain-K1-RNN-v0" "${STAGE1_RUN_NAME}"

STAGE1_RESUME_RUN="$(latest_run_name "*_${STAGE1_RUN_NAME}")"
echo "Stage 1 resume source: ${STAGE1_RESUME_RUN}"

run_stage \
    "Tracking-Flat-K1-SoccerDestination-RNN-v0" \
    "${STAGE2_RUN_NAME}" \
    --resume True \
    --load_run "${STAGE1_RESUME_RUN}"

STAGE2_RESUME_RUN="$(latest_run_name "*_${STAGE2_RUN_NAME}")"
echo "Stage 2 resume source: ${STAGE2_RESUME_RUN}"

run_stage \
    "Tracking-Flat-K1-SoccerMoving-RNN-v0" \
    "${STAGE3_RUN_NAME}" \
    --resume True \
    --load_run "${STAGE2_RESUME_RUN}"

FINAL_RUN="$(latest_run_name "*_${STAGE3_RUN_NAME}")"
echo "Completed K1 paper route. Final run: ${FINAL_RUN}"
