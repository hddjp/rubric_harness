#!/usr/bin/env bash
set -euo pipefail

RL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy"
export PYTHON_BIN="${ENV_DIR}/bin/python"
# This smoke test supplies its own separate Judge, 4 training GPUs and monitor.
export FAST_MODE=0
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"

RUN_TAG="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
LOG_DIR="${RL_DIR}/debug/logs/agentic_verify_${RUN_TAG}"
VERIFY_CKPT_ROOT="${RL_DIR}/debug/checkpoints/agentic_verify"
GC_LOG="${LOG_DIR}/ckpt_gc_verify.log"
RAY_TMP_BASE="/tmp/rv_$$"

rm -rf "${VERIFY_CKPT_ROOT}" "${RL_DIR}/outputs/agentic_error.txt"
mkdir -p "${LOG_DIR}" "${VERIFY_CKPT_ROOT}" "${RL_DIR}/outputs/.cache"

cleanup() {
  echo "=== [Cleanup] Stopping monitor, Judge server, Ray, and temporary verify checkpoints ==="
  if [[ -n "${MON_PID:-}" ]] && kill -0 "${MON_PID}" 2>/dev/null; then
    kill "${MON_PID}" 2>/dev/null || true
  fi
  if [[ -n "${JUDGE_PID:-}" ]] && kill -0 "${JUDGE_PID}" 2>/dev/null; then
    kill -TERM -"${JUDGE_PID}" 2>/dev/null || kill "${JUDGE_PID}" 2>/dev/null || true
    wait "${JUDGE_PID}" 2>/dev/null || true
  fi
  "${ENV_DIR}/bin/ray" stop --force >/dev/null 2>&1 || true
  rm -rf "${RAY_TMP_BASE}"* 2>/dev/null || true
  if [[ "${KEEP_VERIFY_CKPTS:-0}" != "1" ]]; then
    rm -rf "${VERIFY_CKPT_ROOT}" 2>/dev/null || true
    echo "  [OK] Cleaned temporary verification checkpoints under ${VERIFY_CKPT_ROOT}"
  fi
}
trap cleanup EXIT

echo "============================================================"
echo "  Agentic RL Verification Suite (${RUN_TAG}) on $(hostname)"
echo "  Logs directory: ${LOG_DIR}"
echo "============================================================"

echo "=== [1/4] Starting Qwen/Qwen3.8-27B Judge on GPU 0,1,2,3 (TP=4, port 8000) ==="
JUDGE_LOG="${LOG_DIR}/judge_qwen38_27b.log"
setsid bash -c "
  set -o pipefail
  export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0,1,2,3
  export RAR_JUDGE_PORT=8000 RAR_JUDGE_TP=4 RAR_JUDGE_GPU_MEMORY_UTILIZATION=0.90 RAR_JUDGE_MAX_NUM_SEQS=96
  export PYTHON_BIN='${PYTHON_BIN}'
  exec 2>&1
  '${RL_DIR}/serve_rar_judge.sh' | '${PYTHON_BIN}' '${RL_DIR}/logs/ts_pipe.py' '${JUDGE_LOG}'
" </dev/null >/dev/null 2>&1 &
JUDGE_PID=$!

"${PYTHON_BIN}" - "${JUDGE_PID}" "${JUDGE_LOG}" <<'PY'
import json, os, sys, time, urllib.request

pid = int(sys.argv[1])
log_path = sys.argv[2]
health_url = "http://127.0.0.1:8000/v1/models"
start = time.time()
deadline = start + 600
next_print = start + 15

while time.time() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        tail = open(log_path, encoding="utf-8", errors="replace").read()[-4000:] if os.path.exists(log_path) else ""
        raise SystemExit(f"Judge server exited prematurely!\n--- LOG TAIL ---\n{tail}")
    try:
        with urllib.request.urlopen(health_url, timeout=3) as r:
            if r.status == 200:
                models = json.load(r)
                print(f"  [OK] Judge ready in {time.time() - start:.1f}s: {[m['id'] for m in models.get('data', [])]}", flush=True)
                break
    except Exception:
        pass
    if time.time() >= next_print:
        print(f"  ... waiting for Qwen3.8-27B Judge startup ({int(time.time() - start)}s elapsed)", flush=True)
        next_print = time.time() + 20
    time.sleep(2)
else:
    tail = open(log_path, encoding="utf-8", errors="replace").read()[-4000:] if os.path.exists(log_path) else ""
    raise SystemExit(f"Timed out waiting for Judge!\n--- LOG TAIL ---\n{tail}")
PY

MED_CKPT_DIR="${VERIFY_CKPT_ROOT}/agentic/rar_medicine"
MED_LOG_1="${LOG_DIR}/train_agentic_medicine_phase1.log"
MED_PROG="${LOG_DIR}/agentic_medicine_progress"

echo "=== [2/4] Phase 1: run_agentic.sh medicine (steps 1 -> 3, save_freq=1) + Two-Tier GC check ==="
mkdir -p "${RAY_TMP_BASE}_med1"
(
  export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=4,5,6,7
  export RAR_JUDGE_BASE_URL="http://127.0.0.1:8000/v1"
  export RAY_TMPDIR="${RAY_TMP_BASE}_med1"
  export PYTHON_BIN="${PYTHON_BIN}"
  "${RL_DIR}/run_agentic.sh" medicine \
    data.train_batch_size=4 \
    data.max_prompt_length=1024 \
    data.max_response_length=1536 \
    data.val_max_samples=4 \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2560 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=2560 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.max_model_len=2560 \
    trainer.total_training_steps=3 \
    trainer.save_freq=1 \
    trainer.test_freq=3 \
    trainer.default_local_dir="${MED_CKPT_DIR}" \
    2>&1 | "${PYTHON_BIN}" "${RL_DIR}/logs/ts_pipe.py" "${MED_LOG_1}"
) &
TRAIN_PID=$!

"${PYTHON_BIN}" "${RL_DIR}/logs/check_progress.py" \
  --train-log "${MED_LOG_1}" \
  --out-prefix "${MED_PROG}" \
  --ckpt-dir "${MED_CKPT_DIR}" \
  --gc-log "${GC_LOG}" \
  --max-ckpt-to-keep 3 \
  --max-optim-to-keep 2 \
  --total-steps 4 \
  --rollouts-per-step 16 \
  --eval-freq 3 \
  --watch-interval 5 \
  --watch-pid "${TRAIN_PID}" &
MON_PID=$!

wait "${TRAIN_PID}"
wait "${MON_PID}" || true
unset MON_PID
"${ENV_DIR}/bin/ray" stop --force >/dev/null 2>&1 || true

# Final synchronous pass after Phase 1 exit so step 3 GC is guaranteed applied
"${PYTHON_BIN}" "${RL_DIR}/logs/check_progress.py" \
  --train-log "${MED_LOG_1}" \
  --out-prefix "${MED_PROG}" \
  --ckpt-dir "${MED_CKPT_DIR}" \
  --gc-log "${GC_LOG}" \
  --max-ckpt-to-keep 3 \
  --max-optim-to-keep 2 \
  --total-steps 4 \
  --rollouts-per-step 16 \
  --eval-freq 3

echo "--- Verifying Phase 1 Checkpoint & Optimizer State ---"
du -sh "${MED_CKPT_DIR}"/global_step_*
test -d "${MED_CKPT_DIR}/global_step_1/actor/model/huggingface"
test ! -d "${MED_CKPT_DIR}/global_step_1/actor/optimizer"
test -d "${MED_CKPT_DIR}/global_step_2/actor/optimizer"
test -d "${MED_CKPT_DIR}/global_step_3/actor/optimizer"
echo "  [OK] Phase 1 verified: global_step_1 kept 7.6GB HF weights and pruned 45GB optimizer; steps 2 & 3 kept full optimizer!"

echo "=== [3/4] Phase 2: Resume run_agentic.sh medicine (step 3 -> 4) + Cross-Resume Whole-Ckpt & Optimizer GC ==="
MED_LOG_2="${LOG_DIR}/train_agentic_medicine_phase2_resume.log"
mkdir -p "${RAY_TMP_BASE}_med2"
(
  export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=4,5,6,7
  export RAR_JUDGE_BASE_URL="http://127.0.0.1:8000/v1"
  export RAY_TMPDIR="${RAY_TMP_BASE}_med2"
  export PYTHON_BIN="${PYTHON_BIN}"
  "${RL_DIR}/run_agentic.sh" medicine \
    data.train_batch_size=4 \
    data.max_prompt_length=1024 \
    data.max_response_length=1536 \
    data.val_max_samples=4 \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2560 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=2560 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.max_model_len=2560 \
    trainer.total_training_steps=4 \
    trainer.save_freq=1 \
    trainer.test_freq=4 \
    trainer.default_local_dir="${MED_CKPT_DIR}" \
    2>&1 | "${PYTHON_BIN}" "${RL_DIR}/logs/ts_pipe.py" "${MED_LOG_2}"
) &
TRAIN_PID=$!

"${PYTHON_BIN}" "${RL_DIR}/logs/check_progress.py" \
  --train-log "${MED_LOG_2}" \
  --out-prefix "${MED_PROG}" \
  --ckpt-dir "${MED_CKPT_DIR}" \
  --gc-log "${GC_LOG}" \
  --max-ckpt-to-keep 3 \
  --max-optim-to-keep 2 \
  --total-steps 4 \
  --rollouts-per-step 16 \
  --eval-freq 4 \
  --watch-interval 5 \
  --watch-pid "${TRAIN_PID}" &
MON_PID=$!

wait "${TRAIN_PID}"
wait "${MON_PID}" || true
unset MON_PID
"${ENV_DIR}/bin/ray" stop --force >/dev/null 2>&1 || true

"${PYTHON_BIN}" "${RL_DIR}/logs/check_progress.py" \
  --train-log "${MED_LOG_2}" \
  --out-prefix "${MED_PROG}" \
  --ckpt-dir "${MED_CKPT_DIR}" \
  --gc-log "${GC_LOG}" \
  --max-ckpt-to-keep 3 \
  --max-optim-to-keep 2 \
  --total-steps 4 \
  --rollouts-per-step 16 \
  --eval-freq 4

echo "--- Verifying Phase 2 Cross-Resume Checkpoint & Optimizer State ---"
grep -E "setting global step to 3" "${MED_LOG_2}"
du -sh "${MED_CKPT_DIR}"/global_step_*
test ! -d "${MED_CKPT_DIR}/global_step_1"
test -d "${MED_CKPT_DIR}/global_step_2/actor/model/huggingface"
test ! -d "${MED_CKPT_DIR}/global_step_2/actor/optimizer"
test -d "${MED_CKPT_DIR}/global_step_3/actor/optimizer"
test -d "${MED_CKPT_DIR}/global_step_4/actor/optimizer"
echo "  [OK] Phase 2 verified: resumed cleanly from step 3 -> 4; global_step_1 whole dir deleted across resume; global_step_2 slimmed to HF-only; steps 3 & 4 retain optimizer!"

# Free medicine test checkpoints before running science so GPFS peak usage stays low
rm -rf "${MED_CKPT_DIR}"

echo "=== [4/4] Phase 3: run_agentic.sh science (steps 1 -> 2, validation + checkpointing) ==="
SCI_CKPT_DIR="${VERIFY_CKPT_ROOT}/agentic/rar_science"
SCI_LOG="${LOG_DIR}/train_agentic_science.log"
SCI_PROG="${LOG_DIR}/agentic_science_progress"
mkdir -p "${RAY_TMP_BASE}_sci"
(
  export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=4,5,6,7
  export RAR_JUDGE_BASE_URL="http://127.0.0.1:8000/v1"
  export RAY_TMPDIR="${RAY_TMP_BASE}_sci"
  export PYTHON_BIN="${PYTHON_BIN}"
  "${RL_DIR}/run_agentic.sh" science \
    data.train_batch_size=4 \
    data.max_prompt_length=1024 \
    data.max_response_length=1536 \
    data.val_max_samples=4 \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2560 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=2560 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.max_model_len=2560 \
    trainer.total_training_steps=2 \
    trainer.save_freq=2 \
    trainer.test_freq=2 \
    trainer.default_local_dir="${SCI_CKPT_DIR}" \
    2>&1 | "${PYTHON_BIN}" "${RL_DIR}/logs/ts_pipe.py" "${SCI_LOG}"
) &
TRAIN_PID=$!

"${PYTHON_BIN}" "${RL_DIR}/logs/check_progress.py" \
  --train-log "${SCI_LOG}" \
  --out-prefix "${SCI_PROG}" \
  --ckpt-dir "${SCI_CKPT_DIR}" \
  --gc-log "${GC_LOG}" \
  --max-ckpt-to-keep 12 \
  --max-optim-to-keep 2 \
  --total-steps 2 \
  --rollouts-per-step 16 \
  --eval-freq 2 \
  --watch-interval 5 \
  --watch-pid "${TRAIN_PID}" &
MON_PID=$!

wait "${TRAIN_PID}"
wait "${MON_PID}" || true
unset MON_PID

"${PYTHON_BIN}" "${RL_DIR}/logs/check_progress.py" \
  --train-log "${SCI_LOG}" \
  --out-prefix "${SCI_PROG}" \
  --ckpt-dir "${SCI_CKPT_DIR}" \
  --gc-log "${GC_LOG}" \
  --max-ckpt-to-keep 12 \
  --max-optim-to-keep 2 \
  --total-steps 2 \
  --rollouts-per-step 16 \
  --eval-freq 2

test -f "${SCI_CKPT_DIR}/global_step_2/actor/ckpt_contents.json"
test -d "${SCI_CKPT_DIR}/global_step_2/actor/model/huggingface"

echo "=== GC Audit Log (${GC_LOG}) ==="
cat "${GC_LOG}"
echo "=== ALL_AGENTIC_MEDICINE_SCIENCE_AND_RESUME_GC_VERIFIED ==="
