#!/usr/bin/env bash
set -euo pipefail

RL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy"
export PYTHON_BIN="${ENV_DIR}/bin/python"
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"

LOG_DIR="${RL_DIR}/debug/logs"
CACHE_DIR="${RL_DIR}/outputs/.cache"
RAY_SHORT_TMP="/tmp/ray_rl_real_$$"
mkdir -p "${LOG_DIR}" "${CACHE_DIR}" "${RAY_SHORT_TMP}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="${CACHE_DIR}/hf"
export RAY_TMPDIR="${RAY_SHORT_TMP}"

cleanup() {
  echo "=== Cleaning up Judge and Ray processes ==="
  if [[ -n "${JUDGE_PID:-}" ]] && kill -0 "${JUDGE_PID}" 2>/dev/null; then
    kill -TERM -"${JUDGE_PID}" 2>/dev/null || kill "${JUDGE_PID}" 2>/dev/null || true
    wait "${JUDGE_PID}" 2>/dev/null || true
  fi
  "${ENV_DIR}/bin/ray" stop --force >/dev/null 2>&1 || true
  rm -rf "${RAY_SHORT_TMP}" 2>/dev/null || true
}
trap cleanup EXIT

echo "=== [1/3] Starting real Qwen/Qwen3.8-27B Judge via serve_rar_judge.sh (TP=4 on 4x H200) ==="
setsid env \
  RAR_JUDGE_PORT=8000 \
  RAR_JUDGE_TP=4 \
  RAR_JUDGE_GPU_MEMORY_UTILIZATION=0.32 \
  RAR_JUDGE_MAX_NUM_SEQS=32 \
  PYTHON_BIN="${PYTHON_BIN}" \
  "${RL_DIR}/serve_rar_judge.sh" \
  >"${LOG_DIR}/real_judge_qwen38_27b.log" 2>&1 &
JUDGE_PID=$!

"${PYTHON_BIN}" - "${JUDGE_PID}" "${LOG_DIR}/real_judge_qwen38_27b.log" <<'PY'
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
        tail = open(log_path, encoding="utf-8", errors="replace").read()[-4000:]
        raise SystemExit(f"Judge server exited prematurely!\n--- LOG TAIL ---\n{tail}")
    try:
        with urllib.request.urlopen(health_url, timeout=3) as r:
            if r.status == 200:
                models = json.load(r)
                print(f"  [OK] Real Judge ready in {time.time() - start:.1f}s: {[m['id'] for m in models.get('data', [])]}", flush=True)
                break
    except Exception:
        pass
    if time.time() >= next_print:
        print(f"  ... waiting for Qwen3.8-27B Judge startup ({int(time.time() - start)}s elapsed)", flush=True)
        next_print = time.time() + 20
    time.sleep(2)
else:
    tail = open(log_path, encoding="utf-8", errors="replace").read()[-4000:]
    raise SystemExit(f"Timed out waiting for Qwen3.8-27B Judge!\n--- LOG TAIL ---\n{tail}")
PY

nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv

echo "=== [2/3] Scoring real RaR-Medicine question with live Qwen/Qwen3.8-27B across all 3 reward hooks ==="
export RAR_JUDGE_BASE_URL="http://127.0.0.1:8000/v1"
"${PYTHON_BIN}" - <<'PY'
import sys, time
from pathlib import Path
import pyarrow.parquet as pq

rl_dir = Path("/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl")
sys.path.insert(0, str(rl_dir / "src"))

import shipped_reward
import baseline_reward
import agentic_reward

rows = pq.read_table(rl_dir / "debug" / "data" / "RaR-Medicine" / "train.parquet").to_pylist()
row = rows[0]
ref_ans = row["reward_model"]["ground_truth"]

for name, mod in (("shipped", shipped_reward), ("baseline", baseline_reward), ("agentic", agentic_reward)):
    t0 = time.time()
    res = mod.compute_score(
        data_source="rar_medicine",
        solution_str=ref_ans,
        ground_truth=ref_ans,
        extra_info=row["extra_info"],
    )
    dt = time.time() - t0
    assert not res["judge_error"], f"{name} real judge failed: {res}"
    print(f"  [OK] real Qwen3.8-27B judge | reward={name:8s} | score={res['score']:.4f} | time={dt:.1f}s", flush=True)
PY

echo "=== [3/3] Running real Qwen/Qwen3-4B GRPO training + live Qwen/Qwen3.8-27B Judge on RaR-Medicine ==="
export WANDB_MODE="offline"
export WANDB_DIR="${RL_DIR}/outputs/wandb"

"${RL_DIR}/run_shipped.sh" medicine \
  data.train_batch_size=4 \
  data.max_prompt_length=1024 \
  data.max_response_length=1536 \
  data.val_max_samples=4 \
  actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2560 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=2560 \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.max_model_len=2560 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
  trainer.total_training_steps=2 \
  trainer.save_freq=-1 \
  trainer.test_freq=2 \
  trainer.project_name=real_smoke_shipped \
  trainer.experiment_name=rar_medicine_qwen3_4b \
  trainer.default_local_dir="${RL_DIR}/outputs/checkpoints/real_smoke_shipped" \
  2>&1 | tee "${LOG_DIR}/real_verl_grpo_qwen3_4b.log"

echo "=== REAL_MODEL_JUDGE_AND_RL_TRAINING_PASSED ==="
