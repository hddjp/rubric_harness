#!/usr/bin/env bash
set -euo pipefail

RL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy"
export PYTHON_BIN="${ENV_DIR}/bin/python"
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"

LOG_DIR="${RL_DIR}/debug/logs"
CACHE_DIR="${RL_DIR}/debug/.runtime_cache"
RAY_SHORT_TMP="/tmp/ray_rl_smoke_$$"
mkdir -p "${LOG_DIR}" "${CACHE_DIR}" "${RAY_SHORT_TMP}"

export HF_HOME="${CACHE_DIR}/hf"
export VLLM_CACHE_ROOT="${CACHE_DIR}/vllm"
export TRITON_CACHE_DIR="${CACHE_DIR}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_DIR}/inductor"
export FLASHINFER_WORKSPACE_BASE="${CACHE_DIR}/flashinfer"
export RAY_TMPDIR="${RAY_SHORT_TMP}"

cleanup() {
  if [[ -n "${MOCK_JUDGE_PID:-}" ]] && kill -0 "${MOCK_JUDGE_PID}" 2>/dev/null; then
    kill "${MOCK_JUDGE_PID}" 2>/dev/null || true
  fi
  if [[ -n "${VLLM_JUDGE_PID:-}" ]] && kill -0 "${VLLM_JUDGE_PID}" 2>/dev/null; then
    kill -TERM -"${VLLM_JUDGE_PID}" 2>/dev/null || kill "${VLLM_JUDGE_PID}" 2>/dev/null || true
  fi
  "${ENV_DIR}/bin/ray" stop --force >/dev/null 2>&1 || true
  rm -rf "${RAY_SHORT_TMP}" 2>/dev/null || true
}
trap cleanup EXIT

echo "=== [1/4] Starting local mock OpenAI-compatible RaR judge server ==="
export RAR_JUDGE_BASE_URL="http://127.0.0.1:18000/v1"
"${PYTHON_BIN}" "${RL_DIR}/debug/mock_judge_server.py" --host 127.0.0.1 --port 18000 \
  >"${LOG_DIR}/mock_judge.log" 2>&1 &
MOCK_JUDGE_PID=$!
sleep 2

echo "=== [2/4] Verifying all 3 RaR reward functions (shipped / baseline / agentic) on real dataset rows ==="
"${PYTHON_BIN}" - <<'PY'
import sys
from pathlib import Path
import pyarrow.parquet as pq

rl_dir = Path("/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/project/rubric_harness/rl")
sys.path.insert(0, str(rl_dir / "src"))

import shipped_reward
import baseline_reward
import agentic_reward

for dirname, ds in (("RaR-Medicine", "rar_medicine"), ("RaR-Science", "rar_science")):
    rows = pq.read_table(rl_dir / "debug" / "data" / dirname / "train.parquet").to_pylist()
    row = rows[0]
    sol = "Based on clinical and scientific evidence, the answer addresses the core mechanism."
    for name, mod in (("shipped", shipped_reward), ("baseline", baseline_reward), ("agentic", agentic_reward)):
        res = mod.compute_score(
            data_source=ds,
            solution_str=sol,
            ground_truth=row["reward_model"]["ground_truth"],
            extra_info=row["extra_info"],
        )
        assert not res["judge_error"], f"{name}/{ds} failed: {res}"
        assert 0.0 <= res["score"] <= 1.0, f"{name}/{ds} invalid score: {res}"
        print(f"  [OK] reward={name:8s} domain={ds:13s} score={res['score']:.4f}")
print("ALL_REWARD_HOOKS_VERIFIED")
PY

if [[ "${SKIP_JUDGE_VLLM_SMOKE:-0}" != "1" ]]; then
echo "=== [3/4] Verifying serve_rar_judge.sh (vLLM TP=4 + FLASH_ATTN on 4x H200) ==="
setsid env \
  RAR_JUDGE_MODEL="${RL_DIR}/debug/tiny_qwen3_tp4" \
  RAR_JUDGE_PORT=18001 \
  RAR_JUDGE_TP=4 \
  RAR_JUDGE_GPU_MEMORY_UTILIZATION=0.25 \
  PYTHON_BIN="${PYTHON_BIN}" \
  "${RL_DIR}/serve_rar_judge.sh" --max-model-len 2048 \
  >"${LOG_DIR}/vllm_judge_smoke.log" 2>&1 &
VLLM_JUDGE_PID=$!

"${PYTHON_BIN}" - <<'PY'
import json, time, urllib.request

health_url = "http://127.0.0.1:18001/v1/models"
deadline = time.time() + 240
while time.time() < deadline:
    try:
        with urllib.request.urlopen(health_url, timeout=3) as r:
            if r.status == 200:
                models = json.load(r)
                model_id = models["data"][0]["id"]
                print(f"  [OK] vLLM TP=4 server ready: {model_id}")
                break
    except Exception:
        time.sleep(2)
else:
    raise RuntimeError("Timed out waiting for serve_rar_judge.sh vLLM TP=4 server")

req_body = json.dumps({
    "model": model_id,
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 16,
    "temperature": 0.0,
}).encode("utf-8")
req = urllib.request.Request(
    "http://127.0.0.1:18001/v1/chat/completions",
    data=req_body,
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as r:
    resp = json.load(r)
print("  [OK] vLLM TP=4 completion response finish_reason:", resp["choices"][0]["finish_reason"])
PY

kill -TERM -"${VLLM_JUDGE_PID}" 2>/dev/null || kill "${VLLM_JUDGE_PID}" 2>/dev/null || true
wait "${VLLM_JUDGE_PID}" 2>/dev/null || true
unset VLLM_JUDGE_PID
sleep 3
fi

echo "=== [4/4] Running end-to-end VERL GRPO training (Megatron TP=4 + vLLM TP=4 + RaR dataset + baseline_reward) ==="
export RAR_JUDGE_BASE_URL="http://127.0.0.1:18000/v1"
export WANDB_MODE="offline"
export WANDB_DIR="${RL_DIR}/debug/wandb"
mkdir -p "${WANDB_DIR}"

"${RL_DIR}/run_baseline.sh" medicine \
  actor_rollout_ref.model.path="${RL_DIR}/debug/tiny_qwen3_tp4" \
  data.train_files="${RL_DIR}/debug/data/RaR-Medicine/train.parquet" \
  data.val_files="${RL_DIR}/debug/data/RaR-Medicine/val.parquet" \
  data.train_batch_size=8 \
  data.max_prompt_length=512 \
  data.max_response_length=64 \
  actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=1024 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=1024 \
  actor_rollout_ref.rollout.max_model_len=1024 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
  trainer.total_training_steps=2 \
  trainer.save_freq=-1 \
  trainer.test_freq=2 \
  trainer.project_name=smoke_baseline \
  trainer.experiment_name=rar_medicine_smoke \
  trainer.default_local_dir="${RL_DIR}/debug/checkpoints/smoke_baseline" \
  2>&1 | tee "${LOG_DIR}/verl_grpo_smoke.log"

echo "=== ALL_SMOKE_TESTS_PASSED ==="
