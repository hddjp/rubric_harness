#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf '用法：bash %s <HF用户名或组织/仓库名>\n' "${0##*/}"
  printf '本地打包和检查：bash %s --prepare-only\n' "${0##*/}"
}

if [[ $# -eq 1 && "$1" == --help ]]; then usage; exit 0; fi
if [[ $# -ne 1 ]]; then usage >&2; exit 2; fi
repo=$1
if [[ "$repo" != --prepare-only && ! "$repo" =~ ^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$ ]]; then
  usage >&2
  exit 2
fi

rl_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
out="$rl_dir/outputs"
wb="$out/wandb/wandb"
ckpt="$rl_dir/checkpoints/shipped_raw/rar_science"
env_bin="${SSTTYY_BIN:-/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/bin}"
hf="$env_bin/hf"
runs=(offline-run-20261202_150215-d624o0bx offline-run-20261203_075258-mjbqi4wk)
history=shipped-science-steps-1-300.log
archive=shipped-science-wandb.tar.gz

export HF_ENDPOINT=https://huggingface.co
unset HF_HUB_OFFLINE HF_HUB_DISABLE_PROGRESS_BARS
if [[ "$repo" != --prepare-only ]]; then
  "$hf" auth whoami
fi

steps=(100 150 200 250 300)
if [[ -d "$ckpt/global_step_50" ]]; then
  steps=(50 "${steps[@]}")
else
  printf '跳过 step 50（原 checkpoint 已清理）。\n'
fi

work=$(mktemp -d -- "$out/.shipped-science-upload.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

# 以 safetensors 索引为准，逐步生成供 hf upload 使用的精确文件清单。
"$env_bin/python" -B - "$ckpt" "$work" "${steps[@]}" <<'PY'
import json
import os
import sys
from pathlib import Path

root, work = map(Path, sys.argv[1:3])
for step in sys.argv[3:]:
    model = root / f"global_step_{step}" / "actor/model/huggingface"
    index = model / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values())
    if not shards or any(Path(s).name != s or not s.endswith(".safetensors") for s in shards):
        raise SystemExit(f"step {step} 的权重索引无效：{index}")
    files = shards | {index.name, "config.json", "tokenizer.json", "tokenizer_config.json"}
    for name in ("generation_config.json", "chat_template.jinja", "special_tokens_map.json",
                 "added_tokens.json", "vocab.json", "merges.txt"):
        if (model / name).is_file():
            files.add(name)
    for name in files:
        path = model / name
        if not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK):
            raise SystemExit(f"step {step} 缺少可读的模型文件：{path}")
    (work / f"step-{step}.files").write_text("\n".join(sorted(files)) + "\n")
    size = sum((model / name).stat().st_size for name in files)
    print(f"step {step}：{len(shards)} 个权重分片，{len(files)} 个推理文件，{size / 1e9:.2f} GB")
PY

logs=()
tar_excludes=()
for run in "${runs[@]}"; do
  record="$wb/$run/run-${run##*-}.wandb"
  if [[ ! -s "$record" || ! -r "$record" ]]; then
    printf '缺少可读的 W&B 离线记录：%s\n' "$record" >&2
    exit 1
  fi
  logs+=("$wb/$run/files/output.log")
  debug_link="$run/logs/debug-core.log"
  if [[ -L "$wb/$debug_link" && ! -e "$wb/$debug_link" ]]; then
    tar_excludes+=("--exclude=$debug_link")
  fi
done

# 第一段的二进制 history 只到 149；输出日志保留了 step 150 的完整指标。
LC_ALL=C awk -F 'training/global_step:' '
  NF > 1 {
    step = $2 + 0
    if (step != ++n) {
      printf "Expected step %d, found %d in %s\n", n, step, FILENAME > "/dev/stderr"
      failed = 1
      exit 1
    }
    print
  }
  END {
    if (!failed && n != 300) {
      printf "Expected 300 steps, found %d\n", n > "/dev/stderr"
      exit 1
    }
  }
' "${logs[@]}" > "$work/$history"

touch -r "${logs[1]}" "$work/$history"
tar --sort=name --dereference "${tar_excludes[@]}" -czf "$work/$archive" \
  -C "$wb" "${runs[@]}" -C "$work" "$history"
mv -f -- "$work/$archive" "$out/$archive"
printf '归档已生成：%s（两个原始 run 和连续 300 步的指标日志）\n' "$out/$archive"

if [[ "$repo" == --prepare-only ]]; then exit 0; fi
"$hf" repos create "$repo" --repo-type model --private --exist-ok
"$hf" upload "$repo" "$out/$archive" "wandb/$archive" --private --format human \
  --commit-message "Archive both W&B runs and the metrics for steps 1–300"

for step in "${steps[@]}"; do
  model="$ckpt/global_step_$step/actor/model/huggingface"
  dest="checkpoints/step-$step"
  if [[ "$step" == 300 ]]; then dest=.; fi
  include=()
  while IFS= read -r file; do
    include+=(--include "$file")
  done < "$work/step-$step.files"
  printf '\n上传 step %s → %s/%s\n' "$step" "$repo" "$dest"
  "$hf" upload "$repo" "$model" "$dest" "${include[@]}" --private --format human \
    --commit-message "Upload step $step model weights and tokenizer"
done

"$hf" models ls "$repo" --recursive --format human
printf '\n上传完成：https://huggingface.co/%s\n' "$repo"
