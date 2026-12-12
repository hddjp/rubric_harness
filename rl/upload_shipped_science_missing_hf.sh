#!/usr/bin/env bash
set -euo pipefail

rl_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
env_bin="${SSTTYY_BIN:-/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/bin}"
export HF_ENDPOINT=https://huggingface.co
unset HF_HUB_OFFLINE HF_HUB_DISABLE_PROGRESS_BARS
exec "$env_bin/python" -B -u - "$rl_dir" "$@" <<'PY'
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from huggingface_hub import HfApi

repo = "moonSea/qwen3-4b-rar-shipped-science"
steps = (75, 125, 175, 225, 275)
root = Path(sys.argv[1]) / "checkpoints/shipped_raw/rar_science"
parser = argparse.ArgumentParser(
    prog="bash upload_shipped_science_missing_hf.sh",
    description=f"将 shipped-science 的五份中间 checkpoint 补传到 {repo}。",
)
parser.add_argument("--dry-run", action="store_true", help="对照本地文件与 HF 清单，仅显示待传文件数和大小")
args = parser.parse_args(sys.argv[2:])


def model_files(folder):
    index = folder / "model.safetensors.index.json"
    weights = json.loads(index.read_bytes())["weight_map"]
    if not isinstance(weights, dict) or not weights or not all(
        isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", name)
        for name in weights.values()
    ):
        raise SystemExit(f"权重分片索引无效：{index}")
    names = set(weights.values()) | {
        index.name, "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "chat_template.jinja",
    }
    files = {}
    for name in sorted(names):
        path = folder / name
        if not path.is_file() or not os.access(path, os.R_OK) or not path.stat().st_size:
            raise SystemExit(f"缺少可读的非空模型文件：{path}")
        files[name] = path.stat().st_size
    return files


def same_content(path, size, remote):
    if remote.size != size:
        return False
    with path.open("rb") as src:
        if remote.lfs:
            return hashlib.file_digest(src, "sha256").hexdigest() == remote.lfs.sha256
        # 普通 Git 文件的对象摘要包含 blob 头。
        blob = hashlib.sha1(f"blob {size}\0".encode())
        return hashlib.file_digest(src, lambda: blob).hexdigest() == remote.blob_id


api = HfApi(token=False if args.dry_run else True)


def snapshot():
    info = api.model_info(repo, revision="main", files_metadata=True)
    return info.sha, {f.rfilename: f for f in (info.siblings or [])}


head, remote_files = snapshot()
plan = []
expected = {}
total = 0
for step in steps:
    folder = root / f"global_step_{step}/actor/model/huggingface"
    dest = f"checkpoints/step-{step}"
    missing = []
    for name, size in model_files(folder).items():
        key = f"{dest}/{name}"
        expected[key] = size
        if key not in remote_files:
            missing.append(name)
            total += size
        elif not same_content(folder / name, size, remote_files[key]):
            raise SystemExit(f"远端同名文件与本地内容不同，已停止：{key}")
    if missing:
        plan.append((step, folder, dest, missing))
        print(f"step {step}：待传 {len(missing)} 个文件 → {dest}/")
    else:
        print(f"step {step}：远端文件均与本地一致，跳过")

print(f"待补传 {len(plan)} 个 checkpoint，{sum(len(names) for _, _, _, names in plan)} 个文件，{total / 1e9:.2f} GB")
if args.dry_run or not plan:
    sys.exit(0)

for step, folder, dest, names in plan:
    print(f"\n正在上传 step {step} → {repo}/{dest}")
    commit = api.upload_folder(
        repo_id=repo, repo_type="model", revision="main", parent_commit=head,
        folder_path=folder, path_in_repo=dest, allow_patterns=names,
        commit_message=f"Add missing step {step} weights and tokenizer",
    )
    head = commit.oid
    print(f"step {step} 提交完成：{commit.commit_url}")

_, remote_files = snapshot()
for key, size in expected.items():
    if key not in remote_files or remote_files[key].size != size:
        raise SystemExit(f"远端文件缺失或大小不符：{key}")
print(f"已核对五份 checkpoint 的 {len(expected)} 个文件：https://huggingface.co/{repo}/tree/main/checkpoints")
PY
