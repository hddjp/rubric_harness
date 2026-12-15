#!/usr/bin/env bash
# Run without arguments to add only the two completed Agentic Origin runs.
set -euo pipefail
rl_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
env_bin="${SSTTYY_BIN:-/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/bin}"
export HF_ENDPOINT=https://huggingface.co
export HF_XET_CACHE="${HF_XET_CACHE:-$rl_dir/outputs/.cache/hf/xet}"
unset HF_HUB_OFFLINE
exec "$env_bin/python" -B -u - "$rl_dir" "$@" <<'PY'
import argparse
import hashlib
import sys
from pathlib import Path

repo = "moonSea/qwen3-4b-rar-reward-logs"
output = Path(sys.argv[1]) / "outputs"
parser = argparse.ArgumentParser(
    prog="bash upload_agentic_origin_reward_logs_hf.sh",
    description=f"将 Medicine 和 Science 正式训练的四份日志追加到公开仓库 {repo}。重复运行将跳过已核验的文件。",
)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--prepare-only", action="store_true", help="只核验本地文件并展示清单，不联网")
mode.add_argument("--dry-run", action="store_true", help="同时比对远端文件，不执行上传")
args = parser.parse_args(sys.argv[2:])

# 固定正式实验文件的 SHA-256 和北京时间戳。复制文件后即使 mtime 变化也不会重复发布。
manifest = (
    (
        "agentic_origin_medicine_reward_log.jsonl",
        "agentic_origin_medicine_reward_log_20261213_182950.jsonl",
        "d0b1f427e1f88792e7e7e4a9c0a218f54fd479556d329520c5225877a78020ff",
    ),
    (
        "agentic_origin_medicine_error.txt",
        "agentic_origin_medicine_error_20261213_182950.txt",
        "f9554e0dd467eeeba2d56e4248e587335f739890568f1d202a62b3fb825ca379",
    ),
    (
        "agentic_origin_science_fast_20261213_214416_reward_log.jsonl",
        "agentic_origin_science_reward_log_20261214_154242.jsonl",
        "01f7fa0913b62135053a832f58461a80ae0c5e5743af43dfc9cfd0877ec8ded8",
    ),
    (
        "agentic_origin_science_fast_20261213_214416_error.txt",
        "agentic_origin_science_error_20261214_154242.txt",
        "aad7add7d774bf9f7cac289fb16dfac5c9d0e912a3f2128cee655dc8beeafc10",
    ),
)

print(f"目标公开模型仓库为 https://huggingface.co/{repo}")
plan = {}
for local, dest, sha256 in manifest:
    path = output / local
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"日志缺失、为空或为软链接，已停止处理 {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise SystemExit(f"{path} 与正式训练时核对的内容不一致，已停止上传")
    size = path.stat().st_size
    plan[dest] = (path, size, sha256)
    print(f"{local} → {dest} ({size:,} bytes)")
print(f"已核验 {len(plan)} 个文件，共 {sum(item[1] for item in plan.values()) / 1e9:.3f} GB")
if args.prepare_only:
    sys.exit(0)

from huggingface_hub import CommitOperationAdd, HfApi

api = HfApi(token=True)


def snapshot(revision):
    info = api.model_info(repo, revision=revision, files_metadata=True)
    if info.id != repo or info.private is not False or not info.sha:
        raise SystemExit("仓库名、可见性或版本不符合预期，已停止")
    return info.sha, {file.rfilename: file for file in info.siblings}


def matches(dest, remote):
    path, size, sha256 = plan[dest]
    if remote.size != size:
        return False
    if remote.lfs:
        return remote.lfs.sha256 == sha256
    # HF 对普通 Git 文件返回含 blob 头的 SHA-1。
    digest = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, lambda: digest).hexdigest() == remote.blob_id


head, files = snapshot("main")
pending = []
for dest in plan:
    if dest not in files:
        pending.append(dest)
    elif not matches(dest, files[dest]):
        raise SystemExit(f"远端同名文件 {dest} 的内容不同，已停止，不会覆盖")
    else:
        print(f"远端摘要一致，跳过 {dest}")

print(f"待上传 {len(pending)} 个文件")
if args.dry_run or not pending:
    sys.exit(0)

# 单次提交，远端分支若在检查后发生变化则拒绝覆盖，重新运行即可重新核对。
commit = api.create_commit(
    repo_id=repo, repo_type="model", revision="main", parent_commit=head,
    operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=plan[name][0]) for name in pending],
    commit_message="Add agentic_origin Medicine and Science reward and error logs for 300-step runs",
)
print(f"已提交 {commit.commit_url}")
_, published = snapshot(commit.oid)
for name in plan:
    if name not in published or not matches(name, published[name]):
        raise SystemExit(f"{name} 上传后核验失败，请检查提交 {commit.oid}")
print("四个远端文件均已通过大小和内容摘要校验。")
PY
