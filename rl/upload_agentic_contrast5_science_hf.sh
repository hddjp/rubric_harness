#!/usr/bin/env bash
set -euo pipefail

rl_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
env_bin="${SSTTYY_BIN:-/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/bin}"
export HF_ENDPOINT=https://huggingface.co
export HF_XET_CACHE="${HF_XET_CACHE:-$rl_dir/outputs/.cache/hf/xet}"
unset HF_HUB_OFFLINE
exec "$env_bin/python" -B -u - "$rl_dir" "$@" <<'PY'
import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path

DEFAULT_REPO = "moonSea/qwen3-4b-rar-agentic-contrast5-science"

rl = Path(sys.argv[1])
parser = argparse.ArgumentParser(
    prog="bash upload_agentic_contrast5_science_hf.sh",
    description="新建公开的 Hugging Face 模型仓库，上传 agentic_contrast5/rar_science_fast 全部 12 个 checkpoint、W&B 归档和奖励 JSONL。",
)
parser.add_argument(
    "repo", nargs="?", default=DEFAULT_REPO,
    help=f"目标公开模型仓库，默认使用 {DEFAULT_REPO}",
)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--prepare-only", action="store_true", help="仅本地校验模型、奖励日志与 W&B 归档，归档缺失时重建")
mode.add_argument("--resume", action="store_true", help="继续上传到本次训练已创建的公开仓库")
mode.add_argument("--verify-only", action="store_true", help="只核对远端与本地内容，不写入远端")
args = parser.parse_args(sys.argv[2:])
if not args.prepare_only and not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo, re.ASCII):
    parser.error("仓库名应为 用户名或组织/仓库名")
print(f"目标公开模型仓库为 {args.repo}")

from safetensors import safe_open

root = rl / "checkpoints/agentic_contrast5/rar_science_fast"
output = rl / "outputs"
archive = output / "agentic-contrast5-science-wandb.tar.gz"
archive_path = f"wandb/{archive.name}"
# 只选正式的 300 步会话，不合并此前的短测。
run = output / "wandb/wandb/offline-run-20261215_164120-d6d6e900"
record = run / "run-d6d6e900.wandb"
session = rl / "logs/agentic_contrast5_science_fast_20261216_002342"
logfile = session / "train.log"
reward = output / f"{session.name}_reward_log.jsonl"
reward_path = f"logs/{reward.name}"
reward_sha256 = "52d91ac401ef9f42d37085da4d7269a9f14b3cb41a0d3811de0e4ce8d53fb342"
final_step = 300
metrics_name = f"agentic-contrast5-science-steps-1-{final_step}.log"


def model_files(folder):
    index = folder / "model.safetensors.index.json"
    weights = json.loads(index.read_bytes())["weight_map"]
    if not isinstance(weights, dict) or not weights or not all(
        isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", name)
        for name in weights.values()
    ):
        raise SystemExit(f"{index} 中的权重分片索引无效")
    shards = set(weights.values())
    names = shards | {index.name, "config.json", "tokenizer.json", "tokenizer_config.json"}
    for name in (
        "generation_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
    ):
        if (folder / name).is_file():
            names.add(name)
    sizes = {}
    for name in sorted(names):
        file = folder / name
        if file.is_symlink() or not file.is_file() or not os.access(file, os.R_OK) or not file.stat().st_size:
            raise SystemExit(f"请检查 {file} 是否为可读的非空模型文件")
        if name in shards:
            with safe_open(file, framework="np") as shard:
                if set(shard.keys()) != {key for key, value in weights.items() if value == name}:
                    raise SystemExit(f"{file} 与权重索引不匹配")
        sizes[name] = file.stat().st_size
    return sizes, len(shards)


def training_metrics():
    lines = []
    with logfile.open("rb") as source:
        for line in source:
            match = re.search(rb"\btraining/global_step:(\d+)\b", line)
            if match:
                step = int(match[1])
                if step != len(lines) + 1:
                    raise SystemExit(f"{logfile} 指标不连续，期望第 {len(lines) + 1} 步，实际为第 {step} 步")
                lines.append(line.rstrip(b"\r\n") + b"\n")
    if len(lines) != final_step:
        raise SystemExit(f"{logfile} 应有 {final_step} 步指标，实际有 {len(lines)} 步")
    return b"".join(lines)


def prepare_wandb():
    history = training_metrics()
    if not record.is_file() or not record.stat().st_size:
        raise SystemExit(f"缺少原始 W&B 记录 {record}")
    # 复用训练完成时的归档。原 worker 上的 debug-core.log 软链接可能已经失效。
    allowed = (
        "files/output.log", "files/requirements.txt", "logs/debug-core.log",
        "logs/debug-internal.log", "logs/debug.log", record.name,
    )
    sources = {f"runs/{run.name}/{name}": run / name for name in allowed}

    def verify(path):
        with tarfile.open(path, "r:gz") as tar:
            names = tar.getnames()
            if (len(names) != len(set(names)) or set(names) - sources.keys() - {metrics_name}
                    or any(not member.isfile() for member in tar)):
                raise SystemExit(f"{path} 包含非预期文件")
            if metrics_name not in names or tar.extractfile(metrics_name).read() != history:
                raise SystemExit(f"{path} 中的训练指标与正式日志不符")
            raw = f"runs/{run.name}/{record.name}"
            if raw not in names or tar.extractfile(raw).read() != record.read_bytes():
                raise SystemExit(f"{path} 与正式运行记录不符")

    if archive.exists():
        verify(archive)
        return

    with tempfile.TemporaryDirectory(dir=output, prefix=".agentic-contrast5-science-") as tmp:
        packed = Path(tmp) / archive.name
        with packed.open("wb") as raw, gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6,
        ) as gz, tarfile.open(fileobj=gz, mode="w|", format=tarfile.GNU_FORMAT) as tar:
            for name, path in sources.items():
                if path.is_file():
                    member = tarfile.TarInfo(name)
                    member.size = path.stat().st_size
                    with path.open("rb") as f:
                        tar.addfile(member, f)
            member = tarfile.TarInfo(metrics_name)
            member.size = len(history)
            tar.addfile(member, io.BytesIO(history))
        verify(packed)
        os.link(packed, archive)


steps = range(25, final_step + 1, 25)
latest = int((root / "latest_checkpointed_iteration.txt").read_text().strip())
missing_steps = [step for step in steps if not (root / f"global_step_{step}").is_dir()]
if missing_steps:
    raise SystemExit(f"缺少步骤 {missing_steps} 对应的 checkpoint")
if latest != final_step:
    raise SystemExit(f"训练终点应为 {final_step}，本地记录为 {latest}")

plan = []
expected_sizes = {}
for step in steps:
    folder = root / f"global_step_{step}/actor/model/huggingface"
    sizes, shards = model_files(folder)
    dest = "." if step == final_step else f"checkpoints/step-{step}"
    plan.append((step, folder, dest, sizes))
    expected_sizes.update({str(Path(dest, name)): size for name, size in sizes.items()})
    print(f"step {step}  共 {len(sizes)} 个推理文件，含 {shards} 个权重分片 → {dest}")
print(f"共 {len(plan)} 个 checkpoint，模型文件合计 {sum(expected_sizes.values()) / 1e9:.2f} GB")
prepare_wandb()
print(f"已核对 W&B 归档 {archive.name}，包含正式运行 d6d6e900 和连续 {final_step} 步指标")
expected_sizes[archive_path] = archive.stat().st_size
if (session / "train.exit").read_text().strip() != "0" or (session / "wandb_run_id").read_text().strip() != "d6d6e900":
    raise SystemExit("训练会话未正常退出或 W&B 运行 ID 不匹配")
if reward.is_symlink() or not reward.is_file() or reward.stat().st_size != 2601354151:
    raise SystemExit(f"本次正式训练的奖励日志缺失或大小不符 {reward}")
with reward.open("rb") as source:
    if hashlib.file_digest(source, "sha256").hexdigest() != reward_sha256:
        raise SystemExit("奖励日志与已核验的正式运行内容不符")
expected_sizes[reward_path] = reward.stat().st_size
print(f"已核对 82,788 条奖励记录的文件摘要，目标路径 {reward_path}")
print(f"总计 {sum(expected_sizes.values()) / 1e9:.3f} GB")
if args.prepare_only:
    print(f"本地校验通过，计划上传 {len(expected_sizes)} 个文件，未连接 Hugging Face。")
    sys.exit(0)

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError

api = HfApi(token=True)
repo = args.repo
groups = [
    ("Archive W&B run d6d6e900 and metrics for steps 1-300", {archive_path: archive}),
    ("Add Contrast5 Science reward log for all 300 steps", {reward_path: reward}),
]
# 先发布可直接加载的最终权重，其余检查点各自提交，方便中断后接续。
for step, folder, dest, sizes in [plan[-1], *plan[:-1]]:
    groups.append((f"Upload step {step} weights and tokenizer", {
        str(Path(dest, name)): folder / name for name in sizes
    }))
sources = {name: path for _, group in groups for name, path in group.items()}
digests = {reward_path: reward_sha256, archive_path: hashlib.sha256(archive.read_bytes()).hexdigest()}


def snapshot():
    info = api.model_info(repo, revision="main", files_metadata=True, timeout=60)
    if info.id != repo or info.private is not False or not info.sha:
        raise SystemExit("仓库名、版本或可见性与预期不符")
    return info.sha, {f.rfilename: f for f in info.siblings}


def verify(name, remote):
    if remote is None or remote.size != expected_sizes[name]:
        raise SystemExit(f"远端文件缺失或大小不符 {name}")
    if remote.lfs:
        if name not in digests:
            with sources[name].open("rb") as stream:
                digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        matches = remote.lfs.sha256 == digests[name]
    else:
        blob = hashlib.sha1(f"blob {remote.size}\0".encode())
        with sources[name].open("rb") as stream:
            matches = hashlib.file_digest(stream, lambda: blob).hexdigest() == remote.blob_id
    if not matches:
        raise SystemExit(f"远端文件摘要与本地不同，停止操作 {name}")


if not args.resume and not args.verify_only:
    try:
        api.create_repo(repo, repo_type="model", visibility="public", exist_ok=False)
    except HfHubHTTPError as exc:
        if exc.response.status_code == 409:
            raise SystemExit(f"{repo} 已存在。如为本次实验的仓库，请用 --resume 继续") from exc
        raise

head, files = snapshot()
if args.resume and archive_path not in files and files.keys() - {".gitattributes"}:
    raise SystemExit("仓库已有文件且没有本次实验的 W&B 归档，请检查仓库名")
# 续传前核对已有文件。每次提交都限定父版本，防止覆盖并发写入。
for name in sources:
    if args.verify_only or name in files:
        verify(name, files.get(name))

if not args.verify_only:
    for message, group in groups:
        pending = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=path)
                   for name, path in group.items() if name not in files]
        if not pending:
            print(f"远端已核对，跳过 {message}")
            continue
        print(f"{message}  共 {len(pending)} 个文件")
        commit = api.create_commit(repo_id=repo, repo_type="model", revision="main",
                                   parent_commit=head, operations=pending, commit_message=message)
        head = commit.oid
        for op in pending:
            if op.path_in_repo not in digests:
                digests[op.path_in_repo] = op.upload_info.sha256.hex()
        print(f"已提交 {commit.commit_url}")
    _, files = snapshot()
    for name in sources:
        verify(name, files.get(name))
print(f"已核对 {len(sources)} 个远端文件的大小和内容摘要")
print(f"https://huggingface.co/{repo}")
PY
