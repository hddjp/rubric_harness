#!/usr/bin/env bash
set -euo pipefail

rl_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
env_bin="${SSTTYY_BIN:-/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/bin}"
export HF_ENDPOINT=https://huggingface.co
unset HF_HUB_OFFLINE HF_HUB_DISABLE_PROGRESS_BARS
exec "$env_bin/python" -B -u - "$rl_dir" "$env_bin/hf" "$@" <<'PY'
import argparse
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

DEFAULT_REPO = "moonSea/qwen3-4b-rar-agentic-origin-science"

rl = Path(sys.argv[1])
hf = sys.argv[2]
parser = argparse.ArgumentParser(
    prog="bash upload_agentic_origin_science_hf.sh",
    description="新建公开的 Hugging Face 模型仓库，上传 agentic_origin/rar_science 全部 12 个 checkpoint 和 W&B 数据。",
)
parser.add_argument(
    "repo", nargs="?", default=DEFAULT_REPO,
    help=f"目标公开模型仓库，默认使用 {DEFAULT_REPO}",
)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--prepare-only", action="store_true", help="仅本地校验模型与 W&B 归档，归档缺失时重建")
mode.add_argument("--resume", action="store_true", help="继续上传到本次训练已创建的公开仓库")
args = parser.parse_args(sys.argv[3:])
if not args.prepare_only and not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo, re.ASCII):
    parser.error("仓库名应为 用户名或组织/仓库名")
print(f"目标公开模型仓库为 {args.repo}")

from safetensors import safe_open

root = rl / "checkpoints/agentic_origin/rar_science"
output = rl / "outputs"
archive = output / "agentic-origin-science-wandb.tar.gz"
archive_path = f"wandb/{archive.name}"
# 只选正式的 300 步会话，不合并此前的短测。
run = output / "wandb/wandb/offline-run-20261213_134659-b9a8a1d9"
record = run / "run-b9a8a1d9.wandb"
logfile = rl / "logs/train_agentic_origin_science_20261213_214416.log"
final_step = 300
metrics_name = f"agentic-origin-science-steps-1-{final_step}.log"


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

    with tempfile.TemporaryDirectory(dir=output, prefix=".agentic-origin-science-") as tmp:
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
print(f"已核对 W&B 归档 {archive.name}，包含正式运行 b9a8a1d9 和连续 {final_step} 步指标")
expected_sizes[archive_path] = archive.stat().st_size
if args.prepare_only:
    print(f"本地校验通过，计划上传 {len(expected_sizes)} 个文件，未连接 Hugging Face。")
    sys.exit(0)

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

api = HfApi(token=True)
repo = args.repo


def public_repo_files():
    info = api.model_info(repo, files_metadata=True)
    if info.private is not False:
        raise SystemExit(f"{repo} 不是公开仓库，请检查仓库名和可见性")
    return {f.rfilename: f for f in (info.siblings or [])}


def check_remote_archive(remote):
    data = archive.read_bytes()
    if remote.lfs:
        matches = hashlib.sha256(data).hexdigest() == remote.lfs.sha256
    else:
        matches = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == remote.blob_id
    if not matches:
        raise SystemExit(f"{repo} 的 W&B 归档与本地不一致，请检查仓库名")


if not args.resume:
    try:
        api.create_repo(repo, repo_type="model", visibility="public", exist_ok=False)
    except HfHubHTTPError as exc:
        if exc.response.status_code == 409:
            raise SystemExit(f"{repo} 已存在。请换一个新名字，或对本次训练的仓库使用 --resume") from exc
        raise
files = public_repo_files()
if args.resume:
    if archive_path in files:
        check_remote_archive(files[archive_path])
    elif set(files) - {".gitattributes"}:
        raise SystemExit(f"{repo} 已有其他文件，但没有本次训练的 W&B 归档，请检查仓库名")

upload = [hf, "upload", repo, "--no-private", "--format", "human"]
if archive_path not in files:
    print(f"上传 W&B → {repo}/{archive_path}")
    subprocess.run(
        [
            *upload, str(archive), archive_path, "--commit-message",
            "Archive agentic_origin science W&B run and training metrics for steps 1-300",
        ],
        check=True,
    )
for step, folder, dest, sizes in plan:
    if args.resume and all(
        (remote := files.get(str(Path(dest, name)))) is not None and remote.size == size
        for name, size in sizes.items()
    ):
        print(f"step {step} 的远端文件路径与大小均匹配，跳过")
        continue
    print(f"\n上传 step {step} → {repo}/{dest}")
    include = [arg for name in sizes for arg in ("--include", name)]
    subprocess.run(
        [
            *upload,
            str(folder),
            dest,
            *include,
            "--commit-message",
            f"Upload step {step} weights and tokenizer",
        ],
        check=True,
    )

files = public_repo_files()
missing = [name for name, size in expected_sizes.items() if name not in files or files[name].size != size]
if missing:
    raise SystemExit("以下远端文件缺失或大小不符\n" + "\n".join(missing))
check_remote_archive(files[archive_path])
print(f"已核对公开仓库中 {len(expected_sizes)} 个文件的路径和大小，以及 W&B 归档摘要")
print(f"https://huggingface.co/{repo}")
PY
