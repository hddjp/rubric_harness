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

rl = Path(sys.argv[1])
hf = sys.argv[2]
parser = argparse.ArgumentParser(
    prog="bash upload_agentic_medicine_hf.sh",
    description="将 agentic/rar_medicine 的全部 HF 模型和 W&B 记录上传到新的私有模型仓库。",
)
parser.add_argument("repo", nargs="?", help="HF 用户名或组织/新仓库名")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--prepare-only", action="store_true", help="仅检查本地模型并打包 W&B")
mode.add_argument("--resume", action="store_true", help="继续向上次中断的仓库上传")
args = parser.parse_args(sys.argv[3:])
if not args.prepare_only and not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo or "", re.ASCII):
    parser.error("请指定 HF 用户名或组织/仓库名，或使用 --prepare-only")

root = rl / "checkpoints/agentic/rar_medicine"
output = rl / "outputs"
archive = output / "agentic-medicine-wandb.tar.gz"
archive_path = f"wandb/{archive.name}"


def model_files(folder):
    index = folder / "model.safetensors.index.json"
    weights = json.loads(index.read_bytes())["weight_map"]
    if not isinstance(weights, dict) or not weights or not all(
        isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", name)
        for name in weights.values()
    ):
        raise SystemExit(f"模型索引中的分片名无效：{index}")
    shards = set(weights.values())
    names = shards | {index.name, "config.json", "tokenizer.json", "tokenizer_config.json"}
    for name in ("generation_config.json", "chat_template.jinja", "special_tokens_map.json",
                 "added_tokens.json", "vocab.json", "merges.txt"):
        if (folder / name).is_file():
            names.add(name)
    sizes = {}
    for name in sorted(names):
        file = folder / name
        if not file.is_file() or not os.access(file, os.R_OK) or file.stat().st_size == 0:
            raise SystemExit(f"缺少可读的非空模型文件：{file}")
        sizes[name] = file.stat().st_size
    return sizes, len(shards)


def merged_history(last):
    # 第二次从头训练到 61，但续训从 checkpoint 50 恢复。采用完整的 trainer 输出。
    segments = [
        ("train_agentic_medicine_20261205_230607.log", 1, 50),
        ("train_agentic_medicine_20261206_144114.log", 51, last),
    ]
    history = []
    for filename, first, end in segments:
        expected = first
        with (rl / "logs" / filename).open("rb") as log:
            for line in log:
                match = re.search(rb"\btraining/global_step:(\d+)\b", line)
                if not match:
                    continue
                step = int(match[1])
                if first <= step <= end:
                    if step != expected:
                        raise SystemExit(f"{filename} 指标不连续：预期 step {expected}，读到 {step}")
                    history.append(line.rstrip(b"\r\n") + b"\n")
                    expected += 1
        if expected != end + 1:
            raise SystemExit(f"{filename} 缺少 step {expected}–{end} 的指标")
    return b"".join(history)


def pack_wandb(last):
    runs = [
        ("offline-run-20261205_095407-95oi5gky", "earlier-attempts"),
        ("offline-run-20261205_150843-wqwj51r6", "runs"),
        ("offline-run-20261206_065010-v292fhaw", "runs"),
    ]
    history = merged_history(last)
    # 固定 gzip 时间和归档顺序，重复运行可以校验同一份归档。
    with tempfile.TemporaryDirectory(dir=output, prefix=".agentic-medicine-") as tmp:
        packed = Path(tmp) / archive.name
        with packed.open("wb") as raw, gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6,
        ) as gz, tarfile.open(fileobj=gz, mode="w|", format=tarfile.GNU_FORMAT) as tar:
            for name, group in runs:
                run = output / "wandb" / "wandb" / name
                record = run / ("run-" + name.rsplit("-", 1)[1] + ".wandb")
                if not record.is_file() or not record.stat().st_size:
                    raise SystemExit(f"缺少 W&B 离线记录：{record}")
                for file in sorted(run.rglob("*")):
                    if file.is_file():
                        # 用真实内容归档有效的文件链接；离线节点上失效的 debug 链接跳过。
                        tar.add(file.resolve(), arcname=f"{group}/{name}/{file.relative_to(run)}",
                                recursive=False)
            info = tarfile.TarInfo(f"agentic-medicine-steps-1-{last}.log")
            info.size = len(history)
            tar.addfile(info, io.BytesIO(history))
        packed.replace(archive)
    print(f"W&B 归档：{archive}（3 个原始 run，合并指标 1–{last}）")


steps = sorted(int(p.name.split("_")[-1]) for p in root.iterdir()
               if p.is_dir() and re.fullmatch(r"global_step_\d+", p.name))
if not steps:
    raise SystemExit(f"未找到 checkpoint：{root}")
latest = int((root / "latest_checkpointed_iteration.txt").read_text().strip())
if steps[-1] != latest:
    raise SystemExit(f"最新目录为 step {steps[-1]}，训练记录为 step {latest}，请检查 checkpoint")

plan = []
expected_sizes = {}
for step in steps:
    folder = root / f"global_step_{step}/actor/model/huggingface"
    sizes, shards = model_files(folder)
    dest = "" if step == latest else f"checkpoints/step-{step}/"
    expected_sizes.update({dest + name: size for name, size in sizes.items()})
    plan.append((step, folder, dest, sizes))
    print(f"step {step}：{shards} 个权重分片，{len(sizes)} 个推理文件 → {dest or '仓库根目录'}")
print(f"共 {len(steps)} 个 checkpoint，模型文件合计 {sum(expected_sizes.values()) / 1e9:.2f} GB")
pack_wandb(latest)
expected_sizes[archive_path] = archive.stat().st_size
if args.prepare_only:
    sys.exit(0)

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import RepoFile

api = HfApi(token=True)
repo = args.repo


def remote_files():
    return {f.path: f for f in api.list_repo_tree(repo, repo_type="model", recursive=True)
            if isinstance(f, RepoFile)}


if args.resume:
    files = remote_files()
    if archive_path in files:
        remote = files[archive_path]
        data = archive.read_bytes()
        if remote.lfs:
            matches = hashlib.sha256(data).hexdigest() == remote.lfs.sha256
        else:
            matches = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == remote.blob_id
        if not matches:
            raise SystemExit(f"{repo} 中的 W&B 归档与本地不一致，请检查仓库名")
    elif set(files) - {".gitattributes"}:
        raise SystemExit(f"{repo} 已有其他内容，未找到本次训练的 W&B 归档，已停止续传")
else:
    try:
        api.create_repo(repo, repo_type="model", private=True, exist_ok=False)
    except HfHubHTTPError as exc:
        if exc.response.status_code == 409:
            raise SystemExit(f"{repo} 已存在。请换一个新名字；继续此前的上传请使用 --resume") from exc
        raise

print(f"上传 W&B → {repo}/{archive_path}")
subprocess.run([hf, "upload", repo, str(archive), archive_path, "--private", "--format", "human",
                "--commit-message", "Archive agentic medicine W&B runs and merged training history"], check=True)
for step, folder, dest, sizes in plan:
    print(f"\n上传 step {step} → {repo}/{dest or '.'}")
    include = [arg for name in sizes for arg in ("--include", name)]
    subprocess.run([hf, "upload", repo, str(folder), dest.rstrip("/") or ".", *include, "--private",
                    "--format", "human", "--commit-message", f"Upload step {step} weights and tokenizer"],
                   check=True)

remote = remote_files()
missing = [name for name, size in expected_sizes.items()
           if name not in remote or remote[name].size != size]
if missing:
    raise SystemExit("远端文件缺失或大小不符：\n" + "\n".join(missing))
print(f"已核对 {len(expected_sizes)} 个远端文件的路径和大小：https://huggingface.co/{repo}")
PY
