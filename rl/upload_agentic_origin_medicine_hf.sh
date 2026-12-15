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
    prog="bash upload_agentic_origin_medicine_hf.sh",
    description="新建公开的 Hugging Face 模型仓库，上传 agentic_origin/rar_medicine 全部 12 个 checkpoint 和 W&B 数据。",
)
parser.add_argument("repo", nargs="?", help="HF 用户名或组织/新公开仓库名")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--prepare-only", action="store_true", help="仅在本地校验全部权重并打包 W&B 归档")
mode.add_argument("--resume", action="store_true", help="继续上传到本次训练已创建的公开仓库")
args = parser.parse_args(sys.argv[3:])
if not args.prepare_only and not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo or "", re.ASCII):
    parser.error("请指定 HF 用户名或组织/仓库名，或使用 --prepare-only")

root = rl / "checkpoints/agentic_origin/rar_medicine"
output = rl / "outputs"
archive = output / "agentic-origin-medicine-wandb.tar.gz"
archive_path = f"wandb/{archive.name}"
runs = (
    ("offline-run-20261212_120736-ex6pqqel", "train_agentic_origin_medicine_20261212_194820.log", 1, 300),
)
final_step = runs[-1][3]


def model_files(folder):
    index = folder / "model.safetensors.index.json"
    weights = json.loads(index.read_bytes())["weight_map"]
    if not isinstance(weights, dict) or not weights or not all(
        isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", name)
        for name in weights.values()
    ):
        raise SystemExit(f"权重分片索引无效：{index}")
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
        if not file.is_file() or not os.access(file, os.R_OK) or not file.stat().st_size:
            raise SystemExit(f"缺少可读的非空模型文件：{file}")
        sizes[name] = file.stat().st_size
    return sizes, len(shards)


def merged_metrics():
    lines = []
    for _, logfile, first, last in runs:
        expected = first
        with (rl / "logs" / logfile).open("rb") as source:
            for line in source:
                match = re.search(rb"\btraining/global_step:(\d+)\b", line)
                if match and first <= (step := int(match[1])) <= last:
                    if step != expected:
                        raise SystemExit(f"{logfile}：期望 step {expected}，实际读到 {step}")
                    lines.append(line.rstrip(b"\r\n") + b"\n")
                    expected += 1
        if expected != last + 1:
            raise SystemExit(f"{logfile} 缺少 step {expected}–{last} 的指标")
    return b"".join(lines)


def pack_wandb():
    history = merged_metrics()
    # 固定归档元数据与文件顺序，续传时可按内容摘要识别同一份 W&B 数据。
    with tempfile.TemporaryDirectory(dir=output, prefix=".agentic-origin-medicine-") as tmp:
        packed = Path(tmp) / archive.name
        with packed.open("wb") as raw, gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6,
        ) as gz, tarfile.open(fileobj=gz, mode="w|", format=tarfile.GNU_FORMAT) as tar:
            for name, _, _, _ in runs:
                run = output / "wandb/wandb" / name
                record = run / f"run-{name.rsplit('-', 1)[1]}.wandb"
                if not record.is_file() or not record.stat().st_size:
                    raise SystemExit(f"缺少原始 W&B 记录：{record}")
                for path in sorted(run.rglob("*")):
                    if path.is_file():
                        resolved = path.resolve()
                        member = tarfile.TarInfo(f"runs/{name}/{path.relative_to(run)}")
                        member.size = resolved.stat().st_size
                        with resolved.open("rb") as f:
                            tar.addfile(member, f)
            member = tarfile.TarInfo(f"agentic-origin-medicine-steps-1-{final_step}.log")
            member.size = len(history)
            tar.addfile(member, io.BytesIO(history))
        packed.replace(archive)
    print(f"W&B 归档：{archive}（{len(runs)} 个原始 run，连续 1–{final_step} 步指标）")


steps = sorted(
    int(p.name.split("_")[-1])
    for p in root.iterdir()
    if p.is_dir() and re.fullmatch(r"global_step_\d+", p.name)
)
if not steps:
    raise SystemExit(f"未找到 checkpoint：{root}")
latest = int((root / "latest_checkpointed_iteration.txt").read_text().strip())
missing_steps = sorted(set(range(25, final_step + 1, 25)) - set(steps))
if missing_steps:
    raise SystemExit(f"缺少应保留的 checkpoint：{missing_steps}")
if latest != final_step or steps[-1] != final_step:
    raise SystemExit(f"训练终点应为 {final_step}，本地记录为 {latest}，最大 checkpoint 为 {steps[-1]}")

plan = []
expected_sizes = {}
for step in steps:
    folder = root / f"global_step_{step}/actor/model/huggingface"
    sizes, shards = model_files(folder)
    dest = "." if step == final_step else f"checkpoints/step-{step}"
    plan.append((step, folder, dest, sizes))
    expected_sizes.update({str(Path(dest, name)): size for name, size in sizes.items()})
    print(f"step {step}：{shards} 个权重分片，{len(sizes)} 个推理文件 → {dest}")
print(f"共 {len(plan)} 个 checkpoint，模型文件合计 {sum(expected_sizes.values()) / 1e9:.2f} GB")
pack_wandb()
expected_sizes[archive_path] = archive.stat().st_size
if args.prepare_only:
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
        remote = files[archive_path]
        data = archive.read_bytes()
        if remote.lfs:
            matches = hashlib.sha256(data).hexdigest() == remote.lfs.sha256
        else:
            matches = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == remote.blob_id
        if not matches:
            raise SystemExit(f"{repo} 的 W&B 归档与本地不一致，请检查仓库名")
    elif set(files) - {".gitattributes"}:
        raise SystemExit(f"{repo} 已有其他文件，但没有本次训练的 W&B 归档，请检查仓库名")

upload = [hf, "upload", repo, "--no-private", "--format", "human"]
print(f"上传 W&B → {repo}/{archive_path}")
subprocess.run(
    [
        *upload,
        str(archive),
        archive_path,
        "--commit-message",
        "Archive agentic_origin medicine W&B run and training metrics for steps 1-300",
    ],
    check=True,
)
for step, folder, dest, sizes in plan:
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
    raise SystemExit("远端文件缺失或大小不符：\n" + "\n".join(missing))
print(f"已核对公开仓库中 {len(expected_sizes)} 个文件的路径和大小：https://huggingface.co/{repo}")
PY
