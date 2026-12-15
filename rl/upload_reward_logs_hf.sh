#!/usr/bin/env bash
set -euo pipefail

rl_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
env_bin="${SSTTYY_BIN:-/mnt/shared-storage-gpfs2/ai4scifm-gpfs02/zhangfeiran/miniconda3/envs/ssttyy/bin}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
unset HF_HUB_OFFLINE HF_HUB_DISABLE_PROGRESS_BARS
exec "$env_bin/python" -B -u - "$rl_dir" "$env_bin/hf" "$@" <<'PY'
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

TZ_CST = timezone(timedelta(hours=8))
DEFAULT_REPO = "moonSea/qwen3-4b-rar-reward-logs"

rl = Path(sys.argv[1])
hf = sys.argv[2]
parser = argparse.ArgumentParser(
    prog="bash upload_reward_logs_hf.sh",
    description=(
        f"将三个 reward_log.jsonl（文件名自动附带最后修改时间）及全部 *_error.txt "
        f"上传到私有 Hugging Face 仓库（默认 {DEFAULT_REPO}，无需手输参数，支持断线重跑自动续传）。"
    ),
)
parser.add_argument(
    "repo",
    nargs="?",
    default=DEFAULT_REPO,
    help=f"目标私有仓库名（默认已配好：{DEFAULT_REPO}）",
)
parser.add_argument(
    "--repo-type",
    choices=("model", "dataset"),
    default="model",
    help="HF 仓库类型（默认 model，与现有 moonSea/qwen3-4b-rar-* 仓库一致）",
)
parser.add_argument(
    "--rename-local",
    action="store_true",
    help="同时在本地 rl/outputs/ 内把三个 jsonl 原地改名为带时间戳文件名（默认硬链接暂存，保留本地原文件名）",
)
parser.add_argument(
    "--timestamp-errors",
    action="store_true",
    help="是否也给 *_error.txt 文件名加上最后修改时间戳",
)
parser.add_argument(
    "--prepare-only",
    action="store_true",
    help="仅在本地检查文件并预览目标仓库与文件名清单，不联网上传",
)
args = parser.parse_args(sys.argv[3:])

if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo or "", re.ASCII):
    parser.error(f"无效的 HF 仓库名：{args.repo}")

output_dir = rl / "outputs"
if not output_dir.is_dir():
    raise SystemExit(f"未找到输出目录：{output_dir}")

JSONL_BASENAMES = (
    "agentic_reward_log.jsonl",
    "agentic_science_reward_log.jsonl",
    "verl_rar_reward_log.jsonl",
)
TS_SUFFIX_RE = re.compile(r"_\d{8}_\d{6}$")


def format_mtime(path: Path) -> str:
    dt = datetime.fromtimestamp(path.stat().st_mtime, tz=TZ_CST)
    return dt.strftime("%Y%m%d_%H%M%S")


def with_mtime_name(path: Path) -> str:
    if TS_SUFFIX_RE.search(path.stem):
        return path.name
    return f"{path.stem}_{format_mtime(path)}{path.suffix}"


def resolve_jsonl_file(basename: str) -> Path:
    direct = output_dir / basename
    if direct.is_file():
        return direct
    stem = Path(basename).stem
    suffix = Path(basename).suffix
    candidates = sorted(
        p for p in output_dir.glob(f"{stem}_[0-9]*_[0-9]*{suffix}")
        if p.is_file() and re.fullmatch(rf"{re.escape(stem)}_\d{{8}}_\d{{6}}{re.escape(suffix)}", p.name)
    )
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise SystemExit(f"找到多个已带时间戳的同名文件，请确认：{[c.name for c in candidates]}")
    raise SystemExit(f"缺少可读的日志文件：{direct}")


# 1. 收集并校验 3 个核心 reward_log.jsonl
jsonl_plan: list[tuple[Path, str]] = []
for base in JSONL_BASENAMES:
    src = resolve_jsonl_file(base)
    if not os.access(src, os.R_OK) or src.stat().st_size == 0:
        raise SystemExit(f"文件不可读或为空：{src}")
    target_name = with_mtime_name(src)
    if args.rename_local and not args.prepare_only and src.name != target_name:
        dst = src.with_name(target_name)
        if dst.exists():
            raise SystemExit(f"本地重命名目标已存在，已停止：{dst}")
        src.rename(dst)
        src = dst
    jsonl_plan.append((src, target_name))

# 2. 收集并校验全部 *_error.txt
error_files = sorted(p for p in output_dir.glob("*_error.txt") if p.is_file())
if not error_files:
    raise SystemExit(f"在 {output_dir} 下未找到任何 *_error.txt 文件")

error_plan: list[tuple[Path, str]] = []
for err_src in error_files:
    if not os.access(err_src, os.R_OK):
        raise SystemExit(f"错误日志文件不可读：{err_src}")
    err_target = with_mtime_name(err_src) if args.timestamp_errors else err_src.name
    error_plan.append((err_src, err_target))

full_plan = jsonl_plan + error_plan
if len({remote_name for _, remote_name in full_plan}) != len(full_plan):
    raise SystemExit("目标上传文件名存在重名冲突，请检查文件清单")

repo = args.repo
repo_type = args.repo_type
repo_url = f"https://huggingface.co/datasets/{repo}" if repo_type == "dataset" else f"https://huggingface.co/{repo}"

print(f"目标私有仓库：{repo} (type={repo_type}, visibility=private)")
print("=== 待上传文件清单（时间戳采用北京时间 UTC+8 最后修改时间）===")
total_bytes = 0
for src, remote_name in full_plan:
    st = src.stat()
    total_bytes += st.st_size
    mtime_human = datetime.fromtimestamp(st.st_mtime, tz=TZ_CST).strftime("%Y-%m-%d %H:%M:%S +0800")
    size_str = (
        f"{st.st_size / (1024 ** 3):.2f} GiB ({st.st_size / 1e9:.2f} GB)"
        if st.st_size >= 1024 ** 2
        else f"{st.st_size / 1024:.1f} KiB"
    )
    print(f"  {src.name:40s} (mtime: {mtime_human}) -> {remote_name:50s} [{size_str}]")

print(f"共 {len(full_plan)} 个文件，合计 {total_bytes / (1024 ** 3):.2f} GiB ({total_bytes / 1e9:.2f} GB)")

if args.prepare_only:
    sys.exit(0)

# 3. 校验 HF 登录态并自动新建（或幂等续传）私有仓库
subprocess.run([hf, "auth", "whoami"], check=True)

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

api = HfApi(token=True)


def fetch_private_repo_files() -> dict:
    info = api.repo_info(repo_id=repo, repo_type=repo_type, files_metadata=True)
    if info.private is not True:
        raise SystemExit(f"安全校验失败：{repo} 不是私有仓库（private={info.private}），已终止上传！")
    return {f.rfilename: f for f in (info.siblings or [])}


def same_remote_file(local_path: Path, local_size: int, remote_meta) -> bool:
    if remote_meta.size != local_size:
        return False
    with local_path.open("rb") as f:
        if getattr(remote_meta, "lfs", None):
            return hashlib.file_digest(f, "sha256").hexdigest() == remote_meta.lfs.sha256
        blob = hashlib.sha1(f"blob {local_size}\0".encode())
        return hashlib.file_digest(f, lambda: blob).hexdigest() == remote_meta.blob_id


created_new = False
try:
    api.create_repo(repo_id=repo, repo_type=repo_type, private=True, exist_ok=False)
    created_new = True
    print(f"已新建私有仓库：{repo_url}")
except HfHubHTTPError as exc:
    if exc.response is not None and exc.response.status_code == 409:
        print(f"检测到私有仓库 {repo} 已存在，进入安全校验与断点续传模式...")
    else:
        raise

remote_files = fetch_private_repo_files()
if not created_new:
    allowed = {remote_name for _, remote_name in full_plan} | {".gitattributes", "README.md"}
    unexpected = sorted(set(remote_files) - allowed)
    if unexpected:
        raise SystemExit(f"{repo} 中已存在非本次任务的其它文件 {unexpected}，为防止误覆盖已停止上传")

# 4. 临时目录硬链接/快照暂存并逐文件上传
expected_sizes: dict[str, int] = {}
with tempfile.TemporaryDirectory(dir=output_dir, prefix=".reward-logs-upload-") as tmp:
    stage_dir = Path(tmp)
    staged_plan: list[tuple[Path, str]] = []
    for src, remote_name in full_plan:
        staged = stage_dir / remote_name
        if src.suffix == ".jsonl":
            try:
                os.link(src, staged)
            except OSError:
                staged = src
        else:
            shutil.copy2(src, staged)
        expected_sizes[remote_name] = staged.stat().st_size
        staged_plan.append((staged, remote_name))

    for staged, remote_name in staged_plan:
        size = expected_sizes[remote_name]
        if remote_name in remote_files:
            if same_remote_file(staged, size, remote_files[remote_name]):
                print(f"跳过已上传且摘要一致的文件：{remote_name}")
                continue
            raise SystemExit(f"远端已存在同名文件但内容不一致，已停止：{remote_name}")

        print(f"\n正在上传 {remote_name} → {repo}/{remote_name} ({repo_type}, private)")
        subprocess.run(
            [
                hf,
                "upload",
                repo,
                str(staged),
                remote_name,
                "--repo-type",
                repo_type,
                "--private",
                "--format",
                "human",
                "--commit-message",
                f"Upload {remote_name}",
            ],
            check=True,
        )

# 5. 最终核验远端私有属性与全部文件字节大小
final_remote = fetch_private_repo_files()
missing = [
    f"{name} (expected {sz}, got {final_remote[name].size if name in final_remote else 'MISSING'})"
    for name, sz in expected_sizes.items()
    if name not in final_remote or final_remote[name].size != sz
]
if missing:
    raise SystemExit("远端文件缺失或大小不符：\n" + "\n".join(missing))

print(f"\n全部 {len(expected_sizes)} 个文件已上传并核对无误（私有仓库）：{repo_url}")
PY
