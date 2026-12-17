"""Run the co-located Agentic experiment. Called by run_agentic.sh."""
from __future__ import annotations

import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

RL = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3.8-27B"


def local_judges(devices: str):
    gpus = [device.strip() for device in devices.split(",")]
    if len(gpus) != 8 or len(set(gpus)) != 8 or not all(gpus):
        raise SystemExit("Local Judges need 8 visible GPUs. Check CUDA_VISIBLE_DEVICES or use FAST_MODE=0.")
    port = int(os.environ.get("RAR_JUDGE_PORT", "8000"))
    tokens = int(os.environ.get("RAR_JUDGE_MTP_TOKENS", "2"))
    if tokens < 0:
        raise SystemExit("RAR_JUDGE_MTP_TOKENS must be non-negative")
    for i in range(2):
        env = {
            "CUDA_VISIBLE_DEVICES": ",".join(gpus[4 * i : 4 * (i + 1)]),
            "RAR_JUDGE_HOST": "127.0.0.1",
            "RAR_JUDGE_PORT": str(port + i),
            "RAR_JUDGE_TP": "4",
            "RAR_JUDGE_GPU_MEMORY_UTILIZATION": os.environ.get("RAR_JUDGE_GPU_MEMORY_UTILIZATION", "0.38"),
            "RAR_JUDGE_MAX_NUM_SEQS": os.environ.get("RAR_JUDGE_MAX_NUM_SEQS", "96"),
        }
        for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE"):
            env[key] = f"{os.environ[key]}_judge{i}"
        cmd = [str(RL / "serve_rar_judge.sh")]
        if tokens:
            cmd += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": tokens})]
        yield env, cmd


def wait_for_judges(urls, processes, logs):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 1200
    model = os.environ.get("RAR_JUDGE_MODEL", MODEL)
    for url in urls:
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in processes):
                raise SystemExit(f"Judge exited during startup. Check {logs}/judge*.log")
            try:
                with opener.open(f"{url}/models", timeout=5) as response:
                    if any(m["id"] == model for m in json.load(response)["data"]):
                        break
                    raise SystemExit(f"{url} does not serve {model}")
            except OSError:
                time.sleep(5)
        else:
            raise SystemExit(f"Timed out waiting for {url}. Check {logs}")


def stop_child(process):
    # Only signal process groups created here via start_new_session.
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        except ProcessLookupError:
            pass


def check_resume(ckpt, cfg):
    tracker = ckpt / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        return
    step = int(tracker.read_text().strip())
    latest = ckpt / f"global_step_{step}"
    if (
        step >= int(cfg["trainer.total_training_steps"])
        or cfg["trainer.resume_mode"] != "auto"
        or not (latest / "data.pt").is_file()
        or not (latest / "actor/ckpt_contents.json").is_file()
        or not (latest / "actor/optimizer/dist_ckpt").is_dir()
    ):
        raise SystemExit(f"Existing run at {ckpt} cannot auto-resume. Set trainer.default_local_dir to a new directory.")


def main(dataset, dry_run, train):
    # The last CLI override wins, including overrides used by the retention monitor.
    cfg = dict(a.lstrip("+").split("=", 1) for a in train if "=" in a)
    default_dir = RL / "checkpoints" / cfg["trainer.project_name"] / (cfg["trainer.experiment_name"] + "_fast")
    ckpt = Path(cfg.get("trainer.default_local_dir", default_dir)).resolve()
    if "trainer.default_local_dir" not in cfg:
        train.append(f"trainer.default_local_dir={ckpt}")
    info_flags = {"--cfg", "-c", "--help", "-h", "--hydra-help", "--info", "--version"}
    if not dry_run and any(arg.partition("=")[0] in info_flags for arg in train):
        os.execvp(train[0], train)

    tag = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    project = cfg["trainer.project_name"]
    if not project or "/" in project:
        raise SystemExit("trainer.project_name must be a nonempty name without slashes")
    name = f"{project}_{dataset}_fast_{tag}"
    logs = RL / "logs" / name
    prefix = os.environ.get("RAR_AGENTIC_LOG_PREFIX") or name
    external = os.environ.get("RAR_JUDGE_BASE_URL", "").strip()
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    judges = [] if external else list(local_judges(devices))
    urls = [url.strip().rstrip("/") for url in external.split(",") if url.strip()]
    if judges:
        urls = [f"http://127.0.0.1:{env['RAR_JUDGE_PORT']}/v1" for env, _ in judges]
    if not urls:
        raise SystemExit("Empty RAR_JUDGE_BASE_URL")
    train_env = {
        "CUDA_VISIBLE_DEVICES": devices,
        "RAR_AGENTIC_RUBRIC": os.environ.get("RAR_AGENTIC_RUBRIC", "glm53"),
        "RAR_AGENTIC_LOG_PREFIX": prefix,
        "RAR_JUDGE_BASE_URL": ",".join(urls),
        "RAR_JUDGE_MAX_CONCURRENT": os.environ["RAR_JUDGE_MAX_CONCURRENT"],
        "RAR_JUDGE_DEFER_SECONDS": os.environ["RAR_JUDGE_DEFER_SECONDS"],
        "WANDB_MODE": os.environ["WANDB_MODE"],
        "WANDB_RUN_ID": os.environ.get("WANDB_RUN_ID") or secrets.token_hex(4),
    }
    monitor = [
        sys.executable, "-B", str(RL / "logs/check_progress.py"),
        "--train-log", str(logs / "train.log"), "--out-prefix", str(logs / "progress"),
        "--ckpt-dir", str(ckpt), "--reward-log", str(RL / "outputs" / f"{prefix}_reward_log.jsonl"),
        "--max-ckpt-to-keep", cfg["trainer.max_actor_ckpt_to_keep"], "--max-optim-to-keep", "1",
        "--total-steps", cfg["trainer.total_training_steps"], "--eval-freq", cfg["trainer.test_freq"],
        "--rollouts-per-step", str(int(cfg["data.train_batch_size"]) * int(cfg["actor_rollout_ref.rollout.n"])),
        "--watch-interval", "15",
    ]
    if dry_run:
        print(json.dumps(dict(judges=judges, train_env=train_env, train=train, monitor=monitor), indent=2))
        return 0

    check_resume(ckpt, cfg)
    return run(logs, ckpt, judges, urls, train_env, train, monitor)


def run(logs, ckpt, judges, urls, train_env, train, monitor):
    for env, _ in judges:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((env["RAR_JUDGE_HOST"], int(env["RAR_JUDGE_PORT"])))

    logs.mkdir(parents=True)
    print(f"Launcher PID {os.getpid()}\nLogs {logs}\nCheckpoints {ckpt}\n"
          f"Judge {','.join(urls)}\nW&B {train_env['WANDB_RUN_ID']}", flush=True)
    children = []

    def start(cmd, output, env=None, **kwargs):
        proc = subprocess.Popen(cmd, env=os.environ | (env or {}), start_new_session=True,
                                stdout=output, stderr=subprocess.STDOUT, **kwargs)
        children.append(proc)
        return proc

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signal.signal(signal.SIGHUP, terminate)
    try:
        for i, (env, cmd) in enumerate(judges):
            with (logs / f"judge{i}.log").open("wb") as out:
                start(cmd, out, env)
        servers = children.copy()
        wait_for_judges(urls, servers, logs)
        print(f"Judges ready. Follow training with tail -f {logs}/train.log", flush=True)
        logger = start([sys.executable, str(RL / "logs/ts_pipe.py"), str(logs / "train.log")],
                       subprocess.DEVNULL, stdin=subprocess.PIPE)
        trainer = start(train, logger.stdin, train_env)
        logger.stdin.close()
        with (logs / "monitor.log").open("wb") as out:
            watcher = start(monitor + ["--watch-pid", str(trainer.pid)], out)
        while trainer.poll() is None:
            if any(p.poll() is not None for p in [*servers, watcher, logger]):
                if trainer.poll() is None:
                    raise SystemExit(f"Judge, monitor or log writer exited early. Check {logs}")
                break
            time.sleep(2)
        logger.wait(timeout=30)
        watcher.wait(timeout=60)
        return trainer.returncode or logger.returncode or watcher.returncode
    finally:
        for child in reversed(children):
            stop_child(child)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2] == "1", sys.argv[3:]))
