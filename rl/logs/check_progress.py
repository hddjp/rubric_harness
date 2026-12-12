#!/usr/bin/env python3
"""Parse timestamped VERL training & RaR reward logs to report progress, ETA, and enforce two-tier checkpoint GC."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

TZ_CST = timezone(timedelta(hours=8))
RL_DIR = Path(__file__).resolve().parent.parent

_STEP_RE = re.compile(
    r"^\[(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\].*?step:(?P<step>\d+)\s+-\s+(?P<metrics>.*)$"
)
_KV_RE = re.compile(r"([A-Za-z0-9_./@-]+):(?:np\.float64\(|np\.int64\(|np\.int32\()?([-+0-9.eE]+)\)?")
_CKPT_DIR_RE = re.compile(r"^global_step_(\d+)$")


def _default_reward_log_for_ckpt_dir(ckpt_dir: Path) -> Path:
    proj = ckpt_dir.parent.name.lower()
    if "agentic" in proj:
        return RL_DIR / "outputs" / "agentic_reward_log.jsonl"
    if "baseline" in proj:
        return RL_DIR / "outputs" / "baseline_reward_log.jsonl"
    return RL_DIR / "outputs" / "verl_rar_reward_log.jsonl"


def enforce_ckpt_retention(
    ckpt_root: Path,
    max_keep: int = 12,
    max_optim_keep: int = 2,
    gc_log: Path | None = None,
) -> tuple[list[int], list[int]]:
    """Enforce two-tier checkpoint retention across single and resumed runs.

    1. Whole-checkpoint retention (`max_keep`):
       VERL's BaseCheckpointManager tracks `previous_saved_paths` only in process memory,
       so restarting/resuming resets its counter and leaves prior checkpoints behind.
       Any completed `global_step_<N>` older than the latest `max_keep` is removed in full.
    2. Optimizer-state retention (`max_optim_keep`):
       Each checkpoint carries ~7.6 GB HF weights (`actor/model/huggingface`) for evaluation
       plus ~45 GB Megatron optimizer shards (`actor/optimizer`) needed only for resume.
       Among retained checkpoints `<= latest_step`, only the latest `max_optim_keep` keep
       `actor/optimizer`; older checkpoints have `actor/optimizer` pruned while preserving
       `actor/model/huggingface` intact.

    Safety boundary: we only inspect checkpoints `<= latest_checkpointed_iteration.txt`
    after verifying `global_step_<latest_step>/actor/ckpt_contents.json` exists, so an
    in-progress checkpoint write is never touched.
    """
    if not ckpt_root.is_dir():
        return [], []
    tracker = ckpt_root / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        return [], []
    try:
        latest_step = int(tracker.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return [], []

    latest_manifest = ckpt_root / f"global_step_{latest_step}" / "actor" / "ckpt_contents.json"
    if not latest_manifest.is_file():
        return [], []

    def _append_gc_log(msg: str) -> None:
        if gc_log is None:
            return
        try:
            gc_log.parent.mkdir(parents=True, exist_ok=True)
            with gc_log.open("a", encoding="utf-8") as lf:
                lf.write(msg)
        except OSError:
            pass

    completed: list[tuple[int, Path]] = []
    for entry in ckpt_root.iterdir():
        if not entry.is_dir():
            continue
        m = _CKPT_DIR_RE.match(entry.name)
        if not m:
            continue
        step_num = int(m.group(1))
        if step_num > latest_step:
            continue
        # Remove leftover shell folders where VERL deleted actor/ but left data.pt
        if step_num < latest_step and not (entry / "actor").exists():
            shutil.rmtree(entry, ignore_errors=True)
            ts = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S +0800")
            _append_gc_log(f"[{ts}] Removed empty shell folder {entry} (missing actor/)\n")
            continue
        completed.append((step_num, entry))

    completed.sort(key=lambda item: item[0])

    # Tier 1: Prune whole checkpoints exceeding max_keep
    if max_keep > 0 and len(completed) > max_keep:
        to_prune = completed[:-max_keep]
        kept = completed[-max_keep:]
        ts = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S +0800")
        for step_num, path in to_prune:
            shutil.rmtree(path, ignore_errors=True)
            _append_gc_log(
                f"[{ts}] Pruned old checkpoint {path} "
                f"(max_keep={max_keep}, kept={[s for s, _ in kept]})\n"
            )
        completed = kept

    # Tier 2: Prune 45GB actor/optimizer from checkpoints older than max_optim_keep
    latest_dir = ckpt_root / f"global_step_{latest_step}"
    latest_resume_ready = (
        (latest_dir / "data.pt").is_file()
        and (latest_dir / "actor" / "optimizer" / "dist_ckpt").is_dir()
    )
    if max_optim_keep > 0 and len(completed) > max_optim_keep and latest_resume_ready:
        optim_prune_candidates = completed[:-max_optim_keep]
        optim_kept_steps = [s for s, _ in completed[-max_optim_keep:]]
        ts = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S +0800")
        for step_num, path in optim_prune_candidates:
            optim_dir = path / "actor" / "optimizer"
            if optim_dir.exists():
                shutil.rmtree(optim_dir, ignore_errors=True)
                _append_gc_log(
                    f"[{ts}] Pruned old optimizer {optim_dir} "
                    f"(kept HF model; max_optim_keep={max_optim_keep}, optim_kept={optim_kept_steps})\n"
                )

    retained_steps = [s for s, _ in completed]
    retained_optim_steps = [
        s for s, path in completed if (path / "actor" / "optimizer").is_dir()
    ]
    return retained_steps, retained_optim_steps


def _fmt_hms(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s"


def summarize(
    train_log: Path,
    ckpt_dir: Path,
    reward_log: Path,
    total_steps: int = 300,
    rollouts_per_step: int = 256,
    eval_freq: int = 25,
    prev_state: dict | None = None,
) -> dict:
    now = datetime.now(TZ_CST)
    start_ts: datetime | None = None
    resumed_from_step: int = 0
    steps: list[dict] = []

    ckpt_iter_file = ckpt_dir / "latest_checkpointed_iteration.txt"
    if ckpt_iter_file.exists():
        try:
            resumed_from_step = int(ckpt_iter_file.read_text(encoding="utf-8").strip())
        except ValueError:
            pass

    if train_log.exists():
        with train_log.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if start_ts is None and line.startswith("[20"):
                    try:
                        start_ts = datetime.strptime(line[1:20], "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ_CST)
                    except ValueError:
                        pass
                if "setting global step to " in line:
                    m_res = re.search(r"setting global step to (\d+)", line)
                    if m_res:
                        resumed_from_step = int(m_res.group(1))
                m = _STEP_RE.match(line)
                if m:
                    step_num = int(m.group("step"))
                    step_dt = datetime.strptime(m.group("ts"), "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ_CST)
                    kv = {k: float(v) for k, v in _KV_RE.findall(m.group("metrics"))}
                    steps.append({
                        "step": step_num,
                        "timestamp": m.group("ts"),
                        "dt": step_dt,
                        "step_time_s": kv.get("timing_s/step", 0.0),
                        "gen_time_s": kv.get("timing_s/gen", 0.0),
                        "update_actor_s": kv.get("timing_s/update_actor", 0.0),
                        "ref_s": kv.get("timing_s/ref", 0.0),
                        "testing_s": kv.get("timing_s/testing", 0.0),
                        "reward_mean": kv.get("critic/rewards/mean"),
                        "grad_norm": kv.get("actor/grad_norm"),
                        "val_reward": kv.get(
                            "val-core/rar_science/reward/mean@1",
                            kv.get("val-core/rar_medicine/reward/mean@1"),
                        ),
                        "tokens": kv.get("perf/total_num_tokens"),
                    })

    judged_total = 0
    if reward_log.exists():
        with reward_log.open("rb") as rf:
            judged_total = sum(1 for _ in rf)

    completed = steps[-1]["step"] if steps else resumed_from_step
    prev_state = prev_state or {}
    if prev_state.get("step_base_for_step") == completed and "step_base_judged" in prev_state:
        step_base_judged = int(prev_state["step_base_judged"])
    else:
        step_base_judged = judged_total
    in_step_judged = max(0, judged_total - step_base_judged)
    elapsed_s = (now - start_ts).total_seconds() if start_ts else 0.0

    if len(steps) >= 2:
        pure_step_times = [s["step_time_s"] - s["testing_s"] for s in steps[1:] if s["step_time_s"] > 0]
        avg_step_s = sum(pure_step_times) / len(pure_step_times) if pure_step_times else steps[-1]["step_time_s"]
    elif len(steps) == 1:
        pure = steps[0]["step_time_s"] - steps[0]["testing_s"]
        avg_step_s = pure if pure > 0 else steps[0]["step_time_s"]
    elif resumed_from_step > 0 and prev_state.get("fallback_avg_step_s"):
        avg_step_s = float(prev_state["fallback_avg_step_s"])
    else:
        avg_step_s = None

    remaining_steps = max(0, total_steps - completed)
    rem_evals = (remaining_steps // eval_freq) if eval_freq > 0 else 0
    eta_seconds = (remaining_steps * avg_step_s + rem_evals * (avg_step_s * 1.2)) if avg_step_s else None
    eta_time = (
        (now + timedelta(seconds=eta_seconds)).strftime("%Y-%m-%d %H:%M:%S +0800")
        if eta_seconds is not None
        else "estimating (waiting for next step)"
    )

    return {
        "run_name": f"{ckpt_dir.parent.name} / {ckpt_dir.name}",
        "updated_at": now.strftime("%Y-%m-%d %H:%M:%S +0800"),
        "started_at": start_ts.strftime("%Y-%m-%d %H:%M:%S +0800") if start_ts else None,
        "resumed_from_step": resumed_from_step,
        "session_elapsed": _fmt_hms(elapsed_s),
        "elapsed": _fmt_hms(elapsed_s),
        "completed_steps": completed,
        "total_steps": total_steps,
        "progress_pct": round(100.0 * completed / total_steps, 2) if total_steps > 0 else 0.0,
        "reward_log": str(reward_log),
        "total_judged_responses": judged_total,
        "step_base_for_step": completed,
        "step_base_judged": step_base_judged,
        "fallback_avg_step_s": round(avg_step_s, 2) if avg_step_s else prev_state.get("fallback_avg_step_s"),
        "current_step_judged": f"{in_step_judged}/{rollouts_per_step}",
        "avg_step_time_s": round(avg_step_s, 2) if avg_step_s else None,
        "estimated_total_runtime": _fmt_hms(elapsed_s + eta_seconds) if eta_seconds is not None else None,
        "estimated_remaining": _fmt_hms(eta_seconds) if eta_seconds is not None else None,
        "eta": eta_time,
        "recent_steps": [
            {k: v for k, v in s.items() if k != "dt"}
            for s in steps[-5:]
        ],
    }


def format_text(info: dict) -> str:
    resume_note = f" (resumed from step {info['resumed_from_step']})" if info.get("resumed_from_step") else ""
    ckpts = info.get("retained_checkpoints") or []
    optims = info.get("retained_optimizers") or []
    max_keep = info.get("max_ckpt_to_keep", 12)
    max_optim = info.get("max_optim_to_keep", 2)
    ckpt_str = f"{len(ckpts)} / {max_keep} {ckpts}" if ckpts else f"0 / {max_keep}"
    optim_str = f"{len(optims)} / {max_optim} {optims}" if max_optim > 0 else f"all ({len(optims)}) {optims}"
    run_label = info.get("run_name", "RL Run")
    lines = [
        "============================================================",
        f"  Run Progress: {run_label}{resume_note}",
        f"  Updated At  : {info['updated_at']}",
        f"  Session Start: {info['started_at']}",
        f"  Session Time: {info['elapsed']}",
        f"  Steps Done  : {info['completed_steps']} / {info['total_steps']} ({info['progress_pct']:.2f}%)",
        f"  In-Step Judged Rollouts: {info['current_step_judged']} (total judged: {info['total_judged_responses']})",
        f"  Retained HF Models     : {ckpt_str}",
        f"  Retained Optimizers    : {optim_str}",
        f"  Avg Step Time          : {info['avg_step_time_s']} s" if info["avg_step_time_s"] else "  Avg Step Time          : waiting for next step...",
        f"  Est. Remaining Time    : {info['estimated_remaining']}" if info["estimated_remaining"] else "  Est. Remaining Time    : waiting for next step...",
        f"  Estimated Finish (ETA) : {info['eta']}",
        "------------------------------------------------------------",
    ]
    if not info["recent_steps"]:
        lines.append(
            f"  [resuming] loading global_step_{info.get('resumed_from_step', 0)} "
            f"and running step {info.get('resumed_from_step', 0) + 1}..."
        )
    for s in info["recent_steps"]:
        val_str = f" | val={s['val_reward']:.4f}" if s["val_reward"] is not None else ""
        rew_val = s["reward_mean"] if s["reward_mean"] is not None else float("nan")
        gn_val = s["grad_norm"] if s["grad_norm"] is not None else float("nan")
        lines.append(
            f"  [{s['timestamp']}] step {s['step']:3d} | step_s={s['step_time_s']:.1f}s "
            f"(gen+judge={s['gen_time_s']:.1f}s, actor={s['update_actor_s']:.1f}s) | "
            f"reward={rew_val:.4f} | grad_norm={gn_val:.4f}{val_str}"
        )
    lines.append("============================================================")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-log", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, default=RL_DIR / "logs" / "shipped_science_progress")
    parser.add_argument("--ckpt-dir", type=Path, default=RL_DIR / "checkpoints" / "shipped_raw" / "rar_science")
    parser.add_argument("--reward-log", type=Path, default=None)
    parser.add_argument("--gc-log", type=Path, default=RL_DIR / "logs" / "ckpt_gc.log")
    parser.add_argument("--max-ckpt-to-keep", type=int, default=12)
    parser.add_argument("--max-optim-to-keep", type=int, default=2)
    parser.add_argument("--total-steps", type=int, default=300)
    parser.add_argument("--rollouts-per-step", type=int, default=256)
    parser.add_argument("--eval-freq", type=int, default=25)
    parser.add_argument("--watch-interval", type=int, default=0, help="If >0, loop every N seconds while training PID is alive")
    parser.add_argument("--watch-pid", type=int, default=0)
    parser.add_argument("--fallback-avg-step-s", type=float, default=354.08)
    args = parser.parse_args()

    reward_log = args.reward_log or _default_reward_log_for_ckpt_dir(args.ckpt_dir)
    json_path = args.out_prefix.with_suffix(".json")
    prev_state: dict = {"fallback_avg_step_s": args.fallback_avg_step_s}
    if json_path.exists():
        try:
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prev_state.update(loaded)
        except Exception:
            pass

    while True:
        retained_ckpts, retained_optims = enforce_ckpt_retention(
            args.ckpt_dir,
            max_keep=args.max_ckpt_to_keep,
            max_optim_keep=args.max_optim_to_keep,
            gc_log=args.gc_log,
        )
        info = summarize(
            args.train_log,
            ckpt_dir=args.ckpt_dir,
            reward_log=reward_log,
            total_steps=args.total_steps,
            rollouts_per_step=args.rollouts_per_step,
            eval_freq=args.eval_freq,
            prev_state=prev_state,
        )
        info["max_ckpt_to_keep"] = args.max_ckpt_to_keep
        info["max_optim_to_keep"] = args.max_optim_to_keep
        info["retained_checkpoints"] = retained_ckpts
        info["retained_optimizers"] = retained_optims
        prev_state = info
        txt = format_text(info)
        try:
            json_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_json = json_path.with_suffix(".json.tmp")
            tmp_txt = args.out_prefix.with_suffix(".txt.tmp")
            tmp_json.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp_json, json_path)
            tmp_txt.write_text(txt, encoding="utf-8")
            os.replace(tmp_txt, args.out_prefix.with_suffix(".txt"))
        except OSError as exc:
            if args.watch_interval <= 0:
                print(f"[WARN] progress file write failed: {exc}", flush=True)
        if args.watch_interval <= 0:
            print(txt, end="")
            break
        if args.watch_pid > 0:
            try:
                os.kill(args.watch_pid, 0)
            except OSError:
                break
        time.sleep(args.watch_interval)


if __name__ == "__main__":
    main()
