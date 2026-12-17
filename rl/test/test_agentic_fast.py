"""GPU-free checks for the Agentic Science launcher and reward scheduling."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import unittest
from unittest.mock import patch

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL / "src"))
import agentic_reward


def preview(dataset="science", *overrides, **env):
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(("RAR_", "FAST_MODE", "CUDA_VISIBLE_DEVICES", "WANDB_"))}
    return subprocess.check_output(
        [RL / "run_agentic.sh", dataset, "--dry-run", *overrides],
        env={**clean, "PYTHON_BIN": sys.executable, **env}, text=True,
    )


def config(cmd):
    return dict(s.split("=", 1) for s in cmd if "=" in s)


class TestAgenticFast(unittest.TestCase):
    def test_science_defaults(self):
        plan = json.loads(preview())
        cfg = config(plan["train"])
        self.assertEqual(plan["train_env"]["RAR_AGENTIC_RUBRIC"], "glm53")
        self.assertEqual(cfg["trainer.project_name"], "agentic_origin")
        self.assertEqual(cfg["trainer.n_gpus_per_node"], "8")
        self.assertEqual(cfg["ray_kwargs.ray_init.num_cpus"], "64")
        self.assertEqual(cfg["reward.num_workers"], "16")
        self.assertEqual(cfg["actor_rollout_ref.rollout.max_num_seqs"], "128")
        self.assertEqual(cfg["actor_rollout_ref.rollout.gpu_memory_utilization"], "0.35")
        for key in ("actor.ppo", "ref.log_prob", "rollout.log_prob"):
            self.assertEqual(cfg[f"actor_rollout_ref.{key}_micro_batch_size_per_gpu"], "4")
        env = plan["train_env"]
        self.assertEqual(env["RAR_JUDGE_DEFER_SECONDS"], "18")
        self.assertEqual(env["RAR_JUDGE_MAX_CONCURRENT"], "32")
        self.assertEqual(env["RAR_JUDGE_BASE_URL"], "http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1")
        self.assertEqual(len(plan["judges"]), 2)
        for i, (judge, cmd) in enumerate(plan["judges"]):
            self.assertEqual(judge["CUDA_VISIBLE_DEVICES"], ("0,1,2,3", "4,5,6,7")[i])
            self.assertEqual(judge["RAR_JUDGE_PORT"], str(8000 + i))
            self.assertEqual(judge["RAR_JUDGE_GPU_MEMORY_UTILIZATION"], "0.38")
            self.assertEqual(judge["RAR_JUDGE_MAX_NUM_SEQS"], "96")
            self.assertEqual(json.loads(cmd[-1]), {"method": "mtp", "num_speculative_tokens": 2})
        monitor = plan["monitor"]
        self.assertEqual(monitor[monitor.index("--max-optim-to-keep") + 1], "1")
        self.assertEqual(monitor[monitor.index("--ckpt-dir") + 1], cfg["trainer.default_local_dir"])
        self.assertTrue(cfg["trainer.default_local_dir"].endswith("/rar_science_fast"))

    def test_contrast5_science_has_separate_outputs(self):
        plan = json.loads(preview(RAR_AGENTIC_RUBRIC="contrast5"))
        cfg, env = config(plan["train"]), plan["train_env"]
        self.assertEqual(env["RAR_AGENTIC_RUBRIC"], "contrast5")
        self.assertEqual(cfg["trainer.project_name"], "agentic_contrast5")
        self.assertEqual(cfg["trainer.default_local_dir"],
                         str(RL / "checkpoints/agentic_contrast5/rar_science_fast"))
        prefix = env["RAR_AGENTIC_LOG_PREFIX"]
        self.assertTrue(prefix.startswith("agentic_contrast5_science_fast_"))
        self.assertIn(str(RL / "logs" / prefix / "train.log"), plan["monitor"])
        self.assertIn(str(RL / "outputs" / f"{prefix}_reward_log.jsonl"), plan["monitor"])

    def test_original_profile_and_medicine(self):
        old = config(shlex.split(preview(FAST_MODE="0")))
        medicine = config(shlex.split(preview("medicine")))
        for cfg in (old, medicine):
            self.assertEqual(cfg["trainer.n_gpus_per_node"], "4")
            self.assertEqual(cfg["actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu"], "1")
            self.assertEqual(cfg["actor_rollout_ref.rollout.max_num_seqs"], "32")
        fast = config(json.loads(preview())["train"])
        for key in ("data.train_batch_size", "actor_rollout_ref.actor.ppo_mini_batch_size",
                    "actor_rollout_ref.rollout.n", "actor_rollout_ref.actor.optim.lr",
                    "+actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload",
                    "trainer.total_training_steps", "trainer.save_freq", "trainer.test_freq"):
            self.assertEqual(old[key], fast[key])

    def test_external_judges_and_overrides(self):
        plan = json.loads(preview("medicine", "trainer.total_training_steps=3", "trainer.default_local_dir=trial",
                                  FAST_MODE="1", RAR_JUDGE_BASE_URL="http://localhost:9200/v1",
                                  RAR_JUDGE_DEFER_SECONDS="0"))
        self.assertEqual(plan["judges"], [])
        self.assertEqual(plan["train_env"]["RAR_JUDGE_DEFER_SECONDS"], "0")
        monitor = plan["monitor"]
        self.assertEqual(monitor[monitor.index("--total-steps") + 1], "3")
        self.assertEqual(monitor[monitor.index("--ckpt-dir") + 1], str(RL / "trial"))

    def test_custom_gpu_order_and_no_mtp(self):
        plan = json.loads(preview(CUDA_VISIBLE_DEVICES="6,7,0,1,2,3,4,5",
                                  RAR_JUDGE_PORT="8200", RAR_JUDGE_MTP_TOKENS="0"))
        for i, (env, cmd) in enumerate(plan["judges"]):
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], ("6,7,0,1", "2,3,4,5")[i])
            self.assertEqual(env["RAR_JUDGE_PORT"], str(8200 + i))
            self.assertNotIn("--speculative-config", cmd)

    def test_defer_once_per_burst(self):
        with (patch.object(agentic_reward, "_DEFER_SECONDS", 18),
              patch.object(agentic_reward, "_last_arrival", float("-inf")),
              patch.object(agentic_reward, "_release_at", 0),
              patch.object(agentic_reward, "time") as clock):
            clock.monotonic.side_effect = [0, 4, 19, 68, 118]
            for _ in range(5):
                agentic_reward._wait_for_rollout()
            self.assertEqual([c.args[0] for c in clock.sleep.call_args_list], [18, 14, 18])


if __name__ == "__main__":
    unittest.main()
