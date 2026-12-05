#!/usr/bin/env python3
"""Create tiny randomly-initialized synthetic model & subset parquet for RL smoke testing.

No real pretrained weights are read or downloaded. Everything is generated
locally under rl/debug/ so VERL + Megatron (TP=4) + vLLM (TP=4) + RaR reward
hooks can be verified end-to-end on the 4x H200 GPU worker.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM


RL_DIR = Path(__file__).resolve().parent.parent
DEBUG_DIR = RL_DIR / "debug"


def build_tiny_tokenizer(out_dir: Path, sample_texts: list[str], vocab_size: int = 4096) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    special_tokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(sample_texts, trainer=trainer)

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token=None,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token=None,
        clean_up_tokenization_spaces=False,
    )
    fast_tok.chat_template = (
        "{% for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    fast_tok.save_pretrained(str(out_dir))
    return fast_tok


def build_tiny_qwen3(out_dir: Path, sample_texts: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab_size = 4096
    build_tiny_tokenizer(out_dir, sample_texts, vocab_size=vocab_size)

    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        max_position_embeddings=16384,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        eos_token_id=2,
        pad_token_id=0,
        torch_dtype="bfloat16",
    )
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    # Ensure generation_config doesn't force sampling blocks incompatible with greedy/vllm
    gen_cfg = {
        "eos_token_id": [2, 0],
        "pad_token_id": 0,
        "transformers_version": "5.9.0",
    }
    (out_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2), encoding="utf-8")
    print(f"Saved tiny synthetic Qwen3 model + tokenizer to {out_dir}")


def build_smoke_parquets() -> list[str]:
    """Select 32 real rows per domain that exist in both baseline & agentic rubric files."""
    baseline_qs: dict[str, set[str]] = {"rar_medicine": set(), "rar_science": set()}
    agentic_qs: dict[str, set[str]] = {"rar_medicine": set(), "rar_science": set()}

    for p in (RL_DIR / "data" / "rubrics").glob("*_baseline_*.jsonl"):
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    baseline_qs.setdefault(rec["domain"], set()).add(rec["question"])

    agentic_files = sorted((RL_DIR / "data" / "rubrics").glob("rar_*_agentic-tools-contrast4_zw_cz.jsonl"))
    if not agentic_files:
        agentic_files = sorted((RL_DIR / "data" / "rubrics").glob("rar_*_agentic-tools_glm53.jsonl"))
    for p in agentic_files:
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    agentic_qs.setdefault(rec["domain"], set()).add(rec["question"])

    sample_texts: list[str] = []
    smoke_data_dir = DEBUG_DIR / "data"
    for dirname, domain in (("RaR-Medicine", "rar_medicine"), ("RaR-Science", "rar_science")):
        common_qs = baseline_qs[domain] & agentic_qs[domain]
        src_train = RL_DIR / "data" / "verl-newnew" / dirname / "train.parquet"
        table = pq.read_table(src_train)
        rows = table.to_pylist()
        for r in rows[:500]:
            q = r["extra_info"]["question"]
            sample_texts.append(q)
        matched_indices = [
            i for i, r in enumerate(rows)
            if r["extra_info"]["question"] in common_qs and len(r["extra_info"]["question"]) < 1500
        ][:32]
        subset = table.take(matched_indices)
        dst_dir = smoke_data_dir / dirname
        dst_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(subset, dst_dir / "train.parquet")
        pq.write_table(subset.slice(0, 8), dst_dir / "val.parquet")
        print(f"Wrote {len(matched_indices)} matched rows to {dst_dir}")
    return sample_texts


def main() -> None:
    sample_texts = build_smoke_parquets()
    build_tiny_qwen3(DEBUG_DIR / "tiny_qwen3_tp4", sample_texts)


if __name__ == "__main__":
    main()
