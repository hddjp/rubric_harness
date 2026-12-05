#!/usr/bin/env python3
"""Lightweight OpenAI-compatible mock judge server for RL smoke testing.

Parses the expected number of criteria from shipped_reward.py prompts and emits
deterministic, response-sensitive JSON verdicts so GRPO groups receive non-zero
advantage variance without requiring real Qwen3.8-27B weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


_COUNT_RE = re.compile(r"Return the JSON array with exactly\s+(\d+)\s+objects", re.IGNORECASE)
_CANDIDATE_RE = re.compile(r"<candidate_response>\s*(.*?)\s*</candidate_response>", re.DOTALL)


class MockJudgeHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/v1/models":
            payload = {
                "object": "list",
                "data": [{"id": "Qwen/Qwen3.8-27B", "object": "model"}],
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        req = json.loads(raw.decode("utf-8"))
        messages = req.get("messages") or []
        user_text = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_text = str(msg.get("content") or "")
                break

        m_cnt = _COUNT_RE.search(user_text)
        expected = int(m_cnt.group(1)) if m_cnt else 5
        m_cand = _CANDIDATE_RE.search(user_text)
        cand = m_cand.group(1) if m_cand else user_text

        verdicts = []
        for idx in range(1, expected + 1):
            digest = hashlib.sha256(f"{cand}::{idx}".encode("utf-8")).digest()
            is_true = (digest[0] % 2) == 0
            verdicts.append({
                "id": idx,
                "true": is_true,
                "checkable": True,
                "why": "smoke test deterministic verdict",
            })

        resp = {
            "id": "chatcmpl-smoke-judge",
            "object": "chat.completion",
            "model": req.get("model", "Qwen/Qwen3.8-27B"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(verdicts, ensure_ascii=False),
                    },
                    "finish_reason": "stop",
                }
            ],
        }
        out = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), MockJudgeHandler)
    print(f"Mock RaR judge listening on http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
