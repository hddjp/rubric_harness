#!/usr/bin/env python3
"""Stream stdin to a log file, prefixing every line with an Asia/Shanghai timestamp."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

TZ_CST = timezone(timedelta(hours=8))


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: ts_pipe.py <log_file>")
    log_path = sys.argv[1]
    with open(log_path, "a", encoding="utf-8", buffering=1) as out:
        for raw_line in sys.stdin:
            # Keep final carriage-return segment if tqdm overwrote lines
            cleaned = raw_line.rstrip("\r\n")
            if "\r" in cleaned:
                cleaned = cleaned.split("\r")[-1]
            ts = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S")
            out.write(f"[{ts}] {cleaned}\n")


if __name__ == "__main__":
    main()
