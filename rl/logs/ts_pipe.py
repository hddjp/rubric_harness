#!/usr/bin/env python3
"""Stream stdin to a log file, prefixing every line with an Asia/Shanghai timestamp.

Resilient against transient filesystem write errors (e.g., EDQUOT/ENOSPC) so stdin
is always drained and upstream processes never suffer BrokenPipeError.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

TZ_CST = timezone(timedelta(hours=8))


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: ts_pipe.py <log_file>")
    log_path = sys.argv[1]
    out = None
    try:
        out = open(log_path, "a", encoding="utf-8", buffering=1)
    except OSError:
        out = None

    for raw_line in sys.stdin:
        cleaned = raw_line.rstrip("\r\n")
        if "\r" in cleaned:
            cleaned = cleaned.split("\r")[-1]
        ts = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[{ts}] {cleaned}\n"
        if out is None:
            try:
                out = open(log_path, "a", encoding="utf-8", buffering=1)
            except OSError:
                continue
        try:
            out.write(formatted)
        except OSError:
            try:
                out.close()
            except OSError:
                pass
            out = None


if __name__ == "__main__":
    main()
