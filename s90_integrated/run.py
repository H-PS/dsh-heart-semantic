#!/usr/bin/env python3
"""Run one selected semantic route over JSONL dialogue input."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .decoder import RouteUnavailable, decode_dialogue


def _read_rows(path: Path | None):
    stream = path.open(encoding="utf-8") if path else sys.stdin
    try:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"input line {line_no} is blank")
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"input line {line_no} invalid JSON: {exc.msg}") from exc
    finally:
        if path:
            stream.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--route", choices=("s88", "local_s89", "external_b", "s90-integrated", "s90-engine"),
                        default="s90-integrated")
    parser.add_argument("--enable-shadow", action="store_true",
                        help="run local S89 and S88 as diagnostics when using s90-integrated")
    parser.add_argument("--shadow-route", action="append", choices=("s88", "local_s89", "s90-engine"),
                        help="explicit shadow route, repeatable")
    args = parser.parse_args(argv)
    target = args.output.open("x", encoding="utf-8") if args.output else sys.stdout
    try:
        shadows = args.shadow_route or (["local_s89", "s88"] if args.enable_shadow else [])
        for line_no, row in _read_rows(args.input):
            if not isinstance(row, dict) or set(row) != {"turns"}:
                raise ValueError(f"input line {line_no} must contain only turns")
            result = decode_dialogue(row["turns"], route=args.route, shadow_routes=shadows)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True), file=target)
    except (ValueError, RouteUnavailable) as exc:
        print(f"s90-integrated error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        if args.output:
            target.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
