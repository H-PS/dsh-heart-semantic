"""Read dialogue JSON or JSONL and emit one S90 result per dialogue."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from .api import analyze_dialogue


def _decode(row, position, mode):
    turns = row.get("turns") if isinstance(row, dict) else row
    result = analyze_dialogue(turns, {"mode": mode})
    if "input" in result["diagnostics"]["errors"]:
        raise ValueError(f"invalid turns at {position}")
    return result


def _convert(source, target, jsonl, mode):
    if jsonl:
        count = 0
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"invalid JSON on line {number}") from None
            json.dump(_decode(row, f"line {number}", mode), target, ensure_ascii=False, allow_nan=False)
            target.write("\n")
            count += 1
        if not count:
            raise ValueError("empty JSONL input")
    else:
        payload = json.load(source)
        if (isinstance(payload, list) and payload and
                (isinstance(payload[0], list) or
                 isinstance(payload[0], dict) and "turns" in payload[0])):
            output = [_decode(row, f"item {i}", mode) for i, row in enumerate(payload, 1)]
        else:
            output = _decode(payload, "root", mode)
        json.dump(output, target, ensure_ascii=False, allow_nan=False)
        target.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="UTF-8 JSON/JSONL file or - for standard input")
    parser.add_argument("--jsonl", action="store_true", help="force line-delimited input and output")
    parser.add_argument("--out", type=Path, help="output file (default stdout)")
    parser.add_argument("--mode", choices=("baseline", "candidate", "joint", "shadow"),
                        default="baseline", help="execution route (default: baseline)")
    args = parser.parse_args(argv)
    source_path = None if args.input == "-" else Path(args.input)
    target = args.out
    temporary = None
    try:
        if target and source_path and target.exists() and target.samefile(source_path):
            raise ValueError("input and output must be distinct")
        source = source_path.open(encoding="utf-8-sig") if source_path else sys.stdin
        try:
            jsonl = args.jsonl or args.input.lower().endswith(".jsonl")
            if not target:
                _convert(source, sys.stdout, jsonl, args.mode)
            else:
                with tempfile.NamedTemporaryFile("w", dir=target.parent, delete=False,
                                                 encoding="utf-8") as stream:
                    temporary = Path(stream.name)
                    _convert(source, stream, jsonl, args.mode)
                os.replace(temporary, target)
        finally:
            if source_path:
                source.close()
    except (UnicodeError, OSError) as exc:
        parser.error(type(exc).__name__)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
