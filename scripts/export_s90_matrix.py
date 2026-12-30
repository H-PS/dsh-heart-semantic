"""Export the repository's reviewed capability matrix for local, read-only views."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1] / "reports/s90-final"
HEADER = "|编号与能力|状态|入口及实测依据|缺口或阻断条件|用例与回滚|核验提交|"
FIELDS = ("module", "status", "evidence", "gap", "rollback", "review_commit")
STATES = {"PARTIAL", "SIM_ONLY", "NOT_RUN", "BLOCKED", "FAIL", "PASS"}


def export(raw: bytes) -> dict:
    """Keep the Markdown evidence as text. Never derive a runtime grant from status."""
    lines = raw.decode("utf-8").splitlines()
    if lines.count(HEADER) != 1:
        raise ValueError("ambiguous or missing matrix")
    start = lines.index(HEADER) + 1
    if lines[start:start+1] != ["|" + "---|" * len(FIELDS)]:
        raise ValueError("unexpected matrix columns")
    modules = []
    for line in lines[start+1:]:
        if not line.startswith("|"):
            break
        fields = [item.strip() for item in line[1:-1].split("|")]
        if not line.endswith("|") or len(fields) != len(FIELDS) or not all(fields):
            raise ValueError("incomplete capability")
        row = dict(zip(FIELDS, fields, strict=True))
        number, _, name = row["module"].partition(" ")
        if (number != f"{len(modules)+1:02d}" or not name.strip()
                or row["status"] not in STATES
                or not re.fullmatch(r"[0-9a-f]{7,40}", row["review_commit"])):
            raise ValueError("invalid capability, status or revision")
        modules.append(dict(row, id=number, module=name.strip()))
    if len(modules) != 36:
        raise ValueError("matrix must have 36 rows")
    return dict(schema="heart.capability.matrix.v1", markdown_sha256=sha256(raw).hexdigest(),
                counts=dict(Counter(row["status"] for row in modules)), modules=modules)


def render(raw: bytes) -> bytes:
    return (json.dumps(export(raw), ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def publish_json(output, data, *, create_only=False):
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        staged.write_bytes(data)
        if staged.read_bytes() != data or not isinstance(json.loads(data), dict):
            raise ValueError("incomplete JSON document")
        if create_only:
            output.hardlink_to(staged)
        else:
            staged.replace(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="reject stale output without writing")
    args = parser.parse_args(argv)
    output = ROOT / "matrix-36.json"
    data = render((ROOT / "MATRIX-36.md").read_bytes())
    if args.check:
        if not output.is_file() or output.read_bytes() != data:
            parser.error("stale or absent matrix-36.json")
    else:
        publish_json(output, data)
    print(json.loads(data)["counts"])


if __name__ == "__main__":
    main()
