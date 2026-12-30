"""Run a public predictor on a verified split and emit JSON and Markdown."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

from .api import score_all
from .dataset import DATA, read_rows, split_name, stats

REPORTS = DATA.parent / "reports"
DECODER = "s90_integrated.decoder:decode_dialogue"
MODEL_B = DATA.parents[2] / "baselines" / "s89_b" / "models" / "B.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_destination(path):
    if path.resolve().is_relative_to(DATA.resolve()):
        raise ValueError("refusing to overwrite evaluation data")


def protocol(split, rows):
    return dict(split=split, split_sha256=digest(DATA / split / "rows.jsonl"), counts=stats(rows),
                scorer_sha256=digest(DATA.parent / "api.py"), python=platform.python_version(),
                platform=platform.system(), processor=platform.machine())


def infer(rows, predictor, route=None):
    request = dict(dialogues=[row["turns"] for row in rows], predictor=predictor, route=route)
    process = subprocess.run([sys.executable, "-B", "-m", "s90_lanes.eval.worker"],
                             input=json.dumps(request, ensure_ascii=False), encoding="utf-8", capture_output=True)
    if process.returncode:
        errors = process.stderr.splitlines()
        kind = errors[-1].partition(":")[0] if errors else "process failure"
        raise RuntimeError(f"predictor {predictor} failed ({kind}); no scores produced")
    return json.loads(process.stdout)


def evaluate(rows, label, predictor, *, route=None, models=(), predictions=None):
    arm = dict(arm=label, predictor=predictor, route=route or label, metrics={})
    response = infer(rows, predictor, route)
    if response["status"] == "NOT_RUN":
        return dict(arm, **response)
    results = response["outputs"]
    metrics = score_all(rows, results)
    metrics.update(response["performance"])
    if not models and (route in {"external_b", "s90-integrated"} or (not route and predictor == DECODER)):
        models = [MODEL_B]
    files = {path.resolve() for path in models}
    if not all(path.is_file() for path in files):
        raise ValueError("model-file must be a regular file")
    metrics["model_bytes"] = sum(path.stat().st_size for path in files) if files else None
    if predictions:
        check_destination(predictions)
        predictions.parent.mkdir(parents=True, exist_ok=True)
        with predictions.open("w", encoding="utf-8") as stream:
            for row, result in zip(rows, results, strict=True):
                record = dict(id=row["id"], result=result)
                print(json.dumps(record, ensure_ascii=False, separators=(",", ":")), file=stream)
        arm["predictions_sha256"] = digest(predictions)
    return dict(arm, status="RUN", metrics=metrics)


def markdown(report):
    meta = report["protocol"]
    lines = [f"# S90 — {meta['split']}", "", f"数据 SHA-256: `{meta['split_sha256']}`",
             f"评分 SHA-256: `{meta['scorer_sha256']}`", "",
             f"{meta['counts']['samples']} 场 / {meta['counts']['turns']} 轮。— 表示未提供或不可测。", ""]
    for arm in report["arms"]:
        lines += [f"## {arm['arm']} · {arm['status']}", "", f"`{arm['predictor']}` · `{arm['route']}`", ""]
        if arm["status"] != "RUN":
            lines += [arm["reason"], ""]
            continue
        metrics = arm["metrics"]
        lines += ["| 指标 | 值 |", "| --- | ---: |"]
        for field, value in metrics.items():
            if not isinstance(value, dict):
                lines.append(f"| {field} | {value if value is not None else '—'} |")
        lines += ["", "| 角色 | P | R | F1 |", "| --- | ---: | ---: | ---: |"]
        for role, values in metrics["by_role"].items():
            lines.append(f"| {role} | {values['precision']} | {values['recall']} | {values['f1']} |")
        lines += ["", "| 领域 | 场景 | 谓词 R | 角色 F1 | 历史 R | 完整事件 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name, values in metrics["by_domain"].items():
            lines.append(f"| {name} | {values['samples']} | {values['predicate_recall']} | {values['role_f1']} "
                         f"| {values['historical_role_recall']} | {values['complete_event_accuracy']} |")
        lines += ["", f"漏角色：`{metrics['role_misses']}`", ""]
    return "\n".join(lines)


def publish(report, output):
    for suffix in (".json", ".md"):
        check_destination(output.with_suffix(suffix))
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    output.with_suffix(".json").write_text(text + "\n", encoding="utf-8")
    output.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(text)


def parser(compare=False):
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--split", type=split_name, default="dev")
    arguments.add_argument("--predictor", required=not compare)
    arguments.add_argument("--model-file", type=Path, action="append", default=[], help="repeat for each weight file")
    arguments.add_argument("--output", type=Path, help="report stem for .json and .md")
    if compare:
        arguments.add_argument("--predictions-dir", type=Path)
        arguments.add_argument("--research", action="store_true", help="include standalone D/E decoders")
    else:
        arguments.add_argument("--predictions", type=Path, help="write ID-keyed JSONL for independent replay")
    return arguments


def main():
    args = parser().parse_args()
    rows = read_rows(args.split)
    arm = evaluate(rows, args.predictor, args.predictor, models=args.model_file, predictions=args.predictions)
    publish(dict(protocol=protocol(args.split, rows), arms=[arm]), args.output or REPORTS / f"run-{args.split}")


if __name__ == "__main__":
    main()
