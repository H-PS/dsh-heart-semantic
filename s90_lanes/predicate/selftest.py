"""Executable local acceptance checks for the predicate lane."""
from __future__ import annotations

import json

from .api import evaluate_dev, oracle_recall, threshold_scan
from .data import load_split


def run() -> dict:
    routes = evaluate_dev()
    oracle = oracle_recall()
    scan = threshold_scan(route="ensemble", thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8))
    if routes["ensemble"]["recall"] < 0.90:
        raise AssertionError(f"ensemble recall below target: {routes['ensemble']}")
    if oracle["ensemble"]["oracle_recall"] < 0.95:
        raise AssertionError(f"oracle pool recall below target: {oracle['ensemble']}")
    return {
        "dataset": {
            "train_scenarios": len(load_split("train")),
            "dev_scenarios": len(load_split("dev")),
        },
        "routes": routes,
        "oracle": oracle,
        "threshold_scan_ensemble": scan,
    }


def main() -> None:
    print(json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
