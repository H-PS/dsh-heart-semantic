"""Negative controls for the scope of a lost-receipt key. Fixture and consent stay fixed."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from . import runtime
from .benchmark_replan import measure


def names(plan, fields):
    return tuple(runtime._digest([item.provider, item.capability.name]) for item in plan.steps)


def direct(plan, fields):
    return tuple(runtime._digest([item.provider, item.capability.name, fields[item], {}])
                 for item in plan.steps)


def study(mode, repeats=50):
    """Run each mode in its own process when measuring latency or memory."""
    if mode == "dag":
        result = measure(repeats)
    else:
        control = {"names": names, "direct": direct}[mode]
        with patch.object(runtime, "_step_digests", control):
            result = measure(repeats)
    result["mode"] = mode
    result["ablation_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["names", "direct", "dag"])
    print(json.dumps(study(parser.parse_args().mode), sort_keys=True, indent=2))
