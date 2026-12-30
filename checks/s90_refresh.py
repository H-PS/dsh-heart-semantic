"""Schedule independent S08 groups while preserving the sealed serial runner."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

from checks import s90_suite as suite
from checks.s90_suite import (BLOCKED, FIXED, PROBES, ROOT, ROOTS, SEEDS, STEM, current,
                              declarations, inputs, inventory, publish, recorded_inputs,
                              render, require)
from scripts.audit_slots_continuity import split_runner


def exercise_groups(names, workers):
    """Only overlap independent subprocess groups. Keep seed and manifest order."""
    require(type(workers) is int and 1 <= workers <= 3, "invalid refresh worker count")
    names = tuple(names)
    if workers == 1:
        return {name: suite.exercise(name) for name in names}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(names, pool.map(suite.exercise, names), strict=True))


def refresh(workers=1):
    split_runner(Path(suite.__file__).read_bytes())
    git = lambda *args: subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()
    scope = (*ROOTS, "baselines/s89_b", "baselines/__init__.py", *sorted(FIXED))
    require(not git("status", "--short", "--", *scope),
            "commit implementation and inputs before recording passing revision")
    head = git("rev-parse", "HEAD")
    prior = STEM.with_suffix(".json")
    before = inputs()
    files = list(declarations())
    groups = exercise_groups(PROBES, workers)
    summary = inventory(groups, files)
    if prior.exists():
        old = json.loads(prior.read_bytes())["groups"]
        for key, group in old.items():
            require(group["runs"][0]["tests_ms"].keys() <= groups[key]["runs"][0]["tests_ms"].keys(),
                    "previously selected test dropped")
    hashes = recorded_inputs(groups)
    require(head == git("rev-parse", "HEAD") and inputs() == before and list(declarations()) == files
            and not git("status", "--short", "--", *scope),
            "inputs changed during replay")
    doc = dict(schema="s90.suite.v1", commit=head, inputs=hashes, groups=groups, **summary,
               pending_pins=list(BLOCKED), hash_seeds=list(SEEDS),
               scope="direct Python methods only, see v3/reviews/S08-regression-inventory.md")
    data = (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode()
    require(json.loads(data) == doc, "invalid serialization")
    publish(prior, data)
    publish(STEM.with_suffix(".txt"), render(doc))
    print(current()["counts"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    refresh(cli.parse_args().workers)
