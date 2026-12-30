"""Trace the R44 SLOTS16 read set through R43's manifest to both pinned dev measurements."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from checks import s90_suite as suite
from scripts import audit_slots_pin16 as legacy
from scripts.export_s90_matrix import publish_json

RUNNER = "checks/s90_suite.py"
RUNNER_SHA = "b54994d265cc741d2b38932be51d4c38be71c32827b6f6d958108acdf39a227d"
ARCHIVE_SHA = "fdd6068dfc781cdde7c62f0ec3360e03fd3c650e99fe7d90a540f40cec16dd5c"
R41 = legacy.OUTPUT.with_name("S08-slots16-r41.json")
R41_SHA = "e92173f17c8c2f8468d8eb53b4e2a8315651e73be3c4db9ce08d7ebc2168ec4f"
R43 = legacy.OUTPUT.with_name("S08-slots16-r43-inputs.json")
R43_SHA = "b30022f7fe48b917aa4fe1c4a7eaab4c9892d829401c1475f2d404ceba1bdff9"
R43_RUNNER_SHA = "8197e76297a860b2995024a972a4be78547762a7148bcca1b1bba246eba25362"
CURRENT_RUNNER_SHA = "4de65d81eb84bc6abe4df6d20aa5ee4ddd13e7144cb4d6c5102955f4a8d8ce1d"
ADDED = ["deadline", "reviewed_voice", "catalog_immediate"]
NEW = ["self_history"]
OUTPUT = legacy.OUTPUT.with_name("S08-slots16-r44.json")


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def strip_probes(raw, additions):
    table, = (node.value for node in ast.parse(raw).body if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "PROBES" for t in node.targets))
    names = [key.value for key in table.keys[-len(additions):]]
    legacy.check(names == additions, "unexpected probe additions")
    lines = raw.splitlines(keepends=True)
    return b"".join(lines[:table.keys[-len(names)].lineno - 1] + lines[table.values[-1].end_lineno:])


def check_runner():
    """Verify both byte deltas without executing a substitute."""
    raw = (suite.ROOT / RUNNER).read_bytes()
    intermediate = strip_probes(raw, NEW)
    legacy.check(sha256(intermediate).hexdigest() == R43_RUNNER_SHA, "change outside the added probes")
    previous = strip_probes(intermediate, ADDED)
    legacy.check(sha256(previous).hexdigest() == RUNNER_SHA, "change outside the added probes")
    legacy.check(sha256(raw).hexdigest() == CURRENT_RUNNER_SHA, "unknown runner revision")


def reconcile(current, paths, hashes):
    raw = legacy.OUTPUT.read_bytes()
    legacy.check(sha256(raw).hexdigest() == ARCHIVE_SHA, "R38 evidence changed")
    old = json.loads(raw)
    intermediate = R41.read_bytes()
    legacy.check(sha256(intermediate).hexdigest() == R41_SHA, "R41 evidence changed")
    previous = json.loads(intermediate)
    extract = R43.read_bytes()
    legacy.check(sha256(extract).hexdigest() == R43_SHA, "R43 manifest extract changed")
    r43 = json.loads(extract)
    legacy.check(paths == sorted(hashes) and hashes.get(RUNNER) == CURRENT_RUNNER_SHA,
                 "unexpected read set or runner revision")
    check_runner()
    observed = suite.read_digest(paths, hashes)
    legacy.check(current["observed_sha256"] == observed, "observed current digest mismatch")
    r43_hashes = dict(hashes, **{RUNNER: R43_RUNNER_SHA})
    r43_observed = suite.read_digest(paths, r43_hashes)
    runs = r43["group"]["runs"]
    legacy.check(r43["inputs"] == r43_hashes and paths == r43["group"]["read_paths"]
                 and [r["seed"] for r in runs] == list(suite.SEEDS)
                 and all(r["read_sha256"] == r43_observed for r in runs), "R43 read set changed")
    # Separate diagnostic copy. The live manifest is always checked as-is.
    former = dict(hashes, **{RUNNER: old["source_sha256"][RUNNER]})
    legacy.check(suite.read_digest(paths, former) == old["observed_sha256"],
                 "another observed input changed")
    r41_observed = suite.read_digest(paths, dict(hashes, **{RUNNER: RUNNER_SHA}))
    r41_expected = dict(old, observed_sha256=r41_observed,
                        source_sha256=dict(old["source_sha256"], **{RUNNER: RUNNER_SHA}))
    legacy.check(len(paths) == previous["observed_inputs"]
                 and previous["previous_archive_sha256"] == ARCHIVE_SHA
                 and encoded(r41_expected) == encoded(previous["current"]), "R41 read set changed")
    expected = dict(old, observed_sha256=observed,
                    source_sha256=dict(old["source_sha256"], **{RUNNER: CURRENT_RUNNER_SHA}))
    legacy.check(encoded(current) == encoded(expected), "SLOTS16 diagnostic changed")
    return dict(schema="s90.slots16.runner-difference.v3", previous_archive_sha256=ARCHIVE_SHA,
                r43_extract_sha256=R43_SHA, r43_manifest_sha256=r43["manifest_sha256"],
                r43_observed_sha256=r43_observed, r43_runner_sha256=R43_RUNNER_SHA, new_probes=list(NEW),
                r41_archive_sha256=R41_SHA, r41_observed_sha256=r41_observed,
                r41_runner_sha256=RUNNER_SHA, added_probes=list(ADDED),
                previous_observed_sha256=old["observed_sha256"], previous_runner_sha256=former[RUNNER],
                current=current, observed_inputs=len(paths), runner_change_only=True)


def measure():
    result = legacy.measure()
    manifest = suite.current()
    paths = manifest["groups"]["slots"]["read_paths"]
    report = reconcile(result, paths, suite.file_hashes(paths))
    return dict(report, suite_commit=manifest["commit"], audit_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = cli.parse_args()
    report = measure()
    data = encoded(report)
    if args.write:
        publish_json(OUTPUT, data, create_only=True)
    else:
        legacy.check(OUTPUT.read_bytes() == data, "R44 runner comparison drift")
    print("runner change only", report["observed_inputs"], report["current"]["original_status"],
          report["current"]["full"])
