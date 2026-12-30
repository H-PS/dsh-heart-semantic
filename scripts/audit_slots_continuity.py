"""Reconcile the live SLOTS16 diagnostic against R49 after append-only probe additions."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from checks import s90_suite as suite
from scripts import audit_sealed_slots as old
from scripts.audit_slots_pin16 import check, measure as diagnostic
from scripts.audit_slots_rotation import RUNNER, encoded, strip_probes
from scripts.export_s90_matrix import publish_json

EXTRACT = old.OUTPUT.with_name("S08-slots16-r49-inputs.json")
RECEIPT = old.OUTPUT.with_name("S08-r50.json")
TEST = "scripts/test_audit_sealed_slots.py"
ARCHIVE_SHA = "042138af42db26149e7249660b9b1fdd740b8671611b92b43d4ddf0b9901f8a8"
EXTRACT_SHA = "10a653080a47c2f68c0197da155c3eda22f0dad40f20cccd4017a27cd409e40f"
RECEIPT_SHA = "9d0566e1f5b00a4e1d5abc0d342ff7b55e3f2ee64449e86510dc766ce0b21cca"
TEST_SHA = "1d7123b05b4aab4aab0407bd79448b0e2649d4164c0d2ad035fc14306fbbbf72"


def split_runner(raw):
    """Only permit appended Probe calls with positional string literals."""
    root = ast.parse(raw)
    table, = (node.value for node in root.body if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "PROBES" for t in node.targets))
    check(isinstance(table, ast.Dict) and len(table.keys) > 59
          and all(isinstance(k, ast.Constant) and type(k.value) is str for k in table.keys),
          "unexpected probe table")
    keys = [k.value for k in table.keys]
    check(len(set(keys)) == len(keys) and keys[59] == "feedback_watermark", "repeated or missing probe")
    for value in table.values[59:]:
        check(isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "Probe"
              and not value.keywords and len(value.args) == 10
              and all(isinstance(a, ast.Constant) and type(a.value) is str for a in value.args),
              "nonliteral probe addition")
    parent = strip_probes(raw, keys[59:])
    del table.keys[59:], table.values[59:]
    check(suite.digest(parent) == old.RUNNER_SHA and ast.dump(root) == ast.dump(ast.parse(parent)),
          "changes outside appended declarations")
    return parent, keys[59:]


def _pinned(path, expected):
    raw = path.read_bytes()
    check(suite.digest(raw) == expected, "historical input drift")
    return json.loads(raw)


def baseline():
    record = _pinned(EXTRACT, EXTRACT_SHA)
    report = _pinned(old.OUTPUT, ARCHIVE_SHA)
    receipt = _pinned(RECEIPT, RECEIPT_SHA)
    group = record["group"]
    signature = suite.read_digest(group["read_paths"], record["inputs"])
    check(report["suite_commit"] == record["suite_commit"] == receipt["suite_commit"]
          and receipt["inputs"]["checks/s90_active_suite.json"] == record["manifest_sha256"]
          and receipt["inputs"][str(old.OUTPUT.relative_to(suite.ROOT))] == ARCHIVE_SHA
          and suite.digest(Path(old.__file__).read_bytes()) == report["audit_sha256"]
          and sorted(record["inputs"]) == group["read_paths"]
          and record["inputs"][RUNNER] == old.RUNNER_SHA
          and signature == report["current"]["observed_sha256"]
          and [r["seed"] for r in group["runs"]] == list(suite.SEEDS)
          and all(r["read_sha256"] == signature for r in group["runs"]), "R49 provenance drift")
    return record, report


def isolate():
    record, report = baseline()
    parent, _ = split_runner((suite.ROOT / RUNNER).read_bytes())
    previous = report["historical_epoch"]
    extra = {**previous["framework_sha256"], TEST: TEST_SHA,
             "scripts/audit_sealed_slots.py": report["audit_sha256"],
             str(old.EXTRACT.relative_to(suite.ROOT)): old.EXTRACT_SHA,
             str(old.epoch.OUTPUT.relative_to(suite.ROOT)): old.ARCHIVE_SHA}
    check(not extra.keys() & record["inputs"].keys(), "unexpected input overlap")
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for name, sha in (record["inputs"] | extra).items():
            raw = parent if name == RUNNER else (suite.ROOT / name).read_bytes()
            check(suite.digest(raw) == sha, "historical file changed")
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        # The sealed unit tests supply their own group projection and do not
        # consume the active checkout or a generated current manifest.
        job = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", old._CHILD,
                              "scripts.test_audit_sealed_slots", "7"],
                             cwd=root, capture_output=True, text=True, timeout=90, env={})
        check(job.returncode == 0, "isolated R49 tests failed")
        result = json.loads(job.stdout)
        imports = previous["imports"].copy()
        del imports["scripts.test_audit_epoch_slots"]
        imports.update({"scripts.audit_sealed_slots": "scripts/audit_sealed_slots.py",
                        "scripts.test_audit_sealed_slots": TEST})
        check(result == dict(imports=imports, tests=7), "historical import set changed")
        return dict(result, framework_sha256=extra)


def reconcile(current, group, inputs):
    record, report = baseline()
    raw = (suite.ROOT / RUNNER).read_bytes()
    _, added = split_runner(raw)
    runner_sha = suite.digest(raw)
    previous = record["group"]
    paths = previous["read_paths"]
    check(inputs == dict(record["inputs"], **{RUNNER: runner_sha})
          and sorted(inputs) == paths and dict(group, runs=[]) == dict(previous, runs=[]),
          "changed SLOTS16 read set or probe")
    signature = suite.read_digest(paths, inputs)
    methods = set(previous["runs"][0]["tests_ms"])
    check(len(group["runs"]) == len(suite.SEEDS)
          and all(suite.valid_measurement(run, seed, methods) and run["read_sha256"] == signature
                  for run, seed in zip(group["runs"], suite.SEEDS)), "stale group measurements")
    old_result = report["current"]
    expected = dict(old_result, observed_sha256=signature,
                    source_sha256=dict(old_result["source_sha256"], **{RUNNER: runner_sha}))
    check(encoded(expected) == encoded(current), "SLOTS16 diagnostic changed")
    return added


def measure():
    manifest = suite.current()
    group = manifest["groups"]["slots"]
    paths = group["read_paths"]
    hashes = suite.file_hashes(paths)
    current = diagnostic()
    added = reconcile(current, group, hashes)
    check(all(name in manifest["groups"] for name in added), "unmeasured additions")
    historical = isolate()
    check(suite.current() == manifest, "inventory changed during measurement")
    return dict(schema="s90.slots16.continuity.v1", suite_commit=manifest["commit"],
                audit_sha256=suite.digest(Path(__file__).read_bytes()),
                manifest_sha256=suite.digest(suite.STEM.with_suffix(".json").read_bytes()),
                archive_sha256=ARCHIVE_SHA, extract_sha256=EXTRACT_SHA, receipt_sha256=RECEIPT_SHA,
                current=current, observed_inputs=len(paths), historical=historical,
                added=added, previous_runner_sha256=old.RUNNER_SHA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    doc = measure()
    output = EXTRACT.with_name("S08-slots16-" + doc["suite_commit"][:12] + ".json")
    if args.write:
        publish_json(output, encoded(doc), create_only=True)
    else:
        check(output.read_bytes() == encoded(doc), "current comparison drift")
    print(output.name, doc["observed_inputs"], doc["added"], doc["current"]["original_status"],
          doc["current"]["full"]["not_selected"], doc["historical"]["tests"],
          len(doc["historical"]["imports"]))


if __name__ == "__main__":
    main()
