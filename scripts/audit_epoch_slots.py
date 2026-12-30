"""Check the R47 daily registration against the sealed R44 dev witness."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from checks import s90_suite as suite
from scripts import audit_slots_rotation as prior
from scripts.audit_slots_pin16 import check
from scripts.audit_slots_rotation import RUNNER, encoded
from scripts.export_s90_matrix import publish_json

PRIOR = prior.OUTPUT
EXTRACT = PRIOR.with_name("S08-slots16-r44-inputs.json")
OUTPUT = PRIOR.with_name("S08-slots16-r47.json")
ADDED = ["person_epoch"]
# Frozen after checking the R44 extraction and the one appended declaration.
PRIOR_SHA = "08ab1688fe1d5222a653548b7ad0f3c31382e3c3daf803b3738f0aaa090a93bf"
EXTRACT_SHA = "95be197c31bf0c55440e463809c560e0e8da67a7d41426cfd2552bbace352f6a"
CURRENT_SHA = "8cc89dcddb934f74726b164b8546d573a85c86d58ae459358796b0459d93c3bd"
TEST_SHA = "fd6ad36c610ee2f294a3844fdb8296701744aaf4f8740062d038cb3d666dbf4e"


def originals():
    report, evidence = PRIOR.read_bytes(), EXTRACT.read_bytes()
    check(suite.digest(report) == PRIOR_SHA and suite.digest(evidence) == EXTRACT_SHA, "R44 data changed")
    record, archive = json.loads(evidence), json.loads(report)
    check(archive["audit_sha256"] == suite.digest(Path(prior.__file__).read_bytes())
          and archive["suite_commit"] == record["suite_commit"], "R44 provenance mismatch")
    group = record["group"]
    observed = suite.read_digest(group["read_paths"], record["inputs"])
    check([r["seed"] for r in group["runs"]] == list(suite.SEEDS)
          and all(r["read_sha256"] == observed for r in group["runs"])
          and observed == archive["current"]["observed_sha256"], "R44 digest mismatch")
    raw = (suite.ROOT / RUNNER).read_bytes()
    check(suite.digest(raw) == CURRENT_SHA, "unreviewed runner change")
    parent = prior.strip_probes(raw, ADDED)
    check(suite.digest(parent) == prior.CURRENT_RUNNER_SHA == record["inputs"][RUNNER],
          "unexpected change outside person_epoch")
    return record, archive["current"], parent


def reconcile(current, paths, hashes):
    record, previous, _ = originals()
    check(paths == record["group"]["read_paths"] == sorted(hashes)
          and hashes == dict(record["inputs"], **{RUNNER: CURRENT_SHA}), "changed read set")
    expected = dict(previous, observed_sha256=suite.read_digest(paths, hashes),
                    source_sha256=dict(previous["source_sha256"], **{RUNNER: CURRENT_SHA}))
    check(encoded(current) == encoded(expected), "current SLOTS16 result changed")
    return dict(schema="s90.slots16.runner-difference.v4", previous_archive_sha256=PRIOR_SHA,
                previous_observed_sha256=previous["observed_sha256"], extract_sha256=EXTRACT_SHA,
                previous_runner_sha256=prior.CURRENT_RUNNER_SHA, runner_change_only=True,
                observed_inputs=len(paths), added=ADDED, current=current)


def legacy_tests():
    """Run the original tests under the old runner only, never as a live suite result."""
    record, _, parent = originals()
    test = suite.ROOT / "scripts/test_audit_slots_rotation.py"
    check(suite.digest(test.read_bytes()) == TEST_SHA, "historical test drift")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        inputs = dict(record["inputs"])
        for path, checksum in ((prior.legacy.OUTPUT, prior.ARCHIVE_SHA), (prior.R41, prior.R41_SHA),
                               (prior.R43, prior.R43_SHA), (test, TEST_SHA),
                               (Path(prior.__file__), json.loads(PRIOR.read_bytes())["audit_sha256"])):
            inputs[str(path.relative_to(suite.ROOT))] = checksum
        for name, expected in inputs.items():
            data = parent if name == RUNNER else (suite.ROOT / name).read_bytes()
            check(suite.digest(data) == expected, "historical input drift")
            target = folder / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
        # The original unit tests only read the group's path list from the manifest.
        (folder / "checks/s90_active_suite.json").write_bytes(encoded(dict(groups={"slots": record["group"]})))
        command = [sys.executable, "-B", "-X", f"pycache_prefix={folder}/cache",
                   "-m", "unittest", "-q", "scripts.test_audit_slots_rotation"]
        result = subprocess.run(command, cwd=folder, env=dict(os.environ, PYTHONPATH=str(suite.ROOT)),
                                text=True, capture_output=True, timeout=45)
        check(result.returncode == 0 and re.search(r"Ran 10 tests in [0-9.]+s\s+OK\s*$", result.stderr),
              "isolated historical rotation failed")
    return 10


def measure():
    current = prior.legacy.measure()
    manifest = suite.current()
    paths = manifest["groups"]["slots"]["read_paths"]
    report = reconcile(current, paths, suite.file_hashes(paths))
    return dict(report, suite_commit=manifest["commit"], audit_sha256=suite.digest(Path(__file__).read_bytes()),
                historical_rotation_tests=legacy_tests(), historical_test_sha256=TEST_SHA)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group(required=True)
    options.add_argument("--write", action="store_true")
    options.add_argument("--check", action="store_true")
    args = cli.parse_args()
    doc = measure()
    data = encoded(doc)
    if args.write:
        publish_json(OUTPUT, data, create_only=True)
    else:
        check(OUTPUT.read_bytes() == data, "R47 comparison drift")
    result = doc["current"]
    print(doc["observed_inputs"], result["original_status"], result["full"]["not_selected"],
          result["full"]["rejected"], doc["historical_rotation_tests"])
