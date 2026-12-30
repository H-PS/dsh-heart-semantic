"""Recheck the R47 SLOTS16 evidence with a self-contained R44 test environment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from checks import s90_suite as suite
from scripts import audit_epoch_slots as epoch
from scripts.audit_slots_pin16 import check
from scripts.audit_slots_rotation import encoded
from scripts.export_s90_matrix import publish_json

OUTPUT = epoch.OUTPUT.with_name("S08-slots16-r49.json")
EXPORT = "scripts/export_s90_matrix.py"
EXPORT_SHA = "b7f038f860c455ec43222151855272ad4d71dafa5ed9c3f7698b9c269240814c"
ARCHIVE_SHA = "e5c68b55a11b2dd89b546568c73a79d0c6e8c7eb6578777058b0ccab56aeee26"

EXTRACT = OUTPUT.with_name("S08-slots16-r47-inputs.json")
EXTRACT_SHA = "85d175f8e944aa9b8130f6b4787079ab962ff32d862a1b998edb55209d06735f"
RUNNER_SHA = "2d5d0b2077587c87fc3d7830ba19e40a15ac632a16827a5790aea4e1b9f0cc6b"
TEST_SHA = "bc8c8d285061fba4d7d40d125512076e68e85628b5d8d2e3e979741a02d02e84"

# -I -S drops the checkout, user/third-party sites and PYTHONPATH. Only add
# the freshly reconstructed root, and account for project imports after tests.
_CHILD = """
import json, sys, unittest
from pathlib import Path
root = Path.cwd()
sys.path.insert(0, str(root))
tests = unittest.defaultTestLoader.loadTestsFromName(sys.argv[1])
result = unittest.TextTestRunner(verbosity=0).run(tests)
if (result.testsRun != int(sys.argv[2]) or not result.wasSuccessful() or result.skipped
        or result.expectedFailures or result.unexpectedSuccesses):
    sys.exit(1)
imports = {}
for name, module in list(sys.modules.items()):
    if name.partition('.')[0] in ('checks', 'scripts', 's90_lanes', 's90_integrated', 'baselines'):
        for folder in getattr(module, '__path__', ()):
            Path(folder).resolve().relative_to(root)
        if getattr(module, '__file__', None):
            imports[name] = str(Path(module.__file__).resolve().relative_to(root))
print(json.dumps(dict(tests=result.testsRun, imports=imports)))
"""


def originals():
    raw = (suite.ROOT / epoch.RUNNER).read_bytes()
    check(suite.digest(raw) == RUNNER_SHA, "unreviewed runner change")
    parent = epoch.prior.strip_probes(raw, ["draft_relay"])
    oldest = epoch.prior.strip_probes(parent, epoch.ADDED)
    check(suite.digest(parent) == epoch.CURRENT_SHA and suite.digest(oldest) == epoch.prior.CURRENT_RUNNER_SHA,
          "change outside registered probes")
    for path, pin in ((EXTRACT, EXTRACT_SHA), (epoch.OUTPUT, ARCHIVE_SHA),
                      (epoch.EXTRACT, epoch.EXTRACT_SHA), (epoch.PRIOR, epoch.PRIOR_SHA)):
        check(suite.digest(path.read_bytes()) == pin, "historical evidence drift")
    old, record = (json.loads(path.read_bytes()) for path in (epoch.EXTRACT, EXTRACT))
    check(record["inputs"] == dict(old["inputs"], **{epoch.RUNNER: epoch.CURRENT_SHA}),
          "unexpected R47 read set")
    for data, archive in ((old, epoch.PRIOR), (record, epoch.OUTPUT)):
        report = json.loads(archive.read_bytes())
        paths = data["group"]["read_paths"]
        runs = data["group"]["runs"]
        signature = suite.read_digest(paths, data["inputs"])
        check(sorted(data["inputs"]) == paths and data["suite_commit"] == report["suite_commit"]
              and [r["seed"] for r in runs] == list(suite.SEEDS)
              and all(r["read_sha256"] == signature for r in runs)
              and report["current"]["observed_sha256"] == signature, "historical read attribution drift")
    return (old, oldest), (record, parent)


def reconcile(current, paths, hashes):
    record, _ = originals()[1]
    check(paths == record["group"]["read_paths"] == sorted(hashes)
          and hashes == dict(record["inputs"], **{epoch.RUNNER: RUNNER_SHA}), "changed read set")
    previous = json.loads(epoch.OUTPUT.read_bytes())["current"]
    expected = dict(previous, observed_sha256=suite.read_digest(paths, hashes),
                    source_sha256=dict(previous["source_sha256"], **{epoch.RUNNER: RUNNER_SHA}))
    check(encoded(expected) == encoded(current), "R47 comparison drift")


def isolated_tests(epoch_tests=False):
    record, runner = originals()[int(epoch_tests)]
    prior = epoch.prior
    extra = {EXPORT: EXPORT_SHA, "scripts/test_audit_slots_rotation.py": epoch.TEST_SHA,
             "scripts/audit_slots_rotation.py": json.loads(epoch.PRIOR.read_bytes())["audit_sha256"]}
    for path, pin in ((prior.legacy.OUTPUT, prior.ARCHIVE_SHA), (prior.R41, prior.R41_SHA),
                      (prior.R43, prior.R43_SHA)):
        extra[str(path.relative_to(suite.ROOT))] = pin
    target, count = "scripts.test_audit_slots_rotation", 10
    if epoch_tests:
        target, count = "scripts.test_audit_epoch_slots", 5
        extra.update({"scripts/test_audit_epoch_slots.py": TEST_SHA,
                      "scripts/audit_epoch_slots.py": json.loads(epoch.OUTPUT.read_bytes())["audit_sha256"],
                      str(epoch.EXTRACT.relative_to(suite.ROOT)): epoch.EXTRACT_SHA,
                      str(epoch.PRIOR.relative_to(suite.ROOT)): epoch.PRIOR_SHA})
    check(not extra.keys() & record["inputs"].keys(), "unexpected historical input overlap")
    files = record["inputs"] | extra
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, pin in files.items():
            raw = runner if name == epoch.RUNNER else (suite.ROOT / name).read_bytes()
            check(suite.digest(raw) == pin, "historical input drift")
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
        manifest = dict(groups=dict(slots=record["group"]))
        (folder / "checks/s90_active_suite.json").write_bytes(encoded(manifest))
        result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", _CHILD, target, str(count)],
                                cwd=folder, env={}, text=True, capture_output=True, timeout=45)
        check(result.returncode == 0, "isolated rotation failed")
        info = json.loads(result.stdout)
        # The daily probe itself is a read-set fixture, not a historical test import.
        expected = {p[:-3].removesuffix("/__init__").replace("/", "."): p for p in files
                    if p.endswith(".py") and p != "checks/test_s90_slots.py"}
        if epoch_tests:
            # This module is exercised in a nested R44 process, pinned separately above.
            del expected["scripts.test_audit_slots_rotation"]
        check(info["tests"] == count and info["imports"] == expected, "unexpected project imports")
        return dict(info, framework_sha256=extra)


def measure():
    raw = epoch.OUTPUT.read_bytes()
    check(suite.digest(raw) == ARCHIVE_SHA, "R47 archive drift")
    archived = json.loads(raw)
    check(suite.digest(Path(epoch.__file__).read_bytes()) == archived["audit_sha256"],
          "R47 auditor drift")
    current = epoch.prior.legacy.measure()
    manifest = suite.current()
    paths = manifest["groups"]["slots"]["read_paths"]
    reconcile(current, paths, suite.file_hashes(paths))
    return dict(schema="s90.slots16.isolated.v1", suite_commit=manifest["commit"],
                audit_sha256=suite.digest(Path(__file__).read_bytes()), archive_sha256=ARCHIVE_SHA,
                observed_inputs=len(paths), current=current, historical=isolated_tests(),
                historical_epoch=isolated_tests(epoch_tests=True), extract_sha256=EXTRACT_SHA,
                added=["draft_relay"], previous_runner_sha256=epoch.CURRENT_SHA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    doc = measure()
    payload = encoded(doc)
    if args.write:
        publish_json(OUTPUT, payload, create_only=True)
    else:
        check(OUTPUT.read_bytes() == payload, "R49 comparison drift")
    print(doc["observed_inputs"], doc["current"]["original_status"], doc["current"]["full"]["not_selected"],
          doc["historical"]["tests"], len(doc["historical"]["imports"]))
