"""Measure changes for precommit tests before the mandatory clean-HEAD refresh.

Stage new test files by explicit path first so declarations() can see them.
The last-pass commit stays at the previous formal revision. The candidate
section records the base, input delta and fresh exercises. Never use this
intermediate pair as release or timing evidence. Run test_job.py run and
check, commit, then test_job.py refresh and verify the new pair independently.
"""
import json
import subprocess

from checks import s90_suite as suite
from checks.s90_suite import require


def check_origin(old, *, append_affected=False):
    require("candidate" not in old, "finish the official refresh first")
    require(old["schema"] == "s90.suite.v1" and old["hash_seeds"] == list(suite.SEEDS)
            and old["pending_pins"] == list(suite.BLOCKED), "baseline contract changed")
    if not append_affected:
        require(old["groups"].keys() == suite.PROBES.keys(), "probe roster changed")
        return []
    from scripts.audit_slots_continuity import split_runner
    from scripts.audit_slots_rotation import RUNNER, strip_probes

    prior = list(old["groups"])
    current = list(suite.PROBES)
    added = current[len(prior):]
    require(added and current[:len(prior)] == prior, "only suffix additions to probe roster")
    require(all(suite.PROBES[k].layer == "affected" for k in added), "only affected probes")
    raw = (suite.ROOT / RUNNER).read_bytes()
    split_runner(raw)  # Verify literal declarations and the pinned framework.
    require(suite.digest(strip_probes(raw, added)) == old["inputs"][RUNNER],
            "runner changed outside appended probes")
    return added


def check_declarations(sources, files):
    declared = {path: set(methods) for path, _, methods in files}
    for path, source in sources.items():
        prior = {t for ids in source["groups"].values() for t in ids}
        require(path in declared and prior <= declared[path], "lost test declaration: "+path)


def replay_changed(old, inputs):
    """Change measurements only through the normal three seeds and fault runner."""
    require(old["inputs"].keys() == inputs.keys(), "input roster changed")
    changed = {k for k, value in inputs.items() if old["inputs"][k] != value}
    groups = old["groups"].copy()
    require(changed <= {p for g in groups.values() for p in g["read_paths"]},
            "unobserved input changed")
    measured = []
    for name, prior in old["groups"].items():
        if not changed.intersection(prior["read_paths"]):
            continue
        now = suite.exercise(name)
        require({k: v for k, v in prior.items() if k != "runs"} ==
                {k: v for k, v in now.items() if k != "runs"}, "group or witness drift: "+name)
        ids = prior["runs"][0]["tests_ms"].keys()
        require(len(now["runs"]) == len(suite.SEEDS)
                and all(run["tests_ms"].keys() == ids for run in now["runs"]), "test drift: "+name)
        groups[name] = now
        measured.append(name)
    return groups, measured


def prepare(*, append_affected=False):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=suite.ROOT)

    manifest, listing = (suite.STEM.with_suffix(ext) for ext in (".json", ".txt"))
    head = git("rev-parse", "HEAD").decode().strip()
    raw = git("show", head+":"+manifest.relative_to(suite.ROOT).as_posix())
    old = json.loads(raw)
    added = check_origin(old, append_affected=append_affected)
    require(manifest.read_bytes() == raw and listing.read_bytes() == suite.render(old),
            "preserve existing inventory edits")
    inputs = suite.inputs(old["inputs"])
    files = list(suite.declarations())
    check_declarations(old["sources"], files)
    prior_inputs = {p: inputs[p] for p in old["inputs"]} if added else inputs
    groups, measured = replay_changed(old, prior_inputs)
    if added:
        for name in added:
            groups[name] = suite.exercise(name)
        measured.extend(added)
        updated = suite.recorded_inputs(groups)
        observed = {p for name in added for p in groups[name]["read_paths"]}
        require(inputs.items() <= updated.items() and updated.keys() - prior_inputs.keys() <= observed,
                "unobserved or changed input during probe addition")
        inputs = updated
    summary = suite.inventory(groups, files)
    require(measured or summary["sources"] != old["sources"], "no changed measurements or declarations")
    candidate = dict(status="pending official post-commit refresh", base_commit=head,
                     previous_manifest_sha256=suite.digest(raw), replayed=measured,
                     changed_inputs=sorted(k for k, v in inputs.items() if old["inputs"].get(k) != v))
    if added:
        candidate["appended_affected"] = added
    doc = dict(old, groups=groups, inputs=inputs, candidate=candidate, **summary)
    require(suite.recorded_inputs(groups) == inputs and list(suite.declarations()) == files
            and git("rev-parse", "HEAD").decode().strip() == head, "inputs changed during replay")
    require(manifest.read_bytes() == raw and listing.read_bytes() == suite.render(old),
            "late inventory change")
    data = (json.dumps(doc, ensure_ascii=False, indent=2)+"\n").encode()
    require(json.loads(data) == doc, "candidate serialization")
    suite.publish(manifest, data)
    suite.publish(listing, suite.render(doc))
    require(suite.current() == doc, "candidate verification")
    print(candidate["status"], measured, summary["counts"])


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--append-affected", action="store_true",
                     help="also replay newly appended affected probes after checking the prior runner")
    prepare(append_affected=cli.parse_args().append_affected)
