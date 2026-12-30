"""Rerun both pinned private draft comparisons without modifying the old records."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from scripts import replay_draft_behavior as behavior, replay_pinned_draft as pinned
from scripts.export_s90_matrix import publish_json
from scripts.replay_draft_behavior import ROOT, require
from scripts.replay_pinned_draft import encoded, git

PANELS = ((behavior, "source_sha256"), (pinned, "inputs"))
RUNTIME = "s90_lanes/capability/local_draft.py"
OUTPUT = pinned.OUTPUT.with_name("DRAFT-CONTROLS-r49.json")
PREVIOUS = {"BEHAVIOR99-r34.json": "6372c3b7b869d0d3bc763220b08ad3954d6de733c56554fd1ecf07e7f70a995c", "TOOL20-r41.json": "370137f1f2ae602a3ed86563e0721421b93e3c4b0a5e97d8b5ec217993a63ade"}


def check_pair(module, key, doc):
    raw = module.OUTPUT.read_bytes()
    require(sha256(raw).hexdigest() == PREVIOUS[module.OUTPUT.name], "previous archive changed")
    previous = json.loads(raw)
    current = module.inputs()
    require(doc[key] == current and current == {**previous[key], RUNTIME: current[RUNTIME]}
            and previous[key][RUNTIME] != current[RUNTIME], "unexpected input change")
    def evidence(panel):
        return encoded([[run["seed"], run["evidence"]] for run in panel["runs"]])
    require(evidence(previous) == evidence(doc), "historical comparison changed")


def inputs():
    files = {str(m.OUTPUT.relative_to(ROOT)): PREVIOUS[m.OUTPUT.name] for m, _ in PANELS}
    for module, _ in PANELS:
        files.update(module.inputs())
    for script in (Path(__file__), Path(__file__).with_name("test_replay_draft_controls.py")):
        files[str(script.relative_to(ROOT))] = sha256(script.read_bytes()).hexdigest()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files, head = inputs(), git("rev-parse", "HEAD")
    scope = dict(schema="s90.draft.controls.v1", previous=PREVIOUS, inputs=files)
    if args.write:
        require(not git("status", "--short", "--", *files), "commit controls first")
        doc = dict(scope, source_commit=head, behavior=behavior.measure(), pinned=pinned.measure())
    else:
        doc = json.loads(OUTPUT.read_bytes())
    require(all(doc[k] == v for k, v in scope.items()), "source or scope drift")
    for (module, key), name in zip(PANELS, ("behavior", "pinned"), strict=True):
        require(doc[name]["source_commit"] == doc["source_commit"], "mismatched panel revisions")
        check_pair(module, key, doc[name])
    behavior.verify(doc["behavior"])
    pinned.verify(doc["pinned"], dict(rows=pinned.panel(), cuts=pinned.cuts()))
    require(files == inputs() and head == git("rev-parse", "HEAD"), "inputs changed during replay")
    if args.write:
        publish_json(OUTPUT, encoded(doc), create_only=True)
    print(doc["source_commit"][:10], "R34 and R41 matched at all three seeds")


if __name__ == "__main__":
    main()
