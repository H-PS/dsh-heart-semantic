"""Pair four hard-exit positions with recovery of the volatile group review."""
import json
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from s90_lanes.evolution_group import GroupFeedbackEvolution
from s90_lanes.feedback_watermark import provision
from scripts.calibrate_evolution_feedback import BASE, NOW, REVIEWER
from scripts.calibrate_evolution_group import journal, private, roster
from scripts.feedback_group_cases import counts
from scripts.export_s90_matrix import ROOT as REPORTS


MODULE = "scripts.replay_evolution_group_exit"
OUTPUT = REPORTS / "v3/EVOLUTION-GROUP-EXIT-r72.json"
STAGES = (
    "before_observation_commit",
    "after_observation_commit",
    "after_group_validation",
    "after_private_projection",
)
EXIT_CODES = {stage: 81 + i for i, stage in enumerate(STAGES)}
NAMES = ("left", "right")


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _inputs():
    root = Path(__file__).parents[1]
    paths = (
        "scripts/replay_evolution_group_exit.py",
        "scripts/calibrate_evolution_group.py",
        "scripts/calibrate_evolution_feedback.py",
        "scripts/feedback_group_cases.py",
        "s90_lanes/evolution_group.py",
        "s90_lanes/feedback_watermark.py",
        "s90_lanes/evolution_batches.py",
        "s90_lanes/evolution_feedback.py",
        "s90_lanes/indexed_evolution.py",
    )
    return {name: _digest(root / name) for name in paths}


def _encode(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode()


def _open(path, creation, arm, audience="left"):
    options = roster(NAMES)
    if arm == "private":
        return private(audience)
    return GroupFeedbackEvolution(path, creation, **options, audience=audience,
                                  reviewer=REVIEWER, initial_traits=BASE["initial_traits"])


def _read(book, rows, command=None):
    if isinstance(book, GroupFeedbackEvolution):
        return book.project(rows, through=counts(rows), now_utc=NOW, command=command)
    return book.project(rows["left"], through=len(rows["left"]), now_utc=NOW, command=command)


def _commands(book, rows):
    state = _read(book, rows)
    selected = {"reviewer": REVIEWER, "proposal": state["pending"][0]["id"]}
    if "review_session" in state:
        selected["review_session"] = state["review_session"]
    return dict(selected, action="review", decision="approve"), dict(selected, action="publish")


def _prepare(path, arm):
    creation = provision(path, **roster(NAMES))
    book = _open(path, creation, arm)
    rows = journal(NAMES)
    approve, publish = _commands(book, rows)
    _read(book, rows, approve)
    return creation, rows, book, publish


def _run_child(stage, root):
    result = subprocess.run(
        [sys.executable, "-B", "-m", MODULE, "--child", stage, str(root)],
        cwd=Path(__file__).parents[1], timeout=30, capture_output=True, text=True,
        env=dict(os.environ, PYTHONHASHSEED="11"),
    )
    if result.returncode != EXIT_CODES[stage]:
        raise ValueError(f"wrong exit for {stage}: {result.returncode}")
    if result.stdout or result.stderr:
        raise ValueError(f"unexpected child output for {stage}")
    return result.returncode


def _recover(path, creation, rows):
    book = _open(path, creation, "group")
    pending = _read(book, rows)
    if pending["current"]["revision"] != 1 or len(pending["pending"]) != 1:
        raise ValueError("exit published or lost the pending review")
    approve, publish = _commands(book, rows)
    _read(book, rows, approve)
    recovered = _read(book, rows, publish)
    if recovered["current"]["revision"] != 2:
        raise ValueError("recovery did not publish once")
    return dict(after_exit_revision=pending["current"]["revision"],
                recovered_revision=recovered["current"]["revision"],
                pending_after_exit=len(pending["pending"]))


def _control(arm):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "group.db"
        creation, rows, book, publish = _prepare(path, arm)
        recovered = _read(book, rows, publish)
        if recovered["current"]["revision"] != 2:
            raise ValueError("paired control did not publish once")
        return recovered["current"]["revision"]


def paired():
    rows = []
    for stage in STAGES:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "group.db"
            code = _run_child(stage, directory)
            # Recreate the child state is impossible after its private creation
            # identifier leaves the process. Read the identifier from a small
            # sidecar that the child writes before the hook exits.
            sidecar = Path(directory) / "creation.json"
            if not sidecar.exists():
                raise ValueError("child did not retain creation binding")
            creation = json.loads(sidecar.read_text())["creation"]
            recovered = _recover(path, creation, journal(NAMES))
            rows.append(dict(stage=stage, exit_code=code, group=recovered,
                             private_control=_control("private"),
                             group_control=_control("group")))
    if any(row["group"]["after_exit_revision"] != 1 for row in rows):
        raise ValueError("a hard exit changed the volatile edition")
    return rows


def child_main(stage, root):
    path = Path(root) / "group.db"
    options = roster(NAMES)
    creation = provision(path, **options)
    (Path(root) / "creation.json").write_text(json.dumps({"creation": creation}) + "\n")
    # _prepare would provision again, so construct the pre-approved book here.
    book = _open(path, creation, "group")
    rows = journal(NAMES)
    approve, publish = _commands(book, rows)
    _read(book, rows, approve)
    if stage == STAGES[0]:
        import s90_lanes.evolution_group as group_module

        def stop(*args, **kwargs):
            os._exit(EXIT_CODES[stage])

        with patch.object(group_module, "_advance", stop):
            _read(book, rows, publish)
    elif stage == STAGES[1]:
        original = book._observe

        def stop_after_observe(*args, **kwargs):
            original(*args, **kwargs)
            os._exit(EXIT_CODES[stage])

        with patch.object(book, "_observe", stop_after_observe):
            _read(book, rows, publish)
    elif stage == STAGES[2]:
        original = book._validate

        def stop_after_validate(*args, **kwargs):
            original(*args, **kwargs)
            os._exit(EXIT_CODES[stage])

        with patch.object(book, "_validate", stop_after_validate):
            _read(book, rows, publish)
    elif stage == STAGES[3]:
        original = book._book.project

        def stop_after_private(*args, **kwargs):
            original(*args, **kwargs)
            os._exit(EXIT_CODES[stage])

        with patch.object(book._book, "project", stop_after_private):
            _read(book, rows, publish)
    raise AssertionError("exit hook did not stop the child")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--child":
        child_main(sys.argv[2], sys.argv[3])
        return
    mode = sys.argv[1:]
    if mode not in (["--check"], ["--write"]):
        raise SystemExit("usage: python -m scripts.replay_evolution_group_exit --check|--write")
    root = Path(__file__).parents[1]
    archived = json.loads(OUTPUT.read_bytes()) if mode == ["--check"] else None
    source = (subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
              if archived is None else archived["source_commit"])
    data = dict(schema="s90.evolution.group.exit.v1", source_commit=source,
                inputs=_inputs(), stages=paired())
    encoded = _encode(data)
    if mode == ["--write"]:
        if OUTPUT.exists():
            raise ValueError("exit evidence already exists")
        OUTPUT.write_bytes(encoded)
    elif OUTPUT.read_bytes() != encoded:
        raise ValueError("exit evidence drift")
    print(OUTPUT.name, len(data["stages"]), "exit positions", "recovery=ok")


if __name__ == "__main__":
    main()
