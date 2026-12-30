"""Write in an exiting process and read in a separate, freshly started interpreter."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.reflection_authority import LineageAuthority, provision
from s90_lanes.reflection_index import IndexedReflection
from s90_lanes.test_reflection_stages import BINDING, PAIRS
from scripts.paired_projection import ROOT, require
from scripts.replay_reflection_index import LENGTHS, chain

_CHILD = [sys.executable, "-B", "-m", "scripts.audit_reflection_authority"]
_EXIT = dict(before=71, after=72, gap=73)


def _writer(spec):
    host = LineageAuthority(spec["path"], spec["creation"], **BINDING)
    rows, now = chain(spec["stage"], spec["size"], "withdraw")
    point = spec["point"]
    if point == "before":
        save = host._save

        def stop_after_update(db, old, new):
            save(db, old, new)
            require(old != new, "missing progress change")
            os._exit(_EXIT["before"])

        host._save = stop_after_update
    if point == "gap":
        try:
            host.announce(rows[:-1], through=len(rows), now_utc=now)
        except ContractError:
            os._exit(_EXIT["gap"])
    else:
        host.announce(rows, through=len(rows), now_utc=now)
        os._exit(_EXIT["after"])
    raise AssertionError("unreached exit")


def _view(host, rows, now):
    try:
        return host.project(rows, audience=BINDING["audience"], now_utc=now)
    except ContractError:
        return None


def _reader(spec):
    host = LineageAuthority(spec["path"], spec["creation"], **BINDING)
    rows, now = chain(spec["stage"], spec["size"], "withdraw")
    old = _view(host, rows[:-1], now)
    current = _view(host, rows, now)
    host.announce(rows, through=len(rows), now_utc=now)
    packet = _view(host, rows, now)
    require(_view(host, rows[:-1], now) is None, "stale replay after retry")
    target = IndexedReflection(**BINDING).project(rows, through=len(rows), now_utc=now)
    require(packet == target and (current is None or current == target), "lost withdrawal")
    return dict(old_accepted=old is not None, current_accepted=current is not None,
                after_retry=packet["comparisons"][0]["status"])


def _race(path, stage, size, skip):
    creation = provision(path, **BINDING)
    writer, reader = [LineageAuthority(path, creation, **BINDING) for _ in range(2)]
    rows, now = chain(stage, size, "withdraw")
    writer.announce(rows[:-1], through=size-1, now_utc=now)
    validate, progress = reader._validate, reader._progress
    initial = []

    @contextmanager
    def observe():
        if initial and skip:
            yield None, initial[0]
        else:
            with progress() as (db, state):
                initial.append(state)
                yield db, state

    def publish(*args):
        view = validate(*args)
        writer.announce(rows, through=size, now_utc=now)
        return view

    with patch.object(reader, "_validate", publish), patch.object(reader, "_progress", observe):
        result = _view(reader, rows[:-1], now)
    require(_view(writer, rows[:-1], now) is None, "missing intervening commit")
    return int(result is not None)


def audit(smoke):
    specs = {}
    late = dict(full=0, without_reread=0)
    stages = ("memory",) if smoke else tuple(PAIRS)
    with TemporaryDirectory() as tmp:
        for i, stage in enumerate(stages):
            size = LENGTHS[i % len(LENGTHS)]
            for name in late:
                late[name] += _race(Path(tmp)/f"{i}-{name}.db", stage, size, name != "full")
            for point, code in _EXIT.items():
                path = str(Path(tmp)/f"{i}-{point}.db")
                creation = provision(path, **BINDING)
                host = LineageAuthority(path, creation, **BINDING)
                rows, now = chain(stage, size, "withdraw")
                host.announce(rows[:-1], through=size-1, now_utc=now)
                spec = dict(path=path, creation=creation, point=point, stage=stage, size=size)
                result = subprocess.run([*_CHILD, "writer"], cwd=ROOT, timeout=30,
                                        input=json.dumps(spec).encode(), stdout=subprocess.PIPE)
                require(result.returncode == code and not result.stdout, "incorrect writer exit")
                specs[f"{stage}:{point}"] = spec
        raw = subprocess.check_output([*_CHILD, "reader"], cwd=ROOT, timeout=60,
                                      input=json.dumps(specs).encode())
        exits = json.loads(raw)
    require(exits.keys() == specs.keys(), "missing recovery")
    for key, spec in specs.items():
        require(exits[key] == dict(old_accepted=spec["point"] == "before",
                                    current_accepted=spec["point"] == "after",
                                    after_retry="mismatch"), "wrong recovery decision")
    require(late == dict(full=0, without_reread=len(stages)), "late release drift")
    return dict(exits=exits, late_release=late, writer_codes=_EXIT)


if __name__ == "__main__":
    if sys.argv[1:] == ["writer"]:
        _writer(json.load(sys.stdin))
    elif sys.argv[1:] == ["reader"]:
        print(json.dumps({k: _reader(v) for k, v in json.load(sys.stdin).items()}))
    else:
        require(not sys.argv[1:], "unexpected arguments")
        print(json.dumps(audit(False)))
