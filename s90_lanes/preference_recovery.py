"""Private same-clock handoff of a quiescent preference session.

One writer holds the host lock across checkpoint and publication, or across
restore and activation. Persist the latest (epoch, pin) independently. A lost
or interrupted publication needs reconciliation, never fallback to an old pin.
"""
from hashlib import sha256
import json
from threading import Lock

from s90_integrated.schema import ContractError
from s90_lanes.personality import PersonalitySession, _MAX_BYTES, _encode, _require
from s90_lanes.personality_delivery import _locked, _snapshot
from s90_lanes.personality_epoch import _current, pin
from s90_lanes.personality_preference import Approval, PreferenceSession, _Session

_SCHEMA = "heart.preference.checkpoint.v1"


class _Replay(_Session):
    """Validate the already consumed turn without asking for a new grant."""
    _loading = True

    def _current(self, journal, selected):
        if self._loading:
            return PersonalitySession._current(self, journal, selected)
        return super()._current(journal, selected)

    def begin(self, *args, **kwargs):
        _require(not self._loading, "incomplete preference handoff")
        return super().begin(*args, **kwargs)


def checkpoint(session):
    """Include observed refusals even when PAS consumed an unreleased packet."""
    _require(type(session) is PreferenceSession, "expected preference session")
    with _locked(session._lock):
        live = session._live
        base = json.loads(live.checkpoint())
        observed = [[seq, None if head is None else [head.revision, head.turn, head.digest.hex()]]
                    for seq, head in sorted(live.observed.items())]
        try:
            raw = _encode(dict(schema=_SCHEMA, personality=base, observed=observed))
        except ValueError as exc:
            raise ContractError("invalid preference checkpoint") from exc
        _require(len(raw) <= _MAX_BYTES, "oversize preference checkpoint")
        return raw


def _observations(entries, rows):
    _require(type(entries) is list and len(entries) <= len(rows), "invalid observation count")
    result, previous = {}, 0
    for entry in entries:
        _require(type(entry) is list and len(entry) == 2, "invalid observation")
        seq, stamp = entry
        _require(type(seq) is int and previous < seq <= len(rows)
                 and rows[seq-1]["action"] in ("review", "correct"), "invalid review sequence")
        previous = seq
        if stamp is None:
            result[seq] = None
            continue
        _require(type(stamp) is list and len(stamp) == 3, "invalid approval watermark")
        revision, turn, digest = stamp
        _require(type(revision) is int and revision > 0 and type(turn) is int and 0 < turn < seq
                 and type(digest) is str and len(digest) == 64, "invalid approval fields")
        value = bytes.fromhex(digest)
        _require(value.hex() == digest, "invalid approval digest")
        # A newer observation can itself have failed binding. It only sets a
        # lower bound. Every use still checks the live grant and exact source.
        result[seq] = Approval(revision, turn, value)
    return result


def restore(raw, *, source_epoch, read_head, latest, messages, activities, decisions, **settings):
    """Rebuild the private prefix without emitting, refreshing or granting a reply."""
    expected = pin(raw, epoch=source_epoch)
    _require(callable(read_head) and callable(latest) and "expected_sha256" not in settings,
             "missing or conflicting preference authority")
    inputs = messages, activities, decisions
    before = _snapshot(inputs)
    try:
        # Rebuild from entry values, including the only mutable message field.
        history, life, rows = ([row.copy() for row in journal] for journal in inputs)
        for row in history:
            if type(row.get("reply_to")) is list:
                row["reply_to"] = row["reply_to"].copy()
        _require(_current(read_head, expected) == source_epoch, "wrong preference clock epoch")
        _require(_snapshot(inputs) == before, "changed preference journals")
        state = json.loads(raw)
        _require(type(state) is dict and state.keys() == {"schema", "personality", "observed"}
                 and state["schema"] == _SCHEMA and _encode(state) == raw,
                 "invalid preference checkpoint")
        base = _encode(state["personality"])
        live = _Replay.restore(base, expected_sha256=sha256(base).hexdigest(), messages=history,
                               activities=life, decisions=rows, **settings)
        live.observed = _observations(state["observed"], rows)
        _require(_current(read_head, expected) == source_epoch, "changed preference clock epoch")
        _require(_snapshot(inputs) == before, "changed preference journals")
    except ContractError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise ContractError("invalid preference checkpoint") from exc

    live.latest, live._loading = latest, False
    session = PreferenceSession.__new__(PreferenceSession)
    session._live, session._lock = live, Lock()
    return session
