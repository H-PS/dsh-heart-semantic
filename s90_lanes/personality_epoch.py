"""Optional single-writer recovery from a separately pinned clock epoch."""
from hashlib import sha256
import json

from s90_integrated.schema import ContractError
from s90_lanes.integration import association
from s90_lanes.integration.focus import _seconds
from s90_lanes.integration.focus_checkpoint import _encode as _encode_report
from s90_lanes.personality import PersonalitySession, _MAX_BYTES, _encode, _require


def _epoch(number):
    _require(type(number) is int and 0 < number < 2**64, "invalid host clock epoch")
    return number


def pin(raw, *, epoch):
    """At commit the host stores this digest separately from the private v1 bytes."""
    _require(type(raw) is bytes and 0 < len(raw) <= _MAX_BYTES, "invalid personality snapshot")
    return sha256(b"heart.personality.epoch.v1\0" + _epoch(epoch).to_bytes(8, "big") + raw).hexdigest()


def _current(read_head, expected):
    head = read_head()
    _require(type(head) is tuple and len(head) == 2 and type(head[1]) is str and head[1] == expected,
             "stale personality head")
    return _epoch(head[0])


def _migrate(raw, messages):
    # Message deadlines are absolute monotonic seconds. No duration or UTC
    # conversion can be inferred for an older clock, even for a withdrawn row.
    _require(all(type(m) is dict and "expires_at" not in m for m in messages),
             "cannot migrate a message deadline")
    data = json.loads(raw)
    _require(_encode(data) == raw, "noncanonical personality snapshot")
    previous = data["pas"]["report"]
    if previous is None:
        return raw
    report = json.loads(previous)
    # Report v1 escapes non-ASCII closing marks. The outer publication does not.
    _require(_encode_report(report).decode() == previous, "noncanonical report")
    _seconds(report["watermark"])
    report["watermark"] = _seconds(association.monotonic())
    data["pas"]["report"] = _encode_report(report).decode()
    return _encode(data)


def _same_journals(inputs, snapshot, before):
    """Prove the canonical bytes are unchanged, or compare them directly."""
    for rows, copies in zip(inputs, snapshot, strict=True):
        if len(rows) != len(copies):
            return False
        for row, saved in zip(rows, copies):
            if type(row) is not dict or len(row) != len(saved):
                return _encode(inputs) == before
            # Only immutable built-ins shared with the private copy qualify.
            # Identity distinguishes True/1 and signed zero. Rebuilt rows,
            # reordered keys and nested reply references keep v1 JSON semantics.
            for (key, value), (old_key, old_value) in zip(row.items(), saved.items()):
                if key is not old_key or value is not old_value or type(key) is not str:
                    return _encode(inputs) == before
                t = type(value)
                if t is not str and t is not int and t is not bool and t is not float and value is not None:
                    return _encode(inputs) == before
    return True


def restore(raw, *, source_epoch, read_head, messages, activities, decisions, **settings):
    """Read (current epoch, latest pin) twice under the host's delivery lock.

    Epochs increase on clock replacement. Keep the returned instance private
    until its new checkpoint and pin are committed in the current epoch.
    """
    expected = pin(raw, epoch=source_epoch)
    _require(callable(read_head) and "expected_sha256" not in settings, "missing host head reader")
    inputs = (messages, activities, decisions)
    _require(all(type(rows) is list and len(rows) <= 256 and all(type(r) is dict for r in rows)
                 for rows in inputs), "expected bounded host journals")
    try:
        # Replay the entry state, even if a reader temporarily removes a
        # withdrawal and puts it back. Only reply_to may contain a list.
        messages, activities, decisions = ([r.copy() for r in rows] for rows in inputs)
        for row in messages:
            if isinstance(row.get("reply_to"), list):
                row["reply_to"] = row["reply_to"].copy()
        snapshot = (messages, activities, decisions)
        before = _encode(snapshot)
        current = _current(read_head, expected)
        _require(current >= source_epoch, "host epoch regression")
        _require(_same_journals(inputs, snapshot, before), "journals changed during head read")
        checkpoint = raw if current == source_epoch else _migrate(raw, messages)
        live = PersonalitySession.restore(checkpoint, expected_sha256=sha256(checkpoint).hexdigest(),
                                          messages=messages, activities=activities, decisions=decisions, **settings)
        _require(_current(read_head, expected) == current, "changed host epoch")
        _require(_same_journals(inputs, snapshot, before), "journals changed during restore")
        return live
    except ContractError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise ContractError("invalid personality recovery") from exc
