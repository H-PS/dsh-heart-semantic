"""Offline review of a single, ordered host journal of exclusive private roots.

Each row uses its audience's own sequence and references. The host reserves
journal positions across audiences, authorizes the reader and retains this
database and creation ID separately from the replayable journal. Delivery
must be retried if observation is interrupted before the first commit.
"""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from uuid import uuid4

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.capability.local_draft import _database
from s90_lanes.capability.quarantine import RecoveryError
from s90_lanes.feedback_watermark import _representable
from s90_lanes.reflection import _require
from s90_lanes.reflection_recovery import _encode
from s90_lanes.reflection_stages import StageReflection

# One global prefix, not one prefix per recipient. This commits to the order
# of interleavings, even if each speaker's own history would be unchanged.
_LIMIT = 256
_STOPPED = _LIMIT + 1
_WIDTH = 1 + sha256().digest_size
_SCHEMA = """CREATE TABLE review(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    clock INTEGER NOT NULL, announced INTEGER NOT NULL,
    positions BLOB NOT NULL, checksum BLOB NOT NULL)"""


def _roster(members):
    _require(type(members) is list and 2 <= len(members) <= 16, "invalid review roster")
    roster, streams, scope = {}, set(), None
    for item in members.copy():
        _require(type(item) is dict, "invalid review binding")
        binding = item.copy()
        _require(all(type(k) is str for k in binding)
                 and binding.keys() == {"stream", "agent", "audience", "scope"},
                 "invalid review binding")
        StageReflection(**binding)
        user, stream = binding["audience"], binding["stream"]
        identity = binding["agent"], binding["scope"]
        _require(user not in roster and stream not in streams and scope in (None, identity),
                 "duplicate or unrelated member")
        roster[user] = binding
        streams.add(stream)
        scope = identity
    return dict(sorted(roster.items()))


def _identity(creation, group, roster):
    return sha256(_encode(["heart.stage.journal.v1", _text(creation), _text(group), roster])).digest()


def _state(identity, clock, mark):
    high, positions = mark
    return (clock, high, positions, sha256(identity + _encode([clock, high]) + positions).digest())


def _observe(members, old, records, through):
    """Keep an independent suffix even on a rejected redelivery.

    References use local sequence numbers. A replacement that changes the
    recipient can change both local numberings. Do not attach an unseen
    suffix for either affected recipient to a different history.
    """
    high, positions = old
    announced = min(through, _STOPPED) if type(through) is int and through >= 0 else -1
    if type(records) is not list or len(records) > _LIMIT:
        return (_STOPPED, positions), None
    items = records.copy()
    high = max(high, announced, len(items))
    numbers = {name: i for i, name in enumerate(members)}
    changed, rows, tail = set(), [], bytearray()
    for i, item in enumerate(items):
        row = item.copy() if type(item) is dict else None
        if row is None or not _representable(row) or row.get("audience") not in numbers:
            # With no unseen position this cannot hide a new control. Keep
            # the old commitments, the announced length and the read clock.
            if len(items) * _WIDTH <= len(positions):
                return (high, positions), None
            return (_STOPPED, positions), None
        owner = numbers[row["audience"]]
        stamp = bytes([owner]) + sha256(_encode(row)).digest()
        offset = i * _WIDTH
        if offset < len(positions):
            if positions[offset:offset + _WIDTH] != stamp:
                changed.update((positions[offset], owner))
        elif owner in changed:
            return (_STOPPED, positions), None
        else:
            tail.extend(stamp)
        rows.append(row)
    complete = not changed and len(rows) == high == announced
    return (high, positions + tail), rows if complete else None


def provision(path, *, group, members):
    """Provision a new private file once. Never recreate it on recovery."""
    creation = uuid4().hex
    identity = _identity(creation, group, _roster(members))
    path = Path(path).absolute()
    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with _database(path) as db:
        db.execute(_SCHEMA)
        db.execute("INSERT INTO review VALUES (1,?,?,?,?)", _state(identity, 0, (0, b"")))
    return creation


def _project_group(roster, rows, audience, now):
    streams = {user: [] for user in roster}
    for row in rows:
        user = _text(row.get("audience"))
        _require(user in roster, "foreign journal member")
        streams[user].append(row)
    owners = {}
    for user, stream in streams.items():
        packet = StageReflection(**roster[user]).project(stream, through=len(stream), now_utc=now)
        for row in stream:
            if row["action"] == "observe":
                _require(owners.setdefault(row["root"], user) == user, "shared private receipt")
        if user == audience:
            selected = packet
    return selected


class StageJournal:
    """Every read first observes the complete or partial group-wide delivery."""

    def __init__(self, path, creation, *, group, members):
        self._path = Path(path).absolute()
        self._members = _roster(members)
        self._identity = _identity(creation, group, self._members)

    @contextmanager
    def _transaction(self):
        try:
            with _database(self._path) as db:
                _require([r[0] for r in db.execute("SELECT sql FROM sqlite_master")] == [_SCHEMA],
                         "unexpected review storage")
                saved = db.execute("SELECT * FROM review WHERE singleton=1").fetchone()
                _require(saved is not None, "missing review progress")
                clock, high, positions, _ = saved[1:]
                mark = high, positions
                _require(type(high) is int and 0 <= high <= _STOPPED
                         and type(positions) is bytes and len(positions) % _WIDTH == 0
                         and len(positions) <= min(high, _LIMIT) * _WIDTH
                         and all(i < len(self._members) for i in positions[::_WIDTH])
                         and saved[1:] == _state(self._identity, _timestamp(clock), mark),
                         "invalid review progress or binding")
                yield db, clock, mark
        except RecoveryError as error:
            raise ContractError("review storage unavailable") from error

    def project(self, records, *, through, audience, now_utc):
        _require(_text(audience) in self._members, "unknown review reader")
        _timestamp(now_utc)
        with self._transaction() as (db, clock, old):
            mark, rows = _observe(self._members, old, records, through)
            cutoff = max(clock, now_utc)
            if mark != old or cutoff != clock:
                db.execute("UPDATE review SET clock=?, announced=?, positions=?, checksum=?",
                           _state(self._identity, cutoff, mark))
        _require(rows is not None and cutoff == now_utc, "incomplete or stale review journal")
        packet = _project_group(self._members, rows, audience, now_utc)
        with self._transaction() as (_, current, latest):
            _require((current, latest) == (cutoff, mark), "superseded review read")
        return packet
