"""Opt-in paired simulation journal with conflict checks before either commit.

Use two distinct privately managed files. The local writer stays locked across
the independent host commit. A crash in that interval can still consume a
number. The host must still be protected from rollback, including joint loss.
"""
from .api import _check
from .recorded import _number
from .reserved import HostReservedJournal, UNRESOLVED


class OrderedJournal(HostReservedJournal):
    __slots__ = ()

    def _reserve(self, owner, operation):
        with self._connection(write=True) as db:
            # An already used local number must never recreate a missing host
            # claim, even for the same owner. Stage it under BEGIN IMMEDIATE.
            inserted = db.execute(
                "INSERT INTO attempts(owner,operation) VALUES (?,?) ON CONFLICT(operation) DO NOTHING",
                (_number(owner), _number(operation)))
            _check(inserted.rowcount == 1, "operation already reserved")
            _check(self._row(db, owner, operation) == (None, None), "invalid reservation")
            # Host rejection unwinds this local transaction. The local commit
            # follows the host commit and both precede the simulated attempt.
            self._host._reserve(owner, operation)

    def read(self, owner, operation):
        result = super().read(owner, operation)
        if result == UNRESOLVED:
            # A host-only reservation is possible after a crash, but cannot
            # identify a local operation recorded for somebody else.
            with self._connection() as db:
                conflict = db.execute(
                    "SELECT 1 FROM attempts WHERE operation=? AND owner<>?",
                    (_number(operation), _number(owner))).fetchone()
                if conflict:
                    return None
        return result
