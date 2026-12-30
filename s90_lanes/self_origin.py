"""Optional host-supplied origin checks for complete Self Model histories.

A trusted host atomically reads a current checkpoint digest, a monotone edition
and the complete provenance for that checkpoint. Names here are opaque IDs,
never inferred from text. This read-only projection cannot authorize a call.
"""
from typing import NamedTuple

from s90_lanes.affect.api import _text
from s90_lanes.self_history import MAX_GENERATIONS, SelfHistory, _authenticate
from s90_lanes.self_model import MAX_EVENTS, _match

_LIMIT = MAX_GENERATIONS * MAX_EVENTS


class Origins(NamedTuple):
    digest: str
    edition: int
    principals: tuple[tuple[str, str], ...]
    observations: tuple[tuple[str, tuple[str, ...]], ...]


def _table(entries, *, roots):
    _match(type(entries) is tuple and len(entries) <= _LIMIT + (0 if roots else 3),
           "invalid origin table")
    table = {}
    for pair in entries:
        _match(type(pair) is tuple and len(pair) == 2, "invalid origin entry")
        key, value = pair
        _match(_text(key) not in table, "duplicate origin entry")
        if roots:
            _match(type(value) is tuple and 1 <= len(value) <= 16, "invalid observation lineage")
            table[key] = frozenset(map(_text, value))
            _match(len(table[key]) == len(value), "duplicate observation root")
        else:
            table[key] = _text(value)
    return table


def _read(checkpoint, latest):
    stamp = latest()
    _match(type(stamp) is Origins and type(stamp.edition) is int and stamp.edition > 0,
           "invalid origin edition")
    _authenticate(checkpoint, stamp.digest)
    return (stamp.edition, _table(stamp.principals, roots=False),
            _table(stamp.observations, roots=True))


class OriginHistory(SelfHistory):
    """Require a fresh independent origin table on both sides of each read."""

    def _check_principals(self, rows, principals):
        protected = {self._binding[key] for key in ("agent", "audience", "provider")}
        expected = protected | {row["issuer"] for row in rows if "issuer" in row}
        _match(principals.keys() == expected, "incomplete principal table")
        _match(principals[self._binding["agent"]] != principals[self._binding["audience"]],
               "agent and audience resolve to the same principal")
        blocked = {principals[name] for name in protected}
        executors, verifiers = {}, {}
        for row in rows:
            if "issuer" not in row:
                continue
            issuer = row["issuer"]
            person = principals[issuer]
            _match(person not in blocked, "reserved receipt principal")
            op = row["operation"]
            if row["kind"] == "result":
                executors[op] = person
            else:
                _match(person != executors[op], "executor verified its own result")
                # Replay has already applied the same-name unknown-to-final rule.
                _match(verifiers.setdefault((op, person), issuer) == issuer,
                       "verifier returned under a second name")

    def _check_observations(self, rows, roots):
        _match(roots.keys() == {row["evidence"] for row in rows if "evidence" in row},
               "incomplete observation table")
        other, verified = set(), set()
        for row in rows:
            if "evidence" not in row:
                continue
            lineage = roots[row["evidence"]]
            if row["kind"] == "verify":
                _match(verified.isdisjoint(lineage), "observation used more than once")
                verified.update(lineage)
            else:
                other.update(lineage)
        _match(verified.isdisjoint(other), "verification shares an observation root")

    def project(self, generations, *, through, now_utc, checkpoint, latest):
        _match(callable(latest), "missing independent origin reader")
        before = _read(checkpoint, latest)
        state, pages = self._replay(generations, through, now_utc)
        _match(self._receipt(pages, now_utc) == checkpoint, "uncommitted self history")
        rows = state.rows.values()
        self._check_principals(rows, before[1])
        self._check_observations(rows, before[2])
        view = state.view(self._binding, now_utc)
        _match(_read(checkpoint, latest) == before, "origins changed while reading")
        return view
