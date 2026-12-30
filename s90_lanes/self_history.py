"""Opt-in recovery of a complete Self Model log across bounded generations.

One host writer attests all rows and the current UTC clock. It advances a separate
latest digest atomically before consuming a view. The digest is a consistency
check, not a substitute for checking the host, identities, or execution evidence.
"""
from hashlib import sha256
import json

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _timestamp
from s90_lanes.self_model import MAX_EVENTS, SelfModel, _Projection, _check, _match

MAX_GENERATIONS = 4
SCHEMA = "heart.self.history.v1"


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _lengths(through):
    _match(type(through) is list and 1 <= len(through) <= MAX_GENERATIONS, "invalid generation count")
    lengths = through.copy()
    _match(all(type(n) is int and 0 <= n <= MAX_EVENTS for n in lengths)
           and (lengths == [0] or all(lengths)), "invalid generation lengths")
    return lengths


def _authenticate(raw, expected):
    _match(type(raw) is bytes and 0 < len(raw) <= 512 and type(expected) is str
           and expected == sha256(raw).hexdigest(), "unexpected self history checkpoint")


class SelfHistory:
    """Use global sequence numbers. Sealed generations remain part of every replay."""

    def __init__(self, **binding):
        self._binding = SelfModel(**binding)._binding

    def _replay(self, generations, through, now):
        lengths = _lengths(through)
        _timestamp(now)
        _match(type(generations) is list and len(generations) == len(lengths),
               "incomplete generation list")
        state = _Projection()
        pages = []
        seq, previous_time = 0, 0
        for page, n in zip(generations.copy(), lengths, strict=True):
            _match(type(page) is list and len(page) == n, "incomplete generation")
            rows = []
            for raw in page.copy():
                _match(type(raw) is dict and all(type(key) is str for key in raw),
                       "invalid self history row")
                seq += 1
                row = _check(raw, self._binding, seq, previous_time, now)
                state.apply(row)
                previous_time = row["at_utc"]
                rows.append(row)
            pages.append(rows)
        return state, pages

    def _receipt(self, pages, now):
        digest = sha256(_encode(self._binding))
        for page in pages:
            digest.update(_encode(page))
        return _encode(dict(schema=SCHEMA, through=list(map(len, pages)),
                            as_of_utc=now, prefix_sha256=digest.hexdigest()))

    def checkpoint(self, generations, *, through, now_utc, previous, expected_sha256):
        """Prepare a digest without publishing a view. Only the first seal has no predecessor."""
        if previous is None:
            _match(expected_sha256 is None, "missing previous checkpoint")
        else:
            _authenticate(previous, expected_sha256)
            try:
                saved = json.loads(previous)
                lengths = _lengths(saved["through"])
                then = _timestamp(saved["as_of_utc"])
            except (KeyError, TypeError, ValueError, RecursionError) as exc:
                raise ContractError("invalid self history checkpoint") from exc
            _match(then <= _timestamp(now_utc), "self history clock regression")

        _, pages = self._replay(generations, through, now_utc)
        if previous is not None:
            last = len(lengths) - 1
            _match(len(pages) >= len(lengths) and list(map(len, pages[:last])) == lengths[:last]
                   and len(pages[last]) >= lengths[last], "missing or repartitioned history")
            prefix = pages[:last] + [pages[last][:lengths[last]]]
            _match(not prefix[-1] or prefix[-1][-1]["at_utc"] <= then, "event after saved cutoff")
            _match(self._receipt(prefix, then) == previous, "changed self history or binding")
        return self._receipt(pages, now_utc)

    def project(self, generations, *, through, now_utc, checkpoint, latest):
        """Only release the exact snapshot still current at the final host read."""
        _match(callable(latest), "missing independent latest digest")
        _authenticate(checkpoint, latest())
        state, pages = self._replay(generations, through, now_utc)
        _match(self._receipt(pages, now_utc) == checkpoint, "uncommitted self history")
        view = state.view(self._binding, now_utc)
        _authenticate(checkpoint, latest())
        return view
