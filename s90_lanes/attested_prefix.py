"""Watermark and rewrite checks for single-writer host logs with scalar fields."""
from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _timestamp


class AttestedPrefix:
    """Validate even incomplete deliveries. Only a complete read may return a view.

    The caller's replay must check all scalar types and references, and have no
    effects. A malformed extension requires recovery from a trusted host log.
    A missing suffix can be supplied without replacing the observed prefix.
    """

    def __init__(self, limit=256):
        self._rows = []
        self._now = self._through = 0
        self._limit = limit
        self._failed = False

    def invalidate(self):
        """The caller detected an inconsistent host stream after replay."""
        self._failed = True

    def read(self, records, *, through, now_utc, replay):
        if self._failed:
            raise ContractError("rejected stream tail")
        if type(through) is not int or through < self._through:
            # An old delivery can be ignored only if it carries no unseen tail.
            # The announced watermark can be ahead of the rows already seen.
            if type(records) is list and len(records) > len(self._rows):
                self.invalidate()
            # The trusted read clock is independent of the stale delivery.
            self._now = max(self._now, _timestamp(now_utc))
            raise ContractError("stream regression")
        self._through = through
        extends = through > len(self._rows)
        try:
            if _timestamp(now_utc) < self._now:
                raise ContractError("clock regression")
            self._now = now_utc
            if type(records) is not list or len(records) > through or through > self._limit:
                raise ContractError("invalid or exhausted stream")
            rows = []
            for item in records.copy():
                if type(item) is not dict:
                    raise ContractError("expected an attested record")
                rows.append(item.copy())
            # Replay verifies exact types, including booleans on redelivery.
            result = replay(rows)
            if any(a != b for a, b in zip(rows, self._rows)):
                raise ContractError("rewritten history")
            if len(rows) > len(self._rows):
                self._rows = rows
        except ContractError:
            if extends or (type(records) is list and len(records) > through):
                self.invalidate()
            raise
        if len(rows) != through:
            raise ContractError("incomplete stream")
        return result
