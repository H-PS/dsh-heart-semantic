"""Opt-in delivery of dense feedback to the single-writer review ledger."""

from s90_lanes.evolution_feedback import _ReviewedBook
from s90_lanes.indexed_evolution import IndexedFeedbackEvolution

_BATCH = 64


class _BatchedBook(_ReviewedBook):
    """Private to one projection. Only _sync can supply verified support."""

    _staging = False

    def _candidate(self, trait, history, now):
        if self._staging:
            return None
        return super()._candidate(trait, history, now)

    def _delivery(self, evidence):
        # The ledger retains earlier confirmations and builds candidates from
        # the entire active history. Never skip a changed or retired source.
        pending = [row for row in evidence if self._rows.get(row["id"]) != row
                   or row["source_id"] in self._retired]
        # Even unchanged membership can have a new objection or its undo.
        return pending or evidence[-1:]

    def propose(self, evidence, *, audience, now_utc):
        # The projection lock covers all chunks of this one axis. _sync has
        # already processed withdrawals and checked the independent pair.
        send = super().propose
        if len(evidence) <= _BATCH:
            return send(evidence, audience=audience, now_utc=now_utc)
        pending = self._delivery(evidence)
        # A second independent root can arrive after a long single-root run.
        # Stage earlier chunks at this same instant without testing stability
        # or emitting a proposal for an incomplete observation.
        if len(pending) > _BATCH:
            self._staging = True
            try:
                while len(pending) > _BATCH:
                    send(pending[:_BATCH], audience=audience, now_utc=now_utc)
                    pending = pending[_BATCH:]
            finally:
                self._staging = False
        return send(pending, audience=audience, now_utc=now_utc)


class BatchedFeedbackEvolution(IndexedFeedbackEvolution):
    """Keep the 256-record journal and the 64-row ledger call limit."""

    def __init__(self, **binding):
        super().__init__(**binding)
        # Reuse only the checked initialization of the still-empty ledger.
        self._book = _BatchedBook(**self._book._seed)
