"""Opt-in separation of a hypothetical recombination from its association.

The trusted worker still owns the snapshot, polarity grouping, limits, and
consumption gate. Only the recombination request can change before projection.
"""
from s90_lanes.dream_worker import DreamWorker


def _contrast(events, requests):
    """Keep a planner's first source and prefer its original second source.

    The second event already has the highest priority among peers of that
    polarity. If even its time matches, look for the next distinct observation
    in the same order. A new predicate alone is not a change of subject/time.
    """
    for index, request in enumerate(requests):
        if request["kind"] != "recombination":
            continue
        first, second = request["sources"]
        rows = {row["id"]: row for row in events}
        left, right = rows[first], rows[second]
        if left["subject"] != right["subject"]:
            return requests
        if left["at_utc"] == right["at_utc"]:
            choices = (r for r in events
                       if r["state"] == "active" and r["polarity"] == left["polarity"]
                       and (r["subject"] != left["subject"] or r["at_utc"] != left["at_utc"]))
            right = min(choices, key=lambda r: (-r["at_utc"], r["id"]), default=None)
            if right is None:
                return requests
        # Change exactly one dimension. The projector binds both versions and
        # predicates to these sources and enforces the original reality rules.
        when = right["at_utc"] if right["subject"] == left["subject"] else left["at_utc"]
        changed = dict(request, sources=[first, right["id"]], subject=right["subject"], at_utc=when)
        return requests[:index] + [changed] + requests[index + 1:]
    return requests


class _ContrastProjection:
    def __init__(self, session):
        self._session = session

    def project(self, events, requests, *, now_utc):
        return self._session.project(events, _contrast(events, requests), now_utc=now_utc)


class ContrastDreamWorker(DreamWorker):
    """Use the standard background worker with an adjusted projection input."""

    def __init__(self, *, scope, actor, clock, limit=6):
        super().__init__(scope=scope, actor=actor, clock=clock, limit=limit)
        self._session = _ContrastProjection(self._session)
