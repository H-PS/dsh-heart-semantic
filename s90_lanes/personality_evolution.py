"""Host-reviewed personality evolution candidates with immutable rollback."""
from __future__ import annotations

from hashlib import sha256
import json
from threading import Lock

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _timestamp
from s90_lanes.integration.views import _freeze


_EVIDENCE_FIELDS = {
    "id", "scope", "actor", "audience", "context", "trait", "value",
    "at_utc", "expires_utc", "status", "source_kind", "source_id",
}
_TRAITS = {"tone": {"warm", "plain", "direct"},
           "length": {"brief", "normal", "detailed"}}
_SOURCE_KINDS = {"feedback", "review"}
_MIN_SPAN = 86400


def _require(condition, reason):
    if not condition:
        raise ContractError(reason)


def _id(value, reason="invalid identifier"):
    _require(type(value) is str and 1 <= len(value) <= 96 and value.strip() == value
             and all(char.isalnum() or char in "_.:-" for char in value), reason)
    return value


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value):
    return sha256(_canonical(value).encode("utf-8")).hexdigest()


def _evidence(row, binding, now):
    _require(type(row) is dict and set(row) == _EVIDENCE_FIELDS, "invalid evolution evidence")
    row = row.copy()
    for key in _EVIDENCE_FIELDS - {"at_utc", "expires_utc"}:
        _id(row[key])
    _require(all(row[k] == v for k, v in binding.items()), "evolution evidence binding mismatch")
    _require(row["trait"] in _TRAITS and row["value"] in _TRAITS[row["trait"]],
             "unsupported personality trait value")
    _require(_timestamp(row["at_utc"]) <= now < _timestamp(row["expires_utc"])
             and row["status"] == "confirmed",
             "invalid evolution evidence status or time")
    _require(row["source_kind"] in _SOURCE_KINDS, "invalid evolution source kind")
    return row


def _stable(rows):
    # A widest pair of different contexts must include a time endpoint.
    first = min(rows, key=lambda r: r["at_utc"])
    last = max(rows, key=lambda r: r["at_utc"])
    return any(row["context"] != end["context"]
               and abs(row["at_utc"] - end["at_utc"]) >= _MIN_SPAN
               for end in (first, last) for row in rows)


class PersonalityEvolution:
    """One host-attested identity, authoritative source roots and trusted UTC.

    Source IDs refer to original evidence, including for a derived review. The
    caller authenticates principals and supplies invalidations. The initial
    edition is a trusted baseline independent of all later proposals.
    """

    def __init__(self, *, scope, actor, audience, reviewer, initial_traits,
                 edition="edition-1", revision=1):
        self._binding = dict(scope=_id(scope), actor=_id(actor), audience=_id(audience))
        self._reviewer = _id(reviewer)
        _require(actor != reviewer, "actor cannot be reviewer")
        _require(type(initial_traits) is dict and set(initial_traits) == set(_TRAITS),
                 "invalid initial personality traits")
        for trait, value in initial_traits.items():
            _require(_id(value) in _TRAITS[trait], "unsupported initial personality trait")
        _id(edition)
        _require(type(revision) is int and 0 < revision < 2**53
                 and (not edition.startswith("edition-") or edition == f"edition-{revision}"),
                 "invalid initial revision")
        self._current = dict(edition=edition, revision=revision, traits=dict(initial_traits),
                             origin="personality.published", rollback_of=None, parent=None)
        self._editions = {edition: self._current.copy()}
        self._seed = dict(self._binding, reviewer=reviewer, edition=edition,
                          revision=revision, initial_traits=dict(initial_traits))
        self._commands = []
        self._timeline = []
        self._proposals = {}
        self._latest_review = {}
        self._reviews = {}
        self._rows = {}
        self._sources = {}
        self._retired = {}
        self._invalid = set()
        self._rolled_back_at = {}
        self._now = 0
        self._lock = Lock()

    def _record(self, action, **fields):
        self._commands.append(dict(at=self._now, action=action, **fields))

    def _event(self, kind):
        self._timeline.append(dict(at=self._now, kind=kind, version=self._current["revision"],
                                   evidence=len(self._commands)))

    def propose(self, evidence, *, audience, now_utc):
        """Create pending candidates only after independent cross-context evidence."""
        _timestamp(now_utc)
        _require(_id(audience) == self._binding["audience"], "wrong audience")
        _require(type(evidence) is list and 1 <= len(evidence) <= 64, "invalid evidence batch")
        batch = [row.copy() if type(row) is dict else None for row in evidence]
        with self._lock:
            # A known, exact withdrawal is a separate control even if a later
            # confirmation is malformed. Never infer a withdrawal from a partial row.
            revoked, confirmations = set(), []
            for row in batch:
                if row and row.get("status") == "withdrawn" and type(row.get("id")) is str:
                    old = self._rows.get(row["id"])
                    if (old and type(row.get("at_utc")) is int and type(row.get("expires_utc")) is int
                            and row == dict(old, status="withdrawn")):
                        revoked.add(old["source_id"])
                        continue
                confirmations.append(row)
            self._advance(now_utc, revoked)
            checked = [_evidence(row, self._binding, now_utc) for row in confirmations]
            incoming = {r["id"]: r for r in checked}
            sources = {r["source_id"]: r["id"] for r in checked}
            _require(len(incoming) == len(sources) == len(checked), "duplicate evidence or source")
            _require(not self._retired.keys() & sources.keys(), "retired evolution evidence")
            for key, row in incoming.items():
                _require(self._rows.get(key, row) == row and self._sources.get(row["source_id"], key) == key,
                         "changed evidence or source alias")
            history = self._rows | incoming
            pending = []
            updates = {}
            for trait in sorted({r["trait"] for r in checked}):
                proposal = self._candidate(trait, history, now_utc)
                if proposal and proposal["id"] in self._latest_review:
                    proposal = self._proposals[self._latest_review[proposal["id"]]]
                for key, old in self._proposals.items():
                    if (old["trait"] == trait and old["status"] in ("pending_review", "approved")
                            and (not proposal or key != proposal["id"])):
                        updates[key] = dict(old, status="superseded")
                if proposal:
                    key = proposal["id"]
                    prior = self._proposals.get(key)
                    if prior is None:
                        updates[key] = proposal
                        pending.append(proposal)
                    elif prior["status"] == "pending_review":
                        pending.append(prior)
            # Commit all axes together, only after every group passed validation.
            if updates or len(history) != len(self._rows):
                self._record("propose", rows=[incoming[k] for k in sorted(incoming)])
                for key, candidate in updates.items():
                    self._event("candidate" if candidate["status"] == "pending_review" else "retire")
            self._rows = history
            self._sources.update(sources)
            self._proposals.update(updates)
            return _freeze(dict(schema="heart.personality.evolution.candidates.v1",
                                candidates=pending, retired_sources=sorted(revoked),
                                published=False, reality_write=False))

    def _candidate(self, trait, history, now):
        rows = sorted((r for r in history.values() if r["trait"] == trait
                       and r["at_utc"] > self._rolled_back_at.get(trait, -1)
                       and r["source_id"] not in self._retired),
                      key=lambda r: r["id"])
        contexts = {r["context"] for r in rows}
        if len({r["value"] for r in rows}) != 1 or len(rows) < 2:
            return None
        _require(len(contexts) >= 2, "personality change needs independent contexts")
        value = rows[0]["value"]
        if self._current["traits"][trait] == value or not _stable(rows):
            return None
        key = _digest(dict(base=self._current, reviewer=self._reviewer, rows=rows))
        return dict(id="proposal:" + key, status="pending_review", at_utc=now,
                    base=self._current["edition"], trait=trait, value=value,
                    evidence=tuple(r["id"] for r in rows), contexts=tuple(sorted(contexts)),
                    sources=tuple(sorted(r["source_id"] for r in rows)), published=False)

    def reconsider(self, proposal_id, *, reviewer, at_utc):
        """Request a new review after a temporary change in support has ended.

        Recheck the complete axis and the base edition. A rejected, withdrawn
        or already replaced review can never start another review here.
        """
        _id(proposal_id)
        _require(_id(reviewer) == self._reviewer, "wrong reviewer")
        with self._lock:
            self._advance(_timestamp(at_utc))
            old = self._proposals.get(proposal_id)
            _require(old and old["status"] == "superseded" and old["base"] == self._current["edition"],
                     "proposal not eligible for reconsideration")
            candidate = self._candidate(old["trait"], self._rows, at_utc)
            _require(candidate, "no stable evidence for reconsideration")
            original = candidate["id"]
            _require(self._latest_review.get(original, original) == proposal_id,
                     "different evidence or newer review")
            # Each attempt names its predecessor even when timestamps coincide.
            key = "proposal:" + _digest(dict(reconsidered_from=proposal_id, at_utc=at_utc))
            pending = dict(candidate, id=key, reconsidered_from=proposal_id)
            self._latest_review[original] = key
            self._proposals[key] = pending
            self._record("reconsider", proposal=proposal_id)
            self._event("candidate")
            return _freeze(pending)

    def review(self, proposal_id, *, reviewer, decision, at_utc):
        _id(proposal_id)
        _require(_id(reviewer) == self._reviewer, "wrong reviewer")
        _timestamp(at_utc)
        _require(_id(decision) in ("approve", "reject"), "invalid evolution review")
        with self._lock:
            self._advance(at_utc)
            proposal = self._proposals.get(proposal_id)
            _require(proposal and proposal["base"] == self._current["edition"]
                     and proposal["status"] == "pending_review",
                     "proposal is not pending review")
            review = dict(proposal=proposal_id, reviewer=reviewer, decision=decision, at_utc=at_utc)
            self._reviews[proposal_id] = review
            self._proposals[proposal_id] = dict(proposal, status="approved" if decision == "approve" else "rejected")
            self._record("review", proposal=proposal_id, decision=decision)
            self._event("review")
            return _freeze(review)

    def publish(self, proposal_id, *, at_utc):
        _id(proposal_id)
        _timestamp(at_utc)
        with self._lock:
            self._advance(at_utc)
            proposal = self._proposals.get(proposal_id)
            review = self._reviews.get(proposal_id)
            _require(proposal and review and review["decision"] == "approve"
                     and proposal["status"] == "approved", "approved review required")
            _require(proposal["base"] == self._current["edition"], "stale evolution base")
            traits = dict(self._current["traits"], **{proposal["trait"]: proposal["value"]})
            self._record("publish", proposal=proposal_id)
            return self._append(self._current, traits, proposal=proposal_id)

    def rollback(self, edition, *, reviewer, at_utc):
        _id(edition)
        _require(_id(reviewer) == self._reviewer, "wrong reviewer")
        _timestamp(at_utc)
        with self._lock:
            self._advance(at_utc)
            target = self._current["parent"]
            while target and target != edition:
                target = self._editions[target]["parent"]
            _require(target and target not in self._invalid
                     and target != self._current.get("rollback_to"), "invalid rollback edition")
            self._record("rollback", target=target)
            return self._append(self._editions[target], reviewer=reviewer)

    def _append(self, parent, traits=None, *, proposal=None, reviewer=None):
        revision = self._current["revision"] + 1
        edition = f"edition-{revision}"
        item = dict(edition=edition, revision=revision, parent=parent["edition"],
                    origin="personality.published", at_utc=self._now)
        if proposal:
            item.update(traits=traits, proposal=proposal, rollback_of=None)
            self._proposals[proposal] = dict(self._proposals[proposal], status="published",
                                             published=True, edition=edition)
        else:
            # An abandoned axis needs new history. Preserve unrelated support.
            node = self._current
            while node["edition"] != parent["edition"]:
                if "proposal" in node:
                    trait = self._proposals[node["proposal"]]["trait"]
                    self._rolled_back_at[trait] = self._now
                node = self._editions[node["parent"]]
            item.update(traits=dict(parent["traits"]), rollback_of=self._current["edition"],
                        rollback_to=parent["edition"], reviewer=reviewer,
                        reason="manual" if reviewer else "support_retired")
        self._editions[edition] = self._current = item
        self._event("publish" if proposal else "rollback")
        for key, candidate in self._proposals.items():
            if candidate["status"] in ("pending_review", "approved"):
                self._proposals[key] = dict(candidate, status="superseded")
                self._event("retire")
        return _freeze(item)

    def withdraw(self, source_id, *, reviewer, at_utc):
        """Tombstone a source independently of any subsequent proposal batch."""
        _require(_id(reviewer) == self._reviewer, "wrong reviewer")
        with self._lock:
            self._advance(_timestamp(at_utc), {_id(source_id)})
            return _freeze(self._retired[source_id])

    def _advance(self, now, withdrawn=()):
        _require(now >= self._now, "clock regression")
        self._now = now
        expired = {r["source_id"] for r in self._rows.values() if r["expires_utc"] <= now}
        retired = expired.union(withdrawn).difference(self._retired)
        if not retired:
            return
        self._record("retire", withdrawn=sorted(retired.intersection(withdrawn)))
        self._event("retire")
        for source in sorted(retired):
            self._retired[source] = dict(source_id=source, at_utc=now,
                                         reason="withdrawn" if source in withdrawn else "expired")
        for key, candidate in self._proposals.items():
            if retired.intersection(candidate["sources"]):
                self._proposals[key] = dict(candidate, status="retired")
        # Insertion order is topological. Rollbacks inherit only their chosen
        # ancestor, never the abandoned edition recorded by rollback_of.
        for key, edition in self._editions.items():
            proposal = self._proposals.get(edition.get("proposal"))
            if edition["parent"] in self._invalid or (proposal and proposal["status"] == "retired"):
                self._invalid.add(key)
        ancestor = self._current
        while ancestor["edition"] in self._invalid:
            ancestor = self._editions[ancestor["parent"]]
        if ancestor is not self._current:
            self._append(ancestor)

    def timeline(self, *, now_utc):
        """Expose only numeric journal references and stages to the UI."""
        with self._lock:
            self._advance(_timestamp(now_utc))
            return _freeze(self._timeline[-256:])

    def checkpoint(self):
        """Private bytes. The host pins the latest digest outside this log."""
        with self._lock:
            return _canonical(dict(schema="heart.evolution.log.v1", initial=self._seed,
                                   commands=self._commands, through=self._now)).encode("utf-8")

    @classmethod
    def restore(cls, raw, *, scope, actor, audience, reviewer, expected_sha256, now_utc):
        """Re-execute a pinned single-writer prefix using the ordinary contract."""
        ledger = cls._restore_pinned(raw, scope=scope, actor=actor, audience=audience,
                                     reviewer=reviewer, expected_sha256=expected_sha256)
        ledger._advance(_timestamp(now_utc))
        return ledger

    @classmethod
    def _restore_pinned(cls, raw, *, scope, actor, audience, reviewer, expected_sha256):
        """Replay exactly the committed commands, before observing elapsed expiry."""
        _require(type(raw) is bytes and type(expected_sha256) is str
                 and sha256(raw).hexdigest() == expected_sha256, "wrong evolution checkpoint")
        expected = dict(scope=_id(scope), actor=_id(actor), audience=_id(audience), reviewer=_id(reviewer))
        try:
            data = json.loads(raw)
            seed = data["initial"]
            _require(data["schema"] == "heart.evolution.log.v1"
                     and all(seed[k] == v for k, v in expected.items()), "wrong evolution binding")
            ledger = cls(**seed)
            for cmd in data["commands"]:
                at, action = _timestamp(cmd["at"]), cmd["action"]
                if action == "propose":
                    ledger.propose(cmd["rows"], audience=audience, now_utc=at)
                elif action == "reconsider":
                    ledger.reconsider(cmd["proposal"], reviewer=reviewer, at_utc=at)
                elif action == "review":
                    ledger.review(cmd["proposal"], reviewer=reviewer, decision=cmd["decision"], at_utc=at)
                elif action == "publish":
                    ledger.publish(cmd["proposal"], at_utc=at)
                elif action == "rollback":
                    ledger.rollback(cmd["target"], reviewer=reviewer, at_utc=at)
                elif action == "retire":
                    ledger._advance(at, {_id(s) for s in cmd["withdrawn"]})
                else:
                    raise ContractError("unknown evolution action")
            ledger._advance(_timestamp(data["through"]))
            _require(ledger.checkpoint() == raw, "noncanonical evolution history")
            return ledger
        except ContractError:
            raise
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            raise ContractError("invalid evolution checkpoint") from exc

    def snapshot(self, *, now_utc=None):
        """Read as of the last observed host time, or advance to an explicit time."""
        with self._lock:
            if now_utc is not None:
                self._advance(_timestamp(now_utc))
            return _freeze(dict(schema="heart.personality.evolution.v1",
                                current=self._current, editions=tuple(self._editions.values()),
                                retired_editions=[k for k in self._editions if k in self._invalid],
                                retirements=tuple(self._retired.values()),
                                proposals=tuple(self._proposals.values()),
                                reviews=tuple(self._reviews.values())))
