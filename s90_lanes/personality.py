"""One published voice, host-reviewed preferences and message-local expression.

The host owns publication, review and occasion classification. Decisions have
no free-text field. The profile journal stays private to the read-only PAS.
"""
from __future__ import annotations

from hashlib import sha256
import json
from threading import Lock

from s90_integrated.schema import ContractError
from s90_lanes.affect import PasSession
from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.attested_prefix import AttestedPrefix
from s90_lanes.integration.focus import _journal, _records
from s90_lanes.integration.views import _freeze

_BINDING = {"scope", "agent", "audience", "edition", "revision"}
_COMMON = _BINDING | {"seq", "at_utc", "action"}
_FIELDS = {
    "review": {"occasion", "tone", "length", "expires_utc"},
    "correct": {"review", "occasion", "tone", "length", "expires_utc"},
    "revoke": {"review"},
    "turn": {"occasion", "tone", "length", "expires_utc", "id", "version"},
    "retire": set(),
}
_AXES = ("tone", "length")
_SCHEMA = "heart.personality.checkpoint.v1"
_MAX_BYTES = 10 * 1024 * 1024


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode()


def _require(test, reason):
    if not test:
        raise ContractError(reason)


def _positive(value):
    _require(type(value) is int and value > 0, "expected positive revision")
    return value


def _same_decisions(rows, decisions):
    # Replay admits scalar values only. Python equality alone aliases True and 1.
    return len(rows) == len(decisions) and all(
        type(current) is dict and current.keys() == row.keys()
        and all(type(current[key]) is type(value) and current[key] == value
                for key, value in row.items())
        for row, current in zip(rows, decisions))


class PersonalitySession:
    """Single edition and audience. Supply complete authoritative prefixes on every read.

    A review replaces the entire occasion. A correction replaces only the
    named review's specified axes. Revocation clears its remaining axes.
    Neither expiry nor revocation can uncover a displaced value.
    """

    def __init__(self, *, scope, agent, audience, publication, zone, tokenizer, count_tokens,
                 budget_tokens, budget_utf16=256):
        self._identity = dict(scope=_text(scope), agent=_text(agent), audience=_text(audience))
        _require(type(publication) is dict and publication.keys() == _BINDING |
                 {"basis", "styles", "at_utc", "expires_utc", "origin"}, "invalid publication")
        p = publication.copy()
        _require(_text(p["origin"]) == "personality.published"
                 and all(_text(p[k]) == v for k, v in self._identity.items()), "wrong publication")
        self._binding = dict(self._identity, edition=_text(p["edition"]), revision=_positive(p["revision"]))
        self._basis = _text(p["basis"])
        self._start, self._end = _timestamp(p["at_utc"]), _timestamp(p["expires_utc"])
        _require(self._start < self._end, "empty edition interval")
        self._styles, self._defaults = {}, {}
        p["styles"] = list(_records(p["styles"], 1, 128))
        for item in p["styles"]:
            _require(item.keys() == {"occasion", "tone", "length", "expression", "default"}
                     and type(item["default"]) is bool, "invalid published variant")
            key = tuple(_text(item[k]) for k in ("occasion", *_AXES))
            _require(key not in self._styles, "duplicate style")
            self._styles[key] = _text(self._basis + "\n" + _text(item["expression"]))
            if item["default"]:
                _require(key[0] not in self._defaults, "ambiguous occasion default")
                self._defaults[key[0]] = key[1:]
        _require(self._defaults.keys() == {k[0] for k in self._styles}, "missing occasion default")
        self._session = PasSession(scope=scope, agent=agent, self_speaker=audience, zone=zone,
                                   tokenizer=tokenizer, count_tokens=count_tokens,
                                   budget_tokens=budget_tokens, budget_utf16=budget_utf16)
        self._prefix = AttestedPrefix()
        self._lock = Lock()
        self._publication = p
        self._settings = dict(zone=zone, tokenizer=tokenizer, budget_tokens=budget_tokens,
                              budget_utf16=budget_utf16)
        self._committed = None

    def checkpoint(self):
        """Private publication and receipts. The host must pin the latest digest separately."""
        if not self._lock.acquire(blocking=False):
            raise ContractError("serialize personality reads")
        try:
            _require(self._committed is not None, "incomplete personality delivery")
            rows, now = self._committed
            raw = _encode(dict(schema=_SCHEMA, publication=self._publication, settings=self._settings,
                               through=len(rows), now=now, decisions=sha256(_encode(rows)).hexdigest(),
                               pas=self._session._checkpoint()))
            _require(len(raw) <= _MAX_BYTES, "oversize personality checkpoint")
            return raw
        finally:
            self._lock.release()

    @classmethod
    def restore(cls, raw, *, expected_sha256, scope, agent, audience, edition, revision,
                messages, activities, decisions, through, now_utc, zone, tokenizer,
                count_tokens, budget_tokens, budget_utf16=256):
        """Resume a complete, pinned delivery in the same monotonic clock domain."""
        _require(type(raw) is bytes and 0 < len(raw) <= _MAX_BYTES and type(expected_sha256) is str
                 and sha256(raw).hexdigest() == expected_sha256, "wrong personality checkpoint")
        try:
            state = json.loads(raw)
            _require(type(state) is dict and state.keys() ==
                     {"schema", "publication", "settings", "through", "now", "decisions", "pas"}
                     and state["schema"] == _SCHEMA and _encode(state) == raw,
                     "invalid personality checkpoint")
            now = _timestamp(state["now"])
            _require(_timestamp(now_utc) >= now, "personality clock regression")
            _require(type(state["through"]) is int and state["through"] == through,
                     "wrong decision watermark")
            live = cls(scope=scope, agent=agent, audience=audience, publication=state["publication"],
                       zone=zone, tokenizer=tokenizer, count_tokens=count_tokens,
                       budget_tokens=budget_tokens, budget_utf16=budget_utf16)
            _require(live._binding["edition"] == _text(edition)
                     and live._binding["revision"] == _positive(revision)
                     and _encode(live._settings) == _encode(state["settings"]), "wrong edition or settings")
            rows, profiles, selected = live._prefix.read(
                decisions, through=through, now_utc=now_utc, replay=lambda rows: live._replay(rows, now))
            _require(sha256(_encode(rows)).hexdigest() == state["decisions"], "changed decision prefix")
            live._resolve(messages, rows, selected)
            live._session._resume(state["pas"], messages=messages, activities=activities,
                                  profiles=profiles, now=now, budget_utf16=budget_utf16)
            live._committed = rows, now_utc
            return live
        except ContractError:
            raise
        except (KeyError, ValueError, TypeError, OverflowError, RecursionError) as exc:
            raise ContractError("invalid personality checkpoint") from exc

    def _check(self, row, index, previous, now):
        action = _text(row.get("action"))
        _require(action in _FIELDS and row.keys() == _COMMON | _FIELDS[action], "unexpected decision")
        _positive(row["revision"])
        _require(all(row[k] == v and type(row[k]) is type(v) for k, v in self._binding.items()),
                 "wrong decision binding")
        _require(_positive(row["seq"]) == index and previous <= _timestamp(row["at_utc"]) <= now,
                 "invalid decision order")
        if action in ("review", "correct", "turn"):
            _require(row["at_utc"] < _timestamp(row["expires_utc"]), "empty style interval")
            _require(_text(row["occasion"]) in self._defaults, "unpublished occasion")
            for axis in _AXES:
                if row[axis] is not None:
                    _text(row[axis])
            if action != "turn":
                _require(any(row[k] is not None for k in _AXES), "empty review")
            else:
                _text(row["id"])
                _positive(row["version"])
        if action in ("correct", "revoke"):
            _require(_positive(row["review"]) < index, "expected a prior review")
        return action

    def _select(self, row, reviews):
        occasion = row["occasion"]
        defaults = self._defaults[occasion]
        values, sources = {}, {}
        deadline = min(self._end, row["expires_utc"])
        for axis, default in zip(_AXES, defaults):
            values[axis], sources[axis] = default, "edition"
            review = reviews.get(axis)
            if row["action"] == "turn" and row[axis] is not None:
                values[axis], sources[axis] = row[axis], "turn"
            elif review and review["expires_utc"] > row["at_utc"]:
                values[axis], sources[axis] = review[axis], review["seq"]
                deadline = min(deadline, review["expires_utc"])
        key = (occasion, values["tone"], values["length"])
        if key not in self._styles and reviews and "turn" in sources.values():
            # A sparse catalog may allow the explicit adjustment only with
            # edition defaults. Never change an explicit axis or synthesize text.
            return self._select(row, {})
        _require(key in self._styles, "combination outside approved repertoire")
        return self._styles[key], deadline, dict(occasion=occasion, **values, sources=sources)

    def _replay(self, decisions, now):
        active, profiles, seen = {}, [], set()
        previous, retired, selection = self._start, False, None
        for index, row in enumerate(decisions, 1):
            action = self._check(row, index, previous, now)
            _require(not retired, "retired edition")
            previous, selection = row["at_utc"], None
            if action in ("review", "correct"):
                _require(previous < self._end, "expired edition")
                occasion = row["occasion"]
                reviews = {axis: row for axis in _AXES if row[axis] is not None}
                if action == "correct":
                    prior = active.get(occasion, {})
                    _require(all(axis in prior and prior[axis]["seq"] == row["review"]
                                 and previous < prior[axis]["expires_utc"] for axis in reviews),
                             "correction needs a current review of each axis")
                    reviews = prior | reviews
                    # Each independent owner must also have an approved
                    # expression after the other's expiry or revocation.
                    if len({r["seq"] for r in reviews.values()}) > 1:
                        for axis, owner in reviews.items():
                            self._select(row, {axis: owner})
                self._select(row, reviews)
                active[occasion] = reviews
            elif action == "revoke":
                target = decisions[row["review"] - 1]
                occasion = target.get("occasion")
                reviews = active.get(occasion, {})
                kept = {k: v for k, v in reviews.items() if v is not target}
                _require(len(kept) < len(reviews), "review already retired or missing")
                active[occasion] = kept
            elif action == "retire":
                retired = True
            else:
                source = row["id"], row["version"]
                _require(source not in seen and previous < self._end, "duplicate turn or expired edition")
                seen.add(source)
                text, deadline, style = self._select(row, active.get(row["occasion"], {}))
                # Each position is a host selection receipt for one approved text.
                # No request, review or chat fragment can become a published text.
                profiles.append(dict(self._identity, origin="personality.published",
                                     id=self._binding["edition"], version=len(profiles)+1,
                                     evidence_id=self._binding["edition"], evidence_version=index,
                                     text=text, allow_context=True, at_utc=previous, expires_utc=deadline))
                selection = dict(self._binding, **style, id=source[0], version=source[1],
                                 receipt=index, expires_utc=deadline)
        return decisions, profiles, selection

    def _resolve(self, messages, rows, selected):
        """Bind every receipt, including those before a control or a restart.

        Use first delivery order, before windowing or revision filtering. A
        peer or withdrawal may be skipped but never serve as a turn receipt.
        """
        turns = [row for row in rows if row["action"] == "turn"]
        if not turns:
            return None
        journal, _ = _journal(messages, self._identity["scope"])
        pending = iter(journal)
        for turn in turns:
            match = next((m for m in pending if m["id"] == turn["id"]
                          and m["version"] == turn["version"]), None)
            _require(match and match["speaker"] == self._identity["audience"]
                     and not match.get("withdrawn") and match.get("world", "conversation") == "conversation",
                     "missing or out-of-order conversation turn")
        if selected:
            return self._current(journal, selected)

    def _current(self, journal, selected):
        current = journal[-1]
        _require(current["id"] == selected["id"] and current["version"] == selected["version"],
                 "decision does not name the current conversation turn")
        return current

    def begin(self, messages, *, decisions, through, now_utc, activities):
        """Return a single immutable shadow packet. A control tail produces no reply."""
        if not self._lock.acquire(blocking=False):
            raise ContractError("serialize personality reads")
        try:
            self._committed = None
            current = None
            try:
                rows, profiles, selected = self._prefix.read(
                    decisions, through=through, now_utc=now_utc, replay=lambda rows: self._replay(rows, now_utc))
                current = self._resolve(messages, rows, selected)
            finally:
                if current is None:
                    self._session._observe_control(messages, activities, now_utc)
            if not selected:
                self._committed = rows, now_utc
                return None
            try:
                output = self._session.begin(messages, activities=activities, profiles=profiles, now_utc=now_utc)
            finally:
                if not _same_decisions(rows, decisions):
                    self._prefix.invalidate()
                    raise ContractError("decisions changed during assembly")
            if output is None:
                self._committed = rows, now_utc
                return None
            profile = output["pas"]["profiles"].get("personality")
            if profile:
                _require(profile == profiles[-1] and output["sources"][-1] ==
                         dict(id=selected["id"], version=selected["version"], speaker=current["speaker"]),
                         "wrong personality projection")
            result = _freeze(dict(shadow=output, selected=selected if profile else None))
            self._committed = rows, now_utc
            return result
        finally:
            self._lock.release()
