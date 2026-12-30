"""Read-only feedback on a complete, host-attested message and receipt stream.

The host authenticates every author, delivery stage, explicit selection and
clock. A single writer orders these with the optional bound SelfModel stream.
No inference from proximity, permissions, tool calls or writes are performed.
"""
from __future__ import annotations

from hashlib import sha256
import json
from threading import Lock

from s90_integrated.schema import ContractError, validate_span
from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.attested_prefix import AttestedPrefix
from s90_lanes.integration import focus, shadow
from s90_lanes.integration.views import _freeze
from s90_lanes.self_model import SelfModel


_STAGES = ("generated", "submitted", "delivered", "displayed")
_RECEIPTS = {*_STAGES, "failed", "unknown"}
_BINDING = {"scope", "agent", "audience", "stream"}
_HEADER = _BINDING | {"seq", "at_utc", "action"}
_MESSAGE = {"id", "speaker", "version"}
_DELIVERY = {"target", "id", "version", "digest", "evidence", "previous"}
_LINK = {"operation", "attempt", "target_version", "provider_version", "proof", "proof_evidence"}
_CLAIM = {"source", "target", "display", "about", "assessment", "expires_utc",
          "start", "end", "quote", "source_start", "source_end", "source_quote"}
_FIELDS = {
    "message": _MESSAGE | {"text", "expires_utc", "allow_context", "world"},
    "withdraw": _MESSAGE,
    "ambiguous": {"source"},
    "feedback": _CLAIM,
    "undo": {"actor", "claim"},
    "invalidate": {"receipt", "evidence"},
    **{stage: _DELIVERY for stage in _RECEIPTS},
    "reconcile": _DELIVERY | {"unknown_evidence", "resolved"},
}
_OPTIONAL = {"message": {"reply"}, "generated": _LINK}
_REFS = {"version", "target", "source", "display", "claim", "receipt", "reply",
         "attempt", "proof", "target_version", "provider_version"}


def _require(test, reason):
    if not test:
        raise ContractError(reason)


def _positive(n):
    _require(type(n) is int and n > 0, "expected positive reference")
    return n


def _stage(receipt):
    return receipt.get("resolved", receipt["action"])


def _encode(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractError("invalid feedback checkpoint data") from exc


def _excerpt(row, message, prefix=""):
    start, end, quote = (row[prefix + name] for name in ("start", "end", "quote"))
    validate_span([0, start, end], [message])
    value = message["text"].encode("utf-16-le")[start*2:end*2].decode("utf-16-le")
    _require(value == quote, "excerpt mismatch")
    return dict(id=message["id"], version=message["version"], speaker=message["speaker"],
                message=message["seq"], at_utc=message["at_utc"], span_utf16=[start, end], text=value)


def _validate(row, binding, index, previous, now):
    action = _text(row.get("action"))
    _require(all(type(k) is str for k in row) and _HEADER <= row.keys()
             and all(type(row[k]) is str and row[k] == v for k, v in binding.items()),
             "wrong feedback binding")
    _require(_positive(row["seq"]) == index and previous <= _timestamp(row["at_utc"]) <= now,
             "invalid feedback position or time")
    if action == "effect":
        # SelfModel validates the inner scalar fields and sequence, including control rows.
        return
    _require(action in _FIELDS, "unknown feedback action")
    required = _HEADER | _FIELDS[action]
    _require(row.keys() == required or row.keys() == required | _OPTIONAL.get(action, set()),
             "unexpected feedback fields")
    for key in row.keys() - _HEADER:
        value = row[key]
        if key in _REFS:
            _require(_positive(value) < index or key in {"version", "target_version", "provider_version"},
                     "future reference")
        elif key in ("previous", "start", "end", "source_start", "source_end"):
            _require(type(value) is int and value >= 0, "invalid position")
        elif key == "expires_utc":
            _require(_timestamp(value) > row["at_utc"], "empty validity interval")
        elif key == "allow_context":
            _require(type(value) is bool, "expected explicit sharing flag")
        else:
            _text(value)


class _Replay:
    def __init__(self, binding, effect_binding):
        self.binding = binding
        self.effect_binding = effect_binding
        self.messages = {}
        self.latest = {}
        self.receipts = {}
        self.chains = {}
        self.invalid = set()
        self.evidence = set()
        self.effects = []
        self.claims = {}
        self.ambiguous = {}
        self.undone = set()
        self.disputed = set()
        self.selections = {}
        self.operation_links = {}

    def _message(self, row):
        _require(row["speaker"] in (self.binding["agent"], self.binding["audience"]),
                 "wrong participant")
        if "reply" in row:
            _require(row["reply"] in self.messages, "missing parent message")
        self.messages[row["seq"]] = row
        self.latest[row["id"]] = row["seq"]

    def _shared(self, seq, now):
        row = self.messages[seq]
        return (row["action"] == "message" and self.latest[row["id"]] == seq
                and row["allow_context"] and row["world"] == "conversation"
                and now < row["expires_utc"])

    def _live_branch(self, seq, now):
        # Apply against the exact prefix at claim time, before recording a conflict.
        while seq is not None:
            if not self._shared(seq, now):
                return False
            seq = self.messages[seq].get("reply")
        return True

    def _active(self, now):
        # _window validates revisions and reply ancestry. Its returned *reply*
        # window can be empty after an unrelated control and is capped at 50.
        records = []
        active = set()
        for seq, row in self.messages.items():
            item = {k: row[k] for k in _MESSAGE | {"scope"}}
            if row["action"] == "withdraw":
                item["withdrawn"] = True
            else:
                item.update({k: row[k] for k in ("text", "world", "allow_context")})
                if "reply" in row:
                    parent = self.messages[row["reply"]]
                    item["reply_to"] = (parent["id"], parent["version"])
                if self._shared(seq, now) and ("reply" not in row or row["reply"] in active):
                    active.add(seq)
            records.append(item)
        if records:
            unique, _ = focus._journal(records, self.binding["scope"])
            _require(len(unique) == len(records), "new sequence reuses a message version")
            shadow._window(unique, self.binding["scope"], allow_control=True)
        return active

    def _receipt(self, row):
        target = row["target"]
        message = self.messages.get(target)
        _require(message and message["action"] == "message" and message["speaker"] == self.binding["agent"]
                 and message["id"] == row["id"] and message["version"] == row["version"]
                 and sha256(message["text"].encode()).hexdigest() == row["digest"],
                 "receipt does not identify this reply")
        chain = self.chains.setdefault(target, [])
        _require(row["previous"] == (chain[-1] if chain else 0)
                 and self.invalid.isdisjoint(chain), "wrong receipt chain")
        stage = _stage(row)
        prior = _stage(self.receipts[chain[-1]]) if chain else None
        if row["action"] == "reconcile":
            # Keep both observations in the chain. The new sequence is the
            # earliest point at which the host can attest the missing stage.
            _require(len(chain) >= 2 and prior == "unknown"
                     and row["unknown_evidence"] == self.receipts[chain[-1]]["evidence"]
                     and (stage in _STAGES[1:] or stage == "failed"),
                     "expected the exact unresolved delivery")
            prior = _stage(self.receipts[chain[-2]])
        if stage in _STAGES:
            i = _STAGES.index(stage)
            _require(prior == (_STAGES[i-1] if i else None), "delivery stage skipped or repeated")
        else:
            _require(prior in _STAGES[:-1], "invalid terminal receipt")
        if "operation" in row:
            _require(self.effect_binding and row["proof"] <= len(self.effects),
                     "effect proof unavailable at generation")
            link_key = (row["operation"], row["attempt"])
            link = (target, row["id"], row["version"], row["target_version"],
                    row["provider_version"], row["proof"], row["proof_evidence"])
            prior = self.operation_links.get(link_key)
            _require(prior is None or prior == link,
                     "one operation cannot bind multiple replies")
            self.operation_links[link_key] = link
        chain.append(row["seq"])
        self.receipts[row["seq"]] = row

    def _effect(self, row):
        expected = self.effect_binding
        _require(expected and {"self_seq", "self_stream"} <= row.keys(), "unbound effect stream")
        inner = {k: v for k, v in row.items() if k not in {"action", "self_seq", "self_stream"}}
        inner.update(seq=row["self_seq"], stream=row["self_stream"])
        self.effects.append(inner)

    def _feedback(self, row):
        source = self.messages.get(row["source"])
        _require(source and source["action"] == "message" and source["speaker"] == self.binding["audience"],
                 "wrong feedback author")
        _require(row["source"] not in self.ambiguous.values(), "ambiguous message needs a revision")
        if row["action"] == "ambiguous":
            _require(row["source"] not in self.selections, "source already assigned")
            self.ambiguous[row["seq"]] = row["source"]
            return
        target = self.messages.get(row["target"])
        display = self.receipts.get(row["display"])
        _require(target and display and _stage(display) == "displayed"
                 and display["target"] == row["target"] == source.get("reply")
                 and row["display"] < row["source"], "feedback requires the exact earlier display")
        _require(row["about"] in ("wording", "effect")
                 and row["assessment"] in ("approve", "reject", "correct"), "unsupported assessment")
        # Re-delivery uses the original log position. After undo the same
        # source version cannot be repurposed by nudging either boundary.
        used = self.selections.setdefault(row["source"], [])
        for prior in used:
            for prefix in ("", "source_"):
                _require(prior[prefix+"end"] <= row[prefix+"start"]
                         or row[prefix+"end"] <= prior[prefix+"start"], "selection reused")
        used.append(row)
        if row["assessment"] == "correct" and self._live_branch(row["source"], row["at_utc"]):
            for seq, older in self.claims.items():
                if (seq in self.undone or older["target"]["message"] != row["target"]
                        or older["about"] != row["about"] or older["assessment"] != "correct"
                        or older["expires_utc"] <= row["at_utc"]):
                    continue
                start, end = older["target"]["span_utf16"]
                if (row["start"] < end and start < row["end"]
                        and self._live_branch(older["source"]["message"], row["at_utc"])):
                    # A later withdrawal does not decide which correction was right.
                    self.disputed.update((seq, row["seq"]))
        self.claims[row["seq"]] = dict(claim=row["seq"], at_utc=row["at_utc"],
            about=row["about"], assessment=row["assessment"], display=row["display"],
            target=_excerpt(row, target), source=_excerpt(row, source, "source_"),
            expires_utc=row["expires_utc"])

    def apply(self, row):
        action = row["action"]
        if "evidence" in row:
            ref = _text(row["evidence"])
            _require(ref not in self.evidence, "receipt evidence reused")
            self.evidence.add(ref)
        if action in ("message", "withdraw"):
            self._message(row)
        elif action in _RECEIPTS or action == "reconcile":
            self._receipt(row)
        elif action == "effect":
            self._effect(row)
        elif action == "invalidate":
            _require(row["receipt"] in self.receipts and row["receipt"] not in self.invalid,
                     "no current receipt to invalidate")
            self.invalid.add(row["receipt"])
        elif action == "undo":
            _require(row["actor"] == self.binding["audience"] and row["claim"] in self.claims
                     and row["claim"] not in self.undone, "wrong feedback withdrawal")
            self.undone.add(row["claim"])
        else:
            self._feedback(row)

    def _verified(self, now):
        if not self.effects:
            return {}
        projection = SelfModel(**self.effect_binding).project(
            self.effects, through=len(self.effects), now_utc=now)
        result = {}
        for target, chain in self.chains.items():
            generated = self.receipts[chain[0]]
            if "operation" not in generated:
                continue
            for op in projection["experiences"]:
                if (op["operation"] == generated["operation"] and op["attempt"] == generated["attempt"]
                        and op["version"] == generated["provider_version"]
                        and op["target_version"] == generated["target_version"]
                        and op["sources"][-1] == generated["proof"]
                        and op["evidence"] == generated["proof_evidence"]
                        and op["verified_utc"] <= generated["at_utc"]):
                    result[target] = dict(binding=self.effect_binding,
                                          **{k: generated[k] for k in sorted(_LINK)},
                                          verified_utc=op["verified_utc"])
        return result

    def view(self, now):
        active = self._active(now)
        verified = self._verified(now)
        deliveries = []
        displayed = set()
        for target, chain in self.chains.items():
            if target not in active:
                continue
            message = self.messages[target]
            current = self.receipts[chain[-1]]
            valid = self.invalid.isdisjoint(chain)
            status = _stage(current) if valid else "invalidated"
            if status == "displayed":
                displayed.add(target)
            deliveries.append(dict(id=message["id"], version=message["version"], message=target,
                                   status=status, receipts=chain if valid else [],
                                   at_utc=current["at_utc"] if valid else None))
        accepted, disputed = [], []
        for seq, claim in self.claims.items():
            target = claim["target"]["message"]
            if (seq in self.undone or now >= claim["expires_utc"]
                    or claim["source"]["message"] not in active or target not in displayed):
                continue
            if claim["about"] == "effect":
                if target not in verified:
                    continue
                claim = dict(claim, effect=verified[target])
            if seq in self.disputed:
                disputed.append(seq)
            else:
                accepted.append(claim)
        return dict(binding=self.binding, as_of_utc=now, deliveries=deliveries,
                    effect_through=len(self.effects), feedback=accepted, disputed=disputed,
                    ambiguous=[seq for seq, source in self.ambiguous.items() if source in active])


class FeedbackSession:
    """One ordered ledger, up to 256 scalar records. Only return fresh snapshots.

    Pin each complete checkpoint separately on the host. Resume against all
    known controls, never retry a rejected extension with rewritten history.
    """

    def __init__(self, *, stream, scope, agent, audience, effect_binding=None):
        self._binding = dict(stream=_text(stream), scope=_text(scope), agent=_text(agent),
                             audience=_text(audience))
        _require(agent != audience, "self feedback is not allowed")
        self._effects = None
        if effect_binding is not None:
            _require(type(effect_binding) is dict and effect_binding.keys() == _BINDING | {
                "provider", "capability", "target"}, "expected a SelfModel binding")
            self._effects = effect_binding.copy()
            _require(all(_text(self._effects[k]) == self._binding[k] for k in _BINDING - {"stream"})
                     and _text(self._effects["stream"]) != stream, "unrelated effect scope or stream")
            SelfModel(**self._effects)
        self._prefix = AttestedPrefix()
        self._lock = Lock()
        self._committed = None

    def project(self, records, *, through, now_utc):
        def replay(rows):
            state = _Replay(self._binding, self._effects)
            previous = 0
            for i, row in enumerate(rows, 1):
                _validate(row, self._binding, i, previous, now_utc)
                state.apply(row)
                previous = row["at_utc"]
            return rows, _freeze(dict(state.view(now_utc), through=len(rows)))

        with self._lock:
            self._committed = None
            rows, view = self._prefix.read(records, through=through, now_utc=now_utc, replay=replay)
            self._committed = rows, now_utc
            return view

    def _checkpoint(self, rows, now):
        prefix = _encode(dict(binding=self._binding, effects=self._effects, records=rows))
        return _encode(dict(schema="heart.feedback.checkpoint.v1", through=len(rows),
                            as_of_utc=now, prefix_sha256=sha256(prefix).hexdigest()))

    def checkpoint(self):
        """Return private metadata only. A failed read clears export eligibility."""
        with self._lock:
            _require(self._committed is not None, "no complete feedback read")
            return self._checkpoint(*self._committed)

    @classmethod
    def restore(cls, raw, *, expected_sha256, stream, scope, agent, audience, records,
                through, now_utc, effect_binding=None):
        """Check the host's independent latest pin and include any newer tail."""
        live, _ = cls.restore_and_project(raw, expected_sha256=expected_sha256, stream=stream,
                                          scope=scope, agent=agent, audience=audience, records=records,
                                          through=through, now_utc=now_utc, effect_binding=effect_binding)
        return live

    @classmethod
    def restore_and_project(cls, raw, *, expected_sha256, stream, scope, agent, audience, records,
                            through, now_utc, effect_binding=None):
        """Resume and return the current immutable view after one validated read."""
        _require(type(raw) is bytes and 0 < len(raw) <= 512 and type(expected_sha256) is str
                 and sha256(raw).hexdigest() == expected_sha256, "wrong feedback checkpoint")
        try:
            state = json.loads(raw)
            n = state["through"]
            then = _timestamp(state["as_of_utc"])
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            raise ContractError("invalid feedback checkpoint") from exc
        _require(type(n) is int and type(through) is int and 0 <= n <= through
                 and then <= _timestamp(now_utc), "feedback watermark regression")
        live = cls(stream=stream, scope=scope, agent=agent, audience=audience,
                   effect_binding=effect_binding)
        # Compare against the validated copies, including hidden and retired rows.
        # Never expose an intermediate view at the saved (possibly stale) time.
        view = live.project(records, through=through, now_utc=now_utc)
        rows, _ = live._committed
        _require((not n or rows[n-1]["at_utc"] <= then)
                 and live._checkpoint(rows[:n], then) == raw, "changed feedback prefix or binding")
        return live, view
