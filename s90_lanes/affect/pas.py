"""Bounded, read-only PAS over the speaker, assistant and host profile journals.

The host authenticates each journal and supplies a pure, local token counter.
The only model input is the returned request_json; metadata is a sidecar.
No transport, persistence, profile inference or production authorization.
"""
import json

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes import relationship_relevance
from s90_lanes.integration.focus import _records
from s90_lanes.integration.views import _freeze
from .api import _key, _select, _text, _timestamp
from .session import LivingSession, _digest
from .voice import current_voice, living_materials


_KINDS = {"relationship.confirmed": "relationship", "personality.published": "personality"}
_BASE = {"origin", "id", "version", "scope", "agent", "audience", "at_utc"}
_ACTIVE = {"text", "evidence_id", "evidence_version", "allow_context", "expires_utc"}
MAX_HISTORY = 8


def _profile(row, identities, now):
    withdrawn = row.get("withdrawn") is True
    if row.keys() != _BASE | ({"withdrawn"} if withdrawn else _ACTIVE):
        raise ContractError("unexpected profile fields")
    if tuple(_text(row[key]) for key in ("scope", "agent", "audience")) != identities:
        raise ContractError("profile binding mismatch")
    kind = _KINDS.get(_text(row["origin"]))
    if not kind or _timestamp(row["at_utc"]) > now or type(row["version"]) is not int or row["version"] < 1:
        raise ContractError("expected a dated, reviewed profile version")
    _text(row["id"])
    if not withdrawn:
        _text(row["text"])
        _text(row["evidence_id"])
        if (type(row["allow_context"]) is not bool or type(row["evidence_version"]) is not int
                or row["evidence_version"] < 1 or _timestamp(row["expires_utc"]) <= row["at_utc"]):
            raise ContractError("invalid profile grant or evidence")
    return kind


def _request(current, context):
    request = dict(context=context, messages=[dict(role="user", content=current)])
    return json.dumps(request, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class _Packer:
    def __init__(self, identities, tokenizer, count_tokens, budget_tokens):
        if not callable(count_tokens) or type(budget_tokens) is not int or budget_tokens < 0:
            raise ContractError("expected a local counter and non-negative token budget")
        self.identities = identities
        self.tokenizer = _text(tokenizer)
        self.count_tokens = count_tokens
        self.budget = budget_tokens
        self.prefix = ()

    def observe(self, profiles, now):
        """One stable slot per kind. Pin accepted withdrawals even on a malformed suffix."""
        latest, seen, evidence = {}, {}, {}
        overflow = isinstance(profiles, list) and len(profiles) > 256
        try:
            for row in _records(profiles[:256] if overflow else profiles, 0, 256):
                kind = _profile(row, self.identities, now)
                key = kind, row["version"]
                digest = _digest(row)
                if key in seen:
                    if seen[key] != digest:
                        raise ContractError("conflicting profile redelivery")
                    continue
                previous = latest.get(kind)
                if (row["version"] != (previous["version"] + 1 if previous else 1)
                        or previous and (row["id"] != previous["id"] or row["at_utc"] < previous["at_utc"])
                        or row.get("withdrawn") and (not previous or previous.get("withdrawn"))):
                    raise ContractError("invalid profile transition")
                if not row.get("withdrawn"):
                    ref = row["evidence_id"]
                    if row["evidence_version"] <= evidence.get(ref, 0):
                        raise ContractError("profile requires a fresh evidence version")
                    evidence[ref] = row["evidence_version"]
                if len(seen) < len(self.prefix) and self.prefix[len(seen)] != digest:
                    raise ContractError("changed profile prefix")
                latest[kind] = row
                seen[key] = digest
        finally:
            if len(seen) > len(self.prefix):
                self.prefix = tuple(seen.values())
        if overflow or len(seen) < len(self.prefix):
            raise ContractError("incomplete profile journal")
        # Slot versions and supporting evidence versions are independent. A
        # newer review of the same source retires its older uses across slots,
        # even when the new grant is private, expired or itself withdrawn.
        return {kind: row for kind, row in latest.items()
                if row.get("allow_context") and row["expires_utc"] > now
                and evidence[row["evidence_id"]] == row["evidence_version"]}

    def _count(self, payload, check_grants):
        check_grants()
        size = self.count_tokens(payload)
        if type(size) is not int or size < 1:
            raise ContractError("invalid request token count")
        return size

    def assemble(self, preview, observation, now, zone, plans, check_grants):
        preview, observation = living_materials(preview, observation)
        pas = preview["pas"]
        current = pas["current"]["text"]
        granted = preview["healthy"] and preview["authorized"]
        payload = _request(current, []) if granted else None
        base = tokens = self._count(payload, check_grants) if granted else None
        status = "unavailable" if not granted else "current_over_budget" if base > self.budget else "packed"
        if status != "packed":
            payload = tokens = None
        context, links, profiles, parts = [], [], {}, []
        used, attempts = 0, int(granted)
        living = None
        affect = dict(status="unavailable", reason=status)
        current_key = _key(current)
        seen = {"", current_key}

        def add(group):
            nonlocal payload, tokens, used, attempts
            keys = {_key(text) for text in group.values()}
            size = sum(utf16_length(text) for text in group.values())
            if len(keys) != len(group) or seen & keys or used + size > pas["budget_utf16"]:
                return False
            trial = _request(current, [*parts, group])
            cost = self._count(trial, check_grants)
            attempts += 1
            if cost > self.budget:
                return False
            parts.append(group)
            seen.update(keys)
            used += size
            payload, tokens = trial, cost
            return True

        candidates = zip(pas["context"], preview["association"], strict=True)

        def history(limit):
            for item, link in candidates:
                kind = "memory" if link["basis"] in ("same_theme_text", "reply_theme") else "association"
                if add({kind: item["text"]}):
                    context.append(dict(item, source=preview["sources"][item["turn"]], kind=kind))
                    links.append(link)
                    if len(context) == limit:
                        break

        if status == "packed":
            history(1)
            pair = _select(observation, dict(pas, context=context, used_utf16=used), now, zone)
            if pair and add(dict(life=pair["life"], mood=pair["mood"])):
                living = pair
            for kind in _KINDS.values():
                row = plans.get(kind)
                if not row:
                    continue
                # Apply turn relevance after journal validation, before any
                # counter trial. Keep other hosts' profile policies intact.
                if (kind == "relationship" and row["evidence_id"] == relationship_relevance.REVIEW_ID
                        and not relationship_relevance.relevant(current_key, _key(row["text"]))):
                    continue
                if add({kind: row["text"]}):
                    profiles[kind] = row
            # Use the reviewed speaker claim only in this decision. A missed
            # budget cannot leave a listener reflection pending for a later turn.
            affect = current_voice(preview, agent=self.identities[1], now=now)
            if affect["status"] == "eligible":
                if add(dict(inner_voice=affect["text"])):
                    affect["status"] = "packed"
                else:
                    affect = dict(status="omitted", reason="budget_or_duplicate")
            history(MAX_HISTORY)
        packet = dict(status=status, tokenizer=self.tokenizer, tokens=tokens, current_tokens=base,
                      budget_tokens=self.budget, counter_calls=attempts, request_json=payload,
                      material_count=sum(map(len, parts)), generation_calls=0)
        return _freeze(dict(preview, association=links, pas=dict(pas, context=context, used_utf16=used,
                            living=living, profiles=profiles, affect=affect, packet=packet)))


class PasSession:
    """One opt-in shadow per (scope, assistant, audience); submit all three complete prefixes.

    Discard the snapshot on the next delivery. pas.affect describes a
    current-turn reflection. Only pas.living can attest to assistant mood.
    """

    def __init__(self, *, scope, self_speaker, agent, zone, tokenizer, count_tokens, budget_tokens, budget_utf16=256):
        self._living = LivingSession(scope=scope, self_speaker=self_speaker, agent=agent, zone=zone,
                                     modal_policy="clausal", ancestor_policy="provenance", budget_utf16=budget_utf16)
        self._packer = _Packer((scope, agent, self_speaker), tokenizer, count_tokens, budget_tokens)

    def begin(self, messages, *, activities, profiles, now_utc):
        return self._living._begin(messages, activities, now_utc, packer=self._packer, profiles=profiles)

    def timeline(self, *, activities, now_utc):
        """Private Life references only. This advances the session's receipt prefix and clock."""
        return self._living.timeline(activities=activities, now_utc=now_utc)

    def _checkpoint(self):
        return self._living._checkpoint()

    def _observe_control(self, messages, activities, now_utc):
        self._living._observe_control(messages, activities, now_utc)

    def _resume(self, state, *, messages, activities, profiles, now, budget_utf16):
        self._living._resume(state, messages=messages, activities=activities, now=now,
                             budget_utf16=budget_utf16)
        self._packer.observe(profiles, now)
