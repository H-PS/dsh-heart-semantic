"""Assemble one versioned Life observation and its mood alongside the ordinary shadow.

The host supplies a complete, authenticated Life journal separately from dialogue.
Neither chat content nor outputs from a model can stand in for these receipts.
The caller also owns the current civil time and the host's identity bindings.
"""
from datetime import datetime, timezone
from time import monotonic
from unicodedata import normalize
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.integration import association, focus, shadow
from s90_lanes.integration.views import _freeze
from .voice import living_materials

HALF_LIFE_SECONDS = 1800
_REFERENCE = ("scope", "agent", "audience", "id", "version", "at_utc")
_BASE = {"phase", *_REFERENCE}
_EXPERIENCE = {"life", "mood", "impact", "allow_context", "origin"}
_NEXT = {
    None: {"planned", "started", "completed"},
    "planned": {"planned", "started", "cancelled", "withdrawn"},
    "started": {"paused", "completed", "cancelled", "withdrawn"},
    "paused": {"started", "cancelled", "withdrawn"},
    "completed": {"completed", "withdrawn"},
    "cancelled": {"withdrawn"},
    "withdrawn": set(),
}


def _text(value):
    if type(value) is not str or not value.strip() or len(value) > 4096:
        raise ContractError("expected bounded non-empty Life text")
    try:
        value.encode("utf-8")
    except UnicodeError as error:
        raise ContractError("invalid Life text") from error
    return value


def _timestamp(value):
    if type(value) is not int or not 0 <= value < 253402214400:
        raise ContractError("expected UTC seconds in the civil date range")
    return value


def _validate(row, scope, agent, audience, now):
    phase = row.get("phase")
    if type(phase) is not str or phase not in _NEXT:
        raise ContractError("invalid activity phase")
    if row.keys() != (_BASE | _EXPERIENCE if phase == "completed" else _BASE):
        raise ContractError("unexpected Life fields")
    if any(_text(row[k]) != who for k, who in (
            ("scope", scope), ("agent", agent), ("audience", audience))):
        raise ContractError("Life binding mismatch")
    # A plan dates a scheduled instant. Every other timestamp attests to
    # something already observed, including cancellation and withdrawal.
    if ((_timestamp(row["at_utc"]) > now and phase != "planned")
            or type(row["version"]) is not int or row["version"] < 1):
        raise ContractError("invalid or future activity")
    if phase == "completed":
        if (_text(row["origin"]) != "life.experienced" or type(row["allow_context"]) is not bool
                or type(row["impact"]) not in (float, int) or not -1 <= row["impact"] <= 1):
            raise ContractError("invalid Life observation")
        _text(row["life"])
        _text(row["mood"])
    return _text(row["id"]), row["version"]


def _replay(activities, scope, agent, audience, now, *, on_accept=None):
    """Report each verified new version before evaluating the next receipt.

    A live journal can retain the verified prefix after a bad tail. An overlong
    batch is never eligible for assembly, even when its first 256 entries pass.
    """
    seen, latest, occurrences = {}, {}, {}
    overflow = isinstance(activities, list) and len(activities) > 256
    if overflow:
        activities = activities[:256]
    for row in focus._records(activities, 0, 256):
        key, version = _validate(row, scope, agent, audience, now)
        if (key, version) in seen:
            if seen[key, version] != row:
                raise ContractError("conflicting Life redelivery")
            continue
        previous = latest.get(key, {})
        phase = previous.get("phase")
        # The host can move or retire a schedule before its due time. An
        # actual start still needs its own receipt at or after that time.
        rescheduling = phase == "planned" and row["phase"] in {"planned", "cancelled", "withdrawn"}
        if (version != previous.get("version", 0) + 1 or row["phase"] not in _NEXT[phase]
                or (not rescheduling and row["at_utc"] < previous.get("at_utc", 0))):
            raise ContractError("invalid Life transition")
        if phase == row["phase"] == "completed" and previous["at_utc"] != row["at_utc"]:
            raise ContractError("cannot redate an experience")
        if row["phase"] in {"started", "paused", "completed"}:
            occurrences[key] = row["at_utc"]
        latest[key] = seen[key, version] = row
        if on_accept is not None:
            on_accept(row)

    if overflow:
        raise ContractError("expected 0..256 records")

    # A newer start or pause supersedes an older experience. Keep its place
    # after cancellation/withdrawal, without giving the control a new age.
    # Neither a plan nor the passage of its deadline is an occurrence.
    newest = max(occurrences.values(), default=None)
    ties = [latest[k] for k, t in occurrences.items() if t == newest]
    return seen, ties[0] if len(ties) == 1 and ties[0]["phase"] == "completed" else None


def _key(text):
    return normalize("NFKC", text).strip(" \t\n\r，。；,.!！;").casefold()


def _local(seconds, zone):
    return datetime.fromtimestamp(seconds, timezone.utc).astimezone(zone)


def _current(observation, now, zone):
    if not observation or observation["phase"] != "completed" or not observation["allow_context"]:
        return False
    at = observation["at_utc"]
    if not 0 <= now - at < 2 * HALF_LIFE_SECONDS:
        return False
    start, end = _local(at, zone), _local(now, zone)
    if start.date() != end.date():
        return False
    if start.utcoffset() > end.utcoffset():
        # A fold just after midnight can take us back to yesterday. Check
        # both sides of the offset change in this sub-hour UTC interval.
        left, right = at, now
        while right - left > 1:
            mid = (left + right) // 2
            if _local(mid, zone).utcoffset() == start.utcoffset():
                left = mid
            else:
                right = mid
        return _local(left, zone).date() == _local(right, zone).date() == start.date()
    return True


def _timeline(entries, observation, now, zone):
    """Host-only receipt references. No text, guessed durations or implicit starts."""
    latest = {key: row for (key, _), row in entries.items()}
    current = observation if _current(observation, now, zone) else None
    result = dict(as_of_utc=now, zone=zone.key, local_date=_local(now, zone).date().isoformat(),
                  current=None, historical=[], started=[], paused=[], planned=[], scheduled=[])
    for row in sorted(latest.values(), key=lambda r: (r["at_utc"], r["id"])):
        phase = row["phase"]
        if phase in {"cancelled", "withdrawn"} or row.get("allow_context") is False:
            continue
        ref = {k: row[k] for k in ("phase", *_REFERENCE)}
        ref["local_date"] = _local(row["at_utc"], zone).date().isoformat()
        if phase == "completed":
            ref["origin"] = row["origin"]
            if row is current:
                result["current"] = ref
            else:
                result["historical"].append(ref)
        elif phase == "planned" and row["at_utc"] > now:
            result["scheduled"].append(ref)
        else:
            result[phase].append(ref)
    return _freeze(result)


def _select(observation, pas, now, zone):
    if not _current(observation, now, zone) or not observation["impact"]:
        return None
    age = now - observation["at_utc"]
    life, mood = observation["life"], observation["mood"]
    units = utf16_length(life) + utf16_length(mood)
    taken = {_key(item["text"]) for item in [pas["current"], *pas["context"]]}
    if (units > pas["budget_utf16"] - pas["used_utf16"]
            or len({_key(life), _key(mood)} - taken - {""}) != 2):
        return None
    source = {k: observation[k] for k in ("origin", *_REFERENCE)}
    return dict(source=source, as_of_utc=now, zone=zone.key, life=life, mood=mood,
                valence=observation["impact"] * 0.5 ** (age / HALF_LIFE_SECONDS), used_utf16=units)


def _zone(zone):
    try:
        return ZoneInfo(_text(zone))
    except (ValueError, ZoneInfoNotFoundError, OSError) as error:
        raise ContractError("unknown local time zone") from error


def _assemble(preview, observation, now_utc, local_zone):
    preview, observation = living_materials(preview, observation)
    pas = preview["pas"]
    pair = None
    if preview["healthy"] and preview["authorized"]:
        pair = _select(observation, pas, now_utc, local_zone)
    used = pas["used_utf16"] + (pair["used_utf16"] if pair else 0)
    return _freeze(dict(preview, pas=dict(pas, living=pair, used_utf16=used)))


def build_living_shadow(messages, *, activities, scope, self_speaker, agent, now_utc, zone,
                        mode="baseline", budget_utf16=256):
    """Return a disposable read-only snapshot with an optional pas.living pair.

    self_speaker is the current human. agent is a distinct assistant identity.
    Rebuild from both complete journals at every use. The result is neither
    a durable write nor authority to send. UTC and host monotonic deadlines
    are distinct clocks.
    """
    _text(scope)
    if _text(self_speaker) == _text(agent):
        raise ContractError("cannot share the agent and speaker identity")
    _timestamp(now_utc)
    local_zone = _zone(zone)

    def receipts():
        return _replay(activities, scope, agent, self_speaker, now_utc)

    entries, observation = receipts()
    rows, signatures = focus._journal(messages, scope)
    active = shadow._window(rows, scope)
    positions = tuple(association._authorized(active, self_speaker, now=monotonic()))
    preview = shadow.build_shadow(rows, scope=scope, self_speaker=self_speaker,
                                  mode=mode, budget_utf16=budget_utf16)
    result = _assemble(preview, observation, now_utc, local_zone)
    if (receipts()[0] != entries or focus._journal(messages, scope)[1] != signatures
            or tuple(association._authorized(active, self_speaker, now=monotonic())) != positions):
        raise ContractError("journal or grant changed during Life assembly")
    return result
