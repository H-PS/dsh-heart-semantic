"""Read-only consumer rehearsal over an ordered, host-verified message window."""
from __future__ import annotations

from s90_integrated.schema import ContractError, utf16_length, validate_turns

from .api import _SCOPE_FIELDS, analyze_dialogue
from .views import _freeze


def _identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ContractError("missing identity")
    value.encode("utf-8")
    return value


def _validate_update(raw, scope):
    if not isinstance(raw, dict) or raw.get("scope") != scope:
        raise ContractError("message outside the requested scope")
    key = _identifier(raw.get("id"))
    _identifier(raw.get("speaker"))
    version = raw.get("version")
    if type(version) is not int or version < 1:
        raise ContractError("expected a positive integer version")
    if any(type(raw.get(flag, False)) is not bool for flag in ("withdrawn", "allow_context")):
        raise ContractError("invalid message flag")
    if raw.get("world", "conversation") not in ("conversation", "fiction", "unknown"):
        raise ContractError("invalid world")
    deadline = raw.get("expires_at", 0)
    if type(deadline) not in (int, float) or not 0 <= deadline <= 1e15:
        raise ContractError("invalid message deadline")
    if raw.get("withdrawn"):
        if version == 1 or "text" in raw or "reply_to" in raw or raw.get("allow_context"):
            raise ContractError("invalid withdrawal")
    else:
        validate_turns([raw])
        if "reply_to" in raw:
            parent = raw["reply_to"]
            if (not isinstance(parent, (list, tuple)) or len(parent) != 2
                    or _identifier(parent[0]) == key or type(parent[1]) is not int):
                raise ContractError("invalid reply dependency")
    return key, version


def _window(messages, scope, *, allow_control=False):
    """Replay revisions before inference. An invalidated reply invalidates its descendants."""
    if not isinstance(messages, list) or not 1 <= len(messages) <= 256:
        raise ContractError("expected 1..256 ordered message records")
    records = messages.copy()
    if not 1 <= len(records) <= 256:
        raise ContractError("expected 1..256 ordered message records")
    latest = {}
    seen = {}
    for record in records:
        if not isinstance(record, dict):
            raise ContractError("expected a message record")
        raw = dict(record)
        if isinstance(raw.get("reply_to"), list):
            raw["reply_to"] = raw["reply_to"].copy()
        # bool == int in Python. Check exact field types even on redelivery.
        key, version = _validate_update(raw, scope)
        if (key, version) in seen:
            if seen[key, version] != raw:
                raise ContractError("conflicting redelivery")
            continue
        previous = latest.get(key)
        if (version != (previous["version"] + 1 if previous else 1)
                or previous and (raw["speaker"] != previous["speaker"] or previous.get("withdrawn"))):
            raise ContractError("invalid revision or change of owner")
        if "reply_to" in raw:
            parent, revision = raw["reply_to"]
            if (parent not in latest or latest[parent]["version"] != revision
                    or latest[parent].get("withdrawn")):
                raise ContractError("missing, stale or withdrawn reply dependency")
        seen[key, version] = raw
        latest[key] = raw

    # Keep the chronological order of actual versions, never backdate a correction.
    active = []
    valid = set()
    for (key, version), item in seen.items():
        if latest[key] is not item or item.get("withdrawn"):
            continue
        if "reply_to" in item and tuple(item["reply_to"]) not in valid:
            continue
        valid.add((key, version))
        active.append(item)
    if not active or active[-1] is not next(reversed(seen.values())):
        if allow_control:
            return []
        raise ContractError("latest update cannot initiate a reply")
    return active[-50:]


def _themes(frames, turns):
    """Index explicit local objects only. A shared term is a retrieval cue, never identity."""
    index = {}
    for event in frames:
        turn = event["predicate"][0]
        if any(a["span"][0] != turn for a in event["arguments"]):
            continue
        for arg in event["arguments"]:
            if arg["role"] != "theme" or arg.get("unresolved") or arg.get("status") != "asserted":
                continue
            _, start, end = arg["span"]
            text = turns[turn]["text"].encode("utf-16-le")[2 * start:2 * end].decode("utf-16-le")
            if len(text) >= 2 and text not in {"这个", "那个", "他们", "她们", "它们", "自己"}:
                index.setdefault(turn, {})[text] = arg["span"]
    return index


def _materials(active, themes, budget):
    current = len(active) - 1
    focus = themes.get(current, {})
    used = 0
    links, materials = [], []
    seen = {active[-1]["text"]}
    for turn in range(current - 1, -1, -1):
        if not focus or len(materials) >= 3 or used >= budget:
            break
        item = active[turn]
        if not item.get("allow_context") or item["text"] in seen:
            continue
        shared = focus.keys() & themes.get(turn, {}).keys()
        if not shared:
            continue
        size = utf16_length(item["text"])
        if size + used > budget:
            continue
        term = min(shared, key=lambda value: (-len(value), value))
        links.append(dict(now=focus[term], earlier=themes[turn][term], basis="same_theme_text"))
        materials.append(dict(turn=turn, text=item["text"]))
        seen.add(item["text"])
        used += size
    return links, materials, used


def _host_coordinates(views, positions):
    """Project only validated v1 coordinates; extensions have no implied geometry."""
    def span(value):
        turn, start, end = value
        return [positions[turn], start, end]

    def fields(record, *names):
        return dict(record, **{key: span(record[key]) for key in names if record.get(key) is not None})

    def proposal(record):
        return fields(record, "predicate", "span")

    def frame(record):
        mapped = fields(record, "predicate", "source_span")
        mapped["arguments"] = [proposal(argument) for argument in record["arguments"]]
        claim = record.get("attribution")
        evidence = claim.get("evidence") if isinstance(claim, dict) else None
        if isinstance(evidence, dict):
            cues = dict(evidence)
            for key in _SCOPE_FIELDS:
                if key in evidence:
                    cues[key] = [span(item) for item in evidence[key]]
            mapped["attribution"] = dict(claim, evidence=cues)
        revision = record.get("revision_provenance")
        if isinstance(revision, dict) and "span" in revision:
            update = fields(revision, "span")
            if "target" in revision:
                update["target"] = fields(revision["target"], "original", "mention")
            mapped["revision_provenance"] = update
        return mapped

    project = {"events": frame, "self_reports": frame, "candidates": proposal,
               "argument_candidates": proposal}
    return {name: {key: [project[key](record) for record in records] for key, records in view.items()}
            for name, view in views.items()}


def _empty_views(views):
    return {name: {key: [] for key in view} for name, view in views.items()}


def build_shadow(messages, *, scope, self_speaker, mode="baseline", budget_utf16=256):
    """Produce a disposable snapshot from a host-verified, single-conversation journal.

    A changed active window raises ContractError. Retry against the host's latest
    journal. This local consistency check is never a grant to send or persist.
    """
    from . import association

    if mode not in ("baseline", "candidate"):
        raise ContractError("choose one explicit decoder")
    if type(budget_utf16) is not int or not 0 <= budget_utf16 <= 4096:
        raise ContractError("invalid context budget")
    active = _window(messages, _identifier(scope))
    window = association._decode(active, _identifier(self_speaker), budget_utf16, mode)
    # Decoding the verbatim current utterance does not authorize a derived
    # assertion. This also applies when a reply's ancestor failed the grant.
    views = (_host_coordinates(window.views, window.positions) if window.authorized
             else _empty_views(window.views))
    current = len(active) - 1
    focus = [e["predicate"] for e in views["attention"]["events"] if e["predicate"][0] == current]
    material = association._consume(window, "personal")
    snapshot = _freeze(dict(
        scope=scope, engine_version=window.engine, mode=mode,
        selected=window.selected, errors=window.errors, healthy=window.healthy,
        authorized=window.authorized,
        sources=[dict(id=m["id"], version=m["version"], speaker=m["speaker"]) for m in active],
        consumer_views=views,
        pco=dict(current_turn=current, pending=focus if window.healthy else []),
        association=material["association"],
        pas=dict(current=validate_turns(active[-1:])[0], context=material["context"],
                 budget_utf16=budget_utf16, used_utf16=material["used_utf16"]),
    ))
    if not association._current(messages, active, window):
        return _freeze(dict(
            snapshot, healthy=False, authorized=False, errors=dict(window.errors, context="expired"),
            consumer_views=_empty_views(views),
            pco=dict(current_turn=current, pending=[]), association=[],
            pas=dict(snapshot["pas"], context=[], used_utf16=0),
        ))
    return snapshot
