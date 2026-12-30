"""Read-only, one-window association experiment. No persistent index or host writes."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from math import log, sqrt
import re
from time import monotonic

from s90_integrated import decoder
from s90_integrated.schema import SCHEMA, ContractError, utf16_length, validate_turns

from . import shadow
from .views import _freeze, _object_echoes

ARMS = ("recall", "shadow", "bounded")
MAX_ITEMS = 3
METHOD_DISTANCE = 8
MAX_FRAMES = 8


@dataclass(frozen=True)
class _Window:
    active: list
    views: dict
    speaker: str
    budget: int
    healthy: bool
    selected: str
    engine: str
    positions: tuple[int, ...]
    authorized: bool
    errors: dict | None = None
    # None preserves legacy admission. An empty set certifies no personal claims.
    reviewed: frozenset[tuple[int, int, int]] | None = None
    # Guarded journals name positions with suspended clauses, even when no
    # event survived there. None keeps the original material-only policies.
    restricted: frozenset[int] | None = None

    @cached_property
    def admission(self):
        """One decision shared by personal claims and all ranking methods."""
        return _admit(self)

    @property
    def materials(self):
        return self.admission.materials


def _authorized(rows, speaker, *, now):
    """Grant before decoding. Removed parents cannot pass authority to descendants."""
    trusted = set()
    for index, row in enumerate(rows):
        if (row.get("world", "conversation") != "conversation" or row.get("expires_at", float("inf")) <= now
                or any(line.lstrip().startswith((">", "＞")) for line in row["text"].splitlines())):
            continue
        if row["speaker"] != speaker or (index != len(rows) - 1 and not row.get("allow_context")):
            continue
        if "reply_to" in row and tuple(row["reply_to"]) not in trusted:
            continue
        trusted.add((row["id"], row["version"]))
        yield index


def _prepare(messages, *, scope, self_speaker, budget_utf16=256, mode="candidate", scoped=False,
             clock=None):
    """Same update replay, decoder and downgrade policy as build_shadow."""
    if type(budget_utf16) is not int or not 0 <= budget_utf16 <= 4096:
        raise ContractError("invalid context budget")
    if mode not in ("candidate", "baseline"):
        raise ContractError("expected candidate or baseline")
    speaker = shadow._identifier(self_speaker)
    rows = shadow._window(messages, shadow._identifier(scope))
    return rows, _decode(rows, speaker, budget_utf16, mode, scoped=scoped, clock=clock)


def _current(messages, rows, window, *, clock=None, valid_until=None, on_deadline=None):
    """Revalidate the host coordinates after packing, then check all decoded dependencies."""
    if shadow._window(messages, rows[-1]["scope"]) != rows:
        raise ContractError("message window changed during assembly")
    deadline = min((row["expires_at"] for row in window.active if "expires_at" in row), default=None)
    if valid_until is not None:
        deadline = valid_until if deadline is None else min(deadline, valid_until)
    if deadline is not None and on_deadline is not None:
        on_deadline(deadline)
    if window.errors.get("context") == "expired":
        return False
    return deadline is None or deadline > (monotonic if clock is None else clock)()


def _scoped_route(result):
    """A shadow or downgraded result may carry the requested engine version."""
    diag = result["diagnostics"]
    policies = dict(state_subjects="rank:state-path-v2", subject_types="rank:subject-type-v1",
                    segment_consensus="rank:segment-ta-v1", history_transfer="postposition",
                    contrastive_negation="contrast-v1", modality="scoped")
    return (result.get("schema") == SCHEMA and result.get("engine_version") == "s90-engine/1.16.0"
            and diag.get("route_mode") == diag.get("selected") == "candidate"
            and diag.get("errors") == {} and diag.get("missing_modules") == []
            and diag.get("input_mutations") == []
            and diag.get("stages") == dict.fromkeys(("predicate", "argument", "crossturn", "joint"), "RUN")
            and all(isinstance(diag.get(key), dict) and diag[key].get("status") == "RUN"
                    and diag[key].get("policy") == policy for key, policy in policies.items()))


def _decode(rows, speaker, budget_utf16, mode, *, scoped=False, clock=None):
    if type(scoped) is not bool or (scoped and mode != "candidate"):
        raise ContractError("scoped operators require explicit candidate mode")
    now = monotonic if clock is None else clock
    positions = tuple(_authorized(rows, speaker, now=now()))
    authorized = bool(positions and positions[-1] == len(rows) - 1)
    if not authorized:
        # The caller still needs the original utterance, without any historical material.
        positions = (len(rows) - 1,)
    active = [rows[index] for index in positions]
    options = decoder._engine_config(decoder.MODAL_ROUTE) if scoped else dict(mode=mode)
    result = shadow.analyze_dialogue(validate_turns(active), dict(options, self_speaker=speaker))
    diag = result["diagnostics"]
    healthy = not diag["errors"] and diag["selected"] == (
        "candidate" if mode == "candidate" else "s90_integrated"
    )
    views = result["consumer_views"]
    errors = dict(diag["errors"])
    if scoped and not _scoped_route(result):
        healthy = authorized = False
        errors["modal_policy"] = "unverified"
        views = shadow._empty_views(views)
    finished = now()
    if any(row.get("expires_at", float("inf")) <= finished for row in active):
        healthy = authorized = False
        errors["context"] = "expired"
        views = {name: {key: [] for key in view} for name, view in views.items()}
    elif not authorized:
        views = dict(views, life={"events": []})
    return _Window(active, views, speaker, budget_utf16, healthy, diag["selected"],
                   result["engine_version"], positions, authorized, errors)


def _local(event):
    turn = event["predicate"][0]
    return all(a["span"][0] == turn and a.get("status") == "asserted"
               and not a.get("unresolved") for a in event["arguments"])


def _bigrams(text):
    return Counter(word[i:i + 2] for word in re.findall(r"[^\W_]+", text)
                   for i in range(len(word) - 1))


def _recall(window):
    """Plain character bigram retrieval. Permissions precede document frequencies."""
    rows = window.active
    now = len(rows) - 1
    if now not in window.materials:
        return []
    docs = {i: _bigrams(rows[i]["text"]) for i in window.materials}
    df = Counter(term for doc in docs.values() for term in doc)
    idf = {k: 1 + log((1 + len(docs)) / (1 + n)) for k, n in df.items()}

    def vector(doc):
        weights = {k: v * idf[k] for k, v in doc.items()}
        norm = sqrt(sum(v * v for v in weights.values()))
        return {k: v / norm for k, v in weights.items()}

    query = vector(docs.pop(now))
    hits = []
    for i, doc in docs.items():
        score = sum(query.get(k, 0) * v for k, v in vector(doc).items())
        if score >= 0.20:
            hits.append((score, i, dict(basis="lexical", score=score)))
    return hits


def _slice(raw, span):
    return raw[2 * span[1]:2 * span[2]].decode("utf-16-le")


@dataclass(frozen=True)
class _Frame:
    predicate: str
    span: list
    theme: str
    theme_span: list
    tool: str
    tool_span: list | None
    time: str
    location: str


_UNRESOLVED = {"这个", "那个", "他们", "她们", "它们", "自己", "这些", "那些"}
_UNSAFE = re.compile(
    r"""[“”‘’「」『』"＂？?]|可能|也许|或许|大概|应该|应当|打算|计划|准备|希望|假如|如果|听说|据说"""
)
# An eventless delivery carries no semantic proof. Only a bare conversational
# backchannel may relay a branch without an assertion. Never pack this text.
_BACKCHANNEL = re.compile(r"\s*[嗯唔哦]{1,3}[。.!！]?\s*")
_ACKNOWLEDGEMENT = re.compile(r"\s*(?:[嗯唔哦]{1,3}|好(?:的)?|行)[。.!！]?\s*")


def _acknowledgement(row, events):
    """A bare answer can relay an existing witness but cannot create one.

    Short answers sometimes attract a speculative predicate with inherited
    arguments. Preserve the diagnostic, never promote it to personal evidence.
    """
    return ("reply_to" in row and _ACKNOWLEDGEMENT.fullmatch(row["text"])
            and all(e["status"] == "unknown" and e["unresolved"] is True
                    and e["memory_eligible"] is False for e in events))


def _open_operator(text):
    # A standalone attitude can itself be an asserted predicate ("我以为。").
    # With no established scope for its complement, do not relay the reply.
    from s90_lanes.joint import modality, scope

    return any(cue.search(text) for cue in (modality._CUE, scope._REPORT, scope._MARK,
                                           scope._CONDITION, scope._INTERROGATIVE, scope._NEGATION))


def _covered(raw, spans):
    """A whole utterance may not include unaccounted predicates, people or tails."""
    remaining = bytearray(raw)
    for _, start, end in spans:
        remaining[2 * start:2 * end] = b" \x00" * (end - start)
    # Allow aspect particles, adjunct markers and punctuation outside the evidence.
    return not any(c.isalnum() and c not in "了过着也又还在用把"
                   for c in remaining.decode("utf-16-le"))


def _frames(row, events, count, *, connector=False, allow_short=False):
    """None blocks the branch. An empty list connects it without ranking the row."""
    # A PAS material is a whole message. An eligible clause cannot grant the rest.
    if not 0 < len(events) == count <= MAX_FRAMES:
        return None
    if _UNSAFE.search(row["text"]) or connector and _open_operator(row["text"]):
        return None
    raw = row["text"].encode("utf-16-le")
    frames = []
    spans = []
    for event in events:
        if not _local(event):
            return None
        args = {arg["role"]: arg["span"] for arg in event["arguments"]}
        # Names are not verified IDs. Ambiguous slots also veto the whole utterance.
        if "recipient" in args or len(args) != len(event["arguments"]):
            return None
        subjects = {"actor", "experiencer"} & args.keys()
        if not subjects or any(_slice(raw, args[s]) not in {"我", "我自己", "本人"} for s in subjects):
            return None
        spans.extend([event["predicate"], *args.values()])
        if "theme" not in args:
            if (not connector or args.keys() - subjects - {"time", "location"}
                    or any(_slice(raw, args[s]) in _UNRESOLVED for s in args.keys() - subjects)):
                return None
            continue
        theme = _slice(raw, args["theme"])
        tool = _slice(raw, args["instrument"]) if "instrument" in args else ""
        if theme in _UNRESOLVED or tool in _UNRESOLVED:
            return None
        if len(theme) < 2:
            # A short concrete object can support a reply without becoming
            # a retrieval key. Never use a pronoun as that witness.
            if not allow_short or not theme.isalnum() or theme in "我你他她它这那谁":
                return None
            continue
        frames.append(_Frame(
            _slice(raw, event["predicate"]), event["predicate"], theme, args["theme"],
            tool,
            args.get("instrument"), _slice(raw, args["time"]) if "time" in args else "",
            _slice(raw, args["location"]) if "location" in args else "",
        ))
    if not _covered(raw, spans):
        return None
    return frames if len(frames) == count else []


def _edge(now, old, reply, distance):
    """Only directly supported edges. Never promote a link to an event or identity."""
    if now.time and old.time and now.time != old.time:
        return None
    if now.location and old.location and now.location != old.location:
        return None
    if now.theme == old.theme:
        return (4 if reply else 2), dict(
            basis="reply_theme" if reply else "same_theme_text",
            now=now.theme_span, earlier=old.theme_span)
    if reply and now.tool == old.theme:
        return 4, dict(basis="reply_instrument", now=now.tool_span, earlier=old.theme_span)
    if (distance <= METHOD_DISTANCE and len(now.tool) >= 2 and now.tool == old.tool
            and now.predicate == old.predicate):
        return 1, dict(basis="same_method", now=now.tool_span, earlier=old.tool_span,
                       now_action=now.span, earlier_action=old.span)
    return None


@dataclass(frozen=True)
class _Admission:
    # Ranking runs in decoder coordinates. All personal vetoes use the
    # original host positions, which can have gaps from omitted speakers.
    materials: dict[int, list[_Frame]]
    witnessed: frozenset[int]
    blocked: frozenset[int]
    parents: dict[int, int]


def _admit(window):
    """Check whole messages and propagate vetoes in journal order before ranking.

    An authorized acknowledgement without a frame can connect two replies,
    but cannot itself be returned. An invalid frame blocks that branch only.
    """
    rows = window.active
    personal = defaultdict(list)
    for e in window.views["life"]["events"]:
        personal[e["predicate"][0]].append(e)
    core = defaultdict(list)
    for event in window.views["core"]["events"]:
        core[event["predicate"][0]].append(event)
    frames, live, parents = {}, {}, {}
    witnessed, blocked = set(), set()
    guarded = window.restricted is not None
    if guarded and window.reviewed is None:
        raise ContractError("missing personal review")
    for index, row in enumerate(rows):
        host = window.positions[index]
        key = row["id"], row["version"]
        if "reply_to" in row:
            parent = live.get(tuple(row["reply_to"]))
            if parent is None:
                blocked.add(host)
                continue
            parents[host] = parent
        events = personal[index]
        count = len(core[index])
        verified = window.reviewed is not None and (index < len(rows) - 1 or guarded)
        if guarded:
            if host in window.restricted or row.get("allow_context") is not True:
                continue
            if not events and _acknowledgement(row, core[index]):
                live[key] = host
                continue
            if not count:
                continue
        if count:
            if 1 < count <= MAX_FRAMES:
                count -= sum(1 for _ in _object_echoes(core[index], events, rows))
            if verified and any((host, *event["predicate"][1:]) not in window.reviewed
                                for event in events):
                continue
            eligible = _frames(row, events, count, connector=verified, allow_short=guarded)
            if eligible is None:
                continue
            witnessed.add(host)
            if eligible:
                frames[index] = eligible
        elif verified and not _BACKCHANNEL.fullmatch(row["text"]):
            continue
        live[key] = host
    return _Admission(frames, frozenset(witnessed), frozenset(blocked), parents)


def _bounded(window, *, theme_only=False):
    rows = window.active
    now = len(rows) - 1
    focus = window.materials.get(now)
    if not focus:
        return []
    parent = tuple(rows[now].get("reply_to", ()))
    hits = []
    for i, previous in window.materials.items():
        if i == now:
            continue
        reply = (rows[i]["id"], rows[i]["version"]) == parent
        distance = window.positions[now] - window.positions[i]
        edges = (_edge(a, b, reply and not theme_only, distance) for a in focus for b in previous
                 if not theme_only or a.theme == b.theme)
        best = max(filter(None, edges), default=None, key=lambda edge: edge[0])
        if best:
            hits.append((best[0], i, best[1]))
    return hits


def _pack(window, hits, *, optimize):
    """Pick at most three distinct whole texts. Alternatives can have different costs."""
    def key(text):
        return text.strip(" \t\n\r，。；,.!！;") if optimize else text

    seen = {key(window.active[-1]["text"])}
    options = []
    groups = defaultdict(list)
    for score, i, link in sorted(hits, key=lambda h: h[:2], reverse=True):
        text = window.active[i]["text"]
        size = utf16_length(text)
        if size <= window.budget and key(text) not in seen:
            if not optimize:
                seen.add(key(text))
            groups[key(text)].append(len(options))
            options.append((score, i, link, size))
    if not optimize:
        indices, left = [], window.budget
        for j, (_, _, _, size) in enumerate(options):
            if size <= left:
                indices.append(j)
                left -= size
                if len(indices) == MAX_ITEMS:
                    break
    else:
        # Sparse multiple-choice knapsack. Descending cardinality prevents group reuse.
        # Negative indices prefer the higher-ranked, then newer, evidence on ties.
        dp = [{} for _ in range(MAX_ITEMS + 1)]
        dp[0][0] = (0, ())
        for group in groups.values():
            for count in range(MAX_ITEMS, 0, -1):
                for j in group:
                    score, _, _, size = options[j]
                    for used, (total, path) in dp[count - 1].items():
                        cost = used + size
                        if cost <= window.budget:
                            value = (total + score, tuple(sorted((*path, -j), reverse=True)))
                            dp[count][cost] = max(value, dp[count].get(cost, (0, ())))
        _, best = max(value for layer in dp for value in layer.values())
        indices = [-j for j in best]
    return [options[j] for j in indices]


def _source(row):
    return dict(id=row["id"], version=row["version"], speaker=row["speaker"])


def _consume(window, arm):
    rows = window.active
    if arm not in (*ARMS, "personal", "pool"):
        raise ContractError("unknown association arm")
    if not window.healthy or not window.budget or not window.authorized:
        links, context, used = [], [], 0
    elif arm == "shadow":
        events = (e for e in window.views["life"]["events"] if e["predicate"][0] in window.materials)
        themes = shadow._themes(events, rows)
        links, context, used = shadow._materials(rows, themes, window.budget)
    else:
        hits = _recall(window) if arm == "recall" else _bounded(window, theme_only=arm == "personal")
        if arm == "pool":
            chosen = [(score, turn, link, utf16_length(rows[turn]["text"]))
                      for score, turn, link in sorted(hits, key=lambda hit: hit[:2], reverse=True)]
        else:
            chosen = _pack(window, hits, optimize=arm != "recall")
        links = [link for _, _, link, _ in chosen]
        context = [dict(turn=i, text=rows[i]["text"]) for _, i, _, _ in chosen]
        used = sum(size for _, _, _, size in chosen)
    # Restore host-window turn numbers after pre-filtering the input to the decoder.
    sources = [_source(rows[m["turn"]]) for m in context]
    for item in context:
        item["turn"] = window.positions[item["turn"]]
    for link in links:
        for name in ("now", "earlier", "now_action", "earlier_action"):
            if name in link:
                turn, start, end = link[name]
                link[name] = [window.positions[turn], start, end]
    return _freeze(dict(association=links, context=context, used_utf16=used, sources=sources))


def _snapshot(messages, arms, **options):
    rows, window = _prepare(messages, **options)
    current = window.active[-1]
    result = _freeze(dict(scope=current["scope"], current=dict(_source(current), text=current["text"]),
                          healthy=window.healthy, selected=window.selected, engine=window.engine,
                          authorized=window.authorized, history_size=window.positions[-1], budget_utf16=window.budget,
                          arms={name: _consume(window, name) for name in arms}))
    if not _current(messages, rows, window):
        return _freeze(dict(result, healthy=False, authorized=False, arms={
            name: dict(association=[], context=[], used_utf16=0, sources=[]) for name in arms
        }))
    return result


def compare_association(messages, *, scope, self_speaker, budget_utf16=256, mode="candidate"):
    """Diagnostic only. All arms use the same filtered input and a single decode."""
    return _snapshot(messages, ARMS, scope=scope, self_speaker=self_speaker,
                     budget_utf16=budget_utf16, mode=mode)


def bounded_association(messages, *, scope, self_speaker, budget_utf16=256, mode="candidate"):
    """Single experimental consumer. Never runs the reference arms."""
    return _snapshot(messages, ("bounded",), scope=scope, self_speaker=self_speaker,
                     budget_utf16=budget_utf16, mode=mode)
