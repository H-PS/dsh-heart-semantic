"""Grammatical role proposals for active engine predicates, in original coordinates."""
from __future__ import annotations

from collections import Counter
import re

from s90_integrated.schema import provenance, utf16_length
from s90_lanes.argument.spans import DECORATION, PUNCT, THIRD, TIME, _predicate_span, animate
from s90_lanes.argument.voice import surface
from s90_lanes.joint.scope import _context
from .api import _arguments
from .boundaries import _ALT, _CHANGE, _FINAL, _LATER, _LOCATION
from .history import _CLAUSE, _COUNT, _apply, _directed, _placement_roles, _project_triple

_EXPERIENCE = re.compile(r"生气|伤心|难过|害怕|紧张|失眠|头疼|头痛|发烧|生病|感冒|过敏|头晕|咳嗽|难受|疲惫|焦虑")
_SUBJECT = re.compile(r"(?P<person>[\w·]{1,8}?)(?:肯定|一定|可能|应该|好像|又|也|还|很|真|特别|一直|没|不)?")
_PATIENT = re.compile(r"(?:如果|假如|要是)?([\w·]{1,8})")
_OUTCOME = re.compile(r"了((?:一|两)?[个道条块处片][\w·]{1,6})")
_TOPIC = re.compile(r"([\w·]{1,10}的[\w·]{1,8})(你们?|您|我)$")
_SERVICE_OBJECT = re.compile(r"[给替为把]([\w·]{1,8})$")
_QUESTION = re.compile(r"(?:了|过)?吗")
_EMBEDDED = re.compile(r"说|问|假如|如果|要是|让|把|被|给|觉得|表示|听说|因为|所以|好像|为了|想要|已经|拒绝")


def _local(turns, candidate):
    """Read only the adjacent clause. Each proposed slot needs a source span."""
    predicate = candidate["span"]
    t, start, end = predicate
    text, a, b = _context(turns, predicate)
    word = text[a:b]
    prefix = DECORATION.sub("", PUNCT.split(text[:a])[-1])
    suffix = PUNCT.split(text[b:], maxsplit=1)[0]
    tags = candidate["evidence"]
    slots = {}

    def before(role, value, reason, gap=""):
        right = start - utf16_length(gap)
        slots[role] = (t, right - utf16_length(value), right), reason

    def after(role, value, reason, gap=""):
        left = end + utf16_length(gap)
        slots[role] = (t, left, left + utf16_length(value)), reason

    if "syntax:existential" in tags:
        marker = _LOCATION.search(prefix)
        if marker and marker.start():
            before("location", prefix[:marker.start()], "container", marker[0])
            if theme := suffix.rstrip("呢吗啊"):
                after("theme", theme, "content")
    elif "syntax:location-question" in tags:
        after("location", suffix.rstrip("吗呢呀"), "location-question")
    elif "syntax:placement" in tags:
        before("actor", prefix, "placement")
    elif "syntax:service" in tags:
        obj = _SERVICE_OBJECT.search(prefix)
        if obj and not animate(obj[1]) and obj[1] not in THIRD:
            before("theme", obj[1], "patient")
    elif "syntax:deferred" in tags:
        if later := _LATER.search(prefix):
            before("time", later[0][:-1], "deferred", "再")
    elif "syntax:purpose" in tags:
        head = prefix[:-1]
        time = TIME.match(head)
        subject = head[time.end():] if time else head
        person = _SUBJECT.fullmatch(subject)
        if person and not (_EMBEDDED.search(person[1]) or TIME.search(person[1]) or person[1] in THIRD):
            before("actor", person[1], "purpose", subject[person.end(1):] + prefix[-1])
            if time:
                before("time", time[0], "purpose", prefix[time.end():])
    elif "syntax:reduplication" in tags:
        topic = re.fullmatch(r"([\w·]{1,8}?)(怎么|很|真|特别)", prefix)
        if topic and topic[1] not in THIRD and not _EMBEDDED.search(topic[1]):
            before("theme", topic[1], "property", topic[2])
    elif _CHANGE.fullmatch(word) and (_FINAL.fullmatch(suffix) or _OUTCOME.fullmatch(suffix)):
        patient = _PATIENT.fullmatch(prefix)
        if (patient and not animate(patient[1]) and patient[1] not in THIRD
                and not TIME.search(patient[1]) and not _EMBEDDED.search(patient[1])
                and not re.search(r"没|不|又|也|刚|已经|快|都|再|后来|原来|终于|突然|[他她它]", patient[1])):
            before("theme", patient[1], "change")
            if outcome := _OUTCOME.fullmatch(suffix):
                after("result", outcome[1], "outcome", "了")
    elif _EXPERIENCE.fullmatch(word) and _FINAL.fullmatch(suffix):
        time = TIME.search(prefix)
        owner = prefix[:time.start()] if time and time.end() == len(prefix) else prefix
        subject = _SUBJECT.fullmatch(owner)
        if (subject and subject[1] not in THIRD and not TIME.search(subject[1]) and not _EMBEDDED.search(subject[1])
                and (animate(subject[1]) or len(subject[1]) >= 2)):
            before("experiencer", subject[1], "state", prefix[subject.end(1):])
    elif _QUESTION.fullmatch(suffix) and (topic := _TOPIC.fullmatch(prefix)):
        before("theme", topic[1], "fronted", topic[2])
        before("actor", topic[2], "addressee")
    return slots


def _local_offers(turns, candidates):
    """Read active ranked proposals in stage or semantic form."""
    offers = {}
    for candidate in candidates:
        tags = candidate.get("evidence") or ()
        if "rank:competition" not in tags or _ALT in tags:
            continue
        p = tuple(_predicate_span(candidate))
        for role, (span, reason) in _local(turns, dict(span=p, evidence=tags)).items():
            offers[p, role, span] = reason
    return offers


def _offer_roles(turns, candidates, arguments, *, max_per_role=4):
    """Merge local offers and ranked rows into one bounded, independently owned pool."""
    # Check every row before hashing coordinates. A malformed replay can
    # otherwise collide with an integer span or disappear behind a later row.
    predicates = {tuple(_predicate_span(c, turns)) for c in candidates}
    rows = _arguments(arguments, turns, with_predicate=True, predicates=predicates)
    offers = _local_offers(turns, candidates)
    # Reserve the first positions for explicit mentions. Filling an existing
    # key keeps its position and retains the ranker's score and evidence.
    ordered = dict.fromkeys(offers)
    for arg in rows:
        key = tuple(arg["predicate"]), arg["role"], tuple(arg["span"])
        prior = ordered.get(key)
        if prior is None or arg["confidence"] > prior["confidence"]:
            ordered[key] = arg
    counts = Counter()
    pool = []
    for key, row in ordered.items():
        p, role, span = key
        if counts[p, role] >= max_per_role:
            continue
        counts[p, role] += 1
        if row is None:
            row = dict(predicate=list(p), role=role, span=list(span), confidence=0.0, evidence=[])
        if key in offers:
            row["confidence"] = max(.95, row["confidence"])
            tag = "syntax:" + offers[key]
            if tag not in row["evidence"]:
                row["evidence"].append(tag)
        pool.append(row)
    return pool


def _overlaps(first, second):
    return first[0] == second[0] and first[1] < second[2] and second[1] < first[2]


def _align_history(turns, events, bindings, segments):
    """Only selected, unrevised local mentions can supply adjacent-turn slots."""
    from .proposition import _reported_turns

    if len(turns) < 2:
        return
    reported = _reported_turns(turns)
    questions, people = {}, {}
    for event in events:
        p = tuple(event["predicate"])
        t = p[0]
        if (t in reported or event["source"] != "speaker" or event.get("hypothetical")
                or event.get("revision_provenance")):
            continue
        if (p in bindings and event["status"] == "unknown"
                and turns[t]["text"].rstrip().endswith(("?", "？"))):
            questions.setdefault(t, []).append(event)
        if event["status"] == "asserted":
            for arg in event["arguments"]:
                span = tuple(arg["span"])
                if arg["role"] in {"actor", "experiencer", "recipient", "theme"} and span[0] == t:
                    name = surface(turns, span)
                    if animate(name) and name not in {"我", "你", "您", "我们", "你们", "自己"}:
                        people.setdefault(t, set()).add(span)

    for event in events:
        p = tuple(event["predicate"])
        t, start, end = p
        if (not t or t in reported or segments[t] != segments[t - 1] or event["source"] != "speaker"
                or event.get("hypothetical") or event.get("revision_provenance")):
            continue
        slots = {a["role"]: a["span"] for a in event["arguments"]}
        if "recipient" not in slots and len(people.get(t - 1, ())) == 1:
            directed = _directed(turns, p)
            person = next(iter(people[t - 1]))
            if (directed and directed[1] in {"他", "她"} and surface(turns, person) not in THIRD
                    and list(person) not in slots.values()):
                bindings.setdefault(p, {})["recipient"] = person, "beneficiary"
        if (len(questions.get(t - 1, ())) != 1 or turns[t - 1]["speaker"] == turns[t]["speaker"]
                or turns[t]["text"].rstrip().endswith(("?", "？"))):
            continue
        question = questions[t - 1][0]
        anchor = bindings[tuple(question["predicate"])]
        prefix = surface(turns, (t, 0, start))
        tail = _CLAUSE.split(surface(turns, (t, end, utf16_length(turns[t]["text"]))), maxsplit=1)[0]
        word = surface(turns, p)
        if pair := _placement_roles(turns, t, word, prefix, tail, slots):
            if all(role in anchor and anchor[role][0] == span for role, (span, _) in pair.items()):
                bindings.setdefault(p, {}).update(pair)
            continue
        if "theme" not in anchor:
            continue
        theme, basis = anchor["theme"]
        actor = (anchor["actor"][0] if "actor" in anchor else
                 next((a["span"] for a in question["arguments"] if a["role"] == "actor"), None))
        if not actor or actor[0] != t - 1 or surface(turns, actor) not in {"你", "您"}:
            continue
        counted = (basis == "fronted" and prefix in {"", "我"} and tail.startswith("了")
                   and _COUNT.fullmatch(tail[1:]))
        deferred = (basis == "patient" and word in {"做", "弄", "处理", "解决", "安排"}
                    and _LATER.search(prefix) and _FINAL.fullmatch(tail) and not re.search(r"[他她你]", prefix))
        if counted or deferred:
            links = bindings.setdefault(p, {})
            links["theme"] = theme, "question_topic"
            if "我" not in prefix and ("actor" not in slots or _overlaps(slots["actor"], theme)):
                links["actor"] = tuple(actor), "question_addressee"


def _bind_selected(turns, result, candidates, arguments, segments):
    """Carry explicit clause boundaries through selection, keeping ranked alternatives."""
    from s90_lanes.joint.api import _entity_kind

    # A serialized pool has no private binding map. Verify each offered slot
    # against the source clause before allowing it to override a ranked role.
    offers = _local_offers(turns, candidates)
    bindings = {}
    for arg in arguments:
        p, role, span = tuple(arg["predicate"]), arg["role"], tuple(arg["span"])
        reason = offers.get((p, role, span))
        if reason and "syntax:" + reason in arg["evidence"]:
            bindings.setdefault(p, {})[role] = span, reason

    pool = result["argument_candidates"]
    keys = {(tuple(a["predicate"]), a["role"], tuple(a["span"])) for a in pool}
    origin = provenance("frame_bindings", commit="bindings-v1", artifact=__name__, mode="candidate")
    trace = []
    _align_history(turns, result["events"], bindings, segments)
    for event in result["events"]:
        explicit = bindings.get(tuple(event["predicate"]))
        if not explicit or event.get("revision_provenance"):
            continue
        changes = dict(explicit)
        for arg in event["arguments"]:
            role, old = arg["role"], arg["span"]
            if role in explicit:
                continue
            for target, (span, reason) in explicit.items():
                if (_overlaps(old, span) or {role, target} == {"actor", "experiencer"}
                        or (reason == "location-question" and old[0] < span[0])):
                    changes[role] = None, reason
                    break
        _apply(event, changes, trace, keys, pool, origin)

    info = result["diagnostics"]
    info["frame_bindings"] = trace
    if not trace:
        return
    triples, entities = [], {}
    for event in result["events"]:
        for arg in event["arguments"]:
            role, span = arg["role"], arg["span"]
            triples.append(_project_triple(event, arg))
            if tuple(span) not in entities:
                entities[tuple(span)] = dict(span=list(span), confidence=arg["confidence"],
                                             provenance=arg["provenance"].copy(),
                                             id=f"joint:m{len(entities)}", kind=_entity_kind(role),
                                             text=surface(turns, span), status=arg["status"])
    result.update(triples=triples, entities=list(entities.values()))
    info["argument_proposals"] = len(pool)
    info["memory_eligible_events"] = sum(e["memory_eligible"] for e in result["events"])
